"""Real-world battlefield/radio audio extractor and manifest builder.

Supports five workflows:
  1. Batch URL List (--urls_file data/urls.txt):
     Processes regular YouTube URLs and YouTube Shorts URLs line-by-line.
     Uses Korean subtitles when available, or falls back to energy-based VAD
     segmentation (--auto_segment) for subtitle-less videos/Shorts.
  2. Subtitle Candidate Extraction (--extract_from_url <YOUTUBE_URL>):
     Downloads Korean subtitles via yt-dlp (--write-auto-sub --skip-download),
     parses VTT/SRT cues, merges/filters 3~10s utterances, and appends candidate rows
     to data/youtube_clips_template.csv (with optional --auto_segment fallback).
  3. Energy-based Speech Chunking (--auto_segment):
     Analyzes waveform short-time RMS energy to extract 3~10s valid speech chunks,
     dropping short <2s sound-effect bursts and splitting >10s spans into 8~10s chunks.
  4. Screen Hard-Sub OCR (--ocr_subtitles / --enrich_manifest):
     Extracts hardcoded Korean subtitles from video frames (0.7s interval,
     45%~92% crop) via EasyOCR + OpenCV, merges duplicate frame reads, and marks
     status='ocr_extracted' as Priority 1 ahead of YouTube subtitles & AI draft.
  5. AI Draft Transcription (--auto_transcribe):
     Transcribes remaining WAV clips lacking text via Qwen/Qwen3-ASR-1.7B-hf
     (auto-detecting CPU/CUDA and 4-bit QLoRA), fills draft transcripts, marks
     status='ai_draft_needs_review', and saves data/field_manifest.csv for review.
"""

import argparse
import csv
from difflib import SequenceMatcher
import hashlib
import html
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils import setup_logger

_SUB_TIMING_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{1,3})"
)


def resolve_yt_dlp_cmd() -> Optional[List[str]]:
    """Return command prefix for yt-dlp CLI or Python module, or None if unavailable."""
    cli = shutil.which("yt-dlp")
    if cli:
        return [cli]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    return None


def resolve_demucs_cmd() -> Optional[List[str]]:
    """Return command prefix for demucs CLI or Python module, or None if unavailable."""
    cli = shutil.which("demucs")
    if cli:
        return [cli]
    if importlib.util.find_spec("demucs") is not None:
        return [sys.executable, "-m", "demucs"]
    return None


def is_playlist_url(url: str) -> bool:
    """Return True if URL points to a YouTube playlist rather than a single video."""
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query)
    if "/playlist" in parsed.path.lower():
        return True
    if "list" in qs and "v" not in qs:
        return True
    return False


def _fetch_playlist_video_urls(
    yt_dlp_cmd: List[str],
    playlist_url: str,
    logger: Optional[Any] = None,
) -> List[str]:
    """Expand a YouTube playlist URL into individual video watch URLs via yt-dlp."""
    cmd = [
        *yt_dlp_cmd,
        "--flat-playlist",
        "--dump-single-json",
        "--quiet",
        "--no-warnings",
        playlist_url,
    ]
    if logger:
        logger.info(f"[Playlist] Expanding playlist entries: {playlist_url}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"yt-dlp playlist expansion failed for '{playlist_url}': {proc.stderr.strip()}"
        )

    data = json.loads(proc.stdout)
    entries = data.get("entries") or []
    video_urls: List[str] = []
    for entry in entries:
        if not entry:
            continue
        raw_url = entry.get("webpage_url") or entry.get("url") or entry.get("id")
        if not raw_url:
            continue
        raw_url = str(raw_url).strip()
        if not raw_url.startswith(("http://", "https://")):
            raw_url = f"https://www.youtube.com/watch?v={raw_url}"
        video_urls.append(raw_url)

    if logger:
        logger.info(f"[Playlist] Expanded '{playlist_url}' -> {len(video_urls)} video URL(s).")
    return video_urls


def _extract_youtube_video_id(url: str) -> Optional[str]:
    """Extract canonical YouTube video ID from watch, shorts, or youtu.be URLs."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if host == "youtu.be":
        vid = parsed.path.strip("/").split("/")[0]
        return vid or None
    if "youtube.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and qs["v"]:
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0].lower() in ("shorts", "embed", "live"):
            return parts[1]
    return None


def expand_playlist_urls(
    urls: List[str],
    yt_dlp_cmd: Optional[List[str]] = None,
    playlist_expander: Optional[Callable[[str], List[str]]] = None,
    logger: Optional[Any] = None,
) -> List[str]:
    """Expand any playlist URLs in `urls` into deduplicated individual video URLs."""
    expanded: List[str] = []
    seen = set()

    for url in urls:
        if is_playlist_url(url):
            if playlist_expander is not None:
                items = playlist_expander(url)
            else:
                if yt_dlp_cmd is None:
                    yt_dlp_cmd, _ = check_dependencies(require_ffmpeg=False)
                items = _fetch_playlist_video_urls(yt_dlp_cmd, url, logger=logger)
        else:
            items = [url]

        for item in items:
            dedup_key = _extract_youtube_video_id(item) or item
            if dedup_key not in seen:
                seen.add(dedup_key)
                expanded.append(item)
    return expanded


def detect_bgm_presence(
    audio_source: Union[str, np.ndarray],
    sample_rate: int = 16000,
) -> Tuple[bool, Dict[str, float]]:
    """Detect whether audio contains genuine background music via HPSS harmonic/percussive & tonal analysis.

    Returns (has_bgm, metrics_dict). Pure tank/radio intercom audio without music returns False so
    Demucs phase distortion (musical noise) is avoided on clean narrowband speech or engine rumble.
    """
    from scipy import ndimage, signal

    if isinstance(audio_source, str):
        wav, sr = sf.read(audio_source, dtype="float32")
    else:
        wav, sr = np.asarray(audio_source, dtype=np.float32), int(sample_rate)

    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    wav = np.asarray(wav, dtype=np.float32)

    if sr <= 0 or len(wav) < int(0.5 * sr) or float(np.sqrt(np.mean(wav ** 2))) < 1e-5:
        return False, {
            "harmonic_ratio": 0.0,
            "percussive_ratio": 0.0,
            "tonalness": 0.0,
            "harmonic_continuity": 0.0,
            "accompaniment_harmonic_ratio": 0.0,
            "accompaniment_tonalness": 0.0,
        }

    nperseg = min(1024, len(wav))
    noverlap = int(nperseg * 0.75)
    freqs, _, zxx = signal.stft(wav, fs=sr, nperseg=nperseg, noverlap=noverlap)
    spec_power = np.abs(zxx) ** 2

    band_mask = (freqs >= 60.0) & (freqs <= 6000.0)
    if not np.any(band_mask):
        return False, {
            "harmonic_ratio": 0.0,
            "percussive_ratio": 0.0,
            "tonalness": 0.0,
            "harmonic_continuity": 0.0,
            "accompaniment_harmonic_ratio": 0.0,
            "accompaniment_tonalness": 0.0,
        }

    sb = spec_power[band_mask]
    fb = freqs[band_mask]
    h_spec = ndimage.median_filter(sb, size=(1, 21))
    p_spec = ndimage.median_filter(sb, size=(17, 1))

    hp_total = float(np.sum(h_spec + p_spec) + 1e-12)
    harmonic_ratio = float(np.sum(h_spec) / hp_total)
    percussive_ratio = float(np.sum(p_spec) / hp_total)

    core_mask = (fb >= 60.0) & (fb <= 2500.0)
    h_core = np.mean(h_spec[core_mask], axis=1) + 1e-12 if np.any(core_mask) else np.mean(h_spec, axis=1) + 1e-12
    tonalness = 1.0 - float(np.exp(np.mean(np.log(h_core))) / np.mean(h_core))

    h_frames = np.sum(h_spec, axis=0)
    q90 = float(np.percentile(h_frames, 90) + 1e-12)
    harmonic_continuity = float(np.mean(h_frames > 0.15 * q90))

    accomp_mask = ((fb >= 60.0) & (fb <= 280.0)) | ((fb >= 2500.0) & (fb <= 6000.0))
    if np.any(accomp_mask):
        accompaniment_harmonic_ratio = float(np.sum(h_spec[accomp_mask]) / (np.sum(h_spec) + 1e-12))
        h_acc = np.mean(h_spec[accomp_mask], axis=1) + 1e-12
        accompaniment_tonalness = 1.0 - float(np.exp(np.mean(np.log(h_acc))) / np.mean(h_acc))
    else:
        accompaniment_harmonic_ratio = 0.0
        accompaniment_tonalness = 0.0

    has_bgm = bool(
        harmonic_ratio >= 0.55
        and harmonic_continuity >= 0.60
        and tonalness >= 0.55
        and (
            (accompaniment_harmonic_ratio >= 0.12 and accompaniment_tonalness >= 0.55)
            or (percussive_ratio >= 0.15 and harmonic_continuity >= 0.75)
        )
    )
    return has_bgm, {
        "harmonic_ratio": harmonic_ratio,
        "percussive_ratio": percussive_ratio,
        "tonalness": tonalness,
        "harmonic_continuity": harmonic_continuity,
        "accompaniment_harmonic_ratio": accompaniment_harmonic_ratio,
        "accompaniment_tonalness": accompaniment_tonalness,
    }


def separate_vocals_with_demucs(
    input_wav: str,
    output_wav: str,
    work_dir: str,
    model_name: str = "htdemucs",
    sample_rate: int = 16000,
    ffmpeg_bin: Optional[str] = None,
    logger: Optional[Any] = None,
    selective_bgm_guard: bool = False,
) -> Tuple[str, bool]:
    """Isolate vocals stem via Demucs (--two-stems=vocals) and convert to 16kHz Mono PCM16.

    When `selective_bgm_guard=True`, inspects harmonic/percussive spectral structure first and
    skips Demucs when no background music is detected to preserve original narrowband speech/engine audio.
    Falls back to `input_wav` with a clear installation warning if `demucs` is missing.
    Returns (resulting_wav_path, used_demucs).
    """
    log_warn = logger.warning if logger else print
    log_info = logger.info if logger else print

    if selective_bgm_guard:
        has_bgm, bgm_stats = detect_bgm_presence(input_wav, sample_rate=sample_rate)
        if not has_bgm:
            log_info(
                "[Demucs Guard] BGM 미감지 "
                f"(H={bgm_stats['harmonic_ratio']:.2f}, P={bgm_stats['percussive_ratio']:.2f}, "
                f"tonal={bgm_stats['tonalness']:.2f}) -> 위상 왜곡 방지를 위해 Demucs를 건너뛰고 원본 파형을 보존합니다."
            )
            return input_wav, False
        log_info(
            "[Demucs Guard] BGM 감지됨 "
            f"(H={bgm_stats['harmonic_ratio']:.2f}, P={bgm_stats['percussive_ratio']:.2f}, "
            f"tonal={bgm_stats['tonalness']:.2f}) -> Demucs 보컬 분리를 실행합니다."
        )

    demucs_cmd = resolve_demucs_cmd()
    if demucs_cmd is None:
        log_warn(
            "[WARN] 'demucs'가 설치되어 있지 않아 BGM 제거(--remove_bgm)를 건너뛰고 원본 오디오를 사용합니다.\n"
            "       설치 명령어: pip install demucs"
        )
        return input_wav, False

    demucs_out = os.path.join(work_dir, "demucs_out")
    os.makedirs(demucs_out, exist_ok=True)

    cmd = [
        *demucs_cmd,
        "--two-stems=vocals",
        "-n",
        model_name,
        "-o",
        demucs_out,
        input_wav,
    ]
    log_info(f"[Demucs] Separating vocals (model={model_name}, --two-stems=vocals)...")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log_warn(
            f"[WARN] Demucs 실행 실패로 원본 오디오로 폴백합니다: {proc.stderr.strip()}"
        )
        return input_wav, False

    vocals_path: Optional[str] = None
    for root, _, files in os.walk(demucs_out):
        if "vocals.wav" in files:
            vocals_path = os.path.join(root, "vocals.wav")
            break

    if vocals_path is None:
        log_warn("[WARN] Demucs vocals.wav 출력 파일을 찾지 못해 원본 오디오로 폴백합니다.")
        return input_wav, False

    os.makedirs(os.path.dirname(os.path.abspath(output_wav)), exist_ok=True)
    if ffmpeg_bin:
        _convert_to_full_wav(
            ffmpeg_bin=ffmpeg_bin,
            src_audio_path=vocals_path,
            out_wav_path=output_wav,
            sample_rate=sample_rate,
        )
    else:
        from src.preprocess import decode_audio_bytes_or_path

        wav_arr, _ = decode_audio_bytes_or_path(audio_path=vocals_path, target_sr=sample_rate)
        sf.write(output_wav, wav_arr, sample_rate, subtype="PCM_16")

    log_info(f"[Demucs] Vocals isolated & converted ({sample_rate}Hz Mono PCM16): {output_wav}")
    return output_wav, True


def check_dependencies(require_ffmpeg: bool = True) -> Tuple[List[str], Optional[str]]:
    """Verify yt-dlp and (optionally) ffmpeg availability with clear installation guidance."""
    yt_dlp_cmd = resolve_yt_dlp_cmd()
    ffmpeg_bin = shutil.which("ffmpeg")

    missing_msgs: List[str] = []
    if yt_dlp_cmd is None:
        missing_msgs.append(
            "  - yt-dlp: Python 패키지/CLI가 설치되어 있지 않습니다.\n"
            "    설치 명령어: pip install yt-dlp"
        )
    if require_ffmpeg and ffmpeg_bin is None:
        missing_msgs.append(
            "  - ffmpeg: 실행 파일(ffmpeg)을 PATH에서 찾을 수 없습니다.\n"
            "    설치 명령어 (Windows): winget install Gyan.FFmpeg\n"
            "    설치 명령어 (Ubuntu/Colab): sudo apt-get update && sudo apt-get install -y ffmpeg"
        )

    if missing_msgs:
        raise RuntimeError(
            "실제 전장 오디오 추출을 위해 아래 필수 도구가 필요합니다:\n" + "\n".join(missing_msgs)
        )

    return yt_dlp_cmd, ffmpeg_bin  # type: ignore[return-value]


def parse_timestamp_seconds(value: Any) -> float:
    """Parse HH:MM:SS(.ms), MM:SS(.ms), or numeric seconds into float seconds."""
    raw = str(value).strip().replace(",", ".")
    if not raw:
        raise ValueError("Empty timestamp value.")
    parts = raw.split(":")
    if len(parts) == 1:
        secs = float(parts[0])
    elif len(parts) == 2:
        secs = float(parts[0]) * 60.0 + float(parts[1])
    elif len(parts) == 3:
        secs = float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
    else:
        raise ValueError(f"Unsupported timestamp format: '{raw}'")
    if secs < 0:
        raise ValueError(f"Timestamp must be non-negative: '{raw}'")
    return secs


def format_timestamp(seconds: float) -> str:
    """Format float seconds into HH:MM:SS(.mmm) string."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_sec = total_ms // 1000
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if ms:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}.{ms:03d}"
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"


def _clean_subtitle_text(raw_lines: List[str]) -> str:
    """Strip VTT/SRT inline tags, HTML entities, and normalize whitespace."""
    cleaned_lines: List[str] = []
    for line in raw_lines:
        stripped = re.sub(r"<[^>]+>", "", line)
        stripped = html.unescape(stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if stripped and stripped not in cleaned_lines:
            cleaned_lines.append(stripped)
    return " ".join(cleaned_lines).strip()


def parse_subtitle_cues(subtitle_content: str) -> List[Dict[str, Any]]:
    """Parse .vtt or .srt subtitle text into sorted cue dicts: {start, end, text}."""
    cues: List[Dict[str, Any]] = []
    lines = subtitle_content.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    idx = 0
    n = len(lines)

    while idx < n:
        line = lines[idx].strip()
        match = _SUB_TIMING_RE.search(line)
        if not match:
            idx += 1
            continue

        start_sec = parse_timestamp_seconds(match.group("start"))
        end_sec = parse_timestamp_seconds(match.group("end"))
        idx += 1

        text_lines: List[str] = []
        while idx < n and lines[idx].strip() != "":
            text_lines.append(lines[idx])
            idx += 1

        text = _clean_subtitle_text(text_lines)
        if not text or end_sec <= start_sec:
            continue

        if cues:
            prev = cues[-1]
            if text == prev["text"] and start_sec <= prev["end"] + 0.5:
                prev["end"] = max(prev["end"], end_sec)
                continue
            if text.startswith(prev["text"] + " "):
                suffix = text[len(prev["text"]):].strip()
                if suffix and (end_sec - start_sec) < 0.2:
                    continue

        cues.append({"start": start_sec, "end": end_sec, "text": text})

    return cues


def merge_subtitle_segments(
    cues: List[Dict[str, Any]],
    min_duration: float = 3.0,
    max_duration: float = 10.0,
    max_gap: float = 1.2,
) -> List[Dict[str, Any]]:
    """Merge short adjacent subtitle cues into 3~10 second candidate utterances."""
    if not cues:
        return []

    merged: List[Dict[str, Any]] = []
    cur_start: Optional[float] = None
    cur_end: Optional[float] = None
    cur_texts: List[str] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_texts
        if cur_start is None or cur_end is None or not cur_texts:
            cur_start, cur_end, cur_texts = None, None, []
            return
        dur = cur_end - cur_start
        if min_duration <= dur <= max_duration:
            joined = " ".join(cur_texts).strip()
            if joined:
                merged.append({"start": cur_start, "end": cur_end, "text": joined})
        cur_start, cur_end, cur_texts = None, None, []

    for cue in cues:
        c_start = float(cue["start"])
        c_end = float(cue["end"])
        c_text = str(cue["text"]).strip()
        if not c_text or c_end <= c_start:
            continue

        if cur_texts:
            joined_cur = " ".join(cur_texts)
            if c_text.startswith(joined_cur):
                c_text = c_text[len(joined_cur):].strip()
            elif c_text.startswith(cur_texts[-1]):
                c_text = c_text[len(cur_texts[-1]):].strip()
            if not c_text:
                cur_end = max(cur_end or c_end, c_end)
                continue

        if cur_start is None:
            cur_start, cur_end, cur_texts = c_start, c_end, [c_text]
            continue

        gap = c_start - (cur_end or c_start)
        combined_dur = max(cur_end or c_end, c_end) - cur_start

        if gap <= max_gap and combined_dur <= max_duration:
            cur_end = max(cur_end or c_end, c_end)
            if c_text != cur_texts[-1]:
                cur_texts.append(c_text)
        else:
            _flush()
            cur_start, cur_end, cur_texts = c_start, c_end, [c_text]

    _flush()
    return merged


def _split_long_interval(
    start_sec: float,
    end_sec: float,
    target_chunk_sec: float = 9.0,
    max_chunk_sec: float = 10.0,
) -> List[Tuple[float, float]]:
    """Split an interval longer than max_chunk_sec into clean 8~10s (or balanced) chunks."""
    chunks: List[Tuple[float, float]] = []
    cur = start_sec
    while cur < end_sec:
        rem = end_sec - cur
        if rem <= max_chunk_sec:
            chunks.append((cur, end_sec))
            break
        if rem <= max_chunk_sec + target_chunk_sec:
            half = rem / 2.0
            chunks.append((cur, cur + half))
            chunks.append((cur + half, end_sec))
            break
        chunks.append((cur, cur + target_chunk_sec))
        cur += target_chunk_sec
    return chunks


def detect_speech_segments(
    audio_array: np.ndarray,
    sample_rate: int = 16000,
    top_db: float = 28.0,
    min_active_sec: float = 2.0,
    min_chunk_sec: float = 3.0,
    target_chunk_sec: float = 9.0,
    max_chunk_sec: float = 10.0,
    merge_gap_sec: float = 0.5,
    pad_sec: float = 0.15,
) -> List[Tuple[float, float]]:
    """Detect non-silent speech intervals via short-time RMS energy and return 3~10s chunks.

    - Discards short <2.0s bursts (e.g., transient sound effects).
    - Expands 2.0~3.0s valid utterances up to 3.0s if surrounding margin exists.
    - Splits segments >10.0s into balanced 8~10s chunks.
    """
    wav = np.asarray(audio_array, dtype=np.float32).flatten()
    total_dur = len(wav) / float(sample_rate)
    if total_dur < min_active_sec:
        return []

    frame_len = max(1, int(0.025 * sample_rate))
    hop_len = max(1, int(0.010 * sample_rate))
    if len(wav) < frame_len:
        return []

    num_frames = 1 + (len(wav) - frame_len) // hop_len
    stride = wav.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(num_frames, frame_len),
        strides=(hop_len * stride, stride),
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    if float(np.max(rms)) < 1e-4:
        return []

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    ref_db = float(np.percentile(rms_db, 98))
    active = rms_db >= (ref_db - top_db)

    raw_intervals: List[Tuple[float, float]] = []
    in_seg = False
    seg_start_idx = 0
    for idx, is_act in enumerate(active):
        if is_act and not in_seg:
            in_seg = True
            seg_start_idx = idx
        elif not is_act and in_seg:
            in_seg = False
            s_t = (seg_start_idx * hop_len) / float(sample_rate)
            e_t = min(total_dur, (idx * hop_len + frame_len) / float(sample_rate))
            raw_intervals.append((s_t, e_t))
    if in_seg:
        s_t = (seg_start_idx * hop_len) / float(sample_rate)
        raw_intervals.append((s_t, total_dur))

    if not raw_intervals:
        return []

    # Merge intervals separated by brief pauses
    merged: List[Tuple[float, float]] = [raw_intervals[0]]
    for s_t, e_t in raw_intervals[1:]:
        prev_s, prev_e = merged[-1]
        if (s_t - prev_e) <= merge_gap_sec:
            merged[-1] = (prev_s, max(prev_e, e_t))
        else:
            merged.append((s_t, e_t))

    # Filter out <2s short bursts and apply gentle padding
    valid_intervals: List[Tuple[float, float]] = []
    for s_t, e_t in merged:
        dur = e_t - s_t
        if dur < min_active_sec:
            continue
        padded_s = max(0.0, s_t - pad_sec)
        padded_e = min(total_dur, e_t + pad_sec)

        # Gently expand 2~3s spoken utterances up to min_chunk_sec (3.0s) when possible
        if (padded_e - padded_s) < min_chunk_sec and total_dur >= min_chunk_sec:
            deficit = min_chunk_sec - (padded_e - padded_s)
            left_shift = min(padded_s, deficit / 2.0)
            padded_s -= left_shift
            padded_e = min(total_dur, padded_e + (deficit - left_shift))
            if (padded_e - padded_s) < min_chunk_sec:
                padded_s = max(0.0, padded_e - min_chunk_sec)

        if valid_intervals and padded_s < valid_intervals[-1][1]:
            padded_s = valid_intervals[-1][1]

        if (padded_e - padded_s) >= min_chunk_sec:
            valid_intervals.append((padded_s, padded_e))

    # Split >10s spans into 8~10s chunks
    final_chunks: List[Tuple[float, float]] = []
    for s_t, e_t in valid_intervals:
        for c_s, c_e in _split_long_interval(
            s_t, e_t, target_chunk_sec=target_chunk_sec, max_chunk_sec=max_chunk_sec
        ):
            if (c_e - c_s) >= min_chunk_sec:
                final_chunks.append((round(c_s, 3), round(c_e, 3)))

    return final_chunks


def _expand_sub_lang_spec(sub_lang: str) -> str:
    """Expand bare 'ko' to 'ko,ko-KR,ko.*' so both manual and regional auto-captions are matched."""
    val = str(sub_lang or "").strip()
    if not val or val.lower() == "ko":
        return "ko,ko-KR,ko.*"
    return val


def _select_preferred_subtitle_file(dest_dir: str) -> Optional[str]:
    """Select best downloaded subtitle file, prioritizing primary .ko over .ko-orig."""
    files = [
        fn for fn in os.listdir(dest_dir)
        if fn.endswith((".vtt", ".srt")) and os.path.getsize(os.path.join(dest_dir, fn)) > 0
    ]
    if not files:
        return None

    def _priority_key(fname: str) -> Tuple[int, int, str]:
        low = fname.lower()
        is_orig = 1 if "-orig." in low else 0
        if ".ko." in low:
            lang_rank = 0
        elif ".ko-kr." in low:
            lang_rank = 1
        elif ".ko-" in low:
            lang_rank = 2
        else:
            lang_rank = 3
        ext_rank = 0 if low.endswith(".srt") else 1
        return (is_orig, lang_rank, ext_rank, fname)

    files.sort(key=_priority_key)
    return os.path.join(dest_dir, files[0])


def _download_subtitles_for_url(
    yt_dlp_cmd: List[str],
    url: str,
    dest_dir: str,
    sub_lang: str = "ko,ko-KR,ko.*",
    request_delay_range: Tuple[float, float] = (1.5, 2.5),
    retry_backoff_sec: float = 4.0,
    max_retries: int = 1,
    sleep_fn: Optional[Callable[[float], None]] = None,
    logger: Optional[Any] = None,
) -> Optional[str]:
    """Download Korean subtitles (.vtt/.srt) with pacing delay and 429 retry."""
    sleeper = sleep_fn or time.sleep
    lang_spec = _expand_sub_lang_spec(sub_lang)
    out_tmpl = os.path.join(dest_dir, "subtitle.%(ext)s")
    cmd = [
        *yt_dlp_cmd,
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        lang_spec,
        "--sub-format",
        "vtt/srt/best",
        "--skip-download",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-o",
        out_tmpl,
        url,
    ]

    for attempt in range(max_retries + 1):
        if attempt == 0:
            low_d, high_d = request_delay_range
            if high_d > 0.0:
                delay = random.uniform(max(0.0, low_d), max(low_d, high_d))
                if delay > 0.0:
                    sleeper(delay)
        else:
            if logger:
                logger.warning(
                    f"HTTP 429 detected for '{url}'; backing off {retry_backoff_sec:g}s before retry ({attempt}/{max_retries})..."
                )
            sleeper(retry_backoff_sec)

        if logger and attempt == 0:
            logger.info(f"Checking '{lang_spec}' subtitles via yt-dlp: {url}")

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        selected = _select_preferred_subtitle_file(dest_dir)
        if selected is not None:
            return selected

        stderr_txt = (proc.stderr or "").strip()
        is_rate_limited = ("429" in stderr_txt) or ("too many requests" in stderr_txt.lower())
        if is_rate_limited and attempt < max_retries:
            continue

        if proc.returncode != 0 and logger and stderr_txt:
            logger.warning(f"yt-dlp subtitle check returned non-zero for '{url}': {stderr_txt}")
        return None

    return _select_preferred_subtitle_file(dest_dir)


def extract_candidates_from_url(
    url: str,
    input_csv: str = "data/youtube_clips_template.csv",
    sub_lang: str = "ko",
    min_duration: float = 3.0,
    max_duration: float = 10.0,
    max_clips: Optional[int] = None,
    playlist_expander: Optional[Callable[[str], List[str]]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Extract 3~10s spoken segments from YouTube video/playlist Korean subtitles and append to CSV."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    yt_dlp_cmd, _ = check_dependencies(require_ffmpeg=False)
    target_urls = expand_playlist_urls(
        [url],
        yt_dlp_cmd=yt_dlp_cmd,
        playlist_expander=playlist_expander,
        logger=logger,
    )

    existing_rows: List[Dict[str, str]] = []
    if os.path.exists(input_csv):
        existing_rows = [
            r for r in load_clips_csv(input_csv) if not _is_placeholder_url(r["url"])
        ]

    seen_keys = {(r["url"], r["start"], r["end"]) for r in existing_rows}
    added_rows: List[Dict[str, str]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for v_idx, target_url in enumerate(target_urls, start=1):
            sub_dir = os.path.join(tmp_dir, f"sub_{v_idx}")
            os.makedirs(sub_dir, exist_ok=True)
            sub_path = _download_subtitles_for_url(
                yt_dlp_cmd=yt_dlp_cmd,
                url=target_url,
                dest_dir=sub_dir,
                sub_lang=sub_lang,
                logger=logger,
            )
            if not sub_path:
                if len(target_urls) == 1:
                    raise FileNotFoundError(
                        f"No '{sub_lang}' subtitle files (.vtt/.srt) found for URL: {target_url}. "
                        f"Use --auto_segment --auto_transcribe to segment directly from audio."
                    )
                logger.warning(f"No '{sub_lang}' subtitles found for playlist item: {target_url}. Skipping.")
                continue

            with open(sub_path, "r", encoding="utf-8-sig") as f:
                sub_text = f.read()

            cues = parse_subtitle_cues(sub_text)
            segments = merge_subtitle_segments(
                cues, min_duration=min_duration, max_duration=max_duration
            )
            if max_clips is not None and max_clips > 0:
                segments = segments[:max_clips]

            for seg in segments:
                start_str = format_timestamp(seg["start"])
                end_str = format_timestamp(seg["end"])
                key = (target_url, start_str, end_str)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                row = {
                    "url": target_url,
                    "start": start_str,
                    "end": end_str,
                    "text": seg["text"],
                }
                added_rows.append(row)
                existing_rows.append(row)

    write_clips_csv(input_csv, existing_rows)
    logger.info(
        f"Extracted {len(added_rows)} candidate clip(s) ({min_duration:g}~{max_duration:g}s) "
        f"from '{sub_lang}' subtitles -> appended to '{input_csv}'."
    )
    return added_rows


def _is_placeholder_url(url: str) -> bool:
    low = url.lower()
    return "replace_with_" in low or "example_video" in low


def _download_source_audio(
    yt_dlp_cmd: List[str],
    url: str,
    dest_dir: str,
    idx: int,
    logger: Any,
) -> str:
    """Download best audio track for a URL into dest_dir and return the saved file path."""
    out_tmpl = os.path.join(dest_dir, f"src_{idx:03d}.%(ext)s")
    cmd = [
        *yt_dlp_cmd,
        "-f",
        "bestaudio/best",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-o",
        out_tmpl,
        url,
    ]
    logger.info(f"Downloading source audio: {url}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp download failed for '{url}': {proc.stderr.strip()}")

    prefix = f"src_{idx:03d}."
    for fname in os.listdir(dest_dir):
        if fname.startswith(prefix) and not fname.endswith(".part"):
            return os.path.join(dest_dir, fname)

    raise FileNotFoundError(f"Downloaded audio file not found in '{dest_dir}' for '{url}'.")


def _video_cache_filename(url: str) -> str:
    """Return deterministic cache filename (<video_id>.mp4 or URL hash) for a URL."""
    vid = _extract_youtube_video_id(url)
    if vid:
        safe_vid = re.sub(r"[^A-Za-z0-9_-]", "_", vid)
        return f"{safe_vid}.mp4"
    digest = hashlib.md5(url.strip().encode("utf-8")).hexdigest()[:12]
    return f"vid_{digest}.mp4"


def _download_source_video(
    yt_dlp_cmd: List[str],
    url: str,
    cache_dir: str,
    idx: int,
    logger: Any,
) -> str:
    """Download/reuse cached MP4 video (<=720p) for OCR frame sampling and audio extraction."""
    os.makedirs(cache_dir, exist_ok=True)
    cached_name = _video_cache_filename(url)
    cached_path = os.path.join(cache_dir, cached_name)
    if os.path.exists(cached_path) and os.path.getsize(cached_path) > 1024:
        logger.info(f"Using cached video for OCR: {cached_path}")
        return cached_path

    stem = os.path.splitext(cached_name)[0]
    out_tmpl = os.path.join(cache_dir, f"{stem}.%(ext)s")
    cmd = [
        *yt_dlp_cmd,
        "-f",
        "best[ext=mp4][height<=720]/bestvideo[height<=720]+bestaudio/best",
        "--merge-output-format",
        "mp4",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "-o",
        out_tmpl,
        url,
    ]
    logger.info(f"Downloading source video (for audio + OCR): {url}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp video download failed for '{url}': {proc.stderr.strip()}")

    if os.path.exists(cached_path) and os.path.getsize(cached_path) > 1024:
        return cached_path
    for fname in os.listdir(cache_dir):
        if fname.startswith(f"{stem}.") and not fname.endswith(".part"):
            return os.path.join(cache_dir, fname)

    raise FileNotFoundError(f"Downloaded video file not found in '{cache_dir}' for '{url}'.")


def check_ocr_dependencies() -> Tuple[bool, str]:
    """Verify opencv-python-headless (cv2) and easyocr are importable."""
    missing = []
    if importlib.util.find_spec("cv2") is None:
        missing.append("opencv-python-headless")
    if importlib.util.find_spec("easyocr") is None:
        missing.append("easyocr")
    if missing:
        msg = (
            f"OCR dependency missing ({', '.join(missing)}). "
            f"Install with: pip install easyocr opencv-python-headless"
        )
        return False, msg
    return True, ""


def create_easyocr_reader(
    languages: Optional[List[str]] = None,
    gpu: Optional[bool] = None,
) -> Any:
    """Create EasyOCR Reader(['ko', 'en']) with automatic CUDA detection."""
    ok, err_msg = check_ocr_dependencies()
    if not ok:
        raise RuntimeError(err_msg)
    import easyocr
    import torch

    if languages is None:
        languages = ["ko", "en"]
    if gpu is None:
        gpu = bool(torch.cuda.is_available())
    return easyocr.Reader(languages, gpu=gpu)


def crop_subtitle_region(
    frame: np.ndarray,
    crop_top_ratio: float = 0.45,
    crop_bottom_ratio: float = 0.92,
) -> np.ndarray:
    """Crop subtitle region (default 45%~92% height) covering Shorts center & bottom hardsubs."""
    if frame is None or frame.ndim < 2 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("Invalid video frame for subtitle cropping.")
    height = frame.shape[0]
    top_ratio = max(0.0, min(0.98, float(crop_top_ratio)))
    bot_ratio = max(top_ratio + 0.02, min(1.0, float(crop_bottom_ratio)))
    y1 = max(0, min(height - 1, int(round(height * top_ratio))))
    y2 = max(y1 + 1, min(height, int(round(height * bot_ratio))))
    return frame[y1:y2, :]


def sample_video_frames(
    video_path: str,
    start_sec: float,
    end_sec: float,
    interval_sec: float = 0.7,
) -> List[Tuple[float, np.ndarray]]:
    """Sample frames from video_path between start_sec and end_sec every interval_sec seconds."""
    if importlib.util.find_spec("cv2") is None:
        raise RuntimeError(
            "opencv-python-headless (cv2) is required for frame extraction. "
            "Install with: pip install opencv-python-headless"
        )
    import cv2

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found for OCR: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video file via OpenCV: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        video_dur = (frame_count / fps) if (fps > 0.0 and frame_count > 0.0) else None

        s_t = max(0.0, float(start_sec))
        e_t = max(s_t, float(end_sec))
        if video_dur is not None and video_dur > 0.05:
            s_t = min(s_t, max(0.0, video_dur - 0.05))
            e_t = min(e_t, max(s_t, video_dur - 0.02))

        step = max(0.1, float(interval_sec))
        timestamps: List[float] = []
        t = s_t
        while t <= e_t + 1e-6:
            timestamps.append(t)
            t += step
        if not timestamps:
            timestamps.append(0.5 * (s_t + e_t))

        frames: List[Tuple[float, np.ndarray]] = []
        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                frames.append((ts, frame))
        return frames
    finally:
        cap.release()


def extract_text_from_frame_ocr(
    reader: Any,
    cropped_frame: np.ndarray,
    min_confidence: float = 0.25,
) -> str:
    """Run EasyOCR reader on cropped frame and return detections sorted in reading order."""
    raw_results = reader.readtext(cropped_frame, detail=1, paragraph=False)
    if not raw_results:
        return ""

    frame_h = cropped_frame.shape[0] if getattr(cropped_frame, "ndim", 0) >= 1 else 100
    line_tol = max(12.0, float(frame_h) * 0.06)

    detections: List[Tuple[float, float, str]] = []
    for entry in raw_results:
        if isinstance(entry, str):
            text_val, conf, y_c, x_l = entry, 1.0, 0.0, 0.0
        elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
            bbox = entry[0]
            text_val = str(entry[1])
            conf = float(entry[2]) if len(entry) >= 3 and entry[2] is not None else 1.0
            try:
                xs = [float(pt[0]) for pt in bbox]
                ys = [float(pt[1]) for pt in bbox]
                x_l = min(xs)
                y_c = 0.5 * (min(ys) + max(ys))
            except Exception:
                x_l, y_c = 0.0, 0.0
        else:
            continue

        if conf < min_confidence:
            continue
        cleaned = re.sub(r"\s+", " ", text_val).strip()
        if not cleaned or re.fullmatch(r"[\W_]+", cleaned):
            continue
        detections.append((y_c, x_l, cleaned))

    if not detections:
        return ""

    # Sort top-to-bottom (bucketed into visual rows), then left-to-right
    detections.sort(key=lambda item: (item[0], item[1]))
    rows: List[List[Tuple[float, float, str]]] = []
    for det in detections:
        if not rows or abs(det[0] - rows[-1][0][0]) > line_tol:
            rows.append([det])
        else:
            rows[-1].append(det)

    line_strings = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        line_strings.append(" ".join(item[2] for item in row))

    return re.sub(r"\s+", " ", " ".join(line_strings)).strip()


def merge_ocr_subtitle_lines(
    frame_texts: List[str],
    similarity_threshold: float = 0.78,
) -> str:
    """Deduplicate repeated/jittered consecutive OCR strings and merge into one clean sentence."""
    merged: List[str] = []
    for raw in frame_texts:
        cur = re.sub(r"\s+", " ", str(raw or "")).strip()
        if not cur or re.fullmatch(r"[\W_]+", cur):
            continue

        if not merged:
            merged.append(cur)
            continue

        prev = merged[-1]
        if cur == prev:
            continue
        # Substring containment (typing/fade-in/fade-out expansion)
        if cur in prev:
            continue
        if prev in cur:
            merged[-1] = cur
            continue

        # Fuzzy near-duplicate from single-character OCR jitter
        ratio = SequenceMatcher(None, prev, cur).ratio()
        if ratio >= similarity_threshold:
            if len(cur) > len(prev):
                merged[-1] = cur
            continue

        # Suppress immediate flicker repeat of previous-but-one line
        if len(merged) >= 2 and SequenceMatcher(None, merged[-2], cur).ratio() >= 0.90:
            continue

        merged.append(cur)

    return re.sub(r"\s+", " ", " ".join(merged)).strip()


def extract_ocr_subtitle_for_clip(
    video_path: str,
    start_sec: float,
    end_sec: float,
    reader: Any,
    interval_sec: float = 0.7,
    crop_top_ratio: float = 0.45,
    crop_bottom_ratio: float = 0.92,
    frame_sampler: Optional[Callable[[str, float, float, float], List[Tuple[float, np.ndarray]]]] = None,
) -> str:
    """Sample frames in [start_sec, end_sec], crop subtitle zone, OCR each, and merge text."""
    sampler = frame_sampler or sample_video_frames
    sampled = sampler(video_path, start_sec, end_sec, interval_sec)
    frame_texts: List[str] = []
    for _, frame in sampled:
        cropped = crop_subtitle_region(
            frame,
            crop_top_ratio=crop_top_ratio,
            crop_bottom_ratio=crop_bottom_ratio,
        )
        txt = extract_text_from_frame_ocr(reader, cropped)
        if txt:
            frame_texts.append(txt)
    return merge_ocr_subtitle_lines(frame_texts)


def _convert_to_full_wav(
    ffmpeg_bin: str,
    src_audio_path: str,
    out_wav_path: str,
    sample_rate: int = 16000,
) -> None:
    """Convert any source audio file into 16kHz Mono 16-bit PCM WAV via ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        src_audio_path,
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        out_wav_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed for '{src_audio_path}': {proc.stderr.strip()}")


def _trim_and_convert_wav(
    ffmpeg_bin: str,
    src_audio_path: str,
    out_wav_path: str,
    start_sec: float,
    end_sec: float,
    sample_rate: int = 16000,
) -> None:
    """Trim audio segment and encode as 16kHz Mono 16-bit PCM WAV via ffmpeg."""
    if end_sec <= start_sec:
        raise ValueError(f"Invalid clip bounds: end ({end_sec}s) <= start ({start_sec}s)")

    duration = end_sec - start_sec
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        src_audio_path,
        "-t",
        f"{duration:.3f}",
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        out_wav_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed trimming '{out_wav_path}': {proc.stderr.strip()}")


def load_clips_csv(input_csv: str) -> List[Dict[str, str]]:
    """Read clip definitions (url, start, end, text) from CSV."""
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    with open(input_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"url", "start", "end", "text"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Input CSV must contain columns {sorted(required)}. Found: {reader.fieldnames}"
            )
        rows = [
            {k: (v or "").strip() for k, v in row.items()}
            for row in reader
            if any((v or "").strip() for v in row.values())
        ]
    return rows


def write_clips_csv(input_csv: str, rows: List[Dict[str, str]]) -> None:
    """Write clip definitions back to CSV preserving standard column order."""
    os.makedirs(os.path.dirname(os.path.abspath(input_csv)), exist_ok=True)
    fieldnames = ["url", "start", "end", "text"]
    with open(input_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def load_urls_file(urls_file: str) -> List[str]:
    """Read YouTube / YouTube Shorts URLs line-by-line, ignoring blank & # comment lines."""
    if not os.path.exists(urls_file):
        raise FileNotFoundError(f"URLs file not found: {urls_file}")

    urls: List[str] = []
    seen = set()
    with open(urls_file, "r", encoding="utf-8-sig") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            # Strip trailing inline comments preceded by whitespace
            line = re.split(r"\s+#", line, maxsplit=1)[0].strip()
            if not line or _is_placeholder_url(line):
                continue
            if line not in seen:
                seen.add(line)
                urls.append(line)
    return urls


def _write_field_manifest(manifest_path: str, entries: List[Dict[str, str]]) -> None:
    """Save field_manifest.csv with audio_filepath, text, and review status."""
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    fieldnames = ["audio_filepath", "text", "status"]
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            writer.writerow({
                "audio_filepath": entry["audio_filepath"],
                "text": entry.get("text", ""),
                "status": entry.get("status", "ok"),
            })


def _make_default_transcriber(
    model_id: str = "Qwen/Qwen3-ASR-1.7B-hf",
    model_family: Optional[str] = None,
    language: str = "Korean",
    use_4bit: Optional[bool] = None,
    max_new_tokens: int = 256,
) -> Callable[[str], str]:
    """Lazily load Qwen3-ASR / Whisper model once (auto-detecting CPU/CUDA & 4-bit QLoRA)."""
    import torch
    from src.eval_metrics import _generate_transcription
    from src.model import (
        get_default_device,
        is_qwen3_asr_family,
        load_asr_model_and_processor,
    )
    from src.preprocess import decode_audio_bytes_or_path, normalize_transcript

    device = get_default_device()
    effective_family = "qwen3_asr" if is_qwen3_asr_family(model_family, model_id) else "whisper"

    if use_4bit is None:
        use_4bit = (
            device.type == "cuda"
            and effective_family == "qwen3_asr"
            and importlib.util.find_spec("bitsandbytes") is not None
        )
    else:
        use_4bit = bool(use_4bit) and device.type == "cuda"

    model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task="transcribe",
        model_family=effective_family,
        use_4bit=use_4bit,
    )
    model.eval()

    def _transcribe_wav(wav_path: str) -> str:
        audio_arr, sr = decode_audio_bytes_or_path(audio_path=wav_path, target_sr=16000)
        raw_text = _generate_transcription(
            model=model,
            processor=processor,
            audio_array=audio_arr,
            sample_rate=sr,
            device=device,
            language=language,
            task="transcribe",
            model_family=effective_family,
            max_new_tokens=max_new_tokens,
        )
        return normalize_transcript(raw_text, language=language)

    return _transcribe_wav


def _apply_auto_transcription(
    items: List[Dict[str, Any]],
    asr_model_id: str,
    asr_model_family: Optional[str],
    language: str,
    use_4bit: Optional[bool],
    transcriber: Optional[Callable[[str], str]],
    logger: Any,
) -> int:
    """Populate empty 'text' fields using ASR model and mark status='ai_draft_needs_review'."""
    needs_draft = [item for item in items if not item.get("text")]
    if not needs_draft:
        return 0

    logger.info(
        f"\n[AI Draft Transcription] {len(needs_draft)}개 빈 전사 클립에 대해 "
        f"'{asr_model_id}' 추론을 시작합니다..."
    )
    infer_fn = transcriber or _make_default_transcriber(
        model_id=asr_model_id,
        model_family=asr_model_family,
        language=language,
        use_4bit=use_4bit,
    )

    drafted_count = 0
    for item in needs_draft:
        draft_text = infer_fn(item["wav_path"])
        item["text"] = draft_text
        item["status"] = "ai_draft_needs_review"
        drafted_count += 1
        logger.info(
            f"  [검수 필요 - ai_draft_needs_review] {item['rel_wav_path']} -> \"{draft_text}\""
        )

    return drafted_count


def _sources_json_path(manifest_path: str) -> str:
    """Return sidecar metadata JSON path storing clip provenance (url, start, end, video_path)."""
    return f"{os.path.splitext(manifest_path)[0]}.sources.json"


def _load_sources_metadata(manifest_path: str) -> Dict[str, Dict[str, Any]]:
    path = _sources_json_path(manifest_path)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_sources_metadata(
    manifest_path: str,
    items: List[Dict[str, Any]],
) -> None:
    """Persist clip -> source provenance mapping for fast --enrich_manifest OCR re-runs."""
    meta = _load_sources_metadata(manifest_path)
    changed = False
    for item in items:
        rel_path = str(item.get("rel_wav_path") or item.get("audio_filepath") or "").replace("\\", "/")
        url = item.get("url")
        start = item.get("start")
        end = item.get("end")
        if rel_path and url and start is not None and end is not None:
            meta[rel_path] = {
                "url": str(url),
                "start": float(start),
                "end": float(end),
                "video_path": item.get("video_path") or meta.get(rel_path, {}).get("video_path"),
            }
            changed = True
    if not changed:
        return
    out_path = _sources_json_path(manifest_path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _apply_ocr_subtitles(
    items: List[Dict[str, Any]],
    ocr_reader: Optional[Any] = None,
    interval_sec: float = 0.7,
    crop_top_ratio: float = 0.45,
    crop_bottom_ratio: float = 0.92,
    overwrite_all: bool = False,
    prioritize_ocr: bool = True,
    min_korean_chars: int = 3,
    frame_sampler: Optional[Callable[[str, float, float, float], List[Tuple[float, np.ndarray]]]] = None,
    logger: Optional[Any] = None,
) -> int:
    """Priority 1 screen-subtitle OCR across clips; preserves fallback subtitle_ok if OCR yields <3 Korean chars."""
    targets: List[Dict[str, Any]] = []
    for item in items:
        status = str(item.get("status") or "").strip()
        text = str(item.get("text") or "").strip()
        if status == "filtered_studio_speech":
            continue
        is_protected = (status == "manual_ok" if prioritize_ocr else status in ("subtitle_ok", "manual_ok")) and bool(text)
        if not overwrite_all and is_protected:
            continue
        video_path = item.get("video_path")
        start_sec = item.get("start")
        end_sec = item.get("end")
        if video_path and start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec):
            targets.append(item)

    if not targets:
        return 0

    if ocr_reader is None:
        ocr_reader = create_easyocr_reader(languages=["ko", "en"])

    if logger:
        logger.info(
            f"\n[Priority 1 - Screen OCR Subtitles] {len(targets)}개 클립 대상 화면 자막 OCR 추출 시작 "
            f"(interval={interval_sec:g}s, crop={int(crop_top_ratio * 100)}%~{int(crop_bottom_ratio * 100)}%)..."
        )

    # Save Priority 2 fallbacks before staging OCR reads for watermark stripping
    fallbacks: List[Tuple[Dict[str, Any], str, str]] = []
    for item in targets:
        orig_text = str(item.get("text") or "")
        orig_status = str(item.get("status") or "")
        ocr_raw = extract_ocr_subtitle_for_clip(
            video_path=str(item["video_path"]),
            start_sec=float(item["start"]),
            end_sec=float(item["end"]),
            reader=ocr_reader,
            interval_sec=interval_sec,
            crop_top_ratio=crop_top_ratio,
            crop_bottom_ratio=crop_bottom_ratio,
            frame_sampler=frame_sampler,
        )
        fallbacks.append((item, orig_text, orig_status))
        item["text"] = ocr_raw
        item["status"] = "ocr_extracted" if ocr_raw else "needs_transcription"

    # Strip repeated watermarks and static title banners across OCR reads per video
    strip_repeated_video_watermarks(targets, logger=logger)

    extracted_count = 0
    for item, orig_text, orig_status in fallbacks:
        rel = item.get("rel_wav_path") or item.get("audio_filepath")
        cleaned_ocr = clean_field_transcript(item.get("text", ""))
        bad_ocr, ocr_reason = is_non_speech_or_hallucinated(
            cleaned_ocr, min_korean_chars=min_korean_chars
        )
        if not bad_ocr:
            item["text"] = cleaned_ocr
            item["status"] = "ocr_extracted"
            extracted_count += 1
            if logger:
                if orig_status == "subtitle_ok" and orig_text:
                    logger.info(f"  [ocr_extracted - YouTube자막 대체] {rel} -> \"{cleaned_ocr}\"")
                else:
                    logger.info(f"  [ocr_extracted] {rel} -> \"{cleaned_ocr}\"")
        else:
            if orig_text and orig_status in ("subtitle_ok", "manual_ok", "ai_draft_needs_review"):
                item["text"] = orig_text
                item["status"] = orig_status
                if logger:
                    logger.info(
                        f"  [OCR 미검출/무효({ocr_reason}) -> {orig_status} 유지] {rel}"
                    )
            else:
                item["text"] = ""
                item["status"] = "needs_transcription"
                if logger:
                    logger.info(
                        f"  [OCR 미검출/무효({ocr_reason}) -> ASR 폴백 대기] {rel}"
                    )

    return extracted_count


def _locate_clip_in_videos(
    clip_wav_path: str,
    video_tracks: List[Dict[str, Any]],
    downsample_factor: int = 8,
) -> Optional[Tuple[str, str, float, float]]:
    """Find best-matching (url, video_path, start_sec, end_sec) via FFT waveform correlation."""
    from scipy.signal import correlate

    if not os.path.exists(clip_wav_path) or not video_tracks:
        return None
    clip_wav, sr = sf.read(clip_wav_path, dtype="float32")
    if clip_wav.ndim > 1:
        clip_wav = np.mean(clip_wav, axis=1)
    clip_ds = clip_wav[::downsample_factor].astype(np.float64)
    clip_ds -= float(np.mean(clip_ds))
    clip_norm = float(np.linalg.norm(clip_ds))
    if len(clip_ds) < 10 or clip_norm < 1e-6:
        return None

    ds_sr = float(sr) / float(downsample_factor)
    clip_dur = len(clip_wav) / float(sr)

    best_score = -1.0
    best_match: Optional[Tuple[str, str, float, float]] = None
    m = len(clip_ds)
    for track in video_tracks:
        vid_ds = track["audio_ds"]
        n = len(vid_ds)
        if n < m:
            continue
        corr = correlate(vid_ds, clip_ds, mode="valid", method="fft")
        # Normalize against local sliding window energy in O(N) via cumulative sum
        cs_sq = np.concatenate(([0.0], np.cumsum(vid_ds ** 2)))
        win_sq = cs_sq[m:] - cs_sq[: n - m + 1]
        denom = clip_norm * np.sqrt(np.maximum(win_sq, 1e-9))
        norm_corr = corr / denom
        best_idx = int(np.argmax(norm_corr))
        score = float(norm_corr[best_idx])
        if score > best_score:
            best_score = score
            start_sec = float(best_idx) / ds_sr
            end_sec = min(track["duration_sec"], start_sec + clip_dur)
            best_match = (track["url"], track["video_path"], start_sec, end_sec)

    if best_match is None or best_score < 0.05:
        return None
    return best_match


_NEWS_REPORTER_KEYWORDS: Tuple[str, ...] = (
    "전해졌습니다",
    "밝혔습니다",
    "보도입니다",
    "기자입니다",
    "단독보도",
    "단독 보도",
    "단독입수",
    "단독 입수",
    "기자의",
    "뉴스",
    "앵커",
    "알립니다",
    "전해 드렸",
    "전해드렸",
    "입수했습니다",
    "구조됐습니다",
    "발견됐습니다",
    "주장합니다",
    "나섰습니다",
    "이어졌습니다",
    "묻어납니다",
    "드러납니다",
    "드러나 있습니다",
    "담겼습니다",
    "제기하고 있습니다",
    "못하고 있습니다",
)


def analyze_radio_spectral_profile(
    wav_path: str,
    n_fft: int = 1024,
) -> Dict[str, float]:
    """Compute Welch PSD band ratios for radio vs studio speech classification."""
    from scipy.signal import welch

    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    audio = np.asarray(wav, dtype=np.float32).flatten()
    if len(audio) < n_fft:
        audio = np.pad(audio, (0, n_fft - len(audio)), mode="constant")

    freqs, psd = welch(audio, fs=sr, nperseg=min(n_fft, len(audio)))
    psd = np.maximum(psd, 1e-18)
    total_power = float(np.sum(psd)) + 1e-18

    band_300_2500_pct = float(np.sum(psd[(freqs >= 300.0) & (freqs <= 2500.0)]) / total_power * 100.0)
    high_freq_3000_pct = float(np.sum(psd[freqs >= 3000.0]) / total_power * 100.0)
    low_freq_300_pct = float(np.sum(psd[freqs < 300.0]) / total_power * 100.0)
    return {
        "band_300_2500_pct": band_300_2500_pct,
        "high_freq_3000_pct": high_freq_3000_pct,
        "low_freq_300_pct": low_freq_300_pct,
    }


def classify_radio_clip(
    wav_path: str,
    text: str = "",
    min_radio_band_pct: float = 62.0,
    max_high_freq_pct: float = 18.0,
    max_low_freq_pct: float = 10.5,
    news_keywords: Tuple[str, ...] = _NEWS_REPORTER_KEYWORDS,
) -> Dict[str, Any]:
    """Classify whether a clip is narrowband radio/field speech vs studio/reporter wideband speech."""
    reasons: List[str] = []
    norm_text = re.sub(r"\s+", " ", str(text or "")).strip()
    low_text = norm_text.lower()

    matched_kw = [kw for kw in news_keywords if kw.lower() in low_text]
    if matched_kw:
        reasons.append(f"news_text:{matched_kw[0]}")

    metrics = {
        "band_300_2500_pct": 0.0,
        "high_freq_3000_pct": 0.0,
        "low_freq_300_pct": 0.0,
    }
    if wav_path and os.path.exists(wav_path):
        metrics = analyze_radio_spectral_profile(wav_path)
        if metrics["high_freq_3000_pct"] > max_high_freq_pct:
            reasons.append(
                f"high_freq>={max_high_freq_pct:.1f}%({metrics['high_freq_3000_pct']:.1f}%)"
            )
        if metrics["band_300_2500_pct"] < min_radio_band_pct:
            reasons.append(
                f"radio_band<{min_radio_band_pct:.1f}%({metrics['band_300_2500_pct']:.1f}%)"
            )
        if metrics["low_freq_300_pct"] > max_low_freq_pct:
            reasons.append(
                f"studio_low_band>{max_low_freq_pct:.1f}%({metrics['low_freq_300_pct']:.1f}%)"
            )

    return {
        "is_radio": len(reasons) == 0,
        "reason": ";".join(reasons),
        **metrics,
    }


def _write_filtered_audit_csv(
    manifest_path: str,
    filtered_items: List[Dict[str, Any]],
) -> Optional[str]:
    """Write excluded studio/news clips into companion <stem>.filtered_studio.csv for auditing."""
    if not filtered_items:
        return None
    audit_path = f"{os.path.splitext(manifest_path)[0]}.filtered_studio.csv"
    os.makedirs(os.path.dirname(os.path.abspath(audit_path)), exist_ok=True)
    fieldnames = [
        "audio_filepath",
        "text",
        "status",
        "filter_reason",
        "band_300_2500_pct",
        "high_freq_3000_pct",
        "low_freq_300_pct",
    ]
    with open(audit_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in filtered_items:
            writer.writerow({
                "audio_filepath": item.get("rel_wav_path") or item.get("audio_filepath", ""),
                "text": item.get("text", ""),
                "status": item.get("status", "filtered_studio_speech"),
                "filter_reason": item.get("filter_reason", ""),
                "band_300_2500_pct": f"{float(item.get('band_300_2500_pct', 0.0)):.2f}",
                "high_freq_3000_pct": f"{float(item.get('high_freq_3000_pct', 0.0)):.2f}",
                "low_freq_300_pct": f"{float(item.get('low_freq_300_pct', 0.0)):.2f}",
            })
    return audit_path


def _apply_radio_only_filter(
    items: List[Dict[str, Any]],
    manifest_path: Optional[str] = None,
    min_radio_band_pct: float = 62.0,
    max_high_freq_pct: float = 18.0,
    max_low_freq_pct: float = 10.5,
    logger: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Classify each clip via PSD + news cues; exclude filtered_studio_speech from eval manifest."""
    kept: List[Dict[str, Any]] = []
    filtered: List[Dict[str, Any]] = []

    for item in items:
        wav_path = str(item.get("wav_path") or item.get("audio_filepath") or "")
        text = str(item.get("text") or "")
        res = classify_radio_clip(
            wav_path=wav_path,
            text=text,
            min_radio_band_pct=min_radio_band_pct,
            max_high_freq_pct=max_high_freq_pct,
            max_low_freq_pct=max_low_freq_pct,
        )
        item["band_300_2500_pct"] = res["band_300_2500_pct"]
        item["high_freq_3000_pct"] = res["high_freq_3000_pct"]
        item["low_freq_300_pct"] = res["low_freq_300_pct"]

        if res["is_radio"] and str(item.get("status") or "") != "filtered_studio_speech":
            kept.append(item)
        else:
            item["status"] = "filtered_studio_speech"
            item["filter_reason"] = res["reason"] or "filtered_studio_speech"
            filtered.append(item)
            if logger:
                rel = item.get("rel_wav_path") or item.get("audio_filepath")
                logger.info(
                    f"  [filtered_studio_speech] {rel} | reason={item['filter_reason']} "
                    f"(300-2.5k={res['band_300_2500_pct']:.1f}%, >=3k={res['high_freq_3000_pct']:.1f}%, <300={res['low_freq_300_pct']:.1f}%)"
                )

    if manifest_path and filtered:
        audit_path = _write_filtered_audit_csv(manifest_path, filtered)
        if logger and audit_path:
            logger.info(
                f"[Filter Audit] 제외된 스튜디오/기자 멘트 {len(filtered)}건 감사 로그 저장: {audit_path}"
            )
    if logger:
        logger.info(
            f"[Radio Filter] 전체 {len(items)}개 중 {len(filtered)}개 제외(filtered_studio_speech), "
            f"순수 무전/전장 클립 {len(kept)}개 유지."
        )
    return kept, filtered


def prune_unused_field_audio(
    manifest_path: str = "data/field_manifest.csv",
    audio_dir: str = "data/field_audio",
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Physically delete .wav files in audio_dir that are not referenced by manifest_path."""
    if logger is None:
        logger = setup_logger("build_field_dataset")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")
    if not os.path.isdir(audio_dir):
        logger.warning(f"Audio directory not found for pruning: {audio_dir}")
        return {"kept_count": 0, "deleted_count": 0, "deleted_files": []}

    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    referenced_norm = set()
    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_fp = (row.get("audio_filepath") or "").strip()
            if not raw_fp:
                continue
            candidates = [
                os.path.abspath(raw_fp),
                os.path.abspath(os.path.join(manifest_dir, raw_fp)),
                os.path.abspath(os.path.join(audio_dir, os.path.basename(raw_fp))),
            ]
            for cand in candidates:
                referenced_norm.add(os.path.normcase(cand))

    kept_files: List[str] = []
    deleted_files: List[str] = []
    for fname in sorted(os.listdir(audio_dir)):
        if not fname.lower().endswith(".wav"):
            continue
        full_path = os.path.abspath(os.path.join(audio_dir, fname))
        if os.path.normcase(full_path) in referenced_norm:
            kept_files.append(full_path)
        else:
            os.remove(full_path)
            rel_del = os.path.join(audio_dir, fname).replace("\\", "/")
            deleted_files.append(rel_del)
            logger.info(f"  [Pruned unused WAV] {rel_del}")

    logger.info(
        f"[Prune Audio] '{audio_dir}' 정리 완료: {len(deleted_files)}개 삭제, "
        f"{len(kept_files)}개 유효 클립 유지."
    )
    return {
        "kept_count": len(kept_files),
        "deleted_count": len(deleted_files),
        "deleted_files": deleted_files,
    }


def clean_field_transcript(text: str) -> str:
    """Strip non-speech tags ([음악], [웃음], [박수]), '>>', parenthetical notes, and excess spaces."""
    s = str(text or "")
    s = re.sub(r"\[[^\]]*\]", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)
    s = s.replace(">>", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^[,;.\s]+", "", s).strip()
    return s


def is_non_speech_or_hallucinated(
    text: str,
    min_korean_chars: int = 3,
) -> Tuple[bool, str]:
    """Return (True, reason) for non-speech noise, OCR symbol garbage, or 4+ repeat hallucinations."""
    cleaned = clean_field_transcript(text)
    if not cleaned:
        return True, "empty_or_non_speech_tags"

    compact = re.sub(r"\s+", "", cleaned)
    # 1. Broken OCR symbols (e.g. '#kA? #기로 시 L거')
    hash_or_sym = re.findall(r"[#@$^&*~|<>\\]", cleaned)
    broken_marks = re.findall(r"[#@$^&*~|<>\\?]", cleaned)
    if hash_or_sym or len(broken_marks) >= 2:
        return True, "ocr_broken_symbols"

    # 2. Single-character/syllable 4+ consecutive repeat hallucination ('아 아 아...', '으아아아아...')
    if re.search(r"([\uAC00-\uD7A3A-Za-z0-9])\1{3,}", compact):
        return True, "char_repeat_hallucination"

    # 3. Repeated short token / infinite ASR loop hallucination
    if re.search(r"(?:^|\s)(\S+)(?:\s+\1){3,}(?:\s|$)", cleaned):
        return True, "token_repeat_hallucination"
    tokens = cleaned.split()
    if len(tokens) >= 8 and (len(set(tokens)) / float(len(tokens))) < 0.28:
        return True, "phrase_loop_hallucination"

    # 4. Require minimum valid Hangul syllables (>= 3)
    korean_chars = re.findall(r"[\uAC00-\uD7A3]", cleaned)
    if len(korean_chars) < min_korean_chars:
        return True, f"too_few_korean_chars({len(korean_chars)}<{min_korean_chars})"

    return False, ""


def strip_repeated_video_watermarks(
    items: List[Dict[str, Any]],
    logger: Optional[Any] = None,
) -> int:
    """Detect and strip fixed title banners and repeated inline channel watermarks per source URL."""
    from collections import Counter, defaultdict

    by_url: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        url = str(item.get("url") or "").strip()
        if url and str(item.get("text") or "").strip():
            by_url[url].append(item)

    modified = 0
    for url, group in by_url.items():
        if len(group) < 2:
            continue

        # 1. Clear static identical full-clip OCR overlay repeated across >=2 clips of same video
        ocr_texts = Counter(
            clean_field_transcript(str(it.get("text") or ""))
            for it in group
            if it.get("status") == "ocr_extracted" and clean_field_transcript(str(it.get("text") or ""))
        )
        static_ocr_banners = {txt for txt, cnt in ocr_texts.items() if cnt >= 2}
        for it in group:
            if it.get("status") == "ocr_extracted":
                cur_clean = clean_field_transcript(str(it.get("text") or ""))
                if cur_clean in static_ocr_banners:
                    if logger:
                        logger.info(
                            f"  [Static OCR Title Removed] {it.get('rel_wav_path')} -> \"{cur_clean}\""
                        )
                    it["text"] = ""
                    it["status"] = "needs_ocr_fallback"
                    modified += 1

        # 2. Detect repeated inline channel watermarks (e.g. token repeating >=2x inside a clip across clips)
        doc_freq: Counter = Counter()
        intra_repeat_tokens = set()
        for it in group:
            cur_clean = clean_field_transcript(str(it.get("text") or ""))
            if not cur_clean:
                continue
            toks = [t for t in cur_clean.split() if len(t) >= 4 and not t.isdigit()]
            tok_counts = Counter(toks)
            for tok, cnt in tok_counts.items():
                doc_freq[tok] += 1
                if cnt >= 2:
                    intra_repeat_tokens.add(tok)

        watermarks = {
            tok
            for tok, df in doc_freq.items()
            if (df >= 2 and tok in intra_repeat_tokens)
            or (df >= 3 and len(group) >= 3 and (df / float(len(group))) >= 0.75)
            or (df >= 2 and tok.startswith(("#", "@")))
        }
        if watermarks:
            for it in group:
                orig = str(it.get("text") or "")
                updated = orig
                for wm in watermarks:
                    updated = re.sub(re.escape(wm), " ", updated)
                updated = clean_field_transcript(updated)
                if updated != clean_field_transcript(orig):
                    if logger:
                        logger.info(
                            f"  [Watermark Stripped] {it.get('rel_wav_path')} | removed={sorted(watermarks)}"
                        )
                    it["text"] = updated
                    modified += 1

    return modified


def _apply_non_speech_filter(
    items: List[Dict[str, Any]],
    min_korean_chars: int = 3,
    logger: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Clean transcripts and filter out non-speech, broken OCR, or hallucinated-repeat clips."""
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for item in items:
        cleaned = clean_field_transcript(str(item.get("text") or ""))
        item["text"] = cleaned
        is_bad, reason = is_non_speech_or_hallucinated(cleaned, min_korean_chars=min_korean_chars)
        if is_bad:
            item["status"] = "filtered_non_speech"
            item["filter_reason"] = reason
            rejected.append(item)
            if logger:
                rel = item.get("rel_wav_path") or item.get("audio_filepath")
                logger.info(f"  [filtered_non_speech] {rel} | reason={reason} | text=\"{cleaned[:40]}\"")
        else:
            kept.append(item)

    if logger and rejected:
        logger.info(
            f"[Sanitize Filter] 비음성/반복환각/OCR오염 {len(rejected)}개 제외, 유효 {len(kept)}개 유지."
        )
    return kept, rejected


def _clean_output_artifacts(
    output_dir: str,
    manifest_path: str,
    logger: Optional[Any] = None,
) -> None:
    """Remove previously built WAVs, manifest CSV, sources JSON, and audit CSV for --clean_build."""
    removed_wavs = 0
    if os.path.isdir(output_dir):
        for fname in os.listdir(output_dir):
            if fname.lower().endswith(".wav"):
                os.remove(os.path.join(output_dir, fname))
                removed_wavs += 1

    for path in (
        manifest_path,
        _sources_json_path(manifest_path),
        f"{os.path.splitext(manifest_path)[0]}.filtered_studio.csv",
    ):
        if os.path.exists(path):
            os.remove(path)

    if logger:
        logger.info(
            f"[Clean Build] 기존 오디오({removed_wavs}개 WAV) 및 매니페스트 초기화 완료. "
            f"clip_001.wav부터 새로 생성합니다."
        )


def enrich_manifest_with_ocr(
    manifest_path: str = "data/field_manifest.csv",
    urls_file: Optional[str] = None,
    input_csv: Optional[str] = None,
    video_cache_dir: str = "data/video_cache",
    ocr_subtitles: bool = True,
    ocr_interval: float = 0.7,
    ocr_crop_top: float = 0.45,
    ocr_crop_bottom: float = 0.92,
    overwrite_all: bool = False,
    prioritize_ocr: bool = True,
    min_korean_chars: int = 3,
    filter_radio_only: bool = False,
    min_radio_band_pct: float = 62.0,
    max_high_freq_pct: float = 18.0,
    max_low_freq_pct: float = 10.5,
    prune_audio: bool = False,
    audio_dir: str = "data/field_audio",
    ocr_reader: Optional[Any] = None,
    video_fetcher: Optional[Callable[[str, str, int], str]] = None,
    frame_sampler: Optional[Callable[[str, float, float, float], List[Tuple[float, np.ndarray]]]] = None,
    playlist_expander: Optional[Callable[[str], List[str]]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Enrich/filter existing field_manifest.csv via screen-subtitle OCR and/or radio PSD filtering."""
    if logger is None:
        logger = setup_logger("build_field_dataset")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest CSV not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = [
            {
                "audio_filepath": (r.get("audio_filepath") or "").strip(),
                "text": (r.get("text") or "").strip(),
                "status": (r.get("status") or "").strip() or "needs_manual_text",
            }
            for r in csv.DictReader(f)
            if (r.get("audio_filepath") or "").strip()
        ]

    if not rows:
        logger.warning(f"No rows found in manifest: {manifest_path}")
        return []

    if ocr_subtitles and ocr_reader is None:
        ok, err_msg = check_ocr_dependencies()
        if not ok:
            raise RuntimeError(err_msg)
        ocr_reader = create_easyocr_reader(languages=["ko", "en"])

    sources_meta = _load_sources_metadata(manifest_path)

    # Secondary lookup from input_csv by positional clip index (when --urls_file is not used)
    csv_rows_lookup: Dict[int, Dict[str, str]] = {}
    if not urls_file and input_csv and os.path.exists(input_csv):
        try:
            for c_idx, c_row in enumerate(load_clips_csv(input_csv), start=1):
                c_url = str(c_row.get("url") or "").strip()
                if c_url and not _is_placeholder_url(c_url):
                    csv_rows_lookup[c_idx] = c_row
        except Exception:
            pass

    items: List[Dict[str, Any]] = []
    needs_url_resolution: List[Dict[str, Any]] = []
    yt_dlp_cmd: Optional[List[str]] = None
    ffmpeg_bin: Optional[str] = None

    def _ensure_video_for_url(url: str, v_idx: int) -> str:
        nonlocal yt_dlp_cmd, ffmpeg_bin
        if video_fetcher is not None:
            return video_fetcher(url, video_cache_dir, v_idx)
        if yt_dlp_cmd is None:
            yt_dlp_cmd, ffmpeg_bin = check_dependencies(require_ffmpeg=True)
        assert yt_dlp_cmd is not None
        return _download_source_video(
            yt_dlp_cmd=yt_dlp_cmd,
            url=url,
            cache_dir=video_cache_dir,
            idx=v_idx,
            logger=logger,
        )

    url_to_video: Dict[str, str] = {}
    for idx, row in enumerate(rows, start=1):
        rel_path = row["audio_filepath"].replace("\\", "/")
        item: Dict[str, Any] = {
            "wav_path": rel_path,
            "rel_wav_path": rel_path,
            "audio_filepath": rel_path,
            "text": row["text"],
            "status": row["status"],
        }
        # Pre-check studio/reporter filter before expensive video downloads/OCR
        if filter_radio_only:
            pre_res = classify_radio_clip(
                wav_path=rel_path,
                text=row["text"],
                min_radio_band_pct=min_radio_band_pct,
                max_high_freq_pct=max_high_freq_pct,
                max_low_freq_pct=max_low_freq_pct,
            )
            if not pre_res["is_radio"]:
                item["status"] = "filtered_studio_speech"
                item["filter_reason"] = pre_res["reason"]

        is_target = (
            ocr_subtitles
            and item["status"] != "filtered_studio_speech"
            and (
                overwrite_all
                or (item["status"] != "manual_ok" if prioritize_ocr else item["status"] not in ("subtitle_ok", "manual_ok"))
                or not item["text"]
            )
        )

        meta = sources_meta.get(rel_path)
        if meta and meta.get("url") and meta.get("start") is not None and meta.get("end") is not None:
            item["url"] = meta["url"]
            item["start"] = float(meta["start"])
            item["end"] = float(meta["end"])
            v_path = meta.get("video_path")
            if v_path and os.path.exists(v_path):
                item["video_path"] = v_path
            elif is_target:
                if item["url"] not in url_to_video:
                    url_to_video[item["url"]] = _ensure_video_for_url(item["url"], len(url_to_video) + 1)
                item["video_path"] = url_to_video[item["url"]]
        elif is_target and csv_rows_lookup:
            match_num = re.search(r"(\d+)\.wav$", rel_path)
            clip_num = int(match_num.group(1)) if match_num else idx
            c_row = csv_rows_lookup.get(clip_num)
            if c_row and c_row.get("url"):
                item["url"] = c_row["url"]
                item["start"] = parse_timestamp_seconds(c_row["start"])
                item["end"] = parse_timestamp_seconds(c_row["end"])
                if item["url"] not in url_to_video:
                    url_to_video[item["url"]] = _ensure_video_for_url(item["url"], len(url_to_video) + 1)
                item["video_path"] = url_to_video[item["url"]]

        if is_target and not item.get("video_path"):
            needs_url_resolution.append(item)
        items.append(item)

    # Fallback: resolve provenance by correlating clips against URLs from --urls_file / data/urls.txt
    resolved_urls_file = urls_file or ("data/urls.txt" if os.path.exists("data/urls.txt") else None)
    if needs_url_resolution and resolved_urls_file and os.path.exists(resolved_urls_file):
        raw_urls = load_urls_file(resolved_urls_file)
        if raw_urls:
            if video_fetcher is None and yt_dlp_cmd is None:
                yt_dlp_cmd, ffmpeg_bin = check_dependencies(require_ffmpeg=True)
            expanded_urls = expand_playlist_urls(
                raw_urls,
                yt_dlp_cmd=yt_dlp_cmd,
                playlist_expander=playlist_expander,
                logger=logger,
            )
            if ffmpeg_bin is None:
                ffmpeg_bin = shutil.which("ffmpeg")
            if expanded_urls and ffmpeg_bin is not None:
                logger.info(
                    f"[OCR Provenance] 매니페스트에 원본 타임스탬프 메타데이터가 없는 "
                    f"{len(needs_url_resolution)}개 클립의 원본 구간을 '{resolved_urls_file}' 기반으로 매칭합니다..."
                )
                video_tracks: List[Dict[str, Any]] = []
                with tempfile.TemporaryDirectory() as tmp_dir:
                    for v_idx, url in enumerate(expanded_urls, start=1):
                        v_path = url_to_video.get(url) or _ensure_video_for_url(url, v_idx)
                        url_to_video[url] = v_path
                        wav_tmp = os.path.join(tmp_dir, f"vid_{v_idx:03d}.wav")
                        _convert_to_full_wav(ffmpeg_bin, v_path, wav_tmp, sample_rate=16000)
                        vid_wav, v_sr = sf.read(wav_tmp, dtype="float32")
                        if vid_wav.ndim > 1:
                            vid_wav = np.mean(vid_wav, axis=1)
                        ds = vid_wav[::8].astype(np.float64)
                        ds -= float(np.mean(ds))
                        video_tracks.append({
                            "url": url,
                            "video_path": v_path,
                            "audio_ds": ds,
                            "duration_sec": len(vid_wav) / float(v_sr),
                        })

                for item in needs_url_resolution:
                    matched = _locate_clip_in_videos(item["wav_path"], video_tracks)
                    if matched:
                        m_url, m_vpath, m_start, m_end = matched
                        item["url"] = m_url
                        item["video_path"] = m_vpath
                        item["start"] = m_start
                        item["end"] = m_end

    if ocr_subtitles:
        ocr_candidates = [it for it in items if it.get("status") != "filtered_studio_speech"]
        _apply_ocr_subtitles(
            items=ocr_candidates,
            ocr_reader=ocr_reader,
            interval_sec=ocr_interval,
            crop_top_ratio=ocr_crop_top,
            crop_bottom_ratio=ocr_crop_bottom,
            overwrite_all=overwrite_all,
            prioritize_ocr=prioritize_ocr,
            min_korean_chars=min_korean_chars,
            frame_sampler=frame_sampler,
            logger=logger,
        )

    final_items = items
    if filter_radio_only:
        final_items, _ = _apply_radio_only_filter(
            items=items,
            manifest_path=manifest_path,
            min_radio_band_pct=min_radio_band_pct,
            max_high_freq_pct=max_high_freq_pct,
            max_low_freq_pct=max_low_freq_pct,
            logger=logger,
        )

    manifest_entries = [
        {
            "audio_filepath": item["rel_wav_path"],
            "text": item["text"],
            "status": item["status"],
        }
        for item in final_items
    ]
    _write_field_manifest(manifest_path, manifest_entries)
    _save_sources_metadata(manifest_path, items)
    if prune_audio:
        prune_unused_field_audio(manifest_path=manifest_path, audio_dir=audio_dir, logger=logger)
    logger.info(
        f"Manifest updated: {manifest_path} ({len(manifest_entries)} radio clip(s) saved)."
    )
    return manifest_entries


def _slice_full_audio_to_clips(
    wav_array: np.ndarray,
    sample_rate: int,
    segments: List[Tuple[float, float]],
    output_dir: str,
    start_clip_idx: int,
    skip_existing: bool,
    logger: Any,
) -> List[Dict[str, Any]]:
    """Save detected speech intervals as 16kHz Mono PCM16 WAV files and return item dicts."""
    created: List[Dict[str, Any]] = []
    clip_idx = start_clip_idx
    total_samples = len(wav_array)

    for s_sec, e_sec in segments:
        clip_name = f"clip_{clip_idx:03d}.wav"
        out_wav_path = os.path.join(output_dir, clip_name)
        rel_wav_path = out_wav_path.replace("\\", "/")

        if skip_existing and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 44:
            logger.info(f"Skipping existing segmented clip: {rel_wav_path}")
        else:
            s_sample = max(0, int(round(s_sec * sample_rate)))
            e_sample = min(total_samples, int(round(e_sec * sample_rate)))
            chunk = np.asarray(wav_array[s_sample:e_sample], dtype=np.float32)
            sf.write(out_wav_path, chunk, sample_rate, subtype="PCM_16")
            logger.info(
                f"Saved auto-segmented clip {rel_wav_path} "
                f"({s_sec:.2f}s -> {e_sec:.2f}s, {e_sec - s_sec:.2f}s, {sample_rate}Hz Mono PCM16)"
            )

        created.append({
            "wav_path": out_wav_path,
            "rel_wav_path": rel_wav_path,
            "start": float(s_sec),
            "end": float(e_sec),
            "text": "",
            "status": "needs_transcription",
        })
        clip_idx += 1

    return created


def build_from_urls(
    urls: List[str],
    output_dir: str = "data/field_audio",
    manifest_path: str = "data/field_manifest.csv",
    sample_rate: int = 16000,
    skip_existing: bool = False,
    auto_segment: bool = True,
    auto_transcribe: bool = False,
    remove_bgm: bool = False,
    demucs_model: str = "htdemucs",
    sub_lang: str = "ko",
    min_sec: float = 3.0,
    max_sec: float = 10.0,
    max_clips: Optional[int] = None,
    asr_model_id: str = "Qwen/Qwen3-ASR-1.7B-hf",
    asr_model_family: Optional[str] = None,
    language: str = "Korean",
    use_4bit: Optional[bool] = None,
    transcriber: Optional[Callable[[str], str]] = None,
    audio_fetcher: Optional[Callable[[str, str, int], Tuple[np.ndarray, int]]] = None,
    subtitle_fetcher: Optional[Callable[[str, str], Optional[str]]] = None,
    playlist_expander: Optional[Callable[[str], List[str]]] = None,
    ocr_subtitles: bool = False,
    video_cache_dir: str = "data/video_cache",
    ocr_interval: float = 0.7,
    ocr_crop_top: float = 0.45,
    ocr_crop_bottom: float = 0.92,
    ocr_overwrite_all: bool = False,
    ocr_reader: Optional[Any] = None,
    video_fetcher: Optional[Callable[[str, str, int], str]] = None,
    frame_sampler: Optional[Callable[[str, float, float, float], List[Tuple[float, np.ndarray]]]] = None,
    filter_radio_only: bool = False,
    min_radio_band_pct: float = 62.0,
    max_high_freq_pct: float = 18.0,
    max_low_freq_pct: float = 10.5,
    prune_audio: bool = False,
    clean_build: bool = False,
    sanitize_text: bool = True,
    min_korean_chars: int = 3,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Batch-process regular YouTube, Shorts, and Playlist URLs into field WAVs & manifest."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    if not urls:
        raise ValueError("No valid URLs found to process.")

    if clean_build:
        _clean_output_artifacts(output_dir=output_dir, manifest_path=manifest_path, logger=logger)

    if ocr_subtitles and ocr_reader is None:
        ok, err_msg = check_ocr_dependencies()
        if not ok:
            raise RuntimeError(err_msg)
        ocr_reader = create_easyocr_reader(languages=["ko", "en"])

    yt_dlp_cmd: Optional[List[str]] = None
    ffmpeg_bin: Optional[str] = None
    if audio_fetcher is None or (ocr_subtitles and video_fetcher is None):
        yt_dlp_cmd, ffmpeg_bin = check_dependencies(require_ffmpeg=True)

    urls = expand_playlist_urls(
        urls,
        yt_dlp_cmd=yt_dlp_cmd,
        playlist_expander=playlist_expander,
        logger=logger,
    )
    if not urls:
        raise ValueError("No video URLs found after expanding playlist(s).")

    os.makedirs(output_dir, exist_ok=True)
    processed_clips: List[Dict[str, Any]] = []
    per_video_sub_counts: List[Tuple[str, int, str]] = []
    next_clip_idx = 1

    with tempfile.TemporaryDirectory() as tmp_dir:
        for u_idx, url in enumerate(urls, start=1):
            logger.info(f"\n=== [{u_idx}/{len(urls)}] Processing URL: {url} ===")

            # 1. Try Korean subtitles first
            sub_dir = os.path.join(tmp_dir, f"sub_{u_idx}")
            os.makedirs(sub_dir, exist_ok=True)
            if subtitle_fetcher is not None:
                sub_path = subtitle_fetcher(url, sub_dir)
            elif yt_dlp_cmd is not None:
                sub_path = _download_subtitles_for_url(
                    yt_dlp_cmd=yt_dlp_cmd,
                    url=url,
                    dest_dir=sub_dir,
                    sub_lang=sub_lang,
                    logger=logger,
                )
            else:
                sub_path = None

            sub_segments: List[Dict[str, Any]] = []
            if sub_path and os.path.exists(sub_path):
                with open(sub_path, "r", encoding="utf-8-sig") as f:
                    cues = parse_subtitle_cues(f.read())
                sub_segments = merge_subtitle_segments(
                    cues, min_duration=min_sec, max_duration=max_sec
                )
                if max_clips is not None and max_clips > 0:
                    sub_segments = sub_segments[:max_clips]

            # 2. Load/download full 16kHz Mono PCM16 WAV (and cached video when OCR is enabled)
            if not sub_segments and not auto_segment:
                logger.warning(
                    f"No '{sub_lang}' subtitle segments found for '{url}'. "
                    f"(--auto_segment 옵션 사용 시 오디오 에너지 기반 자동 분할 가능) Skipping."
                )
                continue

            cached_video_path: Optional[str] = None
            if ocr_subtitles:
                if video_fetcher is not None:
                    cached_video_path = video_fetcher(url, video_cache_dir, u_idx)
                elif yt_dlp_cmd is not None:
                    cached_video_path = _download_source_video(
                        yt_dlp_cmd=yt_dlp_cmd,
                        url=url,
                        cache_dir=video_cache_dir,
                        idx=u_idx,
                        logger=logger,
                    )

            full_wav_path = os.path.join(tmp_dir, f"full_{u_idx:03d}.wav")
            if audio_fetcher is not None:
                wav_array, sr = audio_fetcher(url, tmp_dir, u_idx)
                if remove_bgm:
                    sf.write(full_wav_path, np.asarray(wav_array, dtype=np.float32), sr, subtype="PCM_16")
            else:
                assert yt_dlp_cmd is not None and ffmpeg_bin is not None
                raw_media_path = cached_video_path or _download_source_audio(
                    yt_dlp_cmd=yt_dlp_cmd,
                    url=url,
                    dest_dir=tmp_dir,
                    idx=u_idx,
                    logger=logger,
                )
                _convert_to_full_wav(
                    ffmpeg_bin=ffmpeg_bin,
                    src_audio_path=raw_media_path,
                    out_wav_path=full_wav_path,
                    sample_rate=sample_rate,
                )
                wav_array, sr = sf.read(full_wav_path, dtype="float32")
                if wav_array.ndim > 1:
                    wav_array = np.mean(wav_array, axis=1)

            if remove_bgm:
                demucs_work = os.path.join(tmp_dir, f"demucs_{u_idx}")
                vocals_out = os.path.join(tmp_dir, f"vocals_{u_idx:03d}.wav")
                clean_path, used_demucs = separate_vocals_with_demucs(
                    input_wav=full_wav_path,
                    output_wav=vocals_out,
                    work_dir=demucs_work,
                    model_name=demucs_model,
                    sample_rate=sr,
                    ffmpeg_bin=ffmpeg_bin,
                    logger=logger,
                    selective_bgm_guard=True,
                )
                if used_demucs:
                    wav_array, sr = sf.read(clean_path, dtype="float32")
                    if wav_array.ndim > 1:
                        wav_array = np.mean(wav_array, axis=1)

            if sub_segments:
                logger.info(
                    f"[Priority 2 Candidate - YouTube Subtitle] Found {len(sub_segments)} subtitle segment(s) ({min_sec:g}~{max_sec:g}s) for '{url}'."
                )
                per_video_sub_counts.append((url, len(sub_segments), "subtitle_ok"))
                total_samples = len(wav_array)
                for seg in sub_segments:
                    clip_name = f"clip_{next_clip_idx:03d}.wav"
                    out_wav_path = os.path.join(output_dir, clip_name)
                    rel_wav_path = out_wav_path.replace("\\", "/")

                    if not (skip_existing and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 44):
                        s_sample = max(0, int(round(float(seg["start"]) * sr)))
                        e_sample = min(total_samples, int(round(float(seg["end"]) * sr)))
                        chunk = np.asarray(wav_array[s_sample:e_sample], dtype=np.float32)
                        sf.write(out_wav_path, chunk, sr, subtype="PCM_16")
                        logger.info(f"Saved subtitle clip {rel_wav_path} -> \"{seg['text']}\"")

                    processed_clips.append({
                        "wav_path": out_wav_path,
                        "rel_wav_path": rel_wav_path,
                        "url": url,
                        "video_path": cached_video_path,
                        "start": float(seg["start"]),
                        "end": float(seg["end"]),
                        "text": seg["text"],
                        "status": "subtitle_ok",
                    })
                    next_clip_idx += 1
            else:
                logger.info(
                    f"No '{sub_lang}' subtitles available; running energy-based VAD segmentation (--auto_segment)..."
                )
                per_video_sub_counts.append((url, 0, "auto_segment"))
                vad_segments = detect_speech_segments(
                    wav_array,
                    sample_rate=sr,
                    min_chunk_sec=min_sec,
                    max_chunk_sec=max_sec,
                )
                if max_clips is not None and max_clips > 0:
                    vad_segments = vad_segments[:max_clips]
                logger.info(
                    f"Detected {len(vad_segments)} valid speech chunk(s) (3~10s) from '{url}'."
                )
                seg_items = _slice_full_audio_to_clips(
                    wav_array=wav_array,
                    sample_rate=sr,
                    segments=vad_segments,
                    output_dir=output_dir,
                    start_clip_idx=next_clip_idx,
                    skip_existing=skip_existing,
                    logger=logger,
                )
                for seg_item in seg_items:
                    seg_item["url"] = url
                    seg_item["video_path"] = cached_video_path
                processed_clips.extend(seg_items)
                next_clip_idx += len(seg_items)

    # 3. Priority 1: Screen Hard-Sub OCR across ALL clips (falls back to Priority 2 subtitle_ok or Priority 3 ASR)
    if ocr_subtitles:
        _apply_ocr_subtitles(
            items=processed_clips,
            ocr_reader=ocr_reader,
            interval_sec=ocr_interval,
            crop_top_ratio=ocr_crop_top,
            crop_bottom_ratio=ocr_crop_bottom,
            overwrite_all=ocr_overwrite_all,
            prioritize_ocr=True,
            min_korean_chars=min_korean_chars,
            frame_sampler=frame_sampler,
            logger=logger,
        )

    # 4. AI Draft Transcription for clips still lacking text
    if auto_transcribe:
        drafted = _apply_auto_transcription(
            items=processed_clips,
            asr_model_id=asr_model_id,
            asr_model_family=asr_model_family,
            language=language,
            use_4bit=use_4bit,
            transcriber=transcriber,
            logger=logger,
        )
        if drafted:
            logger.info(
                f"\n[검수 안내] AI 초안 전사 {drafted}건이 '{manifest_path}'에 "
                f"`status=ai_draft_needs_review` 상태로 저장됩니다.\n"
                f"           '{manifest_path}' 파일을 열어 오타만 수정한 뒤 평가를 진행해 주세요."
            )
    else:
        for item in processed_clips:
            if not item["text"]:
                item["status"] = "needs_manual_text"

    # 5. Clean tags, strip repeated channel watermarks, and drop non-speech / hallucination clips
    final_clips = processed_clips
    auto_pruned_needed = False
    if sanitize_text:
        strip_repeated_video_watermarks(processed_clips, logger=logger)
        has_auto_text = bool(auto_transcribe or ocr_subtitles)
        sanitize_targets = (
            processed_clips
            if has_auto_text
            else [it for it in processed_clips if str(it.get("text") or "").strip()]
        )
        kept_sanitized, rejected_sanitized = _apply_non_speech_filter(
            items=sanitize_targets,
            min_korean_chars=min_korean_chars,
            logger=logger,
        )
        rejected_ids = {id(it) for it in rejected_sanitized}
        final_clips = [it for it in processed_clips if id(it) not in rejected_ids]
        if rejected_sanitized:
            auto_pruned_needed = True

    if filter_radio_only:
        final_clips, filtered_studio = _apply_radio_only_filter(
            items=final_clips,
            manifest_path=manifest_path,
            min_radio_band_pct=min_radio_band_pct,
            max_high_freq_pct=max_high_freq_pct,
            max_low_freq_pct=max_low_freq_pct,
            logger=logger,
        )
        if filtered_studio:
            auto_pruned_needed = True

    manifest_entries = [
        {
            "audio_filepath": item["rel_wav_path"],
            "text": item["text"],
            "status": item["status"],
        }
        for item in final_clips
    ]
    _write_field_manifest(manifest_path, manifest_entries)
    _save_sources_metadata(manifest_path, final_clips)
    if prune_audio or auto_pruned_needed:
        prune_unused_field_audio(manifest_path=manifest_path, audio_dir=output_dir, logger=logger)
    if per_video_sub_counts:
        logger.info("\n[Per-Video Extraction Summary (Priority: 1.OCR -> 2.YouTube Sub -> 3.ASR)]")
        for v_url, sub_cnt, mode in per_video_sub_counts:
            kept_for_url = sum(1 for it in final_clips if it.get("url") == v_url)
            ocr_kept = sum(
                1 for it in final_clips
                if it.get("url") == v_url and it.get("status") == "ocr_extracted"
            )
            sub_kept = sum(
                1 for it in final_clips
                if it.get("url") == v_url and it.get("status") == "subtitle_ok"
            )
            asr_kept = sum(
                1 for it in final_clips
                if it.get("url") == v_url and it.get("status") == "ai_draft_needs_review"
            )
            logger.info(
                f"  - {v_url}: ocr_extracted={ocr_kept} | subtitle_ok={sub_kept} (raw_sub={sub_cnt}) | "
                f"ai_draft={asr_kept} | total_kept={kept_for_url} ({mode})"
            )
    logger.info(
        f"Manifest saved: {manifest_path} ({len(manifest_entries)} clip(s))."
    )
    return manifest_entries


def build_field_dataset(
    input_csv: str = "data/youtube_clips_template.csv",
    output_dir: str = "data/field_audio",
    manifest_path: str = "data/field_manifest.csv",
    sample_rate: int = 16000,
    skip_existing: bool = False,
    auto_transcribe: bool = False,
    remove_bgm: bool = False,
    demucs_model: str = "htdemucs",
    asr_model_id: str = "Qwen/Qwen3-ASR-1.7B-hf",
    asr_model_family: Optional[str] = None,
    language: str = "Korean",
    use_4bit: Optional[bool] = None,
    transcriber: Optional[Callable[[str], str]] = None,
    ocr_subtitles: bool = False,
    video_cache_dir: str = "data/video_cache",
    ocr_interval: float = 0.7,
    ocr_crop_top: float = 0.45,
    ocr_crop_bottom: float = 0.92,
    ocr_overwrite_all: bool = False,
    ocr_reader: Optional[Any] = None,
    frame_sampler: Optional[Callable[[str, float, float, float], List[Tuple[float, np.ndarray]]]] = None,
    filter_radio_only: bool = False,
    min_radio_band_pct: float = 62.0,
    max_high_freq_pct: float = 18.0,
    max_low_freq_pct: float = 10.5,
    prune_audio: bool = False,
    clean_build: bool = False,
    min_korean_chars: int = 3,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Download, trim, optionally OCR / AI-draft-transcribe CSV clips, and build field_manifest.csv."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    if clean_build:
        _clean_output_artifacts(output_dir=output_dir, manifest_path=manifest_path, logger=logger)

    rows = load_clips_csv(input_csv)
    if not rows:
        raise ValueError(f"No clip rows found in '{input_csv}'.")

    if ocr_subtitles and ocr_reader is None:
        ok, err_msg = check_ocr_dependencies()
        if not ok:
            raise RuntimeError(err_msg)
        ocr_reader = create_easyocr_reader(languages=["ko", "en"])

    yt_dlp_cmd, ffmpeg_bin = check_dependencies(require_ffmpeg=True)
    assert ffmpeg_bin is not None
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)

    processed_clips: List[Dict[str, Any]] = []
    downloaded_cache: Dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, row in enumerate(rows, start=1):
            url = row["url"]
            text = row["text"]
            if not url:
                logger.warning(f"[Row {idx}] Empty url. Skipping.")
                continue
            if _is_placeholder_url(url):
                logger.warning(
                    f"[Row {idx}] Placeholder URL detected ('{url}'). "
                    f"실제 YouTube URL로 교체한 뒤 다시 실행해 주세요."
                )
                continue
            if not text and not auto_transcribe and not ocr_subtitles:
                logger.warning(
                    f"[Row {idx}] Empty text. (--ocr_subtitles 또는 --auto_transcribe 옵션 사용 가능) Skipping."
                )
                continue

            start_sec = parse_timestamp_seconds(row["start"])
            end_sec = parse_timestamp_seconds(row["end"])

            clip_name = f"clip_{idx:03d}.wav"
            out_wav_path = os.path.join(output_dir, clip_name)
            rel_wav_path = out_wav_path.replace("\\", "/")

            if ocr_subtitles and url not in downloaded_cache:
                downloaded_cache[url] = _download_source_video(
                    yt_dlp_cmd=yt_dlp_cmd,
                    url=url,
                    cache_dir=video_cache_dir,
                    idx=len(downloaded_cache) + 1,
                    logger=logger,
                )

            if skip_existing and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 44:
                logger.info(f"[{idx}/{len(rows)}] Skipping existing clip: {rel_wav_path}")
            else:
                if url not in downloaded_cache:
                    downloaded_cache[url] = _download_source_audio(
                        yt_dlp_cmd=yt_dlp_cmd,
                        url=url,
                        dest_dir=tmp_dir,
                        idx=len(downloaded_cache) + 1,
                        logger=logger,
                    )

                _trim_and_convert_wav(
                    ffmpeg_bin=ffmpeg_bin,
                    src_audio_path=downloaded_cache[url],
                    out_wav_path=out_wav_path,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    sample_rate=sample_rate,
                )
                if remove_bgm:
                    demucs_work = os.path.join(tmp_dir, f"demucs_clip_{idx}")
                    vocals_out = os.path.join(tmp_dir, f"vocals_clip_{idx:03d}.wav")
                    clean_path, used_demucs = separate_vocals_with_demucs(
                        input_wav=out_wav_path,
                        output_wav=vocals_out,
                        work_dir=demucs_work,
                        model_name=demucs_model,
                        sample_rate=sample_rate,
                        ffmpeg_bin=ffmpeg_bin,
                        logger=logger,
                        selective_bgm_guard=True,
                    )
                    if used_demucs:
                        shutil.copy2(clean_path, out_wav_path)
                logger.info(
                    f"[{idx}/{len(rows)}] Saved {rel_wav_path} "
                    f"({start_sec:.2f}s -> {end_sec:.2f}s, {sample_rate}Hz Mono PCM16)"
                )

            processed_clips.append({
                "row_index": idx - 1,
                "wav_path": out_wav_path,
                "rel_wav_path": rel_wav_path,
                "url": url,
                "video_path": downloaded_cache.get(url) if ocr_subtitles else None,
                "start": float(start_sec),
                "end": float(end_sec),
                "text": text,
                "status": "manual_ok" if text else "needs_transcription",
            })

    if ocr_subtitles:
        ocr_count = _apply_ocr_subtitles(
            items=processed_clips,
            ocr_reader=ocr_reader,
            interval_sec=ocr_interval,
            crop_top_ratio=ocr_crop_top,
            crop_bottom_ratio=ocr_crop_bottom,
            overwrite_all=ocr_overwrite_all,
            frame_sampler=frame_sampler,
            logger=logger,
        )
        if ocr_count:
            for item in processed_clips:
                if item["status"] == "ocr_extracted":
                    rows[item["row_index"]]["text"] = item["text"]
            write_clips_csv(input_csv, rows)

    if auto_transcribe:
        drafted_count = _apply_auto_transcription(
            items=processed_clips,
            asr_model_id=asr_model_id,
            asr_model_family=asr_model_family,
            language=language,
            use_4bit=use_4bit,
            transcriber=transcriber,
            logger=logger,
        )
        if drafted_count:
            for item in processed_clips:
                if item["status"] == "ai_draft_needs_review":
                    rows[item["row_index"]]["text"] = item["text"]
            write_clips_csv(input_csv, rows)
            logger.info(
                f"\n[검수 안내] AI 초안 전사 {drafted_count}건이 '{input_csv}' 및 '{manifest_path}'에 저장되었습니다.\n"
                f"           오타만 수정한 뒤 `python src/build_field_dataset.py --input_csv {input_csv} --skip_existing`를 "
                f"실행하면 오디오 재다운로드 없이 '{manifest_path}'가 갱신됩니다."
            )

    final_clips = [item for item in processed_clips if item["text"]]
    if filter_radio_only:
        final_clips, _ = _apply_radio_only_filter(
            items=final_clips,
            manifest_path=manifest_path,
            min_radio_band_pct=min_radio_band_pct,
            max_high_freq_pct=max_high_freq_pct,
            max_low_freq_pct=max_low_freq_pct,
            logger=logger,
        )

    manifest_entries = [
        {
            "audio_filepath": item["rel_wav_path"],
            "text": item["text"],
            "status": item["status"],
        }
        for item in final_clips
    ]
    _write_field_manifest(manifest_path, manifest_entries)
    _save_sources_metadata(manifest_path, processed_clips)
    if prune_audio:
        prune_unused_field_audio(manifest_path=manifest_path, audio_dir=output_dir, logger=logger)

    logger.info(
        f"Manifest saved: {manifest_path} ({len(manifest_entries)} clip(s) ready for eval_robustness.py --mode custom)"
    )
    return manifest_entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build custom battlefield/radio WAV dataset & manifest from YouTube / Shorts clips"
    )
    parser.add_argument(
        "--urls_file",
        type=str,
        default=None,
        help="Path to text file containing YouTube / Shorts URLs (one URL per line, e.g. data/urls.txt)",
    )
    parser.add_argument(
        "--extract_from_url",
        type=str,
        default=None,
        help="Single YouTube / Shorts URL to extract candidate rows (or audio chunks with --auto_segment)",
    )
    parser.add_argument(
        "--auto_segment",
        action="store_true",
        help="Automatically split subtitle-less audio into 3~10s speech chunks via RMS energy threshold",
    )
    parser.add_argument(
        "--remove_bgm",
        action="store_true",
        help="Isolate vocals using Demucs (--two-stems=vocals) to strip background music before saving 16kHz PCM16 WAV",
    )
    parser.add_argument(
        "--demucs_model",
        type=str,
        default="htdemucs",
        help="Demucs model name for --remove_bgm (default: htdemucs)",
    )
    parser.add_argument(
        "--sub_lang",
        type=str,
        default="ko,ko-KR,ko.*",
        help="Subtitle language code pattern (default: ko,ko-KR,ko.*)",
    )
    parser.add_argument("--min_sec", type=float, default=3.0, help="Min candidate clip length in seconds")
    parser.add_argument("--max_sec", type=float, default=10.0, help="Max candidate clip length in seconds")
    parser.add_argument("--max_clips", type=int, default=None, help="Optional cap on extracted clips per URL")
    parser.add_argument(
        "--input_csv",
        type=str,
        default="data/youtube_clips_template.csv",
        help="Input CSV with columns: url,start,end,text",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/field_audio",
        help="Output directory for 16kHz Mono PCM16 WAV clips",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default="data/field_manifest.csv",
        help="Output manifest CSV path (audio_filepath,text,status)",
    )
    parser.add_argument("--sample_rate", type=int, default=16000, help="Target sample rate (Hz)")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip downloading/trimming if target clip WAV already exists",
    )
    parser.add_argument(
        "--auto_transcribe",
        action="store_true",
        help="Auto-fill empty 'text' clips using ASR model and mark status='ai_draft_needs_review'",
    )
    parser.add_argument(
        "--asr_model_id",
        type=str,
        default="Qwen/Qwen3-ASR-1.7B-hf",
        help="ASR model ID for --auto_transcribe (default: Qwen/Qwen3-ASR-1.7B-hf)",
    )
    parser.add_argument(
        "--asr_model_family",
        type=str,
        default=None,
        help="Optional model family override for --auto_transcribe ('qwen3_asr' or 'whisper')",
    )
    parser.add_argument("--language", type=str, default="Korean", help="Language for --auto_transcribe")
    parser.add_argument(
        "--use_4bit",
        action="store_true",
        default=None,
        help="Force 4-bit QLoRA quantization for --auto_transcribe (auto-enabled on CUDA if available)",
    )
    parser.add_argument(
        "--ocr_subtitles",
        action="store_true",
        help="Extract hardcoded screen subtitles (45%%~92%% frame region) via EasyOCR + OpenCV as Priority 1",
    )
    parser.add_argument(
        "--enrich_manifest",
        type=str,
        default=None,
        help="Existing field_manifest.csv path to enrich/filter with screen OCR and/or --filter_radio_only",
    )
    parser.add_argument(
        "--video_cache_dir",
        type=str,
        default="data/video_cache",
        help="Directory to cache downloaded MP4 videos for OCR reuse (default: data/video_cache)",
    )
    parser.add_argument(
        "--ocr_interval",
        type=float,
        default=0.7,
        help="Frame sampling interval in seconds for --ocr_subtitles (default: 0.7)",
    )
    parser.add_argument(
        "--ocr_crop_top",
        type=float,
        default=0.45,
        help="Top height ratio for subtitle crop (default: 0.45)",
    )
    parser.add_argument(
        "--ocr_crop_bottom",
        type=float,
        default=0.92,
        help="Bottom height ratio for bottom subtitle crop (default: 0.92)",
    )
    parser.add_argument(
        "--ocr_overwrite_all",
        action="store_true",
        help="Run OCR on all rows (including existing subtitle_ok/manual_ok) during enrichment/build",
    )
    parser.add_argument(
        "--filter_radio_only",
        action="store_true",
        help="Filter out clean/wideband studio news/anchor clips via Welch PSD and news cues (status='filtered_studio_speech')",
    )
    parser.add_argument(
        "--min_radio_band_pct",
        type=float,
        default=62.0,
        help="Minimum 300~2500Hz energy percentage required to keep a clip under --filter_radio_only (default: 62.0)",
    )
    parser.add_argument(
        "--max_high_freq_pct",
        type=float,
        default=18.0,
        help="Maximum >=3000Hz energy percentage allowed under --filter_radio_only (default: 18.0)",
    )
    parser.add_argument(
        "--max_low_freq_pct",
        type=float,
        default=10.5,
        help="Maximum <300Hz low-band studio fundamental energy percentage allowed under --filter_radio_only (default: 10.5)",
    )
    parser.add_argument(
        "--prune_audio",
        action="store_true",
        help="Physically delete unused .wav files in --output_dir not listed in --manifest_path",
    )
    parser.add_argument(
        "--clean_build",
        action="store_true",
        help="Clear existing field_audio/*.wav and field_manifest.csv before rebuilding from clip_001.wav",
    )
    parser.add_argument(
        "--min_korean_chars",
        type=int,
        default=3,
        help="Minimum valid Hangul syllables required after tag/watermark cleanup (default: 3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("build_field_dataset")
    try:
        if args.enrich_manifest:
            run_ocr = bool(args.ocr_subtitles or not args.filter_radio_only)
            enrich_manifest_with_ocr(
                manifest_path=args.enrich_manifest,
                urls_file=args.urls_file,
                input_csv=args.input_csv,
                video_cache_dir=args.video_cache_dir,
                ocr_subtitles=run_ocr,
                ocr_interval=args.ocr_interval,
                ocr_crop_top=args.ocr_crop_top,
                ocr_crop_bottom=args.ocr_crop_bottom,
                overwrite_all=args.ocr_overwrite_all,
                filter_radio_only=args.filter_radio_only,
                min_radio_band_pct=args.min_radio_band_pct,
                max_high_freq_pct=args.max_high_freq_pct,
                max_low_freq_pct=args.max_low_freq_pct,
                prune_audio=args.prune_audio,
                audio_dir=args.output_dir,
                logger=logger,
            )
            return

        if args.urls_file:
            urls = load_urls_file(args.urls_file)
            build_from_urls(
                urls=urls,
                output_dir=args.output_dir,
                manifest_path=args.manifest_path,
                sample_rate=args.sample_rate,
                skip_existing=args.skip_existing,
                auto_segment=args.auto_segment,
                auto_transcribe=args.auto_transcribe,
                remove_bgm=args.remove_bgm,
                demucs_model=args.demucs_model,
                sub_lang=args.sub_lang,
                min_sec=args.min_sec,
                max_sec=args.max_sec,
                max_clips=args.max_clips,
                asr_model_id=args.asr_model_id,
                asr_model_family=args.asr_model_family,
                language=args.language,
                use_4bit=args.use_4bit,
                ocr_subtitles=args.ocr_subtitles,
                video_cache_dir=args.video_cache_dir,
                ocr_interval=args.ocr_interval,
                ocr_crop_top=args.ocr_crop_top,
                ocr_crop_bottom=args.ocr_crop_bottom,
                ocr_overwrite_all=args.ocr_overwrite_all,
                filter_radio_only=args.filter_radio_only,
                min_radio_band_pct=args.min_radio_band_pct,
                max_high_freq_pct=args.max_high_freq_pct,
                max_low_freq_pct=args.max_low_freq_pct,
                prune_audio=args.prune_audio,
                clean_build=args.clean_build,
                min_korean_chars=args.min_korean_chars,
                logger=logger,
            )
            return

        if args.extract_from_url:
            if args.auto_segment or args.remove_bgm or args.ocr_subtitles:
                build_from_urls(
                    urls=[args.extract_from_url],
                    output_dir=args.output_dir,
                    manifest_path=args.manifest_path,
                    sample_rate=args.sample_rate,
                    skip_existing=args.skip_existing,
                    auto_segment=args.auto_segment or args.remove_bgm or args.ocr_subtitles,
                    auto_transcribe=args.auto_transcribe,
                    remove_bgm=args.remove_bgm,
                    demucs_model=args.demucs_model,
                    sub_lang=args.sub_lang,
                    min_sec=args.min_sec,
                    max_sec=args.max_sec,
                    max_clips=args.max_clips,
                    asr_model_id=args.asr_model_id,
                    asr_model_family=args.asr_model_family,
                    language=args.language,
                    use_4bit=args.use_4bit,
                    ocr_subtitles=args.ocr_subtitles,
                    video_cache_dir=args.video_cache_dir,
                    ocr_interval=args.ocr_interval,
                    ocr_crop_top=args.ocr_crop_top,
                    ocr_crop_bottom=args.ocr_crop_bottom,
                    ocr_overwrite_all=args.ocr_overwrite_all,
                    filter_radio_only=args.filter_radio_only,
                    min_radio_band_pct=args.min_radio_band_pct,
                    max_high_freq_pct=args.max_high_freq_pct,
                    max_low_freq_pct=args.max_low_freq_pct,
                    prune_audio=args.prune_audio,
                    clean_build=args.clean_build,
                    min_korean_chars=args.min_korean_chars,
                    logger=logger,
                )
                return

            added = extract_candidates_from_url(
                url=args.extract_from_url,
                input_csv=args.input_csv,
                sub_lang=args.sub_lang,
                min_duration=args.min_sec,
                max_duration=args.max_sec,
                max_clips=args.max_clips,
                logger=logger,
            )
            logger.info(
                f"다음 단계: '{args.input_csv}'의 후보 구간({len(added)}건)을 확인한 뒤 "
                f"`python src/build_field_dataset.py --input_csv {args.input_csv} --skip_existing`를 실행하세요."
            )
            return

        if args.prune_audio and not (
            args.ocr_subtitles or args.auto_transcribe or args.filter_radio_only or "--input_csv" in sys.argv
        ):
            prune_unused_field_audio(
                manifest_path=args.manifest_path,
                audio_dir=args.output_dir,
                logger=logger,
            )
            return

        if args.filter_radio_only and os.path.exists(args.manifest_path) and "--input_csv" not in sys.argv:
            enrich_manifest_with_ocr(
                manifest_path=args.manifest_path,
                urls_file=args.urls_file,
                input_csv=args.input_csv,
                video_cache_dir=args.video_cache_dir,
                ocr_subtitles=args.ocr_subtitles,
                ocr_interval=args.ocr_interval,
                ocr_crop_top=args.ocr_crop_top,
                ocr_crop_bottom=args.ocr_crop_bottom,
                overwrite_all=args.ocr_overwrite_all,
                filter_radio_only=True,
                min_radio_band_pct=args.min_radio_band_pct,
                max_high_freq_pct=args.max_high_freq_pct,
                max_low_freq_pct=args.max_low_freq_pct,
                prune_audio=args.prune_audio,
                audio_dir=args.output_dir,
                logger=logger,
            )
            return

        build_field_dataset(
            input_csv=args.input_csv,
            output_dir=args.output_dir,
            manifest_path=args.manifest_path,
            sample_rate=args.sample_rate,
            skip_existing=args.skip_existing,
            auto_transcribe=args.auto_transcribe,
            remove_bgm=args.remove_bgm,
            demucs_model=args.demucs_model,
            asr_model_id=args.asr_model_id,
            asr_model_family=args.asr_model_family,
            language=args.language,
            use_4bit=args.use_4bit,
            ocr_subtitles=args.ocr_subtitles,
            video_cache_dir=args.video_cache_dir,
            ocr_interval=args.ocr_interval,
            ocr_crop_top=args.ocr_crop_top,
            ocr_crop_bottom=args.ocr_crop_bottom,
            ocr_overwrite_all=args.ocr_overwrite_all,
            filter_radio_only=args.filter_radio_only,
            min_radio_band_pct=args.min_radio_band_pct,
            max_high_freq_pct=args.max_high_freq_pct,
            max_low_freq_pct=args.max_low_freq_pct,
            prune_audio=args.prune_audio,
            clean_build=args.clean_build,
            min_korean_chars=args.min_korean_chars,
            logger=logger,
        )
    except RuntimeError as err:
        logger.error(f"\n{err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
