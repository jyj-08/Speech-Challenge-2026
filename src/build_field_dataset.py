"""Real-world battlefield/radio audio extractor and manifest builder.

Supports four workflows:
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
  4. AI Draft Transcription (--auto_transcribe):
     Transcribes extracted WAV clips lacking text via Qwen/Qwen3-ASR-1.7B-hf
     (auto-detecting CPU/CUDA and 4-bit QLoRA), fills draft transcripts, marks
     status='ai_draft_needs_review', and saves data/field_manifest.csv for easy review.
"""

import argparse
import csv
import html
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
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


def separate_vocals_with_demucs(
    input_wav: str,
    output_wav: str,
    work_dir: str,
    model_name: str = "htdemucs",
    sample_rate: int = 16000,
    ffmpeg_bin: Optional[str] = None,
    logger: Optional[Any] = None,
) -> Tuple[str, bool]:
    """Isolate vocals stem via Demucs (--two-stems=vocals) and convert to 16kHz Mono PCM16.

    Falls back to `input_wav` with a clear installation warning if `demucs` is missing.
    Returns (resulting_wav_path, used_demucs).
    """
    log_warn = logger.warning if logger else print
    log_info = logger.info if logger else print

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


def _download_subtitles_for_url(
    yt_dlp_cmd: List[str],
    url: str,
    dest_dir: str,
    sub_lang: str = "ko",
    logger: Optional[Any] = None,
) -> Optional[str]:
    """Download Korean subtitles (.vtt/.srt) without media; return path or None if absent."""
    out_tmpl = os.path.join(dest_dir, "subtitle.%(ext)s")
    cmd = [
        *yt_dlp_cmd,
        "--write-auto-sub",
        "--write-sub",
        "--sub-lang",
        sub_lang,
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
    if logger:
        logger.info(f"Checking '{sub_lang}' subtitles via yt-dlp: {url}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        if logger:
            logger.warning(f"yt-dlp subtitle check returned non-zero for '{url}': {proc.stderr.strip()}")
        return None

    candidates = [
        os.path.join(dest_dir, fn)
        for fn in sorted(os.listdir(dest_dir))
        if fn.endswith((".vtt", ".srt"))
    ]
    return candidates[0] if candidates else None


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
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Batch-process regular YouTube, Shorts, and Playlist URLs into field WAVs & manifest."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    if not urls:
        raise ValueError("No valid URLs found to process.")

    yt_dlp_cmd: Optional[List[str]] = None
    ffmpeg_bin: Optional[str] = None
    if audio_fetcher is None:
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

            # 2. Load/download full 16kHz Mono PCM16 WAV once per URL
            if not sub_segments and not auto_segment:
                logger.warning(
                    f"No '{sub_lang}' subtitle segments found for '{url}'. "
                    f"(--auto_segment 옵션 사용 시 오디오 에너지 기반 자동 분할 가능) Skipping."
                )
                continue

            full_wav_path = os.path.join(tmp_dir, f"full_{u_idx:03d}.wav")
            if audio_fetcher is not None:
                wav_array, sr = audio_fetcher(url, tmp_dir, u_idx)
                if remove_bgm:
                    sf.write(full_wav_path, np.asarray(wav_array, dtype=np.float32), sr, subtype="PCM_16")
            else:
                assert yt_dlp_cmd is not None and ffmpeg_bin is not None
                raw_audio_path = _download_source_audio(
                    yt_dlp_cmd=yt_dlp_cmd,
                    url=url,
                    dest_dir=tmp_dir,
                    idx=u_idx,
                    logger=logger,
                )
                _convert_to_full_wav(
                    ffmpeg_bin=ffmpeg_bin,
                    src_audio_path=raw_audio_path,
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
                )
                if used_demucs:
                    wav_array, sr = sf.read(clean_path, dtype="float32")
                    if wav_array.ndim > 1:
                        wav_array = np.mean(wav_array, axis=1)

            if sub_segments:
                logger.info(
                    f"Found {len(sub_segments)} subtitle segment(s) ({min_sec:g}~{max_sec:g}s) for '{url}'."
                )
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
                        "text": seg["text"],
                        "status": "subtitle_ok",
                    })
                    next_clip_idx += 1
            else:
                logger.info(
                    f"No '{sub_lang}' subtitles available; running energy-based VAD segmentation (--auto_segment)..."
                )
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
                processed_clips.extend(seg_items)
                next_clip_idx += len(seg_items)

    # 3. AI Draft Transcription for clips without subtitle text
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

    manifest_entries = [
        {
            "audio_filepath": item["rel_wav_path"],
            "text": item["text"],
            "status": item["status"],
        }
        for item in processed_clips
    ]
    _write_field_manifest(manifest_path, manifest_entries)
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
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Download, trim, optionally AI-draft-transcribe CSV clips, and build field_manifest.csv."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    rows = load_clips_csv(input_csv)
    if not rows:
        raise ValueError(f"No clip rows found in '{input_csv}'.")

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
            if not text and not auto_transcribe:
                logger.warning(
                    f"[Row {idx}] Empty text. (--auto_transcribe 옵션 사용 시 AI 초안 자동 생성 가능) Skipping."
                )
                continue

            start_sec = parse_timestamp_seconds(row["start"])
            end_sec = parse_timestamp_seconds(row["end"])

            clip_name = f"clip_{idx:03d}.wav"
            out_wav_path = os.path.join(output_dir, clip_name)
            rel_wav_path = out_wav_path.replace("\\", "/")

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
                "text": text,
                "status": "manual_ok" if text else "needs_transcription",
            })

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

    manifest_entries = [
        {
            "audio_filepath": item["rel_wav_path"],
            "text": item["text"],
            "status": item["status"],
        }
        for item in processed_clips
        if item["text"]
    ]
    _write_field_manifest(manifest_path, manifest_entries)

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
        default="ko",
        help="Subtitle language code (default: ko)",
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("build_field_dataset")
    try:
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
                logger=logger,
            )
            return

        if args.extract_from_url:
            if args.auto_segment or args.remove_bgm:
                build_from_urls(
                    urls=[args.extract_from_url],
                    output_dir=args.output_dir,
                    manifest_path=args.manifest_path,
                    sample_rate=args.sample_rate,
                    skip_existing=args.skip_existing,
                    auto_segment=args.auto_segment or args.remove_bgm,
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
            logger=logger,
        )
    except RuntimeError as err:
        logger.error(f"\n{err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
