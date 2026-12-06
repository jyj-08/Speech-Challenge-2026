"""Real-world battlefield/radio audio extractor and manifest builder.

Supports three workflows:
  1. Subtitle Candidate Extraction (--extract_from_url <YOUTUBE_URL>):
     Downloads Korean subtitles via yt-dlp (--write-auto-sub --skip-download),
     parses VTT/SRT cues, merges/filters 3~10s utterances, and appends candidate rows
     to data/youtube_clips_template.csv.
  2. Audio Extraction & Trimming:
     Reads CSV (url, start, end, text), downloads via yt-dlp, trims & converts via
     ffmpeg to 16kHz Mono 16-bit PCM (.wav) in data/field_audio/.
  3. AI Draft Transcription (--auto_transcribe):
     For rows with empty 'text', transcribes the extracted .wav files using
     Qwen/Qwen3-ASR-1.7B-hf (or specified ASR model), fills draft text back into the
     input CSV for human typo review, and writes data/field_manifest.csv.
"""

import argparse
import csv
import html
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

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

        # Deduplicate rolling YouTube auto-caption frames with identical text or zero-length transitions
        if cues:
            prev = cues[-1]
            if text == prev["text"] and start_sec <= prev["end"] + 0.5:
                prev["end"] = max(prev["end"], end_sec)
                continue
            # YouTube rolling VTT often repeats the previous cue's text on line 1 + new words on line 2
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

        # Strip overlap prefix if rolling caption duplicated prior text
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


def _download_subtitles_for_url(
    yt_dlp_cmd: List[str],
    url: str,
    dest_dir: str,
    sub_lang: str = "ko",
    logger: Optional[Any] = None,
) -> str:
    """Download Korean subtitles (.vtt/.srt) for a YouTube URL without downloading media."""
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
        logger.info(f"Fetching '{sub_lang}' subtitles via yt-dlp: {url}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"yt-dlp subtitle fetch failed for '{url}': {proc.stderr.strip()}")

    candidates = [
        os.path.join(dest_dir, fn)
        for fn in sorted(os.listdir(dest_dir))
        if fn.endswith((".vtt", ".srt"))
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No '{sub_lang}' subtitle files (.vtt/.srt) found for URL: {url}"
        )
    return candidates[0]


def extract_candidates_from_url(
    url: str,
    input_csv: str = "data/youtube_clips_template.csv",
    sub_lang: str = "ko",
    min_duration: float = 3.0,
    max_duration: float = 10.0,
    max_clips: Optional[int] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Extract 3~10s spoken segments from YouTube Korean subtitles and append to input CSV."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    yt_dlp_cmd, _ = check_dependencies(require_ffmpeg=False)

    with tempfile.TemporaryDirectory() as tmp_dir:
        sub_path = _download_subtitles_for_url(
            yt_dlp_cmd=yt_dlp_cmd,
            url=url,
            dest_dir=tmp_dir,
            sub_lang=sub_lang,
            logger=logger,
        )
        with open(sub_path, "r", encoding="utf-8-sig") as f:
            sub_text = f.read()

    cues = parse_subtitle_cues(sub_text)
    segments = merge_subtitle_segments(
        cues, min_duration=min_duration, max_duration=max_duration
    )
    if max_clips is not None and max_clips > 0:
        segments = segments[:max_clips]

    existing_rows: List[Dict[str, str]] = []
    if os.path.exists(input_csv):
        existing_rows = [
            r for r in load_clips_csv(input_csv) if not _is_placeholder_url(r["url"])
        ]

    seen_keys = {
        (r["url"], r["start"], r["end"])
        for r in existing_rows
    }

    added_rows: List[Dict[str, str]] = []
    for seg in segments:
        start_str = format_timestamp(seg["start"])
        end_str = format_timestamp(seg["end"])
        key = (url, start_str, end_str)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        row = {
            "url": url,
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


def _make_default_transcriber(
    model_id: str = "Qwen/Qwen3-ASR-1.7B-hf",
    model_family: Optional[str] = None,
    language: str = "Korean",
    use_4bit: bool = False,
    max_new_tokens: int = 256,
) -> Callable[[str], str]:
    """Lazily load Qwen3-ASR / Whisper model once and return a wav_path -> text callable."""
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
    model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task="transcribe",
        model_family=effective_family,
        use_4bit=use_4bit and torch.cuda.is_available(),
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


def build_field_dataset(
    input_csv: str = "data/youtube_clips_template.csv",
    output_dir: str = "data/field_audio",
    manifest_path: str = "data/field_manifest.csv",
    sample_rate: int = 16000,
    skip_existing: bool = False,
    auto_transcribe: bool = False,
    asr_model_id: str = "Qwen/Qwen3-ASR-1.7B-hf",
    asr_model_family: Optional[str] = None,
    language: str = "Korean",
    use_4bit: bool = False,
    transcriber: Optional[Callable[[str], str]] = None,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Download, trim, optionally AI-draft-transcribe clips, and build field_manifest.csv."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    rows = load_clips_csv(input_csv)
    if not rows:
        raise ValueError(f"No clip rows found in '{input_csv}'.")

    yt_dlp_cmd, ffmpeg_bin = check_dependencies(require_ffmpeg=True)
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
                logger.info(
                    f"[{idx}/{len(rows)}] Saved {rel_wav_path} "
                    f"({start_sec:.2f}s -> {end_sec:.2f}s, {sample_rate}Hz Mono PCM16)"
                )

            processed_clips.append({
                "row_index": idx - 1,
                "wav_path": out_wav_path,
                "rel_wav_path": rel_wav_path,
                "text": text,
            })

    # Optional AI draft transcription for rows missing 'text'
    needs_draft = [item for item in processed_clips if not item["text"]]
    if auto_transcribe and needs_draft:
        logger.info(
            f"\n[AI Draft Transcription] {len(needs_draft)}개 빈 전사 행에 대해 "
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
            rows[item["row_index"]]["text"] = draft_text
            drafted_count += 1
            logger.info(
                f"  [검수 필요 Row {item['row_index'] + 1}] {item['rel_wav_path']} -> \"{draft_text}\""
            )

        write_clips_csv(input_csv, rows)
        logger.info(
            f"\n[안내] AI 초안 전사 {drafted_count}건이 '{input_csv}'에 자동 저장되었습니다.\n"
            f"       '{input_csv}'의 오타/전사 오류만 검수·수정한 뒤 "
            f"`python src/build_field_dataset.py --input_csv {input_csv} --skip_existing`를 "
            f"다시 실행하면 오디오 재다운로드 없이 '{manifest_path}'가 갱신됩니다."
        )

    manifest_entries = [
        {"audio_filepath": item["rel_wav_path"], "text": item["text"]}
        for item in processed_clips
        if item["text"]
    ]

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_filepath", "text"])
        writer.writeheader()
        writer.writerows(manifest_entries)

    logger.info(
        f"Manifest saved: {manifest_path} ({len(manifest_entries)} clip(s) ready for eval_robustness.py --mode custom)"
    )
    return manifest_entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build custom battlefield/radio WAV dataset & manifest from YouTube clips"
    )
    parser.add_argument(
        "--extract_from_url",
        type=str,
        default=None,
        help="YouTube URL to fetch Korean subtitles and append 3~10s candidate rows to --input_csv",
    )
    parser.add_argument(
        "--sub_lang",
        type=str,
        default="ko",
        help="Subtitle language code for --extract_from_url (default: ko)",
    )
    parser.add_argument("--min_sec", type=float, default=3.0, help="Min candidate clip length in seconds")
    parser.add_argument("--max_sec", type=float, default=10.0, help="Max candidate clip length in seconds")
    parser.add_argument("--max_clips", type=int, default=None, help="Optional cap on extracted candidate rows")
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
        help="Output manifest CSV path (audio_filepath,text)",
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
        help="Auto-fill empty 'text' rows using ASR model and save draft text back into --input_csv",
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
    parser.add_argument("--use_4bit", action="store_true", help="Use 4-bit QLoRA quantization for --auto_transcribe")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("build_field_dataset")
    try:
        if args.extract_from_url:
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
