"""Real-world battlefield/radio audio extractor and manifest builder.

Reads a CSV containing YouTube URLs, timestamp segments (start, end), and
ground-truth transcripts, downloads audio via yt-dlp, trims and normalizes
each segment via ffmpeg to 16kHz Mono 16-bit PCM (.wav), and writes
data/field_manifest.csv (audio_filepath,text) ready for eval_robustness.py --mode custom.
"""

import argparse
import csv
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils import setup_logger


def resolve_yt_dlp_cmd() -> Optional[List[str]]:
    """Return command prefix for yt-dlp CLI or Python module, or None if unavailable."""
    cli = shutil.which("yt-dlp")
    if cli:
        return [cli]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    return None


def check_dependencies() -> Tuple[List[str], str]:
    """Verify yt-dlp and ffmpeg availability with clear installation guidance."""
    yt_dlp_cmd = resolve_yt_dlp_cmd()
    ffmpeg_bin = shutil.which("ffmpeg")

    missing_msgs: List[str] = []
    if yt_dlp_cmd is None:
        missing_msgs.append(
            "  - yt-dlp: Python 패키지/CLI가 설치되어 있지 않습니다.\n"
            "    설치 명령어: pip install yt-dlp"
        )
    if ffmpeg_bin is None:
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
    raw = str(value).strip()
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


def build_field_dataset(
    input_csv: str = "data/youtube_clips_template.csv",
    output_dir: str = "data/field_audio",
    manifest_path: str = "data/field_manifest.csv",
    sample_rate: int = 16000,
    skip_existing: bool = False,
    logger: Optional[Any] = None,
) -> List[Dict[str, str]]:
    """Download, trim, and normalize clips into WAV files and build field_manifest.csv."""
    if logger is None:
        logger = setup_logger("build_field_dataset")

    rows = load_clips_csv(input_csv)
    if not rows:
        raise ValueError(f"No clip rows found in '{input_csv}'.")

    yt_dlp_cmd, ffmpeg_bin = check_dependencies()
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)

    manifest_entries: List[Dict[str, str]] = []
    downloaded_cache: Dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, row in enumerate(rows, start=1):
            url = row["url"]
            text = row["text"]
            if not url or not text:
                logger.warning(f"[Row {idx}] Empty url or text. Skipping.")
                continue
            if _is_placeholder_url(url):
                logger.warning(
                    f"[Row {idx}] Placeholder URL detected ('{url}'). "
                    f"실제 YouTube URL로 교체한 뒤 다시 실행해 주세요."
                )
                continue

            start_sec = parse_timestamp_seconds(row["start"])
            end_sec = parse_timestamp_seconds(row["end"])

            clip_name = f"clip_{idx:03d}.wav"
            out_wav_path = os.path.join(output_dir, clip_name)
            rel_wav_path = out_wav_path.replace("\\", "/")

            if skip_existing and os.path.exists(out_wav_path) and os.path.getsize(out_wav_path) > 44:
                logger.info(f"[{idx}/{len(rows)}] Skipping existing clip: {rel_wav_path}")
                manifest_entries.append({"audio_filepath": rel_wav_path, "text": text})
                continue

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
            manifest_entries.append({"audio_filepath": rel_wav_path, "text": text})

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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logger("build_field_dataset")
    try:
        build_field_dataset(
            input_csv=args.input_csv,
            output_dir=args.output_dir,
            manifest_path=args.manifest_path,
            sample_rate=args.sample_rate,
            skip_existing=args.skip_existing,
            logger=logger,
        )
    except RuntimeError as err:
        logger.error(f"\n{err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
