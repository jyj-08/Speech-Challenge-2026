"""Audio sample extractor for project HTML demo page.

Loads a small number of samples from LibriSpeech, applies TacticalAudioDegrader
(bandpass biquad filter + Gaussian noise), and saves degraded audio as .wav files
for use in the index.html Examples section audio players.
"""

import argparse
import csv
import os
import shutil
import sys
from typing import Optional

import numpy as np
import soundfile as sf

# Add project root to path so `src.*` imports work when running this script directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_speech_dataset
from src.preprocess import TacticalAudioDegrader, extract_audio_array_and_sr
from src.utils import set_seed


def extract_samples(
    num_samples: int = 1,
    output_dir: str = ".",
    dataset_name: str = "openslr/librispeech_asr",
    subset: str = "clean",
    split_prefix: str = "validation",
    sample_rate: int = 16000,
    min_snr_db: float = -5.0,
    max_snr_db: float = 0.0,
) -> None:
    """Extract and save tactically degraded audio samples as WAV files.

    Args:
        num_samples: Number of samples to extract.
        output_dir: Directory where WAV files will be saved.
        dataset_name: HF Hub dataset name.
        subset: Dataset subset (e.g. "clean").
        split_prefix: Base split name (e.g. "validation").
        sample_rate: Target audio sample rate in Hz.
        min_snr_db: Minimum SNR for Gaussian noise (dB).
        max_snr_db: Maximum SNR for Gaussian noise (dB).
    """
    # 1. Load a small slice of the dataset
    split = f"{split_prefix}[:{num_samples}]"
    print(f"[INFO] Loading {num_samples} sample(s) from {dataset_name} ({subset}) [{split}]...")
    dataset = load_speech_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
    )

    # 2. Initialise TacticalAudioDegrader
    degrader = TacticalAudioDegrader(
        min_snr_db=min_snr_db,
        max_snr_db=max_snr_db,
    )

    # 3. Process and save each sample
    os.makedirs(output_dir, exist_ok=True)

    for idx in range(len(dataset)):
        sample = dataset[idx]

        # --- Safely read audio array & sample rate (AudioDecoder-compatible) ---
        audio_data = sample["audio"]
        try:
            audio_array = audio_data["array"]
        except (KeyError, AttributeError, TypeError):
            audio_array = getattr(audio_data, "array", None)

        try:
            sr = audio_data["sampling_rate"]
        except (KeyError, AttributeError, TypeError):
            sr = getattr(audio_data, "sampling_rate", sample_rate)

        if audio_array is None:
            print(f"[WARN] Sample {idx}: could not read audio array. Skipping.")
            continue

        audio_array = np.array(audio_array, dtype=np.float32)

        # --- Apply tactical degradation ---
        degraded_audio = degrader.degrade_audio(audio_array, sr)

        # --- Save as WAV ---
        filename = f"tactical_sample_{idx + 1:02d}.wav"
        filepath = os.path.join(output_dir, filename)
        sf.write(filepath, degraded_audio, sr, subtype="PCM_16")

        # --- Print ground-truth text ---
        text = sample.get("text", "(no transcription)")
        print(f"[OK] Saved: {filepath}")
        print(f"     Ground-truth: {text}")

    print(f"\n[DONE] {len(dataset)} sample(s) extracted to '{output_dir}'.")


def extract_demo_comparison(
    output_dir: str = "assets/audio",
    dataset_name: str = "kresnik/zeroth_korean",
    subset: Optional[str] = None,
    split: str = "test[:1]",
    sample_rate: int = 16000,
    snr_db: float = 0.0,
    central_freq: float = 1400.0,
    q: float = 0.707,
    field_manifest: Optional[str] = "data/field_manifest.csv",
    seed: int = 42,
) -> dict:
    """Extract Clean, Stage 1 (Bandpass+AWGN 0dB), Stage 2 (Pink 0dB+Post-filter), and Field Clip 1."""
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[INFO] Loading demo sample from {dataset_name} [{split}]...")
    dataset = load_speech_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        sampling_rate=sample_rate,
    )
    sample = dataset[0]
    clean_arr, sr, _ = extract_audio_array_and_sr(sample["audio"], default_sr=sample_rate)
    clean_arr = np.asarray(clean_arr, dtype=np.float32)
    ref_text = str(sample.get("text", "")).strip()

    # Peak-safe clipping helper before PCM_16 write
    def _save_pcm16(path: str, wav: np.ndarray, target_sr: int) -> None:
        wav_f32 = np.asarray(wav, dtype=np.float32)
        peak = float(np.max(np.abs(wav_f32))) if len(wav_f32) > 0 else 0.0
        if peak > 0.99:
            wav_f32 = wav_f32 * (0.99 / peak)
        sf.write(path, wav_f32, target_sr, subtype="PCM_16")

    clean_path = os.path.join(output_dir, "sample_clean.wav")
    awgn_path = os.path.join(output_dir, "sample_synth_awgn.wav")
    pink_path = os.path.join(output_dir, "sample_synth_pink.wav")

    _save_pcm16(clean_path, clean_arr, sr)

    set_seed(seed)
    awgn_degrader = TacticalAudioDegrader(
        min_snr_db=snr_db,
        max_snr_db=snr_db,
        central_freq=central_freq,
        q=q,
        noise_type="white",
        post_filter=False,
    )
    awgn_arr = awgn_degrader.degrade_audio(clean_arr, sr)
    _save_pcm16(awgn_path, awgn_arr, sr)

    set_seed(seed)
    pink_degrader = TacticalAudioDegrader(
        min_snr_db=snr_db,
        max_snr_db=snr_db,
        central_freq=central_freq,
        q=q,
        noise_type="pink",
        post_filter=True,
    )
    pink_arr = pink_degrader.degrade_audio(clean_arr, sr)
    _save_pcm16(pink_path, pink_arr, sr)

    print(f"[OK] Saved: {clean_path} ({os.path.getsize(clean_path)} bytes)")
    print(f"[OK] Saved: {awgn_path} ({os.path.getsize(awgn_path)} bytes)")
    print(f"[OK] Saved: {pink_path} ({os.path.getsize(pink_path)} bytes)")
    print(f"     Sample text: {ref_text}")

    field_out_path = os.path.join(output_dir, "field_clip_01.wav")
    copied_field = False
    if field_manifest and os.path.exists(field_manifest):
        with open(field_manifest, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if rows:
            src_clip = (rows[0].get("audio_filepath") or rows[0].get("audio_path") or "").strip()
            if src_clip and os.path.exists(src_clip):
                shutil.copy2(src_clip, field_out_path)
                copied_field = True
                print(
                    f"[OK] Copied field clip 1: {src_clip} -> {field_out_path} "
                    f"({os.path.getsize(field_out_path)} bytes)"
                )

    return {
        "clean": clean_path,
        "synth_awgn": awgn_path,
        "synth_pink": pink_path,
        "field_clip_01": field_out_path if copied_field else None,
        "sample_text": ref_text,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract tactically degraded audio samples for the HTML demo page."
    )
    parser.add_argument(
        "--demo_comparison", action="store_true",
        help="Extract Clean + Stage 1 (AWGN 0dB) + Stage 2 (Pink 0dB + Post-filter) + Field Clip 1 into assets/audio/.",
    )
    parser.add_argument(
        "--num_samples", type=int, default=1,
        help="Number of samples to extract (default: 1).",
    )
    parser.add_argument(
        "--output_dir", type=str, default=".",
        help="Directory to save output WAV files (default: project root '.').",
    )
    parser.add_argument(
        "--dataset_name", type=str, default="openslr/librispeech_asr",
        help="Hugging Face dataset name.",
    )
    parser.add_argument(
        "--subset", type=str, default="clean",
        help="Dataset subset (default: 'clean').",
    )
    parser.add_argument(
        "--split_prefix", type=str, default="validation",
        help="Dataset split prefix (default: 'validation').",
    )
    parser.add_argument(
        "--min_snr_db", type=float, default=-5.0,
        help="Minimum SNR for Gaussian noise in dB (default: -5.0).",
    )
    parser.add_argument(
        "--max_snr_db", type=float, default=0.0,
        help="Maximum SNR for Gaussian noise in dB (default: 0.0).",
    )
    parser.add_argument(
        "--field_manifest", type=str, default="data/field_manifest.csv",
        help="Field manifest CSV path for copying clip 1 in --demo_comparison mode.",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible demo audio synthesis.",
    )
    args = parser.parse_args()

    if args.demo_comparison:
        out_dir = "assets/audio" if args.output_dir == "." else args.output_dir
        extract_demo_comparison(
            output_dir=out_dir,
            field_manifest=args.field_manifest,
            seed=args.seed,
        )
        return

    extract_samples(
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        subset=args.subset,
        split_prefix=args.split_prefix,
        min_snr_db=args.min_snr_db,
        max_snr_db=args.max_snr_db,
    )


if __name__ == "__main__":
    main()

