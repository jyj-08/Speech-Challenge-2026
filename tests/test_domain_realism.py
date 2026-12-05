"""Unit and integration tests for field dataset builder and domain realism analysis."""

import json
import os
import subprocess
import sys
import numpy as np
import pytest
import soundfile as sf

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.build_field_dataset import load_clips_csv, parse_timestamp_seconds
from src.eval_robustness import load_custom_audio_manifest
from src.analyze_domain_realism import run_domain_realism_analysis
from src.preprocess import TacticalAudioDegrader


def test_parse_timestamp_seconds():
    assert parse_timestamp_seconds("12.5") == pytest.approx(12.5)
    assert parse_timestamp_seconds("01:30") == pytest.approx(90.0)
    assert parse_timestamp_seconds("00:01:05.5") == pytest.approx(65.5)


def test_youtube_clips_template_schema():
    rows = load_clips_csv("data/youtube_clips_template.csv")
    assert len(rows) >= 2
    assert "url" in rows[0] and "start" in rows[0] and "end" in rows[0] and "text" in rows[0]


def test_load_custom_manifest_supports_audio_filepath(tmp_path):
    wav_dir = tmp_path / "field_audio"
    wav_dir.mkdir()
    wav_path = wav_dir / "clip_001.wav"
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sf.write(wav_path, (0.3 * np.sin(2 * np.pi * 800 * t)).astype(np.float32), sr, subtype="PCM_16")

    manifest = tmp_path / "field_manifest.csv"
    manifest.write_text(
        f"audio_filepath,text\n{wav_path.as_posix()},일소대 보고 바람\n",
        encoding="utf-8",
    )

    items = load_custom_audio_manifest(str(manifest), target_sr=16000)
    assert len(items) == 1
    assert items[0]["text"] == "일소대 보고 바람"
    assert items[0]["audio"]["sampling_rate"] == 16000
    assert len(items[0]["audio"]["array"]) == 16000


def test_analyze_domain_realism_with_two_dummy_wavs(tmp_path):
    """Verify analyze_domain_realism generates valid JSON report and PNG chart from 2 dummy WAVs."""
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)

    # Create 2 broadband clean dummy wavs
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    clean_manifest = tmp_path / "clean_manifest.csv"
    clean_rows = ["audio_filepath,text"]
    degrader = TacticalAudioDegrader(min_snr_db=-2.0, max_snr_db=2.0)

    # Create 2 tactical-like dummy wavs (narrowband + noise)
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real_manifest = tmp_path / "field_manifest.csv"
    real_rows = ["audio_filepath,text"]

    rng = np.random.default_rng(42)
    for idx in (1, 2):
        clean_sig = (
            0.3 * np.sin(2 * np.pi * 400 * t)
            + 0.2 * np.sin(2 * np.pi * 3500 * t)
            + 0.05 * rng.standard_normal(len(t))
        ).astype(np.float32)
        c_path = clean_dir / f"clean_{idx:03d}.wav"
        sf.write(c_path, clean_sig, sr, subtype="PCM_16")
        clean_rows.append(f"{c_path.as_posix()},깨끗한 음성 {idx}")

        real_sig = degrader.degrade_audio(clean_sig, sr).astype(np.float32)
        r_path = real_dir / f"clip_{idx:03d}.wav"
        sf.write(r_path, real_sig, sr, subtype="PCM_16")
        real_rows.append(f"{r_path.as_posix()},무전 음성 {idx}")

    clean_manifest.write_text("\n".join(clean_rows) + "\n", encoding="utf-8")
    real_manifest.write_text("\n".join(real_rows) + "\n", encoding="utf-8")

    report_path = tmp_path / "domain_realism_report.json"
    plot_path = tmp_path / "domain_realism_comparison.png"

    report = run_domain_realism_analysis(
        field_manifest=str(real_manifest),
        clean_manifest=str(clean_manifest),
        sample_rate=sr,
        report_path=str(report_path),
        plot_path=str(plot_path),
    )

    assert report_path.exists() and report_path.stat().st_size > 100
    assert plot_path.exists() and plot_path.stat().st_size > 10000

    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    for key in ("clean", "synthetic_tactical", "real_battlefield"):
        assert loaded["domain_metrics"][key]["num_clips"] == 2
        assert "band_energy_ratio_300_2500_hz" in loaded["domain_metrics"][key]
        assert "spectral_centroid_hz" in loaded["domain_metrics"][key]
        assert "spectral_rolloff_hz" in loaded["domain_metrics"][key]

    psd_sim = loaded["similarity_to_real_battlefield"]["psd"]
    assert 0.0 <= psd_sim["synthetic_vs_real"]["cosine_similarity"] <= 1.0001
    assert 0.0 <= psd_sim["synthetic_vs_real"]["js_divergence"] <= 1.0
    # Synthetic narrowband+noise should be closer to tactical dummy WAVs than broadband clean WAVs
    assert psd_sim["synthetic_vs_real"]["cosine_similarity"] > psd_sim["clean_vs_real"]["cosine_similarity"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
