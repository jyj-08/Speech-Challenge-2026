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

from unittest.mock import patch

from src.build_field_dataset import (
    build_field_dataset,
    extract_candidates_from_url,
    load_clips_csv,
    merge_subtitle_segments,
    parse_subtitle_cues,
    parse_timestamp_seconds,
)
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


def test_parse_and_merge_korean_vtt_subtitles():
    """Verify VTT inline tag stripping, rolling deduplication, and 3~10s segment merging."""
    vtt = """WEBVTT
Kind: captions
Language: ko

00:00:01.000 --> 00:00:02.800 align:start position:0%
일소대<00:00:01.400><c> 현재</c><00:00:02.000><c> 위치</c>

00:00:02.800 --> 00:00:02.810 align:start position:0%
일소대 현재 위치
보고 바랍니다

00:00:02.810 --> 00:00:05.200 align:start position:0%
일소대 현재 위치
보고 바랍니다

00:00:20.000 --> 00:00:21.000
짧은 잡음
"""
    cues = parse_subtitle_cues(vtt)
    segments = merge_subtitle_segments(cues, min_duration=3.0, max_duration=10.0)
    assert len(segments) == 1
    assert segments[0]["start"] == pytest.approx(1.0)
    assert segments[0]["end"] == pytest.approx(5.2)
    assert "일소대 현재 위치" in segments[0]["text"]
    assert "보고 바랍니다" in segments[0]["text"]


def test_extract_candidates_from_url_appends_to_csv(tmp_path):
    """Verify extract_candidates_from_url writes 3~10s Korean subtitle segments into CSV."""
    csv_path = tmp_path / "youtube_clips_template.csv"
    csv_path.write_text(
        "url,start,end,text\nhttps://www.youtube.com/watch?v=REPLACE_WITH_VIDEO_ID_1,00:00:12,00:00:20,예시\n",
        encoding="utf-8",
    )

    sample_srt = (
        "1\n00:00:10,000 --> 00:00:14,500\n무전 테스트 일소대 응답하라\n\n"
        "2\n00:00:30,000 --> 00:00:35,000\n통신 상태 양호합니다\n"
    )

    def _fake_download(yt_dlp_cmd, url, dest_dir, sub_lang="ko", logger=None):
        sub_file = os.path.join(dest_dir, "subtitle.ko.srt")
        with open(sub_file, "w", encoding="utf-8") as f:
            f.write(sample_srt)
        return sub_file

    with patch("src.build_field_dataset.check_dependencies", return_value=(["yt-dlp"], None)):
        with patch("src.build_field_dataset._download_subtitles_for_url", side_effect=_fake_download):
            added = extract_candidates_from_url(
                url="https://www.youtube.com/watch?v=TEST123",
                input_csv=str(csv_path),
            )

    assert len(added) == 2
    saved = load_clips_csv(str(csv_path))
    assert len(saved) == 2
    assert saved[0]["text"] == "무전 테스트 일소대 응답하라"
    assert saved[1]["start"] == "00:00:30"


def test_auto_transcribe_fills_empty_text_in_csv_and_manifest(tmp_path):
    """Verify --auto_transcribe populates empty 'text' rows in input CSV and field_manifest.csv."""
    audio_dir = tmp_path / "field_audio"
    audio_dir.mkdir()
    sr = 16000
    wav_data = np.zeros(sr, dtype=np.float32)
    for idx in (1, 2):
        sf.write(audio_dir / f"clip_{idx:03d}.wav", wav_data, sr, subtype="PCM_16")

    input_csv = tmp_path / "clips.csv"
    input_csv.write_text(
        "url,start,end,text\n"
        "https://www.youtube.com/watch?v=ABC,00:00:01,00:00:05,기존 정답 문장\n"
        "https://www.youtube.com/watch?v=ABC,00:00:10,00:00:15,\n",
        encoding="utf-8",
    )
    manifest_csv = tmp_path / "field_manifest.csv"

    with patch("src.build_field_dataset.check_dependencies", return_value=(["yt-dlp"], "ffmpeg")):
        manifest_rows = build_field_dataset(
            input_csv=str(input_csv),
            output_dir=str(audio_dir),
            manifest_path=str(manifest_csv),
            skip_existing=True,
            auto_transcribe=True,
            transcriber=lambda p: "인공지능 초안 전사 텍스트",
        )

    assert len(manifest_rows) == 2
    assert manifest_rows[0]["text"] == "기존 정답 문장"
    assert manifest_rows[1]["text"] == "인공지능 초안 전사 텍스트"

    updated_input = load_clips_csv(str(input_csv))
    assert updated_input[1]["text"] == "인공지능 초안 전사 텍스트"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
