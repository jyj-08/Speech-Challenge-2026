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
    _download_subtitles_for_url,
    build_field_dataset,
    build_from_urls,
    classify_radio_clip,
    clean_field_transcript,
    crop_subtitle_region,
    detect_bgm_presence,
    detect_speech_segments,
    enrich_manifest_with_ocr,
    expand_playlist_urls,
    extract_candidates_from_url,
    extract_ocr_subtitle_for_clip,
    is_non_speech_or_hallucinated,
    is_playlist_url,
    load_clips_csv,
    load_urls_file,
    merge_ocr_subtitle_lines,
    merge_subtitle_segments,
    parse_subtitle_cues,
    parse_timestamp_seconds,
    prune_unused_field_audio,
    separate_vocals_with_demucs,
    strip_repeated_video_watermarks,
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


def _make_silence_plus_sine_fixture(sr: int = 16000) -> np.ndarray:
    """Build synthetic waveform:
      [0..2s]   silence
      [2..3s]   1.0s short burst (<2s, must be excluded)
      [3..5s]   silence
      [5..9.5s] 4.5s speech tone (valid 3~10s chunk)
      [9.5..12s] silence
      [12..30s] 18.0s continuous speech tone (>10s, split into 8~10s chunks)
      [30..32s] silence
    """
    def _silence(sec: float) -> np.ndarray:
        return np.zeros(int(sr * sec), dtype=np.float32)

    def _sine(sec: float, freq: float = 500.0) -> np.ndarray:
        t = np.linspace(0.0, sec, int(sr * sec), endpoint=False)
        return (0.35 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)

    return np.concatenate([
        _silence(2.0),
        _sine(1.0, 900.0),
        _silence(2.0),
        _sine(4.5, 450.0),
        _silence(2.5),
        _sine(18.0, 600.0),
        _silence(2.0),
    ])


def test_load_urls_file_supports_shorts_and_comments(tmp_path):
    """Verify load_urls_file handles Shorts, regular URLs, comments, and deduplication."""
    urls_txt = tmp_path / "urls.txt"
    urls_txt.write_text(
        "# Batch URL list\n"
        "\n"
        "https://www.youtube.com/watch?v=VID_001\n"
        "https://www.youtube.com/shorts/SHORT_001 # tactical radio clip\n"
        "https://www.youtube.com/watch?v=VID_001\n"
        "https://www.youtube.com/watch?v=REPLACE_WITH_ID\n",
        encoding="utf-8",
    )
    loaded = load_urls_file(str(urls_txt))
    assert loaded == [
        "https://www.youtube.com/watch?v=VID_001",
        "https://www.youtube.com/shorts/SHORT_001",
    ]
    assert os.path.exists("data/urls.txt")


def test_detect_speech_segments_filters_short_and_splits_long():
    """Verify energy-based VAD drops <2s bursts, keeps 3~10s chunks, and splits >10s spans into 8~10s."""
    sr = 16000
    wav = _make_silence_plus_sine_fixture(sr=sr)
    segments = detect_speech_segments(wav, sample_rate=sr)

    # 1.0s burst must be excluded; 4.5s -> 1 chunk; 18s -> 2 balanced chunks (~9.15s each)
    assert len(segments) == 3, f"Expected 3 chunks, got {segments}"
    for s_t, e_t in segments:
        dur = e_t - s_t
        assert 3.0 <= dur <= 10.0, f"Chunk duration out of 3~10s bounds: {dur:.2f}s ({s_t}->{e_t})"

    # First kept chunk corresponds to the 4.5s tone (~5.0..9.5s), NOT the 1.0s burst (2..3s)
    assert segments[0][0] >= 4.5
    # Split chunks from 18s span should be cleanly around 8~10s each
    assert 8.0 <= (segments[1][1] - segments[1][0]) <= 10.0
    assert 8.0 <= (segments[2][1] - segments[2][0]) <= 10.0


def test_build_from_urls_auto_segment_and_auto_transcribe(tmp_path):
    """Verify --urls_file + --auto_segment + --auto_transcribe creates WAVs & field_manifest.csv."""
    sr = 16000
    wav = _make_silence_plus_sine_fixture(sr=sr)
    urls = [
        "https://www.youtube.com/shorts/TEST_SHORTS_1",
        "https://www.youtube.com/watch?v=TEST_REGULAR_2",
    ]
    out_dir = tmp_path / "field_audio"
    manifest_path = tmp_path / "field_manifest.csv"

    def _fake_audio(url, dest_dir, idx):
        # Shorts clip: first 11s (contains 1s burst + 4.5s tone -> 1 chunk)
        # Regular clip: full 32s fixture (3 chunks)
        if "shorts" in url:
            return wav[: int(11.0 * sr)], sr
        return wav, sr

    entries = build_from_urls(
        urls=urls,
        output_dir=str(out_dir),
        manifest_path=str(manifest_path),
        sample_rate=sr,
        auto_segment=True,
        auto_transcribe=True,
        subtitle_fetcher=lambda url, sub_dir: None,
        audio_fetcher=_fake_audio,
        transcriber=lambda p: f"AI 초안 전사 {os.path.basename(p)}",
    )

    assert len(entries) == 4
    assert manifest_path.exists()
    for i, entry in enumerate(entries, start=1):
        assert entry["status"] == "ai_draft_needs_review"
        assert entry["text"] == f"AI 초안 전사 clip_{i:03d}.wav"
        wav_file = out_dir / f"clip_{i:03d}.wav"
        assert wav_file.exists()
        info = sf.info(wav_file)
        assert info.samplerate == 16000
        assert info.channels == 1
        assert 3.0 <= info.duration <= 10.0

    # Must be directly readable by eval_robustness custom manifest loader
    loaded_for_eval = load_custom_audio_manifest(str(manifest_path), target_sr=16000)
    assert len(loaded_for_eval) == 4


def test_is_playlist_url_and_expand_playlist():
    """Verify playlist URL detection and flat-playlist JSON expansion."""
    assert is_playlist_url("https://www.youtube.com/playlist?list=PL_TEST_123")
    assert is_playlist_url("https://youtube.com/playlist?list=PL_XYZ")
    assert not is_playlist_url("https://www.youtube.com/watch?v=ABC123&list=RDABC123")
    assert not is_playlist_url("https://www.youtube.com/shorts/SHORT_123")

    fake_json = json.dumps({
        "entries": [
            {"id": "VID_A", "webpage_url": "https://www.youtube.com/watch?v=VID_A"},
            {"id": "VID_B", "url": "VID_B"},
        ]
    })

    class _FakeProc:
        returncode = 0
        stdout = fake_json
        stderr = ""

    with patch("src.build_field_dataset.subprocess.run", return_value=_FakeProc()):
        expanded = expand_playlist_urls(
            [
                "https://youtube.com/playlist?list=PL_TEST_123",
                "https://www.youtube.com/shorts/SHORT_123",
            ],
            yt_dlp_cmd=["yt-dlp"],
        )

    assert expanded == [
        "https://www.youtube.com/watch?v=VID_A",
        "https://www.youtube.com/watch?v=VID_B",
        "https://www.youtube.com/shorts/SHORT_123",
    ]


def test_separate_vocals_with_demucs_fallback_when_missing(tmp_path):
    """Verify --remove_bgm falls back gracefully to original WAV when demucs is absent."""
    in_wav = tmp_path / "orig.wav"
    out_wav = tmp_path / "vocals_16k.wav"
    sf.write(in_wav, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    with patch("src.build_field_dataset.resolve_demucs_cmd", return_value=None):
        res_path, used = separate_vocals_with_demucs(
            input_wav=str(in_wav),
            output_wav=str(out_wav),
            work_dir=str(tmp_path / "work"),
        )

    assert used is False
    assert res_path == str(in_wav)
    assert not out_wav.exists()


def test_separate_vocals_with_demucs_converts_to_16k_mono(tmp_path):
    """Verify Demucs vocals stem is resampled and saved as 16kHz Mono 16-bit PCM WAV."""
    in_wav = tmp_path / "orig.wav"
    out_wav = tmp_path / "vocals_16k.wav"
    work_dir = tmp_path / "work"
    sf.write(in_wav, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")

    def _fake_demucs_run(cmd, capture_output=True, text=True, check=False):
        assert "--two-stems=vocals" in cmd
        assert "htdemucs" in cmd
        out_idx = cmd.index("-o") + 1
        demucs_out = cmd[out_idx]
        vocals_dir = os.path.join(demucs_out, "htdemucs", "orig")
        os.makedirs(vocals_dir, exist_ok=True)
        # Write 44.1kHz stereo vocals.wav as Demucs normally produces
        stereo = np.ones((44100, 2), dtype=np.float32) * 0.1
        sf.write(os.path.join(vocals_dir, "vocals.wav"), stereo, 44100, subtype="PCM_16")

        class _Ok:
            returncode = 0
            stderr = ""
        return _Ok()

    with patch("src.build_field_dataset.resolve_demucs_cmd", return_value=["demucs"]):
        with patch("src.build_field_dataset.subprocess.run", side_effect=_fake_demucs_run):
            res_path, used = separate_vocals_with_demucs(
                input_wav=str(in_wav),
                output_wav=str(out_wav),
                work_dir=str(work_dir),
                sample_rate=16000,
                ffmpeg_bin=None,
            )

    assert used is True
    assert res_path == str(out_wav)
    info = sf.info(out_wav)
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.subtype == "PCM_16"


def test_crop_subtitle_region_and_merge_ocr_lines():
    """Verify 55%~92% bottom crop removes top banners and merges repeated/jittered OCR lines."""
    # Create dummy 720x1280 frame with top headline band vs bottom subtitle band vs progress bar
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[50:150, :, :] = 255   # Top news headline / station logo zone (<55%)
    frame[450:550, :, :] = 128  # Target subtitle band (55%~92%, rows 396..662)
    frame[680:715, :, :] = 64   # Bottom UI bar (>92%)

    cropped = crop_subtitle_region(frame, crop_top_ratio=0.55, crop_bottom_ratio=0.92)
    assert cropped.shape == (662 - 396, 1280, 3)
    # Top white headline must be excluded, only mid-gray target subtitle band remains
    assert int(cropped.max()) == 128
    assert int(cropped.min()) == 0

    raw_reads = [
        "",
        "적 전차",
        "적 전차 소대 출현",
        "적 전차 소대 출현",       # exact consecutive duplicate
        "적 전차 소대 출힌",       # 1-char OCR jitter
        "현시간부로 기동 개시",
        "현시간부로 기동 개시",
        "!!!",                     # pure punctuation noise
    ]
    merged = merge_ocr_subtitle_lines(raw_reads)
    assert merged == "적 전차 소대 출현 현시간부로 기동 개시"


def test_ocr_subtitle_extraction_priority_and_enrich_manifest(tmp_path):
    """Verify synthetic-frame OCR extracts bottom hardsubs, prioritizes over AI draft, and enriches manifest."""
    from PIL import Image, ImageDraw

    def _make_dummy_frame(ts_sec: float, has_bottom_text: bool = True) -> np.ndarray:
        img = Image.new("RGB", (640, 360), color=(0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Top headline decoy (y < 45% of 360 = 162): should be cropped out
        draw.rectangle([20, 20, 420, 70], fill=(255, 255, 255))
        draw.text((30, 35), "TOP_NEWS_HEADLINE", fill=(0, 0, 0))
        if has_bottom_text:
            # Center & bottom subtitle band (45%~92% of 360 = 162..331)
            tag_val = 100 if ts_sec < 1.8 else 200
            draw.rectangle([80, 240, 560, 295], fill=(tag_val, tag_val, tag_val))
            draw.text((100, 255), f"SUB_{tag_val}", fill=(0, 0, 0))
        return np.asarray(img, dtype=np.uint8)

    class _FakeOCRReader:
        def readtext(self, cropped_frame, detail=1, paragraph=False):
            # Confirm top decoy white bar (255) was removed by 45%~92% crop
            assert cropped_frame.shape[0] == int(round(360 * 0.92)) - int(round(360 * 0.45))
            peak = int(cropped_frame.max())
            if peak == 0:
                return []
            if peak <= 120:
                return [
                    ([[10, 40], [180, 40], [180, 70], [10, 70]], "본부 여기는", 0.92),
                    ([[190, 40], [340, 40], [340, 70], [190, 70]], "알파원", 0.95),
                    ([[10, 80], [200, 80], [200, 100], [10, 100]], "noise_low_conf", 0.10),
                ]
            return [([[10, 40], [320, 40], [320, 70], [10, 70]], "지원 사격 요청", 0.94)]

    reader = _FakeOCRReader()
    fake_video = tmp_path / "dummy_video.mp4"
    fake_video.write_bytes(b"fake_mp4")
    empty_video = tmp_path / "no_hardsub_video.mp4"
    empty_video.write_bytes(b"fake_mp4_no_text")

    def _fake_sampler(video_path: str, start_sec: float, end_sec: float, interval_sec: float):
        assert interval_sec == pytest.approx(0.7)
        samples = []
        t = start_sec
        while t <= end_sec + 1e-6:
            samples.append((t, _make_dummy_frame(t, has_bottom_text=(video_path == str(fake_video)))))
            t += interval_sec
        return samples

    ocr_text = extract_ocr_subtitle_for_clip(
        video_path=str(fake_video),
        start_sec=0.0,
        end_sec=2.5,
        reader=reader,
        interval_sec=0.7,
        frame_sampler=_fake_sampler,
    )
    assert ocr_text == "본부 여기는 알파원 지원 사격 요청"

    # Priority 1 OCR must overwrite YouTube subtitle when screen text >= 3 Hangul chars,
    # while preserving YouTube subtitle fallback when screen text is absent.
    out_dir = tmp_path / "field_audio"
    manifest_csv = tmp_path / "field_manifest.csv"
    sr = 16000
    t_axis = np.linspace(0, 4.0, 4 * sr, endpoint=False)
    active_wav = (0.3 * np.sin(2 * np.pi * 440.0 * t_axis)).astype(np.float32)

    sub_srt = tmp_path / "sub.ko.srt"
    sub_srt.write_text("1\n00:00:00,000 --> 00:00:03,800\n유튜브 오인식 자동자막\n", encoding="utf-8")

    asr_calls = []
    entries = build_from_urls(
        urls=[
            "https://www.youtube.com/shorts/TEST_OCR_PRIO_1",
            "https://www.youtube.com/shorts/TEST_SUB_FALLBACK_2",
        ],
        output_dir=str(out_dir),
        manifest_path=str(manifest_csv),
        sample_rate=sr,
        auto_segment=True,
        auto_transcribe=True,
        ocr_subtitles=True,
        ocr_reader=reader,
        audio_fetcher=lambda url, d, i: (active_wav, sr),
        subtitle_fetcher=lambda url, d: str(sub_srt),
        video_fetcher=lambda url, d, i: str(fake_video if "PRIO_1" in url else empty_video),
        frame_sampler=_fake_sampler,
        transcriber=lambda p: (asr_calls.append(p) or "fallback_asr"),
    )
    assert len(entries) == 2
    assert entries[0]["status"] == "ocr_extracted"
    assert entries[0]["text"] == "본부 여기는 알파원 지원 사격 요청"
    assert entries[1]["status"] == "subtitle_ok"
    assert entries[1]["text"] == "유튜브 오인식 자동자막"
    assert asr_calls == []  # ASR skipped because Priorities 1 & 2 covered both clips

    # Enrich existing manifest: OCR overwrites subtitle_ok when screen text exists,
    # and keeps subtitle_ok when screen text is absent.
    enrich_manifest = tmp_path / "enrich_manifest.csv"
    with open(enrich_manifest, "w", encoding="utf-8", newline="") as f:
        f.write("audio_filepath,text,status\n")
        f.write(f"{out_dir / 'c1.wav'},기존 유튜브 자동자막,subtitle_ok\n")
        f.write(f"{out_dir / 'c2.wav'},야 야 야,ai_draft_needs_review\n")
        f.write(f"{out_dir / 'c3.wav'},,needs_manual_text\n")
        f.write(f"{out_dir / 'c4.wav'},화면자막 없는 폴백자막,subtitle_ok\n")

    sources_path = tmp_path / "enrich_manifest.sources.json"
    with open(sources_path, "w", encoding="utf-8") as f:
        json.dump({
            str(out_dir / "c1.wav").replace("\\", "/"): {"url": "u1", "start": 0.0, "end": 2.0, "video_path": str(fake_video)},
            str(out_dir / "c2.wav").replace("\\", "/"): {"url": "u2", "start": 0.0, "end": 1.0, "video_path": str(fake_video)},
            str(out_dir / "c3.wav").replace("\\", "/"): {"url": "u3", "start": 2.0, "end": 3.0, "video_path": str(fake_video)},
            str(out_dir / "c4.wav").replace("\\", "/"): {"url": "u4", "start": 0.0, "end": 2.0, "video_path": str(empty_video)},
        }, f)

    enriched = enrich_manifest_with_ocr(
        manifest_path=str(enrich_manifest),
        ocr_reader=reader,
        frame_sampler=_fake_sampler,
    )
    assert enriched[0]["status"] == "ocr_extracted"
    assert enriched[0]["text"] == "본부 여기는 알파원"
    assert enriched[1]["status"] == "ocr_extracted"
    assert enriched[1]["text"] == "본부 여기는 알파원"
    assert enriched[2]["status"] == "ocr_extracted"
    assert enriched[2]["text"] == "지원 사격 요청"
    assert enriched[3]["status"] == "subtitle_ok"
    assert enriched[3]["text"] == "화면자막 없는 폴백자막"


def test_filter_radio_only_and_eval_loader_exclusion(tmp_path):
    """Verify --filter_radio_only excludes wideband studio / news-reporter clips cleanly."""
    sr = 16000
    t = np.linspace(0, 2.0, 2 * sr, endpoint=False)

    # 1. Pure radio narrowband speech (energy concentrated in 300~2500Hz)
    radio_wav = tmp_path / "radio_001.wav"
    sf.write(
        radio_wav,
        (0.2 * np.sin(2 * np.pi * 1000.0 * t) + 0.1 * np.sin(2 * np.pi * 1800.0 * t)).astype(np.float32),
        sr,
        subtype="PCM_16",
    )

    # 2. Clean studio wideband speech (high energy >=3000Hz + low <300Hz fundamental)
    studio_wav = tmp_path / "studio_002.wav"
    sf.write(
        studio_wav,
        (0.2 * np.sin(2 * np.pi * 180.0 * t) + 0.35 * np.sin(2 * np.pi * 4200.0 * t)).astype(np.float32),
        sr,
        subtype="PCM_16",
    )

    # 3. Narrowband audio but with news-reporting ending in text
    news_text_wav = tmp_path / "news_003.wav"
    sf.write(
        news_text_wav,
        (0.2 * np.sin(2 * np.pi * 1200.0 * t)).astype(np.float32),
        sr,
        subtype="PCM_16",
    )

    res_radio = classify_radio_clip(str(radio_wav), "마스터 여기는 브라보 투 지원 요청")
    res_studio = classify_radio_clip(str(studio_wav), "오늘 현장에서 발표했습니다")
    res_news = classify_radio_clip(str(news_text_wav), "당시 긴박했던 상황이 전해졌습니다")

    assert res_radio["is_radio"] is True
    assert res_studio["is_radio"] is False
    assert "high_freq" in res_studio["reason"] or "studio_low_band" in res_studio["reason"]
    assert res_news["is_radio"] is False
    assert "news_text" in res_news["reason"]

    manifest_csv = tmp_path / "manifest.csv"
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        f.write("audio_filepath,text,status\n")
        f.write(f"{radio_wav},마스터 여기는 브라보 투 지원 요청,subtitle_ok\n")
        f.write(f"{studio_wav},스튜디오 멘트,subtitle_ok\n")
        f.write(f"{news_text_wav},당시 상황이 전해졌습니다,subtitle_ok\n")

    filtered_entries = enrich_manifest_with_ocr(
        manifest_path=str(manifest_csv),
        ocr_subtitles=False,
        filter_radio_only=True,
    )
    assert len(filtered_entries) == 1
    assert filtered_entries[0]["audio_filepath"] == str(radio_wav).replace("\\", "/")

    audit_csv = tmp_path / "manifest.filtered_studio.csv"
    assert audit_csv.exists()
    audit_text = audit_csv.read_text(encoding="utf-8")
    assert "filtered_studio_speech" in audit_text

    # Also verify load_custom_audio_manifest skips any manually retained filtered_studio_speech row
    manual_csv = tmp_path / "manual_mixed.csv"
    with open(manual_csv, "w", encoding="utf-8", newline="") as f:
        f.write("audio_filepath,text,status\n")
        f.write(f"{radio_wav},순수 무전,subtitle_ok\n")
        f.write(f"{studio_wav},스튜디오 멘트,filtered_studio_speech\n")
    loaded = load_custom_audio_manifest(str(manual_csv))
    assert len(loaded) == 1
    assert loaded[0]["text"] == "순수 무전"


def test_prune_unused_field_audio(tmp_path):
    """Verify --prune_audio physically removes unreferenced .wav files while keeping valid ones."""
    audio_dir = tmp_path / "field_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    kept_wav = audio_dir / "clip_002.wav"
    orphan_wav = audio_dir / "clip_006.wav"
    keep_marker = audio_dir / ".gitkeep"

    for wav_p in (kept_wav, orphan_wav):
        sf.write(wav_p, np.zeros(1600, dtype=np.float32), 16000, subtype="PCM_16")
    keep_marker.write_text("", encoding="utf-8")

    manifest = tmp_path / "field_manifest.csv"
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        f.write("audio_filepath,text,status\n")
        f.write(f"{kept_wav},유효 무전,ocr_extracted\n")

    summary = prune_unused_field_audio(
        manifest_path=str(manifest),
        audio_dir=str(audio_dir),
    )
    assert summary["kept_count"] == 1
    assert summary["deleted_count"] == 1
    assert kept_wav.exists()
    assert not orphan_wav.exists()
    assert keep_marker.exists()


def test_sanitize_hallucinations_tags_watermarks_and_clean_build(tmp_path):
    """Verify automatic blocking of hallucinations/[음악]/watermarks and --clean_build reset."""
    # 1. Tag cleanup
    raw = "[음악] >> (불길) 세다 수관 좀만 밀어줘 [웃음] [박수]"
    assert clean_field_transcript(raw) == "세다 수관 좀만 밀어줘"

    # 2. Rejection rules
    assert is_non_speech_or_hallucinated("[음악] [웃음]")[0] is True
    assert is_non_speech_or_hallucinated("아 아 아 아 아 아")[0] is True
    assert is_non_speech_or_hallucinated("으아아아아아아")[0] is True
    assert is_non_speech_or_hallucinated("#kA? #기로 시 L거")[0] is True
    assert is_non_speech_or_hallucinated("무 포")[0] is True
    assert is_non_speech_or_hallucinated("15 200")[0] is True
    assert is_non_speech_or_hallucinated("포수 대탄 이동전차")[0] is False

    # 3. Repeated watermark & static title stripping
    wm_items = [
        {"url": "u1", "rel_wav_path": "a1.wav", "text": "세다 어느9월의황학동 터진다 어느9월의황학동", "status": "ocr_extracted"},
        {"url": "u1", "rel_wav_path": "a2.wav", "text": "수관 밀어줘 어느9월의황학동 잡히겠다 어느9월의황학동", "status": "ocr_extracted"},
        {"url": "u2", "rel_wav_path": "b1.wav", "text": "육군 수기사 승호대대", "status": "ocr_extracted"},
        {"url": "u2", "rel_wav_path": "b2.wav", "text": "육군 수기사 승호대대", "status": "ocr_extracted"},
    ]
    strip_repeated_video_watermarks(wm_items)
    assert wm_items[0]["text"] == "세다 터진다"
    assert wm_items[1]["text"] == "수관 밀어줘 잡히겠다"
    assert wm_items[2]["text"] == ""
    assert wm_items[3]["text"] == ""

    # 4. End-to-end build_from_urls with clean_build + hallucination/non-speech rejection & WAV removal
    sr = 16000
    wav = _make_silence_plus_sine_fixture(sr=sr)  # produces 3 VAD chunks (~4.5s, ~9s, ~9s)
    out_dir = tmp_path / "field_audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    stale_wav = out_dir / "clip_099.wav"
    sf.write(stale_wav, np.zeros(sr, dtype=np.float32), sr, subtype="PCM_16")
    manifest_csv = tmp_path / "field_manifest.csv"
    manifest_csv.write_text("audio_filepath,text,status\nstale.wav,낡은 행,subtitle_ok\n", encoding="utf-8")

    transcripts = iter([
        "아 아 아 아 아 아",                       # clip_001 -> repeat hallucination -> dropped & WAV deleted
        "[음악] (잡음) 현시간부로 전차 기동 개시",     # clip_002 -> cleaned & kept
        "[음악] [웃음]",                            # clip_003 -> non-speech -> dropped & WAV deleted
    ])
    entries = build_from_urls(
        urls=["https://www.youtube.com/shorts/TEST_SANITIZE"],
        output_dir=str(out_dir),
        manifest_path=str(manifest_csv),
        sample_rate=sr,
        auto_segment=True,
        auto_transcribe=True,
        clean_build=True,
        subtitle_fetcher=lambda url, d: None,
        audio_fetcher=lambda url, d, i: (wav, sr),
        transcriber=lambda p: next(transcripts),
    )

    assert not stale_wav.exists()
    assert len(entries) == 1
    assert entries[0]["text"] == "현시간부로 전차 기동 개시"
    assert not (out_dir / "clip_001.wav").exists()
    assert (out_dir / "clip_002.wav").exists()
    assert not (out_dir / "clip_003.wav").exists()


def test_download_subtitles_retry_on_429_and_ko_priority(tmp_path):
    """Verify 1.5~2.5s delay, HTTP 429 retry, ko/ko-KR/ko.* flags, and .ko preference over .ko-orig."""
    sub_dir = tmp_path / "subs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sleep_calls = []
    attempt_calls = []

    def _fake_sub_run(cmd, capture_output=True, text=True, check=False):
        attempt_calls.append(cmd)
        assert "--write-subs" in cmd
        assert "--write-auto-subs" in cmd
        assert "--sub-langs" in cmd
        lang_idx = cmd.index("--sub-langs") + 1
        assert cmd[lang_idx] == "ko,ko-KR,ko.*"

        if len(attempt_calls) == 1:
            class _RateLimited:
                returncode = 1
                stderr = "ERROR: Unable to download video subtitles for 'ko': HTTP Error 429: Too Many Requests"
            return _RateLimited()

        # On retry, both ko-orig and ko arrive; primary .ko.vtt should be selected
        (sub_dir / "subtitle.ko-orig.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:05.000\n자동자막\n", encoding="utf-8")
        (sub_dir / "subtitle.ko.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:05.000\n수동자막 우선 선택\n", encoding="utf-8")

        class _Ok:
            returncode = 0
            stderr = ""
        return _Ok()

    with patch("src.build_field_dataset.subprocess.run", side_effect=_fake_sub_run):
        selected = _download_subtitles_for_url(
            yt_dlp_cmd=["yt-dlp"],
            url="https://www.youtube.com/shorts/TEST_429",
            dest_dir=str(sub_dir),
            sub_lang="ko",
            request_delay_range=(1.5, 2.5),
            retry_backoff_sec=4.0,
            max_retries=1,
            sleep_fn=lambda s: sleep_calls.append(s),
        )

    assert len(attempt_calls) == 2
    assert len(sleep_calls) == 2
    assert 1.5 <= sleep_calls[0] <= 2.5
    assert sleep_calls[1] == pytest.approx(4.0)
    assert selected is not None and selected.endswith("subtitle.ko.vtt")


def test_selective_demucs_guard_skips_pure_radio_and_runs_for_bgm(tmp_path):
    """Verify Demucs runs only when BGM harmonics/percussion are detected, preserving pure radio WAVs."""
    import torch
    import torchaudio

    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    rng = np.random.default_rng(42)

    # Pure tank engine + narrowband tactical voice bursts (no BGM)
    white = rng.standard_normal(len(t)).astype(np.float32)
    freqs = np.fft.rfftfreq(len(t), 1.0)
    scale = np.where(freqs > 0, 1.0 / np.sqrt(np.maximum(freqs, 1e-6)), 0.0)
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=len(t)).astype(np.float32)
    pink = pink / (np.std(pink) + 1e-8) * 0.12

    voice = np.zeros_like(pink)
    for start_sec in (0.3, 1.6):
        i0, i1 = int(start_sec * sr), int((start_sec + 0.7) * sr)
        tt = t[i0:i1]
        voice[i0:i1] = (
            0.25 * np.sin(2 * np.pi * 500 * tt)
            + 0.15 * np.sin(2 * np.pi * 1000 * tt)
            + 0.10 * np.sin(2 * np.pi * 1500 * tt)
        )
    voice_bp = (
        torchaudio.functional.bandpass_biquad(
            torch.tensor(voice).unsqueeze(0), sr, 1400.0, 0.707
        )
        .squeeze(0)
        .numpy()
    )
    pure_radio = (voice_bp + pink * 0.6).astype(np.float32)

    # Audio with harmonic chords + drum beat BGM
    bgm = (
        0.14 * np.sin(2 * np.pi * 130.8 * t)
        + 0.12 * np.sin(2 * np.pi * 261.6 * t)
        + 0.10 * np.sin(2 * np.pi * 329.6 * t)
        + 0.10 * np.sin(2 * np.pi * 392.0 * t)
        + 0.06 * np.sin(2 * np.pi * 3136 * t)
    )
    for beat in np.arange(0.0, 3.0, 0.5):
        idx = int(beat * sr)
        bgm[idx : idx + 400] += 0.30 * rng.standard_normal(400) * np.exp(-np.arange(400) / 80.0)
    radio_with_bgm = (pure_radio + bgm).astype(np.float32)

    has_bgm_pure, _ = detect_bgm_presence(pure_radio, sample_rate=sr)
    has_bgm_music, _ = detect_bgm_presence(radio_with_bgm, sample_rate=sr)
    assert has_bgm_pure is False
    assert has_bgm_music is True

    pure_wav = tmp_path / "pure_radio.wav"
    bgm_wav = tmp_path / "with_bgm.wav"
    out_pure = tmp_path / "out_pure.wav"
    out_bgm = tmp_path / "out_bgm.wav"
    sf.write(pure_wav, pure_radio, sr, subtype="PCM_16")
    sf.write(bgm_wav, radio_with_bgm, sr, subtype="PCM_16")

    demucs_calls = []

    def _fake_demucs(cmd, capture_output=True, text=True, check=False):
        demucs_calls.append(cmd)
        out_dir = cmd[cmd.index("-o") + 1]
        vocals_dir = os.path.join(out_dir, "htdemucs", "with_bgm")
        os.makedirs(vocals_dir, exist_ok=True)
        sf.write(os.path.join(vocals_dir, "vocals.wav"), pure_radio, sr, subtype="PCM_16")

        class _Ok:
            returncode = 0
            stderr = ""
        return _Ok()

    with patch("src.build_field_dataset.resolve_demucs_cmd", return_value=["demucs"]):
        with patch("src.build_field_dataset.subprocess.run", side_effect=_fake_demucs):
            res_pure, used_pure = separate_vocals_with_demucs(
                input_wav=str(pure_wav),
                output_wav=str(out_pure),
                work_dir=str(tmp_path / "work_pure"),
                sample_rate=sr,
                selective_bgm_guard=True,
            )
            res_bgm, used_bgm = separate_vocals_with_demucs(
                input_wav=str(bgm_wav),
                output_wav=str(out_bgm),
                work_dir=str(tmp_path / "work_bgm"),
                sample_rate=sr,
                selective_bgm_guard=True,
            )

    assert used_pure is False
    assert res_pure == str(pure_wav)
    assert used_bgm is True
    assert res_bgm == str(out_bgm)
    assert len(demucs_calls) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
