"""Unit tests for audio preprocessing and degradation pipelines."""

import os
import sys
import numpy as np
import pytest

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.preprocess import TacticalAudioDegrader, generate_pink_noise


class MockAudioDecoder:
    """Mock class simulating torchcodec AudioDecoder object (no .get() method)."""

    def __init__(self, array: np.ndarray, sampling_rate: int = 16000, path: str = "test.wav"):
        self._data = {
            "array": array,
            "sampling_rate": sampling_rate,
            "path": path,
        }

    def __getitem__(self, key: str):
        if key in self._data:
            return self._data[key]
        raise KeyError(key)

    # Intentionally has no .get() method to test robustness against AttributeError


@pytest.fixture
def sample_audio_data():
    """Generate dummy audio data fixture (1 second of 16kHz sine wave)."""
    sample_rate = 16000
    duration_sec = 1.0
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Sine wave of 440Hz
    audio_array = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return {
        "audio": {
            "array": audio_array,
            "sampling_rate": sample_rate,
            "path": "dummy_path.wav",
        },
        "text": "THIS IS A TEST AUDIO FOR DEGRADATION",
    }


def test_tactical_audio_degrader_dimensions(sample_audio_data):
    """Test that degrade_audio preserves audio length and 1D dimension without tensor errors."""
    degrader = TacticalAudioDegrader(
        min_snr_db=-5.0,
        max_snr_db=0.0,
        central_freq=1400.0,
        q=0.707,
    )

    audio_array = sample_audio_data["audio"]["array"]
    sample_rate = sample_audio_data["audio"]["sampling_rate"]

    degraded_audio = degrader.degrade_audio(audio_array, sample_rate)

    # 1. Dimension and shape check
    assert isinstance(degraded_audio, np.ndarray), "Output must be a numpy ndarray"
    assert degraded_audio.ndim == 1, f"Expected 1D audio array, got {degraded_audio.ndim}D"
    assert degraded_audio.shape == audio_array.shape, (
        f"Shape mismatch: original {audio_array.shape} vs degraded {degraded_audio.shape}"
    )

    # 2. Numerical validity check
    assert not np.isnan(degraded_audio).any(), "Degraded audio contains NaN values"
    assert not np.isinf(degraded_audio).any(), "Degraded audio contains Inf values"


def test_apply_tactical_degradation_batch_dict(sample_audio_data):
    """Test degradation on standard Hugging Face dataset batch dictionary."""
    degrader = TacticalAudioDegrader()

    processed_batch = degrader(sample_audio_data)

    # Dictionary structure preservation check
    assert "audio" in processed_batch, "Missing 'audio' key in processed batch"
    assert "text" in processed_batch, "Missing 'text' key in processed batch"

    audio_info = processed_batch["audio"]
    assert "array" in audio_info, "Missing 'array' key in batch['audio']"
    assert "sampling_rate" in audio_info, "Missing 'sampling_rate' key in batch['audio']"
    assert "path" in audio_info, "Missing 'path' key in batch['audio']"

    # Shape and values validation
    orig_length = len(sample_audio_data["audio"]["array"])
    assert len(audio_info["array"]) == orig_length, "Audio sample count changed after degradation"
    assert audio_info["sampling_rate"] == 16000, "Sampling rate was altered"


def test_apply_tactical_degradation_with_audio_decoder():
    """Test degradation on mock AudioDecoder object without .get() method (regression test)."""
    degrader = TacticalAudioDegrader()
    dummy_audio = np.random.uniform(-0.5, 0.5, 16000).astype(np.float32)

    decoder_obj = MockAudioDecoder(dummy_audio, sampling_rate=16000, path="audio_stream.wav")
    batch = {
        "audio": decoder_obj,
        "text": "DECODER COMPATIBILITY TEST",
    }

    # Should succeed without AttributeError: 'AudioDecoder' object has no attribute 'get'
    processed_batch = degrader(batch)

    assert "audio" in processed_batch
    assert isinstance(processed_batch["audio"], dict)
    assert processed_batch["audio"]["path"] == "audio_stream.wav"
    assert len(processed_batch["audio"]["array"]) == 16000


@pytest.mark.parametrize("duration_sec", [0.25, 0.5, 2.0])
def test_degrader_various_audio_lengths(duration_sec):
    """Test degradation across various audio lengths (ensures no fixed tensor dimension bounds)."""
    degrader = TacticalAudioDegrader()
    sr = 16000
    n_samples = int(sr * duration_sec)
    dummy_audio = np.random.uniform(-0.8, 0.8, n_samples).astype(np.float32)

    result = degrader.degrade_audio(dummy_audio, sample_rate=sr)
    assert len(result) == n_samples
    assert result.ndim == 1


def _spectral_centroid_hz(wave: np.ndarray, sr: int = 16000) -> float:
    freqs = np.fft.rfftfreq(len(wave), d=1.0 / sr)
    power = np.abs(np.fft.rfft(wave)) ** 2
    return float(np.sum(freqs * power) / (np.sum(power) + 1e-12))


def test_pink_noise_and_post_filter_lower_spectral_centroid():
    """Verify Pink Noise (1/f) + post_filter lowers >3kHz energy and Spectral Centroid vs AWGN."""
    np.random.seed(42)
    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, endpoint=False)
    voice_like = (
        0.35 * np.sin(2 * np.pi * 500 * t)
        + 0.25 * np.sin(2 * np.pi * 1000 * t)
        + 0.15 * np.sin(2 * np.pi * 1500 * t)
    ).astype(np.float32)

    pink = generate_pink_noise(len(voice_like))
    assert pink.shape == voice_like.shape
    assert np.std(pink) == pytest.approx(1.0, rel=0.05)
    assert not np.isnan(pink).any()

    # Check 1/f spectral decay: low band (100-500Hz) power > high band (3000-7500Hz) power
    freqs = np.fft.rfftfreq(len(pink), d=1.0 / sr)
    pink_psd = np.abs(np.fft.rfft(pink)) ** 2
    low_band_pwr = np.mean(pink_psd[(freqs >= 100) & (freqs <= 500)])
    high_band_pwr = np.mean(pink_psd[(freqs >= 3000) & (freqs <= 7500)])
    assert low_band_pwr > high_band_pwr * 5.0

    white_degrader = TacticalAudioDegrader(
        min_snr_db=0.0, max_snr_db=0.0, noise_type="white", post_filter=False
    )
    pink_post_degrader = TacticalAudioDegrader(
        min_snr_db=0.0, max_snr_db=0.0, noise_type="pink", post_filter=True
    )
    mixed_post_degrader = TacticalAudioDegrader(
        min_snr_db=0.0, max_snr_db=0.0, noise_type="mixed", post_filter=True
    )

    white_out = white_degrader.degrade_audio(voice_like, sr)
    pink_out = pink_post_degrader.degrade_audio(voice_like, sr)
    mixed_out = mixed_post_degrader.degrade_audio(voice_like, sr)

    assert white_out.shape == pink_out.shape == mixed_out.shape == voice_like.shape
    assert not np.isnan(pink_out).any() and not np.isnan(mixed_out).any()

    centroid_white = _spectral_centroid_hz(white_out, sr)
    centroid_pink_post = _spectral_centroid_hz(pink_out, sr)
    centroid_mixed_post = _spectral_centroid_hz(mixed_out, sr)

    assert centroid_pink_post < centroid_white * 0.7
    assert centroid_mixed_post < centroid_white * 0.7
    assert centroid_pink_post < 2200.0
    assert centroid_mixed_post < 2200.0


if __name__ == "__main__":
    # Allow running directly via python tests/test_preprocess.py
    import pytest

    pytest.main([__file__, "-v"])
