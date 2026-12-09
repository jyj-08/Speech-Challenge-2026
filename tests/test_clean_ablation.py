"""Unit tests for Clean-only LoRA ablation (--no_augmentation & config_qwen3_korean_clean.yaml)."""

import json
import os
import sys
from unittest.mock import patch
import numpy as np
import pytest

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.preprocess import TacticalAudioDegrader
from src.train import parse_args, resolve_augmentation_enabled, run_pipeline
from src.utils import load_yaml_config


def test_degrader_preserves_exact_waveform_when_augmentation_disabled():
    """Verify enable_augmentation=False bypasses bandpass, noise, and post-filter completely."""
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    clean_wave = (
        0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 4000 * t)
    ).astype(np.float32)

    degrader = TacticalAudioDegrader(
        min_snr_db=-5.0,
        max_snr_db=0.0,
        central_freq=1400.0,
        q=0.707,
        noise_type="mixed",
        post_filter=True,
        enable_augmentation=False,
    )

    out_wave = degrader.degrade_audio(clean_wave, sr)
    assert np.array_equal(out_wave, clean_wave)

    batch = {
        "audio": {"array": clean_wave, "sampling_rate": sr, "path": "clean.wav"},
        "text": "원본 클린 음성 테스트",
    }
    processed = degrader(batch)
    assert np.array_equal(processed["audio"]["array"], clean_wave)
    assert processed["audio"]["sampling_rate"] == sr


def test_no_augmentation_cli_flag_and_config_resolution(monkeypatch):
    """Verify --no_augmentation CLI flag and YAML audio.enable_augmentation resolution."""
    monkeypatch.setattr(sys, "argv", ["src/train.py", "--no_augmentation"])
    args = parse_args()
    assert args.no_augmentation is True

    cfg_enabled = {"audio": {"enable_augmentation": True}, "degradation": {"enabled": True}}
    assert resolve_augmentation_enabled(False, cfg_enabled) is True
    assert resolve_augmentation_enabled(True, cfg_enabled) is False

    cfg_audio_off = {"audio": {"enable_augmentation": False}, "degradation": {"enabled": True}}
    assert resolve_augmentation_enabled(False, cfg_audio_off) is False


def test_clean_config_matches_stage1_hyperparameters_exactly():
    """Verify config_qwen3_korean_clean.yaml disables augmentation while matching Stage 1 100%."""
    base_cfg = load_yaml_config("configs/config_qwen3_korean.yaml")
    clean_cfg = load_yaml_config("configs/config_qwen3_korean_clean.yaml")

    assert base_cfg["audio"]["enable_augmentation"] is True
    assert clean_cfg["audio"]["enable_augmentation"] is False
    assert clean_cfg["degradation"]["enabled"] is False
    assert resolve_augmentation_enabled(False, clean_cfg) is False
    assert clean_cfg["training"]["output_dir"].endswith("tactical_qwen3_korean_clean")

    # Every non-augmentation hyperparameter must remain 100% identical to Stage 1
    assert clean_cfg["experiment"]["seed"] == base_cfg["experiment"]["seed"]
    assert clean_cfg["model"] == base_cfg["model"]
    assert clean_cfg["dataset"] == base_cfg["dataset"]
    assert clean_cfg["lora"] == base_cfg["lora"]
    assert clean_cfg["evaluation"] == base_cfg["evaluation"]

    for key in (
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "logging_steps",
        "fp16",
        "gradient_checkpointing",
        "skip_zero_shot",
    ):
        assert clean_cfg["training"][key] == base_cfg["training"][key], f"Mismatch on training.{key}"


def test_run_pipeline_skips_degrader_and_preserves_clean_waveform(tmp_path):
    """Verify run_pipeline(degradation_enabled=False) passes raw clean waveforms directly to preprocessing."""
    sr = 16000
    clean_wave = (0.3 * np.sin(2 * np.pi * 600 * np.linspace(0, 0.5, sr // 2))).astype(np.float32)

    class _CleanDataset:
        column_names = ["audio", "text"]

        def __init__(self, wave):
            self._items = [
                {"audio": {"array": wave, "sampling_rate": sr, "path": "clean.wav"}, "text": "테스트"}
            ]

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

    raw_ds = _CleanDataset(clean_wave)
    received = {}

    def _capture_prepare(ds, **kwargs):
        received["wave"] = ds[0]["audio"]["array"]
        return ds

    class _DummyModel:
        config = type("Cfg", (), {"use_cache": True})()

    with patch("src.data_loader.load_speech_dataset", return_value=raw_ds):
        with patch("src.preprocess.TacticalAudioDegrader") as mock_degrader_cls:
            with patch(
                "src.model.load_asr_model_and_processor",
                return_value=(_DummyModel(), object()),
            ):
                with patch(
                    "src.preprocess.prepare_dataset_for_qwen3_asr",
                    side_effect=_capture_prepare,
                ):
                    with patch("src.model.setup_lora_model", return_value=_DummyModel()):
                        with patch("src.train.train_qwen3_asr"):
                            with patch(
                                "src.train.run_evaluation",
                                return_value=({"cer": 0.1, "normalized_cer": 0.08}, []),
                            ):
                                run_pipeline(
                                    model_id="Qwen/Qwen3-ASR-1.7B-hf",
                                    model_family="qwen3_asr",
                                    language="Korean",
                                    degradation_enabled=False,
                                    skip_zero_shot=True,
                                    output_dir=str(tmp_path / "clean_out"),
                                    eval_metric="cer",
                                )

    mock_degrader_cls.assert_not_called()
    assert np.array_equal(received["wave"], clean_wave)


def test_colab_notebook_json_valid_and_includes_clean_ablation():
    """Verify notebooks/run_on_colab.ipynb is valid JSON with Clean-only ablation cells."""
    with open("notebooks/run_on_colab.ipynb", "r", encoding="utf-8") as f:
        nb = json.load(f)

    assert nb["nbformat"] == 4
    all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "config_qwen3_korean_clean.yaml" in all_source
    assert "--no_augmentation" in all_source
    assert "tactical_qwen3_korean_clean" in all_source
    assert "--mode custom" in all_source
    assert "--mode snr" in all_source
