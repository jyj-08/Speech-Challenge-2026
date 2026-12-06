"""Unit tests for decoder repetition-loop prevention and dynamic max_new_tokens."""

import os
import sys
import numpy as np
import pytest
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.eval_metrics import _generate_transcription
from src.eval_robustness import compute_dynamic_max_new_tokens
from src.utils import load_yaml_config


def test_compute_dynamic_max_new_tokens():
    """Verify dynamic max_new_tokens enforces ~8 tokens/sec with min=16 floor and global ceiling."""
    sr = 16000
    assert compute_dynamic_max_new_tokens(np.zeros(sr * 1), sr, max_new_tokens=256) == 16
    assert compute_dynamic_max_new_tokens(np.zeros(sr * 5), sr, max_new_tokens=256) == 40
    assert compute_dynamic_max_new_tokens(np.zeros(sr * 60), sr, max_new_tokens=256) == 256
    # Respect tighter explicit global limit when below 16
    assert compute_dynamic_max_new_tokens(np.zeros(sr * 1), sr, max_new_tokens=3) == 3


def test_generate_transcription_passes_repetition_guards_qwen3_and_whisper():
    """Verify repetition_penalty=1.2, no_repeat_ngram_size=3, and dynamic cap reach model.generate."""
    sr = 16000
    audio_5s = np.zeros(sr * 5, dtype=np.float32)

    # 1. Mock Qwen3-ASR model & processor
    qwen_recorded_kwargs = {}

    class _QwenCfg:
        model_type = "qwen3_asr"

    class _MockQwenModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _QwenCfg()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def generate(self, **kwargs):
            qwen_recorded_kwargs.update(kwargs)
            prompt_len = kwargs["input_ids"].shape[1]
            return torch.ones((1, prompt_len + 2), dtype=torch.long)

    class _MockQwenTokenizer:
        def batch_decode(self, ids, skip_special_tokens=True):
            return ["language Korean<asr_text>사격 끝 이상무"]

    class _MockQwenProcessor:
        tokenizer = _MockQwenTokenizer()

        def apply_transcription_request(self, audio, language=None):
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
                "attention_mask": torch.ones((1, 3), dtype=torch.long),
            }

    qwen_out = _generate_transcription(
        model=_MockQwenModel(),
        processor=_MockQwenProcessor(),
        audio_array=audio_5s,
        sample_rate=sr,
        device=torch.device("cpu"),
        language="Korean",
        model_family="qwen3_asr",
        max_new_tokens=256,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    assert qwen_out == "사격 끝 이상무"
    assert qwen_recorded_kwargs["repetition_penalty"] == pytest.approx(1.2)
    assert qwen_recorded_kwargs["no_repeat_ngram_size"] == 3
    assert qwen_recorded_kwargs["max_new_tokens"] == 40

    # 2. Mock Whisper model & processor
    whisper_recorded_kwargs = {}

    class _WhisperCfg:
        model_type = "whisper"

    class _MockWhisperModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _WhisperCfg()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_features, **kwargs):
            whisper_recorded_kwargs.update(kwargs)
            return torch.ones((1, 4), dtype=torch.long)

    class _MockWhisperProcessor:
        def __call__(self, audio, sampling_rate=16000, return_tensors="pt"):
            class _Batch:
                input_features = torch.zeros((1, 80, 100), dtype=torch.float32)

            return _Batch()

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["포수 대탄 이동전차"]

    whisper_out = _generate_transcription(
        model=_MockWhisperModel(),
        processor=_MockWhisperProcessor(),
        audio_array=audio_5s,
        sample_rate=sr,
        device=torch.device("cpu"),
        language="Korean",
        model_family="whisper",
        max_new_tokens=256,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
    )
    assert whisper_out == "포수 대탄 이동전차"
    assert whisper_recorded_kwargs["repetition_penalty"] == pytest.approx(1.2)
    assert whisper_recorded_kwargs["no_repeat_ngram_size"] == 3
    assert whisper_recorded_kwargs["max_new_tokens"] == 40


def test_config_qwen3_korean_realism_and_eval_defaults():
    """Verify config_qwen3_korean.yaml enables Pink/Mixed noise + post_filter + repetition guards."""
    cfg = load_yaml_config("configs/config_qwen3_korean.yaml")
    deg_cfg = cfg["degradation"]
    eval_cfg = cfg["evaluation"]

    assert deg_cfg["noise_type"] in ("pink", "mixed")
    assert deg_cfg["post_filter"] is True
    assert eval_cfg["repetition_penalty"] == pytest.approx(1.2)
    assert eval_cfg["no_repeat_ngram_size"] == 3
    assert eval_cfg["tokens_per_second_cap"] == 8
