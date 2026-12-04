"""Unit tests for Qwen3-ASR PeftModel mixed dtype alignment during generation."""

import os
import sys
import numpy as np
import pytest
import torch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import (
    _find_audio_tower,
    align_audio_input_dtype,
    get_audio_input_dtype,
    get_model_autocast_dtype,
)
from src.eval_metrics import _generate_transcription


def _build_mixed_dtype_qwen3_peft_model():
    """Construct a tiny Qwen3ASRForConditionalGeneration wrapped in PeftModel
    simulating prepare_model_for_kbit_training(): 1D params (bias/norm) in float32,
    multi-dim weights (conv2d weight, linear weight) in bfloat16.
    """
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    cfg = Qwen3ASRConfig(
        audio_config={
            "encoder_layers": 1,
            "d_model": 64,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 128,
            "output_dim": 64,
            "downsample_hidden_size": 16,
            "num_mel_bins": 128,
            "n_window": 50,
            "n_window_infer": 100,
        },
        text_config={
            "vocab_size": 152000,
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
        },
    )
    base_model = Qwen3ASRForConditionalGeneration(cfg).to(torch.bfloat16)

    # Simulate prepare_model_for_kbit_training(): upcast all 1D params (biases, LayerNorms) to float32
    for param in base_model.parameters():
        if param.ndim == 1:
            param.data = param.data.to(torch.float32)

    lora_cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    return get_peft_model(base_model, lora_cfg), cfg


def test_align_audio_input_dtype_unwraps_peft_model_and_syncs_conv():
    """Ensure PeftModel audio_tower.conv2d* weights, biases, and inputs match bias.dtype."""
    peft_model, _ = _build_mixed_dtype_qwen3_peft_model()

    audio_tower = _find_audio_tower(peft_model)
    assert audio_tower is not None, "Failed to locate audio_tower inside PeftModel"
    assert audio_tower.conv2d1.weight.dtype == torch.bfloat16
    assert audio_tower.conv2d1.bias.dtype == torch.float32

    assert get_audio_input_dtype(peft_model) == torch.float32

    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "input_features": torch.zeros((1, 128, 100), dtype=torch.bfloat16),
        "input_features_mask": torch.ones((1, 100), dtype=torch.long),
    }
    aligned = align_audio_input_dtype(peft_model, inputs)

    assert aligned["input_features"].dtype == torch.float32
    assert audio_tower.conv2d1.weight.dtype == torch.float32
    assert audio_tower.conv2d1.bias.dtype == torch.float32
    assert audio_tower.conv2d2.weight.dtype == torch.float32
    assert audio_tower.conv2d3.weight.dtype == torch.float32
    assert get_model_autocast_dtype(peft_model, device=torch.device("cpu")) == torch.bfloat16


def test_peft_qwen3_generate_mixed_dtype_end_to_end():
    """Verify _generate_transcription() and model.generate() pass without RuntimeError on mixed dtypes."""
    peft_model, cfg = _build_mixed_dtype_qwen3_peft_model()
    peft_model.eval()

    class _DummyTokenizer:
        def batch_decode(self, ids, skip_special_tokens=True):
            return ["language Korean<asr_text>테스트 전사 결과"]

    class _DummyProcessor:
        def __init__(self, audio_token_id: int):
            self.tokenizer = _DummyTokenizer()
            self.audio_token_id = audio_token_id

        def apply_transcription_request(self, audio, language=None):
            # 13 audio placeholder tokens match 100 mel frames (n_window=50)
            seq = [10, 11] + [self.audio_token_id] * 13 + [12, 13]
            return {
                "input_ids": torch.tensor([seq], dtype=torch.long),
                "attention_mask": torch.ones((1, len(seq)), dtype=torch.long),
                "input_features": torch.zeros((1, 128, 100), dtype=torch.float32),
                "input_features_mask": torch.ones((1, 100), dtype=torch.long),
            }

    dummy_proc = _DummyProcessor(audio_token_id=cfg.audio_token_id)
    dummy_audio = np.zeros(16000, dtype=np.float32)

    result = _generate_transcription(
        model=peft_model,
        processor=dummy_proc,
        audio_array=dummy_audio,
        sample_rate=16000,
        device=torch.device("cpu"),
        language="Korean",
        model_family="qwen3_asr",
        max_new_tokens=3,
    )
    assert result == "테스트 전사 결과"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
