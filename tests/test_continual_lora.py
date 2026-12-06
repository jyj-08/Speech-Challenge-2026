"""Unit tests for continual/curriculum LoRA fine-tuning via --init_adapter_dir."""

import os
import sys
from unittest.mock import patch
import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import setup_lora_model
from src.train import parse_args, run_pipeline
from src.utils import load_yaml_config


def _tiny_qwen3_base() -> Qwen3ASRForConditionalGeneration:
    cfg = Qwen3ASRConfig(
        audio_config={
            "encoder_layers": 1,
            "d_model": 32,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "output_dim": 32,
            "downsample_hidden_size": 8,
            "num_mel_bins": 128,
            "n_window": 50,
            "n_window_infer": 100,
        },
        text_config={
            "vocab_size": 1024,
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
        },
    )
    return Qwen3ASRForConditionalGeneration(cfg)


def test_setup_lora_model_continues_from_init_adapter_dir(tmp_path):
    """Verify setup_lora_model loads pre-trained LoRA weights without reinitializing lora_B to zero."""
    stage1_base = _tiny_qwen3_base()
    stage1_peft = get_peft_model(
        stage1_base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )

    # Set non-zero Stage 1 LoRA weights (fresh get_peft_model always initializes lora_B to 0.0)
    with torch.no_grad():
        for name, param in stage1_peft.named_parameters():
            if "lora_B" in name:
                param.fill_(0.42)
            elif "lora_A" in name:
                param.fill_(0.13)

    adapter_dir = tmp_path / "stage1_adapter"
    stage1_peft.save_pretrained(str(adapter_dir))

    # Stage 2: Load onto a fresh base model via init_adapter_dir
    stage2_base = _tiny_qwen3_base()
    stage2_peft = setup_lora_model(
        model=stage2_base,
        model_family="qwen3_asr",
        init_adapter_dir=str(adapter_dir),
    )

    assert isinstance(stage2_peft, PeftModel)
    lora_b_params = [
        (n, p) for n, p in stage2_peft.named_parameters() if "lora_B" in n
    ]
    assert len(lora_b_params) > 0
    for name, param in lora_b_params:
        assert param.requires_grad is True, f"{name} must be trainable (is_trainable=True)"
        assert torch.allclose(param.detach().cpu(), torch.full_like(param.detach().cpu(), 0.42)), (
            f"{name} was reset instead of continuing from Stage 1 adapter!"
        )

    lora_a_params = [p for n, p in stage2_peft.named_parameters() if "lora_A" in n]
    assert len(lora_a_params) > 0
    for param in lora_a_params:
        assert param.requires_grad is True
        assert torch.allclose(param.detach().cpu(), torch.full_like(param.detach().cpu(), 0.13))


def test_setup_lora_model_raises_on_missing_init_adapter_dir(tmp_path):
    """Verify clear FileNotFoundError when init_adapter_dir does not exist."""
    base = _tiny_qwen3_base()
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError, match="Initial LoRA adapter directory not found"):
        setup_lora_model(
            model=base,
            model_family="qwen3_asr",
            init_adapter_dir=str(missing_dir),
        )


def test_train_pipeline_passes_init_adapter_dir_with_fresh_trainer(tmp_path):
    """Verify run_pipeline loads Stage 1 adapter weights and starts fresh continual fine-tuning."""
    stage1_peft = get_peft_model(
        _tiny_qwen3_base(),
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    with torch.no_grad():
        for name, param in stage1_peft.named_parameters():
            if "lora_B" in name:
                param.fill_(0.25)

    adapter_dir = tmp_path / "stage1_ckpt"
    stage1_peft.save_pretrained(str(adapter_dir))

    captured = {}

    class _DummyTokenizer:
        pad_token_id = 0
        eos_token = "<|im_end|>"

        def apply_chat_template(self, *args, **kwargs):
            return ["prefix"]

    class _DummyProcessor:
        tokenizer = _DummyTokenizer()

        def apply_chat_template(self, *args, **kwargs):
            return ["<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"]

    class _DummyDataset:
        column_names = ["audio", "text"]

        def __len__(self):
            return 1

    def _fake_train_qwen3_asr(**kwargs):
        captured["trained_model"] = kwargs["model"]
        captured["epochs"] = kwargs["num_train_epochs"]
        captured["lr"] = kwargs["learning_rate"]
        assert "resume_from_checkpoint" not in kwargs

    with patch("src.data_loader.load_speech_dataset", return_value=_DummyDataset()):
        with patch(
            "src.preprocess.prepare_dataset_for_qwen3_asr",
            return_value=_DummyDataset(),
        ):
            with patch(
                "src.model.load_asr_model_and_processor",
                return_value=(_tiny_qwen3_base(), _DummyProcessor()),
            ):
                with patch("src.train.train_qwen3_asr", side_effect=_fake_train_qwen3_asr):
                    with patch(
                        "src.train.run_evaluation",
                        return_value=({"cer": 0.15, "normalized_cer": 0.12}, []),
                    ):
                        results = run_pipeline(
                            model_id="Qwen/Qwen3-ASR-1.7B-hf",
                            model_family="qwen3_asr",
                            language="Korean",
                            degradation_enabled=False,
                            skip_zero_shot=True,
                            init_adapter_dir=str(adapter_dir),
                            output_dir=str(tmp_path / "stage2_out"),
                            epochs=1,
                            learning_rate=5e-5,
                            eval_metric="cer",
                        )

    trained_model = captured["trained_model"]
    assert captured["epochs"] == 1
    assert captured["lr"] == pytest.approx(5e-5)
    assert results["post_ft_cer"] == pytest.approx(0.15)
    lora_b_vals = [
        p.detach().cpu() for n, p in trained_model.named_parameters() if "lora_B" in n
    ]
    assert len(lora_b_vals) > 0
    assert all(torch.allclose(v, torch.full_like(v, 0.25)) for v in lora_b_vals)


def test_train_cli_and_config_expose_init_adapter_dir(monkeypatch):
    """Verify --init_adapter_dir CLI flag and config_qwen3_korean.yaml training key."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["src/train.py", "--init_adapter_dir", "checkpoints/tactical_qwen3_korean"],
    )
    args = parse_args()
    assert args.init_adapter_dir == "checkpoints/tactical_qwen3_korean"

    cfg = load_yaml_config("configs/config_qwen3_korean.yaml")
    assert "init_adapter_dir" in cfg["training"]
    assert cfg["training"]["init_adapter_dir"] is None
