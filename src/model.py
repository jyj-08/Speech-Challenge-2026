"""Transformer model loading and PEFT/LoRA configuration module."""

from typing import Any, List, Optional, Tuple, Union
import torch
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def get_default_device() -> torch.device:
    """Return cuda device if available, else cpu."""
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def configure_whisper_language(
    model: Any,
    processor: Optional[Any] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> None:
    """Explicitly configure Whisper generation_config and tokenizer for target language/task.

    Ensures inference and training force the target language (e.g. 'korean') instead of
    drifting to English or auto-detecting an incorrect language under heavy noise.
    """
    if not language:
        return

    lang_norm = language.strip().lower()

    if processor is not None and hasattr(processor, "tokenizer"):
        if hasattr(processor.tokenizer, "set_prefix_tokens"):
            processor.tokenizer.set_prefix_tokens(language=lang_norm, task=task)

    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.language = lang_norm
        model.generation_config.task = task
        model.generation_config.forced_decoder_ids = None

    if hasattr(model, "config") and hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None


def load_whisper_model_and_processor(
    model_id: str = "openai/whisper-small",
    device: Optional[Union[str, torch.device]] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> Tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    """Load pretrained Whisper model and processor with optional language/task binding.

    Args:
        model_id: Hugging Face model identifier (default: "openai/whisper-small").
        device: Target torch device. If None, auto-detects CUDA/CPU.
        language: Optional target language (e.g., "Korean", "English").
        task: Whisper task mode ("transcribe" or "translate").

    Returns:
        Tuple of (model, processor).
    """
    if device is None:
        device = get_default_device()
    else:
        device = torch.device(device)

    print(f"Loading Whisper model and processor from '{model_id}'...")
    print(f"Target device: {device} | Language: {language or 'auto'} | Task: {task}")

    if language:
        processor = WhisperProcessor.from_pretrained(
            model_id, language=language, task=task
        )
    else:
        processor = WhisperProcessor.from_pretrained(model_id)

    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(device)
    configure_whisper_language(model, processor=processor, language=language, task=task)

    return model, processor


def setup_lora_model(
    model: WhisperForConditionalGeneration,
    r: int = 8,
    lora_alpha: int = 32,
    target_modules: Optional[List[str]] = None,
    lora_dropout: float = 0.05,
    bias: str = "none",
    language: Optional[str] = None,
    task: str = "transcribe",
) -> PeftModel:
    """Wrap Whisper model with LoRA (Low-Rank Adaptation) using PEFT.

    Args:
        model: Base Whisper model.
        r: LoRA rank dimension.
        lora_alpha: LoRA scaling factor.
        target_modules: Module names to apply LoRA (defaults to ["q_proj", "v_proj"]).
        lora_dropout: Dropout probability for LoRA layers.
        bias: Bias training configuration ("none", "all", "lora_only").
        language: Optional target language to enforce on generation_config.
        task: Whisper task mode ("transcribe" or "translate").

    Returns:
        PeftModel: LoRA-wrapped trainable model.
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    print(
        f"Configuring LoRA (r={r}, lora_alpha={lora_alpha}, "
        f"target_modules={target_modules}, dropout={lora_dropout})..."
    )
    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias=bias,
    )
    peft_model = get_peft_model(model, lora_config)
    configure_whisper_language(peft_model, language=language, task=task)
    peft_model.print_trainable_parameters()
    return peft_model
