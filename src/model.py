"""Transformer model loading and PEFT/QLoRA configuration module.

Supports both encoder-decoder Whisper models and Speech-LLM Qwen3-ASR models
(including 4-bit NF4 QLoRA via bitsandbytes for Colab T4 16GB VRAM compatibility).
"""

import os
from typing import Any, List, Optional, Tuple, Union
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

try:
    from transformers import Qwen3ASRForConditionalGeneration
except ImportError:
    Qwen3ASRForConditionalGeneration = None


_QWEN3_HF_REPO_MAP = {
    "Qwen/Qwen3-ASR-1.7B": "Qwen/Qwen3-ASR-1.7B-hf",
    "Qwen/Qwen3-ASR-0.6B": "Qwen/Qwen3-ASR-0.6B-hf",
}


def get_default_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve torch device ('auto' or None -> cuda:0 if available else cpu)."""
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def is_qwen3_asr_family(
    model_family: Optional[str] = None,
    model_id: Optional[str] = None,
) -> bool:
    """Return True if model_family or model_id refers to a Qwen3-ASR architecture."""
    if model_family:
        return model_family.strip().lower() in ("qwen3_asr", "qwen3-asr", "qwen3")
    if model_id:
        low = model_id.lower()
        return "qwen3-asr" in low or "qwen3_asr" in low
    return False


def resolve_qwen3_model_id(model_id: str) -> str:
    """Map legacy Qwen/Qwen3-ASR-* IDs to native transformers -hf repos."""
    if model_id in _QWEN3_HF_REPO_MAP:
        mapped = _QWEN3_HF_REPO_MAP[model_id]
        print(
            f"[INFO] Mapping '{model_id}' -> '{mapped}' for native transformers >= 5.0 "
            f"Qwen3ASRForConditionalGeneration & 4-bit QLoRA compatibility."
        )
        return mapped
    return model_id


def resolve_compute_dtype(
    dtype_pref: Optional[str] = "auto",
    device: Optional[torch.device] = None,
) -> torch.dtype:
    """Resolve compute dtype based on hardware support and user preference."""
    target_device = device if device is not None else get_default_device()
    if target_device.type != "cuda":
        return torch.float32

    pref = (dtype_pref or "auto").strip().lower()
    if pref in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        print("[WARN] bfloat16 not supported on this GPU; falling back to float16.")
        return torch.float16
    if pref in ("fp16", "float16", "half"):
        return torch.float16
    if pref in ("fp32", "float32"):
        return torch.float32

    # "auto": bfloat16 on Ampere+ GPUs, float16 on T4/Volta/Turing
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _find_audio_tower(model: Any) -> Optional[Any]:
    """Locate audio_tower inside raw or nested PeftModel wrappers."""
    cur = model
    for _ in range(5):
        if hasattr(cur, "audio_tower"):
            return getattr(cur, "audio_tower")
        if hasattr(cur, "model") and getattr(cur, "model") is not cur:
            cur = getattr(cur, "model")
        elif hasattr(cur, "base_model") and getattr(cur, "base_model") is not cur:
            cur = getattr(cur, "base_model")
        else:
            break

    if hasattr(model, "named_modules"):
        for name, mod in model.named_modules():
            if name == "audio_tower" or name.endswith(".audio_tower"):
                return mod
    return None


def get_model_autocast_dtype(model: Any, device: Optional[torch.device] = None) -> Optional[torch.dtype]:
    """Determine safe autocast compute dtype for mixed-precision / 4-bit QLoRA inference."""
    target_device = device if device is not None else getattr(model, "device", None)
    dev_type = target_device.type if target_device is not None else "cpu"

    # Prefer 4-bit quantization compute dtype if present (e.g. bfloat16 on L4/A100, float16 on T4)
    if hasattr(model, "modules"):
        for mod in model.modules():
            qstate = getattr(mod, "quant_state", None)
            if qstate is not None and getattr(qstate, "dtype", None) in (torch.float16, torch.bfloat16):
                c_dtype = qstate.dtype
                if dev_type == "cuda" or c_dtype == torch.bfloat16:
                    return c_dtype

    # Otherwise check multi-dim non-1D weights (e.g. conv_out, lm_head, unquantized Linear)
    audio_tower = _find_audio_tower(model)
    if audio_tower is not None:
        conv_out = getattr(audio_tower, "conv_out", None)
        if conv_out is not None and hasattr(conv_out, "weight") and conv_out.weight.dtype in (
            torch.float16,
            torch.bfloat16,
        ):
            c_dtype = conv_out.weight.dtype
            if dev_type == "cuda" or c_dtype == torch.bfloat16:
                return c_dtype

    for param in model.parameters():
        if param.is_floating_point() and param.ndim >= 2 and param.dtype in (torch.float16, torch.bfloat16):
            if dev_type == "cuda" or param.dtype == torch.bfloat16:
                return param.dtype
    return None


def get_audio_input_dtype(model: Any) -> Optional[torch.dtype]:
    """Inspect expected floating-point dtype for audio encoder conv layers.

    Prefers conv2d1.bias.dtype (e.g. float32 after prepare_model_for_kbit_training)
    over weight.dtype to avoid F.conv2d input/weight/bias dtype mismatches.
    """
    audio_tower = _find_audio_tower(model)
    if audio_tower is not None:
        conv1 = getattr(audio_tower, "conv2d1", None)
        if conv1 is not None:
            if getattr(conv1, "bias", None) is not None:
                return conv1.bias.dtype
            if hasattr(conv1, "weight"):
                return conv1.weight.dtype
        for param in audio_tower.parameters():
            if param.is_floating_point():
                return param.dtype
    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    return getattr(model, "dtype", None)


def align_audio_input_dtype(model: Any, inputs: dict) -> dict:
    """Ensure audio conv weight/bias and floating-point inputs share a consistent dtype."""
    target_dtype = get_audio_input_dtype(model)
    if target_dtype is None:
        return inputs

    audio_tower = _find_audio_tower(model)
    if audio_tower is not None:
        for mod in audio_tower.modules():
            if isinstance(mod, torch.nn.Conv2d):
                has_bias = getattr(mod, "bias", None) is not None
                conv_dtype = mod.bias.dtype if has_bias else target_dtype
                if mod.weight.dtype != conv_dtype:
                    mod.weight.data = mod.weight.data.to(dtype=conv_dtype)
                if has_bias and mod.bias.dtype != conv_dtype:
                    mod.bias.data = mod.bias.data.to(dtype=conv_dtype)
                target_dtype = conv_dtype

    for k, v in list(inputs.items()):
        if torch.is_tensor(v) and v.is_floating_point() and v.dtype != target_dtype:
            inputs[k] = v.to(dtype=target_dtype)
    return inputs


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


def _load_qwen3_asr_model_and_processor(
    model_id: str,
    device: torch.device,
    use_4bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "auto",
) -> Tuple[Any, Any]:
    """Load Qwen3-ASR processor and model with optional 4-bit bitsandbytes QLoRA."""
    if Qwen3ASRForConditionalGeneration is None:
        raise ImportError(
            "Qwen3ASRForConditionalGeneration requires transformers >= 5.0.0. "
            "Please run: pip install -U transformers>=5.0.0"
        )

    resolved_id = resolve_qwen3_model_id(model_id)
    compute_dtype = resolve_compute_dtype(bnb_4bit_compute_dtype, device=device)

    print(f"Loading Qwen3-ASR model and processor from '{resolved_id}'...")
    print(f"Target device: {device} | 4-bit QLoRA: {use_4bit} | Compute dtype: {compute_dtype}")

    processor = AutoProcessor.from_pretrained(resolved_id)
    if getattr(processor, "tokenizer", None) is not None and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if use_4bit and device.type != "cuda":
        print(
            "[WARN] 4-bit bitsandbytes quantization requires a CUDA GPU. "
            "Falling back to full-precision float32 on CPU."
        )
        use_4bit = False

    if use_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "use_4bit=True requires 'bitsandbytes'. Install it via: pip install bitsandbytes"
            ) from exc

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            resolved_id,
            quantization_config=bnb_config,
            device_map="auto",
        )
    else:
        model = Qwen3ASRForConditionalGeneration.from_pretrained(
            resolved_id,
            torch_dtype=compute_dtype,
        ).to(device)

    return model, processor


def load_asr_model_and_processor(
    model_id: str = "openai/whisper-small",
    device: Optional[Union[str, torch.device]] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    use_4bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "auto",
) -> Tuple[Any, Any]:
    """Unified loader for Whisper and Qwen3-ASR models and processors."""
    target_device = get_default_device(device)

    if is_qwen3_asr_family(model_family, model_id):
        return _load_qwen3_asr_model_and_processor(
            model_id=model_id,
            device=target_device,
            use_4bit=use_4bit,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        )

    print(f"Loading Whisper model and processor from '{model_id}'...")
    print(f"Target device: {target_device} | Language: {language or 'auto'} | Task: {task}")

    if language:
        processor = WhisperProcessor.from_pretrained(
            model_id, language=language, task=task
        )
    else:
        processor = WhisperProcessor.from_pretrained(model_id)

    model = WhisperForConditionalGeneration.from_pretrained(model_id).to(target_device)
    configure_whisper_language(model, processor=processor, language=language, task=task)

    return model, processor


def load_whisper_model_and_processor(
    model_id: str = "openai/whisper-small",
    device: Optional[Union[str, torch.device]] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> Tuple[WhisperForConditionalGeneration, WhisperProcessor]:
    """Backward-compatible wrapper for loading Whisper models and processors."""
    return load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task=task,
        model_family="whisper",
    )


def setup_lora_model(
    model: Any,
    r: int = 8,
    lora_alpha: int = 32,
    target_modules: Optional[List[str]] = None,
    lora_dropout: float = 0.05,
    bias: str = "none",
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    use_4bit: bool = False,
    gradient_checkpointing: bool = False,
    init_adapter_dir: Optional[str] = None,
) -> PeftModel:
    """Wrap ASR model (Whisper or Qwen3-ASR) with LoRA/QLoRA or resume from an existing adapter.

    When `init_adapter_dir` is provided, loads pre-trained LoRA adapter weights via
    `PeftModel.from_pretrained(..., is_trainable=True)` instead of initializing random weights.
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    is_qwen3 = is_qwen3_asr_family(model_family) or getattr(
        getattr(model, "config", None), "model_type", ""
    ) == "qwen3_asr"

    is_quantized = (
        use_4bit
        or getattr(model, "is_loaded_in_4bit", False)
        or getattr(model, "is_loaded_in_8bit", False)
    )

    if is_quantized:
        print(
            f"Preparing quantized model for k-bit QLoRA training "
            f"(gradient_checkpointing={gradient_checkpointing})..."
        )
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing
        )
    elif gradient_checkpointing and is_qwen3:
        if hasattr(model, "config"):
            model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    if init_adapter_dir:
        if not os.path.exists(init_adapter_dir):
            raise FileNotFoundError(
                f"Initial LoRA adapter directory not found: {init_adapter_dir}"
            )
        print(
            f"Loading existing {'QLoRA' if is_quantized else 'LoRA'} adapter weights "
            f"for continual fine-tuning from: {init_adapter_dir}"
        )
        peft_model = PeftModel.from_pretrained(model, init_adapter_dir, is_trainable=True)
        if gradient_checkpointing and is_qwen3 and hasattr(peft_model, "config"):
            peft_model.config.use_cache = False
    else:
        print(
            f"Configuring {'QLoRA' if is_quantized else 'LoRA'} "
            f"(family={'qwen3_asr' if is_qwen3 else 'whisper'}, r={r}, lora_alpha={lora_alpha}, "
            f"target_modules={target_modules}, dropout={lora_dropout})..."
        )

        lora_kwargs = dict(
            r=r,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            lora_dropout=lora_dropout,
            bias=bias,
        )
        if is_qwen3:
            lora_kwargs["task_type"] = "CAUSAL_LM"

        lora_config = LoraConfig(**lora_kwargs)
        peft_model = get_peft_model(model, lora_config)

    if not is_qwen3:
        configure_whisper_language(peft_model, language=language, task=task)

    peft_model.print_trainable_parameters()
    return peft_model
