"""Evaluation metrics and inference pipeline for tactical speech recognition.

Computes Word Error Rate (WER), Character Error Rate (CER), and space/punctuation-removed
Normalized CER on test/validation datasets for Whisper and Qwen3-ASR models
(base zero-shot or fine-tuned LoRA/QLoRA checkpoints).
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils import load_yaml_config, setup_logger


def _filter_non_empty_pairs(
    predictions: List[str], references: List[str]
) -> Tuple[List[str], List[str]]:
    """Filter out pairs with empty reference strings to avoid metric divide-by-zero."""
    filtered_preds: List[str] = []
    filtered_refs: List[str] = []
    for pred, ref in zip(predictions, references):
        if ref:
            filtered_preds.append(pred)
            filtered_refs.append(ref)
    return filtered_preds, filtered_refs


def compute_wer_cer(
    predictions: List[str],
    references: List[str],
    metrics: Optional[List[str]] = None,
    language: Optional[str] = None,
) -> Dict[str, float]:
    """Compute WER, CER, and space/punctuation-insensitive Normalized CER.

    Args:
        predictions: List of transcribed predicted texts.
        references: List of ground-truth reference texts.
        metrics: List of metric names (e.g. ['wer', 'cer', 'normalized_cer']).
            When 'cer' is requested, 'normalized_cer' is also computed automatically.
        language: Target language (e.g. 'Korean', 'English') for normalization rules.

    Returns:
        Dict[str, float]: Dictionary containing computed scores.
    """
    import evaluate
    from src.preprocess import normalize_for_cer

    if metrics is None:
        metrics = ["wer", "cer", "normalized_cer"]

    requested_metrics = list(dict.fromkeys(metrics))
    if "cer" in requested_metrics and "normalized_cer" not in requested_metrics:
        requested_metrics.append("normalized_cer")

    results: Dict[str, float] = {}
    for metric_name in requested_metrics:
        try:
            if metric_name == "normalized_cer":
                norm_preds = [normalize_for_cer(p, language=language) for p in predictions]
                norm_refs = [normalize_for_cer(r, language=language) for r in references]
                eval_preds, eval_refs = _filter_non_empty_pairs(norm_preds, norm_refs)
                if not eval_refs:
                    continue
                metric = evaluate.load("cer")
                score = metric.compute(predictions=eval_preds, references=eval_refs)
                results["normalized_cer"] = float(score)
            else:
                eval_preds, eval_refs = _filter_non_empty_pairs(predictions, references)
                if not eval_refs:
                    continue
                metric = evaluate.load(metric_name)
                score = metric.compute(predictions=eval_preds, references=eval_refs)
                results[metric_name] = float(score)
        except Exception as e:
            print(f"[Warning] Failed to compute metric '{metric_name}': {e}")

    return results


def _move_inputs_to_model_device(model: Any, inputs: Dict[str, Any], fallback_device: Any) -> Dict[str, Any]:
    """Move tensor inputs onto the model's input device cleanly."""
    import torch

    target_device = fallback_device
    if hasattr(model, "device"):
        target_device = model.device
    else:
        try:
            target_device = next(model.parameters()).device
        except StopIteration:
            pass

    moved: Dict[str, Any] = {}
    for k, v in inputs.items():
        moved[k] = v.to(target_device) if torch.is_tensor(v) else v
    return moved


def compute_dynamic_max_new_tokens(
    audio_array: Any,
    sample_rate: int,
    max_new_tokens: int = 256,
    tokens_per_second: float = 8.0,
    min_tokens: int = 16,
) -> int:
    """Cap max_new_tokens proportionally to audio duration (~8 tokens/sec)."""
    if sample_rate is None or sample_rate <= 0 or audio_array is None:
        return int(max_new_tokens)
    try:
        duration_sec = len(audio_array) / float(sample_rate)
    except TypeError:
        return int(max_new_tokens)
    dynamic_cap = max(int(min_tokens), int(duration_sec * float(tokens_per_second)))
    return min(int(max_new_tokens), dynamic_cap)


def _build_generation_guard_kwargs(
    max_new_tokens: int,
    repetition_penalty: Optional[float] = 1.2,
    no_repeat_ngram_size: Optional[int] = 3,
) -> Dict[str, Any]:
    """Build decoder generation kwargs with repetition-loop prevention guards."""
    kwargs: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
    if repetition_penalty is not None and float(repetition_penalty) > 1.0:
        kwargs["repetition_penalty"] = float(repetition_penalty)
    if no_repeat_ngram_size is not None and int(no_repeat_ngram_size) > 0:
        kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
    return kwargs


def _generate_transcription(
    model: Any,
    processor: Any,
    audio_array: Any,
    sample_rate: int,
    device: Any,
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 3,
    tokens_per_second_cap: float = 8.0,
) -> str:
    """Run Whisper or Qwen3-ASR generation on a single audio array and return decoded text."""
    import contextlib
    import numpy as np
    import torch
    from src.model import align_audio_input_dtype, get_model_autocast_dtype, is_qwen3_asr_family
    from src.preprocess import canonicalize_language_name, parse_qwen3_asr_output

    is_qwen3 = is_qwen3_asr_family(model_family) or getattr(
        getattr(model, "config", None), "model_type", ""
    ) == "qwen3_asr"

    effective_max_new_tokens = compute_dynamic_max_new_tokens(
        audio_array=audio_array,
        sample_rate=sample_rate,
        max_new_tokens=max_new_tokens,
        tokens_per_second=tokens_per_second_cap,
    )
    guard_kwargs = _build_generation_guard_kwargs(
        max_new_tokens=effective_max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    if is_qwen3:
        canonical_lang = canonicalize_language_name(language)
        audio_np = np.asarray(audio_array, dtype=np.float32)
        inputs = processor.apply_transcription_request(
            audio=audio_np,
            language=canonical_lang,
        )
        inputs = _move_inputs_to_model_device(model, dict(inputs), device)
        inputs = align_audio_input_dtype(model, inputs)

        input_dev = inputs["input_ids"].device
        autocast_dtype = get_model_autocast_dtype(model, device=input_dev)
        autocast_ctx = (
            torch.amp.autocast(device_type=input_dev.type, dtype=autocast_dtype)
            if autocast_dtype is not None
            else contextlib.nullcontext()
        )

        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad(), autocast_ctx:
            try:
                predicted_ids = model.generate(**inputs, **guard_kwargs)
            except TypeError:
                predicted_ids = model.generate(**inputs, max_new_tokens=effective_max_new_tokens)

        gen_ids = predicted_ids[:, prompt_len:]
        raw_decoded = processor.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return parse_qwen3_asr_output(raw_decoded)

    inputs = processor(audio_array, sampling_rate=sample_rate, return_tensors="pt")
    input_features = inputs.input_features.to(device)

    generate_kwargs: Dict[str, Any] = dict(guard_kwargs)
    if language:
        generate_kwargs["language"] = language.strip().lower()
        generate_kwargs["task"] = task

    with torch.no_grad():
        try:
            predicted_ids = model.generate(input_features, **generate_kwargs)
        except TypeError:
            try:
                predicted_ids = model.generate(input_features, **guard_kwargs)
            except TypeError:
                predicted_ids = model.generate(input_features)

    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return transcription


def run_evaluation(
    model: Any,
    processor: Any,
    dataset: Any,
    device: Optional[Any] = None,
    metrics: Optional[List[str]] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 3,
    tokens_per_second_cap: float = 8.0,
    desc: str = "Evaluating",
    logger: Optional[Any] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run inference over dataset and compute WER, CER, and Normalized CER.

    Args:
        model: Whisper or Qwen3-ASR model (base or PEFT).
        processor: Corresponding processor instance.
        dataset: Hugging Face dataset or list of dicts with 'audio' and 'text'.
        device: Torch device (CUDA/CPU).
        metrics: Metrics to evaluate (default: ['wer', 'cer', 'normalized_cer']).
        language: Target language (e.g. 'Korean', 'English').
        task: Task ('transcribe' or 'translate').
        model_family: Architecture family ('whisper' or 'qwen3_asr').
        max_new_tokens: Max tokens to generate for Speech-LLM decoding.
        desc: Progress bar description.
        logger: Logger instance.

    Returns:
        Tuple of (metric_results, detailed_sample_results).
    """
    from tqdm.auto import tqdm
    from src.model import get_default_device
    from src.preprocess import (
        extract_audio_array_and_sr,
        normalize_for_cer,
        normalize_transcript,
    )

    if device is None:
        device = get_default_device()

    if logger is None:
        logger = setup_logger("evaluate")

    model.eval()
    predictions: List[str] = []
    references: List[str] = []
    sample_records: List[Dict[str, Any]] = []

    logger.info(f"Starting inference on {len(dataset)} samples ({desc})...")
    for i in tqdm(range(len(dataset)), desc=desc):
        sample = dataset[i]
        audio_array, sample_rate, _ = extract_audio_array_and_sr(sample["audio"])
        ground_truth = sample["text"]

        transcription = _generate_transcription(
            model=model,
            processor=processor,
            audio_array=audio_array,
            sample_rate=sample_rate,
            device=device,
            language=language,
            task=task,
            model_family=model_family,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            tokens_per_second_cap=tokens_per_second_cap,
        )
        pred_clean = normalize_transcript(transcription, language=language)
        ref_clean = normalize_transcript(ground_truth, language=language)

        predictions.append(pred_clean)
        references.append(ref_clean)
        sample_records.append({
            "index": i,
            "reference": ref_clean,
            "prediction": pred_clean,
            "reference_no_space": normalize_for_cer(ref_clean, language=language),
            "prediction_no_space": normalize_for_cer(pred_clean, language=language),
        })

    metric_scores = compute_wer_cer(
        predictions, references, metrics=metrics, language=language
    )
    return metric_scores, sample_records


def evaluate_wer(
    model: Any,
    processor: Any,
    dataset: Any,
    device: Optional[Any] = None,
    metric_name: str = "wer",
    desc: str = "Inference & Evaluation",
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    max_new_tokens: int = 256,
    logger: Optional[Any] = None,
) -> Tuple[float, List[str], List[str]]:
    """Evaluate Speech-to-Text model on dataset using the specified primary metric."""
    log = logger.info if logger else print
    log(f"Loading evaluation metric: {metric_name}...")

    scores, sample_records = run_evaluation(
        model=model,
        processor=processor,
        dataset=dataset,
        device=device,
        metrics=[metric_name],
        language=language,
        task=task,
        model_family=model_family,
        max_new_tokens=max_new_tokens,
        desc=desc,
        logger=logger,
    )

    predictions = [r["prediction"] for r in sample_records]
    references = [r["reference"] for r in sample_records]
    primary_score = scores.get(metric_name, 0.0)
    return float(primary_score), predictions, references


def load_model_for_eval(
    model_id: str = "openai/whisper-small",
    checkpoint_dir: Optional[str] = None,
    device: Optional[Any] = None,
    language: Optional[str] = None,
    task: str = "transcribe",
    model_family: Optional[str] = None,
    use_4bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "auto",
) -> Tuple[Any, Any]:
    """Load base model or fine-tuned LoRA/QLoRA checkpoint for evaluation."""
    from peft import PeftModel
    from src.model import (
        configure_whisper_language,
        get_default_device,
        is_qwen3_asr_family,
        load_asr_model_and_processor,
    )

    target_device = get_default_device(device)

    base_model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=target_device,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
    )

    is_qwen3 = is_qwen3_asr_family(model_family, model_id)

    if checkpoint_dir and os.path.exists(checkpoint_dir):
        # Scan checkpoint-* subdirectories if present; otherwise use checkpoint_dir directly
        subdirs = [
            d for d in os.listdir(checkpoint_dir)
            if os.path.isdir(os.path.join(checkpoint_dir, d)) and d.startswith("checkpoint-")
        ]

        if subdirs and not os.path.exists(os.path.join(checkpoint_dir, "adapter_config.json")):
            def _extract_step(d: str) -> int:
                parts = d.split("-")
                if len(parts) >= 2 and parts[-1].isdigit():
                    return int(parts[-1])
                return 0

            latest_subdir = max(
                subdirs,
                key=lambda d: (_extract_step(d), os.path.getmtime(os.path.join(checkpoint_dir, d))),
            )
            checkpoint_dir = os.path.join(checkpoint_dir, latest_subdir)
            print(f"[INFO] 발견된 최신 체크포인트 경로: {checkpoint_dir}")
        else:
            print(f"[INFO] 지정된 체크포인트 경로: {checkpoint_dir}")

        model = PeftModel.from_pretrained(base_model, checkpoint_dir)
        if not is_qwen3:
            configure_whisper_language(model, processor=processor, language=language, task=task)
    else:
        model = base_model

    if not getattr(model, "hf_device_map", None):
        model = model.to(target_device)

    return model, processor


def main() -> None:
    """CLI entry point for standalone evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Whisper / Qwen3-ASR on Tactical Speech Dataset")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--model_family", type=str, default=None, help="whisper or qwen3_asr")
    parser.add_argument("--use_4bit", action="store_true", default=None, help="Enable 4-bit QLoRA loading")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Path to LoRA checkpoint")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--language", type=str, default=None, help="Target language (e.g. Korean)")
    parser.add_argument("--task", type=str, default=None, help="Task (e.g. transcribe)")
    parser.add_argument("--no_degrade", action="store_true", help="Disable tactical degradation")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["wer", "cer", "normalized_cer"],
        help="Metrics to compute (wer, cer, normalized_cer)",
    )
    parser.add_argument("--output_file", type=str, default=None, help="Path to save evaluation results JSON")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config) if (args.config and os.path.exists(args.config)) else {}
    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    deg_cfg = cfg.get("degradation", {})
    eval_cfg = cfg.get("evaluation", {})

    model_id = args.model_id or model_cfg.get("model_id", "openai/whisper-small")
    model_family = args.model_family or model_cfg.get("model_family", None)
    use_4bit = args.use_4bit if args.use_4bit is not None else model_cfg.get("use_4bit", False)
    bnb_quant_type = model_cfg.get("bnb_4bit_quant_type", "nf4")
    bnb_compute_dtype = model_cfg.get("bnb_4bit_compute_dtype", "auto")

    dataset_name = args.dataset_name or dataset_cfg.get("name", "openslr/librispeech_asr")
    subset = args.subset if args.subset is not None else dataset_cfg.get(
        "subset", None if dataset_name != "openslr/librispeech_asr" else "clean"
    )
    split = args.split or dataset_cfg.get("eval_split", "validation[:50]")
    language = args.language or model_cfg.get("language", None)
    task = args.task or model_cfg.get("task", "transcribe")
    sampling_rate = dataset_cfg.get("sampling_rate", 16000)
    max_new_tokens = eval_cfg.get("max_new_tokens", 256)
    repetition_penalty = float(eval_cfg.get("repetition_penalty", 1.2))
    no_repeat_ngram_size = int(eval_cfg.get("no_repeat_ngram_size", 3))
    tokens_per_second_cap = float(eval_cfg.get("tokens_per_second_cap", 8.0))

    logger = setup_logger("eval_cli")
    logger.info("Initializing evaluation pipeline...")

    from src.data_loader import load_speech_dataset
    from src.preprocess import TacticalAudioDegrader

    # 1. Load dataset
    dataset = load_speech_dataset(
        dataset_name, subset, split=split, sampling_rate=sampling_rate
    )

    # 2. Optionally apply tactical degradation
    if not args.no_degrade and deg_cfg.get("enabled", True):
        logger.info("Applying tactical audio degradation...")
        degrader = TacticalAudioDegrader(
            min_snr_db=deg_cfg.get("min_snr_db", -5.0),
            max_snr_db=deg_cfg.get("max_snr_db", 0.0),
            central_freq=deg_cfg.get("central_freq", 1400.0),
            q=deg_cfg.get("q", 0.707),
            noise_type=deg_cfg.get("noise_type", "white"),
            post_filter=bool(deg_cfg.get("post_filter", False)),
        )
        dataset = degrader.transform_dataset(dataset)

    # 3. Load model and processor
    model, processor = load_model_for_eval(
        model_id=model_id,
        checkpoint_dir=args.checkpoint_dir,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_quant_type,
        bnb_4bit_compute_dtype=bnb_compute_dtype,
    )

    # 4. Evaluate
    metric_scores, sample_records = run_evaluation(
        model=model,
        processor=processor,
        dataset=dataset,
        metrics=args.metrics,
        language=language,
        task=task,
        model_family=model_family,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        tokens_per_second_cap=tokens_per_second_cap,
        logger=logger,
    )

    logger.info("=" * 50)
    logger.info("Evaluation Results:")
    for metric_name, score in metric_scores.items():
        logger.info(f"  {metric_name.upper()}: {score * 100:.2f}%")
    logger.info("=" * 50)

    # 5. Save results if requested
    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        report = {
            "metrics": metric_scores,
            "config": vars(args),
            "samples": sample_records[:10],
        }
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved evaluation report to: {args.output_file}")


if __name__ == "__main__":
    main()
