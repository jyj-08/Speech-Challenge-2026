"""Evaluation metrics and inference pipeline for tactical speech recognition.

Computes Word Error Rate (WER), Character Error Rate (CER), and space/punctuation-removed
Normalized CER on test/validation datasets for base Whisper models or fine-tuned LoRA checkpoints.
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


def _generate_transcription(
    model: Any,
    processor: Any,
    audio_array: Any,
    sample_rate: int,
    device: Any,
    language: Optional[str] = None,
    task: str = "transcribe",
) -> str:
    """Run Whisper generation on a single audio array and return decoded text."""
    import torch

    inputs = processor(audio_array, sampling_rate=sample_rate, return_tensors="pt")
    input_features = inputs.input_features.to(device)

    generate_kwargs: Dict[str, Any] = {}
    if language:
        generate_kwargs["language"] = language.strip().lower()
        generate_kwargs["task"] = task

    with torch.no_grad():
        try:
            predicted_ids = model.generate(input_features, **generate_kwargs)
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
    desc: str = "Evaluating",
    logger: Optional[Any] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    """Run inference over dataset and compute WER, CER, and Normalized CER.

    Args:
        model: Whisper model or PEFT Whisper model.
        processor: WhisperProcessor instance.
        dataset: Hugging Face dataset or list of dicts with 'audio' and 'text'.
        device: Torch device (CUDA/CPU).
        metrics: Metrics to evaluate (default: ['wer', 'cer', 'normalized_cer']).
        language: Target language (e.g. 'Korean', 'English').
        task: Whisper task ('transcribe' or 'translate').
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
) -> Tuple[Any, Any]:
    """Load base model or fine-tuned LoRA checkpoint for evaluation."""
    from peft import PeftModel
    from src.model import (
        configure_whisper_language,
        get_default_device,
        load_whisper_model_and_processor,
    )

    if device is None:
        device = get_default_device()

    base_model, processor = load_whisper_model_and_processor(
        model_id, device=device, language=language, task=task
    )

    if checkpoint_dir and os.path.exists(checkpoint_dir):
        # checkpoint- 로 시작하는 하위 디렉토리 목록 스캔
        subdirs = [
            d for d in os.listdir(checkpoint_dir)
            if os.path.isdir(os.path.join(checkpoint_dir, d)) and d.startswith("checkpoint-")
        ]

        if subdirs:
            # step 번호(숫자) 기준 또는 최종 수정 시간 기준으로 가장 최신 디렉토리 선택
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
        configure_whisper_language(model, processor=processor, language=language, task=task)
    else:
        model = base_model

    return model.to(device), processor


def main() -> None:
    """CLI entry point for standalone evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Whisper on Tactical Speech Dataset")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Path to LoRA checkpoint")
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--subset", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--language", type=str, default=None, help="Target language (e.g. Korean)")
    parser.add_argument("--task", type=str, default=None, help="Whisper task (e.g. transcribe)")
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

    model_id = args.model_id or model_cfg.get("model_id", "openai/whisper-small")
    dataset_name = args.dataset_name or dataset_cfg.get("name", "openslr/librispeech_asr")
    subset = args.subset if args.subset is not None else dataset_cfg.get(
        "subset", None if dataset_name != "openslr/librispeech_asr" else "clean"
    )
    split = args.split or dataset_cfg.get("eval_split", "validation[:50]")
    language = args.language or model_cfg.get("language", None)
    task = args.task or model_cfg.get("task", "transcribe")
    sampling_rate = dataset_cfg.get("sampling_rate", 16000)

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
        )
        dataset = degrader.transform_dataset(dataset)

    # 3. Load model and processor
    model, processor = load_model_for_eval(
        model_id, args.checkpoint_dir, language=language, task=task
    )

    # 4. Evaluate
    metric_scores, sample_records = run_evaluation(
        model=model,
        processor=processor,
        dataset=dataset,
        metrics=args.metrics,
        language=language,
        task=task,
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
