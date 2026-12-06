"""Robustness cross-evaluation script for tactical speech recognition.

Provides two evaluation modes:
1. SNR Curve Evaluation ('snr'):
   Evaluates Baseline (Zero-shot) and LoRA fine-tuned models across progressive
   noise severity levels: Clean -> 10dB -> 5dB -> 0dB -> -5dB on identical samples,
   reporting CER, Normalized CER, and WER comparisons as a summary table and JSON.

2. Custom Battlefield Audio Evaluation ('custom'):
   Loads real-world radio/field .wav recordings with ground-truth transcripts from
   a CSV or JSONL manifest and measures Baseline vs LoRA CER / Normalized CER / WER.
"""

import argparse
import csv
import gc
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.eval_metrics import compute_dynamic_max_new_tokens
from src.utils import load_yaml_config, set_seed, setup_logger


def _parse_snr_levels(raw_levels: List[str]) -> List[Tuple[str, Optional[float]]]:
    """Parse SNR level strings (e.g., ['clean', '10', '5', '0', '-5'])."""
    parsed: List[Tuple[str, Optional[float]]] = []
    for item in raw_levels:
        token = str(item).strip()
        if token.lower() in ("clean", "none", "inf"):
            parsed.append(("Clean", None))
        else:
            snr_val = float(token.lower().replace("db", ""))
            label = f"{snr_val:g}dB"
            parsed.append((label, snr_val))
    return parsed


def _apply_fixed_snr_degradation(
    dataset: Any,
    snr_db: Optional[float],
    central_freq: float = 1400.0,
    q: float = 0.707,
    apply_bandpass: bool = True,
    noise_type: str = "white",
    post_filter: bool = False,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build deterministic degraded sample list for a single SNR condition."""
    from src.preprocess import TacticalAudioDegrader, extract_audio_array_and_sr

    set_seed(seed)
    samples: List[Dict[str, Any]] = []

    if snr_db is None:
        for i in range(len(dataset)):
            item = dataset[i]
            audio_arr, sr, path = extract_audio_array_and_sr(item["audio"])
            samples.append({
                "audio": {"array": np.array(audio_arr, dtype=np.float32), "sampling_rate": sr, "path": path},
                "text": item["text"],
            })
        return samples

    degrader = TacticalAudioDegrader(
        min_snr_db=snr_db,
        max_snr_db=snr_db,
        central_freq=central_freq,
        q=q,
        noise_type=noise_type,
        post_filter=post_filter,
    )

    for i in range(len(dataset)):
        item = dataset[i]
        audio_arr, sr, path = extract_audio_array_and_sr(item["audio"])
        audio_np = np.array(audio_arr, dtype=np.float32)

        if apply_bandpass:
            degraded = degrader.degrade_audio(audio_np, sr)
        else:
            degraded = degrader.mix_noise(audio_np, sr)

        samples.append({
            "audio": {"array": degraded, "sampling_rate": sr, "path": path},
            "text": item["text"],
        })

    return samples


def _find_first_key(row: Dict[str, Any], candidates: Tuple[str, ...]) -> Optional[str]:
    """Find the first matching column key in a manifest row."""
    for key in candidates:
        if key in row and row[key] not in (None, ""):
            return key
    return None


def load_custom_audio_manifest(
    manifest_path: str,
    audio_dir: Optional[str] = None,
    target_sr: int = 16000,
) -> List[Dict[str, Any]]:
    """Load custom .wav recordings and transcripts from CSV or JSONL manifest.

    Supported audio path column names: audio_filepath, audio_path, path, file, wav_path, audio
    Supported transcript column names: text, transcript, transcription, sentence, label
    """
    from src.preprocess import decode_audio_bytes_or_path

    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Custom manifest file not found: {manifest_path}")

    rows: List[Dict[str, Any]] = []
    ext = os.path.splitext(manifest_path)[1].lower()

    if ext == ".csv":
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    elif ext in (".jsonl", ".json"):
        with open(manifest_path, "r", encoding="utf-8") as f:
            if ext == ".jsonl":
                rows = [json.loads(line) for line in f if line.strip()]
            else:
                loaded = json.load(f)
                rows = loaded if isinstance(loaded, list) else loaded.get("samples", [])
    else:
        raise ValueError(f"Unsupported manifest format '{ext}'. Use .csv, .jsonl, or .json.")

    if not rows:
        raise ValueError(f"No entries found in manifest: {manifest_path}")

    base_dir = audio_dir or os.path.dirname(os.path.abspath(manifest_path))
    dataset_items: List[Dict[str, Any]] = []

    for idx, row in enumerate(rows):
        row_status = str(row.get("status") or "").strip().lower()
        if row_status == "filtered_studio_speech":
            continue

        path_key = _find_first_key(
            row, ("audio_filepath", "audio_path", "path", "file", "wav_path", "audio")
        )
        text_key = _find_first_key(row, ("text", "transcript", "transcription", "sentence", "label"))

        if path_key is None or text_key is None:
            raise ValueError(
                f"Row {idx} missing required audio path or transcript column. Keys: {list(row.keys())}"
            )

        raw_path = str(row[path_key]).strip()
        if os.path.isabs(raw_path):
            resolved_path = raw_path
        elif audio_dir is not None:
            candidate = os.path.join(audio_dir, raw_path)
            resolved_path = candidate if os.path.exists(candidate) else raw_path
        else:
            manifest_rel = os.path.join(base_dir, raw_path)
            resolved_path = manifest_rel if os.path.exists(manifest_rel) else raw_path

        if not os.path.exists(resolved_path):
            raise FileNotFoundError(f"Audio file not found (row {idx}): {resolved_path}")

        audio_array, sr = decode_audio_bytes_or_path(
            audio_path=resolved_path, target_sr=target_sr
        )

        dataset_items.append({
            "audio": {"array": audio_array, "sampling_rate": sr, "path": resolved_path},
            "text": str(row[text_key]),
        })

    return dataset_items


def _release_model(model: Any) -> None:
    """Release model memory and clear CUDA cache between baseline and LoRA runs."""
    import torch

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _format_pct(value: Optional[float]) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _format_delta(base_val: Optional[float], lora_val: Optional[float]) -> str:
    if base_val is None or lora_val is None:
        return "N/A"
    diff = (lora_val - base_val) * 100.0
    return f"{diff:+.2f}%p"


def print_robustness_table(rows: List[Dict[str, Any]], logger: Optional[Any] = None) -> None:
    """Print formatted comparison table of Baseline vs LoRA across conditions."""
    log = logger.info if logger else print

    header = (
        f"{'Condition':<14} | {'Base CER':>9} | {'LoRA CER':>9} | {'Delta CER':>10} | "
        f"{'Base NormCER':>12} | {'LoRA NormCER':>12} | {'Base WER':>9} | {'LoRA WER':>9}"
    )
    sep = "-" * len(header)

    log("\n" + "=" * len(header))
    log("Robustness Cross-Evaluation Summary")
    log("=" * len(header))
    log(header)
    log(sep)

    for r in rows:
        base_m = r.get("baseline_metrics", {})
        lora_m = r.get("lora_metrics", {}) or {}
        line = (
            f"{r['condition']:<14} | "
            f"{_format_pct(base_m.get('cer')):>9} | "
            f"{_format_pct(lora_m.get('cer')):>9} | "
            f"{_format_delta(base_m.get('cer'), lora_m.get('cer')):>10} | "
            f"{_format_pct(base_m.get('normalized_cer')):>12} | "
            f"{_format_pct(lora_m.get('normalized_cer')):>12} | "
            f"{_format_pct(base_m.get('wer')):>9} | "
            f"{_format_pct(lora_m.get('wer')):>9}"
        )
        log(line)

    log("=" * len(header))


def run_snr_curve_evaluation(
    model_id: str,
    checkpoint_dir: Optional[str],
    dataset_name: str,
    subset: Optional[str],
    split: str,
    snr_levels: List[Tuple[str, Optional[float]]],
    language: Optional[str],
    task: str,
    sampling_rate: int,
    central_freq: float,
    q: float,
    apply_bandpass: bool,
    seed: int,
    logger: Any,
    noise_type: str = "white",
    post_filter: bool = False,
    model_family: Optional[str] = None,
    use_4bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "auto",
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 3,
    tokens_per_second_cap: float = 8.0,
) -> Dict[str, Any]:
    """Evaluate Baseline and LoRA models across progressive SNR degradation steps."""
    from src.data_loader import load_speech_dataset
    from src.eval_metrics import load_model_for_eval, run_evaluation
    from src.model import get_default_device, load_asr_model_and_processor

    device = get_default_device()
    raw_dataset = load_speech_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        sampling_rate=sampling_rate,
    )

    # Pre-generate deterministic audio sets per SNR so Baseline & LoRA see identical waveforms
    degraded_sets: Dict[str, List[Dict[str, Any]]] = {}
    for idx, (label, snr_val) in enumerate(snr_levels):
        logger.info(f"Preparing evaluation slice for condition '{label}'...")
        degraded_sets[label] = _apply_fixed_snr_degradation(
            raw_dataset,
            snr_db=snr_val,
            central_freq=central_freq,
            q=q,
            apply_bandpass=apply_bandpass,
            noise_type=noise_type,
            post_filter=post_filter,
            seed=seed + idx,
        )

    metrics_list = ["wer", "cer", "normalized_cer"]
    results_by_condition: Dict[str, Dict[str, Any]] = {
        label: {"condition": label, "snr_db": snr_val, "baseline_metrics": {}, "lora_metrics": None}
        for label, snr_val in snr_levels
    }

    # 1. Baseline (Zero-shot) evaluation across all SNR levels
    logger.info(f"Loading Baseline model: {model_id} (family={model_family or 'auto'}, 4bit={use_4bit})")
    base_model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
    )
    for label, _ in snr_levels:
        scores, _ = run_evaluation(
            model=base_model,
            processor=processor,
            dataset=degraded_sets[label],
            device=device,
            metrics=metrics_list,
            language=language,
            task=task,
            model_family=model_family,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            tokens_per_second_cap=tokens_per_second_cap,
            desc=f"Baseline [{label}]",
            logger=logger,
        )
        results_by_condition[label]["baseline_metrics"] = scores

    _release_model(base_model)

    # 2. LoRA Fine-tuned model evaluation across all SNR levels (if checkpoint_dir provided)
    if checkpoint_dir:
        logger.info(f"Loading LoRA checkpoint from: {checkpoint_dir}")
        lora_model, lora_processor = load_model_for_eval(
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
            device=device,
            language=language,
            task=task,
            model_family=model_family,
            use_4bit=use_4bit,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        )
        for label, _ in snr_levels:
            scores, _ = run_evaluation(
                model=lora_model,
                processor=lora_processor,
                dataset=degraded_sets[label],
                device=device,
                metrics=metrics_list,
                language=language,
                task=task,
                model_family=model_family,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                tokens_per_second_cap=tokens_per_second_cap,
                desc=f"LoRA [{label}]",
                logger=logger,
            )
            results_by_condition[label]["lora_metrics"] = scores

        _release_model(lora_model)

    ordered_rows = [results_by_condition[label] for label, _ in snr_levels]
    print_robustness_table(ordered_rows, logger=logger)

    return {
        "mode": "snr_curve",
        "model_id": model_id,
        "model_family": model_family,
        "use_4bit": use_4bit,
        "checkpoint_dir": checkpoint_dir,
        "dataset": {"name": dataset_name, "subset": subset, "split": split, "num_samples": len(raw_dataset)},
        "language": language,
        "task": task,
        "apply_bandpass": apply_bandpass,
        "results": ordered_rows,
    }


def run_custom_audio_evaluation(
    model_id: str,
    checkpoint_dir: Optional[str],
    manifest_path: str,
    audio_dir: Optional[str],
    language: Optional[str],
    task: str,
    sampling_rate: int,
    logger: Any,
    model_family: Optional[str] = None,
    use_4bit: bool = False,
    bnb_4bit_quant_type: str = "nf4",
    bnb_4bit_compute_dtype: str = "auto",
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    no_repeat_ngram_size: int = 3,
    tokens_per_second_cap: float = 8.0,
) -> Dict[str, Any]:
    """Evaluate Baseline and LoRA models on real-world custom .wav recordings."""
    from src.eval_metrics import load_model_for_eval, run_evaluation
    from src.model import get_default_device, load_asr_model_and_processor

    device = get_default_device()
    custom_dataset = load_custom_audio_manifest(
        manifest_path=manifest_path, audio_dir=audio_dir, target_sr=sampling_rate
    )
    logger.info(f"Loaded {len(custom_dataset)} custom audio sample(s) from '{manifest_path}'.")

    metrics_list = ["wer", "cer", "normalized_cer"]
    base_model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
    )
    base_scores, base_samples = run_evaluation(
        model=base_model,
        processor=processor,
        dataset=custom_dataset,
        device=device,
        metrics=metrics_list,
        language=language,
        task=task,
        model_family=model_family,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        tokens_per_second_cap=tokens_per_second_cap,
        desc="Baseline [Custom WAV]",
        logger=logger,
    )
    _release_model(base_model)

    lora_scores = None
    lora_samples = None
    if checkpoint_dir:
        lora_model, lora_processor = load_model_for_eval(
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
            device=device,
            language=language,
            task=task,
            model_family=model_family,
            use_4bit=use_4bit,
            bnb_4bit_quant_type=bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=bnb_4bit_compute_dtype,
        )
        lora_scores, lora_samples = run_evaluation(
            model=lora_model,
            processor=lora_processor,
            dataset=custom_dataset,
            device=device,
            metrics=metrics_list,
            language=language,
            task=task,
            model_family=model_family,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            tokens_per_second_cap=tokens_per_second_cap,
            desc="LoRA [Custom WAV]",
            logger=logger,
        )
        _release_model(lora_model)

    row = {
        "condition": "Custom_WAV",
        "snr_db": None,
        "baseline_metrics": base_scores,
        "lora_metrics": lora_scores,
    }
    print_robustness_table([row], logger=logger)

    sample_comparisons: List[Dict[str, Any]] = []
    for idx in range(len(base_samples)):
        entry: Dict[str, Any] = {
            "index": idx,
            "audio_path": custom_dataset[idx]["audio"]["path"],
            "reference": base_samples[idx]["reference"],
            "baseline_prediction": base_samples[idx]["prediction"],
        }
        if lora_samples is not None:
            entry["lora_prediction"] = lora_samples[idx]["prediction"]
        sample_comparisons.append(entry)

    return {
        "mode": "custom_audio",
        "model_id": model_id,
        "model_family": model_family,
        "use_4bit": use_4bit,
        "checkpoint_dir": checkpoint_dir,
        "manifest_path": manifest_path,
        "num_samples": len(custom_dataset),
        "language": language,
        "task": task,
        "results": [row],
        "samples": sample_comparisons,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Robustness Cross-Evaluation for Tactical Whisper (SNR Curve & Custom WAV)"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["snr", "custom"],
        default="snr",
        help="Evaluation mode: 'snr' for Clean->-5dB curve, 'custom' for real WAV manifest",
    )
    parser.add_argument("--model_id", type=str, default=None, help="Base Hugging Face model ID")
    parser.add_argument("--model_family", type=str, default=None, help="whisper or qwen3_asr")
    parser.add_argument("--use_4bit", action="store_true", default=None, help="Enable 4-bit QLoRA loading")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Path to LoRA checkpoint directory")
    parser.add_argument("--language", type=str, default=None, help="Target language (e.g., Korean)")
    parser.add_argument("--task", type=str, default=None, help="Whisper task (default: transcribe)")
    # SNR Curve mode args
    parser.add_argument("--dataset_name", type=str, default=None, help="HF dataset name")
    parser.add_argument("--subset", type=str, default=None, help="Dataset subset/config")
    parser.add_argument("--split", type=str, default=None, help="Evaluation split (e.g., validation[:50] or test[:50])")
    parser.add_argument(
        "--snr_levels",
        nargs="+",
        default=["clean", "10", "5", "0", "-5"],
        help="SNR sequence to test (default: clean 10 5 0 -5)",
    )
    parser.add_argument("--no_bandpass", action="store_true", help="Skip bandpass filter in SNR curve evaluation")
    # Custom WAV mode args
    parser.add_argument(
        "--custom_manifest",
        type=str,
        default=None,
        help="Path to CSV or JSONL manifest containing audio paths and ground-truth texts",
    )
    parser.add_argument(
        "--audio_dir",
        type=str,
        default=None,
        help="Optional base directory for relative audio paths in custom manifest",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible noise synthesis")
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=None,
        help="Decoder repetition penalty to suppress hallucination loops (default: 1.2)",
    )
    parser.add_argument(
        "--no_repeat_ngram_size",
        type=int,
        default=None,
        help="Prevent repeating n-grams of this size during decoding (default: 3)",
    )
    parser.add_argument(
        "--tokens_per_second_cap",
        type=float,
        default=None,
        help="Dynamic max_new_tokens cap per second of audio (default: 8.0)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="checkpoints/robustness_eval.json",
        help="Output JSON report path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config) if (args.config and os.path.exists(args.config)) else {}

    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    deg_cfg = cfg.get("degradation", {})
    train_cfg = cfg.get("training", {})
    eval_cfg = cfg.get("evaluation", {})

    model_id = args.model_id or model_cfg.get("model_id", "openai/whisper-small")
    model_family = args.model_family or model_cfg.get("model_family", None)
    use_4bit = args.use_4bit if args.use_4bit is not None else model_cfg.get("use_4bit", False)
    bnb_quant_type = model_cfg.get("bnb_4bit_quant_type", "nf4")
    bnb_compute_dtype = model_cfg.get("bnb_4bit_compute_dtype", "auto")
    max_new_tokens = eval_cfg.get("max_new_tokens", 256)
    repetition_penalty = (
        args.repetition_penalty
        if args.repetition_penalty is not None
        else float(eval_cfg.get("repetition_penalty", 1.2))
    )
    no_repeat_ngram_size = (
        args.no_repeat_ngram_size
        if args.no_repeat_ngram_size is not None
        else int(eval_cfg.get("no_repeat_ngram_size", 3))
    )
    tokens_per_second_cap = (
        args.tokens_per_second_cap
        if args.tokens_per_second_cap is not None
        else float(eval_cfg.get("tokens_per_second_cap", 8.0))
    )

    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None and args.config:
        candidate = train_cfg.get("output_dir")
        if candidate and os.path.exists(candidate):
            checkpoint_dir = candidate

    language = args.language or model_cfg.get("language", None)
    task = args.task or model_cfg.get("task", "transcribe")
    sampling_rate = dataset_cfg.get("sampling_rate", 16000)

    logger = setup_logger("eval_robustness")
    mode = "custom" if args.custom_manifest else args.mode

    if mode == "custom":
        if not args.custom_manifest:
            raise ValueError("--custom_manifest is required when --mode custom is selected.")
        report = run_custom_audio_evaluation(
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
            manifest_path=args.custom_manifest,
            audio_dir=args.audio_dir,
            language=language,
            task=task,
            sampling_rate=sampling_rate,
            logger=logger,
            model_family=model_family,
            use_4bit=use_4bit,
            bnb_4bit_quant_type=bnb_quant_type,
            bnb_4bit_compute_dtype=bnb_compute_dtype,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            tokens_per_second_cap=tokens_per_second_cap,
        )
    else:
        dataset_name = args.dataset_name or dataset_cfg.get("name", "openslr/librispeech_asr")
        default_subset = None if dataset_name != "openslr/librispeech_asr" else "clean"
        subset = args.subset if args.subset is not None else dataset_cfg.get("subset", default_subset)
        split = args.split or dataset_cfg.get("eval_split", "validation[:50]")
        snr_levels = _parse_snr_levels(args.snr_levels)

        report = run_snr_curve_evaluation(
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
            dataset_name=dataset_name,
            subset=subset,
            split=split,
            snr_levels=snr_levels,
            language=language,
            task=task,
            sampling_rate=sampling_rate,
            central_freq=deg_cfg.get("central_freq", 1400.0),
            q=deg_cfg.get("q", 0.707),
            apply_bandpass=not args.no_bandpass,
            noise_type=deg_cfg.get("noise_type", "white"),
            post_filter=bool(deg_cfg.get("post_filter", False)),
            seed=args.seed,
            logger=logger,
            model_family=model_family,
            use_4bit=use_4bit,
            bnb_4bit_quant_type=bnb_quant_type,
            bnb_4bit_compute_dtype=bnb_compute_dtype,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            tokens_per_second_cap=tokens_per_second_cap,
        )

    if args.output_file:
        out_dir = os.path.dirname(os.path.abspath(args.output_file))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved robustness evaluation report to: {args.output_file}")


if __name__ == "__main__":
    main()

