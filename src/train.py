"""Main training and evaluation pipeline for tactical speech recognition.

Integrates data loading, degradation, preprocessing, LoRA modeling, and training.
Supports YAML configuration, multilingual (English / Korean) Whisper binding,
reproducible experiment tracking, and fast dry-runs via max_steps.
Supports flexible LoRA hyperparameters (rank, alpha, target modules) for ablation studies.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure project root is in sys.path when running script directly
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from src.utils import load_yaml_config, set_seed, setup_logger

# Import evaluation logic from eval_metrics module (avoids shadowing official Hugging Face evaluate)
try:
    from src.eval_metrics import evaluate_wer, run_evaluation
except ImportError:
    from eval_metrics import evaluate_wer, run_evaluation


def train_whisper(
    model: Any,
    train_dataset: Any,
    data_collator: Any,
    output_dir: str = "./checkpoints/tactical_whisper",
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    num_train_epochs: int = 2,
    max_steps: int = -1,
    logging_steps: int = 5,
    fp16: Optional[bool] = None,
    logger: Optional[Any] = None,
) -> Any:
    """Configure Seq2SeqTrainer and run LoRA fine-tuning for Whisper."""
    import torch
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments

    log = logger.info if logger else print

    cuda_available = torch.cuda.is_available()
    use_fp16 = cuda_available if fp16 is None else (bool(fp16) and cuda_available)

    log("Configuring Seq2SeqTrainingArguments...")
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        logging_steps=logging_steps,
        remove_unused_columns=False,
        label_names=["labels"],
        fp16=use_fp16,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    step_info = f"Max Steps: {max_steps}" if max_steps > 0 else f"Epochs: {num_train_epochs}"
    log(f"Starting model training ({step_info}, Batch Size: {batch_size}, FP16: {use_fp16})...")
    trainer.train()
    log("Model fine-tuning finished successfully!")
    return trainer


def _resolve_eval_metrics(primary_metric: str, language: Optional[str]) -> List[str]:
    """Determine list of evaluation metrics based on primary metric and language."""
    metric = (primary_metric or "wer").lower()
    if metric == "all":
        return ["wer", "cer", "normalized_cer"]
    if language and language.strip().lower() in ("korean", "ko"):
        return ["cer", "normalized_cer", "wer"]
    if metric == "cer":
        return ["cer", "normalized_cer"]
    return [metric]


def run_pipeline(
    model_id: str = "openai/whisper-small",
    dataset_name: str = "openslr/librispeech_asr",
    subset: Optional[str] = "clean",
    split: Optional[str] = "validation[:50]",
    eval_split: Optional[str] = None,
    data_files: Optional[Union[str, List[str]]] = None,
    sampling_rate: int = 16000,
    language: Optional[str] = None,
    task: str = "transcribe",
    normalize_text: bool = True,
    degradation_enabled: bool = True,
    min_snr_db: float = -5.0,
    max_snr_db: float = 0.0,
    central_freq: float = 1400.0,
    q: float = 0.707,
    output_dir: str = "./checkpoints/tactical_whisper",
    epochs: int = 2,
    max_steps: int = -1,
    batch_size: int = 4,
    learning_rate: float = 1e-3,
    logging_steps: int = 5,
    fp16: Optional[bool] = None,
    seed: int = 42,
    skip_zero_shot: bool = False,
    lora_r: int = 8,
    lora_alpha: int = 32,
    lora_target_modules: Optional[List[str]] = None,
    lora_dropout: float = 0.05,
    lora_bias: str = "none",
    eval_metric: str = "wer",
    logger: Optional[Any] = None,
) -> Dict[str, float]:
    """Run full end-to-end tactical speech recognition training and evaluation pipeline."""
    if logger is None:
        logger = setup_logger("train_pipeline")

    # Set random seed for reproducibility
    set_seed(seed)

    from src.data_loader import load_speech_dataset
    from src.model import (
        configure_whisper_language,
        get_default_device,
        load_whisper_model_and_processor,
        setup_lora_model,
    )
    from src.preprocess import (
        DataCollatorSpeechSeq2SeqWithPadding,
        TacticalAudioDegrader,
        prepare_dataset_for_whisper,
    )

    device = get_default_device()
    logger.info(
        f"Executing pipeline on device: {device} | Language: {language or 'auto'} | Task: {task}"
    )

    # 1. Download and load raw clean dataset (Hub or local files)
    raw_train_dataset = load_speech_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        data_files=data_files,
        sampling_rate=sampling_rate,
    )

    if eval_split and eval_split != split and data_files is None:
        raw_eval_dataset = load_speech_dataset(
            dataset_name=dataset_name,
            subset=subset,
            split=eval_split,
            sampling_rate=sampling_rate,
        )
    else:
        raw_eval_dataset = None

    # 2. Apply tactical battlefield degradation (narrowband radio + Gaussian noise)
    if degradation_enabled:
        degrader = TacticalAudioDegrader(
            min_snr_db=min_snr_db,
            max_snr_db=max_snr_db,
            central_freq=central_freq,
            q=q,
        )
        tactical_train_dataset = degrader.transform_dataset(raw_train_dataset)
        tactical_eval_dataset = (
            degrader.transform_dataset(raw_eval_dataset)
            if raw_eval_dataset is not None
            else tactical_train_dataset
        )
    else:
        tactical_train_dataset = raw_train_dataset
        tactical_eval_dataset = (
            raw_eval_dataset if raw_eval_dataset is not None else raw_train_dataset
        )

    # 3. Load base model and processor (with explicit language/task binding)
    model, processor = load_whisper_model_and_processor(
        model_id=model_id, device=device, language=language, task=task
    )

    eval_metrics_list = _resolve_eval_metrics(eval_metric, language)
    primary_key = "cer" if (language and language.lower() in ("korean", "ko") and eval_metric == "cer") else eval_metrics_list[0]

    # 4. Zero-shot baseline evaluation
    zero_shot_scores: Optional[Dict[str, float]] = None
    if not skip_zero_shot:
        logger.info("\n--- [Step 1] Zero-shot Baseline Evaluation ---")
        zero_shot_scores, zero_records = run_evaluation(
            model=model,
            processor=processor,
            dataset=tactical_eval_dataset,
            device=device,
            metrics=eval_metrics_list,
            language=language,
            task=task,
            desc="Zero-shot Evaluation",
            logger=logger,
        )
        logger.info("========================================")
        for m_name, m_val in zero_shot_scores.items():
            logger.info(f"Extreme Tactical Zero-shot {m_name.upper()}: {m_val * 100:.2f}%")
        logger.info("========================================")
        if zero_records:
            logger.info(f"[Reference]:  {zero_records[0]['reference']}")
            logger.info(f"[Prediction]: {zero_records[0]['prediction']}")

    # 5. Preprocess dataset for Whisper (Mel-spectrogram & Token IDs)
    logger.info("\n--- [Step 2] Dataset Preprocessing for Whisper Training ---")
    prepared_dataset = prepare_dataset_for_whisper(
        tactical_train_dataset,
        processor=processor,
        language=language,
        task=task,
        normalize_text=normalize_text,
    )
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # 6. LoRA Model Setup (dynamically configured from YAML config / args)
    if lora_target_modules is None:
        lora_target_modules = ["q_proj", "v_proj"]

    logger.info(
        f"\n--- [Step 3] LoRA Setup (r={lora_r}, alpha={lora_alpha}, "
        f"targets={lora_target_modules}, dropout={lora_dropout}) ---"
    )
    peft_model = setup_lora_model(
        model=model,
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        bias=lora_bias,
        language=language,
        task=task,
    )

    # 7. Model Fine-Tuning
    logger.info("\n--- [Step 4] LoRA Fine-Tuning ---")
    train_whisper(
        model=peft_model,
        train_dataset=prepared_dataset,
        data_collator=data_collator,
        output_dir=output_dir,
        batch_size=batch_size,
        learning_rate=learning_rate,
        num_train_epochs=epochs,
        max_steps=max_steps,
        logging_steps=logging_steps,
        fp16=fp16,
        logger=logger,
    )

    # Re-ensure generation_config language/task stays bound before post-FT eval
    configure_whisper_language(peft_model, processor=processor, language=language, task=task)

    # 8. Post Fine-Tuning Evaluation
    logger.info("\n--- [Step 5] Post Fine-Tuning Evaluation ---")
    ft_scores, ft_records = run_evaluation(
        model=peft_model,
        processor=processor,
        dataset=tactical_eval_dataset,
        device=device,
        metrics=eval_metrics_list,
        language=language,
        task=task,
        desc="Post Fine-Tuning Evaluation",
        logger=logger,
    )
    logger.info("========================================")
    for m_name, m_val in ft_scores.items():
        logger.info(f"Post Fine-Tuning {m_name.upper()}: {m_val * 100:.2f}%")
        if zero_shot_scores is not None and m_name in zero_shot_scores:
            diff = zero_shot_scores[m_name] - m_val
            logger.info(f"  -> {m_name.upper()} Improvement: {diff * 100:+.2f}%p (Absolute)")
    logger.info("========================================")
    if ft_records:
        logger.info(f"[Reference]:     {ft_records[0]['reference']}")
        logger.info(f"[FT Prediction]: {ft_records[0]['prediction']}")

    results: Dict[str, float] = {}
    for m_name, m_val in ft_scores.items():
        results[f"post_ft_{m_name}"] = m_val
    if zero_shot_scores is not None:
        for m_name, m_val in zero_shot_scores.items():
            results[f"zero_shot_{m_name}"] = m_val
    if primary_key in ft_scores:
        results["post_ft_primary"] = ft_scores[primary_key]

    return results


def parse_args() -> argparse.Namespace:
    """Parse command line arguments with optional YAML config support."""
    parser = argparse.ArgumentParser(
        description="Speech Challenge 2026 - Tactical Whisper Training Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file (e.g., configs/default_config.yaml, configs/config_korean.yaml)",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Hugging Face model ID (default: openai/whisper-small)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Whisper target language (e.g., Korean, English)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Whisper task (default: transcribe)",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="Dataset name (default: openslr/librispeech_asr)",
    )
    parser.add_argument(
        "--subset",
        type=str,
        default=None,
        help="Dataset configuration/subset (e.g., clean, or none)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Training dataset split (default: validation[:50])",
    )
    parser.add_argument(
        "--eval_split",
        type=str,
        default=None,
        help="Evaluation dataset split (defaults to same split as training if omitted)",
    )
    parser.add_argument(
        "--data_files",
        type=str,
        default=None,
        help="Path to local data files (e.g. data/raw/*.parquet)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Training output directory (default: ./checkpoints/tactical_whisper)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (default: 2)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Total number of training steps (overrides epochs if > 0, useful for dry-run)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size per device (default: 4)",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate (default: 1e-3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--skip_zero_shot",
        action="store_true",
        default=None,
        help="Skip initial zero-shot baseline evaluation",
    )
    # LoRA Ablation CLI Arguments
    parser.add_argument(
        "--lora_r",
        type=int,
        default=None,
        help="LoRA rank dimension (default from config or 8)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=None,
        help="LoRA alpha scaling parameter (default from config or 32)",
    )
    parser.add_argument(
        "--lora_target_modules",
        nargs="+",
        default=None,
        help="Target module names for LoRA (e.g. --lora_target_modules q_proj v_proj)",
    )
    parser.add_argument(
        "--lora_dropout",
        type=float,
        default=None,
        help="LoRA dropout probability (default from config or 0.05)",
    )
    parser.add_argument(
        "--lora_bias",
        type=str,
        default=None,
        help="LoRA bias mode (none, all, lora_only)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()

    # Load YAML config if specified or fallback to configs/default_config.yaml if present
    cfg: Dict[str, Any] = {}
    config_file = cli_args.config
    if config_file:
        cfg = load_yaml_config(config_file)
    elif os.path.exists("configs/default_config.yaml"):
        cfg = load_yaml_config("configs/default_config.yaml")

    # Merge config file and CLI arguments (CLI takes precedence)
    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    deg_cfg = cfg.get("degradation", {})
    train_cfg = cfg.get("training", {})
    exp_cfg = cfg.get("experiment", {})
    lora_cfg = cfg.get("lora", {})
    eval_cfg = cfg.get("evaluation", {})

    model_id = cli_args.model_id or model_cfg.get("model_id", "openai/whisper-small")
    language = cli_args.language or model_cfg.get("language", None)
    task = cli_args.task or model_cfg.get("task", "transcribe")

    dataset_name = cli_args.dataset_name or dataset_cfg.get("name", "openslr/librispeech_asr")
    default_subset = None if dataset_name != "openslr/librispeech_asr" else "clean"
    subset = cli_args.subset if cli_args.subset is not None else dataset_cfg.get("subset", default_subset)
    split = cli_args.split or dataset_cfg.get("train_split", "validation[:50]")
    eval_split = cli_args.eval_split or dataset_cfg.get("eval_split", None)
    data_files = cli_args.data_files or dataset_cfg.get("data_files", None)
    sampling_rate = dataset_cfg.get("sampling_rate", 16000)

    degradation_enabled = deg_cfg.get("enabled", True)
    min_snr_db = deg_cfg.get("min_snr_db", -5.0)
    max_snr_db = deg_cfg.get("max_snr_db", 0.0)
    central_freq = deg_cfg.get("central_freq", 1400.0)
    q = deg_cfg.get("q", 0.707)

    output_dir = cli_args.output_dir or train_cfg.get("output_dir", "./checkpoints/tactical_whisper")
    epochs = cli_args.epochs or train_cfg.get("num_train_epochs", 2)
    max_steps = cli_args.max_steps if cli_args.max_steps is not None else train_cfg.get("max_steps", -1)
    batch_size = cli_args.batch_size or train_cfg.get("per_device_train_batch_size", 4)
    learning_rate = cli_args.learning_rate or train_cfg.get("learning_rate", 1e-3)
    logging_steps = train_cfg.get("logging_steps", 5)
    fp16 = train_cfg.get("fp16", None)
    seed = cli_args.seed or exp_cfg.get("seed", 42)
    skip_zero_shot = (
        cli_args.skip_zero_shot
        if cli_args.skip_zero_shot is not None
        else train_cfg.get("skip_zero_shot", False)
    )

    # LoRA settings from config / CLI
    lora_r = cli_args.lora_r if cli_args.lora_r is not None else lora_cfg.get("r", 8)
    lora_alpha = cli_args.lora_alpha if cli_args.lora_alpha is not None else lora_cfg.get("lora_alpha", 32)
    lora_target_modules = cli_args.lora_target_modules or lora_cfg.get("target_modules", ["q_proj", "v_proj"])
    lora_dropout = cli_args.lora_dropout if cli_args.lora_dropout is not None else lora_cfg.get("lora_dropout", 0.05)
    lora_bias = cli_args.lora_bias or lora_cfg.get("bias", "none")

    eval_metric = eval_cfg.get("metric", "wer")
    normalize_text = eval_cfg.get("normalize_text", True)

    logger = setup_logger("train")
    if config_file:
        logger.info(f"Loaded configuration from: {config_file}")

    run_pipeline(
        model_id=model_id,
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        eval_split=eval_split,
        data_files=data_files,
        sampling_rate=sampling_rate,
        language=language,
        task=task,
        normalize_text=normalize_text,
        degradation_enabled=degradation_enabled,
        min_snr_db=min_snr_db,
        max_snr_db=max_snr_db,
        central_freq=central_freq,
        q=q,
        output_dir=output_dir,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        logging_steps=logging_steps,
        fp16=fp16,
        seed=seed,
        skip_zero_shot=skip_zero_shot,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_target_modules=lora_target_modules,
        lora_dropout=lora_dropout,
        lora_bias=lora_bias,
        eval_metric=eval_metric,
        logger=logger,
    )
