"""Extract the best 0dB tactical noise restoration demo sample (Base vs. Stage 1 LoRA).

Reuses the project's 4-bit QLoRA Qwen3-ASR loader, Bandpass (300~2,500Hz) + AWGN
degradation pipeline, and repetition-guarded decoding to run inference on
`kresnik/zeroth_korean` test samples (seed=45), selects the top restoration sample,
and saves:
  - demo_synth_clean.wav
  - demo_synth_0db.wav
  - demo_synth_result.json
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.data_loader import load_speech_dataset
from src.eval_metrics import compute_wer_cer, load_model_for_eval, run_evaluation
from src.eval_robustness import _release_model
from src.model import get_default_device, load_asr_model_and_processor
from src.preprocess import TacticalAudioDegrader, extract_audio_array_and_sr
from src.utils import load_yaml_config, set_seed, setup_logger


def _save_pcm16_wav(path: str, waveform: np.ndarray, sample_rate: int) -> None:
    """Save 1D float32 waveform as 16-bit PCM WAV with peak safety scaling."""
    arr = np.asarray(waveform, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak > 0.99:
        arr = arr * (0.99 / peak)
    sf.write(path, arr, sample_rate, subtype="PCM_16")


def select_best_demo_sample(records: List[Dict[str, Any]], max_lora_cer: float = 0.20) -> Dict[str, Any]:
    """Select sample with LoRA CER <= 20% maximizing (Base CER - LoRA CER), else lowest LoRA CER."""
    if not records:
        raise ValueError("No evaluated samples available to select from.")

    eligible = [r for r in records if r["lora_cer"] <= max_lora_cer]
    if eligible:
        return max(eligible, key=lambda r: (r["base_cer"] - r["lora_cer"], -r["lora_cer"]))
    return min(records, key=lambda r: (r["lora_cer"], -(r["base_cer"] - r["lora_cer"])))


def extract_demo_sample(
    config_path: str,
    checkpoint_dir: str,
    output_dir: str,
    num_samples: int = 10,
    snr_db: float = 0.0,
    seed: int = 45,
) -> Dict[str, Any]:
    """Run Base vs. LoRA evaluation on degraded zeroth_korean samples and save top demo outputs."""
    logger = setup_logger("extract_demo_samples")
    cfg = load_yaml_config(config_path) if (config_path and os.path.exists(config_path)) else {}

    model_cfg = cfg.get("model", {})
    dataset_cfg = cfg.get("dataset", {})
    deg_cfg = cfg.get("degradation", {})
    eval_cfg = cfg.get("evaluation", {})

    model_id = model_cfg.get("model_id", "Qwen/Qwen3-ASR-1.7B-hf")
    model_family = model_cfg.get("model_family", "qwen3_asr")
    use_4bit = bool(model_cfg.get("use_4bit", True))
    bnb_quant_type = model_cfg.get("bnb_4bit_quant_type", "nf4")
    bnb_compute_dtype = model_cfg.get("bnb_4bit_compute_dtype", "auto")
    language = model_cfg.get("language", "Korean")
    task = model_cfg.get("task", "transcribe")

    dataset_name = dataset_cfg.get("name", "kresnik/zeroth_korean")
    subset = dataset_cfg.get("subset", None)
    sampling_rate = int(dataset_cfg.get("sampling_rate", 16000))
    split = f"test[:{num_samples}]"

    central_freq = float(deg_cfg.get("central_freq", 1400.0))
    q = float(deg_cfg.get("q", 0.707))

    max_new_tokens = int(eval_cfg.get("max_new_tokens", 256))
    repetition_penalty = float(eval_cfg.get("repetition_penalty", 1.2))
    no_repeat_ngram_size = int(eval_cfg.get("no_repeat_ngram_size", 3))
    tokens_per_second_cap = float(eval_cfg.get("tokens_per_second_cap", 8.0))

    # 1. Load clean test samples & apply deterministic Stage 1 Bandpass + AWGN degradation (seed=45)
    set_seed(seed)
    logger.info(f"Loading {num_samples} test sample(s) from {dataset_name} [{split}] (seed={seed})...")
    raw_dataset = load_speech_dataset(
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        sampling_rate=sampling_rate,
    )

    degrader = TacticalAudioDegrader(
        min_snr_db=snr_db,
        max_snr_db=snr_db,
        central_freq=central_freq,
        q=q,
        noise_type="white",
        post_filter=False,
        enable_augmentation=True,
    )

    clean_waves: List[np.ndarray] = []
    degraded_samples: List[Dict[str, Any]] = []
    for idx in range(len(raw_dataset)):
        item = raw_dataset[idx]
        audio_arr, sr, path = extract_audio_array_and_sr(item["audio"], default_sr=sampling_rate)
        clean_np = np.asarray(audio_arr, dtype=np.float32)
        degraded_np = degrader.degrade_audio(clean_np, sr)
        clean_waves.append(clean_np)
        degraded_samples.append({
            "audio": {"array": degraded_np, "sampling_rate": sr, "path": path},
            "text": item["text"],
        })

    device = get_default_device()
    metrics_list = ["cer"]

    # 2. Evaluate Base (Zero-shot) model
    logger.info(f"Loading Base model: {model_id} (family={model_family}, 4bit={use_4bit})")
    base_model, processor = load_asr_model_and_processor(
        model_id=model_id,
        device=device,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_quant_type,
        bnb_4bit_compute_dtype=bnb_compute_dtype,
    )
    _, base_records = run_evaluation(
        model=base_model,
        processor=processor,
        dataset=degraded_samples,
        device=device,
        metrics=metrics_list,
        language=language,
        task=task,
        model_family=model_family,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        tokens_per_second_cap=tokens_per_second_cap,
        desc=f"Base [{snr_db:g}dB]",
        logger=logger,
    )
    _release_model(base_model)

    # 3. Evaluate Stage 1 LoRA model
    logger.info(f"Loading LoRA checkpoint from: {checkpoint_dir}")
    lora_model, lora_processor = load_model_for_eval(
        model_id=model_id,
        checkpoint_dir=checkpoint_dir,
        device=device,
        language=language,
        task=task,
        model_family=model_family,
        use_4bit=use_4bit,
        bnb_4bit_quant_type=bnb_quant_type,
        bnb_4bit_compute_dtype=bnb_compute_dtype,
    )
    _, lora_records = run_evaluation(
        model=lora_model,
        processor=lora_processor,
        dataset=degraded_samples,
        device=device,
        metrics=metrics_list,
        language=language,
        task=task,
        model_family=model_family,
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        tokens_per_second_cap=tokens_per_second_cap,
        desc=f"LoRA [{snr_db:g}dB]",
        logger=logger,
    )
    _release_model(lora_model)

    # 4. Compute per-sample CER and select top restoration sample
    scored: List[Dict[str, Any]] = []
    for idx in range(len(degraded_samples)):
        ref = base_records[idx]["reference"]
        base_pred = base_records[idx]["prediction"]
        lora_pred = lora_records[idx]["prediction"]

        base_cer = compute_wer_cer([base_pred], [ref], metrics=["cer"], language=language).get("cer", 1.0)
        lora_cer = compute_wer_cer([lora_pred], [ref], metrics=["cer"], language=language).get("cer", 1.0)

        scored.append({
            "sample_index": idx,
            "reference": ref,
            "base_prediction": base_pred,
            "lora_prediction": lora_pred,
            "base_cer": float(base_cer),
            "lora_cer": float(lora_cer),
            "snr_db": float(snr_db),
        })

    best = select_best_demo_sample(scored, max_lora_cer=0.20)
    best_idx = best["sample_index"]
    best_sr = int(degraded_samples[best_idx]["audio"]["sampling_rate"])

    # 5. Save WAV files and JSON result
    os.makedirs(output_dir, exist_ok=True)
    clean_wav_path = os.path.join(output_dir, "demo_synth_clean.wav")
    noisy_wav_path = os.path.join(output_dir, "demo_synth_0db.wav")
    result_json_path = os.path.join(output_dir, "demo_synth_result.json")

    _save_pcm16_wav(clean_wav_path, clean_waves[best_idx], best_sr)
    _save_pcm16_wav(noisy_wav_path, degraded_samples[best_idx]["audio"]["array"], best_sr)
    with open(result_json_path, "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)

    delta_pct = (best["lora_cer"] - best["base_cer"]) * 100.0
    print("\n" + "=" * 72)
    print(f"Selected Top Demo Sample (index={best_idx}, SNR={snr_db:g}dB, seed={seed})")
    print("-" * 72)
    print(f"REF  : {best['reference']}")
    print(f"BASE : {best['base_prediction']}")
    print(f"LORA : {best['lora_prediction']}")
    print("-" * 72)
    print(
        f"Base CER: {best['base_cer'] * 100:.2f}% | "
        f"LoRA CER: {best['lora_cer'] * 100:.2f}% | "
        f"Delta: {delta_pct:+.2f}%p"
    )
    print("-" * 72)
    print(f"Saved: {clean_wav_path}")
    print(f"Saved: {noisy_wav_path}")
    print(f"Saved: {result_json_path}")
    print("=" * 72)

    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the best 0dB tactical noise restoration demo sample (Base vs. LoRA)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config_qwen3_korean.yaml",
        help="Path to YAML config file (default: configs/config_qwen3_korean.yaml).",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="Path to Stage 1 LoRA checkpoint directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save demo_synth_clean.wav, demo_synth_0db.wav, and demo_synth_result.json.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of zeroth_korean test samples to evaluate (default: 10).",
    )
    parser.add_argument(
        "--snr_db",
        type=float,
        default=0.0,
        help="Synthetic AWGN SNR level in dB (default: 0.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extract_demo_sample(
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        snr_db=args.snr_db,
        seed=45,
    )


if __name__ == "__main__":
    main()
