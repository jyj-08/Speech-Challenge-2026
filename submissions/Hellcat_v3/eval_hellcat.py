"""Hellcat v3: evaluate a full (non-LoRA) Whisper checkpoint with this repository's own protocol.

Everything that decides the score comes from this repository unchanged:
  - src.eval_robustness._apply_fixed_snr_degradation  (bandpass 1400 Hz Q 0.707 + noise at a fixed SNR, seed 42 + index)
  - src.eval_metrics.load_model_for_eval / run_evaluation (repetition_penalty 1.2, no_repeat_ngram_size 3,
    max_new_tokens = 8 tokens per audio second) and compute_wer_cer / normalize_for_cer.
Only the data loading differs: the zeroth_korean test parquet is read directly, so the 22k-utterance train split is not
downloaded just to take test[:200].

    # SNR curve on zeroth_korean test[:200]
    python submissions/Hellcat_v3/eval_hellcat.py snr --model_dir weights/hellcat-whisper-turbo-ko-tactical-v3 \
        --noise_type mixed --post_filter --out submissions/Hellcat_v3/snr_mixed_postfilter.json
    # Custom_WAV (organizer's field_manifest.csv)
    python submissions/Hellcat_v3/eval_hellcat.py custom --model_dir weights/hellcat-whisper-turbo-ko-tactical-v3 \
        --manifest data/field_manifest.csv --out submissions/Hellcat_v3/custom_wav.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src import eval_metrics as em  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["snr", "custom"])
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--noise_type", default="mixed", choices=["white", "pink", "mixed"])
    ap.add_argument("--post_filter", action="store_true")
    ap.add_argument("--manifest", default="data/field_manifest.csv")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    model, proc = em.load_model_for_eval(model_id=a.model_dir, model_family="whisper", language="Korean")
    metrics = ["wer", "cer", "normalized_cer"]
    if a.mode == "snr":
        from datasets import load_dataset, Audio
        from src.eval_robustness import _apply_fixed_snr_degradation
        ds = load_dataset("parquet", data_files={"test": "hf://datasets/kresnik/zeroth_korean/data/test-00000-of-00001.parquet"},
                          split="test").cast_column("audio", Audio(sampling_rate=16000)).select(range(200))
        levels = [("Clean", None), ("10dB", 10.0), ("5dB", 5.0), ("0dB", 0.0), ("-5dB", -5.0)]
        results = {}
        for i, (label, snr) in enumerate(levels):
            data = _apply_fixed_snr_degradation(ds, snr_db=snr, noise_type=a.noise_type, post_filter=a.post_filter, seed=42 + i)
            scores, recs = em.run_evaluation(model=model, processor=proc, dataset=data, metrics=metrics,
                                             language="Korean", model_family="whisper", desc=label)
            results[label] = {"scores": scores, "samples": recs}
            print(label, {k: round(v * 100, 2) for k, v in scores.items()}, flush=True)
        out = {"mode": "snr", "noise_type": a.noise_type, "post_filter": a.post_filter, "results": results}
    else:
        from src.eval_robustness import load_custom_audio_manifest
        data = load_custom_audio_manifest(a.manifest)
        scores, recs = em.run_evaluation(model=model, processor=proc, dataset=data, metrics=metrics,
                                         language="Korean", model_family="whisper", desc="Custom_WAV")
        print("Custom_WAV", {k: round(v * 100, 2) for k, v in scores.items()}, flush=True)
        out = {"mode": "custom", "manifest": a.manifest, "scores": scores, "samples": recs}
    out["model"] = os.path.basename(os.path.normpath(a.model_dir))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
