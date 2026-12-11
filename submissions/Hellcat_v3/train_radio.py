#!/usr/bin/env python3
"""Hellcat v3 for the Korean tactical-radio challenge: continue fine-tuning the v2 Whisper model with
radio-channel augmentation applied on the fly.

    python train_radio.py --init <v2 model dir> --zeroth <dir with train-*.parquet> --noise <noise wav dir> \
        --out <run dir> [--epochs 1 --lr 5e-6 --bs 16 --ga 2]

Data: kresnik/zeroth_korean *train* only (the challenge's synthetic set is zeroth *test*[:200]; its real
set Custom_WAV comes from a YouTube playlist that is not used here in any way). The last --dev-n rows are
held out for model selection with a fixed (seeded) augmentation.

Augmentation per utterance (numpy/scipy, in the loader workers):
  clean with p=--p-clean, otherwise
  - radio channel with p=--p-radio: speech band-limited by a Butterworth band-pass
    (low U(200,450) Hz, high U(2200,3800) Hz, order 2-6);
  - additive noise at SNR U(-6, 20) dB (half of the draws below 5 dB): white, pink, or a clip from the
    FSD50K training noise bank;
  - after the noise, with the radio channel: band-pass again with p=0.5 (like the challenge's post_filter),
    8 kHz round trip with p=0.4, 8-bit mu-law with p=0.3, tanh saturation with p=0.3;
  - peak normalisation to U(0.3, 0.95).
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import random
import shutil
import sys
import time

import numpy as np

SR = 16000
MAX_LABELS = 448


# --------------------------------------------------------------------------- #
# augmentation
# --------------------------------------------------------------------------- #
def bandpass(x: np.ndarray, lo: float, hi: float, order: int) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(order, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def biquad_bandpass(x: np.ndarray, f0: float, q: float) -> np.ndarray:
    """RBJ cookbook band-pass (0 dB peak), the shape of torchaudio's bandpass_biquad."""
    from scipy.signal import lfilter
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    b = np.array([alpha, 0.0, -alpha])
    a = np.array([1 + alpha, -2 * np.cos(w0), 1 - alpha])
    return lfilter(b / a[0], a / a[0], x).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(f)
    y = np.fft.irfft(spec, n).astype(np.float32)
    return y / (np.std(y) + 1e-8)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9)


class Augment:
    def __init__(self, noise_files: list, p_clean: float, p_radio: float, lo=(200, 450), hi=(2200, 3800), p_biquad: float = 0.0):
        self.noise_files, self.p_clean, self.p_radio = noise_files, p_clean, p_radio
        self.lo, self.hi, self.p_biquad = lo, hi, p_biquad
        self._cache: dict = {}

    def noise_clip(self, n: int, rng: np.random.Generator) -> np.ndarray:
        import soundfile as sf
        path = self.noise_files[int(rng.integers(len(self.noise_files)))]
        if path not in self._cache:
            y, sr = sf.read(path, dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != SR:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            self._cache[path] = y
        y = self._cache[path]
        if len(y) < n:
            y = np.tile(y, int(math.ceil(n / max(1, len(y)))) + 1)
        off = int(rng.integers(0, len(y) - n + 1))
        y = y[off: off + n]
        return y / (np.std(y) + 1e-8)

    def __call__(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = x.astype(np.float32)
        if rng.random() < self.p_clean:
            return x / (np.max(np.abs(x)) + 1e-8) * rng.uniform(0.3, 0.95)
        radio = rng.random() < self.p_radio
        biq = False
        if radio:
            lo, hi, order = rng.uniform(*self.lo), rng.uniform(*self.hi), int(rng.integers(2, 7))
            biq = rng.random() < self.p_biquad
            if biq:
                f0, q = rng.uniform(1200, 1600), rng.uniform(0.6, 0.9)
                x = biquad_bandpass(x, f0, q)
            else:
                x = bandpass(x, lo, hi, order)
        snr = rng.uniform(-6, 5) if rng.random() < 0.5 else rng.uniform(5, 20)
        kind = rng.random()
        if kind < 0.45:
            nz = rng.standard_normal(len(x)).astype(np.float32)
        elif kind < 0.65:
            nz = pink(len(x), rng)
        else:
            nz = self.noise_clip(len(x), rng) if self.noise_files else rng.standard_normal(len(x)).astype(np.float32)
        nz = nz * (rms(x) / rms(nz)) * (10 ** (-snr / 20))
        y = x + nz
        if radio:
            if rng.random() < 0.5:
                y = biquad_bandpass(y, f0, q) if biq else bandpass(y, lo, hi, order)
            if rng.random() < 0.4:
                from scipy.signal import resample_poly
                y = resample_poly(resample_poly(y, 1, 2), 2, 1).astype(np.float32)[: len(x)]
            if rng.random() < 0.3:
                m = 255.0
                z = y / (np.max(np.abs(y)) + 1e-8)
                q = np.round((np.sign(z) * np.log1p(m * np.abs(z)) / np.log1p(m) + 1) / 2 * m) / m * 2 - 1
                y = (np.sign(q) * ((1 + m) ** np.abs(q) - 1) / m).astype(np.float32)
            if rng.random() < 0.3:
                g = rng.uniform(1.0, 4.0)
                y = np.tanh(g * y / (np.max(np.abs(y)) + 1e-8)).astype(np.float32)
        return (y / (np.max(np.abs(y)) + 1e-8) * rng.uniform(0.3, 0.95)).astype(np.float32)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def read_zeroth(folder: str) -> list:
    import pyarrow.parquet as pq
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "train-*.parquet"))):
        t = pq.read_table(path, columns=["audio", "text"]).to_pylist()
        rows += [(r["audio"]["bytes"], r["text"].strip()) for r in t if r["text"] and r["text"].strip()]
    return rows


def decode(b: bytes) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y[: SR * 30]


class Rows:
    def __init__(self, rows, processor, aug: Augment, seed: int, fixed: bool):
        self.rows, self.fe, self.tok, self.aug, self.seed, self.fixed = rows, processor.feature_extractor, processor.tokenizer, aug, seed, fixed
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        b, text = self.rows[i]
        key = i if self.fixed else (self.seed * 1_000_003 + self.epoch * 100_003 + i)
        x = self.aug(decode(b), np.random.default_rng(key))
        feats = self.fe(x, sampling_rate=SR, return_tensors="pt").input_features[0]
        ids = self.tok(text).input_ids
        if len(ids) > MAX_LABELS:
            ids = ids[: MAX_LABELS - 1] + [self.tok.eos_token_id]
        return feats, ids


class Collate:
    def __init__(self, start_id: int):
        self.start_id = start_id

    def __call__(self, batch):
        import torch
        rows = [l for _, l in batch]
        if rows and all(r and r[0] == self.start_id for r in rows):
            rows = [r[1:] for r in rows]
        n = max(len(r) for r in rows)
        return torch.stack([f for f, _ in batch]), torch.tensor([r + [-100] * (n - len(r)) for r in rows])


def cer(refs, hyps) -> float:
    import re
    def norm(s):
        return re.sub(r"[^\w]", "", s.lower())
    import editdistance
    e = sum(editdistance.eval(norm(r), norm(h)) for r, h in zip(refs, hyps))
    n = sum(len(norm(r)) for r in refs)
    return 100.0 * e / max(1, n)


def evaluate(model, processor, ds, args, device, amp, start_id) -> dict:
    import torch
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False, num_workers=args.workers, collate_fn=Collate(start_id))
    model.eval()
    hyps = []
    with torch.no_grad():
        for feats, _ in dl:
            with amp():
                ids = model.generate(input_features=feats.to(device), max_new_tokens=200, do_sample=False,
                                     num_beams=1, language="korean", task="transcribe")
            hyps += processor.tokenizer.batch_decode(ids, skip_special_tokens=True)
    model.train()
    refs = [t for _, t in ds.rows]
    return {"dev_cer": round(cer(refs, hyps), 2), "dev_rows": len(refs), "ref0": refs[0], "hyp0": hyps[0].strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--zeroth", required=True)
    ap.add_argument("--noise", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dev-n", type=int, default=300)
    ap.add_argument("--p-clean", type=float, default=0.1)
    ap.add_argument("--p-radio", type=float, default=0.7)
    ap.add_argument("--lo", default="200,450", help="band-pass low cut range, Hz")
    ap.add_argument("--hi", default="2200,3800", help="band-pass high cut range, Hz")
    ap.add_argument("--p-biquad", type=float, default=0.0, help="share of radio draws that use a 2nd-order band-pass at 1.2-1.6 kHz, Q 0.6-0.9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from torch.utils.data import DataLoader
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731

    processor = WhisperProcessor.from_pretrained(args.init)
    tok = processor.tokenizer
    tok.set_prefix_tokens(language="korean", task="transcribe", predict_timestamps=False)
    model = WhisperForConditionalGeneration.from_pretrained(args.init, dtype=torch.float32).to(device)
    model.generation_config.language, model.generation_config.task = "korean", "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    start_id = model.config.decoder_start_token_id

    rows = read_zeroth(args.zeroth)
    dev_rows, train_rows = rows[-args.dev_n:], rows[: -args.dev_n]
    if args.limit:
        train_rows = train_rows[: args.limit]
    noise_files = sorted(glob.glob(os.path.join(args.noise, "**", "*.wav"), recursive=True)) if args.noise else []
    rng2 = lambda v: tuple(float(t) for t in v.split(","))  # noqa: E731
    aug = Augment(noise_files, args.p_clean, args.p_radio, rng2(args.lo), rng2(args.hi), args.p_biquad)
    dev_aug = Augment(noise_files, 0.0, 1.0)
    ds = Rows(train_rows, processor, aug, args.seed, fixed=False)
    dev = Rows(dev_rows, processor, dev_aug, 12345, fixed=True)

    per_epoch = math.ceil(math.ceil(len(train_rows) / args.bs) / args.ga)
    total = int(per_epoch * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    warmup = max(1, int(total * args.warmup_frac))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    print(json.dumps({"event": "start", "train_rows": len(train_rows), "dev_rows": len(dev_rows), "noise_files": len(noise_files),
                      "total_steps": total, **vars(args)}), flush=True)
    print(json.dumps({"event": "dev", "step": 0, **evaluate(model, processor, dev, args, device, amp, start_id)}, ensure_ascii=False), flush=True)

    model.train()
    step, t0, seen, loss_acc = 0, time.time(), 0, 0.0
    epoch = 0
    while step < total:
        ds.epoch = epoch
        idx = list(range(len(train_rows)))
        random.Random(args.seed * 1000 + epoch).shuffle(idx)
        batches = [idx[i: i + args.bs] for i in range(0, len(idx), args.bs)]
        dl = DataLoader(ds, batch_sampler=batches, num_workers=args.workers, collate_fn=Collate(start_id), pin_memory=True)
        opt.zero_grad(set_to_none=True)
        for i, (feats, labels) in enumerate(dl, 1):
            with amp():
                loss = model(input_features=feats.to(device, non_blocking=True), labels=labels.to(device, non_blocking=True)).loss
            (loss / args.ga).backward()
            loss_acc += loss.item()
            seen += 1
            if i % args.ga and i != len(batches):
                continue
            f = (step + 1) / warmup if step < warmup else max(0.0, (total - step) / max(1, total - warmup))
            for g in opt.param_groups:
                g["lr"] = args.lr * f
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                print(json.dumps({"step": step, "of": total, "loss": round(loss_acc / seen, 4), "lr": opt.param_groups[0]["lr"],
                                  "min_left": round((time.time() - t0) / seen * args.ga * (total - step) / 60, 1)}), flush=True)
                loss_acc, seen, t0 = 0.0, 0, time.time()
            if step >= total:
                break
        epoch += 1

    print(json.dumps({"event": "dev", "step": step, **evaluate(model, processor, dev, args, device, amp, start_id)}, ensure_ascii=False), flush=True)
    final = os.path.join(args.out, "final")
    shutil.rmtree(final, ignore_errors=True)
    model.save_pretrained(final, max_shard_size="2GB")
    processor.save_pretrained(final)
    print(json.dumps({"event": "saved", "path": final, "step": step}), flush=True)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
