"""Domain physical realism & spectral similarity analyzer.

Quantitatively compares:
  1. Clean speech (e.g. kresnik/zeroth_korean test[:50])
  2. Synthetic tactical battlefield speech (300-2500Hz Bandpass + -5dB~10dB SNR)
  3. Real-world battlefield/radio audio (from data/field_manifest.csv)

Computes Welch Power Spectral Density (PSD), 300-2500Hz tactical band energy ratio,
Cosine Similarity, Jensen-Shannon Divergence (JSD), Spectral Centroid, and Spectral Rolloff,
and exports a JSON report plus a high-resolution PSD + Mel-Spectrogram comparison figure.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import welch
from scipy.spatial.distance import cosine, jensenshannon
import torch
import torchaudio

# Ensure project root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.utils import load_yaml_config, set_seed, setup_logger


def _pad_if_short(wav: np.ndarray, min_len: int) -> np.ndarray:
    if len(wav) >= min_len:
        return wav
    return np.pad(wav, (0, min_len - len(wav)), mode="constant")


def compute_clip_spectral_features(
    wav: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    roll_percent: float = 0.85,
) -> Dict[str, Any]:
    """Compute Welch PSD, band energy ratio, spectral centroid, and spectral rolloff for one clip."""
    audio = np.asarray(wav, dtype=np.float32).flatten()
    audio = _pad_if_short(audio, n_fft)

    freqs, psd = welch(audio, fs=sample_rate, nperseg=n_fft)
    psd = np.maximum(psd, 1e-18)

    total_power = float(np.sum(psd)) + 1e-18
    norm_psd = psd / total_power

    band_mask = (freqs >= 300.0) & (freqs <= 2500.0)
    band_ratio_pct = float(np.sum(psd[band_mask]) / total_power * 100.0)

    mag = np.sqrt(psd)
    mag_sum = float(np.sum(mag)) + 1e-18
    centroid_hz = float(np.sum(freqs * mag) / mag_sum)

    cum_energy = np.cumsum(mag)
    threshold = roll_percent * mag_sum
    rolloff_idx = int(np.searchsorted(cum_energy, threshold))
    rolloff_idx = min(rolloff_idx, len(freqs) - 1)
    rolloff_hz = float(freqs[rolloff_idx])

    return {
        "freqs": freqs,
        "norm_psd": norm_psd,
        "band_ratio_pct": band_ratio_pct,
        "centroid_hz": centroid_hz,
        "rolloff_hz": rolloff_hz,
    }


def compute_log_mel_spectrogram(
    wav: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> np.ndarray:
    """Compute relative dB Log-Mel spectrogram (n_mels x time_frames) in [-80, 0] dB."""
    audio = _pad_if_short(np.asarray(wav, dtype=np.float32).flatten(), n_fft)
    tensor_wav = torch.from_numpy(audio).unsqueeze(0)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=float(sample_rate) / 2.0,
    )
    amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

    with torch.no_grad():
        mel_spec = mel_transform(tensor_wav)
        mel_db = amp_to_db(mel_spec).squeeze(0).numpy()

    mel_db = mel_db - np.max(mel_db)
    mel_db = np.clip(mel_db, -80.0, 0.0)
    return mel_db


def compute_mel_energy_profile(
    wav: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
) -> np.ndarray:
    """Compute normalized time-averaged linear Mel band energy distribution."""
    audio = _pad_if_short(np.asarray(wav, dtype=np.float32).flatten(), n_fft)
    tensor_wav = torch.from_numpy(audio).unsqueeze(0)
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=0.0,
        f_max=float(sample_rate) / 2.0,
    )
    with torch.no_grad():
        mel_power = mel_transform(tensor_wav).squeeze(0).mean(dim=-1).numpy()

    mel_power = np.maximum(mel_power, 1e-18)
    return mel_power / (float(np.sum(mel_power)) + 1e-18)


def summarize_domain_group(
    waveforms: List[np.ndarray],
    sample_rate: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 80,
) -> Dict[str, Any]:
    """Aggregate PSD, Mel profile, band ratio, centroid, and rolloff across waveforms."""
    if not waveforms:
        raise ValueError("Waveform list for domain group is empty.")

    norm_psds: List[np.ndarray] = []
    mel_profiles: List[np.ndarray] = []
    band_ratios: List[float] = []
    centroids: List[float] = []
    rolloffs: List[float] = []
    freqs: Optional[np.ndarray] = None

    for wav in waveforms:
        feats = compute_clip_spectral_features(wav, sample_rate=sample_rate, n_fft=n_fft)
        freqs = feats["freqs"]
        norm_psds.append(feats["norm_psd"])
        band_ratios.append(feats["band_ratio_pct"])
        centroids.append(feats["centroid_hz"])
        rolloffs.append(feats["rolloff_hz"])
        mel_profiles.append(
            compute_mel_energy_profile(wav, sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
        )

    mean_norm_psd = np.mean(np.stack(norm_psds, axis=0), axis=0)
    mean_norm_psd = mean_norm_psd / (float(np.sum(mean_norm_psd)) + 1e-18)
    mean_psd_db = 10.0 * np.log10(mean_norm_psd + 1e-12)

    mean_mel_dist = np.mean(np.stack(mel_profiles, axis=0), axis=0)
    mean_mel_dist = mean_mel_dist / (float(np.sum(mean_mel_dist)) + 1e-18)

    return {
        "num_clips": len(waveforms),
        "freqs": freqs,
        "mean_norm_psd": mean_norm_psd,
        "mean_psd_db": mean_psd_db,
        "mean_mel_dist": mean_mel_dist,
        "band_energy_ratio_300_2500_hz": {
            "mean_pct": float(np.mean(band_ratios)),
            "std_pct": float(np.std(band_ratios)),
        },
        "spectral_centroid_hz": {
            "mean": float(np.mean(centroids)),
            "std": float(np.std(centroids)),
        },
        "spectral_rolloff_hz": {
            "mean": float(np.mean(rolloffs)),
            "std": float(np.std(rolloffs)),
        },
    }


def compute_distribution_similarity(p: np.ndarray, q: np.ndarray) -> Dict[str, float]:
    """Compute Cosine Similarity and Jensen-Shannon Divergence between two distributions."""
    p_safe = np.maximum(np.asarray(p, dtype=np.float64), 1e-18)
    q_safe = np.maximum(np.asarray(q, dtype=np.float64), 1e-18)
    p_safe = p_safe / np.sum(p_safe)
    q_safe = q_safe / np.sum(q_safe)

    cos_sim = float(1.0 - cosine(p_safe, q_safe))
    js_dist = float(jensenshannon(p_safe, q_safe, base=2))
    js_div = float(js_dist ** 2)
    return {
        "cosine_similarity": cos_sim,
        "js_distance": js_dist,
        "js_divergence": js_div,
    }


def generate_comparison_plot(
    clean_stats: Dict[str, Any],
    synth_stats: Dict[str, Any],
    real_stats: Dict[str, Any],
    clean_rep_wav: np.ndarray,
    synth_rep_wav: np.ndarray,
    real_rep_wav: np.ndarray,
    similarity_summary: Dict[str, Any],
    plot_path: str,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 80,
    max_spec_sec: float = 5.0,
) -> None:
    """Create and save side-by-side PSD overlay + 3-tier Mel-Spectrogram comparison figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    os.makedirs(os.path.dirname(os.path.abspath(plot_path)), exist_ok=True)

    fig = plt.figure(figsize=(16, 8), dpi=300)
    gs = GridSpec(3, 2, figure=fig, width_ratios=[1.25, 1.0], wspace=0.26, hspace=0.45)

    # --- Left Panel: Mean Welch PSD Overlay ---
    ax_psd = fig.add_subplot(gs[:, 0])
    freqs = clean_stats["freqs"]

    ax_psd.axvspan(300.0, 2500.0, color="#f59e0b", alpha=0.14, label="Tactical Radio Band (300-2500 Hz)")
    ax_psd.axvline(300.0, color="#d97706", linestyle=":", linewidth=1.1, alpha=0.8)
    ax_psd.axvline(2500.0, color="#d97706", linestyle=":", linewidth=1.1, alpha=0.8)

    ax_psd.plot(
        freqs,
        clean_stats["mean_psd_db"],
        color="#2563eb",
        linestyle="--",
        linewidth=1.8,
        label=f"Clean Speech (300-2.5kHz: {clean_stats['band_energy_ratio_300_2500_hz']['mean_pct']:.1f}%)",
    )
    ax_psd.plot(
        freqs,
        synth_stats["mean_psd_db"],
        color="#ea580c",
        linestyle="-",
        linewidth=2.2,
        label=f"Synthetic Tactical (300-2.5kHz: {synth_stats['band_energy_ratio_300_2500_hz']['mean_pct']:.1f}%)",
    )
    ax_psd.plot(
        freqs,
        real_stats["mean_psd_db"],
        color="#dc2626",
        linestyle="-",
        linewidth=2.2,
        label=f"Real Battlefield (300-2.5kHz: {real_stats['band_energy_ratio_300_2500_hz']['mean_pct']:.1f}%)",
    )

    c_vs_r = similarity_summary["psd"]["clean_vs_real"]
    s_vs_r = similarity_summary["psd"]["synthetic_vs_real"]
    callout = (
        "Spectral Similarity to Real Battlefield (Welch PSD)\n"
        f"  Clean -> Real:     Cosine = {c_vs_r['cosine_similarity']:.4f}, JSD = {c_vs_r['js_divergence']:.4f}\n"
        f"  Synthetic -> Real: Cosine = {s_vs_r['cosine_similarity']:.4f}, JSD = {s_vs_r['js_divergence']:.4f}"
    )
    ax_psd.text(
        0.03,
        0.04,
        callout,
        transform=ax_psd.transAxes,
        fontsize=9,
        verticalalignment="bottom",
        family="monospace",
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e1"},
    )

    ax_psd.set_title("Mean Power Spectral Density (Welch PSD) Comparison", fontsize=12, fontweight="bold")
    ax_psd.set_xlabel("Frequency (Hz)", fontsize=10)
    ax_psd.set_ylabel("Normalized Power Spectral Density (dB)", fontsize=10)
    ax_psd.set_xlim(0.0, float(sample_rate) / 2.0)
    ax_psd.grid(True, linestyle="--", alpha=0.35)
    ax_psd.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # --- Right Panels: 3-tier Representative Log-Mel Spectrograms ---
    max_samples = int(max_spec_sec * sample_rate)
    spec_items = [
        ("Clean Speech (Log-Mel)", clean_rep_wav[:max_samples]),
        ("Synthetic Tactical (Bandpass + SNR)", synth_rep_wav[:max_samples]),
        ("Real Battlefield Audio", real_rep_wav[:max_samples]),
    ]

    last_img = None
    for row_idx, (title, wav_slice) in enumerate(spec_items):
        ax_mel = fig.add_subplot(gs[row_idx, 1])
        mel_db = compute_log_mel_spectrogram(
            wav_slice, sample_rate=sample_rate, n_fft=n_fft, hop_length=256, n_mels=n_mels
        )
        duration = max(len(wav_slice) / float(sample_rate), 0.1)
        last_img = ax_mel.imshow(
            mel_db,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-80.0,
            vmax=0.0,
            extent=[0.0, duration, 0.0, float(sample_rate) / 2.0],
        )
        ax_mel.axhline(300.0, color="#fbbf24", linestyle="--", linewidth=0.8, alpha=0.75)
        ax_mel.axhline(2500.0, color="#fbbf24", linestyle="--", linewidth=0.8, alpha=0.75)
        ax_mel.set_title(title, fontsize=10.5, fontweight="bold")
        ax_mel.set_ylabel("Freq (Hz)", fontsize=9)
        if row_idx == 2:
            ax_mel.set_xlabel("Time (s)", fontsize=9)

    if last_img is not None:
        cbar_ax = fig.add_axes([0.92, 0.12, 0.015, 0.75])
        cbar = fig.colorbar(last_img, cax=cbar_ax)
        cbar.set_label("Relative Power (dB)", fontsize=9)

    fig.suptitle(
        "Domain Physical Realism: Clean vs. Synthetic Tactical vs. Real Battlefield Audio",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_domain_realism_analysis(
    field_manifest: str,
    clean_manifest: Optional[str] = None,
    dataset_name: str = "kresnik/zeroth_korean",
    subset: Optional[str] = None,
    split: str = "test[:50]",
    sample_rate: int = 16000,
    snr_min: float = -5.0,
    snr_max: float = 10.0,
    central_freq: float = 1400.0,
    q: float = 0.707,
    noise_type: str = "white",
    post_filter: bool = False,
    n_fft: int = 1024,
    n_mels: int = 80,
    seed: int = 42,
    report_path: str = "checkpoints/domain_realism_report.json",
    plot_path: str = "checkpoints/domain_realism_comparison.png",
    logger: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run full PSD + Mel spectral realism comparison and save JSON report + PNG chart."""
    from src.data_loader import load_speech_dataset
    from src.eval_robustness import load_custom_audio_manifest
    from src.preprocess import TacticalAudioDegrader, extract_audio_array_and_sr

    if logger is None:
        logger = setup_logger("analyze_domain_realism")

    set_seed(seed)

    # 1. Load Real Battlefield Audio
    logger.info(f"Loading real battlefield audio from: {field_manifest}")
    real_items = load_custom_audio_manifest(manifest_path=field_manifest, target_sr=sample_rate)
    real_waves = [np.asarray(item["audio"]["array"], dtype=np.float32) for item in real_items]

    # 2. Load Clean Reference Audio (custom manifest if provided, else HF dataset)
    clean_waves: List[np.ndarray] = []
    if clean_manifest:
        logger.info(f"Loading clean reference audio from manifest: {clean_manifest}")
        clean_items = load_custom_audio_manifest(manifest_path=clean_manifest, target_sr=sample_rate)
        clean_waves = [np.asarray(item["audio"]["array"], dtype=np.float32) for item in clean_items]
        clean_source = clean_manifest
    else:
        logger.info(f"Loading clean reference audio from HF dataset: {dataset_name} [{split}]")
        raw_ds = load_speech_dataset(
            dataset_name=dataset_name, subset=subset, split=split, sampling_rate=sample_rate
        )
        for idx in range(len(raw_ds)):
            arr, _, _ = extract_audio_array_and_sr(raw_ds[idx]["audio"], default_sr=sample_rate)
            clean_waves.append(np.asarray(arr, dtype=np.float32))
        clean_source = f"{dataset_name} [{split}]"

    # 3. Generate Synthetic Tactical Audio from Clean Audio
    logger.info(
        f"Synthesizing tactical audio (Bandpass center={central_freq}Hz Q={q}, "
        f"SNR={snr_min}~{snr_max}dB, noise_type={noise_type}, post_filter={post_filter})..."
    )
    degrader = TacticalAudioDegrader(
        min_snr_db=snr_min,
        max_snr_db=snr_max,
        central_freq=central_freq,
        q=q,
        noise_type=noise_type,
        post_filter=post_filter,
    )
    synth_waves = [
        np.asarray(degrader.degrade_audio(wav, sample_rate), dtype=np.float32)
        for wav in clean_waves
    ]

    # 4. Compute Spectral Statistics
    clean_stats = summarize_domain_group(clean_waves, sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    synth_stats = summarize_domain_group(synth_waves, sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    real_stats = summarize_domain_group(real_waves, sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)

    psd_clean_vs_real = compute_distribution_similarity(clean_stats["mean_norm_psd"], real_stats["mean_norm_psd"])
    psd_synth_vs_real = compute_distribution_similarity(synth_stats["mean_norm_psd"], real_stats["mean_norm_psd"])

    mel_clean_vs_real = compute_distribution_similarity(clean_stats["mean_mel_dist"], real_stats["mean_mel_dist"])
    mel_synth_vs_real = compute_distribution_similarity(synth_stats["mean_mel_dist"], real_stats["mean_mel_dist"])

    similarity_summary = {
        "psd": {
            "clean_vs_real": psd_clean_vs_real,
            "synthetic_vs_real": psd_synth_vs_real,
            "cosine_similarity_gain": float(
                psd_synth_vs_real["cosine_similarity"] - psd_clean_vs_real["cosine_similarity"]
            ),
            "js_divergence_reduction": float(
                psd_clean_vs_real["js_divergence"] - psd_synth_vs_real["js_divergence"]
            ),
        },
        "mel_spectrum": {
            "clean_vs_real": mel_clean_vs_real,
            "synthetic_vs_real": mel_synth_vs_real,
            "cosine_similarity_gain": float(
                mel_synth_vs_real["cosine_similarity"] - mel_clean_vs_real["cosine_similarity"]
            ),
            "js_divergence_reduction": float(
                mel_clean_vs_real["js_divergence"] - mel_synth_vs_real["js_divergence"]
            ),
        },
    }

    # 5. Save Comparison Visualization
    generate_comparison_plot(
        clean_stats=clean_stats,
        synth_stats=synth_stats,
        real_stats=real_stats,
        clean_rep_wav=clean_waves[0],
        synth_rep_wav=synth_waves[0],
        real_rep_wav=real_waves[0],
        similarity_summary=similarity_summary,
        plot_path=plot_path,
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )
    logger.info(f"Saved domain realism comparison chart to: {plot_path}")

    # 6. Serialize JSON Report (strip large numpy arrays)
    def _public_group_metrics(stats: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "num_clips": stats["num_clips"],
            "band_energy_ratio_300_2500_hz": stats["band_energy_ratio_300_2500_hz"],
            "spectral_centroid_hz": stats["spectral_centroid_hz"],
            "spectral_rolloff_hz": stats["spectral_rolloff_hz"],
        }

    report = {
        "config": {
            "clean_source": clean_source,
            "field_manifest": field_manifest,
            "sample_rate": sample_rate,
            "degradation": {
                "min_snr_db": snr_min,
                "max_snr_db": snr_max,
                "central_freq": central_freq,
                "q": q,
                "noise_type": noise_type,
                "post_filter": post_filter,
            },
            "n_fft": n_fft,
            "n_mels": n_mels,
        },
        "domain_metrics": {
            "clean": _public_group_metrics(clean_stats),
            "synthetic_tactical": _public_group_metrics(synth_stats),
            "real_battlefield": _public_group_metrics(real_stats),
        },
        "similarity_to_real_battlefield": similarity_summary,
        "artifacts": {
            "report_json": report_path,
            "comparison_png": plot_path,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved domain realism report JSON to: {report_path}")

    # Print summary table
    logger.info("=" * 72)
    logger.info("Domain Physical Realism Summary")
    logger.info("-" * 72)
    for label, st in [
        ("Clean Speech", clean_stats),
        ("Synthetic Tactical", synth_stats),
        ("Real Battlefield", real_stats),
    ]:
        logger.info(
            f"{label:<20} | 300-2500Hz: {st['band_energy_ratio_300_2500_hz']['mean_pct']:6.2f}% | "
            f"Centroid: {st['spectral_centroid_hz']['mean']:7.1f}Hz | "
            f"Rolloff: {st['spectral_rolloff_hz']['mean']:7.1f}Hz"
        )
    logger.info("-" * 72)
    logger.info(
        f"Welch PSD Clean -> Real:     Cosine={psd_clean_vs_real['cosine_similarity']:.4f}, "
        f"JSD={psd_clean_vs_real['js_divergence']:.4f}"
    )
    logger.info(
        f"Welch PSD Synthetic -> Real: Cosine={psd_synth_vs_real['cosine_similarity']:.4f}, "
        f"JSD={psd_synth_vs_real['js_divergence']:.4f}"
    )
    logger.info("=" * 72)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze spectral & physical realism between Clean, Synthetic Tactical, and Real Battlefield audio"
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path")
    parser.add_argument(
        "--field_manifest",
        type=str,
        default="data/field_manifest.csv",
        help="Path to real battlefield audio manifest (CSV/JSONL)",
    )
    parser.add_argument(
        "--clean_manifest",
        type=str,
        default=None,
        help="Optional local manifest for clean audio (overrides HF dataset if specified)",
    )
    parser.add_argument("--dataset_name", type=str, default=None, help="HF dataset for clean/synthetic speech")
    parser.add_argument("--subset", type=str, default=None, help="HF dataset subset")
    parser.add_argument("--split", type=str, default=None, help="HF dataset split (default: test[:50])")
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--snr_min", type=float, default=None)
    parser.add_argument("--snr_max", type=float, default=None)
    parser.add_argument("--central_freq", type=float, default=None)
    parser.add_argument("--q", type=float, default=None)
    parser.add_argument(
        "--noise_type",
        type=str,
        default=None,
        choices=["white", "pink", "mixed"],
        help="Synthetic noise spectrum type (white, pink, or mixed)",
    )
    parser.add_argument(
        "--post_filter",
        dest="post_filter",
        action="store_true",
        default=None,
        help="Re-apply bandpass filter after noise mixing to attenuate >3kHz energy",
    )
    parser.add_argument(
        "--no_post_filter",
        dest="post_filter",
        action="store_false",
        help="Disable post-noise bandpass filtering",
    )
    parser.add_argument("--n_fft", type=int, default=1024)
    parser.add_argument("--n_mels", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_path", type=str, default="checkpoints/domain_realism_report.json")
    parser.add_argument("--plot_path", type=str, default="checkpoints/domain_realism_comparison.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg: Dict[str, Any] = {}
    if args.config and os.path.exists(args.config):
        cfg = load_yaml_config(args.config)
    elif os.path.exists("configs/config_qwen3_korean.yaml"):
        cfg = load_yaml_config("configs/config_qwen3_korean.yaml")

    dataset_cfg = cfg.get("dataset", {})
    deg_cfg = cfg.get("degradation", {})

    dataset_name = args.dataset_name or dataset_cfg.get("name", "kresnik/zeroth_korean")
    subset = args.subset if args.subset is not None else dataset_cfg.get("subset", None)
    split = args.split or "test[:50]"

    snr_min = args.snr_min if args.snr_min is not None else deg_cfg.get("min_snr_db", -5.0)
    snr_max = args.snr_max if args.snr_max is not None else deg_cfg.get("max_snr_db", 10.0)
    central_freq = args.central_freq if args.central_freq is not None else deg_cfg.get("central_freq", 1400.0)
    q = args.q if args.q is not None else deg_cfg.get("q", 0.707)
    noise_type = args.noise_type if args.noise_type is not None else deg_cfg.get("noise_type", "white")
    post_filter = args.post_filter if args.post_filter is not None else bool(deg_cfg.get("post_filter", False))

    run_domain_realism_analysis(
        field_manifest=args.field_manifest,
        clean_manifest=args.clean_manifest,
        dataset_name=dataset_name,
        subset=subset,
        split=split,
        sample_rate=args.sample_rate,
        snr_min=snr_min,
        snr_max=snr_max,
        central_freq=central_freq,
        q=q,
        noise_type=noise_type,
        post_filter=post_filter,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        seed=args.seed,
        report_path=args.report_path,
        plot_path=args.plot_path,
    )


if __name__ == "__main__":
    main()
