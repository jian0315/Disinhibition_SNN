# python scripts/diagnose.py --results_dir results/0519_disinhibition_coupling_v4
# python scripts/diagnose.py --results_dir results/0519_none_baseline_v2

"""
Layer-wise spike diagnostic script.

Loads a trained checkpoint and runs three inference conditions:
  full      — both visual + audio inputs
  vis_only  — audio zeroed out
  aud_only  — visual zeroed out

Collects per-sample, per-layer spike data and generates plots:
  layer_firing_rates.png     mean spikes/neuron/timestep per layer × condition
  spike_over_time.png        spike rate at each timestep, per layer (full condition)
  per_sample_dist.png        violin plots of per-sample total spikes per layer
  per_class_heatmap.png      mean spikes per class × layer (full condition)
  confusion_matrices.png     confusion matrices for all three conditions
  interneuron_analysis.png   VIP/SST analysis (disinhibitory models only)
  summary.txt                printed + saved text summary

Usage:
    python scripts/diagnose.py --results_dir results/0512_disinhibition_v12_1
    python scripts/diagnose.py --results_dir results/0512_disinhibition_v12_1 \\
        --cross_modal_type disinhibitory --n_samples 500 --gpu 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.simple_multimodal_snn import SimpleMultimodalSNN
from utils.data_loader import get_multimodal_dataloaders


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_ckpt(path: Path) -> dict:
    kw = {"map_location": "cpu"}
    try:
        return torch.load(path, **kw, weights_only=False)
    except TypeError:
        return torch.load(path, **kw)


def load_model_and_cfg(results_dir: Path, cross_modal_type: str, device: torch.device):
    cfg_path = results_dir / "config.json"
    if cfg_path.is_file():
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        ckpt_path = results_dir / "checkpoints" / f"{cross_modal_type}_best.pth"
        cfg = _load_ckpt(ckpt_path)["args"]

    ckpt_path = results_dir / "checkpoints" / f"{cross_modal_type}_best.pth"
    ckpt = _load_ckpt(ckpt_path)

    model = SimpleMultimodalSNN(
        visual_input_size=cfg["visual_size"],
        audio_input_size=cfg["audio_size"],
        hidden_size=300,
        feature_size=cfg["feature_dim"],
        num_classes=cfg["num_classes"],
        cross_modal_type=cross_modal_type,
        connection_strength=cfg["connection_strength"],
        num_timesteps=cfg["num_timesteps"],
        sst_input_source=cfg.get("sst_input_source", "visual_layer1"),
        tau_mem=cfg.get("tau_mem", 20.0),
        tau_syn=cfg.get("tau_syn", 10.0),
        v_thresh=cfg.get("v_thresh", 1.0),
        vip_v_thresh=cfg.get("vip_v_thresh", 1.0),
        sst_v_thresh=cfg.get("sst_v_thresh", 1.0),
        dis_vip_source=cfg.get("dis_vip_source", "audio_l1"),
        dis_target=cfg.get("dis_target", "visual_l2"),
    )
    # backward compat: AudioToVisualDisinhibitoryCrossModal ↔ DisinhibitoryCrossModal key rename
    _old_to_new = {
        "cross_modal.audio_to_visual_exc.weight": "cross_modal.source_to_target_exc.weight",
        "cross_modal.audio_to_vip_exc.weight":    "cross_modal.source_to_vip_exc.weight",
        "cross_modal.sst_to_visual_inhib.weight": "cross_modal.sst_to_target_inhib.weight",
    }
    _new_to_old = {v: k for k, v in _old_to_new.items()}

    state = ckpt["model_state_dict"]
    model_keys = {k for k, _ in model.named_parameters()} | {k for k, _ in model.named_buffers()}
    mismatched = [k for k in state if k not in model_keys]
    if mismatched:
        if any(k in _old_to_new for k in mismatched):
            state = {_old_to_new.get(k, k): v for k, v in state.items()}
        elif any(k in _new_to_old for k in mismatched):
            state = {_new_to_old.get(k, k): v for k, v in state.items()}

    model.load_state_dict(state)
    model.to(device).eval()
    return model, cfg


def get_test_loader(cfg: dict):
    _, test_loader = get_multimodal_dataloaders(
        dataset=cfg.get("dataset", "mnist"),
        batch_size=128,
        visual_size=cfg["visual_size"],
        audio_size=cfg["audio_size"],
        num_workers=4,
        data_root=cfg.get("data_root", "./data"),
        use_real_audio=cfg.get("use_real_audio", True),
        audio_root=cfg.get("audio_root", "./data/audiomnist/extracted/AudioMNIST-master/data"),
        audio_feature=cfg.get("audio_feature", "librosa_mel_notebook"),
        n_mfcc=cfg.get("n_mfcc", 40),
        audio_norm=cfg.get("audio_norm", "cmvn_time"),
        shuffle_train=False,
        librosa_sr=cfg.get("librosa_sr", 22050),
        mel_resize_hw=tuple(cfg.get("mel_resize_hw", [64, 64])),
        cache_librosa_mel_to_disk=cfg.get("cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=cfg.get("librosa_mel_cache_dir"),
    )
    return test_loader


# ---------------------------------------------------------------------------
# Inference: collect per-sample spike arrays + predictions
# ---------------------------------------------------------------------------

LAYER_KEYS = ["visual_l1", "visual_l2", "audio_l1", "audio_l2", "readout"]
INTERN_KEYS = ["vip", "sst", "vip_v2a", "sst_v2a"]


def run_inference(
    model: SimpleMultimodalSNN,
    loader,
    device: torch.device,
    zero_audio: bool = False,
    zero_visual: bool = False,
    n_samples: int | None = None,
):
    """
    Returns dict with keys:
        labels          (N,)
        preds           (N,)
        spikes_per_sample  dict[layer_name -> (N,)]  total spikes summed over time+neurons
        spike_trains       dict[layer_name -> (N, T, neurons)]
        spike_rate_over_time  dict[layer_name -> (T,)]  mean spike rate per timestep
    """
    all_labels, all_preds = [], []
    # Running accumulators for spike trains (kept as list of (batch, T, n) arrays)
    train_accum: dict[str, list] = {k: [] for k in LAYER_KEYS + INTERN_KEYS}
    n_collected = 0

    model.eval()
    with torch.no_grad():
        for vis, aud, labels in tqdm(loader, desc="  inference", leave=False):
            if n_samples is not None and n_collected >= n_samples:
                break

            vis, aud, labels = vis.to(device), aud.to(device), labels.to(device)
            if zero_audio:
                aud = torch.zeros_like(aud)
            if zero_visual:
                vis = torch.zeros_like(vis)

            out = model(vis, aud, return_spike_trains=True)

            # Truncate to n_samples if needed
            b = vis.shape[0]
            if n_samples is not None:
                remaining = n_samples - n_collected
                b = min(b, remaining)

            all_labels.append(labels[:b].cpu().numpy())
            all_preds.append(out["logits"][:b].argmax(dim=1).cpu().numpy())

            def collect(key, tensor):
                train_accum[key].append(tensor[:b].cpu().numpy())

            collect("visual_l1", out["visual_l1_spike_trains"])
            collect("visual_l2", out["visual_spike_trains"])
            collect("audio_l1", out["audio_l1_spike_trains"])
            collect("audio_l2", out["audio_spike_trains"])
            collect("readout", out["readout_spike_trains"])
            if "vip_spike_trains" in out:
                collect("vip", out["vip_spike_trains"])
                collect("sst", out["sst_spike_trains"])
            if "vip_v2a_spike_trains" in out:
                collect("vip_v2a", out["vip_v2a_spike_trains"])
                collect("sst_v2a", out["sst_v2a_spike_trains"])

            n_collected += b

    labels_arr = np.concatenate(all_labels)
    preds_arr = np.concatenate(all_preds)

    # Stack: (N, T, neurons)
    trains: dict[str, np.ndarray] = {}
    for k in LAYER_KEYS + INTERN_KEYS:
        if train_accum[k]:
            trains[k] = np.concatenate(train_accum[k], axis=0)

    # Per-sample total spike count (sum over T and neurons)
    spikes_per_sample = {k: v.sum(axis=(1, 2)) for k, v in trains.items()}

    # Mean spike rate per timestep (mean over samples and neurons)
    spike_rate_over_time = {k: v.mean(axis=(0, 2)) for k, v in trains.items()}

    return {
        "labels": labels_arr,
        "preds": preds_arr,
        "spikes_per_sample": spikes_per_sample,
        "spike_trains": trains,
        "spike_rate_over_time": spike_rate_over_time,
    }


def accuracy(labels, preds):
    return (labels == preds).mean() * 100.0


def confusion_matrix(labels, preds, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, preds):
        cm[t, p] += 1
    return cm


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

CONDITION_LABELS = {"full": "Full (V+A)", "vis_only": "Visual only", "aud_only": "Audio only"}
LAYER_DISPLAY = {
    "visual_l1": "Visual L1\n(300n)", "visual_l2": "Visual L2\n(64n)",
    "audio_l1": "Audio L1\n(300n)", "audio_l2": "Audio L2\n(64n)",
    "readout": "Readout\n(10n)", "vip": "VIP\n(intern.)", "sst": "SST\n(intern.)",
}
LAYER_COLORS = {
    "visual_l1": "#4472C4", "visual_l2": "#2196F3",
    "audio_l1": "#E74C3C", "audio_l2": "#FF7043",
    "readout": "#2ECC71", "vip": "#9B59B6", "sst": "#F39C12",
}
COND_COLORS = {"full": "#333333", "vis_only": "#2196F3", "aud_only": "#E74C3C"}


def _compute_rates(conditions, layer_list, results, n_timesteps, n_neurons):
    """Return {cond: {layer: rate}} and the max rate across all."""
    rates_dict = {}
    for cond in conditions:
        rates_dict[cond] = {}
        for layer in layer_list:
            spikes = results[cond]["spikes_per_sample"][layer]
            rates_dict[cond][layer] = float(
                spikes.sum() / (len(spikes) * n_timesteps * n_neurons.get(layer, 1))
            )
    max_rate = max(r for d in rates_dict.values() for r in d.values()) if rates_dict else 1e-6
    return rates_dict, max_rate


def _draw_bar_group(ax, conditions, layer_list, rates_dict, ylim=None):
    """Draw grouped bars from pre-computed rates_dict; annotate values."""
    width = 0.25
    x = np.arange(len(layer_list))
    for i, cond in enumerate(conditions):
        rates = [rates_dict[cond][layer] for layer in layer_list]
        offset = (i - len(conditions) / 2 + 0.5) * width
        bars = ax.bar(x + offset, rates, width, label=CONDITION_LABELS[cond],
                      color=COND_COLORS[cond], alpha=0.85)
        for bar, rate in zip(bars, rates):
            if rate > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{rate:.4f}", ha="center", va="bottom", fontsize=8)
    max_rate = max(r for d in rates_dict.values() for r in d.values()) if rates_dict else 1e-6
    ax.set_ylim(bottom=0, top=(ylim if ylim is not None else max_rate * 1.18))
    ax.set_xticks(x)
    ax.set_xticklabels([LAYER_DISPLAY.get(l, l) for l in layer_list])
    ax.set_ylabel("Mean spikes / neuron / timestep")


def fig_layer_firing_rates(results: dict, n_timesteps: int, out_path: Path,
                            ylim_main: float = None, ylim_intern: float = None):
    """Bar chart: mean spikes/neuron/timestep per layer. Interneurons in a separate subplot.
    Saves layer_rates.json next to the PNG for later scale unification."""
    conditions = list(results.keys())
    n_neurons = {"visual_l1": 300, "visual_l2": 64, "audio_l1": 300, "audio_l2": 64,
                 "readout": 10, "vip": 64, "sst": 64, "vip_v2a": 64, "sst_v2a": 64}

    main_layers = [k for k in LAYER_KEYS if k in results[conditions[0]]["spikes_per_sample"]]
    intern_layers = [k for k in INTERN_KEYS if k in results[conditions[0]]["spikes_per_sample"]]

    main_rates, max_main = _compute_rates(conditions, main_layers, results, n_timesteps, n_neurons)
    intern_rates, max_intern = _compute_rates(conditions, intern_layers, results, n_timesteps, n_neurons) if intern_layers else ({}, 0)

    # save for later scale unification
    import json as _json
    rates_json = out_path.parent / "layer_rates.json"
    _json.dump({"main": main_rates, "intern": intern_rates,
                "max_main": max_main, "max_intern": max_intern}, open(rates_json, "w"), indent=2)

    has_intern = len(intern_layers) > 0
    if has_intern:
        fig, (ax_main, ax_intern) = plt.subplots(
            1, 2, figsize=(max(14, (len(main_layers) + len(intern_layers)) * 2), 7),
            gridspec_kw={"width_ratios": [len(main_layers), max(len(intern_layers), 1)]}
        )
    else:
        fig, ax_main = plt.subplots(figsize=(max(14, len(main_layers) * 2), 7))

    _draw_bar_group(ax_main, conditions, main_layers, main_rates, ylim=ylim_main)
    ax_main.set_title("Main Layers")
    ax_main.legend()

    if has_intern:
        _draw_bar_group(ax_intern, conditions, intern_layers, intern_rates, ylim=ylim_intern)
        ax_intern.set_title("Interneurons")
        ax_intern.legend()

    fig.suptitle("Layer-wise Firing Rates by Condition", fontsize=13, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def sync_layer_firing_rates(results_dirs: list):
    """Re-draw layer_firing_rates.png across multiple experiments with unified y-axis scales."""
    import json as _json
    all_jsons = []
    for d in results_dirs:
        p = Path(d) / "diagnostics" / "layer_rates.json"
        if not p.exists():
            print(f"[warn] {p} not found — skipping"); continue
        all_jsons.append(_json.load(open(p)))

    if not all_jsons:
        print("[warn] No layer_rates.json found, cannot sync scales."); return

    global_max_main   = max(j["max_main"]   for j in all_jsons)
    global_max_intern = max(j["max_intern"]  for j in all_jsons)
    ylim_main   = global_max_main   * 1.18
    ylim_intern = global_max_intern * 1.18

    for d in results_dirs:
        rates_json = Path(d) / "diagnostics" / "layer_rates.json"
        out_path   = Path(d) / "diagnostics" / "layer_firing_rates.png"
        if not rates_json.exists(): continue

        data = _json.load(open(rates_json))
        main_rates   = data["main"]
        intern_rates = data["intern"]
        conditions   = list(main_rates.keys())
        main_layers  = list(next(iter(main_rates.values())).keys()) if main_rates else []
        intern_layers = list(next(iter(intern_rates.values())).keys()) if intern_rates else []

        has_intern = len(intern_layers) > 0
        if has_intern:
            fig, (ax_main, ax_intern) = plt.subplots(
                1, 2, figsize=(max(14, (len(main_layers) + len(intern_layers)) * 2), 7),
                gridspec_kw={"width_ratios": [len(main_layers), max(len(intern_layers), 1)]}
            )
        else:
            fig, ax_main = plt.subplots(figsize=(max(14, len(main_layers) * 2), 7))

        _draw_bar_group(ax_main, conditions, main_layers, main_rates, ylim=ylim_main)
        ax_main.set_title("Main Layers")
        ax_main.legend()
        if has_intern:
            _draw_bar_group(ax_intern, conditions, intern_layers, intern_rates, ylim=ylim_intern)
            ax_intern.set_title("Interneurons")
            ax_intern.legend()

        exp_name = Path(d).name
        fig.suptitle(f"Layer-wise Firing Rates — {exp_name}\n(scale unified)", fontsize=12, y=1.01)
        plt.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  updated: {out_path}")


def fig_spike_over_time(results: dict, out_path: Path):
    """Line chart: spike rate over time for 'full' condition."""
    data = results["full"]["spike_rate_over_time"]
    present_layers = [k for k in LAYER_KEYS + INTERN_KEYS if k in data]

    fig, axes = plt.subplots(1, len(present_layers), figsize=(3.5 * len(present_layers), 4), sharey=False)
    if len(present_layers) == 1:
        axes = [axes]

    for ax, layer in zip(axes, present_layers):
        rates = data[layer]
        ax.plot(rates, color=LAYER_COLORS.get(layer, "gray"), linewidth=2)
        ax.set_title(LAYER_DISPLAY.get(layer, layer))
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Mean spike rate")
        ax.set_ylim(bottom=0)
        # annotate final value at the end of the line
        final = rates[-1]
        ax.annotate(f"{final:.4f}", xy=(len(rates) - 1, final),
                    xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=LAYER_COLORS.get(layer, "gray"))

    fig.suptitle("Spike Rate Over Time (Full condition)", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_per_sample_dist(results: dict, out_path: Path):
    """Violin plots: per-sample spike count distribution per layer."""
    conditions = list(results.keys())
    present_layers = [k for k in LAYER_KEYS + INTERN_KEYS
                      if k in results[conditions[0]]["spikes_per_sample"]]

    fig, axes = plt.subplots(1, len(present_layers), figsize=(3 * len(present_layers), 5), sharey=False)
    if len(present_layers) == 1:
        axes = [axes]

    for ax, layer in zip(axes, present_layers):
        data_by_cond = [results[c]["spikes_per_sample"][layer] for c in conditions]
        parts = ax.violinplot(data_by_cond, positions=range(len(conditions)), showmedians=True)
        for pc, cond in zip(parts["bodies"], conditions):
            pc.set_facecolor(COND_COLORS[cond])
            pc.set_alpha(0.7)
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([c[:3] for c in conditions], fontsize=8)
        ax.set_title(LAYER_DISPLAY.get(layer, layer), fontsize=9)
        ax.set_ylabel("Total spikes / sample" if layer == present_layers[0] else "")
        # annotate median value above each violin
        for pos, arr in enumerate(data_by_cond):
            med = float(np.median(arr))
            ax.text(pos, med, f"{med:.0f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Per-sample Spike Count Distributions", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_per_class_heatmap(results: dict, n_classes: int, out_path: Path):
    """Heatmap: mean total spikes per sample, by class × layer (full condition)."""
    data = results["full"]
    present_layers = [k for k in LAYER_KEYS + INTERN_KEYS
                      if k in data["spikes_per_sample"]]

    matrix = np.zeros((n_classes, len(present_layers)))
    for j, layer in enumerate(present_layers):
        spikes = data["spikes_per_sample"][layer]
        for cls in range(n_classes):
            mask = data["labels"] == cls
            matrix[cls, j] = spikes[mask].mean() if mask.sum() > 0 else 0.0

    fig, ax = plt.subplots(figsize=(max(8, len(present_layers) * 1.2), 6))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(present_layers)))
    ax.set_xticklabels([LAYER_DISPLAY.get(l, l) for l in present_layers], rotation=30, ha="right")
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels([f"Digit {i}" for i in range(n_classes)])
    ax.set_title("Mean Spikes per Sample by Class × Layer (Full condition)")
    plt.colorbar(im, ax=ax, label="Mean total spikes")
    # annotate cell values
    thresh = matrix.max() / 2
    for ci in range(n_classes):
        for cj in range(len(present_layers)):
            ax.text(cj, ci, f"{matrix[ci, cj]:.1f}",
                    ha="center", va="center", fontsize=7,
                    color="white" if matrix[ci, cj] > thresh else "black")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_confusion_matrices(results: dict, n_classes: int, out_path: Path):
    conditions = list(results.keys())
    fig, axes = plt.subplots(1, len(conditions), figsize=(5 * len(conditions), 5))
    if len(conditions) == 1:
        axes = [axes]

    for ax, cond in zip(axes, conditions):
        cm = confusion_matrix(results[cond]["labels"], results[cond]["preds"], n_classes)
        acc = accuracy(results[cond]["labels"], results[cond]["preds"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{CONDITION_LABELS[cond]}\nAcc={acc:.1f}%")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        plt.colorbar(im, ax=ax)
        thresh = cm.max() / 2
        for i in range(n_classes):
            for j in range(n_classes):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_interneuron_analysis(results: dict, out_path: Path):
    """VIP/SST activity vs audio_l1 activity, and vs visual_l1 activity."""
    data = results["full"]
    if "vip" not in data["spikes_per_sample"]:
        return  # not a disinhibitory model

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # VIP spikes vs audio_l1 spikes
    ax = axes[0, 0]
    x = data["spikes_per_sample"]["audio_l1"]
    y = data["spikes_per_sample"]["vip"]
    ax.scatter(x, y, alpha=0.1, s=5, color=LAYER_COLORS["vip"])
    ax.set_xlabel("Audio L1 total spikes / sample")
    ax.set_ylabel("VIP total spikes / sample")
    ax.set_title("VIP activity vs Audio L1")
    corr = np.corrcoef(x, y)[0, 1]
    ax.text(0.05, 0.95, f"r={corr:.3f}\nmean VIP={y.mean():.1f}", transform=ax.transAxes,
            va="top", fontsize=10, fontweight="bold")

    # SST spikes vs visual_l1 spikes
    ax = axes[0, 1]
    x = data["spikes_per_sample"]["visual_l1"]
    y = data["spikes_per_sample"]["sst"]
    ax.scatter(x, y, alpha=0.1, s=5, color=LAYER_COLORS["sst"])
    ax.set_xlabel("Visual L1 total spikes / sample")
    ax.set_ylabel("SST total spikes / sample")
    ax.set_title("SST activity vs Visual L1")
    corr = np.corrcoef(x, y)[0, 1]
    ax.text(0.05, 0.95, f"r={corr:.3f}\nmean SST={y.mean():.1f}", transform=ax.transAxes,
            va="top", fontsize=10, fontweight="bold")

    # VIP spikes vs SST spikes (expect negative correlation — VIP suppresses SST)
    ax = axes[1, 0]
    x = data["spikes_per_sample"]["vip"]
    y = data["spikes_per_sample"]["sst"]
    ax.scatter(x, y, alpha=0.1, s=5, color="#795548")
    ax.set_xlabel("VIP total spikes / sample")
    ax.set_ylabel("SST total spikes / sample")
    ax.set_title("VIP vs SST (expect negative r if circuit works)")
    corr = np.corrcoef(x, y)[0, 1]
    ax.text(0.05, 0.95, f"r={corr:.3f}", transform=ax.transAxes,
            va="top", fontsize=12, fontweight="bold")

    # Interneuron mean firing rates over time
    ax = axes[1, 1]
    for k in ("vip", "sst"):
        if k in data["spike_rate_over_time"]:
            ax.plot(data["spike_rate_over_time"][k], label=k.upper(),
                    color=LAYER_COLORS[k], linewidth=2)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean spike rate")
    ax.set_title("Interneuron Activity Over Time")
    ax.legend()
    ax.set_ylim(bottom=0)

    fig.suptitle("Disinhibitory Circuit Interneuron Analysis (Full condition)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fig_audio_visual_scatter(results: dict, out_path: Path):
    """Scatter: audio_l2 vs visual_l2 spikes, coloured by correct/wrong."""
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    for ax, (cond, data) in zip(axes, results.items()):
        x = data["spikes_per_sample"].get("visual_l2", np.zeros(1))
        y = data["spikes_per_sample"].get("audio_l2", np.zeros(1))
        correct = data["labels"] == data["preds"]
        ax.scatter(x[~correct], y[~correct], alpha=0.3, s=5, c="red", label="wrong")
        ax.scatter(x[correct], y[correct], alpha=0.2, s=5, c="blue", label="correct")
        ax.set_xlabel("Visual L2 spikes / sample")
        ax.set_ylabel("Audio L2 spikes / sample")
        acc = accuracy(data["labels"], data["preds"])
        ax.set_title(f"{CONDITION_LABELS[cond]}\n(acc={acc:.1f}%)")
        ax.legend(markerscale=3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--cross_modal_type", default=None,
                        help="If not set, auto-detect from checkpoint files.")
    parser.add_argument("--n_samples", type=int, default=None,
                        help="Limit number of test samples (default: all).")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--sync_with", nargs="+", default=None,
                        help="Additional results dirs to sync y-axis scale with. "
                             "Reads layer_rates.json (run diagnose.py on each first). "
                             "Re-draws layer_firing_rates.png for ALL listed dirs.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # Auto-detect cross_modal_type
    cross_modal_type = args.cross_modal_type
    if cross_modal_type is None:
        ckpt_dir = results_dir / "checkpoints"
        candidates = sorted(ckpt_dir.glob("*_best.pth"))
        if not candidates:
            raise FileNotFoundError(f"No *_best.pth found in {ckpt_dir}")
        cross_modal_type = candidates[0].stem.replace("_best", "")
        print(f"[auto] cross_modal_type = {cross_modal_type!r}")

    print(f"Loading model from {results_dir} ...")
    model, cfg = load_model_and_cfg(results_dir, cross_modal_type, device)
    n_timesteps = cfg.get("num_timesteps", 20)
    n_classes = cfg.get("num_classes", 10)

    print("Loading test data ...")
    test_loader = get_test_loader(cfg)

    out_dir = results_dir / "diagnostics"
    out_dir.mkdir(exist_ok=True)
    print(f"Output → {out_dir}")

    # -----------------------------------------------------------------------
    conditions = {
        "full":     dict(zero_audio=False, zero_visual=False),
        "vis_only": dict(zero_audio=True,  zero_visual=False),
        "aud_only": dict(zero_audio=False, zero_visual=True),
    }
    all_results: dict[str, dict] = {}

    for cond_name, flags in conditions.items():
        print(f"\n[{cond_name}]")
        all_results[cond_name] = run_inference(
            model, test_loader, device,
            n_samples=args.n_samples,
            **flags,
        )

    # -----------------------------------------------------------------------
    # Summary text
    # -----------------------------------------------------------------------
    lines = ["=" * 60, f"Diagnostic summary: {results_dir.name}", "=" * 60]
    lines.append(f"Model type: {cross_modal_type}  |  timesteps: {n_timesteps}")
    lines.append(f"N samples: {len(all_results['full']['labels'])}\n")

    lines.append("--- Accuracy ---")
    for cond, data in all_results.items():
        acc = accuracy(data["labels"], data["preds"])
        lines.append(f"  {CONDITION_LABELS[cond]:<20}: {acc:.2f}%")

    lines.append("\n--- Mean spikes / neuron / timestep ---")
    n_neurons = {"visual_l1": 300, "visual_l2": 64, "audio_l1": 300,
                 "audio_l2": 64, "readout": 10, "vip": 64, "sst": 64}
    present_layers = [k for k in LAYER_KEYS + INTERN_KEYS
                      if k in all_results["full"]["spikes_per_sample"]]
    header = f"  {'Layer':<14}" + "".join(f"{CONDITION_LABELS[c]:<22}" for c in conditions)
    lines.append(header)
    for layer in present_layers:
        row = f"  {layer:<14}"
        for cond, data in all_results.items():
            sp = data["spikes_per_sample"][layer]
            n_samp = len(sp)
            rate = sp.sum() / (n_samp * n_timesteps * n_neurons.get(layer, 1))
            row += f"{rate:<22.4f}"
        lines.append(row)

    lines.append("\n--- Per-layer mean spikes / sample (full condition) ---")
    for layer in present_layers:
        sp = all_results["full"]["spikes_per_sample"][layer]
        lines.append(f"  {layer:<14}: mean={sp.mean():.1f}  median={np.median(sp):.1f}"
                     f"  std={sp.std():.1f}  min={sp.min():.0f}  max={sp.max():.0f}")

    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "summary.txt").write_text(summary)

    # -----------------------------------------------------------------------
    # Plots
    # -----------------------------------------------------------------------
    print("\nGenerating plots ...")

    fig_layer_firing_rates(all_results, n_timesteps, out_dir / "layer_firing_rates.png")
    fig_spike_over_time(all_results, out_dir / "spike_over_time.png")
    fig_per_sample_dist(all_results, out_dir / "per_sample_dist.png")
    fig_per_class_heatmap(all_results, n_classes, out_dir / "per_class_heatmap.png")
    fig_confusion_matrices(all_results, n_classes, out_dir / "confusion_matrices.png")
    fig_interneuron_analysis(all_results, out_dir / "interneuron_analysis.png")
    fig_audio_visual_scatter(all_results, out_dir / "audio_visual_scatter.png")

    if args.sync_with:
        all_dirs = [str(results_dir)] + args.sync_with
        print(f"\nSyncing y-axis scales across {len(all_dirs)} experiments ...")
        sync_layer_firing_rates(all_dirs)

    print(f"\nDone. Results saved to {out_dir}/")


if __name__ == "__main__":
    main()
