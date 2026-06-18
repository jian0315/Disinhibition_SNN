"""
Visualization utilities for multimodal SNN analysis

Includes spike raster plots, training curves, and feature space visualization
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

SavePath = Optional[Union[str, Path]]


def plot_spike_trains(
    visual_spikes: torch.Tensor,
    audio_spikes: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    num_samples: int = 5,
    save_path: Optional[str] = None
):
    """
    Plot spike raster plots for visual and audio pathways
    
    Args:
        visual_spikes: Visual spike trains (batch, time, features)
        audio_spikes: Audio spike trains (batch, time, features)
        labels: Class labels (optional)
        num_samples: Number of samples to plot
        save_path: Path to save figure
    """
    if isinstance(visual_spikes, torch.Tensor):
        visual_spikes = visual_spikes.cpu().numpy()
    if isinstance(audio_spikes, torch.Tensor):
        audio_spikes = audio_spikes.cpu().numpy()
    
    num_samples = min(num_samples, visual_spikes.shape[0])
    
    fig, axes = plt.subplots(num_samples, 2, figsize=(12, 2 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # Visual spikes
        visual_data = visual_spikes[i]  # (time, features)
        spike_times, spike_neurons = np.where(visual_data.T > 0)
        
        axes[i, 0].scatter(spike_times, spike_neurons, s=1, c='blue', alpha=0.6)
        axes[i, 0].set_xlabel('Time step')
        axes[i, 0].set_ylabel('Neuron index')
        title = f'Visual spikes (sample {i})'
        if labels is not None:
            title += f' - Label: {labels[i].item()}'
        axes[i, 0].set_title(title)
        axes[i, 0].set_xlim(0, visual_data.shape[0])
        
        # Audio spikes
        audio_data = audio_spikes[i]  # (time, features)
        spike_times, spike_neurons = np.where(audio_data.T > 0)
        
        axes[i, 1].scatter(spike_times, spike_neurons, s=1, c='red', alpha=0.6)
        axes[i, 1].set_xlabel('Time step')
        axes[i, 1].set_ylabel('Neuron index')
        title = f'Audio spikes (sample {i})'
        if labels is not None:
            title += f' - Label: {labels[i].item()}'
        axes[i, 1].set_title(title)
        axes[i, 1].set_xlim(0, audio_data.shape[0])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Spike trains saved to {save_path}")
    
    plt.show()


def plot_training_curves(
    train_metrics: Dict[str, List[float]],
    val_metrics: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """
    Plot training and validation curves
    
    Args:
        train_metrics: Dictionary of training metrics over epochs
        val_metrics: Dictionary of validation metrics over epochs
        save_path: Path to save figure
    """
    metrics_to_plot = ['loss', 'accuracy', 'spike_count', 'efficiency']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        if metric in train_metrics and metric in val_metrics:
            epochs = range(1, len(train_metrics[metric]) + 1)
            
            axes[idx].plot(epochs, train_metrics[metric], 
                          label='Train', marker='o', linewidth=2)
            axes[idx].plot(epochs, val_metrics[metric], 
                          label='Validation', marker='s', linewidth=2)
            
            axes[idx].set_xlabel('Epoch', fontsize=12)
            axes[idx].set_ylabel(metric.replace('_', ' ').title(), fontsize=12)
            axes[idx].set_title(f'{metric.replace("_", " ").title()} over Training', 
                               fontsize=14)
            axes[idx].legend(fontsize=10)
            axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()


def plot_feature_space(
    visual_features: torch.Tensor,
    audio_features: torch.Tensor,
    labels: torch.Tensor,
    method: str = 'pca',
    save_path: Optional[str] = None
):
    """
    Plot feature space using dimensionality reduction
    
    Args:
        visual_features: Visual feature vectors (batch, features)
        audio_features: Audio feature vectors (batch, features)
        labels: Class labels (batch,)
        method: Dimensionality reduction method ('pca' or 'tsne')
        save_path: Path to save figure
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    
    # Convert to numpy
    if isinstance(visual_features, torch.Tensor):
        visual_features = visual_features.cpu().detach().numpy()
    if isinstance(audio_features, torch.Tensor):
        audio_features = audio_features.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # Reduce dimensionality
    if method == 'pca':
        reducer = PCA(n_components=2)
    elif method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    visual_2d = reducer.fit_transform(visual_features)
    audio_2d = reducer.fit_transform(audio_features)
    
    # Concatenate for joint visualization
    fused_features = np.concatenate([visual_features, audio_features], axis=1)
    fused_2d = reducer.fit_transform(fused_features)
    
    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Visual features
    scatter = axes[0].scatter(visual_2d[:, 0], visual_2d[:, 1], 
                             c=labels, cmap='tab10', alpha=0.6, s=20)
    axes[0].set_title('Visual Feature Space', fontsize=14)
    axes[0].set_xlabel(f'{method.upper()} 1')
    axes[0].set_ylabel(f'{method.upper()} 2')
    
    # Audio features
    axes[1].scatter(audio_2d[:, 0], audio_2d[:, 1], 
                   c=labels, cmap='tab10', alpha=0.6, s=20)
    axes[1].set_title('Audio Feature Space', fontsize=14)
    axes[1].set_xlabel(f'{method.upper()} 1')
    axes[1].set_ylabel(f'{method.upper()} 2')
    
    # Fused features
    axes[2].scatter(fused_2d[:, 0], fused_2d[:, 1], 
                   c=labels, cmap='tab10', alpha=0.6, s=20)
    axes[2].set_title('Fused Feature Space', fontsize=14)
    axes[2].set_xlabel(f'{method.upper()} 1')
    axes[2].set_ylabel(f'{method.upper()} 2')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=axes, orientation='horizontal', 
                       pad=0.05, aspect=40)
    cbar.set_label('Class Label', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature space visualization saved to {save_path}")
    
    plt.show()


def plot_cross_modal_comparison(
    results: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None
):
    """
    Compare different cross-modal connection types
    
    Args:
        results: Dictionary mapping connection type to metrics
                 e.g., {'none': {...}, 'excitatory': {...}, 'disinhibitory': {...}}
        save_path: Path to save figure
    """
    connection_types = list(results.keys())
    metrics = ['accuracy', 'efficiency', 'spike_count']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    for idx, metric in enumerate(metrics):
        values = [np.mean(results[conn][metric]) for conn in connection_types]
        stds = [np.std(results[conn][metric]) for conn in connection_types]
        
        x_pos = np.arange(len(connection_types))
        axes[idx].bar(x_pos, values, yerr=stds, capsize=5, alpha=0.7,
                     color=['gray', 'blue', 'red', 'purple'][:len(connection_types)])
        axes[idx].set_xticks(x_pos)
        axes[idx].set_xticklabels(connection_types, rotation=15)
        axes[idx].set_ylabel(metric.replace('_', ' ').title())
        axes[idx].set_title(f'{metric.replace("_", " ").title()} Comparison')
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cross-modal comparison saved to {save_path}")
    
    plt.show()


def plot_learning_curves_overlay(
    runs: Dict[str, Tuple[Dict[str, List[float]], Dict[str, List[float]]]],
    metrics_val: Optional[List[str]] = None,
    metrics_train: Optional[List[str]] = None,
    save_path: SavePath = None,
    title_suffix: str = "",
    show: bool = False,
) -> None:
    """
    Overlay training curves for multiple runs (e.g. none vs. disinhibitory).

    Args:
        runs: Mapping run_label -> (train_metrics, val_metrics)
        metrics_val: Validation metrics to plot (default: accuracy, loss, spike_count)
        metrics_train: Train metrics to plot (default: same as metrics_val)
        save_path: If set, save figure and close (no display) unless show=True
        title_suffix: Appended to figure suptitle
        show: If True, call plt.show()
    """
    if metrics_val is None:
        metrics_val = ["accuracy", "loss", "spike_count"]
    if metrics_train is None:
        metrics_train = list(metrics_val)

    n_panels = len(metrics_val) + len(metrics_train)
    n_cols = 2
    n_rows = int(np.ceil(n_panels / n_cols))
    fig_w = 14 if len(runs) >= 4 else 12
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, 4 * n_rows))
    axes = np.atleast_2d(axes)
    ax_flat = axes.ravel()

    styles = ["-", "--", "-.", ":"]
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(runs), 2)))

    for ax_idx, metric in enumerate(metrics_val):
        ax = ax_flat[ax_idx]
        for i, (label, (train_m, val_m)) in enumerate(runs.items()):
            if metric not in val_m:
                continue
            y = val_m[metric]
            ep = range(1, len(y) + 1)
            ax.plot(
                ep,
                y,
                label=f"{label} (val)",
                color=colors[i % len(colors)],
                linestyle=styles[0],
                linewidth=2,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Validation {metric.replace('_', ' ').title()}")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    offset = len(metrics_val)
    for j, metric in enumerate(metrics_train):
        ax = ax_flat[offset + j]
        for i, (label, (train_m, val_m)) in enumerate(runs.items()):
            if metric not in train_m:
                continue
            y = train_m[metric]
            ep = range(1, len(y) + 1)
            ax.plot(
                ep,
                y,
                label=f"{label} (train)",
                color=colors[i % len(colors)],
                linestyle=styles[1],
                linewidth=2,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_title(f"Train {metric.replace('_', ' ').title()}")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for k in range(n_panels, ax_flat.size):
        ax_flat[k].set_visible(False)

    fig.suptitle(f"Learning curves {title_suffix}".strip(), fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_val_accuracy_vs_epoch(
    val_acc_by_run: Dict[str, List[float]],
    save_path: SavePath = None,
    title: str = "Validation accuracy vs epoch",
    show: bool = False,
) -> None:
    """Single-panel val accuracy for many runs."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(val_acc_by_run), 2)))
    for i, (name, y) in enumerate(val_acc_by_run.items()):
        y = np.asarray(y, dtype=float)
        ax.plot(
            range(1, len(y) + 1),
            y,
            label=name,
            color=colors[i % len(colors)],
            linewidth=2,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.3)
    flat = [float(x) for seq in val_acc_by_run.values() for x in seq]
    if flat:
        lo, hi = min(flat), max(flat)
        pad = max(0.02, (hi - lo) * 0.05)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _normalize01(values: List[float]) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < 1e-12:
        return np.ones_like(a)
    return (a - lo) / (hi - lo)


def plot_learning_efficiency_comparison(
    val_acc_by_run: Dict[str, List[float]],
    save_path: SavePath = None,
    show: bool = False,
    early_epoch_end: int = 6,
) -> None:
    """
    Compare how quickly validation accuracy improves across runs.

    Panels:
      - Val accuracy vs epoch
      - Per-epoch Δ val acc (gain vs previous epoch)
      - Cumulative gain: val_acc[e] − val_acc[0]
      - Grouped bars: within-metric min–max normalized scores
        (early learning rate, mean val acc over trajectory, speed to 90% of best)
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(val_acc_by_run), 2)))

    # (0, 0) Val accuracy
    ax = axes[0, 0]
    for i, (name, y) in enumerate(val_acc_by_run.items()):
        y = np.asarray(y, dtype=float)
        ax.plot(
            range(1, len(y) + 1),
            y,
            label=name,
            color=colors[i % len(colors)],
            linewidth=2,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Validation accuracy vs epoch")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)

    # (0, 1) Per-epoch gain
    ax = axes[0, 1]
    for i, (name, y) in enumerate(val_acc_by_run.items()):
        y = np.asarray(y, dtype=float)
        if len(y) < 2:
            continue
        d = np.diff(y)
        ax.plot(
            range(2, len(y) + 1),
            d,
            label=name,
            color=colors[i % len(colors)],
            linewidth=1.5,
            alpha=0.9,
        )
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Δ val acc (vs previous)")
    ax.set_title("Per-epoch validation gain (learning speed)")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(True, alpha=0.3)

    # (1, 0) Cumulative improvement vs first epoch
    ax = axes[1, 0]
    for i, (name, y) in enumerate(val_acc_by_run.items()):
        y = np.asarray(y, dtype=float)
        cg = y - y[0]
        ax.plot(
            range(1, len(y) + 1),
            cg,
            label=name,
            color=colors[i % len(colors)],
            linewidth=2,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val acc − val acc (epoch 1)")
    ax.set_title("Cumulative lift from first epoch")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(True, alpha=0.3)

    # (1, 1) Summary bars (normed per metric across runs; higher = better)
    ax = axes[1, 1]
    names = list(val_acc_by_run.keys())
    early_slopes: List[float] = []
    auc_mean: List[float] = []
    inv_ep90: List[float] = []
    for _, y in val_acc_by_run.items():
        y_arr = np.asarray(y, dtype=float)
        E = len(y_arr)
        best = float(np.max(y_arr)) if E else 0.0
        hi = min(early_epoch_end, E)
        if hi >= 2:
            early_slopes.append(float(np.mean(np.diff(y_arr[:hi]))))
        else:
            early_slopes.append(0.0)
        auc_mean.append(float(np.trapz(y_arr) / E) if E else 0.0)
        thr = 0.9 * best
        idx = np.where(y_arr >= thr)[0]
        ep90 = int(idx[0] + 1) if len(idx) else E
        inv_ep90.append(1.0 / float(ep90) if ep90 else 0.0)

    ne = _normalize01(early_slopes)
    na = _normalize01(auc_mean)
    ns = _normalize01(inv_ep90)
    x = np.arange(len(names))
    w = 0.25
    ax.bar(x - w, ne, w, label="Early Δ (norm)", color="steelblue")
    ax.bar(x, na, w, label="Mean val acc (trapz/E, norm)", color="darkorange")
    ax.bar(x + w, ns, w, label="1 / epoch@90%best (norm)", color="seagreen")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Score (min–max normalized within metric)")
    ax.set_title("Learning efficiency (higher = better for each metric)")
    ax.legend(fontsize=7)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0.0, 1.12)

    fig.suptitle("Learning efficiency comparison", fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_matrices_compare(
    matrices: Dict[str, np.ndarray],
    class_names: Optional[List[str]] = None,
    save_path: SavePath = None,
    normalize: bool = True,
    show: bool = False,
) -> None:
    """Side-by-side confusion matrices (counts or row-normalized recall)."""
    if class_names is None:
        n = next(iter(matrices.values())).shape[0]
        class_names = [str(i) for i in range(n)]

    n_runs = len(matrices)
    fig, axes = plt.subplots(1, n_runs, figsize=(5 * n_runs, 4.5))
    if n_runs == 1:
        axes = np.array([axes])

    for ax, (name, cm) in zip(axes, matrices.items()):
        cm = np.asarray(cm, dtype=float)
        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            plot_cm = cm / row_sums
            fmt = ".2f"
            cbar_label = "Recall (row norm)"
        else:
            plot_cm = cm
            fmt = ".0f"
            cbar_label = "Count"

        sns.heatmap(
            plot_cm,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            vmin=0.0 if normalize else None,
            vmax=1.0 if normalize else None,
        )
        ax.set_title(name)
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")

    fig.suptitle("Confusion matrices (test/val split)" + (" — row-normalized" if normalize else ""))
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_matrices_grid(
    matrices: Dict[str, np.ndarray],
    class_names: Optional[List[str]] = None,
    save_path: SavePath = None,
    normalize: bool = True,
    ncols: int = 2,
    show: bool = False,
) -> None:
    """Confusion matrices in a 2-D grid (for many runs)."""
    if class_names is None:
        n = next(iter(matrices.values())).shape[0]
        class_names = [str(i) for i in range(n)]

    items = list(matrices.items())
    n_runs = len(items)
    ncols = max(1, min(ncols, n_runs))
    nrows = int(np.ceil(n_runs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes = np.atleast_2d(axes)
    for idx, (name, cm) in enumerate(items):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        cm = np.asarray(cm, dtype=float)
        if normalize:
            row_sums = cm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            plot_cm = cm / row_sums
            fmt = ".2f"
        else:
            plot_cm = cm
            fmt = ".0f"
        sns.heatmap(
            plot_cm,
            annot=True,
            fmt=fmt,
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            vmin=0.0 if normalize else None,
            vmax=1.0 if normalize else None,
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("True")
        ax.set_xlabel("Pred")
    for idx in range(n_runs, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].set_visible(False)

    fig.suptitle(
        "Confusion matrices" + (" — recall (row norm)" if normalize else " — counts"),
        fontsize=12,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_feature_space_rows(
    runs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    method: str = "pca",
    save_path: SavePath = None,
    show: bool = False,
    random_state: int = 42,
) -> None:
    """
    One row per run; columns = visual / audio / fused (concat) 2-D embedding.

    Args:
        runs: name -> (visual_features, audio_features, labels) as numpy
        method: 'pca' or 'tsne' (t-SNE can be slow on large N)
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    n_rows = len(runs)
    fig, axes = plt.subplots(
        n_rows, 3, figsize=(14, 4 * n_rows), constrained_layout=True
    )

    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    mappable = None
    for r, (name, (vfeat, afeat, y)) in enumerate(runs.items()):
        vfeat = np.asarray(vfeat)
        afeat = np.asarray(afeat)
        y = np.asarray(y).ravel()
        fused = np.concatenate([vfeat, afeat], axis=1)

        def _reducer():
            if method == "pca":
                return PCA(n_components=2, random_state=random_state)
            if method == "tsne":
                return TSNE(
                    n_components=2,
                    random_state=random_state,
                    init="pca",
                    learning_rate="auto",
                )
            raise ValueError(f"Unknown method: {method}")

        panels = [
            ("Visual L2 (mean rate)", vfeat),
            ("Audio L2 (mean rate)", afeat),
            ("Fused concat", fused),
        ]
        for c, (title, X) in enumerate(panels):
            ax = axes[r, c]
            red = _reducer()
            z = red.fit_transform(X)
            sc = ax.scatter(z[:, 0], z[:, 1], c=y, cmap="tab10", alpha=0.55, s=8)
            mappable = sc
            ax.set_title(f"{name}: {title}")
            ax.set_xlabel(f"{method.upper()} 1")
            ax.set_ylabel(f"{method.upper()} 2")
            ax.grid(True, alpha=0.2)

    if mappable is not None:
        fig.colorbar(mappable, ax=axes, shrink=0.72, label="Class")

    fig.suptitle(f"Feature space ({method.upper()})")
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_mi_bars_compare(
    mi_by_run: Dict[str, Dict[str, float]],
    save_path: SavePath = None,
    show: bool = False,
) -> None:
    """Bar chart comparing MI metrics across runs."""
    runs = list(mi_by_run.keys())
    metrics = ["mi_visual_label", "mi_audio_label", "mi_visual_audio", "mi_total"]
    labels_nice = ["V→L", "A→L", "V↔A", "Total"]
    x = np.arange(len(runs))
    width = 0.2
    # Use a portrait layout so the saved figure is vertically longer.
    fig, ax = plt.subplots(figsize=(7, max(8, len(runs) * 2.4)))
    for i, (mkey, nice) in enumerate(zip(metrics, labels_nice)):
        vals = [mi_by_run[r].get(mkey, 0.0) for r in runs]
        ax.bar(x + (i - 1.5) * width, vals, width, label=nice)
    ax.set_xticks(x)
    ax.set_xticklabels(runs, rotation=15, ha="right")
    ax.set_ylabel("MI (nats)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("Mutual information (eval)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_mutual_information(
    mi_results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None
):
    """
    Plot mutual information results across different connection types
    
    Args:
        mi_results: Dictionary mapping connection type to MI values
        save_path: Path to save figure
    """
    connection_types = list(mi_results.keys())
    mi_metrics = ['mi_visual_label', 'mi_audio_label', 'mi_visual_audio', 'mi_total']
    
    # Prepare data for plotting
    data = {metric: [] for metric in mi_metrics}
    for conn_type in connection_types:
        for metric in mi_metrics:
            data[metric].append(mi_results[conn_type].get(metric, 0.0))
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(connection_types))
    width = 0.2
    
    colors = ['blue', 'red', 'green', 'purple']
    for i, metric in enumerate(mi_metrics):
        offset = width * (i - len(mi_metrics) / 2)
        ax.bar(x + offset, data[metric], width, 
               label=metric.replace('_', ' ').title(), 
               alpha=0.8, color=colors[i])
    
    ax.set_xlabel('Connection Type')
    ax.set_ylabel('Mutual Information (nats)')
    ax.set_title('Mutual Information across Connection Types')
    ax.set_xticks(x)
    ax.set_xticklabels(connection_types)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Mutual information plot saved to {save_path}")
    
    plt.show()

