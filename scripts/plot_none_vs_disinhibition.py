"""
Compare `none` vs several disinhibitory runs (e.g. SST: visual_layer1/2, audio_layer1).

Outputs (under output_dir):
  - val_accuracy_vs_epoch.png  ← utils.visualization.plot_val_accuracy_vs_epoch
  - learning_efficiency.png    ← utils.visualization.plot_learning_efficiency_comparison
  - learning_curves_overlay.png  (val loss/spike + train acc)
  - confusion_matrices_*_grid.png
  - feature_space_pca.png, optionally feature_space_tsne.png
  - mutual_information.png
  - eval_summary.json

Edit FIGURE_CONFIG below. No command-line arguments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluate import (  # noqa: E402
    build_eval_data_args,
    evaluate_model,
    load_model,
    load_training_run_config,
)
from utils.data_loader import get_multimodal_dataloaders  # noqa: E402
from utils.visualization import (  # noqa: E402
    plot_confusion_matrices_grid,
    plot_feature_space_rows,
    plot_learning_curves_overlay,
    plot_learning_efficiency_comparison,
    plot_mi_bars_compare,
    plot_val_accuracy_vs_epoch,
)

# disinhibitory label -> results directory (must contain checkpoints/disinhibitory_best.pth
# and history/disinhibitory_history.json)
DISINHIBITORY_RUNS: Dict[str, str] = {
    "dis · visual_layer1": "results/0330_2_sst_visual_l1",
    "dis · audio_layer1": "results/0330_2_sst_audio_l1",
    "dis · visual_layer2": "results/0330_2_sst_visual_l2",
}

FIGURE_CONFIG = SimpleNamespace(
    none_results_dir=str(_ROOT / "results" / "0330_1"),
    disinhibitory_runs=DISINHIBITORY_RUNS,
    output_dir=str(_ROOT / "results" / "figures" / "none_vs_disinhibition_full"),
    gpu=0,
    seed=42,
    feature_max_samples=5000,
    also_tsne=True,
    # Epoch index exclusive upper bound for “early” mean Δ (matches e.g. epochs 2..5)
    efficiency_early_epoch_end=6,
    confusion_grid_ncols=2,
    # History-based plots (require none_history.json / disinhibitory_history.json)
    save_val_accuracy_vs_epoch_plot=True,
    save_learning_efficiency_plot=True,
)


def _resolve(p: Union[str, Path]) -> Path:
    path = Path(p)
    return path if path.is_absolute() else _ROOT / path


def _load_history(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_val_accuracy_and_learning_efficiency_plots(
    val_acc_by_run: Dict[str, List[float]],
    out_dir: Path,
    *,
    efficiency_early_epoch_end: int,
    do_val_plot: bool,
    do_efficiency_plot: bool,
) -> None:
    """
    Wrapper around:
      - plot_val_accuracy_vs_epoch
      - plot_learning_efficiency_comparison
    """
    if not val_acc_by_run:
        print(
            "Skip plot_val_accuracy_vs_epoch / plot_learning_efficiency_comparison: "
            "no val accuracy history loaded."
        )
        return

    if do_val_plot:
        plot_val_accuracy_vs_epoch(
            val_acc_by_run,
            save_path=out_dir / "val_accuracy_vs_epoch.png",
            title="Validation accuracy vs epoch (none vs disinhibitory SST sources)",
        )
        print("Wrote", out_dir / "val_accuracy_vs_epoch.png")
    else:
        print("Skip plot_val_accuracy_vs_epoch (FIGURE_CONFIG.save_val_accuracy_vs_epoch_plot=False)")

    if do_efficiency_plot:
        plot_learning_efficiency_comparison(
            val_acc_by_run,
            save_path=out_dir / "learning_efficiency.png",
            early_epoch_end=int(efficiency_early_epoch_end),
        )
        print("Wrote", out_dir / "learning_efficiency.png")
    else:
        print(
            "Skip plot_learning_efficiency_comparison "
            "(FIGURE_CONFIG.save_learning_efficiency_plot=False)"
        )


def main() -> None:
    cfg = FIGURE_CONFIG
    none_dir = _resolve(cfg.none_results_dir)
    out_dir = _resolve(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dis_paths: Dict[str, Path] = {
        label: _resolve(path_s) for label, path_s in cfg.disinhibitory_runs.items()
    }

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)

    device = torch.device(
        f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu"
    )

    # --- Histories ---
    runs_overlay: Dict[str, Tuple[dict, dict]] = {}
    val_acc_by_run: Dict[str, List[float]] = {}

    none_hist_path = none_dir / "history" / "none_history.json"
    h_none = _load_history(none_hist_path)
    if h_none:
        runs_overlay["none"] = (h_none["train"], h_none["val"])
        val_acc_by_run["none"] = list(h_none["val"]["accuracy"])

    for label, dpath in dis_paths.items():
        h_dis = _load_history(dpath / "history" / "disinhibitory_history.json")
        if h_dis:
            runs_overlay[label] = (h_dis["train"], h_dis["val"])
            val_acc_by_run[label] = list(h_dis["val"]["accuracy"])

    save_val_accuracy_and_learning_efficiency_plots(
        val_acc_by_run,
        out_dir,
        efficiency_early_epoch_end=int(cfg.efficiency_early_epoch_end),
        do_val_plot=bool(getattr(cfg, "save_val_accuracy_vs_epoch_plot", True)),
        do_efficiency_plot=bool(getattr(cfg, "save_learning_efficiency_plot", True)),
    )

    if runs_overlay:
        plot_learning_curves_overlay(
            runs_overlay,
            metrics_val=["accuracy", "loss", "spike_count"],
            metrics_train=["accuracy"],
            save_path=out_dir / "learning_curves_overlay.png",
            title_suffix=f"(none: {none_dir.name} + {len(dis_paths)} dis runs)",
        )
        print("Wrote", out_dir / "learning_curves_overlay.png")
    else:
        print("Skip learning curves: no history JSON found.")

    # --- Eval ---
    raw = load_training_run_config(none_dir, ["none", "disinhibitory"])
    eval_ns = build_eval_data_args(
        raw,
        SimpleNamespace(
            dataset=None,
            batch_size=None,
            visual_size=None,
            audio_size=None,
            num_workers=None,
        ),
    )

    _, test_loader = get_multimodal_dataloaders(
        dataset=eval_ns.dataset,
        batch_size=eval_ns.batch_size,
        visual_size=eval_ns.visual_size,
        audio_size=eval_ns.audio_size,
        num_workers=eval_ns.num_workers,
        data_root=getattr(eval_ns, "data_root", "./data"),
        use_real_audio=getattr(eval_ns, "use_real_audio", True),
        audio_root=getattr(
            eval_ns,
            "audio_root",
            str(_ROOT / "data/audiomnist/extracted/AudioMNIST-master/data"),
        ),
        audio_feature=getattr(eval_ns, "audio_feature", "mfcc"),
        n_mfcc=getattr(eval_ns, "n_mfcc", 40),
        audio_norm=getattr(eval_ns, "audio_norm", "cmvn_time"),
        shuffle_train=False,
        librosa_sr=getattr(eval_ns, "librosa_sr", 22050),
        mel_resize_hw=tuple(getattr(eval_ns, "mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=getattr(eval_ns, "cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=getattr(eval_ns, "librosa_mel_cache_dir", None),
    )

    none_ckpt = none_dir / "checkpoints" / "none_best.pth"
    if not none_ckpt.is_file():
        print("Missing", none_ckpt, "— skip eval figures.")
        return

    print("Evaluating none...")
    model_n, _ = load_model(none_ckpt, device)
    res_n = evaluate_model(
        model_n,
        test_loader,
        device,
        return_outputs=False,
        vision_only=False,
        audio_only=False,
        num_classes=eval_ns.num_classes,
    )

    eval_results: Dict[str, object] = {"none": res_n}
    confusion: Dict[str, np.ndarray] = {"none": np.asarray(res_n["confusion_matrix"])}
    mi_block: Dict[str, dict] = {"none": res_n["mi_metrics"]}
    feature_pack: Dict[str, tuple] = {}

    nmax = min(cfg.feature_max_samples, len(res_n["labels"]))
    rng = np.random.default_rng(cfg.seed)
    idx = rng.choice(len(res_n["labels"]), size=nmax, replace=False)

    def _pack(res):
        return (
            res["visual_features"][idx].numpy(),
            res["audio_features"][idx].numpy(),
            res["labels"][idx].numpy(),
        )

    feature_pack["none"] = _pack(res_n)

    for label, dpath in dis_paths.items():
        ckpt = dpath / "checkpoints" / "disinhibitory_best.pth"
        if not ckpt.is_file():
            print("Missing checkpoint, skip:", ckpt)
            continue
        print("Evaluating", label, "...")
        model_d, _ = load_model(ckpt, device)
        res_d = evaluate_model(
            model_d,
            test_loader,
            device,
            return_outputs=False,
            vision_only=False,
            audio_only=False,
            num_classes=eval_ns.num_classes,
        )
        eval_results[label] = res_d
        confusion[label] = np.asarray(res_d["confusion_matrix"])
        mi_block[label] = res_d["mi_metrics"]
        feature_pack[label] = _pack(res_d)

    plot_confusion_matrices_grid(
        confusion,
        normalize=True,
        ncols=int(cfg.confusion_grid_ncols),
        save_path=out_dir / "confusion_matrices_recall_grid.png",
    )
    print("Wrote", out_dir / "confusion_matrices_recall_grid.png")

    plot_confusion_matrices_grid(
        confusion,
        normalize=False,
        ncols=int(cfg.confusion_grid_ncols),
        save_path=out_dir / "confusion_matrices_counts_grid.png",
    )
    print("Wrote", out_dir / "confusion_matrices_counts_grid.png")

    plot_feature_space_rows(
        feature_pack,
        method="pca",
        save_path=out_dir / "feature_space_pca.png",
        random_state=cfg.seed,
    )
    print("Wrote", out_dir / "feature_space_pca.png")

    if cfg.also_tsne:
        plot_feature_space_rows(
            feature_pack,
            method="tsne",
            save_path=out_dir / "feature_space_tsne.png",
            random_state=cfg.seed,
        )
        print("Wrote", out_dir / "feature_space_tsne.png")

    plot_mi_bars_compare(
        mi_block,
        save_path=out_dir / "mutual_information.png",
    )
    print("Wrote", out_dir / "mutual_information.png")

    summary = {
        "none_dir": str(none_dir),
        "runs": {
            name: {
                "accuracy": float(r["accuracy"]),
                "avg_spike_count": float(r["avg_spike_count"]),
            }
            for name, r in eval_results.items()
        },
    }
    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Wrote", out_dir / "eval_summary.json")
    print("Done.")


if __name__ == "__main__":
    main()
