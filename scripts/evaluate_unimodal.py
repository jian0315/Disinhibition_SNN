"""
Evaluate SimpleUnimodalSNN on the test split with the same data pipeline as train_unimodal.

Merges run_dir/config.json with checkpoint args (checkpoint wins). Uses evaluate.build_eval_data_args
defaults for any missing librosa fields (aligned with train.py / evaluate.py).

Edit EVAL_UNIMODAL_CONFIG below (no argparse). Run from repo root:
  python scripts/evaluate_unimodal.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluate import _load_checkpoint_dict, build_eval_data_args
from models.simple_unimodal_snn import SimpleUnimodalSNN
from utils.data_loader import get_multimodal_dataloaders
from utils.metrics import (
    calculate_accuracy,
    calculate_confusion_matrix,
    calculate_spike_efficiency,
)

EVAL_UNIMODAL_CONFIG = SimpleNamespace(
    # e.g. results/unimodal/audio — contains config.json and checkpoints/*_unimodal_best.pth
    run_dir=str(_ROOT / "results" / "unimodal" / "audio"),
    gpu=0,
    seed=42,
)


def _find_unimodal_checkpoint(run_dir: Path) -> Tuple[Path, str]:
    ckpt_dir = run_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"No checkpoints directory: {ckpt_dir}")
    candidates = sorted(ckpt_dir.glob("*_unimodal_best.pth"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one *_unimodal_best.pth under {ckpt_dir}, found {len(candidates)}"
        )
    p = candidates[0]
    stem = p.stem
    suf = "_unimodal_best"
    if not stem.endswith(suf):
        raise ValueError(f"Unexpected checkpoint stem: {stem}")
    modality = stem[: -len(suf)]
    if modality not in ("visual", "audio"):
        raise ValueError(f"Expected modality visual|audio from stem, got {modality!r}")
    return p, modality


def _merge_config_and_ckpt_args(run_dir: Path, ckpt: dict) -> dict:
    raw: dict = {}
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file():
        with open(cfg_path, encoding="utf-8") as f:
            raw = json.load(f)
    args = ckpt.get("args") or {}
    return {**raw, **args}


def _input_batch(modality: str, visual: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
    if modality == "visual":
        return visual
    if modality == "audio":
        return audio
    raise ValueError(f"Unknown modality {modality!r}")


def main() -> None:
    c = EVAL_UNIMODAL_CONFIG
    run_dir = Path(c.run_dir)
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(c.seed)

    ckpt_path, modality = _find_unimodal_checkpoint(run_dir)
    device = torch.device(f"cuda:{c.gpu}" if torch.cuda.is_available() else "cpu")
    ckpt = _load_checkpoint_dict(ckpt_path)

    raw = _merge_config_and_ckpt_args(run_dir, ckpt)
    if raw.get("modality") not in (None, modality):
        print(
            f"Warning: folder checkpoint modality={modality} vs config modality={raw.get('modality')}"
        )

    cli = SimpleNamespace(
        dataset=None,
        batch_size=None,
        visual_size=None,
        audio_size=None,
        num_workers=None,
    )
    eval_data = build_eval_data_args(raw, cli)
    print(
        f"Test loader: dataset={eval_data.dataset}, batch_size={eval_data.batch_size}, "
        f"visual_size={eval_data.visual_size}, audio_size={eval_data.audio_size}, "
        f"audio_feature={eval_data.audio_feature}, mel_resize_hw={eval_data.mel_resize_hw}, "
        f"librosa_sr={eval_data.librosa_sr}"
    )

    _, test_loader = get_multimodal_dataloaders(
        dataset=eval_data.dataset,
        batch_size=eval_data.batch_size,
        visual_size=eval_data.visual_size,
        audio_size=eval_data.audio_size,
        num_workers=eval_data.num_workers,
        data_root=getattr(eval_data, "data_root", "./data"),
        use_real_audio=getattr(eval_data, "use_real_audio", True),
        audio_root=getattr(
            eval_data,
            "audio_root",
            str(_ROOT / "data/audiomnist/extracted/AudioMNIST-master/data"),
        ),
        audio_feature=eval_data.audio_feature,
        n_mfcc=eval_data.n_mfcc,
        audio_norm=eval_data.audio_norm,
        shuffle_train=False,
        librosa_sr=eval_data.librosa_sr,
        mel_resize_hw=tuple(eval_data.mel_resize_hw),
        cache_librosa_mel_to_disk=getattr(eval_data, "cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=getattr(eval_data, "librosa_mel_cache_dir", None),
    )

    a = ckpt["args"]
    model = SimpleUnimodalSNN(
        modality=str(a.get("modality", modality)),
        input_size=int(a.get("input_size", eval_data.visual_size if modality == "visual" else eval_data.audio_size)),
        hidden_size=300,
        feature_size=int(a.get("feature_dim", 64)),
        num_classes=int(a.get("num_classes", 10)),
        num_timesteps=int(a.get("num_timesteps", 20)),
        tau_mem=float(a.get("tau_mem", 7.3)),
        tau_syn=float(a.get("tau_syn", 3.8)),
        v_thresh=float(a.get("v_thresh", 1.0)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()
    tracker = {"loss": 0.0, "n": 0, "accuracy": 0.0, "spike_count": 0.0, "efficiency": 0.0}
    all_pred = []
    all_labels = []

    with torch.no_grad():
        for visual, audio, labels in tqdm(test_loader, desc="Test"):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            x = _input_batch(modality, visual, audio)
            outputs = model(x)
            logits = outputs["logits"]
            loss = criterion(logits, labels)
            pred = logits.argmax(dim=1)
            acc = calculate_accuracy(pred, labels)
            sc = outputs["spike_counts"]
            eff = calculate_spike_efficiency(sc, acc, batch_size=x.size(0))["efficiency"]
            bs = x.size(0)
            tracker["loss"] += loss.item() * bs
            tracker["accuracy"] += acc * bs
            tracker["spike_count"] += sc["total"]
            tracker["efficiency"] += eff * bs
            tracker["n"] += bs
            all_pred.append(pred.cpu())
            all_labels.append(labels.cpu())

    n = tracker["n"]
    loss_m = tracker["loss"] / n
    acc_m = tracker["accuracy"] / n
    spike_m = tracker["spike_count"] / len(test_loader)
    eff_m = tracker["efficiency"] / n

    predictions = torch.cat(all_pred, dim=0)
    labels_t = torch.cat(all_labels, dim=0)
    cm = calculate_confusion_matrix(
        predictions, labels_t, num_classes=eval_data.num_classes
    )

    out = {
        "checkpoint": str(ckpt_path),
        "modality": modality,
        "test_loss": float(loss_m),
        "test_accuracy": float(acc_m),
        "avg_spike_count": float(spike_m),
        "efficiency": float(eff_m),
        "confusion_matrix": cm.tolist(),
    }
    out_path = run_dir / "unimodal_test_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(
        f"\n{modality} unimodal — test acc={acc_m:.4f} loss={loss_m:.4f} "
        f"avg_spikes={spike_m:.2f} eff={eff_m:.6f}\nSaved {out_path}"
    )


if __name__ == "__main__":
    main()
