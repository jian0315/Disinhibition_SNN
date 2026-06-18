"""
Compare a trained multimodal checkpoint under three evaluation settings:
  - multimodal: both visual and audio inputs (as at train time).
  - vision_only: audio input zeroed; audio pathway biases zeroed (no spurious audio spikes).
  - audio_only: visual input zeroed; visual pathway biases zeroed.

Edit EVAL_CONFIG below. No command-line arguments.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluate import load_model, load_training_run_config
from train import _zero_audio_biases, _zero_visual_biases, validate
from utils.data_loader import get_multimodal_dataloaders

EVAL_CONFIG = SimpleNamespace(
    # Directory that contains checkpoints/ and optionally config.json
    results_dir=str(_ROOT / "results" / "0330_1"),
    cross_modal_type="disinhibitory",
    gpu=0,
    seed=42,
)


def main() -> None:
    ec = EVAL_CONFIG
    torch.manual_seed(ec.seed)
    np.random.seed(ec.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(ec.seed)

    results_dir = Path(ec.results_dir)
    ckpt_path = results_dir / "checkpoints" / f"{ec.cross_modal_type}_best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device(f"cuda:{ec.gpu}" if torch.cuda.is_available() else "cpu")
    raw = load_training_run_config(results_dir, [ec.cross_modal_type])

    _, test_loader = get_multimodal_dataloaders(
        dataset=raw.get("dataset", "mnist"),
        batch_size=raw.get("batch_size", 128),
        visual_size=raw.get("visual_size", 784),
        audio_size=raw.get("audio_size", 64 * 64),
        num_workers=raw.get("num_workers", 4),
        data_root=raw.get("data_root", "./data"),
        use_real_audio=raw.get("use_real_audio", True),
        audio_root=raw.get(
            "audio_root",
            str(_ROOT / "data/audiomnist/extracted/AudioMNIST-master/data"),
        ),
        audio_feature=raw.get("audio_feature", "mfcc"),
        n_mfcc=raw.get("n_mfcc", 40),
        audio_norm=raw.get("audio_norm", "minmax_per_sample"),
        shuffle_train=False,
        librosa_sr=raw.get("librosa_sr", 22050),
        mel_resize_hw=tuple(raw.get("mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=raw.get("cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=raw.get("librosa_mel_cache_dir"),
    )

    criterion = nn.CrossEntropyLoss()
    modes = {
        "multimodal": (False, False),
        "vision_only": (True, False),
        "audio_only": (False, True),
    }

    print(f"Checkpoint: {ckpt_path}")
    print(f"Split: train=False loader (same as train.py val / evaluate.py test)\n")

    results_out: dict = {"checkpoint": str(ckpt_path), "modes": {}}
    for name, (vision_only, audio_only) in modes.items():
        model, _ = load_model(ckpt_path, device)
        if vision_only:
            _zero_audio_biases(model)
        if audio_only:
            _zero_visual_biases(model)
        metrics = validate(
            model,
            test_loader,
            criterion,
            device,
            calculate_mi=False,
            vision_only=vision_only,
            audio_only=audio_only,
        )
        results_out["modes"][name] = {
            "loss": float(metrics["loss"]),
            "accuracy": float(metrics["accuracy"]),
            "spike_count": float(metrics["spike_count"]),
            "efficiency": float(metrics["efficiency"]),
        }
        print(
            f"{name:14s}  loss={results_out['modes'][name]['loss']:.4f}  "
            f"acc={results_out['modes'][name]['accuracy']:.4f}  "
            f"spikes={results_out['modes'][name]['spike_count']:.0f}"
        )

    out_path = results_dir / "unimodal_mode_eval.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
