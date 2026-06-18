"""
Train dedicated unimodal SNNs (vision-only or audio-only).

Backbone matches one branch of SimpleMultimodalSNN:
  input → LIF(300) → LIF(feature_dim) → LIF(num_classes)

Audio defaults match train.py (librosa_mel_notebook, mel 64×64 → audio_size 4096).

Hyperparameters: edit UNIMODAL_TRAIN_CONFIG below (no argparse).

Test-set evaluation (same data pipeline as here): scripts/evaluate_unimodal.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train import DEFAULT_TRAINING_EPOCHS
from models.simple_unimodal_snn import SimpleUnimodalSNN
from utils.data_loader import get_multimodal_dataloaders
from utils.metrics import (
    MetricsTracker,
    calculate_accuracy,
    calculate_confusion_matrix,
    calculate_spike_efficiency,
)

UNIMODAL_TRAIN_CONFIG = SimpleNamespace(
    modalities=("visual", "audio"), #("visual", "audio"),
    dataset="mnist",
    data_root=str(_ROOT / "data"),
    visual_size=784,
    audio_feature="librosa_mel_notebook",
    audio_size=64 * 64,
    librosa_sr=22050,
    mel_resize_hw=(64, 64),
    use_real_audio=True,
    audio_root=str(_ROOT / "data/audiomnist/extracted/AudioMNIST-master/data"),
    n_mfcc=40,
    audio_norm="cmvn_time",
    shuffle_train=True,
    cache_librosa_mel_to_disk=True,
    librosa_mel_cache_dir=None,
    num_classes=10,
    feature_dim=64,
    num_timesteps=20,
    tau_mem=7.3,
    tau_syn=3.8,
    v_thresh=1.0,
    epochs=DEFAULT_TRAINING_EPOCHS,
    batch_size=128,
    lr=0.001,
    weight_decay=1e-5,
    num_workers=4,
    save_dir=str(_ROOT / "results" / "0330_1" / "unimodal"),
    seed=42,
    gpu=1,
)


def _input_batch(
    modality: str, visual: torch.Tensor, audio: torch.Tensor
) -> torch.Tensor:
    if modality == "visual":
        return visual
    if modality == "audio":
        return audio
    raise ValueError(f"Unknown modality {modality!r}")


def train_epoch_unimodal(
    model: SimpleUnimodalSNN,
    train_loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    modality: str,
) -> dict:
    model.train()
    tracker = MetricsTracker()
    for visual, audio, labels in tqdm(train_loader, desc=f"Train ep {epoch}"):
        visual = visual.to(device)
        audio = audio.to(device)
        labels = labels.to(device)
        x = _input_batch(modality, visual, audio)

        optimizer.zero_grad()
        outputs = model(x)
        logits = outputs["logits"]
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if hasattr(model, "clamp_weights"):
            model.clamp_weights()

        pred = logits.argmax(dim=1)
        acc = calculate_accuracy(pred, labels)
        sc = outputs["spike_counts"]
        eff = calculate_spike_efficiency(sc, acc, batch_size=x.size(0))
        tracker.update(
            loss=loss.item(),
            accuracy=acc,
            spike_count=sc["total"],
            efficiency=eff["efficiency"],
        )
    return tracker.get_averages()


def validate_unimodal(
    model: SimpleUnimodalSNN,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    modality: str,
) -> dict:
    model.eval()
    tracker = MetricsTracker()
    with torch.no_grad():
        for visual, audio, labels in tqdm(val_loader, desc="Validation"):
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
            eff = calculate_spike_efficiency(sc, acc, batch_size=x.size(0))
            tracker.update(
                loss=loss.item(),
                accuracy=acc,
                spike_count=sc["total"],
                efficiency=eff["efficiency"],
            )
    return tracker.get_averages()


def run_inference_unimodal(
    model: SimpleUnimodalSNN,
    data_loader,
    device: torch.device,
    modality: str,
    num_classes: int,
) -> dict:
    model.eval()
    all_pred = []
    all_labels = []
    total_spikes = 0.0
    with torch.no_grad():
        for visual, audio, labels in tqdm(data_loader, desc="Inference"):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            x = _input_batch(modality, visual, audio)
            outputs = model(x)
            pred = outputs["logits"].argmax(dim=1)
            all_pred.append(pred.cpu())
            all_labels.append(labels.cpu())
            total_spikes += outputs["spike_counts"]["total"]

    predictions = torch.cat(all_pred, dim=0)
    labels_t = torch.cat(all_labels, dim=0)
    acc = calculate_accuracy(predictions, labels_t)
    avg_spike = total_spikes / len(data_loader.dataset)
    eff = calculate_spike_efficiency(
        {"total": avg_spike}, acc, batch_size=1
    )["efficiency"]
    cm = calculate_confusion_matrix(
        predictions, labels_t, num_classes=num_classes
    ).tolist()
    return {
        "accuracy": acc,
        "avg_spike_count": avg_spike,
        "efficiency": eff,
        "confusion_matrix": cm,
    }


def train_one_modality(cfg: SimpleNamespace, modality: str, save_dir: Path) -> dict:
    print(f"\n{'=' * 60}\nUnimodal SNN  modality={modality}\n{'=' * 60}\n")
    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = get_multimodal_dataloaders(
        dataset=cfg.dataset,
        batch_size=cfg.batch_size,
        visual_size=cfg.visual_size,
        audio_size=cfg.audio_size,
        num_workers=cfg.num_workers,
        data_root=getattr(cfg, "data_root", str(_ROOT / "data")),
        use_real_audio=getattr(cfg, "use_real_audio", True),
        audio_root=getattr(
            cfg,
            "audio_root",
            str(_ROOT / "data/audiomnist/extracted/AudioMNIST-master/data"),
        ),
        audio_feature=getattr(cfg, "audio_feature", "librosa_mel_notebook"),
        n_mfcc=getattr(cfg, "n_mfcc", 40),
        audio_norm=getattr(cfg, "audio_norm", "cmvn_time"),
        shuffle_train=getattr(cfg, "shuffle_train", True),
        librosa_sr=getattr(cfg, "librosa_sr", 22050),
        mel_resize_hw=tuple(getattr(cfg, "mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=getattr(cfg, "cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=getattr(cfg, "librosa_mel_cache_dir", None),
    )

    input_size = cfg.visual_size if modality == "visual" else cfg.audio_size
    model = SimpleUnimodalSNN(
        modality=modality,
        input_size=input_size,
        hidden_size=300,
        feature_size=cfg.feature_dim,
        num_classes=cfg.num_classes,
        num_timesteps=cfg.num_timesteps,
        tau_mem=cfg.tau_mem,
        tau_syn=cfg.tau_syn,
        v_thresh=cfg.v_thresh,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params} (backbone matches one multimodal branch + readout)")

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss()

    best_val = -1.0
    train_at_best = 0.0
    train_hist = {k: [] for k in ("loss", "accuracy", "spike_count", "efficiency")}
    val_hist = {k: [] for k in ("loss", "accuracy", "spike_count", "efficiency")}

    ckpt_path = save_dir / "checkpoints" / f"{modality}_unimodal_best.pth"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    run_args = {
        **vars(cfg),
        "modality": modality,
        "input_size": input_size,
        "model": "SimpleUnimodalSNN",
    }

    for epoch in range(1, cfg.epochs + 1):
        tr = train_epoch_unimodal(
            model, train_loader, optimizer, criterion, device, epoch, modality
        )
        va = validate_unimodal(model, val_loader, criterion, device, modality)
        scheduler.step()

        print(f"\nEpoch {epoch}/{cfg.epochs}")
        print(
            f"Train - Loss: {tr['loss']:.4f} Acc: {tr['accuracy']:.4f} "
            f"Spikes: {tr['spike_count']:.0f} Eff: {tr['efficiency']:.6f}"
        )
        print(
            f"Val   - Loss: {va['loss']:.4f} Acc: {va['accuracy']:.4f} "
            f"Spikes: {va['spike_count']:.0f} Eff: {va['efficiency']:.6f}"
        )

        for k in train_hist:
            train_hist[k].append(tr[k])
            val_hist[k].append(va[k])

        if va["accuracy"] > best_val:
            best_val = va["accuracy"]
            train_at_best = tr["accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val,
                    "val_metrics": va,
                    "args": run_args,
                },
                ckpt_path,
            )
            print(f"Saved best (val acc={best_val:.4f})")

    history = {
        "train": train_hist,
        "val": val_hist,
        "best_val_accuracy": best_val,
        "train_accuracy_at_best_val": train_at_best,
        "final_train_accuracy": train_hist["accuracy"][-1],
        "final_val_accuracy": val_hist["accuracy"][-1],
        "modality": modality,
    }
    hist_path = save_dir / "history" / f"{modality}_unimodal_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    inference_results: dict = {}
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        inference_results = run_inference_unimodal(
            model, val_loader, device, modality, cfg.num_classes
        )
        inf_path = save_dir / "inference" / f"{modality}_unimodal_inference.json"
        inf_path.parent.mkdir(parents=True, exist_ok=True)
        inf_payload = {
            "accuracy": float(inference_results["accuracy"]),
            "avg_spike_count": float(inference_results["avg_spike_count"]),
            "efficiency": float(inference_results["efficiency"]),
            "confusion_matrix": inference_results["confusion_matrix"],
        }
        with open(inf_path, "w", encoding="utf-8") as f:
            json.dump(inf_payload, f, indent=2)
        print(
            f"Inference (val split) Acc: {inference_results['accuracy']:.4f} "
            f"saved {inf_path}"
        )

    history["inference"] = inference_results
    print(
        f"\nDone modality={modality}: best val acc={best_val:.4f} "
        f"(train at that epoch={train_at_best:.4f})\n"
    )
    return history


def main() -> None:
    cfg = UNIMODAL_TRAIN_CONFIG
    modal_seq = cfg.modalities
    if isinstance(modal_seq, str):
        modal_seq = (modal_seq,)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)

    base = Path(cfg.save_dir)
    base.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for modality in modal_seq:
        sub = base / modality
        sub.mkdir(parents=True, exist_ok=True)
        with open(sub / "config.json", "w", encoding="utf-8") as f:
            json.dump({**vars(cfg), "modality": modality}, f, indent=2)
        all_results[modality] = train_one_modality(cfg, modality, sub)

    summary_path = base / "unimodal_all_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                m: {
                    "best_val_accuracy": r["best_val_accuracy"],
                    "train_accuracy_at_best_val": r["train_accuracy_at_best_val"],
                    "final_train_accuracy": r["final_train_accuracy"],
                    "final_val_accuracy": r["final_val_accuracy"],
                }
                for m, r in all_results.items()
            },
            f,
            indent=2,
        )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
