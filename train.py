"""
Training script for multimodal SNN with cross-modal connection types.

Hyperparameters are set in TRAIN_CONFIG (no argparse).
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

from models.simple_multimodal_snn import SimpleMultimodalSNN
from utils.data_loader import get_multimodal_dataloaders
from utils.metrics import (
    MetricsTracker,
    calculate_accuracy,
    calculate_confusion_matrix,
    calculate_spike_efficiency,
    multimodal_mutual_information,
)

# Single default so multimodal, unimodal, and ablation scripts stay comparable.
DEFAULT_TRAINING_EPOCHS = 50

TRAIN_CONFIG = SimpleNamespace(
    dataset="mnist",
    data_root="./data",
    visual_size=784,
    # Librosa mel power → minmax → bilinear resize → flatten (smaller than notebook 200²)
    audio_feature="librosa_mel_notebook",
    audio_size=64 * 64,
    librosa_sr=22050,
    mel_resize_hw=(64, 64),
    use_real_audio=True,
    audio_root="./data/audiomnist/extracted/AudioMNIST-master/data",
    n_mfcc=40,
    audio_norm="cmvn_time",
    shuffle_train=True,
    cache_librosa_mel_to_disk=True,
    librosa_mel_cache_dir=None,
    num_classes=10,
    vision_only=False,
    audio_only=False,
    feature_dim=64,
    connection_strength=0.3,
    use_connection_strength=True,   # False = connection_strength 스케일링 제거 (가중치 학습에 맡김)
    num_timesteps=20,
    input_encoding="direct",  # "direct" | "poisson"
    # For disinhibition: which layer provides SST excitatory input
    sst_input_source="visual_layer1",
    tau_mem=7.3,
    tau_syn=3.8,
    v_thresh=1.0,
    vip_v_thresh=0.5,
    sst_v_thresh=0.5,
    epochs=1,                      # debug용: 1 epoch만
    batch_size=128,
    lr=0.001,
    weight_decay=1e-5,
    num_workers=4,
    cross_modal_types=["disinhibitory"],
    aux_loss_weight=0.3,
    vip_activity_loss_weight=0.05,
    vip_sst_coupling_loss_weight=0.01,
    dis_vip_source="audio_l1",   # "audio_l1" | "audio_l2"
    dis_target="visual_l2",       # "visual_l2" | "visual_l1"
    vip_init_gain=4.0,            # audio_to_vip_exc 초기화 gain
    vip_to_sst_inhib_gain=0.001,  # vip_to_sst_inhib 초기화 gain (기본 0.001, 높일수록 VIP→SST 억제 강화)
    poisson_audio_gain=1.0,       # Poisson 시 오디오 입력 스케일 (1.0=기본, >1이면 발화율 증가)
    poisson_visual_gain=1.0,      # Poisson 시 시각 입력 스케일
    debug_log=True,               # epoch 1 첫 배치에서 timestep별 layer별 spike rate 출력
    save_dir="./results/debug_dis",
    seed=42,
    gpu=0,
)


def _zero_audio_biases(model: SimpleMultimodalSNN) -> None:
    for layer in (
        getattr(model, "audio_layer1", None),
        getattr(model, "audio_layer2", None),
    ):
        if layer is None:
            continue
        if hasattr(layer, "fc") and getattr(layer.fc, "bias", None) is not None:
            layer.fc.bias.data.zero_()


def _zero_visual_biases(model: SimpleMultimodalSNN) -> None:
    for layer in (
        getattr(model, "visual_layer1", None),
        getattr(model, "visual_layer2", None),
    ):
        if layer is None:
            continue
        if hasattr(layer, "fc") and getattr(layer.fc, "bias", None) is not None:
            layer.fc.bias.data.zero_()


def _assert_unimodal_exclusive(vision_only: bool, audio_only: bool) -> None:
    if vision_only and audio_only:
        raise ValueError("vision_only and audio_only cannot both be True")


def _apply_unimodal_inputs(
    visual: torch.Tensor,
    audio: torch.Tensor,
    vision_only: bool,
    audio_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _assert_unimodal_exclusive(vision_only, audio_only)
    if vision_only:
        audio = torch.zeros_like(audio)
    if audio_only:
        visual = torch.zeros_like(visual)
    return visual, audio


def train_epoch(
    model: nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    vision_only: bool = False,
    audio_only: bool = False,
    aux_loss_weight: float = 0.0,
    vip_activity_loss_weight: float = 0.0,
    vip_sst_coupling_loss_weight: float = 0.0,
    debug_log: bool = False,
) -> dict:
    model.train()
    tracker = MetricsTracker()
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for _batch_idx, (visual, audio, labels) in enumerate(progress_bar):
        visual = visual.to(device)
        audio = audio.to(device)
        labels = labels.to(device)
        visual, audio = _apply_unimodal_inputs(visual, audio, vision_only, audio_only)

        # debug_log=True: 첫 epoch 첫 배치에서만 timestep별 layer별 spike rate 출력
        _do_debug = debug_log and epoch == 1 and _batch_idx == 0
        optimizer.zero_grad()
        outputs = model(visual, audio, debug_log=_do_debug)
        logits = outputs["logits"]
        loss = criterion(logits, labels)
        if aux_loss_weight > 0 and "audio_logits" in outputs and not vision_only:
            loss = loss + aux_loss_weight * criterion(outputs["audio_logits"], labels)
        # VIP activity auxiliary loss: prevents audio_to_vip_exc from collapsing to 0.
        if vip_activity_loss_weight > 0 and "vip_mean_rate" in outputs and not vision_only:
            loss = loss - vip_activity_loss_weight * outputs["vip_mean_rate"]
        # Anti-co-activation loss: penalizes VIP and SST firing simultaneously.
        # Gradient on vip_to_sst_inhib: coupling * vip_rate * d(sst_rate)/d(vip_to_sst_inhib) > 0
        # → optimizer makes vip_to_sst_inhib more negative → VIP actively suppresses SST.
        if vip_sst_coupling_loss_weight > 0 and "sst_mean_rate" in outputs and not vision_only:
            loss = loss + vip_sst_coupling_loss_weight * outputs["vip_mean_rate"] * outputs["sst_mean_rate"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if hasattr(model, "clamp_weights"):
            model.clamp_weights()

        predictions = logits.argmax(dim=1)
        accuracy = calculate_accuracy(predictions, labels)
        spike_counts = outputs["spike_counts"]
        efficiency_metrics = calculate_spike_efficiency(
            spike_counts, accuracy, batch_size=visual.size(0)
        )
        tracker.update(
            loss=loss.item(),
            accuracy=accuracy,
            spike_count=spike_counts["total"],
            efficiency=efficiency_metrics["efficiency"],
        )
        _vl1_r = spike_counts.get("visual_l1_per_neuron", 0.0)
        _al1_r = spike_counts.get("audio_l1_per_neuron", 0.0)
        _vl2_r = spike_counts.get("visual_per_neuron", 0.0)
        _al2_r = spike_counts.get("audio_per_neuron", 0.0)
        progress_bar.set_postfix(
            {
                "loss": f"{loss.item():.4f}",
                "acc": f"{accuracy:.4f}",
                "spk/smpl": f"{spike_counts['total'] / visual.size(0):.1f}",
                "vl1/n": f"{_vl1_r:.3f}",
                "al1/n": f"{_al1_r:.3f}",
                "vl2/n": f"{_vl2_r:.3f}",
                "al2/n": f"{_al2_r:.3f}",
            }
        )

    return tracker.get_averages()


def validate(
    model: nn.Module,
    val_loader,
    criterion: nn.Module,
    device: torch.device,
    calculate_mi: bool = False,
    vision_only: bool = False,
    audio_only: bool = False,
) -> dict:
    model.eval()
    tracker = MetricsTracker()
    all_visual_features = []
    all_audio_features = []
    all_labels = []

    with torch.no_grad():
        for visual, audio, labels in tqdm(val_loader, desc="Validation"):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            visual, audio = _apply_unimodal_inputs(visual, audio, vision_only, audio_only)

            outputs = model(visual, audio)
            logits = outputs["logits"]
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            accuracy = calculate_accuracy(predictions, labels)
            spike_counts = outputs["spike_counts"]
            efficiency_metrics = calculate_spike_efficiency(
                spike_counts, accuracy, batch_size=visual.size(0)
            )
            tracker.update(
                loss=loss.item(),
                accuracy=accuracy,
                spike_count=spike_counts["total"],
                efficiency=efficiency_metrics["efficiency"],
            )
            if calculate_mi:
                all_visual_features.append(outputs["visual_features"])
                all_audio_features.append(outputs["audio_features"])
                all_labels.append(labels)

    metrics = tracker.get_averages()
    if calculate_mi and all_visual_features:
        vf = torch.cat(all_visual_features, dim=0)
        af = torch.cat(all_audio_features, dim=0)
        lt = torch.cat(all_labels, dim=0)
        metrics["mi"] = multimodal_mutual_information(vf, af, lt)
    return metrics


def run_inference(
    model: nn.Module,
    data_loader,
    device: torch.device,
    vision_only: bool = False,
    audio_only: bool = False,
    num_classes: int = 10,
) -> dict:
    model.eval()
    all_predictions = []
    all_labels = []
    all_visual_features = []
    all_audio_features = []
    total_spike_count = 0.0

    with torch.no_grad():
        for visual, audio, labels in tqdm(data_loader, desc="Inference"):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            visual, audio = _apply_unimodal_inputs(visual, audio, vision_only, audio_only)
            outputs = model(visual, audio)
            predictions = outputs["logits"].argmax(dim=1)
            all_predictions.append(predictions.cpu())
            all_labels.append(labels.cpu())
            all_visual_features.append(outputs["visual_features"].cpu())
            all_audio_features.append(outputs["audio_features"].cpu())
            total_spike_count += outputs["spike_counts"]["total"]

    predictions = torch.cat(all_predictions, dim=0)
    labels = torch.cat(all_labels, dim=0)
    visual_features = torch.cat(all_visual_features, dim=0)
    audio_features = torch.cat(all_audio_features, dim=0)

    accuracy = calculate_accuracy(predictions, labels)
    avg_spike_count = total_spike_count / len(data_loader.dataset)
    efficiency = calculate_spike_efficiency(
        {"total": avg_spike_count}, accuracy, batch_size=1
    )["efficiency"]
    conf_matrix = calculate_confusion_matrix(
        predictions, labels, num_classes=num_classes
    ).tolist()

    if vision_only or audio_only:
        mi_metrics = None
    else:
        mi = multimodal_mutual_information(
            visual_features, audio_features, labels
        )
        mi_metrics = {k: float(v) for k, v in mi.items()}

    return {
        "accuracy": accuracy,
        "avg_spike_count": avg_spike_count,
        "efficiency": efficiency,
        "mi_metrics": mi_metrics,
        "confusion_matrix": conf_matrix,
    }


def train_model(
    cfg: SimpleNamespace,
    cross_modal_type: str,
    save_dir: Path,
) -> dict:
    audio_only = getattr(cfg, "audio_only", False)
    _assert_unimodal_exclusive(cfg.vision_only, audio_only)

    print(f"\n{'='*60}")
    print(f"Training with cross-modal type: {cross_modal_type}")
    print(f"{'='*60}\n")

    device = torch.device(f"cuda:{cfg.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = get_multimodal_dataloaders(
        dataset=cfg.dataset,
        batch_size=cfg.batch_size,
        visual_size=cfg.visual_size,
        audio_size=cfg.audio_size,
        num_workers=cfg.num_workers,
        data_root=getattr(cfg, "data_root", "./data"),
        use_real_audio=getattr(cfg, "use_real_audio", True),
        audio_root=getattr(
            cfg,
            "audio_root",
            "./data/audiomnist/extracted/AudioMNIST-master/data",
        ),
        audio_feature=getattr(cfg, "audio_feature", "mfcc"),
        n_mfcc=getattr(cfg, "n_mfcc", 40),
        audio_norm=getattr(cfg, "audio_norm", "cmvn_time"),
        shuffle_train=getattr(cfg, "shuffle_train", True),
        librosa_sr=getattr(cfg, "librosa_sr", 22050),
        mel_resize_hw=tuple(getattr(cfg, "mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=getattr(cfg, "cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=getattr(cfg, "librosa_mel_cache_dir", None),
    )

    model = SimpleMultimodalSNN(
        visual_input_size=cfg.visual_size,
        audio_input_size=cfg.audio_size,
        hidden_size=300,
        feature_size=cfg.feature_dim,
        num_classes=cfg.num_classes,
        cross_modal_type=cross_modal_type,
        connection_strength=cfg.connection_strength,
        use_connection_strength=getattr(cfg, "use_connection_strength", True),
        num_timesteps=cfg.num_timesteps,
        sst_input_source=getattr(cfg, "sst_input_source", "visual_layer1"),
        tau_mem=cfg.tau_mem,
        tau_syn=cfg.tau_syn,
        v_thresh=cfg.v_thresh,
        vip_v_thresh=getattr(cfg, "vip_v_thresh", 0.5),
        sst_v_thresh=getattr(cfg, "sst_v_thresh", 0.5),
        visual_l1_v_thresh=getattr(cfg, "visual_l1_v_thresh", None),
        lif_weight_gain=getattr(cfg, "lif_weight_gain", 2.0),
        dis_vip_source=getattr(cfg, "dis_vip_source", "audio_l1"),
        dis_target=getattr(cfg, "dis_target", "visual_l2"),
        input_encoding=getattr(cfg, "input_encoding", "direct"),
        vip_init_gain=getattr(cfg, "vip_init_gain", 4.0),
        vip_to_sst_inhib_gain=getattr(cfg, "vip_to_sst_inhib_gain", 0.001),
        poisson_audio_gain=getattr(cfg, "poisson_audio_gain", 1.0),
        poisson_visual_gain=getattr(cfg, "poisson_visual_gain", 1.0),
    ).to(device)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    if cfg.vision_only:
        _zero_audio_biases(model)
    if audio_only:
        _zero_visual_biases(model)

    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    train_acc_at_best_val = 0.0
    train_history = {
        "loss": [],
        "accuracy": [],
        "spike_count": [],
        "efficiency": [],
    }
    val_history = {
        "loss": [],
        "accuracy": [],
        "spike_count": [],
        "efficiency": [],
    }
    checkpoint_path = save_dir / "checkpoints" / f"{cross_modal_type}_best.pth"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            vision_only=cfg.vision_only,
            audio_only=audio_only,
            aux_loss_weight=getattr(cfg, "aux_loss_weight", 0.3),
            vip_activity_loss_weight=getattr(cfg, "vip_activity_loss_weight", 0.0),
            vip_sst_coupling_loss_weight=getattr(cfg, "vip_sst_coupling_loss_weight", 0.0),
            debug_log=getattr(cfg, "debug_log", False),
        )
        calculate_mi = (epoch % 10 == 0) and (not cfg.vision_only) and (not audio_only)
        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            calculate_mi=calculate_mi,
            vision_only=cfg.vision_only,
            audio_only=audio_only,
        )
        scheduler.step()

        print(f"\nEpoch {epoch}/{cfg.epochs}")
        print(
            f"Train - Loss: {train_metrics['loss']:.4f}, "
            f"Acc: {train_metrics['accuracy']:.4f}, "
            f"Spikes: {train_metrics['spike_count']:.0f}, "
            f"Eff: {train_metrics['efficiency']:.6f}"
        )
        print(
            f"Val   - Loss: {val_metrics['loss']:.4f}, "
            f"Acc: {val_metrics['accuracy']:.4f}, "
            f"Spikes: {val_metrics['spike_count']:.0f}, "
            f"Eff: {val_metrics['efficiency']:.6f}"
        )
        if "mi" in val_metrics:
            mi = val_metrics["mi"]
            print(
                f"MI    - V→L: {mi['mi_visual_label']:.4f}, "
                f"A→L: {mi['mi_audio_label']:.4f}, "
                f"V↔A: {mi['mi_visual_audio']:.4f}"
            )

        for key in train_history:
            train_history[key].append(train_metrics[key])
            val_history[key].append(val_metrics[key])

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            train_acc_at_best_val = train_metrics["accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "val_metrics": val_metrics,
                    "args": vars(cfg),
                },
                checkpoint_path,
            )
            print(f"Saved best model with val_acc: {best_val_acc:.4f}")

    history = {
        "train": train_history,
        "val": val_history,
        "best_val_accuracy": best_val_acc,
        "train_accuracy_at_best_val": train_acc_at_best_val,
        "final_train_accuracy": train_history["accuracy"][-1],
        "final_val_accuracy": val_history["accuracy"][-1],
    }
    history_path = save_dir / "history" / f"{cross_modal_type}_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    inference_results = {}
    if checkpoint_path.exists():
        # ckpt = torch.load(checkpoint_path, map_location=device)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        inference_results = run_inference(
            model,
            val_loader,
            device,
            vision_only=cfg.vision_only,
            audio_only=audio_only,
            num_classes=cfg.num_classes,
        )
        inf_path = save_dir / "inference" / f"{cross_modal_type}_inference.json"
        inf_path.parent.mkdir(parents=True, exist_ok=True)
        with open(inf_path, "w", encoding="utf-8") as f:
            json.dump(inference_results, f, indent=2)
        print(f"Inference results saved to: {inf_path}")
        print(
            f"Inference (validation set, best checkpoint) — "
            f"Acc: {inference_results['accuracy']:.4f}, "
            f"Avg Spikes: {inference_results['avg_spike_count']:.2f}, "
            f"Eff: {inference_results['efficiency']:.6f}\n"
            f"  (train acc at best-val epoch: {train_acc_at_best_val:.4f}; "
            f"best val acc: {best_val_acc:.4f})"
        )
        if inference_results.get("mi_metrics"):
            mi = inference_results["mi_metrics"]
            print(
                f"Inference MI - V→L: {mi['mi_visual_label']:.4f}, "
                f"A→L: {mi['mi_audio_label']:.4f}, "
                f"V↔A: {mi['mi_visual_audio']:.4f}"
            )
    else:
        print(f"No checkpoint at {checkpoint_path}; skipping inference.")

    history["inference"] = inference_results
    print(
        f"\nTraining completed.\n"
        f"  Train set — last epoch accuracy: {train_history['accuracy'][-1]:.4f}\n"
        f"  Validation set — last epoch accuracy: {val_history['accuracy'][-1]:.4f}\n"
        f"  Best validation accuracy: {best_val_acc:.4f} "
        f"(train set accuracy that epoch: {train_acc_at_best_val:.4f})"
    )
    return history


class _Tee:
    """Write to both stdout and a log file simultaneously."""
    def __init__(self, file):
        self._file = file
        self._stdout = sys.stdout
    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)
    def flush(self):
        self._stdout.flush()
        self._file.flush()
    def __getattr__(self, name):
        return getattr(self._stdout, name)


def main():
    cfg = TRAIN_CONFIG
    _assert_unimodal_exclusive(cfg.vision_only, getattr(cfg, "audio_only", False))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    log_dir = Path("./log")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{save_dir.name}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    _orig_stdout = sys.stdout
    sys.stdout = _Tee(log_file)
    print(f"Logging to {log_path}")
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(cfg), f, indent=2)

    all_results = {}
    for cross_modal_type in cfg.cross_modal_types:
        all_results[cross_modal_type] = train_model(cfg, cross_modal_type, save_dir)

    with open(save_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL RESULTS COMPARISON")
    print("=" * 60)
    for conn_type, results in all_results.items():
        print(
            f"{conn_type:15s}: "
            f"best val acc = {results['best_val_accuracy']:.4f}, "
            f"train acc at that epoch = {results['train_accuracy_at_best_val']:.4f} | "
            f"final: train = {results['final_train_accuracy']:.4f}, "
            f"val = {results['final_val_accuracy']:.4f}"
        )
    print("=" * 60)

    sys.stdout = _orig_stdout
    log_file.close()


if __name__ == "__main__":
    main()
