"""
Optuna tuner for LIF parameters (tau_mem, tau_syn).

- No argparse: edit TUNE_CONFIG below.
- Objective: minimize validation loss (default) or minimize (1 - val accuracy).
- Optional: enforce tau_syn < tau_mem (faster synaptic filter than membrane; see LIFNeuron).
- If a study with the same name already exists in the sqlite DB, you are
  prompted whether to delete it (recommended after changing objective/direction).
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("TQDM_DISABLE", "1")

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import optuna
import torch
import torch.nn as nn
import torch.optim as optim

from models.simple_multimodal_snn import SimpleMultimodalSNN
from utils.data_loader import get_multimodal_dataloaders
from train import TRAIN_CONFIG, train_epoch, validate

TUNE_CONFIG = SimpleNamespace(
    n_trials=30,
    n_jobs=4,
    seed=42,
    epochs_per_trial=5,
    # "loss" -> minimize val loss; "accuracy" -> minimize (1 - val accuracy)
    objective_mode="loss",
    tau_mem_min=5.0,
    tau_mem_max=50.0,
    tau_syn_min=1.0,
    tau_syn_max=30.0,
    # True: sample tau_syn in [tau_syn_min, min(tau_syn_max, tau_mem - eps)] (needs tau_mem_max > tau_syn_min)
    enforce_syn_faster_than_mem=True,
    vision_only=True,
    save_dir=str(_ROOT / "results" / "optuna_tau"),
    study_name="tau_mem_tau_syn",
)


def _pick_device(trial_number: int) -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    n_gpus = torch.cuda.device_count()
    gpu_id = trial_number % max(1, n_gpus)
    return torch.device(f"cuda:{gpu_id}")


def _zero_audio_biases(model: SimpleMultimodalSNN) -> None:
    for layer in (
        getattr(model, "audio_layer1", None),
        getattr(model, "audio_layer2", None),
    ):
        if layer is None:
            continue
        if hasattr(layer, "fc") and getattr(layer.fc, "bias", None) is not None:
            layer.fc.bias.data.zero_()


def _build_model(
    cfg: SimpleNamespace,
    cross_modal_type: str,
    device: torch.device,
    tau_mem: float,
    tau_syn: float,
) -> SimpleMultimodalSNN:
    model = SimpleMultimodalSNN(
        visual_input_size=cfg.visual_size,
        audio_input_size=cfg.audio_size,
        hidden_size=300,
        feature_size=cfg.feature_dim,
        num_classes=cfg.num_classes,
        cross_modal_type=cross_modal_type,
        connection_strength=cfg.connection_strength,
        num_timesteps=cfg.num_timesteps,
        sst_input_source=getattr(cfg, "sst_input_source", "visual_layer1"),
        tau_mem=float(tau_mem),
        tau_syn=float(tau_syn),
        v_thresh=cfg.v_thresh,
    ).to(device)
    if cfg.vision_only:
        _zero_audio_biases(model)
    return model


def _suggest_tau_mem_tau_syn(trial: optuna.Trial) -> tuple[float, float]:
    mem_min = float(TUNE_CONFIG.tau_mem_min)
    mem_max = float(TUNE_CONFIG.tau_mem_max)
    syn_min = float(TUNE_CONFIG.tau_syn_min)
    syn_max = float(TUNE_CONFIG.tau_syn_max)
    eps = 1e-3

    if getattr(TUNE_CONFIG, "enforce_syn_faster_than_mem", True):
        # Synaptic current decays faster than typical membrane leak => tau_syn < tau_mem (see LIFNeuron)
        mem_low = max(mem_min, syn_min + eps)
        if mem_low >= mem_max:
            raise ValueError(
                "enforce_syn_faster_than_mem=True requires tau_mem_max > tau_syn_min "
                f"(got tau_mem=[{mem_min}, {mem_max}], tau_syn_min={syn_min})"
            )
        tau_mem = trial.suggest_float("tau_mem", mem_low, mem_max, log=True)
        syn_high = min(syn_max, tau_mem - eps)
        syn_low = syn_min
        if syn_high <= syn_low:
            syn_high = min(syn_max, max(tau_mem * 0.99, syn_low * (1.0 + 1e-6)))
        tau_syn = trial.suggest_float("tau_syn", syn_low, syn_high, log=True)
    else:
        tau_mem = trial.suggest_float("tau_mem", mem_min, mem_max, log=True)
        tau_syn = trial.suggest_float("tau_syn", syn_min, syn_max, log=True)

    return float(tau_mem), float(tau_syn)


def objective(trial: optuna.Trial) -> float:
    tau_mem, tau_syn = _suggest_tau_mem_tau_syn(trial)

    device = _pick_device(trial.number)
    trial_seed = int(TUNE_CONFIG.seed + trial.number)
    torch.manual_seed(trial_seed)
    np.random.seed(trial_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(trial_seed)

    cfg = copy.deepcopy(TRAIN_CONFIG)
    cfg.vision_only = TUNE_CONFIG.vision_only
    cfg.tau_mem = float(tau_mem)
    cfg.tau_syn = float(tau_syn)
    cfg.epochs = int(TUNE_CONFIG.epochs_per_trial)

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

    model = _build_model(cfg, "none", device, tau_mem, tau_syn)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_value = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        _ = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            vision_only=cfg.vision_only,
        )
        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
            calculate_mi=False,
            vision_only=cfg.vision_only,
        )
        if TUNE_CONFIG.objective_mode == "loss":
            value = float(val_metrics["loss"])
        elif TUNE_CONFIG.objective_mode == "accuracy":
            value = 1.0 - float(val_metrics["accuracy"])
        else:
            raise ValueError(f"Unknown objective_mode: {TUNE_CONFIG.objective_mode}")

        trial.report(value, step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

        best_value = min(best_value, value)
        scheduler.step()

    return best_value


def _maybe_clear_existing_study(storage: str, study_name: str, db_path: str) -> None:
    names = optuna.study.get_all_study_names(storage=storage)
    if study_name not in names:
        return

    msg = (
        f"Study '{study_name}' already exists in this storage.\n"
        f"Delete it and start fresh? (recommended if you changed objective or direction) [y/N]: "
    )
    ans = input(msg).strip().lower()
    if ans in ("y", "yes"):
        optuna.delete_study(study_name=study_name, storage=storage)
        print(f"Deleted study '{study_name}'.")
        return

    print(
        f"Exiting without running: study '{study_name}' still exists.\n"
        f"Either answer 'y' next time, set TUNE_CONFIG.study_name to a new name, "
        f"or delete the sqlite file manually:\n  {db_path}"
    )
    sys.exit(1)


def main() -> None:
    Path(TUNE_CONFIG.save_dir).mkdir(parents=True, exist_ok=True)
    storage_path = str(Path(TUNE_CONFIG.save_dir) / "tau_optuna.db")
    storage = f"sqlite:///{storage_path}"

    _maybe_clear_existing_study(storage, TUNE_CONFIG.study_name, storage_path)

    sampler = optuna.samplers.TPESampler(seed=TUNE_CONFIG.seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=2)

    study = optuna.create_study(
        direction="minimize",
        study_name=TUNE_CONFIG.study_name,
        storage=storage,
        load_if_exists=False,
        sampler=sampler,
        pruner=pruner,
    )

    study.optimize(
        objective,
        n_trials=int(TUNE_CONFIG.n_trials),
        n_jobs=int(TUNE_CONFIG.n_jobs),
    )

    best = study.best_trial
    best_result = {
        "best_value": best.value,
        "best_params": best.params,
        "n_trials": len(study.trials),
        "study_name": study.study_name,
        "objective_mode": TUNE_CONFIG.objective_mode,
        "direction": "minimize",
    }

    out_path = str(Path(TUNE_CONFIG.save_dir) / "best_tau.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(best_result, f, indent=2)

    print(f"\nBest trial value: {best.value}")
    print(f"Best params: {best.params}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
