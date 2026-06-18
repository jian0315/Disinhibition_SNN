"""None baseline (no cross-modal connections) — poisson encoding."""
import json, sys
from copy import copy
from pathlib import Path
import numpy as np
import torch
from train import TRAIN_CONFIG as _B, train_model, _Tee, _assert_unimodal_exclusive

TRAIN_CONFIG = copy(_B)
TRAIN_CONFIG.cross_modal_types = ["none"]
TRAIN_CONFIG.save_dir          = "./results/poisson_none"
TRAIN_CONFIG.gpu               = 1

def main():
    cfg = TRAIN_CONFIG
    _assert_unimodal_exclusive(cfg.vision_only, getattr(cfg, "audio_only", False))
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(cfg.seed)
    save_dir = Path(cfg.save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    Path("./log").mkdir(exist_ok=True)
    log_path = Path("./log") / f"{save_dir.name}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    _orig = sys.stdout; sys.stdout = _Tee(log_file)
    print(f"Logging to {log_path}")
    with open(save_dir / "config.json", "w") as f: json.dump(vars(cfg), f, indent=2)
    all_results = {}
    for cmt in cfg.cross_modal_types:
        all_results[cmt] = train_model(cfg, cmt, save_dir)
    with open(save_dir / "all_results.json", "w") as f: json.dump(all_results, f, indent=2)
    sys.stdout = _orig; log_file.close()

if __name__ == "__main__": main()
