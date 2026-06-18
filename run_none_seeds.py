"""
Run train_none.py across multiple seeds in parallel, distributed across GPUs.
Usage: python run_none_seeds.py
"""

import copy
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

SEEDS = [42, 429, 4299, 4200, 4211]
GPUS  = [0,   1,    2,    0,    1]   # round-robin across GPU 0,1,2
NUM_TIMESTEPS = 40


def run_one(idx: int, seed: int, gpu: int) -> None:
    from train_none import TRAIN_CONFIG, train_model, _Tee

    cfg = copy.copy(TRAIN_CONFIG)
    cfg.num_timesteps = NUM_TIMESTEPS
    cfg.seed = seed
    cfg.gpu = gpu
    cfg.save_dir = f"./results/0508_none_v12_{idx}"

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    save_dir = Path(cfg.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    Path("./log").mkdir(exist_ok=True)
    log_path = Path("./log") / f"{save_dir.name}.log"
    log_file = open(log_path, "w", encoding="utf-8")
    _orig_stdout = sys.stdout
    sys.stdout = _Tee(log_file)

    print(f"=== idx={idx} seed={seed} gpu={gpu} num_timesteps={NUM_TIMESTEPS} ===")
    print(f"Logging to {log_path}")

    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(cfg), f, indent=2)

    all_results = {}
    for cross_modal_type in cfg.cross_modal_types:
        all_results[cross_modal_type] = train_model(cfg, cross_modal_type, save_dir)

    with open(save_dir / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    sys.stdout = _orig_stdout
    log_file.close()
    print(f"Done: seed={seed} GPU={gpu} → {cfg.save_dir}")


if __name__ == "__main__":
    mp.set_start_method("spawn")
    processes = []
    for idx, (seed, gpu) in enumerate(zip(SEEDS, GPUS), start=1):
        p = mp.Process(target=run_one, args=(idx, seed, gpu))
        p.start()
        processes.append(p)
        print(f"Started: idx={idx} seed={seed} GPU={gpu} PID={p.pid}")

    for p in processes:
        p.join()

    print("All seeds done.")
