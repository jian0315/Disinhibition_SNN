# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project comparing cross-modal connection strategies in Spiking Neural Networks (SNNs) for multimodal digit classification (MNIST visual + AudioMNIST audio). The core experiment tests whether a biologically-inspired **disinhibitory circuit** (audio→VIP interneuron→suppresses SST interneuron→disinhibits visual pathway) outperforms simple excitatory cross-modal connections or no connections at all.

## Commands

### Setup
```bash
pip install -r requirements.txt
```

### Training
```bash
# Train with disinhibitory cross-modal connections (train.py default: cross_modal_types=["disinhibitory"])
python train.py

# Train baseline with no cross-modal connections (train_none.py default: cross_modal_types=["none"])
python train_none.py

# Run multiple seeds in parallel across GPUs
python run_none_seeds.py
```

Both `train.py` and `train_none.py` use a hardcoded `TRAIN_CONFIG` `SimpleNamespace` at the top — there is no argparse. Edit the config directly to change hyperparameters. `cross_modal_types` is a list; a single run can train multiple connection types sequentially. Training stdout is tee'd to `./log/<save_dir_name>.log`.

To run a new experiment variant, copy `train.py` and edit the config — do not add new top-level train scripts.

### Evaluation
```bash
# evaluate.py uses argparse; --results_dir is required
python evaluate.py --results_dir results/<experiment> [--cross_modal_types none excitatory disinhibitory]
```

Reads `config.json` from the results dir (falls back to checkpoint `args`), runs inference on the test set, and generates visualizations in `results/<experiment>/visualizations/`.

### Hyperparameter Tuning
```bash
# Edit TUNE_CONFIG at the top of the script, then run
python scripts/optuna_tune_tau.py
```

### Other Scripts
```bash
python scripts/download_audiomnist.py      # Download AudioMNIST dataset
python scripts/train_unimodal.py           # Train unimodal baselines
python scripts/evaluate_unimodal.py        # Evaluate unimodal models
python scripts/compare_multimodal_unimodal.py
python scripts/plot_none_vs_disinhibition.py
```

## Architecture

### Model Stack (`models/`)

**`simple_multimodal_snn.py`** — top-level model `SimpleMultimodalSNN`:
- Visual pathway: 784 → LIFLayer(300) → LIFLayer(64)
- Audio pathway: mel(64×64 flattened = 4096) → LIFLayer(300) → LIFLayer(64)
- Fusion: ADD element-wise sum of 64-dim features from each pathway
- Readout: LIFLayer(10) — class logits are accumulated spike counts over timesteps
- Auxiliary audio readout: `LIFLayer(64→10)` on `audio_layer2` output only, used during training via `aux_loss_weight` to force gradient flow to the audio pathway
- Simulates `n_timesteps` (default 20) steps; direct current input fed identically at every timestep (no Poisson encoding)
- `cross_modal_type` controls which module from `biological_cross_modal.py` is injected
- After each optimizer step, `model.clamp_weights()` enforces sign constraints on excitatory (≥0) and inhibitory (≤0) weights

**Forward output dict keys:** `logits`, `audio_logits`, `visual_features`, `audio_features`, `spike_counts` (`visual`/`audio`/`readout`/`total`); optionally `visual_spike_trains`, `audio_spike_trains`, `readout_spike_trains` when `return_spike_trains=True`.

**`biological_cross_modal.py`** — the research-critical module:
- `AudioToVisualDisinhibitoryCrossModal`: Three-population circuit. Audio_layer1 → VIP interneuron (excitatory) → inhibits SST interneuron. SST is also driven by `sst_input_source` (excitatory). SST → inhibits visual_layer2. Optional direct audio_layer1 → visual_layer2 excitatory synapse (`use_direct_excitation=True` default). All inhibitory weights are clamped negative; excitatory weights clamped positive.
- `AudioToVisualExcitatoryCrossModal`: Simple direct audio_layer1→visual_layer2 positive-weight projection for comparison.
- Cross-modal current is injected into `visual_layer2` via `extra_current` parameter of `LIFLayer.forward()`.

**`sst_input_source` parameter** (key architectural knob): `"visual_layer1"` (default), `"audio_layer1"`, or `"visual_layer2"` (uses previous timestep's spikes to avoid circular dependency).

**`lif_neuron.py`** — `LIFLayer` (Linear → `LIFNeuron`):
- Synaptic filter: `alpha_syn = exp(-1/tau_syn)`, `i_syn = alpha_syn * i_syn + input`
- Membrane: Euler integration `dv = (-(v - v_rest) + i_syn) / tau_mem`
- Surrogate gradient via `SuperSpike` (from `surrogate.py`): Heaviside forward, fast-sigmoid backward
- `LIFLayer` weights: Xavier normal with gain=2.0; `audio_layer1` gets gain=5.0 + small positive bias when `audio_input_size > 784` (mel spectrograms are very sparse)

**`cross_modal.py`** — simpler generic cross-modal classes (`BiologicalDisinhibitoryCrossModal`, `BiologicalBidirectionalCrossModal`). Not used in main experiments; kept for reference.

### Data Pipeline (`utils/data_loader.py`)

`MultimodalMNIST` pairs MNIST images with AudioMNIST recordings deterministically: the N-th MNIST sample of digit k is paired with the N-th audio recording of digit k (by label counter). Audio pipeline for main experiments (`audio_feature="librosa_mel_notebook"`):
- `librosa.load(sr=22050)` → `melspectrogram` (power) → per-file min-max to [0,1] → bilinear resize to `mel_resize_hw` (default 64×64) → flatten to 4096-dim vector
- **Disk-cached** in `data/librosa_mel_tensor_cache/<pairing_key>/` as `.pt` files — first run is slow, subsequent runs load from cache
- Synthetic audio (`use_real_audio=False`) is uniform random noise and not label-informative; only for smoke tests

### Metrics (`utils/metrics.py`)

Key metric: **spike efficiency** = accuracy / avg_spikes_per_sample — measures energy-efficient inference. Also computes mutual information (V→Label, A→Label, V↔A) every 10 epochs during validation using histogram-based MI estimation.

## Results Structure

Each experiment saves to `results/<run_name>/`:
```
config.json                         # Training config snapshot (written at run start)
checkpoints/<type>_best.pth         # Best checkpoint per connection type (keyed by val accuracy)
history/<type>_history.json         # Per-epoch loss/accuracy/spikes/efficiency
inference/<type>_inference.json     # Final test metrics from best checkpoint
all_results.json                    # Summary across all connection types in this run
log/<run_name>.log                  # stdout tee'd to file during training
visualizations/                     # Generated by evaluate.py
```

## Key Design Decisions

- **No argparse in training scripts**: Config is `TRAIN_CONFIG` at the top. `evaluate.py` is the exception — it uses argparse with `--results_dir` required.
- **Seeds**: Use seeds 42, 429, 4299 for reproducibility across runs (see `memo.txt`). `run_none_seeds.py` extends to seeds [42, 429, 4299, 4200, 4211] across multiple GPUs using `multiprocessing`.
- **`cross_modal_types` list**: Both training scripts loop over a list of types in one run, saving separate results per type. Valid values: `"none"`, `"excitatory"`, `"disinhibitory"`, `"both"`.
- **Weight sign enforcement**: `clamp_weights()` is called after every `optimizer.step()`. Inhibitory weights stay ≤0; excitatory weights stay ≥0. This is required for biological realism and must not be removed.
- **Auxiliary loss**: `audio_logits` head (direct audio pathway → 10 classes) is trained with `aux_loss_weight * CrossEntropy` alongside the main fused head. Prevents the model from ignoring audio by ensuring gradient flows directly to the audio pathway even when visual dominates fusion.
