"""
Evaluation and visualization script for trained multimodal SNNs

Data settings (dataset, batch_size, visual_size, audio_size, num_workers) are read from
results_dir / config.json when present, else from the first available checkpoint's args.
Optional CLI flags override those values.

Loads trained models and generates comprehensive analysis including:
- Accuracy and spike efficiency comparison
- Mutual information analysis
- Feature space visualization
- Spike raster plots
"""

import torch
import torch.nn as nn
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from models.simple_multimodal_snn import SimpleMultimodalSNN
from utils.data_loader import get_multimodal_dataloaders
from utils.metrics import (
    calculate_accuracy,
    calculate_spike_efficiency,
    multimodal_mutual_information,
    calculate_confusion_matrix
)
from utils.visualization import (
    plot_spike_trains,
    plot_training_curves,
    plot_feature_space,
    plot_cross_modal_comparison,
    plot_mutual_information
)


def load_model(checkpoint_path: Path, device: torch.device):
    """
    Load trained model from checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        
    Returns:
        Loaded model and checkpoint data
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    args_dict = checkpoint['args']
    
    # Create model with same architecture (simplified)
    model = SimpleMultimodalSNN(
        visual_input_size=args_dict['visual_size'],
        audio_input_size=args_dict['audio_size'],
        hidden_size=300,
        feature_size=args_dict['feature_dim'],
        num_classes=args_dict['num_classes'],
        cross_modal_type=checkpoint_path.stem.replace('_best', ''),
        connection_strength=args_dict['connection_strength'],
        num_timesteps=args_dict['num_timesteps'],
        sst_input_source=args_dict.get('sst_input_source', 'visual_layer1'),
        tau_mem=args_dict.get('tau_mem', 20.0),
        tau_syn=args_dict.get('tau_syn', 10.0),
        v_thresh=args_dict.get('v_thresh', 0.5),
        vip_v_thresh=args_dict.get('vip_v_thresh', 1.0),
        sst_v_thresh=args_dict.get('sst_v_thresh', 1.0),
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint


def _load_checkpoint_dict(path: Path) -> dict:
    kw = {"map_location": torch.device("cpu")}
    try:
        return torch.load(path, **kw, weights_only=False)
    except TypeError:
        return torch.load(path, **kw)


def load_training_run_config(results_dir: Path, cross_modal_types: list) -> dict:
    """
    Prefer results_dir / config.json (written by train.py).
    Otherwise use checkpoint['args'] from the first available *_best.pth.
    """
    cfg_path = results_dir / "config.json"
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)

    ckpt_dir = results_dir / "checkpoints"
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {cfg_path} and no directory {ckpt_dir}"
        )
    for conn in cross_modal_types:
        p = ckpt_dir / f"{conn}_best.pth"
        if p.is_file():
            ckpt = _load_checkpoint_dict(p)
            return ckpt["args"]
    for p in sorted(ckpt_dir.glob("*_best.pth")):
        ckpt = _load_checkpoint_dict(p)
        return ckpt["args"]
    raise FileNotFoundError(
        f"No config.json and no *_best.pth under {ckpt_dir}"
    )


def _pick(key: str, default, raw: dict, override):
    if override is not None:
        return override
    return raw.get(key, default)


def build_eval_data_args(raw: dict, cli) -> SimpleNamespace:
    """Merge saved run config with optional CLI overrides (override wins if set)."""
    return SimpleNamespace(
        dataset=_pick("dataset", "mnist", raw, cli.dataset),
        batch_size=_pick("batch_size", 128, raw, cli.batch_size),
        visual_size=_pick("visual_size", 784, raw, cli.visual_size),
        audio_size=_pick("audio_size", 64 * 64, raw, cli.audio_size),
        num_workers=_pick("num_workers", 4, raw, cli.num_workers),
        data_root=raw.get("data_root", "./data"),
        use_real_audio=raw.get("use_real_audio", True),
        audio_root=raw.get(
            "audio_root",
            "./data/audiomnist/extracted/AudioMNIST-master/data",
        ),
        audio_feature=raw.get("audio_feature", "mfcc"),
        n_mfcc=raw.get("n_mfcc", 40),
        audio_norm=raw.get("audio_norm", "minmax_per_sample"),
        librosa_sr=raw.get("librosa_sr", 22050),
        mel_resize_hw=tuple(raw.get("mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=raw.get("cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=raw.get("librosa_mel_cache_dir"),
        vision_only=raw.get("vision_only", False),
        audio_only=raw.get("audio_only", False),
        num_classes=raw.get("num_classes", 10),
    )


def evaluate_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    return_outputs: bool = False,
    vision_only: bool = False,
    audio_only: bool = False,
    num_classes: int = 10,
):
    """
    Evaluate model on test data
    
    Args:
        model: Multimodal SNN model
        data_loader: Data loader
        device: Device to run on
        return_outputs: Whether to return detailed outputs
        
    Returns:
        Dictionary of evaluation metrics and optionally detailed outputs
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_visual_features = []
    all_audio_features = []
    all_visual_spikes = []
    all_audio_spikes = []
    total_spike_count = 0
    
    with torch.no_grad():
        for visual, audio, labels in tqdm(data_loader, desc='Evaluating'):
            visual = visual.to(device)
            audio = audio.to(device)
            labels = labels.to(device)
            if vision_only and audio_only:
                raise ValueError("vision_only and audio_only cannot both be True")
            if vision_only:
                audio = torch.zeros_like(audio)
            if audio_only:
                visual = torch.zeros_like(visual)

            # Forward pass
            outputs = model(visual, audio, return_spike_trains=return_outputs)
            
            # Store results
            predictions = outputs['logits'].argmax(dim=1)
            all_predictions.append(predictions.cpu())
            all_labels.append(labels.cpu())
            
            all_visual_features.append(outputs['visual_features'].cpu())
            all_audio_features.append(outputs['audio_features'].cpu())
            
            if return_outputs:
                all_visual_spikes.append(outputs['visual_spike_trains'].cpu())
                all_audio_spikes.append(outputs['audio_spike_trains'].cpu())
            
            total_spike_count += outputs['spike_counts']['total']
    
    # Concatenate results
    predictions = torch.cat(all_predictions, dim=0)
    labels = torch.cat(all_labels, dim=0)
    visual_features = torch.cat(all_visual_features, dim=0)
    audio_features = torch.cat(all_audio_features, dim=0)
    
    # Calculate metrics
    accuracy = calculate_accuracy(predictions, labels)
    
    avg_spike_count = total_spike_count / len(data_loader.dataset)
    efficiency_metrics = calculate_spike_efficiency(
        {'total': avg_spike_count},
        accuracy,
        batch_size=1
    )
    
    if vision_only or audio_only:
        mi_metrics = {
            "mi_visual_label": 0.0,
            "mi_audio_label": 0.0,
            "mi_visual_audio": 0.0,
            "mi_total": 0.0,
        }
    else:
        mi_metrics = multimodal_mutual_information(
            visual_features, audio_features, labels
        )

    # Confusion matrix
    conf_matrix = calculate_confusion_matrix(
        predictions, labels, num_classes=num_classes
    )
    
    results = {
        'accuracy': accuracy,
        'avg_spike_count': avg_spike_count,
        'efficiency': efficiency_metrics['efficiency'],
        'mi_metrics': mi_metrics,
        'confusion_matrix': conf_matrix,
        'predictions': predictions,
        'labels': labels,
        'visual_features': visual_features,
        'audio_features': audio_features
    }
    
    if return_outputs:
        results['visual_spikes'] = torch.cat(all_visual_spikes, dim=0)
        results['audio_spikes'] = torch.cat(all_audio_spikes, dim=0)
    
    return results


def compare_cross_modal_types(
    results_dir: Path,
    cross_modal_types: list,
    device: torch.device,
    eval_data: SimpleNamespace,
):
    """
    Compare different cross-modal connection types
    
    Args:
        results_dir: Directory containing results
        cross_modal_types: List of connection types to compare
        device: Device to run on
        eval_data: Data settings (from config.json / checkpoint, optional CLI overrides)
    """
    # Load test data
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
            "./data/audiomnist/extracted/AudioMNIST-master/data",
        ),
        audio_feature=getattr(eval_data, "audio_feature", "mfcc"),
        n_mfcc=getattr(eval_data, "n_mfcc", 40),
        audio_norm=getattr(eval_data, "audio_norm", "minmax_per_sample"),
        shuffle_train=False,
        librosa_sr=getattr(eval_data, "librosa_sr", 22050),
        mel_resize_hw=tuple(getattr(eval_data, "mel_resize_hw", (64, 64))),
        cache_librosa_mel_to_disk=getattr(eval_data, "cache_librosa_mel_to_disk", True),
        librosa_mel_cache_dir=getattr(eval_data, "librosa_mel_cache_dir", None),
    )
    
    # Evaluate each model
    all_results = {}
    all_mi_results = {}
    
    for conn_type in cross_modal_types:
        print(f"\nEvaluating {conn_type} model...")
        
        checkpoint_path = results_dir / 'checkpoints' / f'{conn_type}_best.pth'
        
        if not checkpoint_path.exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            continue
        
        # Load model
        model, checkpoint = load_model(checkpoint_path, device)
        
        # Evaluate
        results = evaluate_model(
            model,
            test_loader,
            device,
            return_outputs=(conn_type == cross_modal_types[0]),
            vision_only=eval_data.vision_only,
            num_classes=eval_data.num_classes,
        )
        
        all_results[conn_type] = results
        all_mi_results[conn_type] = results['mi_metrics']
        
        print(f"Accuracy: {results['accuracy']:.4f}")
        print(f"Avg Spikes: {results['avg_spike_count']:.2f}")
        print(f"Efficiency: {results['efficiency']:.6f}")
        print(f"MI (V→L): {results['mi_metrics']['mi_visual_label']:.4f}")
        print(f"MI (A→L): {results['mi_metrics']['mi_audio_label']:.4f}")
        print(f"MI (V↔A): {results['mi_metrics']['mi_visual_audio']:.4f}")
    
    # Create visualizations directory
    vis_dir = results_dir / 'visualizations'
    vis_dir.mkdir(exist_ok=True)
    
    # 1. Plot training curves (load from history)
    print("\nGenerating training curves...")
    train_metrics_all = {}
    val_metrics_all = {}
    
    for conn_type in cross_modal_types:
        history_path = results_dir / 'history' / f'{conn_type}_history.json'
        if history_path.exists():
            with open(history_path, 'r') as f:
                history = json.load(f)
                train_metrics_all[conn_type] = history['train']
                val_metrics_all[conn_type] = history['val']
    
    # Plot each connection type separately
    for conn_type in train_metrics_all.keys():
        plot_training_curves(
            train_metrics_all[conn_type],
            val_metrics_all[conn_type],
            save_path=vis_dir / f'training_curves_{conn_type}.png'
        )
    
    # 2. Plot cross-modal comparison
    print("Generating cross-modal comparison...")
    comparison_results = {
        conn_type: {
            'accuracy': [results['accuracy']],
            'efficiency': [results['efficiency']],
            'spike_count': [results['avg_spike_count']]
        }
        for conn_type, results in all_results.items()
    }
    plot_cross_modal_comparison(
        comparison_results,
        save_path=vis_dir / 'cross_modal_comparison.png'
    )
    
    # 3. Plot mutual information comparison
    print("Generating mutual information comparison...")
    plot_mutual_information(
        all_mi_results,
        save_path=vis_dir / 'mutual_information.png'
    )
    
    # 4. Plot feature spaces
    print("Generating feature space visualizations...")
    for conn_type, results in all_results.items():
        # Sample a subset for visualization
        num_samples = min(1000, len(results['labels']))
        indices = np.random.choice(len(results['labels']), num_samples, replace=False)
        
        plot_feature_space(
            results['visual_features'][indices],
            results['audio_features'][indices],
            results['labels'][indices],
            method='tsne',
            save_path=vis_dir / f'feature_space_{conn_type}.png'
        )
    
    # 5. Plot spike trains (for first model with spike data)
    for conn_type, results in all_results.items():
        if 'visual_spikes' in results:
            print(f"Generating spike train visualization for {conn_type}...")
            plot_spike_trains(
                results['visual_spikes'][:10],  # First 10 samples
                results['audio_spikes'][:10],
                results['labels'][:10],
                num_samples=5,
                save_path=vis_dir / f'spike_trains_{conn_type}.png'
            )
            break
    
    # 6. Plot confusion matrices
    print("Generating confusion matrices...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    for idx, (conn_type, results) in enumerate(all_results.items()):
        if idx >= 4:
            break
        
        cm = results['confusion_matrix']
        im = axes[idx].imshow(cm, cmap='Blues', aspect='auto')
        axes[idx].set_title(f'Confusion Matrix - {conn_type}')
        axes[idx].set_xlabel('Predicted')
        axes[idx].set_ylabel('True')
        plt.colorbar(im, ax=axes[idx])
    
    plt.tight_layout()
    plt.savefig(vis_dir / 'confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save evaluation results
    eval_results_path = results_dir / 'evaluation_results.json'
    
    # Convert numpy arrays to lists for JSON serialization
    save_results = {}
    for conn_type, results in all_results.items():
        save_results[conn_type] = {
            'accuracy': float(results['accuracy']),
            'avg_spike_count': float(results['avg_spike_count']),
            'efficiency': float(results['efficiency']),
            'mi_metrics': {k: float(v) for k, v in results['mi_metrics'].items()},
            'confusion_matrix': results['confusion_matrix'].tolist()
        }
    
    with open(eval_results_path, 'w') as f:
        json.dump(save_results, f, indent=2)
    
    print(f"\nEvaluation complete! Results saved to {results_dir}")
    print(f"Visualizations saved to {vis_dir}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Multimodal SNN')
    
    parser.add_argument('--results_dir', type=str, required=True,
                       help='Directory containing training results (uses config.json or checkpoint args)')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Override dataset (default: from config.json / checkpoint)')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Override batch size (default: from config.json / checkpoint)')
    parser.add_argument('--visual_size', type=int, default=None,
                       help='Override visual input size (default: from saved run config)')
    parser.add_argument('--audio_size', type=int, default=None,
                       help='Override audio input size (default: from saved run config)')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Override num_workers (default: from saved run config)')
    parser.add_argument('--cross_modal_types', type=str, nargs='+',
                       default=['none', 'excitatory', 'disinhibitory', 'both'],
                       help='Cross-modal types to evaluate')
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"Results directory not found: {results_dir}")
        return

    raw_cfg = load_training_run_config(results_dir, args.cross_modal_types)
    eval_data = build_eval_data_args(raw_cfg, args)
    print(
        "Evaluation data settings (saved run + optional CLI overrides):\n"
        f"  dataset={eval_data.dataset}, batch_size={eval_data.batch_size}, "
        f"visual_size={eval_data.visual_size}, audio_size={eval_data.audio_size}, "
        f"num_workers={eval_data.num_workers}, vision_only={eval_data.vision_only}, "
        f"num_classes={eval_data.num_classes}\n"
        f"  audio_feature={eval_data.audio_feature}, mel_resize_hw={eval_data.mel_resize_hw}, "
        f"librosa_sr={eval_data.librosa_sr}"
    )

    compare_cross_modal_types(
        results_dir,
        args.cross_modal_types,
        device,
        eval_data,
    )


if __name__ == '__main__':
    main()

