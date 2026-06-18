"""
Metrics for evaluating multimodal SNN performance

Includes accuracy, spike efficiency, and mutual information calculations
"""

import torch
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from typing import Dict, List, Tuple, Optional
import warnings


def calculate_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor
) -> float:
    """
    Calculate classification accuracy
    
    Args:
        predictions: Predicted class labels or logits
        targets: Ground truth labels
        
    Returns:
        Accuracy (0-1)
    """
    if predictions.dim() > 1:
        # Convert logits to predictions
        predictions = predictions.argmax(dim=1)
    
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    
    return accuracy_score(targets, predictions)


def calculate_spike_efficiency(
    spike_counts: Dict[str, int],
    accuracy: float,
    batch_size: int = 1
) -> Dict[str, float]:
    """
    Calculate spike efficiency metrics
    
    Spike efficiency = accuracy / (average spikes per sample)
    Higher is better (more accurate with fewer spikes)
    
    Args:
        spike_counts: Dictionary of spike counts by pathway
        accuracy: Classification accuracy
        batch_size: Number of samples in batch
        
    Returns:
        Dictionary of efficiency metrics
    """
    total_spikes = spike_counts.get('total', 0)
    
    if total_spikes == 0 or batch_size == 0:
        return {
            'efficiency': 0.0,
            'avg_spikes_per_sample': 0.0,
            'spikes_per_correct': 0.0
        }
    
    avg_spikes = total_spikes / batch_size
    
    # Spikes needed per correct classification
    if accuracy > 0:
        spikes_per_correct = avg_spikes / accuracy
    else:
        spikes_per_correct = float('inf')
    
    return {
        'efficiency': accuracy / avg_spikes if avg_spikes > 0 else 0.0,
        'avg_spikes_per_sample': avg_spikes,
        'spikes_per_correct': spikes_per_correct
    }


def mutual_information(
    X: np.ndarray,
    Y: np.ndarray,
    bins: int = 10
) -> float:
    """
    Calculate mutual information between two continuous variables
    
    MI(X;Y) = H(X) + H(Y) - H(X,Y)
    
    Args:
        X: First variable (n_samples, n_features) or (n_samples,)
        Y: Second variable (n_samples, n_features) or (n_samples,)
        bins: Number of bins for discretization
        
    Returns:
        Mutual information (nats)
    """
    # Ensure 1D arrays
    if X.ndim > 1:
        X = X.flatten()
    if Y.ndim > 1:
        Y = Y.flatten()
    
    # Discretize continuous variables
    X_discrete = np.digitize(X, bins=np.linspace(X.min(), X.max(), bins))
    Y_discrete = np.digitize(Y, bins=np.linspace(Y.min(), Y.max(), bins))
    
    # Calculate joint and marginal probabilities
    pxy, _, _ = np.histogram2d(X_discrete, Y_discrete, bins=bins)
    pxy = pxy / np.sum(pxy)  # Normalize
    
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    
    # Calculate MI
    mi = 0.0
    for i in range(bins):
        for j in range(bins):
            if pxy[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += pxy[i, j] * np.log(pxy[i, j] / (px[i] * py[j]))
    
    return mi


def multimodal_mutual_information(
    visual_features: torch.Tensor,
    audio_features: torch.Tensor,
    labels: torch.Tensor,
    bins: int = 10
) -> Dict[str, float]:
    """
    Calculate mutual information for multimodal features
    
    Measures how much information visual and audio features share
    with the labels and with each other
    
    Args:
        visual_features: Visual feature representations
        audio_features: Audio feature representations
        labels: Class labels
        bins: Number of bins for MI calculation
        
    Returns:
        Dictionary with MI values
    """
    # Convert to numpy
    if isinstance(visual_features, torch.Tensor):
        visual_features = visual_features.cpu().detach().numpy()
    if isinstance(audio_features, torch.Tensor):
        audio_features = audio_features.cpu().detach().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    # Calculate MI between features and labels
    mi_visual_label = mutual_information(
        visual_features.mean(axis=1), labels, bins=bins
    )
    mi_audio_label = mutual_information(
        audio_features.mean(axis=1), labels, bins=bins
    )
    
    # Calculate MI between visual and audio features
    mi_visual_audio = mutual_information(
        visual_features.mean(axis=1),
        audio_features.mean(axis=1),
        bins=bins
    )
    
    return {
        'mi_visual_label': mi_visual_label,
        'mi_audio_label': mi_audio_label,
        'mi_visual_audio': mi_visual_audio,
        'mi_total': mi_visual_label + mi_audio_label
    }


def calculate_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 10
) -> np.ndarray:
    """
    Calculate confusion matrix
    
    Args:
        predictions: Predicted labels or logits
        targets: Ground truth labels
        num_classes: Number of classes
        
    Returns:
        Confusion matrix (num_classes, num_classes)
    """
    if predictions.dim() > 1:
        predictions = predictions.argmax(dim=1)
    
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    
    return confusion_matrix(targets, predictions, labels=range(num_classes))


class MetricsTracker:
    """
    Track and aggregate metrics during training
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics"""
        self.losses = []
        self.accuracies = []
        self.spike_counts = []
        self.efficiencies = []
        self.mi_values = []
    
    def update(
        self,
        loss: float,
        accuracy: float,
        spike_count: int,
        efficiency: float,
        mi: Optional[Dict[str, float]] = None
    ):
        """Update metrics with new values"""
        self.losses.append(loss)
        self.accuracies.append(accuracy)
        self.spike_counts.append(spike_count)
        self.efficiencies.append(efficiency)
        if mi is not None:
            self.mi_values.append(mi)
    
    def get_averages(self) -> Dict[str, float]:
        """Get average values of all metrics"""
        avg_metrics = {
            'loss': np.mean(self.losses) if self.losses else 0.0,
            'accuracy': np.mean(self.accuracies) if self.accuracies else 0.0,
            'spike_count': np.mean(self.spike_counts) if self.spike_counts else 0.0,
            'efficiency': np.mean(self.efficiencies) if self.efficiencies else 0.0,
        }
        
        if self.mi_values:
            avg_mi = {
                key: np.mean([mi[key] for mi in self.mi_values])
                for key in self.mi_values[0].keys()
            }
            avg_metrics['mi'] = avg_mi
        
        return avg_metrics
    
    def get_std(self) -> Dict[str, float]:
        """Get standard deviation of metrics"""
        return {
            'loss': np.std(self.losses) if self.losses else 0.0,
            'accuracy': np.std(self.accuracies) if self.accuracies else 0.0,
            'spike_count': np.std(self.spike_counts) if self.spike_counts else 0.0,
            'efficiency': np.std(self.efficiencies) if self.efficiencies else 0.0,
        }

