"""
Utility functions for multimodal SNN training and evaluation
"""

from .data_loader import get_multimodal_dataloaders
from .metrics import calculate_accuracy, calculate_spike_efficiency, mutual_information
from .visualization import plot_spike_trains, plot_training_curves, plot_feature_space

__all__ = [
    'get_multimodal_dataloaders',
    'calculate_accuracy',
    'calculate_spike_efficiency',
    'mutual_information',
    'plot_spike_trains',
    'plot_training_curves',
    'plot_feature_space',
]

