"""
Spiking Neural Network Models for Multimodal Processing with Disinhibition
"""

from .lif_neuron import LIFNeuron, LIFLayer
from .surrogate import SuperSpike, FastSigmoid, ATan
from .feature_extractors import VisualFeatureExtractor, AudioFeatureExtractor
from .cross_modal import ExcitatoryCrossModal, DisinhibitoryCrossModal
from .multimodal_network import MultimodalSNN
from .simple_multimodal_snn import SimpleMultimodalSNN
from .simple_unimodal_snn import SimpleUnimodalSNN

__all__ = [
    'LIFNeuron',
    'LIFLayer',
    'SuperSpike',
    'FastSigmoid',
    'ATan',
    'VisualFeatureExtractor',
    'AudioFeatureExtractor',
    'ExcitatoryCrossModal',
    'DisinhibitoryCrossModal',
    'MultimodalSNN',
    'SimpleMultimodalSNN',
    'SimpleUnimodalSNN',
]

