"""
Feature Extractors for Visual and Audio Modalities
Implements biologically-realistic spiking feature extraction networks
"""

import torch
import torch.nn as nn
from typing import List, Tuple, Optional
from .lif_neuron import LIFLayer, RecurrentLIFLayer


class VisualFeatureExtractor(nn.Module):
    """
    Visual feature extraction network using spiking neurons
    
    Processes visual input (e.g., images) through convolutional-like
    spiking layers to extract spatiotemporal features
    
    Args:
        input_size: Size of input (height, width) or flattened dimension
        hidden_dims: List of hidden layer dimensions
        feature_dim: Output feature dimension
        use_recurrent: Whether to use recurrent connections (default: False)
        **lif_params: Parameters for LIF neurons
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_dims: List[int] = [256, 128],
        feature_dim: int = 64,
        use_recurrent: bool = False,
        **lif_params
    ):
        super(VisualFeatureExtractor, self).__init__()
        
        self.input_size = input_size
        self.hidden_dims = hidden_dims
        self.feature_dim = feature_dim
        self.use_recurrent = use_recurrent
        
        # Build layers
        self.layers = nn.ModuleList()
        
        dims = [input_size] + hidden_dims + [feature_dim]
        
        for i in range(len(dims) - 1):
            if use_recurrent and i > 0:  # Use recurrent connections in hidden layers
                layer = RecurrentLIFLayer(
                    in_features=dims[i],
                    hidden_features=dims[i + 1],
                    **lif_params
                )
            else:
                layer = LIFLayer(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    **lif_params
                )
            self.layers.append(layer)
        
        # Input encoding layer (convert static input to spike train)
        self.input_encoder = PoissonEncoder()
        
    def forward(
        self,
        x: torch.Tensor,
        num_steps: int,
        states: Optional[List] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List]:
        """
        Forward pass through visual feature extractor
        
        Args:
            x: Input visual data (batch_size, input_size)
            num_steps: Number of timesteps to simulate
            states: Previous states of all layers
            
        Returns:
            spike_output: Output spike trains (batch_size, num_steps, feature_dim)
            features: Aggregated features (batch_size, feature_dim)
            new_states: Updated states of all layers
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Initialize states if not provided
        if states is None:
            states = [None] * len(self.layers)
        
        # Storage for output spikes
        spike_outputs = []
        
        # Simulate over time
        for t in range(num_steps):
            # Encode input to spikes
            spike_input = self.input_encoder(x)
            
            # Propagate through layers
            layer_input = spike_input
            new_states = []
            
            for i, layer in enumerate(self.layers):
                if isinstance(layer, RecurrentLIFLayer) and t > 0:
                    # Use previous output as recurrent input
                    prev_spikes = spike_outputs[-1][:, i] if spike_outputs else None
                    layer_output, state = layer(layer_input, states[i], prev_spikes)
                else:
                    layer_output, state = layer(layer_input, states[i])
                
                new_states.append(state)
                layer_input = layer_output
            
            spike_outputs.append(layer_output.unsqueeze(1))
            states = new_states
        
        # Concatenate spike outputs over time
        spike_output = torch.cat(spike_outputs, dim=1)  # (batch, time, features)
        
        # Aggregate features (mean firing rate over time)
        features = spike_output.mean(dim=1)  # (batch, features)
        
        return spike_output, features, states


class AudioFeatureExtractor(nn.Module):
    """
    Audio feature extraction network using spiking neurons
    
    Processes audio input (e.g., spectrograms) through spiking layers
    to extract temporal auditory features
    
    Args:
        input_size: Size of input (frequency bins or flattened spectrogram)
        hidden_dims: List of hidden layer dimensions
        feature_dim: Output feature dimension
        use_recurrent: Whether to use recurrent connections (default: False)
        **lif_params: Parameters for LIF neurons
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_dims: List[int] = [256, 128],
        feature_dim: int = 64,
        use_recurrent: bool = False,  # Same as visual for fair comparison
        **lif_params
    ):
        super(AudioFeatureExtractor, self).__init__()
        
        self.input_size = input_size
        self.hidden_dims = hidden_dims
        self.feature_dim = feature_dim
        self.use_recurrent = use_recurrent
        
        # Build layers
        self.layers = nn.ModuleList()
        
        dims = [input_size] + hidden_dims + [feature_dim]
        
        for i in range(len(dims) - 1):
            if use_recurrent and i > 0:  # Use recurrent in hidden layers
                layer = RecurrentLIFLayer(
                    in_features=dims[i],
                    hidden_features=dims[i + 1],
                    **lif_params
                )
            else:
                layer = LIFLayer(
                    in_features=dims[i],
                    out_features=dims[i + 1],
                    **lif_params
                )
            self.layers.append(layer)
        
        # Input encoding layer
        self.input_encoder = PoissonEncoder()
    
    def forward(
        self,
        x: torch.Tensor,
        num_steps: int,
        states: Optional[List] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, List]:
        """
        Forward pass through audio feature extractor
        
        Args:
            x: Input audio data (batch_size, input_size)
            num_steps: Number of timesteps to simulate
            states: Previous states of all layers
            
        Returns:
            spike_output: Output spike trains (batch_size, num_steps, feature_dim)
            features: Aggregated features (batch_size, feature_dim)
            new_states: Updated states of all layers
        """
        batch_size = x.shape[0]
        device = x.device
        
        # Initialize states if not provided
        if states is None:
            states = [None] * len(self.layers)
        
        # Storage for output spikes
        spike_outputs = []
        
        # Simulate over time
        for t in range(num_steps):
            # Encode input to spikes
            spike_input = self.input_encoder(x)
            
            # Propagate through layers
            layer_input = spike_input
            new_states = []
            
            for i, layer in enumerate(self.layers):
                if isinstance(layer, RecurrentLIFLayer) and t > 0:
                    # Use previous output as recurrent input
                    prev_spikes = spike_outputs[-1][:, i] if spike_outputs else None
                    layer_output, state = layer(layer_input, states[i], prev_spikes)
                else:
                    layer_output, state = layer(layer_input, states[i])
                
                new_states.append(state)
                layer_input = layer_output
            
            spike_outputs.append(layer_output.unsqueeze(1))
            states = new_states
        
        # Concatenate spike outputs over time
        spike_output = torch.cat(spike_outputs, dim=1)  # (batch, time, features)
        
        # Aggregate features (mean firing rate over time)
        features = spike_output.mean(dim=1)  # (batch, features)
        
        return spike_output, features, states


class PoissonEncoder(nn.Module):
    """
    Encodes continuous input values into Poisson spike trains
    
    Higher input values result in higher spike rates
    """
    
    def __init__(self, max_rate: float = 1.0):
        super(PoissonEncoder, self).__init__()
        self.max_rate = max_rate
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode continuous values to spikes
        
        Args:
            x: Input tensor (batch_size, features) with values in [0, 1]
            
        Returns:
            Binary spike tensor
        """
        # Ensure input is in valid range
        x = torch.clamp(x, 0.0, 1.0)
        
        # Generate spikes based on Poisson process
        # Spike probability is proportional to input value
        spike_prob = x * self.max_rate
        spikes = (torch.rand_like(spike_prob) < spike_prob).float()
        
        return spikes


class RateEncoder(nn.Module):
    """
    Encodes continuous input values into rate-coded spike trains
    
    Generates deterministic spikes based on input intensity
    """
    
    def __init__(self, num_steps: int = 10):
        super(RateEncoder, self).__init__()
        self.num_steps = num_steps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode continuous values to rate-coded spikes
        
        Args:
            x: Input tensor (batch_size, features) with values in [0, 1]
            
        Returns:
            Spike trains (batch_size, num_steps, features)
        """
        # Ensure input is in valid range
        x = torch.clamp(x, 0.0, 1.0)
        
        batch_size, features = x.shape
        device = x.device
        
        # Generate spike trains
        spike_trains = []
        for t in range(self.num_steps):
            # Spike if accumulated value exceeds threshold
            threshold = (t + 1) / self.num_steps
            spikes = (x > threshold).float()
            spike_trains.append(spikes.unsqueeze(1))
        
        return torch.cat(spike_trains, dim=1)


class LatencyEncoder(nn.Module):
    """
    Encodes continuous input values using spike latency
    
    Higher input values result in earlier spikes
    """
    
    def __init__(self, num_steps: int = 10):
        super(LatencyEncoder, self).__init__()
        self.num_steps = num_steps
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode continuous values using latency coding
        
        Args:
            x: Input tensor (batch_size, features) with values in [0, 1]
            
        Returns:
            Spike trains (batch_size, num_steps, features)
        """
        # Ensure input is in valid range
        x = torch.clamp(x, 0.0, 1.0)
        
        batch_size, features = x.shape
        device = x.device
        
        # Calculate spike times (earlier for higher values)
        # spike_time = num_steps * (1 - x)
        spike_times = (self.num_steps * (1.0 - x)).long()
        
        # Generate spike trains
        spike_trains = []
        for t in range(self.num_steps):
            spikes = (spike_times == t).float()
            spike_trains.append(spikes.unsqueeze(1))
        
        return torch.cat(spike_trains, dim=1)

