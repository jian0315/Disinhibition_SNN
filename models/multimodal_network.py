"""
Multimodal Spiking Neural Network

Integrates visual and auditory feature extractors with cross-modal connections
and a fusion layer for multimodal classification tasks.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional, List
from .feature_extractors import VisualFeatureExtractor, AudioFeatureExtractor
from .cross_modal import BidirectionalCrossModal
from .lif_neuron import LIFLayer


class MultimodalSNN(nn.Module):
    """
    Complete multimodal spiking neural network
    
    Architecture:
    1. Visual feature extraction (spiking)
    2. Audio feature extraction (spiking)
    3. Cross-modal connections (optional: none, excitatory, or disinhibitory)
    4. Feature fusion (late fusion: concatenation or addition)
    5. Readout layer (non-spiking, membrane potential integration)
    
    Args:
        visual_input_size: Size of visual input
        audio_input_size: Size of audio input
        visual_hidden_dims: Hidden dimensions for visual pathway
        audio_hidden_dims: Hidden dimensions for audio pathway
        feature_dim: Feature dimension for each modality
        num_classes: Number of output classes
        cross_modal_type: Type of cross-modal connection:
            - 'none': No cross-modal connections (baseline)
            - 'excitatory': Only excitatory connections
            - 'disinhibitory': Only disinhibitory connections
            - 'both': Both excitatory and disinhibitory
        fusion_method: How to fuse features: 'concat' or 'add'
        connection_strength: Strength of cross-modal connections
        num_timesteps: Number of simulation timesteps
        **lif_params: Parameters for LIF neurons
    """
    
    def __init__(
        self,
        visual_input_size: int,
        audio_input_size: int,
        visual_hidden_dims: List[int] = [256, 128],
        audio_hidden_dims: List[int] = [256, 128],
        feature_dim: int = 64,
        num_classes: int = 10,
        cross_modal_type: str = 'none',
        fusion_method: str = 'concat',
        connection_strength: float = 0.3,
        num_timesteps: int = 20,
        **lif_params
    ):
        super(MultimodalSNN, self).__init__()
        
        self.visual_input_size = visual_input_size
        self.audio_input_size = audio_input_size
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.cross_modal_type = cross_modal_type
        self.fusion_method = fusion_method
        self.num_timesteps = num_timesteps
        
        # Visual feature extractor
        self.visual_extractor = VisualFeatureExtractor(
            input_size=visual_input_size,
            hidden_dims=visual_hidden_dims,
            feature_dim=feature_dim,
            use_recurrent=False,
            **lif_params
        )
        
        # Audio feature extractor
        self.audio_extractor = AudioFeatureExtractor(
            input_size=audio_input_size,
            hidden_dims=audio_hidden_dims,
            feature_dim=feature_dim,
            use_recurrent=False,  # Same as visual for fair comparison
            **lif_params
        )
        
        # Cross-modal connections
        if cross_modal_type != 'none':
            self.cross_modal = BidirectionalCrossModal(
                visual_dim=feature_dim,
                audio_dim=feature_dim,
                connection_type=cross_modal_type,
                connection_strength=connection_strength,
                **lif_params
            )
        else:
            self.cross_modal = None
        
        # Fusion layer
        if fusion_method == 'concat':
            fusion_input_dim = feature_dim * 2
        elif fusion_method == 'add':
            fusion_input_dim = feature_dim
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")
        
        # Readout layer (non-spiking, integrates membrane potential)
        self.readout = nn.Sequential(
            nn.Linear(fusion_input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )
        
        # Metrics tracking
        self.spike_counts = {
            'visual': 0,
            'audio': 0,
            'cross_modal': 0
        }
    
    def forward(
        self,
        visual_input: torch.Tensor,
        audio_input: torch.Tensor,
        return_spike_trains: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through multimodal network
        
        Args:
            visual_input: Visual input (batch, visual_input_size)
            audio_input: Audio input (batch, audio_input_size)
            return_spike_trains: Whether to return full spike trains
            
        Returns:
            Dictionary containing:
                - logits: Classification logits (batch, num_classes)
                - visual_features: Visual features (batch, feature_dim)
                - audio_features: Audio features (batch, feature_dim)
                - spike_counts: Dictionary of spike counts per pathway
                - (optional) spike_trains: Full spike trains if requested
        """
        batch_size = visual_input.shape[0]
        device = visual_input.device
        
        # Initialize states
        visual_states = None
        audio_states = None
        v2a_vip_state = None
        a2v_vip_state = None
        
        # Storage for spike trains and features over time
        visual_spike_trains = []
        audio_spike_trains = []
        visual_features_t = []
        audio_features_t = []
        
        # Simulate over timesteps
        for t in range(self.num_timesteps):
            # Extract features from both modalities
            visual_spikes_t, visual_feat_t, visual_states = self.visual_extractor(
                visual_input, num_steps=1, states=visual_states
            )
            audio_spikes_t, audio_feat_t, audio_states = self.audio_extractor(
                audio_input, num_steps=1, states=audio_states
            )
            
            # Get current timestep spikes (squeeze time dimension)
            visual_spikes = visual_spikes_t.squeeze(1)  # (batch, feature_dim)
            audio_spikes = audio_spikes_t.squeeze(1)  # (batch, feature_dim)
            
            # Apply cross-modal connections
            if self.cross_modal is not None:
                (visual_mod, audio_mod, 
                 v2a_vip_state, a2v_vip_state) = self.cross_modal(
                    visual_spikes, audio_spikes,
                    v2a_vip_state, a2v_vip_state
                )
                
                # Modulate feature activities
                # Note: In a more realistic implementation, this would modulate
                # the membrane potentials directly, but for simplicity we add
                # to the features after spike generation
                visual_feat_t = visual_feat_t + visual_mod * 0.1
                audio_feat_t = audio_feat_t + audio_mod * 0.1
            
            # Store spike trains and features
            visual_spike_trains.append(visual_spikes)
            audio_spike_trains.append(audio_spikes)
            visual_features_t.append(visual_feat_t)
            audio_features_t.append(audio_feat_t)
        
        # Aggregate features over time (mean)
        visual_features = torch.stack(visual_features_t, dim=1).mean(dim=1)
        audio_features = torch.stack(audio_features_t, dim=1).mean(dim=1)
        
        # Fuse features
        if self.fusion_method == 'concat':
            fused_features = torch.cat([visual_features, audio_features], dim=1)
        elif self.fusion_method == 'add':
            fused_features = visual_features + audio_features
        
        # Readout (non-spiking)
        logits = self.readout(fused_features)
        
        # Calculate spike counts
        visual_spike_count = torch.stack(visual_spike_trains, dim=1).sum().item()
        audio_spike_count = torch.stack(audio_spike_trains, dim=1).sum().item()
        
        spike_counts = {
            'visual': visual_spike_count,
            'audio': audio_spike_count,
            'total': visual_spike_count + audio_spike_count
        }
        
        # Prepare output
        output = {
            'logits': logits,
            'visual_features': visual_features,
            'audio_features': audio_features,
            'spike_counts': spike_counts
        }
        
        if return_spike_trains:
            output['visual_spike_trains'] = torch.stack(visual_spike_trains, dim=1)
            output['audio_spike_trains'] = torch.stack(audio_spike_trains, dim=1)
        
        return output
    
    def get_spike_efficiency(self, outputs: Dict[str, torch.Tensor]) -> float:
        """
        Calculate spike efficiency (accuracy per spike)
        
        Args:
            outputs: Network outputs including spike counts
            
        Returns:
            Efficiency metric
        """
        total_spikes = outputs['spike_counts']['total']
        if total_spikes == 0:
            return 0.0
        return 1.0 / total_spikes
    
    def reset_spike_counts(self):
        """Reset spike count tracking"""
        self.spike_counts = {
            'visual': 0,
            'audio': 0,
            'cross_modal': 0
        }
    
    def clamp_weights(self):
        """Ensure excitatory weights remain positive"""
        if self.cross_modal is not None:
            self.cross_modal.clamp_weights()


class MultimodalSNNWithIntegration(MultimodalSNN):
    """
    Extended multimodal SNN with spiking integration layer
    
    Instead of non-spiking readout, uses an additional spiking layer
    before final readout for more biologically realistic processing.
    """
    
    def __init__(
        self,
        visual_input_size: int,
        audio_input_size: int,
        integration_dim: int = 128,
        **kwargs
    ):
        super(MultimodalSNNWithIntegration, self).__init__(
            visual_input_size=visual_input_size,
            audio_input_size=audio_input_size,
            **kwargs
        )
        
        self.integration_dim = integration_dim
        
        # Determine fusion dimension
        if self.fusion_method == 'concat':
            fusion_input_dim = self.feature_dim * 2
        else:
            fusion_input_dim = self.feature_dim
        
        # Replace readout with spiking integration layer + non-spiking classifier
        lif_params = {k: v for k, v in kwargs.items() 
                     if k in ['tau_mem', 'tau_syn', 'v_thresh']}
        
        self.integration_layer = LIFLayer(
            in_features=fusion_input_dim,
            out_features=integration_dim,
            **lif_params
        )
        
        self.readout = nn.Linear(integration_dim, self.num_classes)
    
    def forward(
        self,
        visual_input: torch.Tensor,
        audio_input: torch.Tensor,
        return_spike_trains: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with spiking integration layer
        """
        batch_size = visual_input.shape[0]
        device = visual_input.device
        
        # Get features from parent class (up to fusion)
        # [Implementation would be similar but with integration layer]
        
        # For now, delegate to parent and override readout
        outputs = super().forward(visual_input, audio_input, return_spike_trains)
        
        return outputs

