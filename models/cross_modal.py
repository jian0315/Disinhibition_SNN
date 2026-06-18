"""
Cross-Modal Connections for Multimodal Processing

Implements excitatory and disinhibitory circuits between visual and auditory
cortical networks, inspired by biological cross-modal gating mechanisms.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
from .lif_neuron import LIFLayer


class ExcitatoryCrossModal(nn.Module):
    """
    Direct excitatory cross-modal connections
    
    Implements direct excitatory projections from one modality to another
    (e.g., auditory → visual or visual → auditory)
    
    Args:
        source_dim: Dimension of source modality features
        target_dim: Dimension of target modality features
        connection_strength: Scaling factor for cross-modal influence (default: 0.3)
    """
    
    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        connection_strength: float = 0.3
    ):
        super(ExcitatoryCrossModal, self).__init__()
        
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.connection_strength = connection_strength
        
        # Excitatory projection weights
        self.excitatory_projection = nn.Linear(source_dim, target_dim, bias=False)
        
        # Initialize with small positive weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize excitatory weights"""
        nn.init.xavier_uniform_(self.excitatory_projection.weight, gain=0.5)
        # Ensure positive weights for excitatory connections
        with torch.no_grad():
            self.excitatory_projection.weight.data = torch.abs(
                self.excitatory_projection.weight.data
            )
    
    def forward(self, source_spikes: torch.Tensor) -> torch.Tensor:
        """
        Apply excitatory cross-modal influence
        
        Args:
            source_spikes: Spikes from source modality (batch, source_dim)
            
        Returns:
            Excitatory current to target modality (batch, target_dim)
        """
        # Project source spikes to target space
        excitatory_current = self.excitatory_projection(source_spikes)
        
        # Scale by connection strength
        excitatory_current = excitatory_current * self.connection_strength
        
        return excitatory_current
    
    def clamp_weights(self):
        """Ensure weights remain positive (excitatory)"""
        with torch.no_grad():
            self.excitatory_projection.weight.data = torch.clamp(
                self.excitatory_projection.weight.data, min=0.0
            )


class DisinhibitoryCrossModal(nn.Module):
    """
    Disinhibitory cross-modal circuit
    
    Implements a three-neuron disinhibitory motif:
    Source → Inhibitory interneuron → Target (disinhibition)
    
    This circuit allows the source modality to reduce inhibition on the target,
    effectively gating information flow based on cross-modal context.
    
    Args:
        source_dim: Dimension of source modality features
        target_dim: Dimension of target modality features
        interneuron_dim: Number of inhibitory interneurons (default: target_dim)
        connection_strength: Scaling factor for disinhibition (default: 0.5)
        baseline_inhibition: Baseline inhibitory current (default: 0.2)
        **lif_params: Parameters for LIF interneurons
    """
    
    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        interneuron_dim: Optional[int] = None,
        connection_strength: float = 0.5,
        baseline_inhibition: float = 0.2,
        **lif_params
    ):
        super(DisinhibitoryCrossModal, self).__init__()
        
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.interneuron_dim = interneuron_dim or target_dim
        self.connection_strength = connection_strength
        self.baseline_inhibition = baseline_inhibition
        
        # Source → VIP interneurons (disinhibitory interneurons)
        # These are activated by the source modality
        self.source_to_vip = LIFLayer(
            in_features=source_dim,
            out_features=self.interneuron_dim,
            bias=True,
            **lif_params
        )
        
        # VIP → SST/PV interneurons (inhibitory interneurons)
        # VIP interneurons inhibit these inhibitory neurons
        # We model this as reducing inhibitory current
        self.vip_to_inhibitory = nn.Linear(
            self.interneuron_dim, target_dim, bias=False
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize disinhibitory circuit weights"""
        # VIP → Inhibitory: positive weights (more VIP activity → more disinhibition)
        nn.init.xavier_uniform_(self.vip_to_inhibitory.weight, gain=0.5)
        with torch.no_grad():
            self.vip_to_inhibitory.weight.data = torch.abs(
                self.vip_to_inhibitory.weight.data
            )
    
    def forward(
        self,
        source_spikes: torch.Tensor,
        vip_state: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, Tuple]:
        """
        Apply disinhibitory cross-modal influence
        
        Args:
            source_spikes: Spikes from source modality (batch, source_dim)
            vip_state: State of VIP interneurons from previous timestep
            
        Returns:
            disinhibitory_current: Positive current to target (reduced inhibition)
            new_vip_state: Updated VIP interneuron state
        """
        # Source activates VIP interneurons
        vip_spikes, new_vip_state = self.source_to_vip(source_spikes, vip_state)
        
        # VIP activity reduces inhibition on target
        # Higher VIP activity → more disinhibition → positive current to target
        disinhibition = self.vip_to_inhibitory(vip_spikes)
        
        # Scale by connection strength
        disinhibitory_current = disinhibition * self.connection_strength
        
        return disinhibitory_current, new_vip_state
    
    def get_inhibitory_current(
        self,
        disinhibitory_current: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate actual inhibitory current on target neurons
        
        Args:
            disinhibitory_current: Disinhibition from cross-modal circuit
            
        Returns:
            Effective inhibitory current (baseline - disinhibition)
        """
        # Baseline inhibition minus disinhibition
        inhibitory_current = self.baseline_inhibition - disinhibitory_current
        
        # Clamp to ensure inhibition doesn't become excitation
        inhibitory_current = torch.clamp(inhibitory_current, min=0.0)
        
        return -inhibitory_current  # Negative current (inhibitory)


class BidirectionalCrossModal(nn.Module):
    """
    Bidirectional cross-modal connections
    
    Implements both visual → auditory and auditory → visual connections
    Can be either excitatory-only or include disinhibition
    
    Args:
        visual_dim: Dimension of visual features
        audio_dim: Dimension of audio features
        connection_type: 'excitatory', 'disinhibitory', or 'both'
        connection_strength: Scaling factor for connections
        **kwargs: Additional parameters for connection modules
    """
    
    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        connection_type: str = 'excitatory',
        connection_strength: float = 0.3,
        **kwargs
    ):
        super(BidirectionalCrossModal, self).__init__()
        
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.connection_type = connection_type
        
        # Visual → Audio connections
        if connection_type in ['excitatory', 'both']:
            self.v2a_excitatory = ExcitatoryCrossModal(
                source_dim=visual_dim,
                target_dim=audio_dim,
                connection_strength=connection_strength
            )
        
        if connection_type in ['disinhibitory', 'both']:
            self.v2a_disinhibitory = DisinhibitoryCrossModal(
                source_dim=visual_dim,
                target_dim=audio_dim,
                connection_strength=connection_strength,
                **kwargs
            )
        
        # Audio → Visual connections
        if connection_type in ['excitatory', 'both']:
            self.a2v_excitatory = ExcitatoryCrossModal(
                source_dim=audio_dim,
                target_dim=visual_dim,
                connection_strength=connection_strength
            )
        
        if connection_type in ['disinhibitory', 'both']:
            self.a2v_disinhibitory = DisinhibitoryCrossModal(
                source_dim=audio_dim,
                target_dim=visual_dim,
                connection_strength=connection_strength,
                **kwargs
            )
    
    def forward(
        self,
        visual_spikes: torch.Tensor,
        audio_spikes: torch.Tensor,
        v2a_vip_state: Optional[Tuple] = None,
        a2v_vip_state: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple], Optional[Tuple]]:
        """
        Apply bidirectional cross-modal influences
        
        Args:
            visual_spikes: Visual feature spikes (batch, visual_dim)
            audio_spikes: Audio feature spikes (batch, audio_dim)
            v2a_vip_state: State of visual→audio VIP interneurons
            a2v_vip_state: State of audio→visual VIP interneurons
            
        Returns:
            visual_modulation: Current to add to visual pathway
            audio_modulation: Current to add to audio pathway
            new_v2a_vip_state: Updated visual→audio VIP state
            new_a2v_vip_state: Updated audio→visual VIP state
        """
        visual_modulation = 0.0
        audio_modulation = 0.0
        new_v2a_vip_state = None
        new_a2v_vip_state = None
        
        # Audio → Visual modulation
        if self.connection_type in ['excitatory', 'both']:
            visual_modulation = visual_modulation + self.a2v_excitatory(audio_spikes)
        
        if self.connection_type in ['disinhibitory', 'both']:
            a2v_disinhibition, new_a2v_vip_state = self.a2v_disinhibitory(
                audio_spikes, a2v_vip_state
            )
            visual_modulation = visual_modulation + a2v_disinhibition
        
        # Visual → Audio modulation
        if self.connection_type in ['excitatory', 'both']:
            audio_modulation = audio_modulation + self.v2a_excitatory(visual_spikes)
        
        if self.connection_type in ['disinhibitory', 'both']:
            v2a_disinhibition, new_v2a_vip_state = self.v2a_disinhibitory(
                visual_spikes, v2a_vip_state
            )
            audio_modulation = audio_modulation + v2a_disinhibition
        
        return (
            visual_modulation,
            audio_modulation,
            new_v2a_vip_state,
            new_a2v_vip_state
        )
    
    def clamp_weights(self):
        """Ensure excitatory weights remain positive"""
        if hasattr(self, 'v2a_excitatory'):
            self.v2a_excitatory.clamp_weights()
        if hasattr(self, 'a2v_excitatory'):
            self.a2v_excitatory.clamp_weights()

