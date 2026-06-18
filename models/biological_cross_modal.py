"""
Biologically-realistic cross-modal connections with inhibitory interneurons

Implements explicit VIP and SST/PV interneuron populations with
appropriate excitatory (positive) and inhibitory (negative) weights.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, Literal
from .lif_neuron import LIFLayer, LIFNeuron

# 미사용
class BiologicalDisinhibitoryCrossModal(nn.Module):
    """
    Biologically-realistic disinhibitory circuit with explicit interneurons
    
    Circuit:
        Source → VIP (LIF, excitatory) ──┐
                                          ↓ (inhibitory, negative)
        Baseline inhibition → SST/PV (LIF) → Target (inhibitory, negative)
    
    When Source active:
        → VIP fires
        → SST/PV inhibited (less firing)
        → Target disinhibited (less inhibition)
    
    Args:
        source_dim: Source feature dimension
        target_dim: Target feature dimension
        vip_dim: Number of VIP interneurons
        sst_dim: Number of SST/PV interneurons
        connection_strength: Overall connection strength
        baseline_inhibition: Tonic inhibition level
        **lif_params: LIF neuron parameters
    """
    
    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        vip_dim: Optional[int] = None,
        sst_dim: Optional[int] = None,
        connection_strength: float = 0.5,
        baseline_inhibition: float = 0.3,
        **lif_params
    ):
        super(BiologicalDisinhibitoryCrossModal, self).__init__()
        
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.vip_dim = vip_dim or (target_dim // 2)  # Typically fewer VIP than pyramidal
        self.sst_dim = sst_dim or (target_dim // 2)  # Fewer SST than pyramidal
        self.connection_strength = connection_strength
        self.baseline_inhibition = baseline_inhibition
        
        # 1. Source → VIP (excitatory connection)
        self.source_to_vip = LIFLayer(
            in_features=source_dim,
            out_features=self.vip_dim,
            bias=True,
            **lif_params
        )
        
        # 2. SST/PV interneurons — receives pre-computed current, so use LIFNeuron directly
        # (LIFLayer would apply an extra linear transform on top of an already-computed current)
        self.sst_neuron = LIFNeuron(**lif_params)
        
        # 3. VIP → SST (inhibitory, will be negative)
        self.vip_to_sst = nn.Linear(self.vip_dim, self.sst_dim, bias=False)
        
        # 4. SST → Target (inhibitory, will be negative)
        self.sst_to_target = nn.Linear(self.sst_dim, target_dim, bias=False)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with appropriate signs"""
        # Source → VIP: excitatory (positive)
        # Already initialized by LIFLayer (Xavier), keep as is
        
        # VIP → SST: inhibitory (NEGATIVE)
        nn.init.xavier_uniform_(self.vip_to_sst.weight, gain=0.5)
        with torch.no_grad():
            self.vip_to_sst.weight.data = -torch.abs(self.vip_to_sst.weight.data)
        
        # SST → Target: inhibitory (NEGATIVE)
        nn.init.xavier_uniform_(self.sst_to_target.weight, gain=0.5)
        with torch.no_grad():
            self.sst_to_target.weight.data = -torch.abs(self.sst_to_target.weight.data)
    
    def forward(
        self,
        source_spikes: torch.Tensor,
        vip_state: Optional[Tuple] = None,
        sst_state: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, Tuple, Tuple]:
        """
        Forward pass through disinhibitory circuit
        
        Args:
            source_spikes: Spikes from source modality
            vip_state: VIP interneuron state
            sst_state: SST interneuron state
            
        Returns:
            target_current: Net current to target (disinhibition effect)
            new_vip_state: Updated VIP state
            new_sst_state: Updated SST state
        """
        batch_size = source_spikes.shape[0]
        device = source_spikes.device
        
        # 1. Source activates VIP interneurons (excitatory)
        vip_spikes, new_vip_state = self.source_to_vip(source_spikes, vip_state)
        
        # 2. VIP inhibits SST interneurons
        vip_to_sst_current = self.vip_to_sst(vip_spikes)  # Negative current
        
        # 3. SST receives baseline excitation + VIP inhibition
        # Baseline drive to keep SST active (tonic inhibition)
        baseline_drive = torch.ones(batch_size, self.sst_dim, device=device) * self.baseline_inhibition
        
        # Net input to SST = baseline - VIP inhibition
        sst_input = baseline_drive + vip_to_sst_current  # vip_to_sst_current is negative

        # SST neuron activity — current is passed directly (no extra linear transform)
        sst_spikes, new_sst_state = self.sst_neuron(sst_input, sst_state)
        
        # 4. SST inhibits target
        sst_to_target_current = self.sst_to_target(sst_spikes)  # Negative current
        
        # Scale by connection strength
        target_current = sst_to_target_current * self.connection_strength
        
        return target_current, new_vip_state, new_sst_state
    
    def clamp_weights(self):
        """Ensure inhibitory weights remain negative"""
        with torch.no_grad():
            # VIP → SST: keep negative
            self.vip_to_sst.weight.data = -torch.abs(self.vip_to_sst.weight.data)
            # SST → Target: keep negative
            self.sst_to_target.weight.data = -torch.abs(self.sst_to_target.weight.data)

# 미사용
class BiologicalBidirectionalCrossModal(nn.Module):
    """
    Bidirectional biological cross-modal connections
    
    Includes both excitatory and disinhibitory circuits with
    explicit VIP and SST interneuron populations.
    """
    
    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        connection_type: str = 'excitatory',
        connection_strength: float = 0.3,
        **kwargs
    ):
        super(BiologicalBidirectionalCrossModal, self).__init__()
        
        self.visual_dim = visual_dim
        self.audio_dim = audio_dim
        self.connection_type = connection_type
        
        # Visual → Audio connections
        if connection_type in ['excitatory', 'both']:
            from .cross_modal import ExcitatoryCrossModal
            self.v2a_excitatory = ExcitatoryCrossModal(
                source_dim=visual_dim,
                target_dim=audio_dim,
                connection_strength=connection_strength
            )
        
        if connection_type in ['disinhibitory', 'both']:
            self.v2a_disinhibitory = BiologicalDisinhibitoryCrossModal(
                source_dim=visual_dim,
                target_dim=audio_dim,
                connection_strength=connection_strength,
                **kwargs
            )
        
        # Audio → Visual connections
        if connection_type in ['excitatory', 'both']:
            from .cross_modal import ExcitatoryCrossModal
            self.a2v_excitatory = ExcitatoryCrossModal(
                source_dim=audio_dim,
                target_dim=visual_dim,
                connection_strength=connection_strength
            )
        
        if connection_type in ['disinhibitory', 'both']:
            self.a2v_disinhibitory = BiologicalDisinhibitoryCrossModal(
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
        a2v_vip_state: Optional[Tuple] = None,
        v2a_sst_state: Optional[Tuple] = None,
        a2v_sst_state: Optional[Tuple] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple], Optional[Tuple], Optional[Tuple], Optional[Tuple]]:
        """
        Apply bidirectional cross-modal influences
        
        Returns:
            visual_modulation: Current to add to visual pathway
            audio_modulation: Current to add to audio pathway
            new_v2a_vip_state, new_a2v_vip_state: VIP states
            new_v2a_sst_state, new_a2v_sst_state: SST states
        """
        visual_modulation = 0.0
        audio_modulation = 0.0
        new_v2a_vip_state = None
        new_a2v_vip_state = None
        new_v2a_sst_state = None
        new_a2v_sst_state = None
        
        # Audio → Visual modulation
        if self.connection_type in ['excitatory', 'both']:
            visual_modulation = visual_modulation + self.a2v_excitatory(audio_spikes)
        
        if self.connection_type in ['disinhibitory', 'both']:
            a2v_current, new_a2v_vip_state, new_a2v_sst_state = self.a2v_disinhibitory(
                audio_spikes, a2v_vip_state, a2v_sst_state
            )
            visual_modulation = visual_modulation + a2v_current
        
        # Visual → Audio modulation
        if self.connection_type in ['excitatory', 'both']:
            audio_modulation = audio_modulation + self.v2a_excitatory(visual_spikes)
        
        if self.connection_type in ['disinhibitory', 'both']:
            v2a_current, new_v2a_vip_state, new_v2a_sst_state = self.v2a_disinhibitory(
                visual_spikes, v2a_vip_state, v2a_sst_state
            )
            audio_modulation = audio_modulation + v2a_current
        
        return (
            visual_modulation,
            audio_modulation,
            new_v2a_vip_state,
            new_a2v_vip_state,
            new_v2a_sst_state,
            new_a2v_sst_state
        )
    
    def clamp_weights(self):
        """Ensure excitatory/inhibitory weights maintain correct signs"""
        if hasattr(self, 'v2a_excitatory'):
            self.v2a_excitatory.clamp_weights()  # Keep positive
        if hasattr(self, 'a2v_excitatory'):
            self.a2v_excitatory.clamp_weights()  # Keep positive
        if hasattr(self, 'v2a_disinhibitory'):
            self.v2a_disinhibitory.clamp_weights()  # Keep negative
        if hasattr(self, 'a2v_disinhibitory'):
            self.a2v_disinhibitory.clamp_weights()  # Keep negative

# generic disinhibitory circuit (source → target, any direction)
class DisinhibitoryCrossModal(nn.Module):
    """
    Generic disinhibitory cross-modal circuit.

    Circuit: source_l1 → VIP → (inhibits) SST → (inhibits) target_l2
    Optional direct excitation: source_l1 → target_l2

    Used for both a→v (source=audio_l1, target=visual_l2)
              and v→a (source=visual_l1, target=audio_l2).
    """

    def __init__(
        self,
        source_dim: int,
        target_dim: int,
        sst_input_dim: int,
        connection_strength: float = 0.3,
        vip_dim: Optional[int] = None,
        sst_dim: Optional[int] = None,
        use_direct_excitation: bool = True,
        use_connection_strength: bool = True,
        vip_init_gain: float = 4.0,
        vip_to_sst_inhib_gain: float = 0.001,
        vip_v_thresh: float = 0.5,
        sst_v_thresh: float = 0.5,
        **lif_params,
    ):
        super().__init__()
        self.source_dim = int(source_dim)
        self.target_dim = int(target_dim)
        self.sst_input_dim = int(sst_input_dim)
        self.connection_strength = float(connection_strength)
        self.sst_dim = int(sst_dim or target_dim)
        self.vip_dim = int(vip_dim or self.sst_dim)
        self.use_direct_excitation = bool(use_direct_excitation)
        self.use_connection_strength = bool(use_connection_strength)
        self.vip_init_gain = float(vip_init_gain)
        self.vip_to_sst_inhib_gain = float(vip_to_sst_inhib_gain)

        if self.use_direct_excitation:
            self.source_to_target_exc = nn.Linear(self.source_dim, self.target_dim, bias=False)
        self.source_to_vip_exc = nn.Linear(self.source_dim, self.vip_dim, bias=False)
        # SST는 local context(sst_input_dim)에서 흥분성 입력을 받음
        self.sst_input_to_sst_exc = nn.Linear(self.sst_input_dim, self.sst_dim, bias=False)
        self.vip_to_sst_inhib = nn.Linear(self.vip_dim, self.sst_dim, bias=False)
        self.sst_to_target_inhib = nn.Linear(self.sst_dim, self.target_dim, bias=False)

        intern_params = {k: v for k, v in lif_params.items() if k != "v_thresh"}
        self.vip_neuron = LIFNeuron(**intern_params, v_thresh=vip_v_thresh)
        self.sst_neuron = LIFNeuron(**intern_params, v_thresh=sst_v_thresh)

        self._init_weights()

    def _init_weights(self) -> None:
        if self.use_direct_excitation:
            nn.init.xavier_uniform_(self.source_to_target_exc.weight, gain=0.5)
            with torch.no_grad():
                self.source_to_target_exc.weight.data = torch.abs(self.source_to_target_exc.weight.data)

        nn.init.xavier_uniform_(self.source_to_vip_exc.weight, gain=self.vip_init_gain)
        with torch.no_grad():
            self.source_to_vip_exc.weight.data = torch.abs(self.source_to_vip_exc.weight.data)

        # SST 흥분성 입력: local context layer → SST (양수)
        nn.init.xavier_uniform_(self.sst_input_to_sst_exc.weight, gain=0.5)
        with torch.no_grad():
            self.sst_input_to_sst_exc.weight.data = torch.abs(self.sst_input_to_sst_exc.weight.data)

        nn.init.xavier_uniform_(self.vip_to_sst_inhib.weight, gain=self.vip_to_sst_inhib_gain)
        with torch.no_grad():
            self.vip_to_sst_inhib.weight.data = -torch.abs(self.vip_to_sst_inhib.weight.data)

        nn.init.xavier_uniform_(self.sst_to_target_inhib.weight, gain=0.5)
        with torch.no_grad():
            self.sst_to_target_inhib.weight.data = -torch.abs(self.sst_to_target_inhib.weight.data)

    def clamp_weights(self) -> None:
        with torch.no_grad():
            if self.use_direct_excitation:
                self.source_to_target_exc.weight.data.clamp_(min=0.0)
            self.source_to_vip_exc.weight.data.clamp_(min=0.0)
            self.sst_input_to_sst_exc.weight.data.clamp_(min=0.0)
            self.vip_to_sst_inhib.weight.data = -torch.abs(self.vip_to_sst_inhib.weight.data)
            self.sst_to_target_inhib.weight.data = -torch.abs(self.sst_to_target_inhib.weight.data)

    def forward(
        self,
        source_spikes: torch.Tensor,
        sst_input_spikes: torch.Tensor,
        vip_state=None,
        sst_state=None,
    ) -> Tuple[torch.Tensor, Optional[Tuple], Optional[Tuple], dict]:
        cs = self.connection_strength if self.use_connection_strength else 1.0

        # stage 1: source → VIP
        vip_current = self.source_to_vip_exc(source_spikes) * cs
        vip_spikes, new_vip_state = self.vip_neuron(vip_current, vip_state)

        # stage 2: SST excitatory input + VIP inhibition
        sst_exc = self.sst_input_to_sst_exc(sst_input_spikes)
        vip_inhib_current = self.vip_to_sst_inhib(vip_spikes) * cs
        sst_current = sst_exc + vip_inhib_current
        sst_spikes, new_sst_state = self.sst_neuron(sst_current, sst_state)

        # stage 3: SST → target
        target_inhib_current = self.sst_to_target_inhib(sst_spikes) * cs
        if self.use_direct_excitation:
            target_exc_current = self.source_to_target_exc(source_spikes) * cs
            extra_current = target_exc_current + target_inhib_current
        else:
            extra_current = target_inhib_current

        return extra_current, new_vip_state, new_sst_state, {"vip": vip_spikes, "sst": sst_spikes}


# disinhibition (a→v, backward compat)
class AudioToVisualDisinhibitoryCrossModal(nn.Module):
    """
    Audio -> Visual only disinhibitory circuit.

    Matches the requested motif:
      (1) Cross excitatory synapse: audio_layer1 -> visual_layer2 (positive weights)
      (2) VIP neuron layer: input = audio_layer1, output = SST inhibition (VIP->SST negative weights)
      (3) SST neuron layer: input = sst_input_source (excitation, positive weights), output = visual_layer2 inhibition (SST->visual negative weights)

    Notes on "layer2 input as SST input":
      To avoid circular dependency inside one timestep, this module expects the caller to provide
      SST input spikes for `sst_input_source="visual_layer2"` from the PREVIOUS timestep.
    """

    def __init__(
        self,
        audio_layer1_dim: int,
        visual_layer2_dim: int,
        visual_layer1_dim: int,
        connection_strength: float = 0.3,
        vip_dim: Optional[int] = None,
        sst_dim: Optional[int] = None,
        use_direct_excitation: bool = True,
        use_connection_strength: bool = True,
        vip_init_gain: float = 4.0,
        vip_to_sst_inhib_gain: float = 0.001,
        vip_v_thresh: float = 0.5,
        sst_v_thresh: float = 0.5,
        **lif_params,
    ):
        super().__init__()

        self.audio_layer1_dim = int(audio_layer1_dim)
        self.visual_layer2_dim = int(visual_layer2_dim)
        self.visual_layer1_dim = int(visual_layer1_dim)
        self.connection_strength = float(connection_strength)
        self.use_connection_strength = bool(use_connection_strength)
        self.vip_init_gain = float(vip_init_gain)
        self.vip_to_sst_inhib_gain = float(vip_to_sst_inhib_gain)

        self.sst_dim = int(sst_dim or visual_layer2_dim)
        self.vip_dim = int(vip_dim or self.sst_dim)
        self.use_direct_excitation = bool(use_direct_excitation)

        if self.use_direct_excitation:
            self.audio_to_visual_exc = nn.Linear(
                self.audio_layer1_dim, self.visual_layer2_dim, bias=False
            )
        self.audio_to_vip_exc = nn.Linear(self.audio_layer1_dim, self.vip_dim, bias=False)

        # SST: visual_layer1 → SST 흥분성 시냅스 (양수)
        self.visual_l1_to_sst_exc = nn.Linear(self.visual_layer1_dim, self.sst_dim, bias=False)
        # Inhibitory projections (negative weights)
        self.vip_to_sst_inhib = nn.Linear(self.vip_dim, self.sst_dim, bias=False)
        self.sst_to_visual_inhib = nn.Linear(self.sst_dim, self.visual_layer2_dim, bias=False)

        # VIP/SST use lower v_thresh than pyramidal neurons (interneurons are more excitable)
        intern_params = {k: v for k, v in lif_params.items() if k != "v_thresh"}
        self.vip_neuron = LIFNeuron(**intern_params, v_thresh=vip_v_thresh)
        self.sst_neuron = LIFNeuron(**intern_params, v_thresh=sst_v_thresh)

        self._init_weights()

    def _init_weights(self) -> None:
        # Xavier는 양/음 대칭 분포 → abs()로 흥분성 부호(양수) 보장
        # gain=0.5: 기본값(1.0)보다 작게 → 첫 타임스텝 발화 폭발 방지
        if self.use_direct_excitation:
            nn.init.xavier_uniform_(self.audio_to_visual_exc.weight, gain=0.5)
            with torch.no_grad():
                self.audio_to_visual_exc.weight.data = torch.abs(
                    self.audio_to_visual_exc.weight.data
                )

        # vip_init_gain: 오디오가 sparse할수록 더 큰 값 필요 (기본 4.0)
        nn.init.xavier_uniform_(self.audio_to_vip_exc.weight, gain=self.vip_init_gain)
        with torch.no_grad():
            self.audio_to_vip_exc.weight.data = torch.abs(self.audio_to_vip_exc.weight.data)

        # visual_layer1 → SST 흥분성 (양수)
        nn.init.xavier_uniform_(self.visual_l1_to_sst_exc.weight, gain=0.5)
        with torch.no_grad():
            self.visual_l1_to_sst_exc.weight.data = torch.abs(self.visual_l1_to_sst_exc.weight.data)

        nn.init.xavier_uniform_(self.vip_to_sst_inhib.weight, gain=self.vip_to_sst_inhib_gain)
        with torch.no_grad():
            self.vip_to_sst_inhib.weight.data = -torch.abs(self.vip_to_sst_inhib.weight.data)

        nn.init.xavier_uniform_(self.sst_to_visual_inhib.weight, gain=0.5)
        with torch.no_grad():
            self.sst_to_visual_inhib.weight.data = -torch.abs(self.sst_to_visual_inhib.weight.data)

    def clamp_weights(self) -> None:
        with torch.no_grad():
            if self.use_direct_excitation:
                self.audio_to_visual_exc.weight.data.clamp_(min=0.0)
            self.audio_to_vip_exc.weight.data.clamp_(min=0.0)
            self.visual_l1_to_sst_exc.weight.data.clamp_(min=0.0)
            self.vip_to_sst_inhib.weight.data = -torch.abs(self.vip_to_sst_inhib.weight.data)
            self.sst_to_visual_inhib.weight.data = -torch.abs(self.sst_to_visual_inhib.weight.data)

    def forward(
        self,
        audio_layer1_spikes: torch.Tensor,    # (batch, audio_layer1_dim)
        visual_layer1_spikes: torch.Tensor,   # (batch, visual_layer1_dim) — SST 흥분성 입력
        vip_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        sst_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple], Optional[Tuple], dict]:
        """
        Returns:
          extra_current_to_visual_layer2: (batch, visual_layer2_dim)
          new_vip_state, new_sst_state, interneuron_spikes
        """
        # (1) VIP: audio_layer1 → VIP (흥분성)
        vip_current = self.audio_to_vip_exc(audio_layer1_spikes)
        vip_spikes, new_vip_state = self.vip_neuron(vip_current, vip_state)

        # (2) SST: visual_layer1 흥분성 입력 + VIP 억제
        # 오디오↑ → VIP↑ → vip_inhib_current(음수)↑ → sst_current↓ → SST 발화↓ = 탈억제
        sst_exc = self.visual_l1_to_sst_exc(visual_layer1_spikes)
        vip_inhib_current = self.vip_to_sst_inhib(vip_spikes)
        sst_current = sst_exc + vip_inhib_current
        sst_spikes, new_sst_state = self.sst_neuron(sst_current, sst_state)

        # (3) visual_layer2 주입: SST 억제 (+ 직접 흥분 옵션)
        # SST 발화↓ → visual_inhib_current(음수) 절댓값↓ → visual 덜 억제됨 = 탈억제(disinhibition)
        cs = self.connection_strength if self.use_connection_strength else 1.0
        visual_inhib_current = self.sst_to_visual_inhib(sst_spikes)  # I_inhib = W_sst2vis · s_sst (음수)
        if self.use_direct_excitation:
            visual_exc_current = self.audio_to_visual_exc(audio_layer1_spikes)  # I_exc = W_a2vis · s_audio (양수)
            # 탈억제(음수 방향 완화) + 직접 흥분(양수) 합산 후 최종 스케일
            extra_current_to_visual_layer2 = (visual_exc_current + visual_inhib_current) * cs
        else:
            extra_current_to_visual_layer2 = visual_inhib_current * cs

        interneuron_spikes = {"vip": vip_spikes, "sst": sst_spikes}
        return extra_current_to_visual_layer2, new_vip_state, new_sst_state, interneuron_spikes

# none
class AudioToVisualExcitatoryCrossModal(nn.Module):
    """Audio_layer1 -> Visual_layer2 only excitatory synapse (positive weights)."""

    def __init__(
        self,
        audio_layer1_dim: int,
        visual_layer2_dim: int,
        connection_strength: float = 0.3,
        use_connection_strength: bool = True,
        **lif_params,
    ):
        super().__init__()
        self.audio_to_visual_exc = nn.Linear(
            int(audio_layer1_dim), int(visual_layer2_dim), bias=False
        )
        self.connection_strength = float(connection_strength)
        self.use_connection_strength = bool(use_connection_strength)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.audio_to_visual_exc.weight, gain=0.5)
        with torch.no_grad():
            self.audio_to_visual_exc.weight.data = torch.abs(self.audio_to_visual_exc.weight.data)

    def clamp_weights(self) -> None:
        with torch.no_grad():
            self.audio_to_visual_exc.weight.data.clamp_(min=0.0)

    def forward(
        self,
        audio_layer1_spikes: torch.Tensor,
        sst_input_spikes: Optional[torch.Tensor] = None,
        vip_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        sst_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple], Optional[Tuple], dict]:
        cs = self.connection_strength if self.use_connection_strength else 1.0
        extra_current = self.audio_to_visual_exc(audio_layer1_spikes) * cs
        return extra_current, vip_state, sst_state, {}

