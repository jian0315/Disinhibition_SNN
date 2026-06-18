"""
Simplified Multimodal SNN Architecture

All neurons are LIF (Leaky Integrate-and-Fire)
Direct current input (no Poisson encoding)
Simple and clean structure for cross-modal connection experiments
"""

import math
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple
from .lif_neuron import LIFLayer


class SimpleMultimodalSNN(nn.Module):
    """
    Simplified multimodal spiking neural network
    
    Architecture:
        Visual: 784 → LIF(300) → LIF(64)
        Audio:  mel → LIF(300) → LIF(64)
        Fusion: ADD(64, 64) → LIF(10)
        
    All layers use LIF neurons
    Input is fed as direct current at each timestep (no encoding)
    
    Args:
        visual_input_size: Visual input dimension (default: 784)
        audio_input_size: Audio input dimension (mel features)
        hidden_size: Hidden layer size (default: 300)
        feature_size: Feature layer size (default: 64)
        num_classes: Number of output classes (default: 10)
        cross_modal_type: Cross-modal connection type
            - 'none': No cross-modal connections (baseline)
            - 'excitatory': Excitatory connections
            - 'disinhibitory': Disinhibitory connections
            - 'both': Both types
        connection_strength: Strength of cross-modal connections
        num_timesteps: Number of simulation timesteps
        **lif_params: LIF neuron parameters (tau_mem, tau_syn, v_thresh)
    """
    
    def __init__(
        self,
        visual_input_size: int = 784,
        audio_input_size: int = 40,
        hidden_size: int = 300,
        feature_size: int = 64,
        num_classes: int = 10,
        cross_modal_type: str = 'none',
        connection_strength: float = 0.3,
        num_timesteps: int = 20,
        input_encoding: str = "direct",  # "direct" | "poisson" | "ttfs"
        sst_input_source: str = "visual_layer1",  # 하위 호환 유지용
        use_direct_excitation: bool = True,
        use_connection_strength: bool = True,
        vip_init_gain: float = 4.0,
        vip_to_sst_inhib_gain: float = 0.001,
        vip_v_thresh: float = 0.5,
        sst_v_thresh: float = 0.5,
        visual_l1_v_thresh: float = None,   # None이면 lif_params의 v_thresh 사용
        lif_weight_gain: float = 2.0,
        # a→v 회로 레이어 선택 (cross_modal_type='disinhibitory'일 때만 적용)
        dis_vip_source: str = "audio_l1",   # VIP 입력: "audio_l1" | "audio_l2"
        dis_target: str = "visual_l2",       # 억제 대상: "visual_l2" | "visual_l1"
        poisson_audio_gain: float = 1.0,     # Poisson 인코딩 시 오디오 입력 스케일 (>1이면 발화율 증가)
        poisson_visual_gain: float = 1.0,    # Poisson 인코딩 시 시각 입력 스케일
        **lif_params
    ):
        super(SimpleMultimodalSNN, self).__init__()
        
        self.visual_input_size = visual_input_size
        self.audio_input_size = audio_input_size
        self.hidden_size = hidden_size
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.cross_modal_type = cross_modal_type
        self.connection_strength = connection_strength
        self.num_timesteps = num_timesteps
        self.input_encoding = input_encoding
        self.sst_input_source = sst_input_source
        self.dis_vip_source = dis_vip_source
        self.dis_target = dis_target
        self.poisson_audio_gain = poisson_audio_gain
        self.poisson_visual_gain = poisson_visual_gain
        
        # Visual pathway (all LIF)
        _vis_l1_params = {**lif_params}
        if visual_l1_v_thresh is not None:
            _vis_l1_params["v_thresh"] = visual_l1_v_thresh
        self.visual_layer1 = LIFLayer(
            in_features=visual_input_size,
            out_features=hidden_size,
            weight_gain=lif_weight_gain,
            **_vis_l1_params
        )
        self.visual_layer2 = LIFLayer(
            in_features=hidden_size,
            out_features=feature_size,
            weight_gain=lif_weight_gain,
            **lif_params
        )

        # Audio pathway (all LIF)
        self.audio_layer1 = LIFLayer(
            in_features=audio_input_size,
            out_features=hidden_size,
            weight_gain=lif_weight_gain,
            **lif_params
        )
        self.audio_layer2 = LIFLayer(
            in_features=hidden_size,
            out_features=feature_size,
            weight_gain=lif_weight_gain,
            **lif_params
        )
        
        # Cross-modal connections
        # cross_modal     : a→v circuit (audio_l1 → visual_l2)
        # cross_modal_v2a : v→a circuit (visual_l1 → audio_l2)
        _dis_kwargs = dict(
            connection_strength=connection_strength,
            use_direct_excitation=use_direct_excitation,
            use_connection_strength=use_connection_strength,
            vip_init_gain=vip_init_gain,
            vip_to_sst_inhib_gain=vip_to_sst_inhib_gain,
            vip_v_thresh=vip_v_thresh,
            sst_v_thresh=sst_v_thresh,
            **lif_params,
        )
        if cross_modal_type == "none":
            self.cross_modal = None
            self.cross_modal_v2a = None
        elif cross_modal_type == "excitatory":
            from .biological_cross_modal import AudioToVisualExcitatoryCrossModal
            self.cross_modal = AudioToVisualExcitatoryCrossModal(
                audio_layer1_dim=hidden_size,
                visual_layer2_dim=feature_size,
                connection_strength=connection_strength,
                use_connection_strength=use_connection_strength,
            )
            self.cross_modal_v2a = None
        elif cross_modal_type == "disinhibitory":
            from .biological_cross_modal import DisinhibitoryCrossModal
            _src_dim = feature_size if dis_vip_source == "audio_l2" else hidden_size
            _tgt_dim = hidden_size if dis_target == "visual_l1" else feature_size
            # SST: visual_layer1(hidden_size)에서 흥분성 입력
            self.cross_modal = DisinhibitoryCrossModal(
                source_dim=_src_dim,
                target_dim=_tgt_dim,
                sst_input_dim=hidden_size,
                **_dis_kwargs,
            )
            self.cross_modal_v2a = None
        elif cross_modal_type == "v2a":
            from .biological_cross_modal import DisinhibitoryCrossModal
            self.cross_modal = None
            # v→a 회로: SST는 audio_layer1(hidden_size)에서 흥분성 입력
            self.cross_modal_v2a = DisinhibitoryCrossModal(
                source_dim=hidden_size,   # visual_l1
                target_dim=feature_size,  # audio_l2
                sst_input_dim=hidden_size,
                **_dis_kwargs,
            )
        elif cross_modal_type == "both":
            from .biological_cross_modal import AudioToVisualDisinhibitoryCrossModal, DisinhibitoryCrossModal
            self.cross_modal = AudioToVisualDisinhibitoryCrossModal(
                audio_layer1_dim=hidden_size,
                visual_layer2_dim=feature_size,
                visual_layer1_dim=hidden_size,
                **_dis_kwargs,
            )
            # v→a 회로: SST는 audio_layer1(hidden_size)에서 흥분성 입력
            self.cross_modal_v2a = DisinhibitoryCrossModal(
                source_dim=hidden_size,   # visual_l1
                target_dim=feature_size,  # audio_l2
                sst_input_dim=hidden_size,
                **_dis_kwargs,
            )
        else:
            raise ValueError(f"Unknown cross_modal_type={cross_modal_type!r}")
        
        # Readout layer (LIF)
        self.readout_layer = LIFLayer(
            in_features=feature_size,
            out_features=num_classes,
            weight_gain=lif_weight_gain,
            **lif_params
        )

        # Auxiliary audio readout — audio_l2 → 10 classes, aux_loss_weight * CrossEntropy로 학습
        # 시각이 fusion을 지배할 때 오디오 pathway에 gradient가 흐르지 않는 문제 방지
        self.audio_readout = LIFLayer(
            in_features=feature_size,
            out_features=num_classes,
            weight_gain=lif_weight_gain,
            **lif_params
        )

        # audio_layer1: mel 스펙트로그램은 sparse해서 기본 gain보다 높은 값 필요.
        # lif_weight_gain 기준으로 2.5배 적용 (default 2.0 → 5.0 유지)
        if float(audio_input_size) > 784.0:
            nn.init.xavier_normal_(self.audio_layer1.fc.weight, gain=lif_weight_gain * 2.5)
            if self.audio_layer1.fc.bias is not None:
                if cross_modal_type in ("disinhibitory", "both") or \
                   (cross_modal_type == "disinhibitory" and dis_vip_source == "audio_l2"):
                    # a→v 회로가 있을 때 freeze: audio_l1 bias가 학습되면
                    # audio=0에도 audio_l1(→l2) tonic 발화 → VIP tonic → SST 침묵.
                    nn.init.constant_(self.audio_layer1.fc.bias, 0.0)
                    self.audio_layer1.fc.bias.requires_grad_(False)
                else:
                    nn.init.constant_(self.audio_layer1.fc.bias, 0.05)


    def forward(
        self,
        visual_input: torch.Tensor,
        audio_input: torch.Tensor,
        return_spike_trains: bool = False,
        debug_log: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through simplified multimodal SNN
        
        Args:
            visual_input: Visual input (batch, visual_input_size)
            audio_input: Audio input (batch, audio_input_size)
            return_spike_trains: Whether to return spike trains
            
        Returns:
            Dictionary with outputs and metrics
        """
        batch_size = visual_input.shape[0]
        device = visual_input.device
        
        # Initialize states
        visual_l1_state = None
        visual_l2_state = None
        audio_l1_state = None
        audio_l2_state = None
        readout_state = None
        audio_readout_state = None

        # Cross-modal states: a→v and v→a circuits
        vip_state = None
        sst_state = None
        vip_v2a_state = None
        sst_v2a_state = None

        # SST 흥분성 입력: 이전 타임스텝 visual_l1 스파이크 (시냅스 지연)
        prev_visual_l1_spikes = torch.zeros(
            visual_input.shape[0], self.hidden_size, device=device
        )

        # Storage
        visual_l1_spike_trains = []
        visual_spike_trains = []
        audio_l1_spike_trains = []
        audio_spike_trains = []
        readout_spike_trains = []
        audio_readout_spike_trains = []
        vip_spike_trains = []
        sst_spike_trains = []
        vip_v2a_spike_trains = []
        sst_v2a_spike_trains = []

        # TTFS: 입력값이 클수록 일찍 발화 (값 → 발화 타임스텝 변환)
        if self.input_encoding == "ttfs":
            T = self.num_timesteps
            t_idx = torch.arange(T, device=device).view(T, 1, 1)
            vis_spike_times = ((1.0 - visual_input.clamp(0, 1)) * T).long().clamp(0, T - 1)
            aud_spike_times = ((1.0 - audio_input.clamp(0, 1)) * T).long().clamp(0, T - 1)
            vis_ttfs = (t_idx == vis_spike_times.unsqueeze(0)).float()  # (T, batch, vis_dim)
            aud_ttfs = (t_idx == aud_spike_times.unsqueeze(0)).float()  # (T, batch, aud_dim)

        if debug_log:
            print(f"\n[DEBUG] forward() — encoding={self.input_encoding}  "
                  f"cross_modal={self.cross_modal_type}  T={self.num_timesteps}")
            if self.input_encoding == "poisson":
                print(f"[DEBUG] input stats: vis mean={visual_input.mean():.4f} "
                      f"(×{self.poisson_visual_gain} → {visual_input.mean()*self.poisson_visual_gain:.4f}) "
                      f"aud mean={audio_input.mean():.4f} "
                      f"(×{self.poisson_audio_gain} → {audio_input.mean()*self.poisson_audio_gain:.4f}) "
                      f"(Poisson: bernoulli-sampled each timestep)")
            print(f"{'t':>4}  {'prev_vl1':>9}  {'vis_in':>8}  {'aud_in':>8}  "
                  f"{'al1':>7}  {'vl1':>7}  {'vip':>7}  {'sst':>7}  "
                  f"{'vl2':>7}  {'al2':>7}  {'out':>7}")

        # Simulate over timesteps
        for t in range(self.num_timesteps):
            if self.input_encoding == "poisson":
                vis_in = torch.bernoulli((visual_input * self.poisson_visual_gain).clamp(0, 1))
                aud_in = torch.bernoulli((audio_input * self.poisson_audio_gain).clamp(0, 1))
            elif self.input_encoding == "ttfs":
                vis_in = vis_ttfs[t]
                aud_in = aud_ttfs[t]
            else:
                vis_in = visual_input
                aud_in = audio_input

            _dbg_prev_vl1 = prev_visual_l1_spikes.mean().item() if debug_log else 0.0

            # ── l1 layers ──────────────────────────────────────────────
            audio_l1_spikes, audio_l1_state = self.audio_layer1(aud_in, audio_l1_state)

            # dis_vip_source=="audio_l2": audio_l2를 먼저 계산해야 VIP에 전달 가능
            audio_l2_early = None
            if self.dis_vip_source == "audio_l2" and self.cross_modal is not None:
                audio_l2_early, audio_l2_state = self.audio_layer2(audio_l1_spikes, audio_l2_state)

            # ── a→v cross-modal ────────────────────────────────────────
            extra_current_to_visual_l1 = None
            extra_current_to_visual_l2 = None
            _dbg_vip = _dbg_sst = float("nan")
            if self.cross_modal is not None:
                _vip_src = audio_l2_early if self.dis_vip_source == "audio_l2" else audio_l1_spikes
                _extra, vip_state, sst_state, _intern = self.cross_modal(
                    _vip_src, prev_visual_l1_spikes, vip_state, sst_state
                )
                if "vip" in _intern:
                    vip_spike_trains.append(_intern["vip"])
                    if debug_log: _dbg_vip = _intern["vip"].mean().item()
                if "sst" in _intern:
                    sst_spike_trains.append(_intern["sst"])
                    if debug_log: _dbg_sst = _intern["sst"].mean().item()
                if self.dis_target == "visual_l1":
                    extra_current_to_visual_l1 = _extra
                else:
                    extra_current_to_visual_l2 = _extra

            # ── visual pathway ─────────────────────────────────────────
            # dis_target=="visual_l1": visual_l1에 injection (먼저 실행)
            visual_l1_spikes, visual_l1_state = self.visual_layer1(
                vis_in, visual_l1_state,
                extra_current=extra_current_to_visual_l1,
            )

            # v→a: visual_l1 → extra current → audio_l2
            # SST 입력: audio_l1 스파이크 (audio cortex local context, 동일 타임스텝)
            extra_current_to_audio_l2 = None
            if self.cross_modal_v2a is not None:
                extra_current_to_audio_l2, vip_v2a_state, sst_v2a_state, _intern_v2a = self.cross_modal_v2a(
                    visual_l1_spikes, audio_l1_spikes, vip_v2a_state, sst_v2a_state
                )
                if "vip" in _intern_v2a: vip_v2a_spike_trains.append(_intern_v2a["vip"])
                if "sst" in _intern_v2a: sst_v2a_spike_trains.append(_intern_v2a["sst"])

            # dis_target=="visual_l2": visual_l2에 injection
            visual_l2_spikes, visual_l2_state = self.visual_layer2(
                visual_l1_spikes, visual_l2_state,
                extra_current=extra_current_to_visual_l2,
            )

            # Audio layer2 (audio_l2_early로 이미 계산한 경우 재사용)
            if audio_l2_early is not None and extra_current_to_audio_l2 is None:
                audio_l2_spikes = audio_l2_early
            else:
                audio_l2_spikes, audio_l2_state = self.audio_layer2(
                    audio_l1_spikes, audio_l2_state,
                    extra_current=extra_current_to_audio_l2,
                )

            # Fusion: ADD — concatenate 대신 add로 차원 유지 (readout 입력 feature_size=64 고정)
            fused_features = visual_l2_spikes + audio_l2_spikes

            # Readout layer (LIF)
            readout_spikes, readout_state = self.readout_layer(
                fused_features, readout_state
            )

            # Auxiliary audio readout — direct classification from audio_l2 only
            audio_readout_spikes, audio_readout_state = self.audio_readout(
                audio_l2_spikes, audio_readout_state
            )

            if debug_log:
                _note = " <-- prev_vis_l1=ZEROS (SST has no visual info at t=0!)" if t == 0 else ""
                _vip_str = f"{_dbg_vip:7.4f}" if not math.isnan(_dbg_vip) else "    n/a"
                _sst_str = f"{_dbg_sst:7.4f}" if not math.isnan(_dbg_sst) else "    n/a"
                print(
                    f"{t:>4}  {_dbg_prev_vl1:9.4f}  {vis_in.mean():8.4f}  {aud_in.mean():8.4f}  "
                    f"{audio_l1_spikes.mean():7.4f}  {visual_l1_spikes.mean():7.4f}  "
                    f"{_vip_str}  {_sst_str}  "
                    f"{visual_l2_spikes.mean():7.4f}  {audio_l2_spikes.mean():7.4f}  "
                    f"{readout_spikes.mean():7.4f}{_note}"
                )

            # SST 흥분성 입력 갱신 (다음 타임스텝에서 사용)
            prev_visual_l1_spikes = visual_l1_spikes

            # Store spike trains
            visual_l1_spike_trains.append(visual_l1_spikes)
            visual_spike_trains.append(visual_l2_spikes)
            audio_l1_spike_trains.append(audio_l1_spikes)
            audio_spike_trains.append(audio_l2_spikes)
            readout_spike_trains.append(readout_spikes)
            audio_readout_spike_trains.append(audio_readout_spikes)

        
        # Stack spike trains: (batch, time, neurons)
        visual_l1_spike_trains = torch.stack(visual_l1_spike_trains, dim=1)  # (batch, time, 300)
        visual_spike_trains = torch.stack(visual_spike_trains, dim=1)         # (batch, time, 64)
        audio_l1_spike_trains = torch.stack(audio_l1_spike_trains, dim=1)    # (batch, time, 300)
        audio_spike_trains = torch.stack(audio_spike_trains, dim=1)           # (batch, time, 64)
        readout_spike_trains = torch.stack(readout_spike_trains, dim=1)       # (batch, time, 10)
        if vip_spike_trains:
            vip_spike_trains = torch.stack(vip_spike_trains, dim=1)
            sst_spike_trains = torch.stack(sst_spike_trains, dim=1)
        else:
            vip_spike_trains = None
            sst_spike_trains = None

        if vip_v2a_spike_trains:
            vip_v2a_spike_trains = torch.stack(vip_v2a_spike_trains, dim=1)
            sst_v2a_spike_trains = torch.stack(sst_v2a_spike_trains, dim=1)
        else:
            vip_v2a_spike_trains = None
            sst_v2a_spike_trains = None

        # Calculate spike counts (layer2 only, for backward compatibility)
        visual_l1_spike_count = visual_l1_spike_trains.sum().item()
        visual_spike_count = visual_spike_trains.sum().item()
        audio_l1_spike_count = audio_l1_spike_trains.sum().item()
        audio_spike_count = audio_spike_trains.sum().item()
        readout_spike_count = readout_spike_trains.sum().item()

        # per_neuron: avg firing rate per neuron per timestep (across samples in batch)
        _denom_h = batch_size * self.hidden_size * self.num_timesteps
        _denom_f = batch_size * self.feature_size * self.num_timesteps
        _denom_c = batch_size * self.num_classes * self.num_timesteps
        spike_counts = {
            'visual_l1': visual_l1_spike_count,
            'visual': visual_spike_count,
            'audio_l1': audio_l1_spike_count,
            'audio': audio_spike_count,
            'readout': readout_spike_count,
            'total': visual_l1_spike_count + visual_spike_count + audio_l1_spike_count + audio_spike_count + readout_spike_count,
            # per-neuron firing rates (spikes / neuron / timestep, averaged across batch)
            'visual_l1_per_neuron': visual_l1_spike_count / _denom_h,
            'visual_per_neuron': visual_spike_count / _denom_f,
            'audio_l1_per_neuron': audio_l1_spike_count / _denom_h,
            'audio_per_neuron': audio_spike_count / _denom_f,
            'readout_per_neuron': readout_spike_count / _denom_c,
        }
        
        # 클래스별 누적 스파이크 수 = 분류 점수 (rate coding)
        # dim=1: 타임스텝 방향 합산 → (batch, 10)
        logits = readout_spike_trains.sum(dim=1)  # (batch, num_classes)
        audio_readout_spike_trains = torch.stack(audio_readout_spike_trains, dim=1)
        audio_logits = audio_readout_spike_trains.sum(dim=1)  # (batch, num_classes)

        # Aggregate features (mean firing rate)
        visual_features = visual_spike_trains.mean(dim=1)  # (batch, 64)
        audio_features = audio_spike_trains.mean(dim=1)    # (batch, 64)

        # Prepare output
        output = {
            'logits': logits,
            'audio_logits': audio_logits,
            'visual_features': visual_features,
            'audio_features': audio_features,
            'spike_counts': spike_counts
        }

        # vip/sst_mean_rate: differentiable tensors for auxiliary losses.
        # For 'both', average across both circuits so aux losses apply to all active VIP/SST.
        vip_rates = [t.mean() for t in [vip_spike_trains, vip_v2a_spike_trains] if t is not None]
        sst_rates = [t.mean() for t in [sst_spike_trains, sst_v2a_spike_trains] if t is not None]
        if vip_rates:
            output['vip_mean_rate'] = torch.stack(vip_rates).mean()
            output['sst_mean_rate'] = torch.stack(sst_rates).mean()
        
        if return_spike_trains:
            output['visual_l1_spike_trains'] = visual_l1_spike_trains
            output['visual_spike_trains'] = visual_spike_trains
            output['audio_l1_spike_trains'] = audio_l1_spike_trains
            output['audio_spike_trains'] = audio_spike_trains
            output['readout_spike_trains'] = readout_spike_trains
            if vip_spike_trains is not None:
                output['vip_spike_trains'] = vip_spike_trains
                output['sst_spike_trains'] = sst_spike_trains
            if vip_v2a_spike_trains is not None:
                output['vip_v2a_spike_trains'] = vip_v2a_spike_trains
                output['sst_v2a_spike_trains'] = sst_v2a_spike_trains

        return output

    def clamp_weights(self):
        """Ensure excitatory weights remain positive"""
        if self.cross_modal is not None:
            self.cross_modal.clamp_weights()
        if self.cross_modal_v2a is not None:
            self.cross_modal_v2a.clamp_weights()

