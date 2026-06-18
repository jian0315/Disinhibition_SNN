"""
Leaky Integrate-and-Fire (LIF) Neuron Model
Implements biologically-realistic spiking neurons with surrogate gradient for backpropagation
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LIFNeuron(nn.Module):
    """
    Leaky Integrate-and-Fire neuron implementation
    
    Args:
        tau_mem: Membrane time constant (default: 20.0 ms)
        tau_syn: Synaptic time constant (default: 10.0 ms)
        v_thresh: Spike threshold voltage (default: 1.0)
        v_reset: Reset voltage after spike (default: 0.0)
        v_rest: Resting membrane potential (default: 0.0)
        refractory_period: Refractory period in timesteps (default: 2)
        surrogate_fn: Surrogate gradient function for backpropagation
    """
    
    def __init__(
        self,
        tau_mem: float = 20.0,
        tau_syn: float = 10.0,
        v_thresh: float = 1.0,
        v_reset: float = 0.0,
        v_rest: float = 0.0,
        refractory_period: int = 0,
        surrogate_fn=None,
    ):
        super(LIFNeuron, self).__init__()
        
        self.tau_mem = tau_mem
        self.tau_syn = tau_syn
        self.v_thresh = v_thresh
        self.v_reset = v_reset
        self.v_rest = v_rest
        self.refractory_period = refractory_period
        
        # Synaptic decay factor (dt=1.0): alpha_syn = exp(-1/tau_syn).
        # Membrane uses Euler integration; alpha_syn is used for the synaptic filter.
        self.register_buffer(
            "alpha_syn",
            torch.exp(torch.tensor(-1.0 / float(tau_syn), dtype=torch.float32)),
            persistent=False,
        )
        
        # Surrogate gradient function
        if surrogate_fn is None:
            from .surrogate import SuperSpike
            self.surrogate_fn = SuperSpike.apply
        else:
            self.surrogate_fn = surrogate_fn
    
    def forward(
        self,
        input_current: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass for one timestep
        
        Args:
            input_current: Input current (batch_size, num_neurons)
            state: Tuple of (v_mem, i_syn, refrac_count) from previous timestep
            
        Returns:
            spikes: Binary spike output (batch_size, num_neurons)
            new_state: Updated state tuple
        """
        device = input_current.device
        batch_size, num_neurons = input_current.shape
        
        # Initialize state if not provided
        if state is None:
            v_mem = torch.ones(batch_size, num_neurons, device=device) * self.v_rest
            i_syn = torch.zeros(batch_size, num_neurons, device=device)
            refrac_count = torch.zeros(batch_size, num_neurons, device=device)
        else:
            v_mem, i_syn, refrac_count = state
        
        # Update synaptic current with exponential decay
        i_syn = self.alpha_syn * i_syn + input_current
        
        # Update membrane potential with leak and synaptic current
        # Only update if not in refractory period
        not_refractory = (refrac_count == 0).float()
        
        dv = (-(v_mem - self.v_rest) + i_syn) / self.tau_mem
        v_mem = v_mem + dv * not_refractory
        
        # Generate spikes using surrogate gradient
        spikes = self.surrogate_fn(v_mem - self.v_thresh)
        
        # Reset membrane potential where spikes occurred
        v_mem = v_mem * (1.0 - spikes) + self.v_reset * spikes
        
        # Update refractory counter
        refrac_count = torch.clamp(refrac_count - 1, min=0)
        refrac_count = refrac_count + spikes * self.refractory_period
        
        new_state = (v_mem, i_syn, refrac_count)
        
        return spikes, new_state


class LIFLayer(nn.Module):
    """
    A layer of LIF neurons with fully connected synaptic weights
    
    Args:
        in_features: Number of input features
        out_features: Number of output neurons
        bias: Whether to include bias term (default: True)
        **lif_params: Parameters passed to LIFNeuron
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        weight_gain: float = 2.0,
        **lif_params
    ):
        super(LIFLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.weight_gain = weight_gain

        # Synaptic weights
        self.fc = nn.Linear(in_features, out_features, bias=bias)

        # LIF neuron dynamics
        self.lif = LIFNeuron(**lif_params)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_normal_(self.fc.weight, gain=self.weight_gain)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)
    
    def forward(
        self,
        input_spikes: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        extra_current: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass for one timestep
        
        Args:
            input_spikes: Input spikes (batch_size, in_features)
            state: LIF neuron state from previous timestep
            
        Returns:
            spikes: Output spikes (batch_size, out_features)
            new_state: Updated neuron state
        """
        # Apply synaptic weights
        current = self.fc(input_spikes)

        # Optional additional synaptic current (e.g. from cross-modal circuits).
        # Must be same shape as `current`: (batch, out_features).
        if extra_current is not None:
            current = current + extra_current
        
        # LIF neuron dynamics
        spikes, new_state = self.lif(current, state)
        
        return spikes, new_state
    
    def reset_state(self):
        """Reset neuron state"""
        return None


class RecurrentLIFLayer(nn.Module):
    """
    Recurrent LIF layer with both feedforward and recurrent connections
    
    Args:
        in_features: Number of input features
        hidden_features: Number of recurrent neurons
        bias: Whether to include bias term (default: True)
        **lif_params: Parameters passed to LIFNeuron
    """
    
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        bias: bool = True,
        **lif_params
    ):
        super(RecurrentLIFLayer, self).__init__()
        
        self.in_features = in_features
        self.hidden_features = hidden_features
        
        # Feedforward synaptic weights
        self.fc_input = nn.Linear(in_features, hidden_features, bias=bias)
        
        # Recurrent synaptic weights
        self.fc_recurrent = nn.Linear(hidden_features, hidden_features, bias=False)
        
        # LIF neuron dynamics
        self.lif = LIFNeuron(**lif_params)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize synaptic weights"""
        nn.init.xavier_normal_(self.fc_input.weight)
        if self.fc_input.bias is not None:
            nn.init.zeros_(self.fc_input.bias)
        
        # Initialize recurrent weights with smaller scale
        nn.init.xavier_normal_(self.fc_recurrent.weight, gain=0.5)
    
    def forward(
        self,
        input_spikes: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        prev_spikes: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass for one timestep
        
        Args:
            input_spikes: Input spikes (batch_size, in_features)
            state: LIF neuron state from previous timestep
            prev_spikes: Previous output spikes for recurrent connection
            
        Returns:
            spikes: Output spikes (batch_size, hidden_features)
            new_state: Updated neuron state
        """
        # Feedforward input
        current = self.fc_input(input_spikes)
        
        # Add recurrent input
        if prev_spikes is not None:
            current = current + self.fc_recurrent(prev_spikes)
        
        # LIF neuron dynamics
        spikes, new_state = self.lif(current, state)
        
        return spikes, new_state

