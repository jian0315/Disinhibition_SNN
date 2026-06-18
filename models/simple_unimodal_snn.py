"""
Unimodal SNN with the same feature-extractor backbone as SimpleMultimodalSNN.

Architecture (matches one branch + readout of the multimodal model):
    x → LIF(hidden) → LIF(feature_dim) → LIF(num_classes)

 modality="visual"  : x is (batch, visual_input_size)
 modality="audio"   : x is (batch, audio_input_size)
"""

from __future__ import annotations

from typing import Dict, Literal

import torch
import torch.nn as nn

from .lif_neuron import LIFLayer

Modality = Literal["visual", "audio"]


class SimpleUnimodalSNN(nn.Module):
    def __init__(
        self,
        modality: Modality = "visual",
        input_size: int = 784,
        hidden_size: int = 300,
        feature_size: int = 64,
        num_classes: int = 10,
        num_timesteps: int = 20,
        **lif_params,
    ):
        super().__init__()
        if modality not in ("visual", "audio"):
            raise ValueError(f"modality must be 'visual' or 'audio', got {modality!r}")

        self.modality: Modality = modality
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.feature_size = feature_size
        self.num_classes = num_classes
        self.num_timesteps = num_timesteps

        self.layer1 = LIFLayer(
            in_features=input_size,
            out_features=hidden_size,
            **lif_params,
        )
        self.layer2 = LIFLayer(
            in_features=hidden_size,
            out_features=feature_size,
            **lif_params,
        )
        self.readout_layer = LIFLayer(
            in_features=feature_size,
            out_features=num_classes,
            **lif_params,
        )

        # Fan-in > 784 (e.g. flattened mel 4096): default Xavier(gain=2) leaves LIF currents too weak;
        # use stronger gain (~linear in n/784) + small positive bias so spikes survive early training.
        _ref = 784.0
        if float(input_size) > _ref:
            ratio = float(input_size) / _ref
            g = 2.0 * ratio
            nn.init.xavier_normal_(self.layer1.fc.weight, gain=g)
            if self.layer1.fc.bias is not None:
                nn.init.constant_(self.layer1.fc.bias, 0.03)

    def forward(
        self,
        x: torch.Tensor,
        return_spike_trains: bool = False,
    ) -> Dict[str, torch.Tensor]:
        l1_state = None
        l2_state = None
        readout_state = None
        feat_trains = []
        readout_trains = []

        for _t in range(self.num_timesteps):
            s1, l1_state = self.layer1(x, l1_state)
            s2, l2_state = self.layer2(s1, l2_state)
            ro, readout_state = self.readout_layer(s2, readout_state)
            feat_trains.append(s2)
            readout_trains.append(ro)

        feat_trains = torch.stack(feat_trains, dim=1)
        readout_trains = torch.stack(readout_trains, dim=1)

        pathway_count = feat_trains.sum().item()
        readout_count = readout_trains.sum().item()
        if self.modality == "visual":
            spike_counts = {
                "visual": pathway_count,
                "audio": 0.0,
                "readout": readout_count,
                "total": pathway_count + readout_count,
            }
        else:
            spike_counts = {
                "visual": 0.0,
                "audio": pathway_count,
                "readout": readout_count,
                "total": pathway_count + readout_count,
            }

        logits = readout_trains.sum(dim=1)
        features = feat_trains.mean(dim=1)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "features": features,
            "spike_counts": spike_counts,
        }
        if return_spike_trains:
            out["feature_spike_trains"] = feat_trains
            out["readout_spike_trains"] = readout_trains
        return out

    def clamp_weights(self) -> None:
        return None
