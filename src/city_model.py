"""Scene-conditioned marble dynamics model for City of the Eye."""
from __future__ import annotations

import torch
from torch import nn


class CityDynamicsPredictor(nn.Module):
    """Predict next [x, y, vx, vy] from state, force action and nearby geometry.

    Context is a fixed-length list of nearest [dx, dy, bounding_radius] triples.
    It is a learned surrogate, not a replacement for the deterministic simulator.
    """

    def __init__(self, context_items: int = 8, hidden: int = 256, n_layers: int = 4):
        super().__init__()
        if context_items <= 0 or hidden <= 0 or n_layers <= 0:
            raise ValueError("model dimensions must be positive")
        self.context_items = context_items
        self.context_dim = context_items * 3
        dims = [4 + 2 + self.context_dim] + [hidden] * n_layers + [4]
        layers = []
        for left, right in zip(dims[:-2], dims[1:-1]):
            layers.extend((nn.Linear(left, right), nn.SiLU()))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, action: torch.Tensor, context: torch.Tensor):
        if context.shape[-1] != self.context_dim:
            raise ValueError(f"context must have {self.context_dim} features")
        if state.shape[-1] != 4 or action.shape[-1] != 2:
            raise ValueError("state/action dimensions must be 4/2")
        return state + self.net(torch.cat((state, action, context), dim=-1))
