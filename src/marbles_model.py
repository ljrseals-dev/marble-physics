"""
Dynamics Predictor model.

Residual MLP that predicts Δstate given current state (pos, vel).
Designed as a lightweight surrogate for next-step physics; can be swapped
for a GNN when full obstacle geometry is provided as a graph.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class DynamicsPredictor(nn.Module):
    """
    Residual MLP: s_{t+1} ≈ s_t + f_θ(s_t [, a_t]).

    Args:
        state_dim: dimension of flattened state (default 4 = pos_x, pos_y, vel_x, vel_y)
        action_dim: if > 0, action is concatenated to the input
        hidden: hidden layer width
        n_layers: number of hidden layers
    """

    def __init__(
        self,
        state_dim: int = 4,
        action_dim: int = 0,
        hidden: int = 128,
        n_layers: int = 3,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        in_dim = state_dim + action_dim

        layers: list[nn.Module] = []
        layers.append(nn.Linear(in_dim, hidden))
        layers.append(nn.ReLU())
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden, hidden))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, state_dim))
        self.net = nn.Sequential(*layers)

        # Learnable residual scale (starts near identity)
        self.residual_scale = nn.Parameter(torch.ones(1))

    def forward(
        self,
        s: torch.Tensor,
        a: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            s: (B, state_dim) current state
            a: (B, action_dim) optional action
        Returns:
            predicted next state (B, state_dim)
        """
        if self.action_dim > 0:
            if a is None:
                a = torch.zeros(s.shape[0], self.action_dim, device=s.device, dtype=s.dtype)
            x = torch.cat([s, a], dim=-1)
        else:
            x = s
        delta = self.net(x)
        return s + self.residual_scale * delta

    def predict_trajectory(
        self,
        s0: torch.Tensor,
        n_steps: int,
        actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Autoregressive rollout.

        Args:
            s0: (state_dim,) or (B, state_dim)
            n_steps: number of steps
            actions: optional (n_steps, action_dim) or (B, n_steps, action_dim)
        Returns:
            trajectory of shape (n_steps+1, ...) including s0
        """
        single = s0.dim() == 1
        if single:
            s = s0.unsqueeze(0)
        else:
            s = s0

        traj = [s]
        for t in range(n_steps):
            a_t = None
            if actions is not None:
                a_t = actions[t] if actions.dim() == 2 else actions[:, t]
            s = self.forward(s, a_t)
            traj.append(s)
        out = torch.stack(traj, dim=1)  # (B, T+1, state_dim)
        if single:
            return out.squeeze(0)
        return out


def load_model(path: str, device: str = "cpu") -> DynamicsPredictor:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = DynamicsPredictor(
        state_dim=cfg.get("state_dim", 4),
        action_dim=cfg.get("action_dim", 0),
        hidden=cfg.get("hidden", 128),
        n_layers=cfg.get("n_layers", 3),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def save_model(model: DynamicsPredictor, path: str, config: Optional[dict] = None) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config
            or {
                "state_dim": model.state_dim,
                "action_dim": model.action_dim,
                "hidden": 128,
                "n_layers": 3,
            },
        },
        path,
    )
