"""
Preference optimization utilities adapted for trajectory ranking.

Implements lightweight DPO / IPO / KTO-style updates on the dynamics model
using ranked pairs of predicted trajectories (preferred = lower MSE to
environment or closer to target).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .marbles_model import DynamicsPredictor


@dataclass
class PreferencePair:
    s: torch.Tensor          # (state_dim,)
    y_w: torch.Tensor        # preferred next-state (state_dim,)
    y_l: torch.Tensor        # dispreferred next-state (state_dim,)


def dpo_loss(
    model: DynamicsPredictor,
    ref_model: DynamicsPredictor,
    pair: PreferencePair,
    beta: float = 0.1,
) -> torch.Tensor:
    """
    DPO-style loss treating next-state prediction as the "completion".
    We use negative MSE as implicit log-prob proxy.
    """
    # Implicit rewards = -MSE
    pred_w = model(pair.s.unsqueeze(0)).squeeze(0)
    pred_l = model(pair.s.unsqueeze(0)).squeeze(0)  # same conditioning
    # For next-state ranking we compare how close each target is under the model
    # Here y_w / y_l are the two candidate next states.
    logp_w = -F.mse_loss(model(pair.s.unsqueeze(0)).squeeze(0), pair.y_w, reduction="sum")
    logp_l = -F.mse_loss(model(pair.s.unsqueeze(0)).squeeze(0), pair.y_l, reduction="sum")
    with torch.no_grad():
        ref_logp_w = -F.mse_loss(ref_model(pair.s.unsqueeze(0)).squeeze(0), pair.y_w, reduction="sum")
        ref_logp_l = -F.mse_loss(ref_model(pair.s.unsqueeze(0)).squeeze(0), pair.y_l, reduction="sum")

    logits = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    return -F.logsigmoid(logits)


def ipo_loss(
    model: DynamicsPredictor,
    ref_model: DynamicsPredictor,
    pair: PreferencePair,
    beta: float = 0.1,
) -> torch.Tensor:
    """IPO squared loss with target margin 1/(2β)."""
    logp_w = -F.mse_loss(model(pair.s.unsqueeze(0)).squeeze(0), pair.y_w, reduction="sum")
    logp_l = -F.mse_loss(model(pair.s.unsqueeze(0)).squeeze(0), pair.y_l, reduction="sum")
    with torch.no_grad():
        ref_logp_w = -F.mse_loss(ref_model(pair.s.unsqueeze(0)).squeeze(0), pair.y_w, reduction="sum")
        ref_logp_l = -F.mse_loss(ref_model(pair.s.unsqueeze(0)).squeeze(0), pair.y_l, reduction="sum")
    diff = (logp_w - ref_logp_w) - (logp_l - ref_logp_l)
    return (diff - 1.0 / (2.0 * beta)) ** 2


def kto_loss(
    model: DynamicsPredictor,
    ref_model: DynamicsPredictor,
    s: torch.Tensor,
    y: torch.Tensor,
    desirable: bool,
    beta: float = 0.1,
    kl_ref: float = 0.0,
) -> torch.Tensor:
    """KTO-style loss for a single labeled transition."""
    logp = -F.mse_loss(model(s.unsqueeze(0)).squeeze(0), y, reduction="sum")
    with torch.no_grad():
        ref_logp = -F.mse_loss(ref_model(s.unsqueeze(0)).squeeze(0), y, reduction="sum")
    # Implicit reward relative to reference point
    r = beta * (logp - ref_logp - kl_ref)
    if desirable:
        return 1.0 - F.sigmoid(r)
    return 1.0 - F.sigmoid(-r)


def build_preference_pairs_from_env(
    model: DynamicsPredictor,
    n_pairs: int = 256,
    device: str = "cpu",
    seed: int = 0,
) -> List[PreferencePair]:
    """
    Construct preference pairs by comparing model prediction vs. a
    noise-perturbed prediction against the true environment next state.
    The candidate closer (in L2) to the true next state is preferred.
    """
    from .marbles_env import MarbleMaze, state_to_vector

    rng = np.random.default_rng(seed)
    pairs: List[PreferencePair] = []
    model.eval()
    env = MarbleMaze(n_obstacles=10, seed=seed)

    for i in range(n_pairs):
        env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        s_dict = env.get_state()
        s_vec = state_to_vector(s_dict)
        s_t = torch.from_numpy(s_vec).float().to(device)

        # True next
        true_next = env.step(None)
        y_true = torch.from_numpy(state_to_vector(true_next)).float().to(device)

        with torch.no_grad():
            y_pred = model(s_t.unsqueeze(0)).squeeze(0)
        # Noisy alternative
        noise = torch.randn_like(y_pred) * 0.3
        y_noise = y_pred + noise

        d_pred = float(torch.norm(y_pred - y_true))
        d_noise = float(torch.norm(y_noise - y_true))
        if d_pred <= d_noise:
            y_w, y_l = y_pred.detach(), y_noise.detach()
        else:
            y_w, y_l = y_noise.detach(), y_pred.detach()

        pairs.append(PreferencePair(s=s_t.detach(), y_w=y_w, y_l=y_l))
    return pairs


def run_preference_step(
    model: DynamicsPredictor,
    ref_model: DynamicsPredictor,
    pairs: List[PreferencePair],
    plan: str = "dpo",
    beta: float = 0.1,
    lr: float = 1e-4,
) -> float:
    """One optimization epoch over preference pairs. Returns mean loss."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    total = 0.0
    for pair in pairs:
        if plan == "ipo":
            loss = ipo_loss(model, ref_model, pair, beta=beta)
        else:
            loss = dpo_loss(model, ref_model, pair, beta=beta)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += float(loss.item())
    return total / max(len(pairs), 1)
