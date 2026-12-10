"""
Physics-specific evaluation gates for marble trajectories.

These augment the base ten-gate system of the post-training scheduler.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .marbles_env import MarbleMaze
from .marbles_model import DynamicsPredictor


def compute_energy_error(
    model: DynamicsPredictor,
    env: MarbleMaze,
    n_steps: int = 50,
    n_rollouts: int = 8,
    device: str = "cpu",
) -> float:
    """
    Relative energy drift of model rollouts vs. environment.
    Returns mean |E_model - E_env| / (E_env + eps) over rollouts.
    """
    model.eval()
    errors: List[float] = []
    for i in range(n_rollouts):
        env.reset(seed=1000 + i)
        s0 = np.concatenate([env.marble.pos, env.marble.vel]).astype(np.float32)
        s = torch.from_numpy(s0).to(device)

        e_env = []
        e_model = []
        pos_m = s0[:2].copy()
        vel_m = s0[2:].copy()
        for _ in range(n_steps):
            env.step(None)
            e_env.append(env.total_energy())
            with torch.no_grad():
                s = model(s.unsqueeze(0)).squeeze(0)
            pos_m = s[:2].cpu().numpy()
            vel_m = s[2:].cpu().numpy()
            # Approximate energy of predicted state in same potential
            ke = 0.5 * float(np.dot(vel_m, vel_m))
            pe = abs(env.gravity[1]) * float(pos_m[1])
            e_model.append(ke + pe)

        e_env_arr = np.array(e_env)
        e_model_arr = np.array(e_model)
        rel = np.abs(e_model_arr - e_env_arr) / (np.abs(e_env_arr) + 1e-6)
        errors.append(float(np.mean(rel)))
    return float(np.mean(errors))


def compute_penetration(
    model: DynamicsPredictor,
    env: MarbleMaze,
    n_steps: int = 50,
    n_rollouts: int = 8,
    device: str = "cpu",
) -> float:
    """
    Max penetration of predicted trajectory into obstacles/walls.
    We re-instantiate geometry and check predicted positions.
    """
    model.eval()
    max_pens: List[float] = []
    for i in range(n_rollouts):
        env.reset(seed=2000 + i)
        obstacles = [(o.center.copy(), o.radius) for o in env.obstacles]
        width, height = env.width, env.height
        radius = env.marble.radius

        s0 = np.concatenate([env.marble.pos, env.marble.vel]).astype(np.float32)
        s = torch.from_numpy(s0).to(device)
        worst = 0.0
        for _ in range(n_steps):
            with torch.no_grad():
                s = model(s.unsqueeze(0)).squeeze(0)
            pos = s[:2].cpu().numpy()
            # Obstacles
            for c, r in obstacles:
                dist = float(np.linalg.norm(pos - c))
                pen = (radius + r) - dist
                if pen > worst:
                    worst = pen
            # Walls
            worst = max(worst, max(0.0, radius - pos[0]))
            worst = max(worst, max(0.0, pos[0] + radius - width))
            worst = max(worst, max(0.0, radius - pos[1]))
            worst = max(worst, max(0.0, pos[1] + radius - height))
        max_pens.append(worst)
    return float(np.max(max_pens))


def compute_jerk(
    model: DynamicsPredictor,
    env: MarbleMaze,
    n_steps: int = 50,
    n_rollouts: int = 8,
    device: str = "cpu",
) -> float:
    """Mean magnitude of third derivative of position (jerk) on predicted traj."""
    model.eval()
    jerks: List[float] = []
    for i in range(n_rollouts):
        env.reset(seed=3000 + i)
        s0 = np.concatenate([env.marble.pos, env.marble.vel]).astype(np.float32)
        s = torch.from_numpy(s0).to(device)
        positions = [s0[:2].copy()]
        for _ in range(n_steps):
            with torch.no_grad():
                s = model(s.unsqueeze(0)).squeeze(0)
            positions.append(s[:2].cpu().numpy().copy())
        pos = np.stack(positions)
        # Finite differences
        vel = np.diff(pos, axis=0)
        acc = np.diff(vel, axis=0)
        jrk = np.diff(acc, axis=0)
        jerks.append(float(np.mean(np.linalg.norm(jrk, axis=1))))
    return float(np.mean(jerks))


def marbles_extra_evals(
    model: DynamicsPredictor,
    trajectories: Optional[Sequence[Any]] = None,
    device: str = "cpu",
    energy_threshold: float = 0.05,
    penetration_threshold: float = 0.01,
    jerk_threshold: float = 5.0,
) -> Dict[str, Any]:
    """
    Run the three physics gates and return a dict of booleans + raw metrics.
    Compatible with the scheduler's extra_evals_fn interface.
    """
    env = MarbleMaze(n_obstacles=12, seed=0)
    energy_error = compute_energy_error(model, env, device=device)
    penetration = compute_penetration(model, env, device=device)
    smoothness = compute_jerk(model, env, device=device)

    return {
        "physics_consistency": energy_error < energy_threshold,
        "collision_plausible": penetration < penetration_threshold,
        "smooth_trajectory": smoothness < jerk_threshold,
        "metrics": {
            "energy_error": energy_error,
            "penetration": penetration,
            "jerk": smoothness,
        },
    }
