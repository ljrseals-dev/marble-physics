"""Smoke tests for the marble environment and model."""

from __future__ import annotations

import numpy as np
import torch

from src.marbles_env import MarbleMaze, state_to_vector
from src.marbles_model import DynamicsPredictor


def test_env_reset_and_step():
    env = MarbleMaze(n_obstacles=8, seed=0)
    s0 = env.reset()
    assert "pos" in s0 and "vel" in s0
    s1 = env.step(None)
    assert s1["t"] > s0.get("t", 0)
    # Energy should be finite
    assert np.isfinite(env.total_energy())
    # After resolution, penetration should be near zero
    assert env.max_penetration() < 0.05


def test_state_vector_shape():
    env = MarbleMaze(seed=1)
    env.reset()
    v = state_to_vector(env.get_state())
    assert v.shape == (4,)
    assert v.dtype == np.float32


def test_model_forward():
    model = DynamicsPredictor(state_dim=4, hidden=32, n_layers=2)
    s = torch.randn(8, 4)
    out = model(s)
    assert out.shape == (8, 4)


def test_model_rollout():
    model = DynamicsPredictor(state_dim=4, hidden=32, n_layers=2)
    s0 = torch.randn(4)
    traj = model.predict_trajectory(s0, n_steps=5)
    assert traj.shape == (6, 4)
