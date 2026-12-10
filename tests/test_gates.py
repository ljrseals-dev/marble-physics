"""Tests for physics gates."""

from __future__ import annotations

import torch

from src.marbles_env import MarbleMaze
from src.marbles_model import DynamicsPredictor
from src.marbles_gates import marbles_extra_evals, compute_penetration


def test_extra_evals_keys():
    model = DynamicsPredictor(state_dim=4, hidden=32, n_layers=2)
    result = marbles_extra_evals(model, device="cpu")
    assert "physics_consistency" in result
    assert "collision_plausible" in result
    assert "smooth_trajectory" in result
    assert "metrics" in result
    assert "energy_error" in result["metrics"]


def test_penetration_non_negative():
    model = DynamicsPredictor(state_dim=4, hidden=32, n_layers=2)
    env = MarbleMaze(n_obstacles=5, seed=0)
    pen = compute_penetration(model, env, n_steps=10, n_rollouts=2)
    assert pen >= 0.0
