"""
Synthetic dynamics data generator (GeoPT-style).

Generates large numbers of (s_t, a_t, s_{t+1}) transitions by rolling marbles
through randomized mazes under pure physics (or with optional random forces).
No external physics labels required.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from .marbles_env import MarbleMaze, state_to_vector


def generate_dataset(
    n_episodes: int = 10_000,
    steps_per_ep: int = 200,
    n_obstacles_range: tuple = (5, 30),
    seed: int = 42,
    external_force_prob: float = 0.0,
    force_scale: float = 2.0,
) -> List[Dict[str, Any]]:
    """
    Generate synthetic marble trajectories.

    Returns a list of dicts:
        {
          "s_t": {"pos": ..., "vel": ...},
          "a_t": np.ndarray shape (2,),
          "s_next": {"pos": ..., "vel": ...},
          "episode": int,
          "step": int,
        }
    """
    rng = np.random.default_rng(seed)
    data: List[Dict[str, Any]] = []

    for ep in tqdm(range(n_episodes), desc="Generating episodes"):
        n_obs = int(rng.integers(n_obstacles_range[0], n_obstacles_range[1] + 1))
        env = MarbleMaze(n_obstacles=n_obs, seed=int(rng.integers(0, 2**31 - 1)))
        env.reset(seed=int(rng.integers(0, 2**31 - 1)))

        for t in range(steps_per_ep):
            s_t = env.get_state()
            if rng.random() < external_force_prob:
                action = rng.normal(0.0, force_scale, size=2)
            else:
                action = np.zeros(2, dtype=np.float64)

            s_next = env.step(action)
            data.append(
                {
                    "s_t": {"pos": s_t["pos"].copy(), "vel": s_t["vel"].copy()},
                    "a_t": action.copy(),
                    "s_next": {"pos": s_next["pos"].copy(), "vel": s_next["vel"].copy()},
                    "episode": ep,
                    "step": t,
                }
            )
    return data


def dataset_to_arrays(data: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """Convert list-of-dicts into stacked arrays for fast training."""
    s_t = np.stack([state_to_vector(d["s_t"]) for d in data])
    a_t = np.stack([d["a_t"] for d in data]).astype(np.float32)
    s_next = np.stack([state_to_vector(d["s_next"]) for d in data])
    return {"s_t": s_t, "a_t": a_t, "s_next": s_next}


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic marble dynamics")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/marbles_dynamics.pkl")
    parser.add_argument("--force-prob", type=float, default=0.0)
    args = parser.parse_args(argv)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = generate_dataset(
        n_episodes=args.episodes,
        steps_per_ep=args.steps,
        seed=args.seed,
        external_force_prob=args.force_prob,
    )
    arrays = dataset_to_arrays(data)

    with open(out_path, "wb") as f:
        pickle.dump({"list": data, "arrays": arrays}, f)

    print(f"Wrote {len(data)} transitions to {out_path}")
    print(f"  s_t shape: {arrays['s_t'].shape}")


if __name__ == "__main__":
    main()
