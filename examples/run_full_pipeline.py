#!/usr/bin/env python3
"""
End-to-end example: generate data → pre-train → post-train with gates.

Designed to finish in a few minutes on CPU for CI / smoke testing.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generate_dynamics import generate_dataset, dataset_to_arrays
from src.pretrain import train
from src.posttrain_agent import Scheduler, RunConfig
import pickle
from pathlib import Path


def main() -> None:
    data_dir = Path("data")
    ckpt_dir = Path("checkpoints")
    data_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    data_path = data_dir / "marbles_dynamics_demo.pkl"
    if not data_path.exists():
        print("=== Generating synthetic dynamics (small demo) ===")
        data = generate_dataset(n_episodes=300, steps_per_ep=40, seed=42)
        arrays = dataset_to_arrays(data)
        with open(data_path, "wb") as f:
            pickle.dump({"list": data, "arrays": arrays}, f)
        print(f"Wrote {len(data)} transitions")
    else:
        print(f"Using existing data at {data_path}")

    print("\n=== Pre-training DynamicsPredictor ===")
    pretrain_path = ckpt_dir / "pretrained_demo.pt"
    train(
        data_path=str(data_path),
        epochs=5,
        batch_size=128,
        lr=1e-3,
        hidden=64,
        n_layers=2,
        device="cpu",
        out_path=str(pretrain_path),
        seed=0,
    )

    print("\n=== Post-training with scheduler + physics gates ===")
    cfg = RunConfig(
        plan="dpo",
        n_seeds=2,
        steps_per_seed=8,
        batch_pairs=32,
        beta=0.1,
        lr=1e-4,
        quality_floor=0.5,  # relaxed for demo
        budget=20.0,
        deadline=600.0,
        device="cpu",
    )
    sched = Scheduler(base_checkpoint=str(pretrain_path), config=cfg)
    card = sched.run()

    print("\n=== Final status ===")
    print(f"Status: {card.status}")
    print(f"Total cost: {card.total_cost:.3f}")
    print(f"Total wall: {card.total_wall:.1f}s")
    print(f"Plan history: {card.plan_history}")


if __name__ == "__main__":
    main()
