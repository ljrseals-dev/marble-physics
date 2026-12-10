"""Generate simulator-grounded JSONL trajectories for a City of the Eye scene."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .city_scene import CityMarbleMaze, CityScene


def generate_city_dataset(scene_path, output_path, *, episodes=1000, steps=200,
                          seed=42, force_probability=0.25, force_scale=2.0,
                          dt=0.01, context_items=8):
    if (episodes <= 0 or steps <= 0 or not np.isfinite(force_probability)
            or not 0 <= force_probability <= 1 or not np.isfinite(force_scale)
            or force_scale < 0 or not np.isfinite(dt) or dt <= 0):
        raise ValueError("episodes/steps must be positive; probability in [0,1]; force scale and dt finite and valid")
    scene = CityScene.load(scene_path)
    rng = np.random.default_rng(seed)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as stream:
        for episode in range(episodes):
            episode_seed = int(rng.integers(0, 2**31 - 1))
            env = CityMarbleMaze(scene, dt=dt, seed=episode_seed)
            # Spawn around the scene's authored spawn, not inside a collider.
            start = np.asarray(scene.spawn) + rng.normal(0.0, 0.15, size=2)
            start = np.clip(start, [0.25, 0.25], [scene.width - 0.25, scene.height - 0.25])
            state = env.reset(pos=start, vel=rng.normal(0.0, 0.4, size=2), seed=episode_seed)
            for step in range(steps):
                context = env.nearest_geometry_context(context_items)
                action = (rng.normal(0.0, force_scale, size=2)
                          if rng.random() < force_probability else np.zeros(2))
                next_state = env.step(action)
                record = {
                    "schema_version": 1,
                    "scene_id": scene.scene_id,
                    "scene_revision": scene.source_revision,
                    "episode_id": episode,
                    "episode_seed": episode_seed,
                    "step": step,
                    "dt_seconds": dt,
                    "units": {"position": "metres", "velocity": "metres_per_second",
                              "force": "newtons", "time": "seconds"},
                    "state": np.concatenate((state["pos"], state["vel"])).tolist(),
                    "action": action.tolist(),
                    "geometry_context": context.tolist(),
                    "next_state": np.concatenate((next_state["pos"], next_state["vel"])).tolist(),
                    "diagnostics": {
                        "kinetic_energy_j": env.kinetic_energy(),
                        "potential_energy_j": env.potential_energy(),
                        "max_penetration_m": env.max_penetration(),
                    },
                    "camera_metadata": scene.camera,
                    "provenance": {
                        "generator": "src.generate_city_dynamics",
                        "synthetic": True,
                        "scene_file": str(Path(scene_path).name),
                        "source_revision": scene.source_revision,
                    },
                }
                stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                state = next_state
                count += 1
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, help="City scene export JSON")
    parser.add_argument("--out", default="data/city_of_the_eye.jsonl")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-probability", type=float, default=0.25)
    parser.add_argument("--force-scale", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--context-items", type=int, default=8)
    args = parser.parse_args(argv)
    count = generate_city_dataset(
        args.scene, args.out, episodes=args.episodes, steps=args.steps,
        seed=args.seed, force_probability=args.force_probability,
        force_scale=args.force_scale, dt=args.dt, context_items=args.context_items,
    )
    print(f"Wrote {count} transitions to {args.out}")
    print("Split policy: keep all steps from an episode in one partition; see pretrain_city.")
