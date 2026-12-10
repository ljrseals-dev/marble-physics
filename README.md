# Marble-Physics Training Pipeline

**Physics-first training for marble dynamics**, combining GeoPT-style synthetic pre-training (dynamics-lifted geometric supervision) with a cost-aware, fault-tolerant post-training scheduler inspired by [posttrain-agent-kit](https://github.com/ljrseals-dev/posttrain-agent-kit).

> **Core idea**: Pre-train on abundant synthetic marble trajectories generated from geometry alone (no labeled physics data required), then post-train with preference optimization under hard physics gates (energy conservation, collision plausibility, trajectory smoothness).

## Features

- **Marble Maze Simulator** — lightweight 2D rigid-body physics (NumPy Euler + elastic collisions; optional pymunk backend)
- **Synthetic Dynamics Generator** — GeoPT-style self-supervised data: random mazes + random initial conditions → (s_t, a_t, s_{t+1}) tuples
- **Dynamics Predictor** — residual MLP (or optional GNN) that predicts next-state delta
- **Pre-training** — MSE on one-step transitions
- **Post-training Scheduler** — plan selection, budget/deadline tracking, recovery from preemption/OOM, **ten hard gates** + three physics-specific gates
- **Preference Optimization** — DPO / IPO / KTO style loops adapted to trajectory ranking
- **Full documentation** — README, API reference, Master Prompt for autonomous agents

## Quick Start

```bash
git clone <this-repo>
cd marble-physics-pipeline
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic dynamics
python -m src.generate_dynamics --episodes 2000 --steps 100 --out data/marbles_dynamics.pkl

# 2. Pre-train dynamics predictor
python -m src.pretrain --data data/marbles_dynamics.pkl --epochs 20 --out checkpoints/pretrained.pt

# 3. Run post-training with scheduler + physics gates
python -m src.posttrain_agent --checkpoint checkpoints/pretrained.pt --plan dpo --budget 50 --deadline 1800

# Or run the end-to-end example
python examples/run_full_pipeline.py
```

## Architecture

```
Environment layer     →  src/marbles_env.py          (2D marble maze simulator)
Data generation       →  src/generate_dynamics.py    (synthetic trajectories)
Model                 →  src/marbles_model.py        (DynamicsPredictor residual MLP)
Pre-training          →  src/pretrain.py             (MSE self-supervision)
Physics gates         →  src/marbles_gates.py        (energy, penetration, jerk)
Post-training         →  src/posttrain_agent.py      (scheduler + 10+3 gates)
Preference opts       →  src/preference.py           (DPO/IPO/KTO-style)
```

## Gates

The scheduler requires **all ten base gates** plus three physics gates before declaring success:

| Gate | Condition |
|------|-----------|
| All seeds ran | every seed produced final metrics |
| Quality floor | held-out prediction MSE below threshold |
| Eval pass rate | ≥ 0.95 |
| Regression | no >2% degradation vs baseline |
| Safety | no NaNs / explosions |
| Latency SLA | inference within budget |
| Seed spread | max−min score ≤ 0.02 |
| Budget | total spend ≤ cap |
| Deadline | wall time ≤ limit |
| No collapse | KL ≤ 1.0 and entropy ≥ 50% of reference |
| **Physics consistency** | relative energy error < 5% |
| **Collision plausible** | max penetration < 0.01 |
| **Smooth trajectory** | mean jerk < threshold |

## References

- **GeoPT**: Wu et al., “GeoPT: Scaling Physics Simulation via Lifted Geometric Pre-Training”, arXiv:2602.20399 / ICML 2026.  
  Project page: https://physics-scaling.github.io/GeoPT/
- **posttrain-agent-kit**: https://github.com/ljrseals-dev/posttrain-agent-kit

## License

MIT

## Master Prompt

See [`docs/MASTER_PROMPT.md`](docs/MASTER_PROMPT.md) for the full autonomous-agent instruction set.


## City of the Eye scene-conditioned marble training

The numeric world-model track now supports an explicit City of the Eye ground-plane scene export.
It imports circle and axis-aligned rectangle colliders, generates seeded marble transitions
inside that fixed collision layout, and trains an action- and geometry-conditioned predictor.
The scene export contract and workflow are in
[City of the Eye Training](docs/CITY_OF_THE_EYE_TRAINING.md).

```bash
python -m pip install -e '.[city-training]'
marble-city-generate --scene city_of_the_eye.scene.json --out data/city.jsonl --episodes 1000 --steps 200
marble-city-pretrain --data data/city.jsonl --out checkpoints/city-of-the-eye --epochs 30
```

This is a 2D ground-plane collision adapter, not full 3D mesh physics. The checked-in scene
file is only a template; no real City of the Eye geometry, dataset, or training run is claimed.
Camera fields are provenance metadata only; the numeric model does not ingest rendered images.

## Domain LLM direction

This repository currently trains a numeric marble-dynamics predictor, not a language model.
The planned next step is a hybrid marble-physics assistant: adapt a small, license-verified
pretrained language model with simulator-grounded instruction/tool-use data, while retaining
the dynamics predictor as a separate physics world model. The assistant must call bounded local
simulation/evaluation tools for numeric claims and must not invent physics results.

See [Domain LLM Architecture and Training](docs/DOMAIN_LLM_ARCHITECTURE_AND_TRAINING.md)
for the base-model selection, data provenance, training stages, split discipline, safety,
evaluation gates and proposed CLI. No LLM training run or trained weights are claimed yet.
