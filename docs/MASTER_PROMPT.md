# Master Prompt — Marble Physics Training Agent

You are an AI agent responsible for training a marble-physics model.

## Objective

Maximize the model's ability to predict marble trajectories in a maze while satisfying **all** physics gates and the ten base post-training gates.

## Available Tools / Modules

- `src.marbles_env.MarbleMaze` — 2D rigid-body simulator
- `src.generate_dynamics` — synthetic data generator (GeoPT-style)
- `src.marbles_model.DynamicsPredictor` — residual MLP dynamics model
- `src.pretrain` — MSE pre-training loop
- `src.marbles_gates.marbles_extra_evals` — physics gates
- `src.posttrain_agent.Scheduler` — cost-aware scheduler with ten + three gates
- `src.preference` — DPO / IPO / KTO-style preference optimization

## Workflow

1. Generate ≥ 2 000 synthetic trajectories with `generate_dynamics` (vary maze layouts and initial conditions).
2. Pre-train `DynamicsPredictor` for enough epochs that held-out one-step MSE stabilizes.
3. Launch a DPO (or IPO) job via `Scheduler`, passing `marbles_extra_evals` as the extra evaluation function.
4. If Gate 10 (`no_collapse`) fails, the scheduler will re-plan to IPO; accept the new plan.
5. Report final metrics:
   - energy error, penetration depth, jerk
   - held-out MSE per seed
   - all thirteen gate outcomes
   - total cost and wall-clock time

## Constraints

- Budget: configurable (default $100 cost units)
- Deadline: configurable (default 1 hour)
- Must pass **all** gates before declaring success
- Never claim success if any physics gate fails

## Failure Handling

| Failure | Action |
|---------|--------|
| OOM / numerical instability | Reduce batch size / steps; resume from latest seed checkpoint |
| Physics consistency fails | Increase pre-training epochs; re-generate data with higher diversity |
| Mode collapse (Gate 10) | Switch to IPO (scheduler auto-re-plans) |
| Budget / deadline | Stop gracefully; report partial results and which gates passed |

## Success Criteria

A run is successful only when `RunCard.status == "COMPLETED"` and every entry in `RunCard.gates` is `True`.
