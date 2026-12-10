# API Reference

## `src.marbles_env`

### `class MarbleMaze`

2D rigid-body marble maze simulator.

| Method | Description |
|--------|-------------|
| `__init__(width, height, n_obstacles, gravity, dt, restitution, seed)` | Construct environment. |
| `reset(pos, vel, n_obstacles, seed)` | Reset marble and optionally regenerate obstacles. Returns state dict. |
| `step(action)` | Advance one timestep. `action` is optional force vector `(2,)`. Returns next state. |
| `get_state()` | `{"pos", "vel", "t", "radius"}`. |
| `get_full_observation()` | State plus obstacle geometry and optional target. |
| `total_energy()` | Kinetic + gravitational potential. |
| `max_penetration()` | Max penetration depth after collision resolution. |
| `distance_to_target()` | Euclidean distance to set target. |

### `state_to_vector(state) → np.ndarray`

Flatten `pos` + `vel` into a 4-D float32 vector.

---

## `src.generate_dynamics`

### `generate_dataset(n_episodes, steps_per_ep, n_obstacles_range, seed, external_force_prob, force_scale)`

Returns list of transition dicts `(s_t, a_t, s_next, episode, step)`.

### `dataset_to_arrays(data)`

Stack into `{"s_t", "a_t", "s_next"}` arrays for training.

### CLI

```bash
python -m src.generate_dynamics --episodes 2000 --steps 100 --out data/marbles_dynamics.pkl
```

---

## `src.marbles_model`

### `class DynamicsPredictor(nn.Module)`

Residual MLP predicting next state.

| Method | Description |
|--------|-------------|
| `forward(s, a=None)` | Predict next state. |
| `predict_trajectory(s0, n_steps, actions=None)` | Autoregressive rollout. |

### `load_model(path, device)` / `save_model(model, path, config)`

Checkpoint I/O.

---

## `src.pretrain`

### `train(data_path, epochs, batch_size, lr, hidden, n_layers, device, out_path, seed)`

MSE pre-training on synthetic transitions. Saves checkpoint.

### CLI

```bash
python -m src.pretrain --data data/marbles_dynamics.pkl --epochs 20 --out checkpoints/pretrained.pt
```

---

## `src.marbles_gates`

### `marbles_extra_evals(model, trajectories=None, device, energy_threshold, penetration_threshold, jerk_threshold)`

Returns dict of physics gate booleans + raw metrics:

```python
{
  "physics_consistency": bool,
  "collision_plausible": bool,
  "smooth_trajectory": bool,
  "metrics": {"energy_error": float, "penetration": float, "jerk": float}
}
```

Helpers: `compute_energy_error`, `compute_penetration`, `compute_jerk`.

---

## `src.preference`

### Preference losses

- `dpo_loss(model, ref_model, pair, beta)`
- `ipo_loss(model, ref_model, pair, beta)`
- `kto_loss(model, ref_model, s, y, desirable, beta, kl_ref)`

### `build_preference_pairs_from_env(model, n_pairs, device, seed)`

Construct ranked pairs by comparing model prediction vs. noise against true environment next state.

### `run_preference_step(model, ref_model, pairs, plan, beta, lr)`

One epoch of preference optimization. Returns mean loss.

---

## `src.posttrain_agent`

### `class RunConfig`

Dataclass of scheduler hyperparameters (plan, seeds, budget, deadline, …).

### `class Scheduler`

| Method | Description |
|--------|-------------|
| `__init__(base_checkpoint, config, extra_evals_fn, data_path)` | Create scheduler. |
| `run()` | Execute all seeds, evaluate gates, re-plan on collapse, write run card. Returns `RunCard`. |

### CLI

```bash
python -m src.posttrain_agent --checkpoint checkpoints/pretrained.pt --plan dpo --seeds 2 --budget 50
```
