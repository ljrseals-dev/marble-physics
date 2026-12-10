# Contributing

Thank you for interest in the Marble-Physics Training Pipeline.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install pytest
pytest -q
```

## Code style

- Python 3.10+
- Prefer type hints
- Keep modules focused; the scheduler should remain plan-agnostic

## Adding a new gate

1. Implement the metric in `src/marbles_gates.py` (or a new module).
2. Wire it into `marbles_extra_evals` or the scheduler's `_evaluate_gates`.
3. Add a unit test under `tests/`.
4. Document the gate in `README.md` and `docs/api.md`.

## Adding a new preference algorithm

Implement the loss in `src/preference.py` and add a plan name recognized by `run_preference_step` and `Scheduler`.

## Pull requests

- Include tests for new behavior.
- Keep the demo pipeline (`examples/run_full_pipeline.py`) runnable on CPU in under ~5 minutes.
