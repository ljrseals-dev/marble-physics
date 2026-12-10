"""Train the City geometry-conditioned numeric world model from JSONL.

Episodes are partitioned as whole groups (episode_id % 10), preventing adjacent
steps from one trajectory leaking across train/validation/test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .city_model import CityDynamicsPredictor


def load_records(path, context_items=8):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                state = np.asarray(item["state"], dtype=np.float32)
                action = np.asarray(item["action"], dtype=np.float32)
                context = np.asarray(item["geometry_context"], dtype=np.float32)
                target = np.asarray(item["next_state"], dtype=np.float32)
                episode = int(item["episode_id"])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"invalid JSONL record at line {line_number}: {exc}") from exc
            if (state.shape != (4,) or action.shape != (2,) or
                context.shape != (context_items * 3,) or target.shape != (4,)):
                raise ValueError(f"invalid feature shape at line {line_number}")
            if not all(np.isfinite(x).all() for x in (state, action, context, target)):
                raise ValueError(f"non-finite feature at line {line_number}")
            rows.append((episode, state, action, context, target))
    if not rows:
        raise ValueError("dataset is empty")
    return rows


def train(data_path, out_dir="checkpoints/city-of-the-eye", *, epochs=30,
          batch_size=256, learning_rate=1e-3, hidden=256, n_layers=4,
          context_items=8, seed=17, device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rows = load_records(data_path, context_items)
    groups = sorted({row[0] for row in rows})
    scene_ids, scene_revisions = set(), set()
    with Path(data_path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                record = json.loads(line)
                scene_ids.add(record.get("scene_id"))
                scene_revisions.add(record.get("scene_revision"))
                if len(scene_ids) > 1 or len(scene_revisions) > 1:
                    raise ValueError("this trainer accepts one City scene revision per dataset file")
    if len(scene_ids) != 1 or None in scene_ids or len(scene_revisions) != 1 or None in scene_revisions:
        raise ValueError("every record must identify the same scene_id and scene_revision")
    if len(groups) < 10:
        raise ValueError("at least 10 distinct episodes are required for grouped train/val/test splits")

    split = {
        "train": [row for row in rows if row[0] % 10 < 8],
        "validation": [row for row in rows if row[0] % 10 == 8],
        "test": [row for row in rows if row[0] % 10 == 9],
    }
    if any(not split[name] for name in split):
        raise ValueError("each grouped split must contain at least one record")

    def tensors(part):
        return TensorDataset(*[
            torch.tensor(np.stack([row[index] for row in part]), dtype=torch.float32)
            for index in (1, 2, 3, 4)
        ])

    train_loader = DataLoader(tensors(split["train"]), batch_size=batch_size, shuffle=True)
    model = CityDynamicsPredictor(context_items=context_items, hidden=hidden, n_layers=n_layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        seen = 0
        for state, action, context, target in train_loader:
            state, action, context, target = [x.to(device) for x in (state, action, context, target)]
            prediction = model(state, action, context)
            loss = loss_fn(prediction, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * state.shape[0]
            seen += state.shape[0]
        train_mse = total / max(seen, 1)
        model.eval()
        with torch.no_grad():
            metrics = {}
            for name in ("validation", "test"):
                eval_loader = DataLoader(tensors(split[name]), batch_size=batch_size)
                error, count = 0.0, 0
                for state, action, context, target in eval_loader:
                    values = [x.to(device) for x in (state, action, context, target)]
                    prediction = model(*values[:3])
                    error += torch.sum((prediction - values[3]) ** 2).item()
                    count += values[3].numel()
                metrics[name + "_mse"] = error / max(count, 1)
        history.append({"epoch": epoch + 1, "train_mse": train_mse, **metrics})
        print(f"epoch {epoch+1:03d}/{epochs} train_mse={train_mse:.8f} "
              f"val_mse={metrics['validation_mse']:.8f} test_mse={metrics['test_mse']:.8f}")

    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise RuntimeError("install the optional training extra: pip install -e '.[city-training]'") from exc
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()},
              str(output / "model.safetensors"))
    dataset_hash = hashlib.sha256()
    with Path(data_path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            dataset_hash.update(block)
    config = {
        "model": "CityDynamicsPredictor",
        "scene_id": next(iter(scene_ids)),
        "scene_revision": next(iter(scene_revisions)),
        "dataset_sha256": dataset_hash.hexdigest(),
        "state_dim": 4, "action_dim": 2, "context_items": context_items,
        "hidden": hidden, "n_layers": n_layers, "seed": seed,
        "data_path": str(data_path), "episode_split": "episode_id % 10: 0-7 train, 8 validation, 9 test",
        "record_count": len(rows), "episode_count": len(groups),
        "split_record_counts": {name: len(value) for name, value in split.items()},
        "history": history,
        "checkpoint_format": "safetensors",
        "warning": "Per-scene training; test split holds out episode seeds, not unseen city geometry.",
    }
    (output / "training_manifest.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Saved safetensors checkpoint and manifest to {output}")
    return model, config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="checkpoints/city-of-the-eye")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--context-items", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    train(args.data, args.out, epochs=args.epochs, batch_size=args.batch_size,
          learning_rate=args.learning_rate, hidden=args.hidden, n_layers=args.n_layers,
          context_items=args.context_items, seed=args.seed, device=args.device)


if __name__ == "__main__":
    main()
