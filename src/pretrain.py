"""
GeoPT-style pre-training: minimize one-step prediction error on synthetic
dynamics. Fully self-supervised — no physics labels required.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .marbles_model import DynamicsPredictor, save_model


def train(
    data_path: str,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden: int = 128,
    n_layers: int = 3,
    device: str = "cpu",
    out_path: str = "checkpoints/pretrained.pt",
    seed: int = 0,
) -> DynamicsPredictor:
    torch.manual_seed(seed)
    np.random.seed(seed)

    with open(data_path, "rb") as f:
        payload = pickle.load(f)
    arrays = payload["arrays"]
    s_t = torch.from_numpy(arrays["s_t"]).float()
    s_next = torch.from_numpy(arrays["s_next"]).float()
    # Actions currently unused in pure-dynamics mode (action_dim=0)
    dataset = TensorDataset(s_t, s_next)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model = DynamicsPredictor(state_dim=4, action_dim=0, hidden=hidden, n_layers=n_layers)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history: List[float] = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * xb.size(0)
            n += xb.size(0)
        avg = total / max(n, 1)
        history.append(avg)
        print(f"epoch {epoch+1:03d}/{epochs}  mse={avg:.6f}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_model(
        model,
        str(out),
        config={
            "state_dim": 4,
            "action_dim": 0,
            "hidden": hidden,
            "n_layers": n_layers,
            "train_mse": history[-1] if history else None,
            "epochs": epochs,
        },
    )
    print(f"Saved checkpoint to {out}")
    return model


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Pre-train marble dynamics predictor")
    parser.add_argument("--data", type=str, default="data/marbles_dynamics.pkl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=str, default="checkpoints/pretrained.pt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    train(
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        device=args.device,
        out_path=args.out,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
