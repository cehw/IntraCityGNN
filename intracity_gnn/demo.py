"""Run a small, end-to-end comparison on the bundled week of HKO observations."""

import argparse
import csv
from pathlib import Path

import numpy as np
import optuna
import torch

from .data import HORIZON, WEEK, load_data
from .ensemble import metrics
from .infer import forecast, write_csv
from .search import run_search
from .train import DEFAULT_GAT_GRAPH, GAT_GRAPHS


def persistence(source):
    """Repeat the last observed temperature at each lead for a simple baseline."""
    data = load_data(source, history=1)
    split = data.test
    temperature = data.degrees(split.values[:, :, 0].numpy())
    starts = np.arange(split.first, split.stop)
    previous = temperature[starts - 1, :, None]
    actual = temperature[starts[:, None] + np.arange(HORIZON)].transpose(0, 2, 1)
    return metrics(np.broadcast_to(previous, actual.shape), actual)


def run_demo(output, *, data=WEEK, trials=4, top=2, epochs=5, seed=42, gat_graph=DEFAULT_GAT_GRAPH):
    if not 1 <= top <= trials or epochs < 1:
        raise ValueError("Require 1 <= top <= trials and at least one epoch")
    data = Path(data)
    scores = {"persistence": persistence(data)}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for family in ("lstm", "gsage", "gat"):
        folder = output / family
        result = run_search(argparse.Namespace(
            data=data, family=family, output=folder, device="cpu", seed=seed, gat_graph=gat_graph,
            epochs=epochs, patience=epochs, batch_size=32, profile="demo", trials=trials, top=top,
        ))
        scores[family] = result["ensemble"]
        # Forecast beyond the last observation. Held-out verification uses earlier origins.
        write_csv(folder / "forecast.csv", *forecast(folder, data))

    comparison = output / "comparison.csv"
    with comparison.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "rmse", "mae", "bias", *[f"rmse_{h}h" for h in range(1, 7)]])
        for name, score in scores.items():
            writer.writerow([name, score["rmse"], score["mae"], score["bias"], *score["lead_rmse"]])
    print(f"\nTest scores in °C  ({comparison})")
    print(f"{'Model':14} {'RMSE':>8} {'MAE':>8} {'Bias':>8}")
    for name, row in scores.items():
        print(f"{name:14} {row['rmse']:8.3f} {row['mae']:8.3f} {row['bias']:8.3f}")
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New demo directory")
    p.add_argument("--data", type=Path, default=WEEK, help="Hourly station data with splits")
    p.add_argument("--gat-graph", type=str.lower, choices=GAT_GRAPHS, default=DEFAULT_GAT_GRAPH)
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    run_demo(**vars(args))


if __name__ == "__main__":
    main()
