"""Train a six-hour station forecast and evaluate the best validation epoch."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import HORIZON, WEEK, batch_edges, load_data, station_edges
from .ensemble import metrics
from .models import build_model

DEFAULT_GAT_GRAPH = "out-knn"
GAT_GRAPHS = (DEFAULT_GAT_GRAPH, "in-knn", "symmetric")


def predict(model, x, edges):
    b, n = x.shape[:2]
    prediction = model(x.flatten(0, 1), batch_edges(edges, b, n))
    return prediction.reshape(b, n, HORIZON)


def train_epoch(model, loader, edges, optimizer):
    model.train()
    for x, y, _ in loader:
        optimizer.zero_grad(set_to_none=True)
        output = predict(model, x.to(edges.device), edges)
        loss = torch.nn.functional.mse_loss(output, y.to(edges.device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss during training")
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def evaluate(model, loader, edges, data):
    """Keep time and station axes intact, including the final partial batch."""
    model.eval()
    predictions, observations, indices = [], [], []
    for x, y, t in loader:
        output = predict(model, x.to(edges.device), edges)
        predictions.append(output.cpu().numpy())
        observations.append(y.numpy())
        indices.append(t.numpy())
    prediction = data.degrees(np.concatenate(predictions))
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Non-finite model predictions during evaluation")
    target = data.degrees(np.concatenate(observations))
    times = data.dates(np.concatenate(indices))
    return metrics(prediction, target), dict(prediction=prediction, target=target, time=times)


def build_predictor(settings, coordinates, device):
    """Reconstruct the same model and graph for training and prediction."""
    family = settings["family"]
    if family == "lstm":
        edges = torch.empty((2, 0), dtype=torch.long, device=device)
    else:
        graph = "symmetric" if family == "gsage" else settings.get("gat_graph", DEFAULT_GAT_GRAPH)
        if graph not in GAT_GRAPHS:
            raise ValueError(f"Unknown graph direction: {graph}")
        edges = station_edges(coordinates, settings["neighbors"], symmetric=graph == "symmetric")
        if graph == "in-knn":
            edges = edges.flip(0)
        edges = edges.to(device)
    options = ("hidden", "layers", "heads", "dropout", "activation", "batch_norm", "attention_dropout")
    model = build_model(family, **{k: settings[k] for k in options if k in settings})
    return model.to(device), edges


def save_split(folder, name, loader, model, edges, data):
    score, arrays = evaluate(model, loader, edges, data)
    np.savez_compressed(folder / f"{name}.npz", **arrays)
    return dict(windows=len(loader.dataset), **score)


def write_summary(folder, summary):
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def test_checkpoint(folder, source, device):
    """Score a selected search trial for the first time on held-out hours."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    data = load_data(source, settings["history"])
    model, edges = build_predictor(settings, data.coordinates, device)
    model.load_state_dict(torch.load(folder / "model.pth", weights_only=True, map_location=device))
    loader = DataLoader(data.test, batch_size=settings["batch_size"])
    summary["test"] = save_split(folder, "test", loader, model, edges, data)
    write_summary(folder, summary)


def validate_budget(args):
    if min(args.epochs, args.patience, args.batch_size) < 1:
        raise ValueError("epochs, patience and batch-size must be positive")


def run(args, *, validation_only=False, verbose=True):
    validate_budget(args)
    if not 0 < args.lr < math.inf:
        raise ValueError("Learning rate must be finite and positive")
    torch.manual_seed(args.seed)
    data = load_data(args.data, args.history)
    keys = ["family", "epochs", "patience", "batch_size", "seed", "device", "history", "hidden", "lr"]
    if args.family != "lstm":
        keys.extend(["neighbors", "layers", "dropout", "activation", "batch_norm"])
    if args.family == "gat":
        keys.extend(["heads", "attention_dropout", "gat_graph"])
    settings = {key: getattr(args, key) for key in keys}
    if args.family != "lstm" and settings["neighbors"] is None:
        settings["neighbors"] = min(4, len(data.coordinates) - 1)
    model, edges = build_predictor(settings, data.coordinates, args.device)
    training = DataLoader(data.train, batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(data.val, batch_size=args.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = out / "model.pth"
    best_score = math.inf
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, training, edges, optimizer)
        score, _ = evaluate(model, validation, edges, data)
        scheduler.step()
        if verbose:
            print(f"Epoch {epoch}  validation RMSE {score['rmse']:.4f} °C", flush=True)
        if score["rmse"] < best_score:
            best_epoch = epoch
            best_score = score["rmse"]
            torch.save(model.state_dict(), checkpoint)
        elif epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=args.device))
    summary = {
        "family": args.family, "best_epoch": best_epoch, "epochs_run": epoch,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_windows": len(data.train), "settings": settings, "input": args.data.name,
        "feature_mean": data.mean.tolist(), "feature_scale": data.scale.tolist(),
        "coordinates": data.coordinates.tolist(), "altitude": data.altitude.tolist(),
        "val": save_split(out, "val", validation, model, edges, data),
    }
    if not validation_only:
        test = DataLoader(data.test, batch_size=args.batch_size)
        summary["test"] = save_split(out, "test", test, model, edges, data)
    write_summary(out, summary)
    return summary


def common_options(p):
    p.add_argument("--data", type=Path, default=WEEK)
    p.add_argument("--gat-graph", type=str.lower, choices=GAT_GRAPHS, default=DEFAULT_GAT_GRAPH,
                   help="GATv2 edges (default: out-knn). GraphSAGE always uses symmetric edges.")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--family", choices=("gsage", "gat", "lstm"), default="gsage")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", help="Torch device, e.g. cpu or cuda:0")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    common_options(p)
    p.add_argument("--history", type=int, default=12)
    p.add_argument("--neighbors", type=int, help="Nearest neighbors (k), excluding self (default up to 4)")
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.01)
    p.add_argument("--attention-dropout", type=float, default=0.0)
    p.add_argument("--activation", choices=("LeakyReLU", "PReLU", "ReLU"), default="LeakyReLU")
    p.add_argument("--batch-norm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=0.001)
    return p


if __name__ == "__main__":
    result = run(parser().parse_args())
    print(f"Best epoch {result['best_epoch']}  test RMSE {result['test']['rmse']:.4f} °C")
