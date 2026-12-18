"""Select by validation RMSE and average forecasts over aligned station hours."""

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(prediction, target):
    """Score paired temperatures in °C with lead time on the last axis.

    Accept either (samples, leads) or (times, stations, leads). Compute bias
    as forecast minus observation and give every station-time equal weight.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"Prediction {prediction.shape} and target {target.shape} must match")
    if target.ndim not in (2, 3) or target.size == 0:
        raise ValueError("Expected nonempty 2D or 3D arrays with lead time last")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Predictions and targets must be finite")

    error = (prediction - target).reshape(-1, target.shape[-1])
    lead_mse = np.mean(error**2, axis=0)
    scores = {
        "rmse": float(np.sqrt(lead_mse.mean())),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "lead_rmse": np.sqrt(lead_mse).tolist(),
    }
    if target.ndim == 3:
        station_mse = np.mean((prediction - target) ** 2, axis=(0, 2))
        scores["mean_station_rmse"] = float(np.sqrt(station_mse).mean())
    return scores


def _aligned_run(path, reference):
    with np.load(path, allow_pickle=False) as arrays:
        prediction = arrays["prediction"]
        target = arrays["target"]
        time = arrays["time"]
    if (target.ndim != 3 or prediction.shape != target.shape
            or time.shape != (target.shape[0], target.shape[2])):
        raise ValueError(f"Inconsistent prediction, target or time shape in {path}")
    if reference is not None:
        if not np.array_equal(time, reference[0]):
            raise ValueError(f"Time mismatch in {path}")
        if not np.array_equal(target, reference[1]):
            raise ValueError(f"Target mismatch in {path}")
    return prediction, (time, target)


def rank_runs(path, names=None):
    """Rank one family by validation RMSE, breaking ties by trial name."""
    folder = Path(path)
    family = stations = reference = None
    trials = []
    files = (sorted(folder.glob("*/summary.json")) if names is None else
             [folder / name / "summary.json" for name in names])
    for file in files:
        summary = json.loads(file.read_text(encoding="utf-8"))
        if family is not None and family != summary["family"]:
            raise ValueError(f"Use one model family per directory: {folder}")
        family = summary["family"]
        layout = (summary["coordinates"], summary["altitude"])
        if stations is not None and stations != layout:
            raise ValueError(f"Station order mismatch in {file}")
        stations = layout
        prediction, reference = _aligned_run(file.parent / "val.npz", reference)
        loss = metrics(prediction, reference[1])["rmse"]
        trials.append((loss, file.parent.name))
    if not trials:
        raise ValueError(f"No completed trials in {folder}")
    return family, sorted(trials)


def combine(folder, selected, *, output=None):
    """Average paired forecasts cell by cell and retain lead-specific scores."""
    folder = Path(folder)
    reference = total = None
    member_rmse = []
    for name in selected:
        path = folder / name / "test.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing selected prediction {path}")
        prediction, reference = _aligned_run(path, reference)
        target = reference[1]
        member_rmse.append(metrics(prediction, target)["rmse"])
        if total is None:
            total = np.zeros_like(target, dtype=np.float64)
        total += prediction
    if total is None:
        raise ValueError("No members selected")
    mean = total / len(selected)
    if output is not None:
        np.savez_compressed(output, prediction=mean, target=target, time=reference[0])
    return {
        "mean_member_rmse": float(np.mean(member_rmse)),
        "ensemble": metrics(mean, target),
    }


def evaluate_runs(path, top=None):
    folder = Path(path)
    search = folder / "search.json"
    metadata = json.loads(search.read_text(encoding="utf-8")) if search.is_file() else {}
    family, trials = rank_runs(folder, names=metadata.get("completed"))
    available = len(metadata["selected"]) if metadata else len(trials)
    if top is None:
        top = available
    if not 1 <= top <= min(available, len(trials)):
        raise ValueError(f"top must be between 1 and {min(available, len(trials))}")
    selected = [name for _, name in trials[:top]]
    return {
        "family": family, "ranked_trials": len(trials),
        "selected": selected, **combine(folder, selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Parent of trials for one family")
    parser.add_argument("--top", type=int, help="Number of best validated trials to average")
    args = parser.parse_args()
    print(json.dumps(evaluate_runs(args.runs, args.top), indent=2))


if __name__ == "__main__":
    main()
