"""Search model configurations by validation RMSE with Optuna TPE."""

import argparse
import csv
import json
import math

import optuna
from optuna.samplers import TPESampler
from optuna.trial import TrialState

from . import train
from .data import specifications
from .ensemble import combine, rank_runs


def suggest(trial, family, stations, max_history, profile):
    """Restrict each family to parameters that change its forward pass or fit."""
    wide = profile == "wide"
    params = {
        "history": trial.suggest_int("history", 1, min(200 if wide else 24, max_history), log=True),
        "hidden": trial.suggest_int("hidden", 10 if wide else 16, 200 if wide else 48, log=True),
        "lr": trial.suggest_float("lr", 5e-5 if wide else 1e-3, 1e-3 if wide else 1e-2, log=True),
    }
    if family != "lstm":
        params.update(
            neighbors=trial.suggest_int("neighbors", 1, min(15, stations - 1)),
            layers=trial.suggest_int("layers", 1, 3 if wide else 2),
            dropout=trial.suggest_float("dropout", 0.01, 0.5 if wide else 0.2, log=True),
            activation=trial.suggest_categorical("activation", ["LeakyReLU", "PReLU"]),
            batch_norm=trial.suggest_categorical("batch_norm", [True, False]),
        )
    if family == "gat":
        params.update(
            heads=trial.suggest_int("heads", 1, 12 if wide else 3),
            attention_dropout=trial.suggest_float("attention_dropout", 0.0, 0.3 if wide else 0.15),
        )
    return params


def _open_study(args, settings):
    """A single process owns the output folder and its local Optuna study."""
    folder = args.output
    database = folder / "study.sqlite3"
    storage = "sqlite:///" + database.resolve().as_posix()
    # Keep machine-specific provenance in the local database only.
    config = dict(settings, source=str(args.data.resolve()), mtime_ns=args.data.stat().st_mtime_ns)
    if getattr(args, "resume", False):
        if (folder / "search.json").exists():
            raise ValueError("Search already complete. Use a new output directory.")
        if not database.is_file():
            raise ValueError("--resume requires an existing study.sqlite3")
        study = optuna.load_study(study_name="intracity", storage=storage)
        if study.user_attrs.get("config") != config:
            raise ValueError("Input or search settings changed. Resume with the original data and budget.")
        # Interrupted fits have no final validation score. Leave partial files
        # untouched and give each replacement a fresh trial number.
        for trial in study.get_trials(states=(TrialState.RUNNING,)):
            study.tell(trial.number, state=TrialState.FAIL)
    else:
        folder.mkdir(parents=True, exist_ok=False)
        study = optuna.create_study(study_name="intracity", storage=storage, direction="minimize")
        study.set_user_attr("config", config)
    return study


def _write_trials(folder, trials, seed):
    """List completed trials by score, then numerical failures and interruptions."""
    rows = []
    for trial in trials:
        error = trial.user_attrs.get("error", "")
        status = "complete" if trial.state == TrialState.COMPLETE else (
            "failed" if error else "interrupted"
        )
        rows.append(dict(
            trial=f"trial-{trial.number:04d}", status=status, val_rmse=trial.value,
            best_epoch=trial.user_attrs.get("best_epoch"), epochs_run=trial.user_attrs.get("epochs_run"),
            seed=seed + trial.number, error=error, **trial.params,
        ))
    rows.sort(key=lambda row: (row["val_rmse"] is None, row["val_rmse"], row["trial"]))
    with (folder / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def run_search(args):
    """Fit trials, freeze the validation ranking, then test only the selected models."""
    if not 1 <= args.top <= args.trials:
        raise ValueError("Require 1 <= top <= trials")
    train.validate_budget(args)
    stations, max_history = specifications(args.data)
    folder = args.output
    settings = {
        key: getattr(args, key) for key in (
            "family", "profile", "trials", "top", "epochs", "patience", "batch_size", "seed", "device"
        )
    }
    graph = {}
    if args.family == "gat":
        graph["gat_graph"] = getattr(args, "gat_graph", train.DEFAULT_GAT_GRAPH)
        settings.update(graph)
    study = _open_study(args, settings)
    history = study.trials
    startup = min(10, max(1, args.trials // 2))
    # SQLite preserves trial history, not the sampler's random number stream.
    study.sampler = TPESampler(seed=args.seed + len(history), n_startup_trials=startup)
    used = sum(t.state == TrialState.COMPLETE or "error" in t.user_attrs for t in history)
    for _ in range(used, args.trials):
        trial = study.ask()
        params = suggest(trial, args.family, stations, max_history, args.profile)
        name = f"trial-{trial.number:04d}"
        config = argparse.Namespace(
            family=args.family, data=args.data, output=folder / name,
            epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
            device=args.device, seed=args.seed + trial.number, **graph, **params,
        )
        try:
            summary = train.run(config, validation_only=True, verbose=False)
            rmse = summary["val"]["rmse"]
            if not math.isfinite(rmse):
                raise FloatingPointError("Non-finite validation RMSE")
        except FloatingPointError as exc:
            trial.set_user_attr("error", str(exc) or "Numerical failure")
            study.tell(trial, state=TrialState.FAIL)
            print(f"{args.family} {name} failed: {exc}", flush=True)
            continue
        trial.set_user_attr("best_epoch", summary["best_epoch"])
        trial.set_user_attr("epochs_run", summary["epochs_run"])
        study.tell(trial, rmse)
        print(f"{args.family} {name}  validation RMSE {rmse:.4f} °C", flush=True)

    trials = study.trials
    _write_trials(folder, trials, args.seed)
    completed = [f"trial-{t.number:04d}" for t in trials if t.state == TrialState.COMPLETE]
    if len(completed) < args.top:
        raise RuntimeError(
            f"Only {len(completed)} completed trials for top={args.top}. "
            "Budget exhausted. Inspect trials.csv and start a new search."
        )
    family, ranked = rank_runs(folder, names=completed)
    selected = [name for _, name in ranked[:args.top]]

    for name in selected:
        train.test_checkpoint(folder / name, args.data, args.device)
    scores = combine(folder, selected, output=folder / "ensemble.npz")
    result = {
        **settings, "input": args.data.name, "sampler": "TPE",
        "startup_trials": startup, "completed": completed, "ranked_trials": len(ranked),
        "best_validation_rmse": ranked[0][0], "selected": selected, **scores,
    }
    (folder / "search.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{family} top {args.top}  test RMSE {scores['ensemble']['rmse']:.4f} °C", flush=True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    train.common_options(p)
    p.add_argument("--profile", choices=("demo", "wide"), default="demo")
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--top", type=int, default=2, help="Members retained for the ensemble")
    p.add_argument("--resume", action="store_true", help="Continue an interrupted search with the same settings")
    return p


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_search(parser().parse_args())
