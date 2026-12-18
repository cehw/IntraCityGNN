"""Search model configurations by validation RMSE with Optuna TPE."""

import argparse
import csv
import json

import optuna
from optuna.samplers import TPESampler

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


def run_search(args):
    """Fit trials, freeze the validation ranking, then test only the selected models."""
    if not 1 <= args.top <= args.trials:
        raise ValueError("Require 1 <= top <= trials")
    stations, max_history = specifications(args.data)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    startup = min(10, max(1, args.trials // 2))
    sampler = TPESampler(seed=args.seed, n_startup_trials=startup)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    records = {}

    def objective(trial):
        params = suggest(trial, args.family, stations, max_history, args.profile)
        name = f"trial-{trial.number:04d}"
        config = argparse.Namespace(
            family=args.family, data=args.data, output=folder / name,
            epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
            device=args.device, seed=args.seed + trial.number, **params,
        )
        summary = train.run(config, validation_only=True, verbose=False)
        rmse = summary["val"]["rmse"]
        records[name] = dict(trial=name, val_rmse=rmse, best_epoch=summary["best_epoch"],
                             seed=config.seed, **params)
        print(f"{args.family} {name}  validation RMSE {rmse:.4f} °C", flush=True)
        return rmse

    study.optimize(objective, n_trials=args.trials)
    family, ranked = rank_runs(folder)
    selected = [name for _, name in ranked[:args.top]]
    with (folder / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[selected[0]]))
        writer.writeheader()
        writer.writerows(records[name] for _, name in ranked)

    for name in selected:
        train.test_checkpoint(folder / name, args.data, args.device)
    scores = combine(folder, selected, output=folder / "ensemble.npz")
    result = {
        "family": family, "profile": args.profile, "sampler": "TPE",
        "startup_trials": startup, "seed": args.seed, "ranked_trials": len(ranked),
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
    return p


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_search(parser().parse_args())
