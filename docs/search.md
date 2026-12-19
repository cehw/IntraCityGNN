# Hyperparameter search and Mix-n-Scale

[IntraCityGNN](README.md) · [Hourly station data](data.md)

The search optimizes validation RMSE in °C, keeping each model family in its own Optuna study and output folder. Within a family, trials explore both temporal lookback and architecture size, and the two graph families also tune the station neighborhood.

## Choosing a search budget

For a quick CPU test, start with the compact `demo` profile:

```sh
python -m intracity_gnn.search --family gat --profile demo --trials 4 --top 2 --epochs 5 --output runs/gat-small
```

For a full multi-year experiment on GPU, swap in your dataset, increase the budget and switch to `--profile wide` (expect a run like the one below to take substantial compute time):

```sh
python -m intracity_gnn.search --family gsage --data data/MetData_201501202201.npy --profile wide --trials 100 --top 10 --epochs 500 --patience 30 --device cuda:0 --output runs/gsage-wide
```

The [search script](../intracity_gnn/search.py) uses Optuna's tree-structured Parzen estimator (TPE). The first half of the budget (rounded down and clamped to 1–10 trials) draws random startup proposals, and the remaining trials adapt to earlier validation scores. A 4-trial run therefore includes two adaptive proposals, while a 1-trial run is simply a single random draw. The sampler uses `--seed`, while per-trial model seeds advance by trial index.

| Parameter | `demo` | `wide` | Applies to |
|---|---:|---:|---|
| History, hours | 1–24 | 1–200 | All |
| Hidden width | 16–48 | 10–200 | All |
| Learning rate | 0.001–0.01 | 0.00005–0.001 | All |
| Nearest neighbors (*k*) | 1–15 | 1–15 | Both GNNs |
| Graph layers | 1–2 | 1–3 | Both GNNs |
| Post-layer dropout | 0.01–0.20 | 0.01–0.50 | Both GNNs |
| Activation | LeakyReLU or PReLU | LeakyReLU or PReLU | Both GNNs |
| Batch normalization | On or off | On or off | Both GNNs |
| Attention heads | 1–3 | 1–12 | GATv2 |
| Attention dropout | 0–0.15 | 0–0.30 | GATv2 |

History, hidden width, learning rate and post-layer dropout are sampled on a log scale. History is automatically capped by the available training rows, and neighbor count cannot exceed the number of other stations. Note that post-layer dropout sits after *every* graph layer (including the final one), while attention dropout acts directly on GATv2's attention weights. Because every trial evaluates on the exact same six-hour target windows, validation scores stay directly comparable across different history lengths.

## How selection works

1. Train each candidate with Adam on normalized MSE (`weight_decay=0.0005` applies across all trainable parameters, including PReLU slopes and batch-normalization parameters), decaying the learning rate by `0.99` each epoch and stopping early once validation RMSE stops improving for `--patience` epochs.
2. Restore the checkpoint from the lowest validation RMSE epoch, and save validation predictions, timestamps, observations and settings for every completed trial.
3. Verify that all completed trials share the same station layout and validation targets, rank them by pooled validation RMSE (breaking ties by trial name), and write the full ranking to `trials.csv`.
4. Evaluate *only* the selected `--top` checkpoints on the held-out test period, average their predictions with equal weight at every valid time, station and lead, and score the resulting ensemble cube.

In `search.json`, **mean member RMSE** averages the individual members' RMSEs, whereas **ensemble RMSE** scores the averaged forecast itself. **Pooled RMSE** takes the square root after averaging squared errors across all origins, stations and leads together, while **mean station RMSE** computes each station's RMSE first and averages across stations. **Bias** is forecast minus observation.

## Handling failed trials and interrupted runs

If a trial diverges to a non-finite training loss or validation prediction, it is marked as failed and counts against the trial budget, while the search keeps going and ranks only the completed fits. If fewer than `--top` trials finish cleanly, the script writes `trials.csv` and stops before touching the test split so you can inspect the failure messages and adjust the budget or search settings. Configuration errors and other non-numerical exceptions still raise immediately.

If a long search gets interrupted midway, keep the whole output directory intact (including `study.sqlite3`), make sure the old process has exited, and re-run the exact same command with `--resume`:

```sh
python -m intracity_gnn.search --family gat --profile demo --trials 4 --top 2 --epochs 5 --output runs/gat-small --resume
```

Pass the original total `--trials` budget along with the same input file, settings and device. Note that `study.sqlite3` stores your resolved local input path and file modification timestamp, so avoid committing or sharing it. Resuming keeps every completed trial and gives replacement runs fresh trial numbers; any half-written trial folders stay on disk and are excluded from the ensemble. Once a search has finished (`search.json` exists), start a fresh output directory for new experiments.

Because SQLite stores trial history rather than the sampler's internal RNG stream, a resumed run offsets the TPE seed by the prior trial count, so subsequent proposals can differ slightly from an uninterrupted run. Also keep in mind that the `demo` CLI caps PyTorch CPU threads at two, whereas GPU scatter reductions can vary slightly across runs even under the same seed.

## Reusing saved results

```sh
python -m intracity_gnn.ensemble --runs runs/gat-small
python -m intracity_gnn.infer runs/gat-small --output runs/gat-forecast.csv
```

By default, `ensemble` uses the search's original `--top` count; passing a smaller `--top` lets you rescore a smaller subset of those already-tested members. Just remember that tuning ensemble size *after* looking at test scores turns the comparison exploratory, so pick your `--top` ahead of testing if you want a clean held-out estimate.

You can also group standalone `intracity_gnn.train` runs under one parent folder and pass that folder to `ensemble --runs`. The catch is that standalone training evaluates on the test split immediately, so use `intracity_gnn.search` whenever you want to keep test evaluation strictly deferred until selection is frozen.
