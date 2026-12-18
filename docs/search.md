# Hyperparameter search and Mix-n-Scale

[IntraCityGNN](README.md) · [Hourly station data](data.md)

The search minimizes validation RMSE in °C. Each model family gets its own Optuna study and output directory. Within a family, trials vary both the temporal context and the model. Graph models also vary the station neighborhood.

## Choose a search budget

```sh
python -m intracity_gnn.search --family gat --profile demo --trials 4 --top 2 --epochs 5 --output runs/gat-small
```

The short profile is suitable for trying the code on a CPU. For a larger experiment, replace the input, set the budget and use the wider ranges. The following example can take substantial compute time.

```sh
python -m intracity_gnn.search --family gsage --data data/MetData_201501202201.npy --profile wide --trials 100 --top 10 --epochs 500 --patience 30 --device cuda:0 --output runs/gsage-wide
```

The [search implementation](../intracity_gnn/search.py) uses Optuna's tree-structured Parzen estimator (TPE). The first half of the trial budget, rounded down and bounded to 1–10 trials, uses random initialization. The remaining proposals use preceding validation results. Four trials therefore include two adaptive proposals. A single trial is a sampled fit. The sampler uses `--seed` and model seeds advance by trial index.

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

History, hidden width, learning rate and post-layer dropout use logarithmic sampling. History is capped by the available training rows. The neighbor count cannot exceed the number of other stations. Post-layer dropout follows every graph layer, including the final one. Attention dropout acts on GATv2 attention weights. The fixed six-hour target and validation hours remain the same across trials.

## How selection works

1. Train each configuration with Adam on normalized mean squared error. `weight_decay=0.0005` applies to all trainable parameters, including PReLU and batch-normalization parameters. The learning rate decays by a factor of 0.99 per epoch. Stop after the chosen patience without improvement.
2. Restore the checkpoint with the lowest validation RMSE. Save validation predictions, timestamps, observations and settings for every completed trial.
3. Check that the trials use the same network and validation targets. Rank by pooled validation RMSE, breaking ties by trial name. Save the ranking to `trials.csv`.
4. Evaluate only the selected checkpoints on the test period. Average the forecasts at each valid time, station and lead with equal weights. Score the resulting forecast cube.

The **mean member RMSE** averages individual scores. The **ensemble RMSE** scores the mean prediction. Pooled RMSE takes the square root after averaging squared errors over all origins, stations and leads. Mean station RMSE takes the square root separately at each station and then averages. Bias is forecast minus observation.

## Failed trials and interrupted searches

A non-finite training loss or validation prediction marks that trial as failed. It consumes one trial from the budget. The search continues and ranks only completed fits. If fewer than `--top` succeed, the command writes `trials.csv` and stops before testing. Check the failure messages and start a new search with an appropriate budget. Configuration errors and other exceptions propagate immediately.

For an interrupted `search`, keep the entire output directory, including `study.sqlite3`. Stop the previous process before resuming. Repeat the original command with `--resume`, for example after interrupting the small GAT run above.

```sh
python -m intracity_gnn.search --family gat --profile demo --trials 4 --top 2 --epochs 5 --output runs/gat-small --resume
```

The trial count is the original total budget. Use the same input file, settings and device. The local database records the resolved input path and modification time. Keep it private. A resumed run retains successful trials and gives replacement fits new trial numbers. Partial trial directories remain on disk and cannot enter the ensemble. Completed searches require a new output directory for further experiments.

On resume, the sampler uses the stored history with a seed offset by the prior trial count. Later proposals can differ from an uninterrupted run. The demo CLI limits PyTorch CPU threads to two. GPU scatter reductions may vary across runs even with the same seed.

## Reuse the results

```sh
python -m intracity_gnn.ensemble --runs runs/gat-small
python -m intracity_gnn.infer runs/gat-small --output runs/gat-forecast.csv
```

The ensemble command uses the search's selected count by default. A smaller `--top` recomputes scores for a subset of those tested members. Changing the ensemble size after inspecting test scores makes the comparison exploratory. Choose the size before testing for a held-out estimate.

You can also train separate trials with `intracity_gnn.train` under a common parent directory and pass that parent to `ensemble --runs`. Every standalone fit includes a test evaluation. Use the search command when you need to defer all testing until selection is complete.
