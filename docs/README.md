# IntraCityGNN

Companion code for [Wang et al. (2026), *Atmospheric Chemistry and Physics*](https://doi.org/10.5194/acp-26-947-2026), on forecasting **six-hour-ahead air temperature across an urban weather-station network**. It lets you compare a station-wise LSTM baseline against GraphSAGE and GATv2, search over both lookback length and graph structure, and ensemble the best validation runs.

To make it easy to try out right away, the package ships with a [week of hourly Hong Kong Observatory (HKO) data](../intracity_gnn/hko-week.npz) across 16 stations. Everything trains locally from scratch, with no external downloads or pre-trained checkpoints needed.

[Use your own observations](data.md) · [Configure the search](search.md) · [Source and attribution](../NOTICE)

## Quick start: run the HKO demo

Install the package from the repository root inside a Python 3.10+ virtual environment. Because the HKO sample ships inside the package, you can run the demo from any working directory; just point `--output` at a fresh folder:

```sh
python -m pip install -e ".[test]"
python -m intracity_gnn.demo --output runs/hko
```

Once installed, the demo runs completely offline on CPU (the CLI caps PyTorch at two CPU threads to keep small runs predictable). Want to test the same workflow on your own station file? Just pass `--data path/to/network.npz`.

For each model family, the demo trains four candidate configurations for up to five epochs, picks the top two by validation RMSE, and averages their forecasts. As a sanity-check baseline, persistence simply holds each station's last observed temperature flat across all six forecast hours.

After it finishes, check `runs/hko/comparison.csv` for the held-out scores, and `runs/hko/gsage/forecast.csv` for the 96 out-of-sample predictions beyond the end of the week (each row gives the station index, coordinates, last observed hour, lead time, valid time and predicted temperature in °C).

### What the demo actually measures

The bundled week splits chronologically into five training days (29 January–2 February 2019), one validation day (3 February) and one test day (4 February). Each held-out day gives 19 complete six-hour target windows, issued hourly from 23:00 the previous evening through 17:00 that afternoon. The final forecast in `forecast.csv` starts from 4 February at 23:00 and looks into 5 February (00:00–05:00 on the archive clock), so those future hours are naturally left out of scoring.

Here is what an example CPU run with seed 42 produces (RMSE in °C, pooling every station, origin and lead with equal weight):

| Forecast | 1 h | 3 h | 6 h | Pooled 1–6 h |
|---|---:|---:|---:|---:|
| Persistence | 1.087 | 2.520 | 4.113 | 2.922 |
| LSTM ensemble | 1.564 | 2.115 | 2.719 | 2.246 |
| GraphSAGE ensemble | 1.683 | 2.236 | 2.743 | 2.357 |
| GATv2 ensemble | 2.008 | 2.575 | 3.047 | 2.586 |

On this short winter week, plain persistence still wins at the 1-hour lead. At 3 hours, LSTM and GraphSAGE pull ahead of persistence, and at 6 hours all three neural ensembles beat it. Of course, a single test day cannot establish seasonal skill, so treat this table as a sanity check rather than a benchmark (and expect minor drift across PyTorch versions or hardware).

## How the models work

Each station receives nine hourly input features. A shared LSTM first encodes every station's own history; the two graph models then exchange those representations across the network before a linear head predicts all six future hours in one pass.

| Family | Spatial step | Question it helps answer |
|---|---|---|
| `lstm` | No exchange between stations | How far can each station get from its own history alone? |
| `gsage` | Mean aggregation on a symmetric nearest-neighbor graph | Does local spatial averaging help? |
| `gat` | Multi-head GATv2 attention on incoming station edges | Does learning separate weights for incoming neighbors help? |

Station edges are built from [Euclidean distance in longitude/latitude degrees](data.md), and every station gets a single self-loop. GraphSAGE always symmetrizes the graph by adding any missing reverse edges, so every station sees at least *k* other neighbors (note that with explicit self-loops and PyG's default `root_weight=True`, a station's own encoding enters both the neighborhood mean and the separate root projection).

### Which neighbors does GATv2 actually listen to?

In PyTorch Geometric, message passing aggregates at the receiving end of each edge. You can control GATv2's edge direction with `--gat-graph` across `train`, `search` and `demo`, and `infer` automatically reuses whatever choice was saved with the run:

| `--gat-graph` | Incoming messages each station receives (in addition to itself) |
|---|---|
| `out-knn` (default) | From stations that chose it among their *k* nearest (a peripheral station may receive none). |
| `in-knn` | From its own *k* nearest neighbors. |
| `symmetric` | From both sets with duplicates removed, matching GraphSAGE at the same *k*. |

We keep `out-knn` as the default to stay faithful to the original paper's edge convention, with one quirk worth knowing up front: because PyG aggregates along incoming edges, a remote station that nobody picks as a nearest neighbor only sees its own self-loop. In the HKO network, station 1 (zero-based) receives no neighbor messages at all for *k* from 1 to 8, and at *k* = 1 seven of the 16 stations end up self-only. That means default GATv2 and GraphSAGE differ in graph connectivity as well as aggregation. If you want a fair comparison on identical edges, pass `--gat-graph symmetric` with the same `--neighbors`, station set and history length:

```sh
python -m intracity_gnn.train --family gat --gat-graph symmetric --neighbors 4 --history 12 --epochs 5 --output runs/gat-symmetric
```

If you want to inspect learned spatial weights directly, the [model code](../intracity_gnn/models.py) also exposes the last GAT layer's attention coefficients via `return_attention=True`.

## Running individual steps

**Train a single model** with a 12-hour history (swap `--family` to `lstm` or `gat` to keep the exact same data and scoring pipeline):

```sh
python -m intracity_gnn.train --family gsage --history 12 --neighbors 4 --epochs 5 --output runs/single
```

**Search and ensemble** one model family with Optuna TPE. The first command optimizes validation RMSE, restores each selected trial's best validation checkpoint and scores the ensemble on the test split; the second recomputes those scores directly from the saved arrays without retraining:

```sh
python -m intracity_gnn.search --family gsage --trials 6 --top 2 --epochs 5 --output runs/tuned
python -m intracity_gnn.ensemble --runs runs/tuned
```

**Forecast from a saved run**, using either a single training folder or a completed search directory. The example below forecasts the first six test hours; leave off `--origin` to forecast right after the final observation in the input file:

```sh
python -m intracity_gnn.infer runs/tuned --origin 2019-02-03T23 --output runs/forecast.csv
```

All three commands (`train`, `search`, `infer`) accept `--data` for your own network and `--device cuda:0` if you have a compatible GPU. See [the data guide](data.md) for the expected file layout.

## What a search writes to disk

| File under a search directory | Contents |
|---|---|
| `trials.csv` | All tried configurations, seeds, epoch counts and validation ranking, followed by any failed or interrupted fits |
| `study.sqlite3` | Local Optuna database for [resuming an interrupted search](search.md) |
| `search.json` | Selected members, sampler settings, pooled and per-lead RMSE, MAE and signed bias |
| `ensemble.npz` | Ensemble forecasts and observed temperatures in °C, alongside valid times |
| `trial-*/summary.json` | Architecture settings, station order, training normalization stats and split scores |
| `trial-*/model.pth` | Weights from the epoch with the lowest validation RMSE |
| `trial-*/val.npz` and `test.npz` | Validation arrays for every completed trial, and test arrays for selected members only |

Loading a saved forecast cube in NumPy takes three lines:

```python
import numpy as np

with np.load("runs/hko/gsage/ensemble.npz") as result:
    print(result["prediction"].shape)  # (19 origins, 16 stations, 6 leads)
    print(result["time"][0])           # six valid hours for the first forecast
    print(result["target"][0, 0])      # observed temperatures at station 0
```

## License, research scope and citation

The software and documentation are released under the [MIT License](../LICENSE). The bundled HKO sample retains its [CC BY 4.0 attribution](../NOTICE) from the original Zenodo deposit.

This repository provides a clean, self-contained implementation of the workflow with complete six-hour forecast windows, explicit graph options and an Optuna search. If you are looking for the historical experiment settings, archived predictions or original model files from the paper, please use the [original Zenodo record](https://doi.org/10.5281/zenodo.17900788). Fresh runs here can differ from published tables whenever the input period, graph construction, search or evaluation coverage differs.

If you find this work useful, please cite Han Wang, Jianheng Tang, Jize Zhang and Jiachuan Yang (2026), [*Intra-city scale graph neural networks enhance short-term air temperature forecasting*](https://doi.org/10.5194/acp-26-947-2026), *Atmospheric Chemistry and Physics*, 26, 947–961. See [NOTICE](../NOTICE) for full attribution details and a summary of changes from the archived scripts.

To run the test suite from the repository root, use `python -m pytest -q`. The demo numbers above were checked on Linux CPU with Python 3.10, NumPy 2.2.6, PyTorch 2.9.0, PyTorch Geometric 2.7.0 and Optuna 4.8.0.
