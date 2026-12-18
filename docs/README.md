# IntraCityGNN

Forecast the next **six hours of air temperature at every station** in a local network. Compare a station-wise LSTM with GraphSAGE and GATv2, search over the history length and graph structure, and combine forecasts from the best validation runs.

Based on [Wang et al. (2026), Atmospheric Chemistry and Physics](https://doi.org/10.5194/acp-26-947-2026). This implementation includes a [week of hourly Hong Kong Observatory data](../intracity_gnn/hko-week.npz) for 16 stations. All models train locally from scratch.

[Use your own observations](data.md) · [Configure the search](search.md) · [Source and attribution](../NOTICE)

## Run the HKO demo

Install from the repository root in a Python 3.10+ virtual environment. The sample ships with the package, so you can run the second command from any directory. Choose a new output directory.

```sh
python -m pip install -e ".[test]"
python -m intracity_gnn.demo --output runs/hko
```

The demo runs offline on a CPU after installation. The CLI uses up to two PyTorch CPU threads. Pass `--data path/to/network.npz` to try the same workflow on your own station file. It trains four configurations per model family for up to five epochs each, selects two per family by validation RMSE and averages their predictions. A persistence forecast repeats each station's last observed temperature for all six leads.

Start with `runs/hko/comparison.csv` for held-out scores. Open `runs/hko/gsage/forecast.csv` for the 96 predictions beyond the end of the sample. Each row identifies the station, coordinates, last observed hour, lead, valid time and temperature in °C.

### What the demo measures

The first five days (29 January–2 February 2019) supply training data. The following two days supply validation and test data, respectively. Each held-out day has 19 complete six-hour target windows, issued from 23:00 the previous day through 17:00 that day. The final forecast uses observations through 4 February at 23:00 and covers 5 February from 00:00 through 05:00 on the archive clock. Those future hours are excluded from scoring.

An example CPU run with seed 42 gave the following RMSEs in °C. The pooled score weights each station, origin and lead equally.

| Forecast | 1 h | 3 h | 6 h | Pooled 1–6 h |
|---|---:|---:|---:|---:|
| Persistence | 1.087 | 2.520 | 4.113 | 2.922 |
| LSTM ensemble | 1.564 | 2.115 | 2.719 | 2.246 |
| GraphSAGE ensemble | 1.683 | 2.236 | 2.743 | 2.357 |
| GATv2 ensemble | 2.008 | 2.575 | 3.047 | 2.586 |

Persistence had the lowest one-hour error in this example. The three learned ensembles had lower six-hour errors. A single test day is too short to establish model skill across seasons. Results can vary with software versions and hardware.

## How the models work

Every station has nine hourly inputs. A shared LSTM encodes each station's own history. The two graph models exchange those encodings before a linear head predicts all six temperatures in one pass.

| Family | Spatial step | Useful comparison |
|---|---|---|
| `lstm` | No exchange between stations | How much can each station predict from its own history? |
| `gsage` | Mean aggregation on a symmetric nearest-neighbor graph | Does local averaging help? |
| `gat` | Multi-head GATv2 attention on incoming station edges | Does learning a different weight for each incoming neighbor help? |

Stations connect by [distance in longitude and latitude degrees](data.md). Every node has one self-loop. GraphSAGE adds missing reverse edges, so each station has at least *k* other neighbors. Its own encoding enters both the neighborhood mean and the separate root projection.

### Which neighbors does GATv2 hear from?

PyG aggregates messages at the receiving end of each edge. The graph option is shared by `train`, `search` and `demo`. Inference reuses the saved choice.

| `--gat-graph` | Messages received by each station, in addition to its own |
|---|---|
| `out-knn` (default) | From stations that selected it among their *k* nearest. A station can receive none. |
| `in-knn` | From exactly its own *k* nearest neighbors. |
| `symmetric` | From both sets, with duplicates removed. This matches GraphSAGE at the same *k*. |

The default preserves the original edge direction. In the HKO example, station 1 (zero-based) receives only its own message for *k* from 1 to 8. At *k* = 1, seven of the 16 stations have this property. The default GATv2 and GraphSAGE models therefore differ in connectivity as well as aggregation. For a comparison on the same edges, use `--gat-graph symmetric` with the same `--neighbors` value, station set and history length.

```sh
python -m intracity_gnn.train --family gat --gat-graph symmetric --neighbors 4 --history 12 --epochs 5 --output runs/gat-symmetric
```

The [model code](../intracity_gnn/models.py) exposes the last GAT layer's attention coefficients via `return_attention=True`.

## Run individual steps

**Train a single model** with a 12-hour history. Change `--family` to `lstm` or `gat` to use the same data and scoring procedure.

```sh
python -m intracity_gnn.train --family gsage --history 12 --neighbors 4 --epochs 5 --output runs/single
```

**Search and ensemble** one model family. The command runs TPE optimization, restores the best validation epoch for each selected trial and scores the ensemble. The second command recomputes the scores from the saved arrays without training.

```sh
python -m intracity_gnn.search --family gsage --trials 6 --top 2 --epochs 5 --output runs/tuned
python -m intracity_gnn.ensemble --runs runs/tuned
```

**Predict from a saved run.** Supply either a single run or a completed search directory. This example forecasts the first six test hours. Omitting `--origin` uses the last observation in the input.

```sh
python -m intracity_gnn.infer runs/tuned --origin 2019-02-03T23 --output runs/forecast.csv
```

Training, search and inference accept `--data` for a different network and `--device cuda:0` for a compatible GPU. See the [input format and examples](data.md) for training and inference-only files.

## Inspect a search

| File under a search directory | Contents |
|---|---|
| `trials.csv` | Configurations, seeds, epoch counts and validation ranking, followed by failed or interrupted fits |
| `study.sqlite3` | Local Optuna history for [resuming an interrupted search](search.md) |
| `search.json` | Selected members, sampler settings, pooled and per-lead scores, MAE and signed bias |
| `ensemble.npz` | Ensemble forecasts and observations in °C, with valid times |
| `trial-*/summary.json` | Architecture, station order, training statistics and scores |
| `trial-*/model.pth` | Locally trained weights from the lowest validation RMSE epoch |
| `trial-*/val.npz` and `test.npz` | Validation arrays for each trial and test arrays for selected members |

Read a saved forecast cube with NumPy.

```python
import numpy as np

with np.load("runs/hko/gsage/ensemble.npz") as result:
    print(result["prediction"].shape)  # (19 origins, 16 stations, 6 leads)
    print(result["time"][0])           # six valid hours for the first forecast
    print(result["target"][0, 0])      # observed temperatures at station 0
```

## License, research scope and citation

The software and documentation use the [MIT License](../LICENSE). The HKO sample retains [CC BY 4.0 attribution](../NOTICE) from the Zenodo record.

This repository implements the modeling workflow with complete forecast windows, explicit graph choices and an Optuna search. For historical experiment settings, predictions and model files, use the [original Zenodo record](https://doi.org/10.5281/zenodo.17900788). New runs can differ from the paper because the input period, graph construction, search and evaluation coverage can differ.

If you use this work, cite Han Wang, Jianheng Tang, Jize Zhang and Jiachuan Yang (2026), [*Intra-city scale graph neural networks enhance short-term air temperature forecasting*](https://doi.org/10.5194/acp-26-947-2026), Atmospheric Chemistry and Physics, 26, 947–961. The [attribution notice](../NOTICE) describes the archived material, license and changes.

Run the tests from the repository root with `python -m pytest -q`. The demo was tested on Linux CPU with Python 3.10, NumPy 2.2.6, PyTorch 2.9.0, PyTorch Geometric 2.7.0 and Optuna 4.8.0.
