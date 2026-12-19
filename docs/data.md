# Hourly station data

[IntraCityGNN](README.md) · [Hyperparameter search](search.md)

## Training files

Training expects a compressed NumPy `.npz` archive holding a regular hourly time series across at least two stations. Before exporting, put every station on a shared hourly clock with a fixed station order, make sure each consecutive row advances by one hour, and fill any missing values or duplicate timestamps.

| Key | Value |
|---|---|
| `values` | Finite numeric array of shape `[hours, stations, 9]` |
| `features` | Array of the nine field names below, in exact order |
| `start` | Scalar NumPy datetime on a whole hour, marking row zero |
| `train_end` | Integer index of the first validation hour |
| `val_end` | Integer index of the first test hour |

The nine channels follow the order defined in [the loader](../intracity_gnn/data.py); just keep the same physical units across training and inference.

| Index | Name | Meaning |
|---:|---|---|
| 0 | `temp` | Air temperature in °C (also the forecast target) |
| 1, 2 | `wind_v`, `wind_u` | Northward and eastward wind components, respectively |
| 3 | `hour` | Hour of day, 0–23 |
| 4 | `day_of_year` | Calendar day, 1–365 or 366 |
| 5 | `month` | Month, 1–12 |
| 6, 7 | `lon`, `lat` | Station longitude and latitude in degrees |
| 8 | `alt` | Station elevation in metres |

To see the format in action, this snippet carves a four-station subset out of the bundled HKO week. Swap in your own array, start hour and split boundaries when you are ready for real data:

```python
from pathlib import Path

import numpy as np
from intracity_gnn.data import FEATURES, WEEK

Path("data").mkdir(exist_ok=True)
with np.load(WEEK) as hko:
    values = hko["values"][:, :4, :]

np.savez_compressed(
    "data/network.npz",
    values=values,
    features=FEATURES,
    start=np.datetime64("2019-01-29T00", "h"),
    train_end=120,
    val_end=144,
)
```

```sh
python -m intracity_gnn.train --data data/network.npz --history 12 --neighbors 2 --output runs/network
python -m intracity_gnn.infer runs/network --data data/network.npz --output runs/network.csv
```

For inference-only files, keep the same nine inputs, station order, coordinates and elevations used in training, and feel free to omit `train_end` and `val_end`. You only need enough history up through the chosen origin to cover the longest lookback in your model or ensemble, with no future labels needed. For instance, a 12-hour model issuing a forecast at 23:00 just needs observations from 12:00 through 23:00.

Coordinates and altitudes must stay constant over time. Inference accepts either exact training values or `float32` roundings of them (in either direction), and then restores the stored training coordinates and altitudes for the static inputs and station graph so minor precision differences do not drift the scaling.

One geographic caveat worth keeping in mind: nearest neighbors are computed with Euclidean distance in raw longitude/latitude degrees, matching the original Hong Kong study. Because a degree of longitude shrinks with latitude, degree-space rankings can differ slightly from great-circle distance even on a small local network. If your stations sit at high latitudes or span ±180° longitude, you may want to account for projected or geodesic distances before interpreting the learned graph.

## Time windows and scaling

For a forecast whose first target sits at row *t* with history length *H*, the model reads rows *t − H* through *t − 1* and predicts temperature for rows *t* through *t + 5*. Every target hour in a six-hour window must stay inside its own split, while historical context is allowed to reach back across a split boundary (just like operational forecasting, where each new origin can use the observations that arrived since the previous hour).

When no earlier context precedes the training split, training needs at least *H + 6* rows, while validation and test each need at least six rows. With *H = 12*, the bundled HKO week produces 103 training, 19 validation and 19 test windows. For example, the first test forecast reads observations through 3 February at 23:00 and predicts 4 February from 00:00 through 05:00.

Normalization statistics (mean and population standard deviation per feature) are fit strictly on training hours and stations in `float64`, with constant features given a scale of 1. Model tensors run in `float32`, while saved predictions and targets are converted back to °C. Output timestamps stay on whatever clock you supply, with no time-zone conversion.

## Using the full HKO Zenodo archive

If you want to work with the full multi-year study dataset, download `MetData_201501202201.npy` from [Zenodo](https://zenodo.org/records/17900788) into `data/`. The built-in archive loader picks out the nine input columns from the `[61,370, 16, 13]` tensor, fits on 2016–2019 (allowing pre-2016 rows to supply early input history), and evaluates on 2020 for validation (8,779 complete six-hour windows) and 2021 for testing (8,755 windows).

```sh
python -m examples.extract data/MetData_201501202201.npy data/rebuilt-week.npz
python -m intracity_gnn.train --data data/MetData_201501202201.npy --output runs/full --epochs 1 --hidden 16 --batch-size 128
```

The first command regenerates the seven-day sample and its split metadata; the second runs a one-epoch check on the full data path, without needing any archived weights or prediction logs.
