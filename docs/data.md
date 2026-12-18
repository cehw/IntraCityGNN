# Hourly station data

[IntraCityGNN](README.md) · [Hyperparameter search](search.md)

## Training files

A compressed NumPy file contains a dense sequence of hourly observations. Put every station on the same clock and keep the station order fixed. Each successive row advances one hour. Fill gaps and resolve duplicated hours before export. Use at least two stations.

| Key | Value |
|---|---|
| `values` | Finite numeric array of shape [hours, stations, 9] |
| `features` | Array of nine field names in the order below |
| `start` | Scalar NumPy datetime on a whole hour, specifying row zero |
| `train_end` | Integer index of the first validation hour |
| `val_end` | Integer index of the first test hour |

The fields follow the order in [the loader](../intracity_gnn/data.py). Keep the same units in training and inference.

| Index | Name | Meaning |
|---:|---|---|
| 0 | `temp` | Air temperature in °C, also the forecast target |
| 1, 2 | `wind_v`, `wind_u` | Northward and eastward wind components, respectively |
| 3 | `hour` | Hour of day, 0–23 |
| 4 | `day_of_year` | Calendar day, 1–365 or 366 |
| 5 | `month` | Month, 1–12 |
| 6, 7 | `lon`, `lat` | Station longitude and latitude in degrees |
| 8 | `alt` | Station elevation in metres |

Here is a runnable example that prepares a four-station network from the HKO week. Replace the subset with your own array, start hour and boundaries.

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

For inference, use the same coordinates, elevations, order and nine inputs as in training. You may omit `train_end` and `val_end`. Supply enough hours up to and including the chosen origin for the longest selected history. No future labels are needed. For example, a 12-hour model forecasting from 23:00 needs observations from 12:00 through 23:00.

Station coordinates and altitudes must remain fixed. Inference accepts exact values and float32 rounding of the same values in either precision direction. The model uses the stored training coordinates and altitude for the static inputs and graph.

Nearest neighbors are determined by Euclidean distance in longitude/latitude degrees. The east–west distance represented by a degree of longitude decreases with latitude. This approximation can change neighbor rankings even in a local network. For high latitudes or a network spanning ±180° longitude, use a suitable projected or geodesic distance before interpreting the graph.

## Time and scaling

For a first target at row *t* and history length *H*, the model sees rows *t − H* through *t − 1* and predicts temperature for *t* through *t + 5*. All six targets must belong to the same split. Historical inputs may cross a split boundary. As the origin advances, later forecasts can use observations that have become available since the previous origin.

A training segment needs at least *H + 6* rows when no preceding observations are available. Validation and test segments each need at least six rows. The HKO example with *H = 12* has 103 training windows, 19 validation windows and 19 test windows. For example, the first test forecast consumes observations through 3 February at 23:00 and predicts 4 February from 00:00 through 05:00.

The loader fits each feature's mean and population standard deviation over training hours and stations in float64. Constant features use a scale of one. Model tensors use float32. Saved predictions and observations are in °C. Output timestamps use the supplied clock without a time-zone conversion.

## Original HKO array

To use the full study input, download `MetData_201501202201.npy` from [Zenodo](https://zenodo.org/records/17900788) into `data/`. The dedicated loader selects nine columns from the archived [61,370, 16, 13] array. It fits on 2016–2019 and evaluates on 2020 for validation and 2021 for testing. Observations before 2016 can supply input history. Complete six-hour targets yield 8,779 validation and 8,755 test windows.

```sh
python -m examples.extract data/MetData_201501202201.npy data/rebuilt-week.npz
python -m intracity_gnn.train --data data/MetData_201501202201.npy --output runs/full --epochs 1 --hidden 16 --batch-size 128
```

The first command recreates the seven-day sample and its split metadata. The second is a one-epoch check of the full data path. No original weights or prediction logs are required.
