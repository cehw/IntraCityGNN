"""Hourly inputs, station graphs and lazy, forecast-aligned windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

FEATURES = ("temp", "wind_v", "wind_u", "hour", "day_of_year", "month", "lon", "lat", "alt")
COLUMNS = (0, 1, 2, 7, 8, 9, 10, 11, 12)
HORIZON = 6
START = np.datetime64("2015-01-01T00", "h")
DEMO_START = np.datetime64("2019-01-29T00", "h")
DEMO_HOURS = 7 * 24
WEEK = Path(__file__).resolve().with_name("hko-week.npz")


def hour_index(date):
    return int((np.datetime64(date, "h") - START) / np.timedelta64(1, "h"))


def read_archive(path):
    """Read the 13-column Zenodo tensor in its original station order."""
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if raw.shape != (61370, 16, 13):
        raise ValueError(f"Expected the Zenodo array (61370, 16, 13), got {raw.shape}")
    return raw[:, :, COLUMNS]


def write_demo(source, destination):
    """Extract a contiguous week of training observations, retaining float64 precision."""
    start = hour_index(DEMO_START)
    week = read_archive(source)[start:start + DEMO_HOURS]
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, values=week, start=DEMO_START, features=FEATURES,
                        train_end=120, val_end=144)


def read_observations(path):
    """Read raw [hour, station, feature] observations and the first hour.

    Inference can supply just the history it needs. Split metadata is only
    required for training. The original Zenodo .npy has a known layout.
    """
    if Path(path).suffix == ".npy":
        return read_archive(path), START
    if Path(path).suffix != ".npz":
        raise ValueError("Expected a station .npz or the Zenodo .npy")
    with np.load(path, allow_pickle=False) as source:
        if not {"values", "start", "features"}.issubset(source.files):
            raise ValueError("Provide values, start and features in the .npz")
        if not np.array_equal(source["features"], FEATURES):
            raise ValueError(f"Expected features in this order: {FEATURES}")
        start = source["start"]
        if start.shape or start.dtype.kind != "M" or start != start.astype("datetime64[h]"):
            raise ValueError("start must be a scalar datetime64 on a whole hour")
        values = source["values"]
    if (values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 2
            or values.shape[2] != len(FEATURES) or values.dtype.kind not in "iuf"):
        raise ValueError("Expected numeric values [hours, stations, 9] with at least two stations")
    return values, start.astype("datetime64[h]")[()]


def _training_bounds(path, values):
    """Return half-open row boundaries for training, validation and testing."""
    if Path(path).suffix == ".npy":
        return tuple(hour_index(str(y)) for y in (2016, 2020, 2021, 2022))

    # Access only the two small metadata fields here. np.load reads ZIP
    # members lazily, so the values array is decompressed just once.
    with np.load(path, allow_pickle=False) as source:
        ends = (source.get("train_end"), source.get("val_end"))
    if any(end is None or end.shape or end.dtype.kind not in "iu" for end in ends):
        raise ValueError("Training requires scalar integer train_end and val_end offsets")
    train_end, val_end = map(int, ends)
    if train_end <= HORIZON or val_end - train_end < HORIZON or len(values) - val_end < HORIZON:
        raise ValueError("Each split needs six target hours and training also needs history")
    return 0, train_end, val_end, len(values)


def specifications(path):
    """Number of stations and longest history with at least one training window."""
    values, _ = read_observations(path)
    bounds = _training_bounds(path, values)
    return values.shape[1], bounds[1] - HORIZON


def station_edges(lon_lat, neighbors, *, symmetric):
    """Return source-to-target edges in degree space with one self-loop per station.

    Out-kNN sends each station to its k nearest neighbors. PyG aggregates
    incoming messages, so a peripheral receiver may see only its self-loop.
    Reversing these edges gives in-kNN with k other senders per receiver.
    The symmetric variant adds missing reverse edges and removes duplicates.
    """
    coords = np.asarray(lon_lat, dtype=np.float64)
    count = len(coords)
    if not 1 <= neighbors < count:
        raise ValueError(f"neighbors must be between 1 and {count - 1}")
    delta = coords[:, None] - coords[None, :]
    d2 = np.sum(delta ** 2, axis=-1)
    np.fill_diagonal(d2, -1)
    nearest = np.argsort(d2, axis=1, kind="stable")[:, :neighbors + 1]
    source = np.repeat(np.arange(count), neighbors + 1)
    edges = np.stack((source, nearest.ravel()))
    if symmetric:
        edges = np.unique(np.concatenate((edges, edges[::-1]), axis=1), axis=1)
    return torch.as_tensor(edges, dtype=torch.long)


class Windows(Dataset):
    """Each item holds all stations for a single first target hour."""

    def __init__(self, values, first, stop, history):
        self.values = values
        self.first = first
        self.stop = stop
        self.history = history
        if history < 1 or first < history or stop <= first or stop + HORIZON - 1 > len(values):
            raise ValueError("Insufficient history or forecast targets for this split")

    def __len__(self):
        return self.stop - self.first

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        t = self.first + index
        x = self.values[t - self.history:t].transpose(0, 1)
        y = self.values[t:t + HORIZON, :, 0].transpose(0, 1)
        return x, y, t


@dataclass
class Data:
    train: Windows
    val: Windows
    test: Windows
    start: np.datetime64
    mean: np.ndarray
    scale: np.ndarray
    coordinates: np.ndarray
    altitude: np.ndarray

    def dates(self, indices):
        return self.start + np.asarray(indices)[:, None] + np.arange(HORIZON)

    def degrees(self, array):
        return array * np.float32(self.scale[0]) + np.float32(self.mean[0])


def load_data(path: Path, history: int):
    """Fit normalization on the training interval only. Bounds are half open.

    All splits retain every window with all six targets inside
    its split. Earlier observations can provide context across a split boundary.
    """
    values, start = read_observations(path)
    bounds = _training_bounds(path, values)
    if not 1 <= history <= bounds[1] - HORIZON:
        raise ValueError("Insufficient training hours for the requested history and six targets")
    if not np.isfinite(values).all():
        raise ValueError("Inputs must be finite before normalization")
    if not np.all(values[:, :, 6:] == values[0, :, 6:]):
        raise ValueError("Station order, longitude, latitude and altitude must stay fixed")
    train = values[bounds[0]:bounds[1]]
    mean = train.mean(axis=(0, 1), dtype=np.float64)
    scale = train.std(axis=(0, 1), dtype=np.float64)
    scale[np.ptp(train, axis=(0, 1)) == 0] = 1
    tensor = torch.tensor((values - mean) / scale, dtype=torch.float32)

    splits = [Windows(tensor, max(a, history), b - HORIZON + 1, history)
              for a, b in zip(bounds, bounds[1:])]
    return Data(*splits, start, mean, scale, values[0, :, 6:8].copy(), values[0, :, 8].copy())


def batch_edges(edges, batch_size, stations):
    """Offset node indices so station graphs from separate hours stay disjoint."""
    offset = torch.arange(batch_size, device=edges.device) * stations
    return (edges[:, None, :] + offset[None, :, None]).reshape(2, -1)
