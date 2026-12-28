"""Exercise actual demo data and edge cases at hourly split boundaries."""

import numpy as np
import pytest
import torch

from intracity_gnn.data import (
    FEATURES, WEEK as DEMO, Windows, batch_edges, load_data, read_observations, specifications,
    station_edges, write_demo,
)


def test_week_has_no_target_leakage_or_missing_endpoint():
    assert specifications(DEMO) == (16, 114)
    data = load_data(DEMO, 12)
    assert [len(split) for split in (data.train, data.val, data.test)] == [103, 19, 19]
    with np.load(DEMO) as week:
        raw = week["values"]
    np.testing.assert_allclose(data.mean, raw[:120].mean(axis=(0, 1)), rtol=1e-12)
    np.testing.assert_allclose(data.scale, raw[:120].std(axis=(0, 1)), rtol=1e-12)
    for split, first, end in ((data.train, 12, 120), (data.val, 120, 144), (data.test, 144, 168)):
        x, y, t = split[0]
        last = split[len(split) - 1][2]
        assert t == first and last + 6 == end
        assert x.shape == (16, 12, 9)
        # A float32 standardize / inverse-transform cycle at about 20 degrees.
        np.testing.assert_allclose(data.degrees(x[:, -1, 0].numpy()), raw[t - 1, :, 0],
                                   rtol=0, atol=4e-6)
        np.testing.assert_allclose(data.degrees(y.numpy()), raw[t:t + 6, :, 0].T,
                                   rtol=0, atol=4e-6)
    assert data.dates([last])[0, -1] == np.datetime64("2019-02-04T23")


def test_one_window_and_impossible_history():
    values = torch.arange(8).reshape(8, 1, 1)
    split = Windows(values, first=2, stop=3, history=2)
    assert len(split) == 1
    assert split[0][1].tolist() == [[2, 3, 4, 5, 6, 7]]
    with pytest.raises(ValueError, match="Insufficient"):
        load_data(DEMO, 115)


def test_extraction_creates_parent_directories(tmp_path, monkeypatch):
    from intracity_gnn import data

    with np.load(DEMO) as original:
        week = original["values"]
    monkeypatch.setattr(data, "read_archive", lambda path: week)
    monkeypatch.setattr(data, "START", data.DEMO_START)
    dest = tmp_path / "new" / "data" / "week.npz"
    write_demo(tmp_path / "source.npy", dest)
    np.testing.assert_array_equal(read_observations(dest)[0], week)


def test_direction_and_disjoint_batches():
    coords = [[0, 0], [1, 0], [4, 0]]
    edges = station_edges(coords, 1, symmetric=False)
    assert edges.tolist() == [[0, 0, 1, 1, 2, 2], [0, 1, 1, 0, 2, 1]]
    symmetric = station_edges(coords, 1, symmetric=True)
    pairs = set(map(tuple, symmetric.T.tolist()))
    assert len(pairs) == 7
    assert all((j, i) in pairs for i, j in pairs)
    assert torch.equal(batch_edges(edges, 2, 3), torch.cat((edges, edges + 3), dim=1))
    with pytest.raises(ValueError, match="neighbors"):
        station_edges(coords, 3, symmetric=True)


def test_train_statistics_do_not_depend_on_held_out_hours(tmp_path):
    with np.load(DEMO) as sample:
        changed = dict(sample)
    changed["values"][120:, :, 0] -= 50
    path = tmp_path / "cold.npz"
    np.savez(path, **changed)
    original = load_data(DEMO, 6)
    cold = load_data(path, 6)
    np.testing.assert_array_equal(cold.mean, original.mean)
    np.testing.assert_array_equal(cold.scale, original.scale)
    assert cold.degrees(cold.test[0][1].numpy()).max() < 0


@pytest.fixture
def stations():
    values = np.zeros((30, 3, len(FEATURES)), dtype=np.float32)
    values[:, :, 0] = np.arange(30)[:, None] - 4
    values[:, :, 3] = np.arange(30)[:, None] % 24
    values[:, :, 4] = 1 + np.arange(30)[:, None] // 24
    values[:, :, 5] = 1
    values[:, :, 6] = [114.110, 114.135, 114.160]
    values[:, :, 7] = 22.25
    return dict(values=values, start=np.datetime64("2024-01-01T00"), features=FEATURES)


def test_custom_network_split_offsets_and_float32_coordinates(stations, tmp_path):
    path = tmp_path / "stations.npz"
    np.savez(path, **stations, train_end=18, val_end=24)
    assert specifications(path) == (3, 12)
    data = load_data(path, 12)
    assert [len(split) for split in (data.train, data.val, data.test)] == [1, 1, 1]
    assert [split[0][2] for split in (data.train, data.val, data.test)] == [12, 18, 24]
    assert data.dates([24])[0, -1] == np.datetime64("2024-01-02T05")
    # Nearby stations need accurate centering even for float32 input files.
    expected = stations["values"][:18].astype(np.float64)
    np.testing.assert_array_equal(data.mean, expected.mean(axis=(0, 1)))
    assert data.scale[6] == expected.std(axis=(0, 1))[6]
    assert data.scale[7] == 1
    assert torch.isfinite(data.train.values).all()


def test_short_history_needs_no_targets_or_splits(stations, tmp_path):
    path = tmp_path / "recent.npz"
    stations["values"] = stations["values"][:4]
    np.savez(path, **stations)
    values, start = read_observations(path)
    assert start == stations["start"]
    np.testing.assert_array_equal(values, stations["values"])
    with pytest.raises(ValueError, match="train_end and val_end"):
        load_data(path, 4)


@pytest.mark.parametrize("ends", [
    {"train_end": 18}, {"train_end": 17.5, "val_end": 24},
    {"train_end": 6, "val_end": 24}, {"train_end": 19, "val_end": 24},
    {"train_end": 18, "val_end": 25},
])
def test_invalid_split_boundaries(stations, tmp_path, ends):
    path = tmp_path / "invalid.npz"
    np.savez(path, **stations, **ends)
    with pytest.raises(ValueError, match="offsets|split"):
        specifications(path)


def test_misaligned_stations_and_nonfinite_input(stations, tmp_path):
    path = tmp_path / "invalid.npz"
    stations.update(train_end=18, val_end=24)
    stations["values"][-1] = stations["values"][-1, ::-1]
    np.savez(path, **stations)
    with pytest.raises(ValueError, match="Station order"):
        load_data(path, 4)
    stations["values"][-1] = stations["values"][-2]
    stations["values"][-1, 0, 0] = np.nan
    np.savez(path, **stations)
    with pytest.raises(ValueError, match="finite"):
        load_data(path, 4)


def test_hourly_clock_and_feature_order(stations, tmp_path):
    path = tmp_path / "invalid.npz"
    np.savez(path, **dict(stations, start=np.datetime64("2024-01-01T00:30")))
    with pytest.raises(ValueError, match="whole hour"):
        read_observations(path)
    np.savez(path, **dict(stations, features=FEATURES[::-1]))
    with pytest.raises(ValueError, match="features"):
        read_observations(path)
