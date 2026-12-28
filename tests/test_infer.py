"""End-to-end forecasts using freshly trained HKO models."""

import csv
import json

import numpy as np
import pytest

from intracity_gnn.data import WEEK
from intracity_gnn.infer import forecast, write_csv
from intracity_gnn.train import parser, run

ORIGIN = "2019-02-03T23"


def train(folder, history, family="gsage", data=WEEK):
    args = parser().parse_args([
        "--data", str(data), "--output", str(folder), "--family", family, "--epochs", "1",
        "--hidden", "8", "--history", str(history),
    ])
    run(args)
    return folder


@pytest.mark.parametrize("family", ["gsage", "gat", "lstm"])
def test_forecast_matches_first_test_window_and_needs_no_labels(tmp_path, family):
    folder = train(tmp_path / family, 12, family)
    hour, coordinates, prediction = forecast(folder, WEEK, origin=ORIGIN)
    with np.load(folder / "test.npz") as evaluation:
        np.testing.assert_array_equal(hour + np.arange(1, 7), evaluation["time"][0])
        # FP32 kernels may round differently for a single graph and a batch.
        np.testing.assert_allclose(prediction, evaluation["prediction"][0], atol=1e-5, rtol=0)

    # The last twelve observed hours alone suffice, even without training rows.
    with np.load(WEEK) as week:
        values, features = week["values"], week["features"]
    path = tmp_path / "history.npz"
    np.savez(path, values=values[132:144], start=hour - 11, features=features)
    latest, _, actual = forecast(folder, path)
    assert latest == hour
    np.testing.assert_array_equal(actual, prediction)

    values[144:, :, 0] += 50
    np.savez(path, values=values, start=hour - 143, features=features)
    np.testing.assert_array_equal(forecast(folder, path, origin=hour)[2], prediction)
    np.testing.assert_array_equal(coordinates, values[143, :, 6:8])


@pytest.mark.parametrize("training_dtype,history_dtype", [
    (np.float64, np.float32), (np.float32, np.float64),
])
def test_mixed_precision_uses_training_station_metadata(tmp_path, training_dtype, history_dtype):
    with np.load(WEEK) as week:
        sample = dict(week)
    # HKO elevations are integral. Exercise rounding of elevation as well.
    sample["values"][:, :, 8] += 0.1
    history = sample["values"][-12:].astype(history_dtype)
    sample["values"] = sample["values"].astype(training_dtype)
    training = tmp_path / "training.npz"
    np.savez(training, **sample)
    folder = train(tmp_path / "model", 12, data=training)
    path = tmp_path / "history.npz"
    metadata = dict(start=sample["start"] + len(sample["values"]) - 12, features=sample["features"])
    np.savez(path, values=history, **metadata)
    _, coordinates, actual = forecast(folder, path)
    np.testing.assert_array_equal(coordinates, sample["values"][0, :, 6:8])

    # Keep the same weather observations and restore the exact training metadata.
    canonical = history.astype(np.float64)
    canonical[:, :, 6:] = sample["values"][0, :, 6:]
    np.savez(path, values=canonical, **metadata)
    np.testing.assert_array_equal(actual, forecast(folder, path)[2])

    # A changed coordinate in even one observation is a genuine mismatch.
    history[0, 0, 6] += 1e-4
    np.savez(path, values=history, **metadata)
    with pytest.raises(ValueError, match="coordinates"):
        forecast(folder, path)


def test_selected_members_average_at_same_origin_and_write_six_leads(tmp_path):
    short = train(tmp_path / "short", 6)
    long = train(tmp_path / "long", 24)
    (tmp_path / "search.json").write_text(
        json.dumps({"selected": ["long", "short"]}), encoding="utf-8"
    )
    hour, coordinates, prediction = forecast(tmp_path, WEEK)
    assert hour == np.datetime64("2019-02-04T23")
    expected = (forecast(short, WEEK)[2] + forecast(long, WEEK)[2]) / 2
    np.testing.assert_array_equal(prediction, expected)
    path = tmp_path / "output" / "forecast.csv"
    write_csv(path, hour, coordinates, prediction)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 96
    assert rows[0]["valid_time"] == "2019-02-05T00"
    assert rows[-1]["valid_time"] == "2019-02-05T05"
    assert rows[-1]["station_index"] == "15" and rows[-1]["lead_hours"] == "6"
    assert float(rows[-1]["temperature_c"]) == prediction[15, 5]


def test_rejects_bad_origin_or_station_order(tmp_path):
    folder = train(tmp_path / "model", 12)
    with pytest.raises(ValueError, match="needs 12"):
        forecast(folder, WEEK, origin="2019-01-29T10")
    with pytest.raises(ValueError, match="whole hour"):
        forecast(folder, WEEK, origin="2019-02-03T23:30")
    with np.load(WEEK) as week:
        swapped = dict(week)
    path = tmp_path / "swapped.npz"
    swapped["values"] = swapped["values"][:, ::-1]
    np.savez(path, **swapped)
    with pytest.raises(ValueError, match="coordinates"):
        forecast(folder, path)
    swapped["values"] = swapped["values"][:, ::-1]
    swapped["values"][:, :, 8] = 0
    np.savez(path, **swapped)
    with pytest.raises(ValueError, match="altitude"):
        forecast(folder, path)
