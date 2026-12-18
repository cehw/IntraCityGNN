"""End-to-end forecasts using freshly trained HKO models."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from intracity_gnn.infer import forecast, write_csv
from intracity_gnn.train import parser, run

DEMO = Path(__file__).resolve().parents[1] / "examples" / "hko-week.npz"
ORIGIN = "2019-02-03T23"


def train(folder, history, family="gsage"):
    args = parser().parse_args([
        "--data", str(DEMO), "--output", str(folder), "--family", family, "--epochs", "1",
        "--hidden", "8", "--history", str(history),
    ])
    run(args)
    return folder


@pytest.mark.parametrize("family", ["gsage", "gat", "lstm"])
def test_forecast_matches_first_test_window_and_needs_no_labels(tmp_path, family):
    folder = train(tmp_path / family, 12, family)
    hour, coordinates, prediction = forecast(folder, DEMO, origin=ORIGIN)
    with np.load(folder / "test.npz") as evaluation:
        np.testing.assert_array_equal(hour + np.arange(1, 7), evaluation["time"][0])
        # FP32 kernels may round differently for a single graph and a batch.
        np.testing.assert_allclose(prediction, evaluation["prediction"][0], atol=1e-5, rtol=0)

    # The last twelve observed hours alone suffice, even without training rows.
    with np.load(DEMO) as week:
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


def test_selected_members_average_at_same_origin_and_write_six_leads(tmp_path):
    short = train(tmp_path / "short", 6)
    long = train(tmp_path / "long", 24)
    (tmp_path / "search.json").write_text(
        json.dumps({"selected": ["long", "short"]}), encoding="utf-8"
    )
    hour, coordinates, prediction = forecast(tmp_path, DEMO)
    assert hour == np.datetime64("2019-02-04T23")
    expected = (forecast(short, DEMO)[2] + forecast(long, DEMO)[2]) / 2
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
        forecast(folder, DEMO, origin="2019-01-29T10")
    with pytest.raises(ValueError, match="whole hour"):
        forecast(folder, DEMO, origin="2019-02-03T23:30")
    with np.load(DEMO) as week:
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
