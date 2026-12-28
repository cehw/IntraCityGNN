"""Exercise the ensemble with small, independently checkable forecasts."""

import json
import sys

import numpy as np
import pytest

from intracity_gnn.ensemble import evaluate_runs, main, metrics


def test_station_mean_and_pooled_rmse_are_different():
    forecast = np.array([[[0.0, 0.0], [4.0, 4.0]]])
    score = metrics(forecast, np.zeros_like(forecast))
    assert score["mean_station_rmse"] == 2
    assert score["rmse"] == np.sqrt(8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(2, 6), (1, 2, 6)])
def test_scores_keep_leads_and_bias_direction(dtype, shape):
    observed = np.full(shape, 20, dtype=dtype)
    error = np.array([[-1, 1, -2, 2, 0, 6], [1, -1, 2, -2, 0, 6]], dtype=dtype)
    scores = metrics(observed + error.reshape(shape), observed)
    # All inputs and sums are exact integers at both precisions.
    assert scores["lead_rmse"] == [1, 1, 2, 2, 0, 6]
    assert scores["bias"] == 1
    assert scores["mae"] == 2
    assert scores["rmse"] == np.sqrt(46 / 6)


@pytest.mark.parametrize("shape", [(2, 1), (1, 6)])
def test_broadcasting_cannot_hide_missing_leads_or_samples(shape):
    with pytest.raises(ValueError, match="must match"):
        metrics(np.zeros(shape), np.zeros((2, 6)))


def test_missing_values_are_not_reported_as_a_score():
    with pytest.raises(ValueError, match="finite"):
        metrics([[np.nan]], [[20]])


@pytest.fixture
def runs(tmp_path):
    target = np.arange(24).reshape(2, 2, 6).astype(np.float32)
    times = np.datetime64("2021-01-01T00") + np.arange(2)[:, None] + np.arange(6)
    for name, val, error in [("a", 3, 0), ("b", 2, -1), ("c", 1, 5)]:
        trial = tmp_path / name
        trial.mkdir()
        summary = {"coordinates": [[1, 2], [3, 4]], "altitude": [5, 6], "family": "gsage",
                   "val": {"rmse": val}, "test": {"rmse": abs(error)}}
        (trial / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        np.savez(trial / "val.npz", prediction=target + val, target=target, time=times - 24)
        np.savez(trial / "test.npz", prediction=target + error, target=target, time=times)
    return tmp_path


def test_runs_cli_ranks_on_validation_and_scores_selected_test_files(runs, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ensemble", "--runs", str(runs), "--top", "2"])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["family"] == "gsage"
    assert result["selected"] == ["c", "b"]
    assert result["mean_member_rmse"] == 3
    assert result["ensemble"]["rmse"] == 2
    assert result["ensemble"]["lead_rmse"] == [2] * 6


def test_mixed_families_cannot_compete_for_selection(runs):
    path = runs / "a" / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["family"] = "gat"
    path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="one model family"):
        evaluate_runs(runs, top=2)


@pytest.mark.parametrize("split", ["val", "test"])
@pytest.mark.parametrize("field", ["time", "target"])
def test_runs_require_matching_time_and_observations(runs, split, field):
    path = runs / "b" / f"{split}.npz"
    with np.load(path) as arrays:
        changed = dict(arrays)
    changed[field] = changed[field] + 1
    np.savez(path, **changed)
    with pytest.raises(ValueError, match=field.capitalize() + " mismatch"):
        evaluate_runs(runs, top=2)

def test_missing_prediction_cannot_shrink_ensemble(runs):
    path = runs / "c" / "test.npz"
    path.rename(path.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError, match="Missing selected prediction"):
        evaluate_runs(runs, top=2)


@pytest.mark.parametrize("top", [0, 4])
def test_require_requested_number_of_trials(runs, top):
    with pytest.raises(ValueError):
        evaluate_runs(runs, top=top)


def test_station_order_must_match_even_if_temperatures_match(runs):
    file = runs / "a" / "summary.json"
    summary = json.loads(file.read_text(encoding="utf-8"))
    summary["coordinates"].reverse()
    file.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="Station order"):
        evaluate_runs(runs, top=2)
