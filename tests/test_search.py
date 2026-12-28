"""Validate the data boundaries of the full hyperparameter search."""

import csv
import json

import numpy as np
import pytest

from intracity_gnn import search, train
from intracity_gnn.data import WEEK
from intracity_gnn.demo import run_demo
from intracity_gnn.ensemble import evaluate_runs
from intracity_gnn.infer import forecast


def settings(output, data=WEEK, family="gsage", profile="demo"):
    return search.parser().parse_args([
        "--output", str(output), "--data", str(data), "--family", family,
        "--trials", "3", "--top", "2", "--epochs", "1", "--profile", profile,
    ])


def test_test_hours_cannot_change_selection(tmp_path, monkeypatch):
    clean = tmp_path / "clean"
    changed = tmp_path / "changed"
    heldout = tmp_path / "heldout.npz"
    with np.load(WEEK) as raw:
        arrays = dict(raw)
    arrays["values"][144:, :, 0] += 9
    np.savez(heldout, **arrays)

    original = train.test_checkpoint
    tested = []

    def check_order(folder, source, device):
        # All candidates must have finished validation before any test call.
        assert len(list(folder.parent.glob("trial-*/val.npz"))) == 3
        assert (folder.parent / "trials.csv").is_file()
        tested.append(folder.name)
        return original(folder, source, device)

    monkeypatch.setattr(train, "test_checkpoint", check_order)
    first = search.run_search(settings(clean))
    second = search.run_search(settings(changed, heldout))
    assert 0 < first["startup_trials"] < 3
    assert tested == first["selected"] * 2
    assert first["selected"] == second["selected"]
    assert first["ensemble"]["rmse"] != second["ensemble"]["rmse"]
    assert (clean / "trials.csv").read_text() == (changed / "trials.csv").read_text()
    assert sorted(p.parent.name for p in clean.glob("*/test.npz")) == sorted(first["selected"])
    with (clean / "trials.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert first["selected"] == [row["trial"] for row in rows[:2]]
    assert [float(row["val_rmse"]) for row in rows] == sorted(float(row["val_rmse"]) for row in rows)
    assert evaluate_runs(clean)["ensemble"] == first["ensemble"]
    with pytest.raises(ValueError, match="top"):
        evaluate_runs(clean, top=3)
    with np.load(clean / "ensemble.npz") as saved:
        _, _, prediction = forecast(clean, WEEK, origin="2019-02-03T23")
        # A single forward pass may use a different float32 kernel than a batch.
        np.testing.assert_allclose(prediction, saved["prediction"][0], atol=2e-5, rtol=0)


def test_search_respects_a_small_station_network(tmp_path):
    with np.load(WEEK) as raw:
        values = raw["values"][:60, :2].astype(np.float32)
        path = tmp_path / "pair.npz"
        np.savez(path, start=raw["start"], features=raw["features"], values=values,
                 train_end=28, val_end=40)
    out = tmp_path / "gat"
    args = settings(out, path, "gat", "wide")
    args.gat_graph = "in-knn"
    args.trials, args.top = 2, 1
    result = search.run_search(args)
    for file in out.glob("*/summary.json"):
        summary = json.loads(file.read_text())
        params = summary["settings"]
        assert params["gat_graph"] == result["gat_graph"] == "in-knn"
        assert params["neighbors"] == 1
        assert 1 <= params["history"] <= 22
        assert 1 <= params["heads"] <= 12
        assert 0 <= params["attention_dropout"] <= 0.3
    assert len(result["selected"]) == 1
    assert forecast(out, path)[2].shape == (2, 6)


def test_search_cannot_request_more_members_than_trials(tmp_path):
    args = settings(tmp_path / "unused")
    args.top = 4
    with pytest.raises(ValueError, match="trials"):
        search.run_search(args)
    assert not args.output.exists()


def test_hko_demo_emits_comparable_scores_and_forecasts(tmp_path):
    output = tmp_path / "demo"
    scores = run_demo(output, trials=2, top=1, epochs=1)
    assert set(scores) == {"lstm", "gsage", "gat", "persistence"}
    with np.load(WEEK) as archive:
        obs = archive["values"][:, :, 0]
    error = [obs[i - 1] - obs[i:i + 6] for i in range(144, 163)]
    assert scores["persistence"]["rmse"] == pytest.approx(np.sqrt(np.mean(np.square(error))))
    with (output / "comparison.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 4
    for family in ("gsage", "gat", "lstm"):
        with (output / family / "forecast.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 16 * 6
        with np.load(output / family / "ensemble.npz") as arrays:
            assert arrays["target"].shape == (19, 16, 6)
            assert arrays["time"][-1, -1] == np.datetime64("2019-02-04T23")
        if family == "lstm":
            with (output / family / "trials.csv").open() as stream:
                assert "neighbors" not in csv.DictReader(stream).fieldnames
