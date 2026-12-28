"""Exercise trial failures, durable validation history and explicit resumption."""

import csv

import pytest

from intracity_gnn import search, train
from intracity_gnn.ensemble import evaluate_runs


def settings(tmp_path):
    return search.parser().parse_args([
        "--output", str(tmp_path / "study"), "--family", "lstm",
        "--trials", "3", "--top", "2", "--epochs", "1",
    ])


def records(folder):
    with (folder / "trials.csv").open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("key", ["epochs", "patience", "batch_size"])
def test_invalid_settings_leave_no_folder(tmp_path, key):
    args = settings(tmp_path)
    setattr(args, key, 0)
    with pytest.raises(ValueError):
        search.run_search(args)
    assert not args.output.exists()


def test_divergent_member_cannot_enter_the_ensemble(tmp_path, monkeypatch):
    args = settings(tmp_path)
    original = train.run

    def run(config, **kwargs):
        if config.output.name == "trial-0001":
            raise FloatingPointError("Non-finite loss during training")
        return original(config, **kwargs)

    monkeypatch.setattr(train, "run", run)
    result = search.run_search(args)
    assert result["completed"] == ["trial-0000", "trial-0002"]
    assert set(result["completed"]) == set(result["selected"])
    assert result["ranked_trials"] == 2 and result["trials"] == 3
    assert result["input"] == args.data.name and result["epochs"] == 1
    rows = records(args.output)
    assert [row["status"] for row in rows] == ["complete", "complete", "failed"]
    assert rows[0]["epochs_run"] == "1"
    assert rows[-1]["val_rmse"] == "" and "Non-finite" in rows[-1]["error"]
    assert evaluate_runs(args.output)["selected"] == result["selected"]


def test_failed_budget_leaves_a_record_without_testing(tmp_path, monkeypatch):
    args = settings(tmp_path)

    def diverge(*args, **kwargs):
        raise FloatingPointError("Non-finite validation RMSE")

    monkeypatch.setattr(train, "run", diverge)
    with pytest.raises(RuntimeError, match="Only 0 completed"):
        search.run_search(args)
    assert [row["status"] for row in records(args.output)] == ["failed"] * args.trials
    assert not (args.output / "search.json").exists()
    assert not list(args.output.glob("*/test.npz"))


def test_resume_replaces_interrupted_fit_and_reuses_completed_fit(tmp_path, monkeypatch):
    args = settings(tmp_path)
    original = train.run
    attempted = []

    def interrupted(config, **kwargs):
        attempted.append(config.output.name)
        if len(attempted) == 2:
            config.output.mkdir()
            (config.output / "summary.json").write_text("{", encoding="utf-8")
            raise ValueError("Invalid configuration")
        return original(config, **kwargs)

    monkeypatch.setattr(train, "run", interrupted)
    # Non-numerical exceptions must escape immediately.
    with pytest.raises(ValueError, match="Invalid configuration"):
        search.run_search(args)
    assert attempted == ["trial-0000", "trial-0001"]
    args.resume = True
    args.epochs += 1
    with pytest.raises(ValueError, match="settings changed"):
        search.run_search(args)
    args.epochs -= 1
    result = search.run_search(args)
    assert attempted == ["trial-0000", "trial-0001", "trial-0002", "trial-0003"]
    assert result["completed"] == ["trial-0000", "trial-0002", "trial-0003"]
    assert records(args.output)[-1]["status"] == "interrupted"
    assert evaluate_runs(args.output)["ensemble"] == result["ensemble"]
    with pytest.raises(ValueError, match="already complete"):
        search.run_search(args)
