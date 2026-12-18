"""Regression tests that follow predictions all the way through saved output."""

import numpy as np
import pytest
import torch

from intracity_gnn.data import WEEK, load_data
from intracity_gnn.ensemble import metrics
from intracity_gnn.train import parser, run


@pytest.mark.parametrize("family", ["gsage", "gat", "lstm"])
def test_real_training_retains_partial_batches(family, tmp_path):
    folder = tmp_path / family
    args = parser().parse_args(["--data", str(WEEK), "--family", family, "--hidden", "8", "--epochs", "2",
                                "--batch-size", "16", "--output", str(folder)])
    result = run(args)
    graph_settings = {"neighbors", "layers", "dropout", "activation", "batch_norm"}
    gat_settings = {"heads", "attention_dropout", "gat_graph"}
    used = set(result["settings"])
    assert used & graph_settings == (set() if family == "lstm" else graph_settings)
    assert used & gat_settings == (gat_settings if family == "gat" else set())
    assert 1 <= result["best_epoch"] <= 2
    assert (folder / "model.pth").is_file()
    data = load_data(args.data, args.history)
    for name in ("val", "test"):
        split = getattr(data, name)
        with np.load(folder / f"{name}.npz") as saved:
            assert saved["prediction"].shape == (19, 16, 6)
            np.testing.assert_array_equal(saved["time"], data.dates(range(split.first, split.stop)))
            targets = torch.stack([y for _, y, _ in split])
            np.testing.assert_array_equal(saved["target"], data.degrees(targets.numpy()))
            score = metrics(saved["prediction"], saved["target"])
            assert result[name]["rmse"] == score["rmse"]
    with pytest.raises(FileExistsError):
        run(args)


def test_early_stopping_restores_best_before_testing(monkeypatch, tmp_path):
    # At epoch 3, validation regresses. Only epoch 2's weights should reach test.
    import intracity_gnn.train as training
    epochs = []
    values = iter([2.0, 1.0, 3.0, 1.0, 1.2])

    def fake_evaluate(model, loader, edges, data):
        epochs.append(next(model.parameters()).detach().clone())
        return {"rmse": next(values)}, {}

    monkeypatch.setattr(training, "evaluate", fake_evaluate)
    args = parser().parse_args(["--epochs", "5", "--patience", "1", "--hidden", "8",
                                "--output", str(tmp_path / "trial")])
    result = run(args)
    assert result["best_epoch"] == 2 and result["epochs_run"] == 3
    assert len(epochs) == 5
    assert not torch.equal(epochs[1], epochs[2])
    assert torch.equal(epochs[1], epochs[3]) and torch.equal(epochs[1], epochs[4])
