"""Check the graph seen by PyG during training, evaluation and prediction."""

import numpy as np
import pytest
import torch

from intracity_gnn.data import WEEK, load_data
from intracity_gnn.infer import forecast
from intracity_gnn.train import build_predictor, parser, run


def test_hko_receivers_and_symmetric_control():
    coords = load_data(WEEK, 12).coordinates
    settings = dict(family="gat", hidden=8, neighbors=4)
    _, outgoing = build_predictor(settings, coords, "cpu")
    _, incoming = build_predictor(dict(settings, gat_graph="in-knn"), coords, "cpu")
    _, symmetric = build_predictor(dict(settings, gat_graph="symmetric"), coords, "cpu")
    _, sage = build_predictor(dict(settings, family="gsage"), coords, "cpu")
    assert torch.equal(incoming, outgoing.flip(0))
    assert torch.equal(symmetric, sage)
    assert outgoing.shape == (2, 80) and symmetric.shape == (2, 102)
    assert torch.bincount(outgoing[1])[1] == 1
    assert torch.all(torch.bincount(incoming[1]) == 5)
    assert torch.all(torch.bincount(symmetric[1]) >= 5)
    for edges in (outgoing, incoming, symmetric):
        assert (edges[0] == edges[1]).sum() == 16


@pytest.mark.parametrize("graph", ["out-knn", "in-knn", "symmetric"])
def test_chosen_graph_survives_checkpoint_roundtrip(tmp_path, graph):
    folder = tmp_path / "gat"
    args = parser().parse_args([
        "--family", "gat", "--gat-graph", graph, "--history", "6", "--hidden", "8",
        "--epochs", "1", "--output", str(folder),
    ])
    summary = run(args)
    assert summary["settings"]["gat_graph"] == graph
    _, _, result = forecast(folder, WEEK, origin="2019-02-03T23")
    with np.load(folder / "test.npz") as saved:
        # Single and batched float32 kernels can round differently.
        np.testing.assert_allclose(result, saved["prediction"][0], atol=1e-5, rtol=0)
