"""Model interfaces, archived architecture sizes and station batching."""

import pytest
import torch

from intracity_gnn.models import build_model


@pytest.mark.parametrize("family", ["lstm", "gsage", "gat"])
def test_forecast_trains_with_the_same_loss(family):
    model = build_model(family, hidden=8, activation="PReLU")
    x = torch.randn(3, 1, 9)
    edges = torch.tensor([[0, 0, 1, 2], [0, 1, 1, 2]])
    prediction = model(x, edges)
    assert prediction.shape == (3, 6)
    loss = torch.nn.functional.mse_loss(prediction, torch.ones_like(prediction))
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("family", ["lstm", "gsage", "gat"])
def test_disconnected_graphs_match_individual_forecasts(family):
    model = build_model(family, hidden=8, batch_norm=False).eval()
    x = torch.randn(4, 7, 9)
    edges = torch.tensor([[0, 1, 1], [0, 0, 1]])
    batch_edges = torch.cat([edges, edges + 2], dim=1)
    separate = torch.cat([model(x[:2], edges), model(x[2:], edges)])
    torch.testing.assert_close(model(x, batch_edges), separate)


def test_gat_attention_is_opt_in_and_preserves_input_edges():
    model = build_model("gat", hidden=8, heads=3).eval()
    x = torch.randn(3, 4, 9)
    edges = torch.tensor([[0, 1, 0, 1, 2], [0, 0, 1, 1, 2]])
    prediction, (used_edges, attention) = model(x, edges, return_attention=True)
    torch.testing.assert_close(model(x, edges), prediction)
    assert torch.equal(used_edges, edges)
    incoming = torch.zeros(3, 3).index_add_(0, used_edges[1], attention)
    torch.testing.assert_close(incoming, torch.ones_like(incoming))


def test_archived_shared_prelu_and_parameter_names():
    # GSAGE trial 20240106231529 shares one learned slope across two layers.
    model = build_model("gsage", hidden=21, layers=2, activation="PReLU")
    assert model.SAGE_layers[1].weight is model.SAGE_layers[5].weight
    assert sum(p.numel() for p in model.parameters()) == 5929
    assert "SAGE_layers.4.lin_l.weight" in model.state_dict()
    # GAT trial 20240110222927 projects concatenated attention heads.
    gat = build_model(
        "gat", hidden=63, heads=12, layers=1, batch_norm=False, activation="PReLU"
    )
    assert sum(p.numel() for p in gat.parameters()) == 179242
    assert gat.state_dict()["GAT_layers.1.weight"].shape == (63, 756)


@pytest.mark.parametrize("family", ["gsage", "gat"])
def test_extra_input_projection_applies_activation_between_linear_layers(family):
    model = build_model(family, in_dim=2, hidden=2, mlp_layers=1, activation="ReLU")
    projection = model.MLP_layers_in
    first, second = [layer for layer in projection if isinstance(layer, torch.nn.Linear)]
    with torch.no_grad():
        first.weight.copy_(torch.eye(2))
        first.bias.zero_()
        second.weight.copy_(-torch.eye(2))
        second.bias.fill_(3)
    # With consecutive linear maps the negative input would yield 4 instead of 3.
    x = torch.tensor([[[-1.0, 2.0]]])
    torch.testing.assert_close(projection(x), torch.tensor([[[3.0, 1.0]]]))


def test_invalid_graph_options_fail_during_construction():
    with pytest.raises(ValueError, match="activation"):
        build_model("gsage", activation="PReLUMulti")
    with pytest.raises(ValueError, match="layers"):
        build_model("gat", layers=0)
