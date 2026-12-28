"""Station-wise LSTM forecasting with optional GraphSAGE or GATv2 layers."""

from torch import Tensor, nn
from torch_geometric.nn import GATv2Conv, SAGEConv


class _StationLSTM(nn.Module):
    """One shared temporal model applied independently to each station."""

    def __init__(self, in_dim, hidden, horizon):
        super().__init__()
        self.fc_in = nn.Linear(in_dim, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.fc_out = nn.Linear(hidden, horizon)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        _, (state, _) = self.lstm(self.fc_in(x))
        return self.fc_out(state[-1])


def _activation(name):
    if name == "PReLU":
        return nn.PReLU()
    if name == "LeakyReLU":
        return nn.LeakyReLU()
    if name == "ReLU":
        return nn.ReLU()
    raise ValueError(f"Unknown activation {name!r}")


class _GraphLSTM(nn.Module):
    def __init__(self, family, hidden, inputs, spatial, outputs):
        super().__init__()
        self.family = family
        self.MLP_layers_in = nn.Sequential(*inputs)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        # The original flat indices are part of the archived state dicts.
        if family == "gsage":
            self.SAGE_layers = nn.ModuleList(spatial)
        else:
            self.GAT_layers = nn.ModuleList(spatial)
        self.MLP_layers_out = nn.Sequential(*outputs)

    def forward(self, x: Tensor, edge_index: Tensor, *, return_attention=False):
        """Opt into the last GAT layer's (edge_index, coefficients) for analysis."""
        if return_attention and self.family != "gat":
            raise ValueError("Attention weights are available for GAT only")
        _, (state, _) = self.lstm(self.MLP_layers_in(x))
        x = state[-1]
        spatial = self.SAGE_layers if self.family == "gsage" else self.GAT_layers
        for layer in spatial:
            if return_attention and isinstance(layer, GATv2Conv):
                x, attention = layer(x, edge_index, return_attention_weights=True)
            elif isinstance(layer, (SAGEConv, GATv2Conv)):
                x = layer(x, edge_index)
            else:
                x = layer(x)
        forecast = self.MLP_layers_out(x)
        return (forecast, attention) if return_attention else forecast


def build_model(
    family: str,
    *,
    in_dim: int = 9,
    hidden: int = 64,
    horizon: int = 6,
    layers: int = 2,
    heads: int = 2,
    dropout: float = 0.01,
    activation: str = "LeakyReLU",
    batch_norm: bool = True,
    mlp_layers: int = 0,
    aggr: str = "mean",
    attention_dropout: float = 0.0,
) -> nn.Module:
    """Build an lstm, gsage or gat predictor for a PyG batch of station graphs.

    Each row of x is one station's [history, features] sequence. All families
    return [stations across the batch, horizon]. The LSTM uses no graph options.
    Supply self-loops explicitly in edge_index if used by the experiment.
    With a self-loop, GraphSAGE includes each node in the neighbor mean and
    also applies a separate root projection (SAGEConv's default root_weight=True).
    PReLU shares one learned slope across graph layers.
    """
    if min(in_dim, hidden, horizon) < 1:
        raise ValueError("in_dim, hidden and horizon must be positive")
    if family == "lstm":
        return _StationLSTM(in_dim, hidden, horizon)
    if family not in {"gsage", "gat"}:
        raise ValueError(f"Unknown model family {family!r}")
    if layers < 1 or mlp_layers < 0:
        raise ValueError("Expected layers >= 1 and mlp_layers >= 0")
    if family == "gat" and (heads < 1 or not 0 <= attention_dropout <= 1):
        raise ValueError("GAT requires heads >= 1 and attention_dropout in [0, 1]")

    act = _activation(activation)
    inputs = [nn.Linear(in_dim, hidden)]
    outputs = []
    for _ in range(mlp_layers):
        inputs.extend([act, nn.Linear(hidden, hidden)])
        outputs.extend([nn.Linear(hidden, hidden), act])
    outputs.append(nn.Linear(hidden, horizon))

    spatial = []
    for _ in range(layers):
        if family == "gsage":
            spatial.append(SAGEConv(hidden, hidden, aggr=aggr))
        else:
            spatial.append(
                GATv2Conv(
                    hidden,
                    hidden,
                    heads=heads,
                    concat=True,
                    dropout=attention_dropout,
                    add_self_loops=False,
                )
            )
            spatial.append(nn.Linear(heads * hidden, hidden))
        spatial.append(act)
        if batch_norm:
            spatial.append(nn.BatchNorm1d(hidden))
        spatial.append(nn.Dropout(dropout))
    return _GraphLSTM(family, hidden, inputs, spatial, outputs)
