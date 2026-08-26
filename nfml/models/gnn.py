"""
Graph Neural Network architectures for molecular property prediction.

Each architecture supports both classification (sigmoid output) and regression
(raw output) via the ``task_type`` constructor parameter.
"""
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import BatchNorm1d, LayerNorm, Linear, ModuleList, ReLU, Sequential
from torch_geometric.nn import (
    GATConv,
    GATv2Conv,
    GCNConv,
    GINConv,
    GatedGraphConv,
    JumpingKnowledge,
    TransformerConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)


class GATModel(nn.Module):
    """Graph Attention Network for molecular property prediction.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of GAT convolutional blocks.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` applies sigmoid; ``"regression"`` returns raw output.
    conv_type : type
        Graph convolutional layer class (default: GATConv).
    activation : type
        Activation function class (default: ReLU).
    pooling : callable
        Global pooling function (default: global_mean_pool).
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        task_type: str = "classification",
        conv_type: type = GATConv,
        activation: type = ReLU,
        pooling: Callable = global_mean_pool,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.task_type = task_type

        self.input_block = nn.Sequential(conv_type(x_dim, h_dim), activation())

        self.conv_blocks = ModuleList(
            [
                nn.Sequential(conv_type(h_dim, h_dim), activation())
                for _ in range(n_conv_blocks)
            ]
        )

        self.head_activation = activation()
        self.linear = Linear(h_dim, 64)
        self.linear2 = Linear(64, 32)
        self.linear3 = Linear(32, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.input_block[0](x, edge_index)
        x = self.input_block[1](x)

        for conv_block in self.conv_blocks:
            x = conv_block[0](x, edge_index)
            x = conv_block[1](x)

        x = self.pooling(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.head_activation(self.linear(x))
        x = self.head_activation(self.linear2(x))
        x = self.linear3(x)

        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class GCNModel(nn.Module):
    """Graph Convolutional Network for molecular property prediction.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of GCN convolutional blocks.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` or ``"regression"``.
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        task_type: str = "classification",
        conv_type: type = GCNConv,
        activation: type = ReLU,
        pooling: Callable = global_mean_pool,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.task_type = task_type

        self.input_block = nn.Sequential(conv_type(x_dim, h_dim), activation())
        self.conv_blocks = ModuleList(
            [
                nn.Sequential(conv_type(h_dim, h_dim), activation())
                for _ in range(n_conv_blocks)
            ]
        )
        self.head_activation = activation()
        self.linear = Linear(h_dim, 64)
        self.linear2 = Linear(64, 32)
        self.linear3 = Linear(32, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.input_block[0](x, edge_index)
        x = self.input_block[1](x)
        for conv_block in self.conv_blocks:
            x = conv_block[0](x, edge_index)
            x = conv_block[1](x)
        x = self.pooling(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.head_activation(self.linear(x))
        x = self.head_activation(self.linear2(x))
        x = self.linear3(x)
        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class GINModel(nn.Module):
    """Graph Isomorphism Network for molecular property prediction.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of GIN convolutional blocks.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` or ``"regression"``.
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        task_type: str = "classification",
        activation: type = ReLU,
        pooling: Callable = global_mean_pool,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.task_type = task_type

        input_nn = Sequential(Linear(x_dim, h_dim), activation(), Linear(h_dim, h_dim))
        self.input_block = nn.Sequential(GINConv(input_nn), activation())

        self.conv_blocks = ModuleList(
            [
                nn.Sequential(
                    GINConv(
                        Sequential(
                            Linear(h_dim, h_dim), activation(), Linear(h_dim, h_dim)
                        )
                    ),
                    activation(),
                )
                for _ in range(n_conv_blocks)
            ]
        )

        self.head_activation = activation()
        self.linear = Linear(h_dim, 64)
        self.linear2 = Linear(64, 32)
        self.linear3 = Linear(32, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.input_block[0](x, edge_index)
        x = self.input_block[1](x)
        for conv_block in self.conv_blocks:
            x = conv_block[0](x, edge_index)
            x = conv_block[1](x)
        x = self.pooling(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.head_activation(self.linear(x))
        x = self.head_activation(self.linear2(x))
        x = self.linear3(x)
        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class GatedGraphModel(nn.Module):
    """Gated Graph Neural Network for molecular property prediction.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of GatedGraphConv blocks.
    dropout : float
        Dropout probability.
    num_layers : int
        Number of layers per GatedGraphConv operation.
    task_type : str
        ``"classification"`` or ``"regression"``.
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        num_layers: int = 2,
        task_type: str = "classification",
        activation: type = ReLU,
        pooling: Callable = global_mean_pool,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.task_type = task_type

        self.conv_activation = activation()
        self.input_proj = Linear(x_dim, h_dim)
        self.input_block = GatedGraphConv(h_dim, num_layers)
        self.conv_blocks = ModuleList(
            [GatedGraphConv(h_dim, num_layers) for _ in range(n_conv_blocks)]
        )
        self.head_activation = activation()
        self.linear = Linear(h_dim, 64)
        self.linear2 = Linear(64, 32)
        self.linear3 = Linear(32, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.input_block(x, edge_index)
        x = self.conv_activation(x)
        for conv_block in self.conv_blocks:
            x = conv_block(x, edge_index)
            x = self.conv_activation(x)
        x = self.pooling(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.head_activation(self.linear(x))
        x = self.head_activation(self.linear2(x))
        x = self.linear3(x)
        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class TransformerModel(nn.Module):
    """Graph Transformer for molecular property prediction.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of transformer blocks.
    dropout : float
        Dropout probability.
    heads : int
        Number of attention heads.
    edge_dim : int, optional
        Edge feature dimension (None if no edge features).
    task_type : str
        ``"classification"`` or ``"regression"``.
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        heads: int = 4,
        edge_dim: Optional[int] = None,
        task_type: str = "classification",
        activation: type = ReLU,
        pooling: Callable = global_mean_pool,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.pooling = pooling
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.heads = heads
        self.task_type = task_type

        self.input_block = nn.Sequential(
            TransformerConv(
                in_channels=x_dim,
                out_channels=h_dim // heads,
                heads=heads,
                dropout=dropout,
                edge_dim=edge_dim,
                beta=True,
            ),
            activation(),
        )

        self.conv_blocks = ModuleList(
            [
                nn.Sequential(
                    TransformerConv(
                        in_channels=h_dim,
                        out_channels=h_dim // heads,
                        heads=heads,
                        dropout=dropout,
                        edge_dim=edge_dim,
                        beta=True,
                    ),
                    activation(),
                )
                for _ in range(n_conv_blocks)
            ]
        )

        self.head_activation = activation()
        self.linear = Linear(h_dim, 64)
        self.linear2 = Linear(64, 32)
        self.linear3 = Linear(32, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        if edge_attr is not None:
            x = self.input_block[0](x, edge_index, edge_attr=edge_attr)
        else:
            x = self.input_block[0](x, edge_index)
        x = self.input_block[1](x)

        for conv_block in self.conv_blocks:
            if edge_attr is not None:
                x_new = conv_block[0](x, edge_index, edge_attr=edge_attr)
            else:
                x_new = conv_block[0](x, edge_index)
            x_new = conv_block[1](x_new)
            x = F.dropout(x_new, p=self.dropout, training=self.training)

        x = self.pooling(x, batch)
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.head_activation(self.linear(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.head_activation(self.linear2(x))
        x = self.linear3(x)

        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class EnhancedModel(nn.Module):
    """Enhanced GNN with multi-head attention, skip connections, and JK.

    Features: GATv2Conv with skip connections, layer normalisation,
    jumping knowledge, multiple pooling methods, and a MLP prediction head.

    Parameters
    ----------
    x_dim : int
        Input node feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of attention blocks.
    heads : int
        Number of attention heads.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` or ``"regression"``.
    pooling_methods : list of str
        Combination of ``"mean"``, ``"max"``, ``"sum"``.
    use_edge_attr : bool
        Whether to use edge attributes.
    edge_dim : int, optional
        Edge feature dimension.
    jk_mode : str
        Jumping knowledge mode (``"cat"``, ``"max"``, ``"lstm"``).
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        heads: int = 4,
        dropout: float = 0.3,
        task_type: str = "classification",
        conv_type: type = GATv2Conv,
        activation: type = ReLU,
        pooling_methods: Optional[List[str]] = None,
        use_edge_attr: bool = False,
        edge_dim: Optional[int] = None,
        jk_mode: str = "cat",
    ) -> None:
        super().__init__()
        if pooling_methods is None:
            pooling_methods = ["mean", "max", "sum"]

        self.dropout = dropout
        self.n_conv_blocks = n_conv_blocks
        self.h_dim = h_dim
        self.heads = heads
        self.use_edge_attr = use_edge_attr
        self.task_type = task_type

        # Pooling
        _pool_map = {
            "mean": global_mean_pool,
            "max": global_max_pool,
            "sum": global_add_pool,
        }
        self.pooling_methods = [
            (name, _pool_map[name]) for name in pooling_methods if name in _pool_map
        ]
        if not self.pooling_methods:
            self.pooling_methods = [("mean", global_mean_pool)]

        # Input convolution
        conv_kwargs = dict(heads=heads, dropout=dropout)
        if use_edge_attr and edge_dim is not None:
            conv_kwargs["edge_dim"] = edge_dim
        self.input_conv = conv_type(x_dim, h_dim // heads, **conv_kwargs)
        self.input_act = activation()
        self.conv_activation = activation()
        self.input_norm = LayerNorm(h_dim)

        # Conv blocks with skip connections
        self.conv_layers = ModuleList()
        self.norm_layers = ModuleList()
        self.skip_layers = ModuleList()

        for _ in range(n_conv_blocks):
            self.conv_layers.append(
                conv_type(h_dim, h_dim // heads, **conv_kwargs)
            )
            self.norm_layers.append(LayerNorm(h_dim))
            self.skip_layers.append(Linear(h_dim, h_dim))

        # Jumping knowledge
        jk_num_layers = 1 if jk_mode == "lstm" else n_conv_blocks + 1
        self.jk = JumpingKnowledge(
            mode=jk_mode, channels=h_dim, num_layers=jk_num_layers
        )

        jk_out_dim = h_dim * (n_conv_blocks + 1) if jk_mode == "cat" else h_dim
        mlp_in_dim = len(self.pooling_methods) * jk_out_dim

        # MLP head
        self.mlp = nn.Sequential(
            Linear(mlp_in_dim, 128),
            BatchNorm1d(128),
            activation(),
            nn.Dropout(dropout),
            Linear(128, 64),
            BatchNorm1d(64),
            activation(),
            nn.Dropout(dropout * 0.8),
            Linear(64, 32),
            BatchNorm1d(32),
            activation(),
            nn.Dropout(dropout * 0.6),
            Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        all_layer_outputs = []

        if self.use_edge_attr and edge_attr is not None:
            x = self.input_conv(x, edge_index, edge_attr=edge_attr)
        else:
            x = self.input_conv(x, edge_index)
        x = self.input_act(x)
        x = self.input_norm(x)
        all_layer_outputs.append(x)

        for i in range(self.n_conv_blocks):
            identity = x
            if self.use_edge_attr and edge_attr is not None:
                conv_out = self.conv_layers[i](x, edge_index, edge_attr=edge_attr)
            else:
                conv_out = self.conv_layers[i](x, edge_index)
            skip_out = self.skip_layers[i](identity)
            x = conv_out + skip_out
            x = self.conv_activation(x)
            x = self.norm_layers[i](x)
            dropout_factor = 1.0 - (i / (2 * self.n_conv_blocks))
            x = F.dropout(x, p=self.dropout * dropout_factor, training=self.training)
            all_layer_outputs.append(x)

        x = self.jk(all_layer_outputs)

        if len(self.pooling_methods) > 1:
            pooled = [pool_fn(x, batch) for _, pool_fn in self.pooling_methods]
            x = torch.cat(pooled, dim=1)
        else:
            _, pool_fn = self.pooling_methods[0]
            x = pool_fn(x, batch)

        x = self.mlp(x)
        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x


class GATPredictor(nn.Module):
    """Multi-head GAT specifically designed for regression with global_add_pool.

    This is the original ``Predictor`` class with multi-head concat GAT layers.

    Parameters
    ----------
    x_dim : int
        Input feature dimension.
    h_dim : int
        Hidden layer dimension.
    n_conv_blocks : int
        Number of GAT layers.
    dropout : float
        Dropout probability.
    task_type : str
        ``"classification"`` or ``"regression"``.
    """

    model_family: str = "gnn"

    def __init__(
        self,
        x_dim: int = 79,
        h_dim: int = 64,
        n_conv_blocks: int = 3,
        dropout: float = 0.5,
        task_type: str = "regression",
        activation: type = ReLU,
        pooling: Callable = global_add_pool,
    ) -> None:
        super().__init__()
        self.h_dim = h_dim
        self.n_layers = n_conv_blocks
        self.dropout = dropout
        self.conv_activation = activation()
        self.head_activation = activation()
        self.pooling = pooling
        self.task_type = task_type
        gat_heads = 8

        self.gat_layers = ModuleList()
        for i in range(self.n_layers):
            input_dim = x_dim if i == 0 else h_dim * gat_heads
            self.gat_layers.append(
                GATConv(input_dim, h_dim, heads=gat_heads, concat=True)
            )

        self.lin1 = Linear(h_dim * gat_heads, h_dim)
        self.lin2 = Linear(h_dim, 1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        for layer in self.gat_layers:
            x = layer(x, edge_index)
            x = self.conv_activation(x)
        x = self.pooling(x, batch)
        x = self.lin1(x)
        x = self.head_activation(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        if self.task_type == "classification":
            x = torch.sigmoid(x)
        return x
