import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATv2Conv


class YeastFitnessModel(nn.Module):

    def __init__(
        self,
        graph,
        num_genes=58,
        embedding_dim=384,
        hidden_dim=128,
        heads=4,
        dropout=0.15
    ):

        super().__init__()

        if hidden_dim % heads != 0:

            raise ValueError(
                "hidden_dim must be divisible by heads"
            )

        self.num_genes = num_genes
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim

        connected = graph[
            "connected_indices"
        ].long()

        isolated = graph[
            "isolated_indices"
        ].long()

        node_order = torch.cat(
            [connected, isolated]
        )

        if not torch.equal(
            node_order.sort().values,
            torch.arange(
                num_genes,
                device=node_order.device
            )
        ):

            raise ValueError(
                "Graph indices do not partition the genes"
            )

        self.register_buffer(
            "connected_indices",
            connected
        )

        self.register_buffer(
            "isolated_indices",
            isolated
        )

        self.register_buffer(
            "restore_order",
            node_order.argsort()
        )

        self.register_buffer(
            "edge_index",
            graph["connected_edge_index"].long()
        )

        self.register_buffer(
            "edge_attr",
            graph["edge_attr"].float()
        )

        self.num_connected = connected.numel()

        edge_dim = self.edge_attr.shape[1]

        self.input_projection = nn.Linear(
            embedding_dim,
            hidden_dim
        )

        self.gene_identity = nn.Parameter(
            torch.empty(
                num_genes,
                hidden_dim
            )
        )

        nn.init.normal_(
            self.gene_identity,
            std=0.02
        )

        self.input_norm = nn.LayerNorm(
            hidden_dim
        )

        self.gat_layers = nn.ModuleList([

            GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // heads,
                heads=heads,
                concat=True,
                edge_dim=edge_dim,
                dropout=dropout,
                add_self_loops=False
            )

            for _ in range(2)
        ])

        self.gat_norms = nn.ModuleList([

            nn.LayerNorm(hidden_dim)

            for _ in range(2)
        ])

        self.isolated_mlp = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                hidden_dim
            )
        )

        self.isolated_norm = nn.LayerNorm(
            hidden_dim
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.pooling = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim // 2
            ),

            nn.Tanh(),

            nn.Linear(
                hidden_dim // 2,
                1
            )
        )

        self.regressor = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                hidden_dim // 2
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim // 2,
                1
            )
        )


    def batch_graph(self, batch_size):

        offsets = (
            torch.arange(
                batch_size,
                device=self.edge_index.device
            )
            * self.num_connected
        )

        edge_index = (
            self.edge_index.unsqueeze(0)
            + offsets[:, None, None]
        )

        edge_index = (
            edge_index
            .permute(1, 0, 2)
            .reshape(2, -1)
        )

        edge_attr = self.edge_attr.repeat(
            batch_size,
            1
        )

        return edge_index, edge_attr


    def forward(
        self,
        x,
        return_attention=False
    ):

        if x.ndim != 3 or x.shape[1:] != (
            self.num_genes,
            self.embedding_dim
        ):

            raise ValueError(
                "Unexpected input embedding shape"
            )

        batch_size = x.shape[0]

        x = self.input_projection(x)

        x = self.input_norm(
            x + self.gene_identity
        )

        x = F.gelu(x)

        connected = x[
            :,
            self.connected_indices,
            :
        ]

        isolated = x[
            :,
            self.isolated_indices,
            :
        ]

        connected = connected.reshape(
            -1,
            self.hidden_dim
        )

        edge_index, edge_attr = self.batch_graph(
            batch_size
        )

        for gat, norm in zip(
            self.gat_layers,
            self.gat_norms
        ):

            updated = gat(
                connected,
                edge_index,
                edge_attr=edge_attr
            )

            connected = norm(
                connected
                + self.dropout(
                    F.gelu(updated)
                )
            )

        connected = connected.reshape(
            batch_size,
            self.num_connected,
            self.hidden_dim
        )

        isolated = self.isolated_norm(
            isolated
            + self.isolated_mlp(isolated)
        )

        combined = torch.cat(
            [connected, isolated],
            dim=1
        )

        combined = combined[
            :,
            self.restore_order,
            :
        ]

        scores = self.pooling(
            combined
        )

        attention = torch.softmax(
            scores,
            dim=1
        )

        pooled = (
            attention * combined
        ).sum(dim=1)

        prediction = self.regressor(
            pooled
        ).squeeze(-1)

        if return_attention:

            return (
                prediction,
                attention.squeeze(-1)
            )

        return prediction


if __name__ == "__main__":

    from yeast_dataset import create_dataloaders

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    loaders, graph, stats = create_dataloaders(
        batch_size=4
    )

    model = YeastFitnessModel(

        graph,

        num_genes=stats["num_genes"],

        embedding_dim=stats["embedding_dim"]

    ).to(device)

    batch = next(
        iter(loaders["train"])
    )

    x = batch["x"].to(device)

    y = batch["y"].to(device)

    prediction, attention = model(
        x,
        return_attention=True
    )

    loss = F.mse_loss(
        prediction,
        y
    )

    loss.backward()

    assert prediction.shape == y.shape

    assert attention.shape == (
        len(x),
        stats["num_genes"]
    )

    assert torch.isfinite(prediction).all()

    assert torch.isfinite(loss)

    assert torch.allclose(

        attention.sum(dim=1),

        torch.ones(
            len(x),
            device=device
        ),

        atol=1e-6
    )

    print("\n========== MODEL VALIDATION ==========")

    print("Device:", device)

    print("Input:", tuple(x.shape))

    print(
        "Connected genes:",
        model.num_connected
    )

    print(
        "Isolated genes:",
        model.isolated_indices.numel()
    )

    print(
        "Prediction:",
        tuple(prediction.shape)
    )

    print(
        "Pooling attention:",
        tuple(attention.shape)
    )

    print(
        "Trainable parameters:",
        sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        )
    )

    print(
        "Initial MSE:",
        loss.item()
    )

    print(
        "Forward and backward pass successful"
    )