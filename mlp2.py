import torch
import torch.nn as nn
import torch.nn.functional as F

from mlp import ShorkieMLP


class SNPMLP(nn.Module):

    def __init__(
        self,
        num_snps=150,
        dropout=0.15
    ):

        super().__init__()

        self.num_snps = num_snps

        self.network = nn.Sequential(
            nn.Linear(num_snps, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, snps):

        if snps.ndim != 2 or snps.shape[1] != self.num_snps:
            raise ValueError("Unexpected SNP input shape")

        return self.network(snps).squeeze(-1)


class HybridMLP(nn.Module):

    def __init__(
        self,
        num_genes,
        embedding_dim,
        num_snps=150,
        hidden_dim=128,
        dropout=0.15,
        readout="pool",
        mode="hybrid"
    ):

        super().__init__()

        if mode not in ("hybrid", "shorkie", "snp"):
            raise ValueError("Invalid model mode")

        self.mode = mode

        self.shorkie_mlp = (
            ShorkieMLP(
                num_genes=num_genes,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
                readout=readout
            )
            if mode in ("hybrid", "shorkie")
            else None
        )

        self.snp_mlp = (
            SNPMLP(
                num_snps=num_snps,
                dropout=dropout
            )
            if mode in ("hybrid", "snp")
            else None
        )

    def forward(
        self,
        x,
        snps,
        return_components=False
    ):

        if x.shape[0] != snps.shape[0]:
            raise ValueError("Input batch sizes differ")

        if self.shorkie_mlp is not None:

            shorkie_prediction = self.shorkie_mlp(x)

        else:

            shorkie_prediction = snps.new_zeros(
                snps.shape[0]
            )

        if self.snp_mlp is not None:

            snp_prediction = self.snp_mlp(snps)

        else:

            snp_prediction = x.new_zeros(
                x.shape[0]
            )

        prediction = (
            shorkie_prediction + snp_prediction
        )

        if return_components:

            return (
                prediction,
                shorkie_prediction,
                snp_prediction
            )

        return prediction


if __name__ == "__main__":

    from yeast_hybrid_dataset import create_dataloaders

    from mlp import (
        training_delta_rms,
        choose_divisors
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loaders, graph, stats = create_dataloaders(
        batch_size=64,
        representation="delta"
    )

    dataset = loaders["train"].dataset

    gene_rms, global_rms = training_delta_rms(
        dataset.bank.cpu().numpy(),
        dataset.lookup.cpu().numpy(),
        dataset.rows.cpu().numpy()
    )

    divisors = choose_divisors(
        gene_rms,
        global_rms,
        "global"
    )

    divisor = torch.as_tensor(
        divisors,
        dtype=torch.float32,
        device=device
    ).view(1, -1, 1)

    batch = next(iter(loaders["train"]))

    x = batch["x"].to(device) / divisor

    snps = batch["snps"].to(device)

    y = batch["y"].to(device)

    for mode in ("shorkie", "snp", "hybrid"):

        print(f"\n========== {mode.upper()} MODEL ==========")

        model = HybridMLP(
            num_genes=stats["num_genes"],
            embedding_dim=stats["embedding_dim"],
            num_snps=stats["num_snps"],
            hidden_dim=128,
            dropout=0.15,
            readout="pool",
            mode=mode
        ).to(device)

        prediction, shorkie_prediction, snp_prediction = (
            model(
                x,
                snps,
                return_components=True
            )
        )

        loss = F.mse_loss(
            prediction,
            y
        )

        loss.backward()

        assert prediction.shape == y.shape

        assert torch.isfinite(prediction).all()

        assert torch.isfinite(loss)

        assert torch.allclose(
            prediction,
            shorkie_prediction + snp_prediction
        )

        for parameter in model.parameters():

            if parameter.requires_grad:

                assert parameter.grad is not None
                assert torch.isfinite(parameter.grad).all()

        shorkie_params = (
            sum(
                p.numel()
                for p in model.shorkie_mlp.parameters()
                if p.requires_grad
            )
            if model.shorkie_mlp is not None
            else 0
        )

        snp_params = (
            sum(
                p.numel()
                for p in model.snp_mlp.parameters()
                if p.requires_grad
            )
            if model.snp_mlp is not None
            else 0
        )

        print("Device:", device)
        print("Embedding input:", tuple(x.shape))
        print("SNP input:", tuple(snps.shape))
        print("Prediction:", tuple(prediction.shape))

        print(
            "Shorkie parameters:",
            f"{shorkie_params:,}"
        )

        print(
            "SNP parameters:",
            f"{snp_params:,}"
        )

        print(
            "Total parameters:",
            f"{shorkie_params + snp_params:,}"
        )

        print("Initial MSE:", loss.item())

        print(
            "Shorkie output mean:",
            shorkie_prediction.mean().item()
        )

        print(
            "Shorkie output std:",
            shorkie_prediction.std().item()
        )

        print(
            "SNP output mean:",
            snp_prediction.mean().item()
        )

        print(
            "SNP output std:",
            snp_prediction.std().item()
        )

        print("Forward and backward pass successful")

        del model

    print("\n========== ALL MODEL TESTS PASSED ==========")