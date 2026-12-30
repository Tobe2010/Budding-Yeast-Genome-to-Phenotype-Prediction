import argparse
import json
import random
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.stats import spearmanr
from tqdm import tqdm

from yeast_dataset import create_dataloaders


PROJECT_DIR = Path(__file__).resolve().parent

HIDDEN_DIM = 128
DROPOUT = 0.15
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


class ShorkieMLP(nn.Module):

    def __init__(
        self,
        num_genes,
        embedding_dim,
        hidden_dim=128,
        dropout=0.15,
        readout="pool"
    ):
        super().__init__()

        self.num_genes = num_genes
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.readout = readout

        if readout not in ("pool", "flat"):
            raise ValueError("readout must be pool or flat")

        self.input_projection = nn.Linear(
            embedding_dim, hidden_dim
        )

        self.gene_identity = nn.Parameter(
            torch.empty(num_genes, hidden_dim)
        )

        nn.init.normal_(self.gene_identity, std=0.02)

        self.input_norm = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

        self.gene_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim)
            )
            for _ in range(2)
        ])

        self.gene_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(2)
        ])

        if readout == "pool":

            self.pooling = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1)
            )

        in_dim = (
            hidden_dim
            if readout == "pool"
            else num_genes * hidden_dim
        )

        self.regressor = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x):

        if x.ndim != 3 or x.shape[1:] != (
            self.num_genes,
            self.embedding_dim
        ):
            raise ValueError("Unexpected input embedding shape")

        x = self.input_projection(x)

        x = F.gelu(
            self.input_norm(x + self.gene_identity)
        )

        for layer, norm in zip(
            self.gene_layers,
            self.gene_norms
        ):

            x = norm(
                x + self.dropout(F.gelu(layer(x)))
            )

        if self.readout == "pool":

            weights = torch.softmax(
                self.pooling(x),
                dim=1
            )

            x = (weights * x).sum(dim=1)

        else:

            x = x.flatten(start_dim=1)

        return self.regressor(x).squeeze(-1)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)

    if not (
        actual.shape == predicted.shape
        and actual.size > 0
        and np.isfinite(actual).all()
        and np.isfinite(predicted).all()
    ):
        raise ValueError("Invalid predictions or targets")

    errors = predicted - actual

    mse = float(np.mean(errors ** 2))
    mae = float(np.mean(np.abs(errors)))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - actual.mean()) ** 2)

    r2 = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 0
        else float("nan")
    )

    if (
        actual.size > 1
        and actual.std() > 0
        and predicted.std() > 0
    ):

        pearson = float(
            np.corrcoef(actual, predicted)[0, 1]
        )

        spearman = float(
            spearmanr(actual, predicted)[0]
        )

    else:

        pearson = float("nan")
        spearman = float("nan")

    return {
        "rmse": float(np.sqrt(mse)),
        "mae": mae,
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman
    }


def training_delta_rms(bank, lookup, rows):

    if len(rows) == 0:
        raise ValueError("Empty training split")

    energy = np.mean(
        bank.astype(np.float64) ** 2,
        axis=1
    )

    total = np.zeros(
        lookup.shape[1],
        dtype=np.float64
    )

    for start in range(0, len(rows), 2048):

        indices = lookup[rows[start:start + 2048]]

        total += energy[indices].sum(axis=0)

    gene_rms = np.sqrt(total / len(rows))

    global_rms = float(
        np.sqrt(np.mean(gene_rms ** 2))
    )

    if not np.isfinite(gene_rms).all() or global_rms <= 0:
        raise ValueError("Invalid embedding RMS")

    return gene_rms, global_rms


def choose_divisors(gene_rms, global_rms, mode):

    if mode == "global":

        return np.full_like(gene_rms, global_rms)

    if mode == "per-gene":

        return np.maximum(
            gene_rms,
            max(global_rms * 0.05, 1e-12)
        )

    if mode == "none":

        return np.ones_like(gene_rms)

    raise ValueError("Invalid scaling mode")


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    epoch,
    divisor
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch} | train",
        leave=False
    )

    for batch in progress:

        x = batch["x"].to(
            device,
            non_blocking=True
        ) / divisor

        y = batch["y"].to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        prediction = model(x)

        if prediction.shape != y.shape:
            raise ValueError("Prediction and target shapes differ")

        loss = F.mse_loss(prediction, y)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP,
            error_if_nonfinite=True
        )

        optimizer.step()

        n = y.numel()

        total_loss += loss.item() * n
        total_samples += n

        progress.set_postfix(
            mse=f"{total_loss / total_samples:.5f}"
        )

    if total_samples == 0:
        raise ValueError("Empty training loader")

    return total_loss / total_samples


@torch.no_grad()
def validate(model, loader, device, stats, divisor):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    predictions = []
    actual = []

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        x = batch["x"].to(
            device,
            non_blocking=True
        ) / divisor

        y = batch["y"].to(
            device,
            non_blocking=True
        )

        prediction = model(x)

        if prediction.shape != y.shape:
            raise ValueError("Prediction and target shapes differ")

        loss = F.mse_loss(prediction, y)

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")

        n = y.numel()

        total_loss += loss.item() * n
        total_samples += n

        raw_prediction = (
            prediction.cpu().numpy().astype(np.float64)
            * stats["fitness_std"]
            + stats["fitness_mean"]
        )

        predictions.append(raw_prediction)
        actual.append(batch["fitness"].cpu().numpy())

    if total_samples == 0:
        raise ValueError("Empty validation loader")

    metrics = calculate_metrics(
        np.concatenate(actual),
        np.concatenate(predictions)
    )

    metrics["loss"] = total_loss / total_samples

    return metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--representation",
        choices=["delta", "full"],
        default="delta"
    )

    parser.add_argument(
        "--delta-scale",
        choices=["global", "per-gene", "none"],
        default="global"
    )

    parser.add_argument(
        "--readout",
        choices=["pool", "flat"],
        default="pool"
    )

    args = parser.parse_args()

    if args.representation != "delta":
        parser.error(
            "This experiment requires reference-relative delta embeddings"
        )

    if min(args.epochs, args.batch_size, args.patience) <= 0 or args.lr <= 0:
        parser.error(
            "Epochs, batch size, patience and learning rate must be positive"
        )

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loaders, _, stats = create_dataloaders(
        batch_size=args.batch_size,
        representation=args.representation,
        seed=args.seed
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
        args.delta_scale
    )

    divisor = torch.as_tensor(
        divisors,
        dtype=torch.float32,
        device=device
    ).view(1, -1, 1)

    stats["input_divisors"] = divisors.tolist()
    stats["delta_scale"] = args.delta_scale

    print("\n========== EMBEDDING MAGNITUDE ==========")

    print("Training global RMS:", global_rms)
    print("Minimum gene RMS:", float(gene_rms.min()))
    print("Median gene RMS:", float(np.median(gene_rms)))
    print("Maximum gene RMS:", float(gene_rms.max()))
    print("Scaling mode:", args.delta_scale)

    print("Global RMS after scaling:", float(
        np.sqrt(np.mean((gene_rms / divisors) ** 2))
    ))

    model = ShorkieMLP(
        num_genes=stats["num_genes"],
        embedding_dim=stats["embedding_dim"],
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        readout=args.readout
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )

    run_name = (
        f"mlp_{args.readout}_"
        f"{args.representation}_"
        f"{args.delta_scale}_seed{args.seed}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    output_dir = PROJECT_DIR / "training_runs" / run_name

    output_dir.mkdir(parents=True, exist_ok=False)

    pd.DataFrame({
        "Gene_Index": np.arange(len(gene_rms)),
        "Training_RMS": gene_rms,
        "Input_Divisor": divisors,
        "Scaled_RMS": gene_rms / divisors
    }).to_csv(
        output_dir / "embedding_magnitudes.csv",
        index=False
    )

    config = {
        **vars(args),
        "architecture": "shorkie_mlp",
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP,
        "scheduler_factor": 0.5,
        "scheduler_patience": 5,
        "scheduler_min_lr": 1e-6,
        "device": str(device),
        "num_parameters": sum(
            p.numel()
            for p in model.parameters()
            if p.requires_grad
        ),
        "dataset_stats": stats
    }

    with open(output_dir / "config.json", "w") as f:

        json.dump(config, f, indent=2)

    history = []

    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print("\n========== TRAINING ==========")

    print("Device:", device)
    print("Architecture: Shorkie + MLP")
    print("Readout:", args.readout)
    print("Representation:", args.representation)
    print("Trainable parameters:", config["num_parameters"])

    print(
        "Training individuals:",
        len(loaders["train"].dataset)
    )

    print(
        "Validation individuals:",
        len(loaders["val"].dataset)
    )

    print("Output:", output_dir)
    print("Test set will not be evaluated.")

    for epoch in range(1, args.epochs + 1):

        start = time.perf_counter()

        lr_used = optimizer.param_groups[0]["lr"]

        train_loss = train_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            epoch,
            divisor
        )

        val = validate(
            model,
            loaders["val"],
            device,
            stats,
            divisor
        )

        scheduler.step(val["loss"])

        elapsed = time.perf_counter() - start

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_rmse": (
                np.sqrt(train_loss)
                * stats["fitness_std"]
            ),
            "val_loss": val["loss"],
            "val_rmse": val["rmse"],
            "val_mae": val["mae"],
            "val_r2": val["r2"],
            "val_pearson": val["pearson"],
            "val_spearman": val["spearman"],
            "learning_rate": lr_used,
            "next_learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": elapsed
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            output_dir / "training_history.csv",
            index=False
        )

        improved = val["loss"] < best_loss

        if improved:

            best_loss = val["loss"]
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": config,
                "stats": stats,
                "val_metrics": val
            }

            temporary = output_dir / "best_model.tmp"

            torch.save(checkpoint, temporary)

            temporary.replace(
                output_dir / "best_model.pt"
            )

        else:

            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:03d} | "
            f"Train MSE: {train_loss:.6f} | "
            f"Val MSE: {val['loss']:.6f} | "
            f"Val RMSE: {val['rmse']:.6f} | "
            f"Val R2: {val['r2']:.4f} | "
            f"LR: {lr_used:.2e} | "
            f"Time: {elapsed:.1f}s"
            + (
                " | Best model saved"
                if improved
                else ""
            )
        )

        if epochs_without_improvement >= args.patience:

            print("Early stopping triggered.")

            break

    print("\n========== TRAINING COMPLETE ==========")

    print("Best epoch:", best_epoch)
    print("Best validation MSE:", best_loss)

    print(
        "Best validation RMSE:",
        np.sqrt(best_loss) * stats["fitness_std"]
    )

    print(
        "Total epoch time (seconds):",
        sum(r["epoch_seconds"] for r in history)
    )

    print("Best checkpoint:", output_dir / "best_model.pt")
    print("History:", output_dir / "training_history.csv")
    print("Test set remains unevaluated.")


if __name__ == "__main__":
    main()