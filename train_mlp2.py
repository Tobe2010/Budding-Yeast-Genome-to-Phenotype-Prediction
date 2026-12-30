import argparse
import json
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm import tqdm

from mlp2 import HybridMLP
from yeast_hybrid_dataset import create_dataloaders

from mlp import (
    set_seed,
    calculate_metrics,
    training_delta_rms,
    choose_divisors
)


PROJECT_DIR = Path(__file__).resolve().parent

HIDDEN_DIM = 128
DROPOUT = 0.15
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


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

        snps = batch["snps"].to(
            device,
            non_blocking=True
        )

        y = batch["y"].to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        prediction = model(x, snps)

        if prediction.shape != y.shape:
            raise ValueError(
                "Prediction and target shapes differ"
            )

        loss = F.mse_loss(prediction, y)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite training loss"
            )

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
def validate(
    model,
    loader,
    device,
    stats,
    divisor
):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    predictions = []
    actual = []

    shorkie_outputs = []
    snp_outputs = []

    individual_ids = []

    for batch in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        x = batch["x"].to(
            device,
            non_blocking=True
        ) / divisor

        snps = batch["snps"].to(
            device,
            non_blocking=True
        )

        y = batch["y"].to(
            device,
            non_blocking=True
        )

        prediction, shorkie_prediction, snp_prediction = (
            model(
                x,
                snps,
                return_components=True
            )
        )

        if prediction.shape != y.shape:
            raise ValueError(
                "Prediction and target shapes differ"
            )

        loss = F.mse_loss(prediction, y)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite validation loss"
            )

        n = y.numel()

        total_loss += loss.item() * n
        total_samples += n

        raw_prediction = (
            prediction.cpu().numpy().astype(np.float64)
            * stats["fitness_std"]
            + stats["fitness_mean"]
        )

        predictions.append(raw_prediction)

        actual.append(
            batch["fitness"].cpu().numpy()
        )

        shorkie_outputs.append(
            shorkie_prediction.cpu().numpy()
        )

        snp_outputs.append(
            snp_prediction.cpu().numpy()
        )

        individual_ids.append(
            batch["individual_id"].cpu().numpy()
        )

    if total_samples == 0:
        raise ValueError("Empty validation loader")

    predictions = np.concatenate(predictions)
    actual = np.concatenate(actual)

    shorkie_outputs = np.concatenate(
        shorkie_outputs
    )

    snp_outputs = np.concatenate(
        snp_outputs
    )

    individual_ids = np.concatenate(
        individual_ids
    )

    metrics = calculate_metrics(
        actual,
        predictions
    )

    metrics["loss"] = (
        total_loss / total_samples
    )

    metrics["prediction_mean"] = float(
        predictions.mean()
    )

    metrics["prediction_std"] = float(
        predictions.std()
    )

    metrics["actual_std"] = float(
        actual.std()
    )

    metrics["shorkie_output_mean"] = float(
        shorkie_outputs.mean()
    )

    metrics["shorkie_output_std"] = float(
        shorkie_outputs.std()
    )

    metrics["snp_output_mean"] = float(
        snp_outputs.mean()
    )

    metrics["snp_output_std"] = float(
        snp_outputs.std()
    )

    if (
        shorkie_outputs.std() > 0
        and snp_outputs.std() > 0
    ):

        metrics["branch_correlation"] = float(
            np.corrcoef(
                shorkie_outputs,
                snp_outputs
            )[0, 1]
        )

    else:

        metrics["branch_correlation"] = float("nan")

    prediction_table = pd.DataFrame({
        "Individual_ID": individual_ids,
        "Actual_Fitness": actual,
        "Predicted_Fitness": predictions,
        "Shorkie_Output": shorkie_outputs,
        "SNP_Output": snp_outputs,
        "Residual": actual - predictions
    })

    return metrics, prediction_table


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=15
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--mode",
        choices=["hybrid", "shorkie", "snp"],
        default="hybrid"
    )

    parser.add_argument(
        "--representation",
        choices=["delta"],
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

    parser.add_argument(
        "--no-snp-normalization",
        action="store_true"
    )

    args = parser.parse_args()

    if (
        min(
            args.epochs,
            args.batch_size,
            args.patience
        ) <= 0
        or args.lr <= 0
    ):

        parser.error("Invalid training parameters")

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    loaders, _, stats = create_dataloaders(
        batch_size=args.batch_size,
        representation=args.representation,
        seed=args.seed,
        normalize_snps=not args.no_snp_normalization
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

    print(
        "Minimum gene RMS:",
        float(gene_rms.min())
    )

    print(
        "Median gene RMS:",
        float(np.median(gene_rms))
    )

    print(
        "Maximum gene RMS:",
        float(gene_rms.max())
    )

    print("Scaling mode:", args.delta_scale)

    print(
        "Global RMS after scaling:",
        float(
            np.sqrt(
                np.mean(
                    (gene_rms / divisors) ** 2
                )
            )
        )
    )

    model = HybridMLP(
        num_genes=stats["num_genes"],
        embedding_dim=stats["embedding_dim"],
        num_snps=stats["num_snps"],
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        readout=args.readout,
        mode=args.mode
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    )

    run_name = (
        f"{args.mode}_"
        f"{args.readout}_"
        f"{args.representation}_"
        f"{args.delta_scale}_"
        f"seed{args.seed}_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    output_dir = (
        PROJECT_DIR
        / "training_runs"
        / run_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    pd.DataFrame({
        "Gene_Index": np.arange(len(gene_rms)),
        "Training_RMS": gene_rms,
        "Input_Divisor": divisors,
        "Scaled_RMS": gene_rms / divisors
    }).to_csv(
        output_dir / "embedding_magnitudes.csv",
        index=False
    )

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

    config = {
        **vars(args),
        "architecture": "additive_hybrid_mlp",
        "hidden_dim": HIDDEN_DIM,
        "snp_hidden_dims": [64, 32],
        "dropout": DROPOUT,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP,
        "scheduler_factor": 0.5,
        "scheduler_patience": 5,
        "scheduler_min_lr": 1e-6,
        "shorkie_parameters": shorkie_params,
        "snp_parameters": snp_params,
        "num_parameters": shorkie_params + snp_params,
        "device": str(device),
        "dataset_stats": stats
    }

    with open(
        output_dir / "config.json",
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=2
        )

    history = []

    best_loss = float("inf")
    best_epoch = 0
    best_metrics = None

    epochs_without_improvement = 0

    print("\n========== TRAINING ==========")

    print("Device:", device)
    print("Model mode:", args.mode)
    print("Readout:", args.readout)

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

    print(
        "Training individuals:",
        len(loaders["train"].dataset)
    )

    print(
        "Validation individuals:",
        len(loaders["val"].dataset)
    )

    print("SNP normalization:", stats["snp_normalized"])
    print("Output:", output_dir)
    print("Test set will not be evaluated.")

    for epoch in range(
        1,
        args.epochs + 1
    ):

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

        val, prediction_table = validate(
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
            "prediction_mean": val["prediction_mean"],
            "prediction_std": val["prediction_std"],
            "actual_std": val["actual_std"],
            "shorkie_output_mean": val["shorkie_output_mean"],
            "shorkie_output_std": val["shorkie_output_std"],
            "snp_output_mean": val["snp_output_mean"],
            "snp_output_std": val["snp_output_std"],
            "branch_correlation": val["branch_correlation"],
            "learning_rate": lr_used,
            "next_learning_rate": (
                optimizer.param_groups[0]["lr"]
            ),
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
            best_metrics = val.copy()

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

            temporary = (
                output_dir / "best_model.tmp"
            )

            torch.save(
                checkpoint,
                temporary
            )

            temporary.replace(
                output_dir / "best_model.pt"
            )

            prediction_table.to_csv(
                output_dir / "best_val_predictions.csv",
                index=False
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

        print(
            f"Prediction STD: "
            f"{val['prediction_std']:.6f} | "
            f"Actual STD: "
            f"{val['actual_std']:.6f} | "
            f"Shorkie STD: "
            f"{val['shorkie_output_std']:.6f} | "
            f"SNP STD: "
            f"{val['snp_output_std']:.6f} | "
            f"Branch Corr: "
            f"{val['branch_correlation']:.4f}"
        )

        if (
            epochs_without_improvement
            >= args.patience
        ):

            print("Early stopping triggered.")
            break

    print("\n========== TRAINING COMPLETE ==========")

    print("Model mode:", args.mode)
    print("Best epoch:", best_epoch)
    print("Best validation MSE:", best_loss)
    print("Best validation RMSE:", best_metrics["rmse"])
    print("Best validation MAE:", best_metrics["mae"])
    print("Best validation R2:", best_metrics["r2"])
    print("Best validation Pearson:", best_metrics["pearson"])
    print("Best validation Spearman:", best_metrics["spearman"])

    print(
        "Total epoch time (seconds):",
        sum(
            r["epoch_seconds"]
            for r in history
        )
    )

    print(
        "Best checkpoint:",
        output_dir / "best_model.pt"
    )

    print(
        "History:",
        output_dir / "training_history.csv"
    )

    print(
        "Predictions:",
        output_dir / "best_val_predictions.csv"
    )

    print("Test set remains unevaluated.")


if __name__ == "__main__":

    main()