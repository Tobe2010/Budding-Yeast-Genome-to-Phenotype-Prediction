import argparse
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from yeast_dataset import load_arrays, PHENOTYPE_FILE


PROJECT_DIR = Path(__file__).resolve().parent

SNP_FEATURES_PATH = PROJECT_DIR / "snp_features_150.npy"
SNP_IDS_PATH = PROJECT_DIR / "snp_individual_ids.npy"

NUM_SNPS = 150


def load_snp_features(ids, splits, normalize=True):

    print("\n========== LOADING SNP FEATURES ==========")

    snp_features = np.load(
        SNP_FEATURES_PATH,
        allow_pickle=False
    ).astype(np.float32)

    snp_ids = np.load(
        SNP_IDS_PATH,
        allow_pickle=False
    )

    if snp_features.shape != (len(snp_ids), NUM_SNPS):
        raise ValueError("Unexpected SNP feature shape")

    snp_ids = pd.to_numeric(
        pd.Series(snp_ids),
        errors="raise"
    ).to_numpy(dtype=np.int64)

    if len(np.unique(snp_ids)) != len(snp_ids):
        raise ValueError("Duplicate SNP individual IDs")

    snp_index = pd.Index(snp_ids)

    matched_rows = snp_index.get_indexer(ids)

    aligned = np.full(
        (len(ids), NUM_SNPS),
        np.nan,
        dtype=np.float32
    )

    matched = matched_rows >= 0

    aligned[matched] = snp_features[
        matched_rows[matched]
    ]

    print(f"Original SNP matrix: {snp_features.shape}")
    print(f"Aligned SNP matrix: {aligned.shape}")
    print(f"Matched individuals: {matched.sum():,}")
    print(f"Unmatched individuals: {(~matched).sum():,}")

    for name, split in splits.items():

        rows = split["rows"]

        missing = (~matched[rows]).sum()

        print(
            f"{name}: {len(rows) - missing:,} / "
            f"{len(rows):,} matched"
        )

        if missing > 0:
            raise ValueError(
                f"{missing} individuals in {name} "
                "are missing SNP features"
            )

    aligned[~np.isfinite(aligned)] = np.nan

    train_rows = splits["train"]["rows"]

    train_snps = aligned[train_rows]

    valid_counts = np.isfinite(train_snps).sum(axis=0)

    if np.any(valid_counts == 0):
        raise ValueError(
            "At least one SNP has no valid training dosages"
        )

    means = np.nanmean(
        train_snps,
        axis=0
    ).astype(np.float32)

    missing_mask = np.isnan(aligned)

    missing_total = missing_mask.sum()

    aligned = np.where(
        missing_mask,
        means[None, :],
        aligned
    ).astype(np.float32)

    stds = aligned[train_rows].std(
        axis=0,
        ddof=0
    ).astype(np.float32)

    constant_snps = stds < 1e-8

    stds[constant_snps] = 1.0

    print(f"Imputed dosages: {missing_total:,}")
    print(f"Constant training SNPs: {constant_snps.sum()}")

    if normalize:

        aligned = (
            (aligned - means[None, :])
            / stds[None, :]
        ).astype(np.float32)

    if not np.isfinite(aligned).all():
        raise ValueError("Non-finite SNP features")

    snp_stats = {
        "num_snps": NUM_SNPS,
        "snp_mean": means.tolist(),
        "snp_std": stds.tolist(),
        "snp_normalized": normalize
    }

    print(f"SNP normalization: {normalize}")

    print(
        "Training SNP mean:",
        aligned[train_rows].mean()
    )

    print(
        "Training SNP std:",
        aligned[train_rows].std()
    )

    return aligned, snp_stats


class YeastHybridDataset(Dataset):

    def __init__(
        self,
        bank,
        lookup,
        uncertainty,
        ids,
        snps,
        split
    ):

        self.bank = bank
        self.lookup = lookup
        self.uncertainty = uncertainty
        self.ids = ids
        self.snps = snps

        self.rows = torch.as_tensor(
            split["rows"],
            dtype=torch.long
        )

        self.targets = torch.as_tensor(
            split["target"],
            dtype=torch.float32
        )

        self.fitness = torch.as_tensor(
            split["fitness"],
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, idx):

        row = self.rows[idx]

        return {
            "x": self.bank[self.lookup[row]],
            "snps": self.snps[row],
            "uncertainty": self.uncertainty[row],
            "y": self.targets[idx],
            "fitness": self.fitness[idx],
            "individual_id": self.ids[row]
        }


def create_dataloaders(
    phenotype_file=PHENOTYPE_FILE,
    batch_size=64,
    representation="delta",
    seed=42,
    normalize_snps=True
):

    bank, lookup, uncertainty, ids, splits, graph, stats = (
        load_arrays(
            phenotype_file,
            representation
        )
    )

    snps, snp_stats = load_snp_features(
        ids,
        splits,
        normalize=normalize_snps
    )

    stats.update(snp_stats)

    bank = torch.as_tensor(
        bank,
        dtype=torch.float32
    )

    lookup = torch.as_tensor(
        lookup,
        dtype=torch.long
    )

    uncertainty = torch.as_tensor(
        uncertainty,
        dtype=torch.float32
    )

    ids = torch.as_tensor(
        ids,
        dtype=torch.long
    )

    snps = torch.as_tensor(
        snps,
        dtype=torch.float32
    )

    loaders = {}

    for name, split in splits.items():

        dataset = YeastHybridDataset(
            bank,
            lookup,
            uncertainty,
            ids,
            snps,
            split
        )

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed)
        )

    graph = {
        key: torch.from_numpy(value)
        for key, value in graph.items()
    }

    return loaders, graph, stats


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "phenotype_file",
        nargs="?",
        default=PHENOTYPE_FILE
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--representation",
        choices=["full", "delta"],
        default="delta"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--no-snp-normalization",
        action="store_true"
    )

    args = parser.parse_args()

    loaders, graph, stats = create_dataloaders(
        phenotype_file=args.phenotype_file,
        batch_size=args.batch_size,
        representation=args.representation,
        seed=args.seed,
        normalize_snps=not args.no_snp_normalization
    )

    print("\n========== DATASET VALIDATION ==========")

    for name, loader in loaders.items():

        print(f"\n{name.upper()} SPLIT")

        print(f"Individuals: {len(loader.dataset):,}")

        batch = next(iter(loader))

        for key, value in batch.items():

            print(key, tuple(value.shape))

        assert batch["x"].shape[1:] == (
            stats["num_genes"],
            stats["embedding_dim"]
        )

        assert batch["snps"].shape[1] == NUM_SNPS

        assert torch.isfinite(batch["x"]).all()
        assert torch.isfinite(batch["snps"]).all()
        assert torch.isfinite(batch["y"]).all()

    print("\n========== DATASET STATISTICS ==========")

    print("Number of genes:", stats["num_genes"])
    print("Embedding dimension:", stats["embedding_dim"])
    print("Number of SNPs:", stats["num_snps"])
    print("Representation:", stats["representation"])
    print("Training fitness mean:", stats["fitness_mean"])
    print("Training fitness std:", stats["fitness_std"])
    print("SNP normalization:", stats["snp_normalized"])

    print("\nHybrid dataset ready for training")