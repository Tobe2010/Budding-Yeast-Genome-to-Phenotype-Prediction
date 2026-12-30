import json
import time

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.linalg import eigh
from scipy.stats import spearmanr
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parent

PATTERN_DIR = PROJECT_DIR / "genotype_patterns"

PHENOTYPE_FILE = (
    PROJECT_DIR / "phenoData/pheno_data_30C.txt.gz"
)

ALPHAS = np.array([
    0.1,
    1,
    10,
    100,
    1000,
    10000
], dtype=np.float64)

CHUNK_SIZE = 2048


def load_splits():

    phenotype = pd.read_csv(
        PHENOTYPE_FILE,
        sep="\t",
        compression="infer"
    )

    phenotype.columns = (
        phenotype.columns.str.strip()
    )

    phenotype["Number"] = (
        phenotype["Number"]
        .astype(str)
        .str.strip()
    )

    phenotype = phenotype.loc[
        phenotype["Number"]
        != "Individuals with phenotypes:"
    ].copy()

    numbers = pd.to_numeric(
        phenotype["Number"],
        errors="raise"
    )

    if (
        numbers.isna().any()
        or not np.equal(
            numbers,
            np.floor(numbers)
        ).all()
    ):

        raise ValueError("Invalid phenotype IDs")

    phenotype["Number"] = numbers.astype(
        np.int64
    )

    phenotype["Fitness"] = pd.to_numeric(
        phenotype["Fitness"],
        errors="raise"
    )

    fitness = phenotype.set_index(
        "Number"
    )["Fitness"]

    if not fitness.index.is_unique:

        raise ValueError(
            "Duplicate phenotype IDs"
        )

    ids = np.load(
        PATTERN_DIR / "individual_ids.npy",
        allow_pickle=False
    )

    if (
        ids.ndim != 1
        or not pd.Index(ids).is_unique
    ):

        raise ValueError("Invalid genotype IDs")

    splits = {}

    for name in ["train", "val", "test"]:

        arr = np.load(
            PROJECT_DIR / f"{name}_ids.npy",
            allow_pickle=False
        )

        if (
            arr.ndim != 1
            or not pd.Index(arr).is_unique
        ):

            raise ValueError(
                f"Invalid {name} IDs"
            )

        splits[name] = arr

    for a, b in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:

        if np.intersect1d(
            splits[a],
            splits[b]
        ).size:

            raise ValueError(
                f"Overlapping splits: {a}, {b}"
            )

    result = {}

    for name in ["train", "val"]:

        split_ids = splits[name]

        rows = pd.Index(ids).get_indexer(
            split_ids
        )

        y = fitness.reindex(
            split_ids
        ).to_numpy(dtype=np.float64)

        if (
            (rows < 0).any()
            or not np.isfinite(y).all()
        ):

            raise ValueError(
                f"Missing genotype or fitness in {name}"
            )

        result[name] = (
            rows,
            y,
            split_ids
        )

    return ids, result


def reconstruct_genotypes(
    rows,
    num_individuals
):

    order = pd.read_csv(
        PATTERN_DIR / "gene_order.csv"
    )

    snps = pd.read_csv(
        PATTERN_DIR / "snp_order.csv"
    )

    snps = snps.sort_values(
        ["Gene_Index", "Index"]
    ).reset_index(drop=True)

    if not np.array_equal(
        order["Gene_Index"],
        np.arange(len(order))
    ):

        raise ValueError("Invalid gene order")

    if snps.duplicated(
        ["Gene_Index", "Index"]
    ).any():

        raise ValueError(
            "Duplicate SNP within a gene window"
        )

    if not snps["Gene_Index"].isin(
        order["Gene_Index"]
    ).all():

        raise ValueError("Unknown gene index")

    if not snps["Gene_ID"].eq(
        snps["Gene_Index"].map(
            order.set_index("Gene_Index")["Gene_ID"]
        )
    ).all():

        raise ValueError(
            "Gene and SNP order mismatch"
        )

    if snps.groupby("Index")["SNP"].nunique().gt(1).any():

        raise ValueError(
            "Inconsistent SNP identifiers"
        )

    unique_snps = (
        snps[["Index", "SNP"]]
        .drop_duplicates("Index")
        .sort_values("Index")
        .reset_index(drop=True)
    )

    if not unique_snps["SNP"].is_unique:

        raise ValueError(
            "Repeated SNP identifier"
        )

    snp_to_col = {

        index: col

        for col, index in enumerate(
            unique_snps["Index"]
        )
    }

    lookup = np.load(
        PATTERN_DIR / "embedding_lookup.npy",
        allow_pickle=False,
        mmap_mode="r"
    )

    if lookup.shape != (
        num_individuals,
        len(order)
    ):

        raise ValueError(
            "Unexpected genotype lookup shape"
        )

    if not np.issubdtype(
        lookup.dtype,
        np.integer
    ):

        raise ValueError(
            "Invalid genotype lookup dtype"
        )

    X = np.empty(
        (len(rows), len(unique_snps)),
        dtype=np.uint8
    )

    written = np.zeros(
        len(unique_snps),
        dtype=bool
    )

    for g in tqdm(
        range(len(order)),
        desc="Reconstructing SNPs"
    ):

        gene_snps = snps.loc[
            snps["Gene_Index"] == g
        ]

        cols = np.array([

            snp_to_col[index]

            for index in gene_snps["Index"]

        ], dtype=np.int64)

        patterns = np.load(
            PATTERN_DIR / f"gene_{g}_patterns.npy",
            allow_pickle=False
        )

        if (
            patterns.ndim != 2
            or patterns.shape[1] != len(cols)
        ):

            raise ValueError(
                f"Pattern shape mismatch for gene {g}"
            )

        if not np.isin(
            patterns,
            [0, 1]
        ).all():

            raise ValueError(
                f"Non-binary genotype pattern for gene {g}"
            )

        pattern_ids = lookup[rows, g]

        if (
            (pattern_ids < 0).any()
            or (pattern_ids >= len(patterns)).any()
        ):

            raise ValueError(
                f"Invalid lookup index for gene {g}"
            )

        calls = patterns[pattern_ids]

        overlap = written[cols]

        if overlap.any():

            if not np.array_equal(
                X[:, cols[overlap]],
                calls[:, overlap]
            ):

                raise ValueError(
                    f"Inconsistent overlapping SNPs for gene {g}"
                )

        X[:, cols[~overlap]] = (
            calls[:, ~overlap]
        )

        written[cols] = True

    if not written.all():

        raise ValueError(
            "Some SNPs were not reconstructed"
        )

    return X, unique_snps


def fit_ridge_path(
    X_train,
    y_train
):

    n, d = X_train.shape

    x_mean = X_train.mean(
        axis=0,
        dtype=np.float64
    )

    y_mean = float(
        y_train.mean()
    )

    gram = np.zeros(
        (d, d),
        dtype=np.float64
    )

    rhs = np.zeros(
        d,
        dtype=np.float64
    )

    for start in tqdm(
        range(0, n, CHUNK_SIZE),
        desc="Training covariance"
    ):

        end = min(
            start + CHUNK_SIZE,
            n
        )

        block = X_train[start:end].astype(
            np.float64
        )

        block -= x_mean

        centered_y = (
            y_train[start:end] - y_mean
        )

        gram += block.T @ block

        rhs += block.T @ centered_y

    print(
        "Computing ridge eigendecomposition...",
        flush=True
    )

    eigenvalues, eigenvectors = eigh(
        gram,
        overwrite_a=True,
        check_finite=False
    )

    eigenvalues = np.maximum(
        eigenvalues,
        0
    )

    projected_rhs = (
        eigenvectors.T @ rhs
    )

    for alpha in ALPHAS:

        coefficients = eigenvectors @ (
            projected_rhs
            / (eigenvalues + alpha)
        )

        intercept = (
            y_mean - x_mean @ coefficients
        )

        yield (
            float(alpha),
            coefficients,
            float(intercept)
        )


def predict(
    X,
    coefficients,
    intercept
):

    predictions = np.empty(
        len(X),
        dtype=np.float64
    )

    for start in range(
        0,
        len(X),
        CHUNK_SIZE
    ):

        end = min(
            start + CHUNK_SIZE,
            len(X)
        )

        predictions[start:end] = (

            X[start:end].astype(np.float64)
            @ coefficients

            + intercept
        )

    return predictions


def calculate_metrics(
    y,
    prediction,
    train_std
):

    errors = prediction - y

    mse = float(
        np.mean(errors ** 2)
    )

    ss_tot = np.sum(
        (y - y.mean()) ** 2
    )

    r2 = (

        float(
            1 - np.sum(errors ** 2) / ss_tot
        )

        if ss_tot > 0

        else float("nan")
    )

    pearson = (

        float(
            np.corrcoef(y, prediction)[0, 1]
        )

        if y.std() > 0 and prediction.std() > 0

        else float("nan")
    )

    spearman = (

        float(
            spearmanr(y, prediction)[0]
        )

        if y.std() > 0 and prediction.std() > 0

        else float("nan")
    )

    return {

        "standardized_mse": (
            mse / train_std ** 2
        ),

        "rmse": float(np.sqrt(mse)),

        "mae": float(
            np.mean(np.abs(errors))
        ),

        "r2": r2,

        "pearson": pearson,

        "spearman": spearman
    }


def main():

    start = time.perf_counter()

    ids, splits = load_splits()

    train_rows, y_train, train_ids = (
        splits["train"]
    )

    val_rows, y_val, val_ids = (
        splits["val"]
    )

    train_std = float(
        y_train.std()
    )

    if (
        train_std <= 0
        or not np.isfinite(train_std)
    ):

        raise ValueError(
            "Invalid training fitness variance"
        )

    rows = np.concatenate([
        train_rows,
        val_rows
    ])

    X, unique_snps = reconstruct_genotypes(
        rows,
        len(ids)
    )

    X_train = X[:len(train_rows)]

    X_val = X[len(train_rows):]

    print(
        "\n========== RIDGE REGRESSION =========="
    )

    print(
        "Training shape:",
        X_train.shape
    )

    print(
        "Validation shape:",
        X_val.shape
    )

    print(
        "Unique SNPs:",
        X.shape[1]
    )

    print(
        "Genotype matrix MB:",
        round(X.nbytes / 1e6, 2)
    )

    print(
        "Training fitness mean:",
        y_train.mean()
    )

    print(
        "Training fitness std:",
        train_std
    )

    mean_prediction = np.full(
        len(y_val),
        y_train.mean()
    )

    mean_metrics = calculate_metrics(
        y_val,
        mean_prediction,
        train_std
    )

    print(
        "Mean baseline validation MSE:",
        mean_metrics["standardized_mse"]
    )

    results = []

    best = None
    best_prediction = None
    best_coefficients = None
    best_intercept = None

    for alpha, coefficients, intercept in fit_ridge_path(
        X_train,
        y_train
    ):

        prediction = predict(
            X_val,
            coefficients,
            intercept
        )

        if not np.isfinite(prediction).all():

            raise FloatingPointError(
                "Invalid ridge predictions"
            )

        metrics = calculate_metrics(
            y_val,
            prediction,
            train_std
        )

        result = {
            "alpha": alpha,
            **metrics
        }

        results.append(result)

        print(

            f"Alpha: {alpha:g} | "

            f"Val MSE: {metrics['standardized_mse']:.6f} | "

            f"Val RMSE: {metrics['rmse']:.6f} | "

            f"Val R2: {metrics['r2']:.6f}"
        )

        if (
            best is None
            or metrics["rmse"] < best["rmse"]
        ):

            best = result

            best_prediction = (
                prediction.copy()
            )

            best_coefficients = (
                coefficients.copy()
            )

            best_intercept = intercept

    output = (

        PROJECT_DIR

        / "statistical_baselines"

        / datetime.now().strftime(
            "ridge_%Y%m%d_%H%M%S_%f"
        )
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    pd.DataFrame(results).to_csv(
        output / "ridge_validation_results.csv",
        index=False
    )

    unique_snps["Coefficient"] = (
        best_coefficients
    )

    unique_snps.to_csv(
        output / "ridge_coefficients.csv",
        index=False
    )

    np.savez(

        output / "best_ridge.npz",

        coefficients=best_coefficients,

        intercept=best_intercept,

        snp_indices=unique_snps["Index"].to_numpy(
            dtype=np.int64
        ),

        alpha=best["alpha"],

        fitness_mean=y_train.mean(),

        fitness_std=train_std
    )

    pd.DataFrame({

        "Individual_ID": val_ids,

        "Actual_Fitness": y_val,

        "Predicted_Fitness": best_prediction

    }).to_csv(

        output / "validation_predictions.csv",

        index=False
    )

    summary = {

        "representation": "hardcall",

        "n_train": len(train_rows),

        "n_val": len(val_rows),

        "n_snps": len(unique_snps),

        "mean_baseline": mean_metrics,

        "best_ridge": best,

        "elapsed_seconds": (
            time.perf_counter() - start
        )
    }

    with open(
        output / "summary.json",
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    print(
        "\n========== BEST RIDGE MODEL =========="
    )

    for key, value in best.items():

        print(
            f"{key}: {value:.6f}"
        )

    print(
        "Elapsed seconds:",
        summary["elapsed_seconds"]
    )

    print(
        "Saved to:",
        output
    )

    print(
        "Test set remains unevaluated."
    )


if __name__ == "__main__":

    main()