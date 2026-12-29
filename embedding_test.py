import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

EMBED_DIM = 384

PATTERN_DIR = Path("genotype_patterns")
EMBED_DIR = Path("individual_embeddings")
OUTPUT_DIR = Path("embedding_quality")

PCA_GENES = ["MKT1", "HAP1", "MDS3", "TKL2"]

OUTPUT_DIR.mkdir(exist_ok=True)

with open(EMBED_DIR / "manifest.json") as f:
    manifest = json.load(f)

assert manifest["format"] == "reference_delta_v1"
assert manifest["embedding_dim"] == EMBED_DIM

gene_order = pd.read_csv("embedding_gene_order.csv")

pattern_order = pd.read_csv(
    PATTERN_DIR / "gene_order.csv"
)

embedding_order = pd.read_csv(
    EMBED_DIR / "gene_order.csv"
)

columns = ["Gene_Index", "Gene_ID", "Gene_Name"]

assert gene_order[columns].equals(
    pattern_order[columns]
)

assert gene_order[columns].equals(
    embedding_order[columns]
)

assert gene_order["Gene_ID"].is_unique

NUM_GENES = len(gene_order)

assert NUM_GENES > 0

assert np.array_equal(
    gene_order["Gene_Index"].to_numpy(),
    np.arange(NUM_GENES)
)

reference = np.load(
    "reference_embeddings.npy",
    allow_pickle=False
)

lookup = np.load(
    PATTERN_DIR / "embedding_lookup.npy",
    allow_pickle=False
)

ids = np.load(
    PATTERN_DIR / "individual_ids.npy",
    allow_pickle=False
)

snps = pd.read_csv(
    PATTERN_DIR / "snp_order.csv"
)

assert reference.shape == (NUM_GENES, EMBED_DIM)
assert np.isfinite(reference).all()
assert len(ids) > 0
assert len(np.unique(ids)) == len(ids)
assert lookup.shape == (len(ids), NUM_GENES)
assert np.issubdtype(lookup.dtype, np.integer)


def verify_hash(path):

    path = Path(path)

    normalized_files = {
        key.replace("\\", "/"): value
        for key, value in manifest["files"].items()
    }

    expected = normalized_files[path.as_posix()]

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    if h.hexdigest() != expected:
        raise ValueError(
            f"Input changed after embedding: {path}"
        )

for path in [
    Path("reference_embeddings.npy"),
    Path("embedding_gene_order.csv"),
    PATTERN_DIR / "gene_order.csv",
    PATTERN_DIR / "snp_order.csv",
    PATTERN_DIR / "embedding_lookup.npy",
    PATTERN_DIR / "individual_ids.npy"
]:
    verify_hash(path)


def safe_mean(x):

    x = np.asarray(x)
    x = x[np.isfinite(x)]

    return float(x.mean()) if x.size else np.nan


def safe_min(x):

    x = np.asarray(x)
    x = x[np.isfinite(x)]

    return float(x.min()) if x.size else np.nan


records = []
pca_data = {}

for g, gene in gene_order.iterrows():

    name = gene["Gene_Name"]

    pattern_path = (
        PATTERN_DIR / f"gene_{g}_patterns.npy"
    )

    verify_hash(pattern_path)

    patterns = np.load(
        pattern_path,
        allow_pickle=False
    )

    delta = np.load(
        EMBED_DIR / f"gene_{g}.npy",
        allow_pickle=False
    )

    assert patterns.ndim == 2
    assert len(patterns) > 0
    assert np.isin(patterns, [0, 1]).all()

    assert len(
        np.unique(patterns, axis=0)
    ) == len(patterns)

    assert delta.shape == (
        len(patterns), EMBED_DIM
    )

    assert np.isfinite(delta).all()

    pattern_ids = lookup[:, g]

    assert pattern_ids.min() >= 0
    assert pattern_ids.max() < len(patterns)

    frequencies = np.bincount(
        pattern_ids,
        minlength=len(patterns)
    )

    assert (frequencies > 0).all()

    full = (
        delta + reference[g]
    ).astype(np.float32)

    assert np.isfinite(full).all()

    delta_norm = np.linalg.norm(
        delta.astype(np.float64),
        axis=1
    )

    ref_norm = np.linalg.norm(
        reference[g].astype(np.float64)
    )

    embedding_norm = np.linalg.norm(
        full.astype(np.float64),
        axis=1
    )

    ref_cosine = np.divide(
        full.astype(np.float64)
        @ reference[g].astype(np.float64),
        embedding_norm * ref_norm,
        out=np.full(len(full), np.nan),
        where=(embedding_norm * ref_norm) > 0
    )

    ref_cosine = np.clip(
        ref_cosine, -1, 1
    )

    gene_snps = snps[
        snps["Gene_Index"] == g
    ].sort_values("Index")

    assert len(gene_snps) == patterns.shape[1]

    assert gene_snps["Gene_ID"].eq(
        gene["Gene_ID"]
    ).all()

    assert not gene_snps["Index"].duplicated().any()

    by = gene_snps["BY allele"].to_numpy()
    rm = gene_snps["RM allele"].to_numpy()
    ref = gene_snps["Reference"].to_numpy()

    assert ((by == ref) | (rm == ref)).all()

    reference_differences = (
        ((patterns == 0) & (by != ref)) |
        ((patterns == 1) & (rm != ref))
    ).sum(axis=1)

    reference_patterns = reference_differences == 0

    reference_check = (
        float(delta_norm[reference_patterns].max())
        if reference_patterns.any()
        else np.nan
    )

    euclidean = pdist(
        full,
        metric="euclidean"
    )

    cosine = np.clip(
        1 - pdist(full, metric="cosine"),
        -1,
        1
    )

    if patterns.shape[1] > 0:

        snp_distance = np.rint(
            pdist(patterns, metric="hamming")
            * patterns.shape[1]
        )

    else:

        snp_distance = np.zeros_like(euclidean)

    rho = np.nan

    if (
        len(euclidean) > 1
        and np.ptp(euclidean) > 0
        and np.ptp(snp_distance) > 0
    ):

        rho = float(
            spearmanr(
                snp_distance,
                euclidean
            )[0]
        )

    unique_embeddings = len(
        np.unique(full, axis=0)
    )

    record = {
        "Gene_Index": g,
        "Gene_ID": gene["Gene_ID"],
        "Gene_Name": name,
        "SNP_Count": patterns.shape[1],
        "Unique_Patterns": len(patterns),
        "Unique_Embeddings": unique_embeddings,
        "Exact_Embedding_Collisions":
            len(patterns) - unique_embeddings,
        "Zero_Norm_Embeddings":
            int((embedding_norm == 0).sum()),
        "Mean_Delta_Norm":
            safe_mean(delta_norm),
        "Weighted_Mean_Delta_Norm":
            float(np.average(
                delta_norm,
                weights=frequencies
            )),
        "Max_Delta_Norm":
            float(delta_norm.max()),
        "Reference_Norm":
            float(ref_norm),
        "Mean_Relative_Delta_Norm":
            safe_mean(delta_norm) / ref_norm
            if ref_norm > 0 else np.nan,
        "Mean_Reference_Cosine":
            safe_mean(ref_cosine),
        "Mean_Pairwise_Cosine":
            safe_mean(cosine),
        "Min_Pairwise_Cosine":
            safe_min(cosine),
        "Mean_Pairwise_Euclidean":
            safe_mean(euclidean),
        "SNP_Embedding_Spearman":
            rho,
        "Reference_Matching_Patterns":
            int(reference_patterns.sum()),
        "Reference_Match_Max_Delta":
            reference_check
    }

    records.append(record)

    print(
        f"{name:12s} | "
        f"Patterns: {len(patterns):4d} | "
        f"Unique: {unique_embeddings:4d} | "
        f"Mean distance: "
        f"{record['Mean_Pairwise_Euclidean']:.6f} | "
        f"Spearman: {rho:.4f}"
    )

    if name in PCA_GENES and len(full) >= 2:

        centered = (
            full.astype(np.float64)
            - full.mean(axis=0, dtype=np.float64)
        )

        u, s, _ = np.linalg.svd(
            centered,
            full_matrices=False
        )

        variance = s ** 2

        explained = (
            100 * variance[:2] / variance.sum()
            if variance.sum() > 0
            else np.zeros(2)
        )

        pca_data[name] = (
            u[:, :2] * s[:2],
            explained,
            reference_differences
        )

report = pd.DataFrame(records)

report.to_csv(
    OUTPUT_DIR / "embedding_quality.csv",
    index=False
)

if pca_data:

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        constrained_layout=True
    )

    for ax in axes.flat:
        ax.set_visible(False)

    for ax, (name, data) in zip(
        axes.flat, pca_data.items()
    ):

        coords, explained, differences = data

        ax.set_visible(True)

        scatter = ax.scatter(
            coords[:, 0],
            coords[:, 1],
            c=differences,
            cmap="viridis",
            s=22,
            alpha=0.8
        )

        ax.set_title(name)

        ax.set_xlabel(
            f"PC1 ({explained[0]:.1f}%)"
        )

        ax.set_ylabel(
            f"PC2 ({explained[1]:.1f}%)"
        )

        fig.colorbar(
            scatter,
            ax=ax,
            label="SNP differences from reference"
        )

    fig.suptitle(
        "PCA of unique Shorkie gene embeddings"
    )

    fig.savefig(
        OUTPUT_DIR / "embedding_pca.png",
        dpi=200
    )

    plt.close(fig)

ordered = report.sort_values(
    "SNP_Embedding_Spearman"
)

fig, ax = plt.subplots(
    figsize=(10, max(6, NUM_GENES * 0.23))
)

ax.barh(
    ordered["Gene_ID"],
    ordered["SNP_Embedding_Spearman"],
    color="#2878a0"
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlim(-1, 1)

ax.set_xlabel("Spearman correlation")

ax.set_title(
    "SNP Hamming distance vs embedding Euclidean distance"
)

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "snp_embedding_correlation.png",
    dpi=200
)

plt.close(fig)

print("\n========== EMBEDDING QUALITY SUMMARY ==========")

print("Genes:", len(report))

print("Individuals:", len(ids))

print(
    "Total unique genotype patterns:",
    report["Unique_Patterns"].sum()
)

print(
    "Exact embedding collisions:",
    report["Exact_Embedding_Collisions"].sum()
)

print(
    "Zero-norm embeddings:",
    report["Zero_Norm_Embeddings"].sum()
)

print(
    "Mean per-gene pairwise cosine:",
    report["Mean_Pairwise_Cosine"].mean()
)

print(
    "Mean per-gene Spearman:",
    report["SNP_Embedding_Spearman"].mean()
)

print(
    "Median per-gene Spearman:",
    report["SNP_Embedding_Spearman"].median()
)

print(
    "Genes with reference-matching patterns:",
    (report["Reference_Matching_Patterns"] > 0).sum()
)

print(
    "Largest reference-matching delta:",
    report["Reference_Match_Max_Delta"].max()
)

print("Report saved to:", OUTPUT_DIR)