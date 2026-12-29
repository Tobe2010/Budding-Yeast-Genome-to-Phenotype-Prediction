import gzip
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

CHUNK_SIZE = 128
ROUNDING_TOLERANCE = 1e-6

output_dir = Path("genotype_patterns")

if output_dir.exists() and any(output_dir.iterdir()):
    raise FileExistsError(
        "Rename genotype_patterns before regenerating it."
    )

files = sorted(Path(".").glob("geno_data_*.txt.gz"))

assert len(files) == 5, "Expected five genotype files"

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

snps = snps[
    snps["SNP"].str.fullmatch(r"snp\d+", na=False)
].copy().reset_index(drop=True)

snps["Index"] = snps["Index"].astype(int)

assert len(snps) == 41594
assert snps["Index"].is_unique
assert snps["Index"].is_monotonic_increasing
assert snps["SNP"].is_unique

snp_to_column = {
    int(index): position + 1
    for position, index in enumerate(snps["Index"])
}

gene_snps = pd.read_csv("gene_window_snps.csv")
gene_order = pd.read_csv("embedding_gene_order.csv")
gene_windows = pd.read_csv("gene_windows.csv")

NUM_GENES = len(gene_order)

assert NUM_GENES > 0
assert gene_order["Gene_ID"].is_unique

order_columns = ["Gene_Index", "Gene_ID", "Gene_Name"]

assert gene_windows[order_columns].equals(
    gene_order[order_columns]
), "Gene window and embedding order disagree"

assert np.array_equal(
    gene_order["Gene_Index"].to_numpy(),
    np.arange(NUM_GENES)
)

gene_snps["Index"] = gene_snps["Index"].astype(int)

assert gene_snps["Coordinate_Status"].eq("Mapped").all()
assert gene_snps["Corrected_Position"].notna().all()

assert gene_snps["Gene_Index"].isin(
    range(NUM_GENES)
).all()

assert gene_snps["Gene_ID"].eq(
    gene_snps["Gene_Index"].map(gene_order["Gene_ID"])
).all()

assert not gene_snps.duplicated(
    ["Gene_Index", "Index"]
).any()

assert gene_snps["SNP"].eq(
    gene_snps["Index"].map(snps.set_index("Index")["SNP"])
).all(), "SNP identifiers and original indices disagree"

gene_snps = gene_snps.sort_values(
    ["Gene_Index", "Index"]
).reset_index(drop=True)

selected_indices = sorted(gene_snps["Index"].unique())

assert selected_indices, "No mapped SNPs found"

selected_columns = [
    snp_to_column[index]
    for index in selected_indices
]

column_map = {
    index: i
    for i, index in enumerate(selected_indices)
}

gene_columns = []

for g in range(NUM_GENES):

    window = gene_snps[
        gene_snps["Gene_Index"] == g
    ]

    cols = [
        column_map[int(index)]
        for index in window["Index"]
    ]

    assert len(cols) == int(
        gene_windows.iloc[g]["SNP_Count"]
    )

    gene_columns.append(cols)

print("Number of genes:", NUM_GENES)
print("SNPs in genotype files:", len(snps))
print("Relevant unique SNPs:", len(selected_indices))

all_genotypes = []
all_ids = []
all_uncertainty = []

confident_count = 0
total_count = 0
total_uncertainty = 0.0
corrected_count = 0

for file in files:

    with gzip.open(file, "rt") as f:
        first_row = f.readline().split()

    assert len(first_row) == len(snps) + 1, (
        f"{file}: expected {len(snps) + 1} columns, "
        f"got {len(first_row)}"
    )

    int(first_row[0])
    float(first_row[1])

    reader = pd.read_csv(
        file,
        sep=r"\s+",
        header=None,
        usecols=[0] + selected_columns,
        chunksize=CHUNK_SIZE,
        dtype={0: np.int64}
    )

    for chunk in tqdm(
        reader,
        desc=file.name,
        unit="chunk"
    ):

        ids = chunk[0].to_numpy(dtype=np.int64)

        probabilities = chunk[
            selected_columns
        ].to_numpy(dtype=np.float64, copy=True)

        if not np.isfinite(probabilities).all():
            raise ValueError(
                f"Non-finite probabilities in {file}"
            )

        invalid = (
            (probabilities < -ROUNDING_TOLERANCE) |
            (probabilities > 1 + ROUNDING_TOLERANCE)
        )

        if invalid.any():
            raise ValueError(
                f"{file}: probabilities outside valid tolerance. "
                f"Min={probabilities.min()}, "
                f"Max={probabilities.max()}"
            )

        corrected_count += np.count_nonzero(
            (probabilities < 0) |
            (probabilities > 1)
        )

        np.clip(
            probabilities,
            0,
            1,
            out=probabilities
        )

        uncertainty = np.minimum(
            probabilities,
            1 - probabilities
        )

        confident_count += np.count_nonzero(
            uncertainty <= 0.05
        )

        total_count += probabilities.size
        total_uncertainty += uncertainty.sum()

        gene_uncertainty = np.zeros(
            (len(chunk), NUM_GENES),
            dtype=np.float32
        )

        for g, cols in enumerate(gene_columns):

            if cols:
                gene_uncertainty[:, g] = (
                    uncertainty[:, cols].mean(axis=1)
                )

        calls = (
            probabilities >= 0.5
        ).astype(np.uint8)

        all_ids.append(ids)
        all_genotypes.append(calls)
        all_uncertainty.append(gene_uncertainty)

assert total_count > 0

genotypes = np.concatenate(
    all_genotypes,
    axis=0
)

individual_ids = np.concatenate(all_ids)

uncertainty = np.concatenate(
    all_uncertainty,
    axis=0
)

del all_genotypes, all_ids, all_uncertainty

assert len(np.unique(individual_ids)) == len(individual_ids)

NUM_INDIVIDUALS = len(individual_ids)

assert genotypes.shape == (
    NUM_INDIVIDUALS,
    len(selected_indices)
)

assert uncertainty.shape == (
    NUM_INDIVIDUALS,
    NUM_GENES
)

print("\nIndividuals:", NUM_INDIVIDUALS)
print("Total genotype values:", total_count)
print("Corrected rounding errors:", corrected_count)

print(
    "Calls with at least 95% posterior confidence:",
    f"{100 * confident_count / total_count:.2f}%"
)

print(
    "Mean genotype uncertainty:",
    f"{total_uncertainty / total_count:.6f}"
)

output_dir.mkdir(exist_ok=True)

np.save(
    output_dir / "individual_ids.npy",
    individual_ids
)

np.save(
    output_dir / "gene_uncertainty.npy",
    uncertainty
)

lookup = np.zeros(
    (NUM_INDIVIDUALS, NUM_GENES),
    dtype=np.int32
)

total_unique = 0
statistics = []

for g, cols in enumerate(gene_columns):

    if cols:

        patterns, inverse = np.unique(
            genotypes[:, cols],
            axis=0,
            return_inverse=True
        )

    else:

        patterns = np.empty(
            (1, 0),
            dtype=np.uint8
        )

        inverse = np.zeros(
            NUM_INDIVIDUALS,
            dtype=np.int32
        )

    lookup[:, g] = inverse.reshape(-1)

    np.save(
        output_dir / f"gene_{g}_patterns.npy",
        patterns
    )

    total_unique += len(patterns)

    statistics.append({
        "Gene_Index": g,
        "Gene_ID": gene_order.iloc[g]["Gene_ID"],
        "Gene_Name": gene_order.iloc[g]["Gene_Name"],
        "SNP_Count": len(cols),
        "Unique_Patterns": len(patterns)
    })

    print(
        gene_order.iloc[g]["Gene_Name"],
        "| SNPs:", len(cols),
        "| Unique patterns:", len(patterns)
    )

np.save(
    output_dir / "embedding_lookup.npy",
    lookup
)

gene_order.to_csv(
    output_dir / "gene_order.csv",
    index=False
)

gene_snps.to_csv(
    output_dir / "snp_order.csv",
    index=False
)

pd.DataFrame(statistics).to_csv(
    output_dir / "pattern_statistics.csv",
    index=False
)

original = NUM_INDIVIDUALS * NUM_GENES

print("\nOriginal evaluations:", original)
print("Unique evaluations:", total_unique)

print(
    "Reduction:",
    f"{100 * (1 - total_unique / original):.2f}%"
)

print("Genotype preparation completed.")