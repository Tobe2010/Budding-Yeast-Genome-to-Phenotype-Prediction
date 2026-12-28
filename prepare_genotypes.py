import gzip
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm

CHUNK_SIZE = 128
TOLERANCE = 1e-6

output_dir = Path("genotype_patterns")
output_dir.mkdir(exist_ok=True)

files = sorted(Path(".").glob("geno_data_*.txt.gz"))

assert len(files) == 5, "Expected five genotype files"

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

snps = snps[
    snps["SNP"].str.fullmatch(r"snp\d+", na=False)
].copy().reset_index(drop=True)

snps["Index"] = snps["Index"].astype(int)

assert snps["Index"].is_unique
assert snps["Index"].is_monotonic_increasing

snp_to_column = {
    int(index): position + 1
    for position, index in enumerate(snps["Index"])
}

gene_snps = pd.read_csv("gene_window_snps.csv")
gene_order = pd.read_csv("embedding_gene_order.csv")
gene_windows = pd.read_csv("gene_windows.csv")

NUM_GENES = len(gene_order)

assert NUM_GENES == 58
assert gene_order["Gene_ID"].is_unique

assert (
    gene_windows["Gene_ID"].tolist()
    == gene_order["Gene_ID"].tolist()
)

assert np.array_equal(
    gene_windows["Gene_Index"].to_numpy(),
    np.arange(NUM_GENES)
)

gene_snps["Index"] = gene_snps["Index"].astype(int)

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
    gene_snps["Index"].map(
        snps.set_index("Index")["SNP"]
    )
).all()

selected_indices = sorted(
    gene_snps["Index"].unique()
)

assert selected_indices, "No SNPs found in gene windows"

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
    ].sort_values("Index")

    columns = [
        column_map[int(index)]
        for index in window["Index"]
    ]

    gene_columns.append(columns)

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

    assert len(first_row) == len(snps) + 1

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

        ids = chunk[0].to_numpy()

        probabilities = chunk[
            selected_columns
        ].to_numpy(dtype=np.float64)

        invalid = (
            ~np.isfinite(probabilities) |
            (probabilities < -TOLERANCE) |
            (probabilities > 1 + TOLERANCE)
        )

        if invalid.any():

            rows, cols = np.where(invalid)

            print("\nInvalid genotype values detected")
            print("File:", file.name)
            print("Invalid count:", invalid.sum())

            for row, col in zip(rows[:10], cols[:10]):

                print(
                    "Individual:", ids[row],
                    "SNP Index:", selected_indices[col],
                    "Probability:", probabilities[row, col]
                )

            raise ValueError(
                "Significant invalid genotype probabilities"
            )

        rounding_errors = (
            (probabilities < 0) |
            (probabilities > 1)
        )

        corrected_count += rounding_errors.sum()

        probabilities = np.clip(
            probabilities,
            0.0,
            1.0
        )

        uncertainty = np.minimum(
            probabilities,
            1 - probabilities
        )

        confident_count += np.sum(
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

np.save(
    output_dir / "individual_ids.npy",
    individual_ids
)

np.save(
    output_dir / "gene_uncertainty.npy",
    uncertainty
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