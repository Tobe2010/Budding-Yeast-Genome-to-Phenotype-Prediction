import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import gzip

# Configuration

DATA = Path(".")
PHENO = Path("phenoData")

CHUNK_SIZE = 128
TRAIN_FRACTION = 0.8
VAL_FRACTION = 0.1

# Load SNP information

# Load SNP information

snps = pd.read_csv(
    PHENO / "SNP_list.txt",
    sep="\t"
)

# Remove chromosome END markers
snps = snps[snps["SNP"] != "END"].copy()

# Reset DataFrame row indices
snps = snps.reset_index(drop=True)

# Preserve original metadata index
snps = snps.rename(columns={"Index": "Original_Index"})

NUM_SNPS = len(snps)

# Create indices corresponding to genotype columns
snps["Index"] = np.arange(NUM_SNPS)

# Verify SNP ordering
assert np.array_equal(
    snps["SNP"].str.extract(r"^snp(\d+)$")[0].astype(int).to_numpy(),
    np.arange(1, NUM_SNPS + 1)
)

assert NUM_SNPS == 41594

print("Number of SNPs:", NUM_SNPS)

# Load phenotype data

# Load phenotype data

phenotype = pd.read_csv(
    PHENO / "pheno_data_30C.txt.gz",
    sep="\t",
    skiprows=1,
    skipfooter=1,
    engine="python",
    names=["Number", "Fitness", "Std_Error"]
)

phenotype = phenotype[
    np.isfinite(phenotype["Fitness"])
]

print("Valid phenotypes:", len(phenotype))

# Split dataset

ids = phenotype["Number"].to_numpy().copy()

rng = np.random.default_rng(42)
rng.shuffle(ids)

train_end = int(TRAIN_FRACTION * len(ids))
val_end = int(
    (TRAIN_FRACTION + VAL_FRACTION) * len(ids)
)

train_ids = ids[:train_end]
val_ids = ids[train_end:val_end]
test_ids = ids[val_end:]

np.save("train_ids.npy", train_ids)
np.save("val_ids.npy", val_ids)
np.save("test_ids.npy", test_ids)

train_ids = set(train_ids)

fitness = dict(zip(
    phenotype["Number"],
    phenotype["Fitness"]
))

# Initialize sufficient statistics

sx = np.zeros(NUM_SNPS)
sy = np.zeros(NUM_SNPS)
sxx = np.zeros(NUM_SNPS)
syy = np.zeros(NUM_SNPS)
sxy = np.zeros(NUM_SNPS)
n = np.zeros(NUM_SNPS)

# Process genotype batch

def process_batch(rows, labels):

    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels)[:, None]

    valid = np.isfinite(X)
    X = np.where(valid, X, 0)

    sx[:] += X.sum(axis=0)
    sy[:] += (valid * y).sum(axis=0)

    sxx[:] += (X ** 2).sum(axis=0)
    syy[:] += (valid * y ** 2).sum(axis=0)

    sxy[:] += (X * y).sum(axis=0)

    n[:] += valid.sum(axis=0)

# Locate genotype files

files = sorted(DATA.glob("geno_data_*.txt.gz"))

if not files:
    raise FileNotFoundError(
        "No genotype files found"
    )

processed = 0
seen = set()

# Read genotype files

for path in files:

    print("\nProcessing:", path.name)

    rows = []
    labels = []

    with gzip.open(path, "rt") as f:

        for line in f:

            strain_id, values = line.split(maxsplit=1)
            strain_id = int(strain_id)

            if strain_id not in train_ids:
                continue

            if strain_id in seen:
                raise ValueError(
                    f"Duplicate strain: {strain_id}"
                )

            genotype = np.fromstring(
                values,
                sep=" ",
                dtype=np.float32
            )

            if len(genotype) != NUM_SNPS:
                raise ValueError(
                    f"Strain {strain_id}: "
                    f"Expected {NUM_SNPS} SNPs, "
                    f"found {len(genotype)}"
                )

            rows.append(genotype)
            labels.append(fitness[strain_id])

            seen.add(strain_id)
            processed += 1

            if len(rows) == CHUNK_SIZE:

                process_batch(rows, labels)

                rows = []
                labels = []

            if processed % 1000 == 0:
                print("Processed strains:", processed)

        if rows:
            process_batch(rows, labels)

print("Total matched strains:", processed)
print("Unmatched training IDs:", len(train_ids - seen))

if processed < 3:
    raise ValueError("Insufficient matched strains")

# Calculate regression statistics

cov = n * sxy - sx * sy

var_x = n * sxx - sx ** 2
var_y = n * syy - sy ** 2

valid_snps = (
    (n > 2) &
    (var_x > 0) &
    (var_y > 0)
)

with np.errstate(divide="ignore", invalid="ignore"):

    r = cov / np.sqrt(var_x * var_y)
    r = np.clip(r, -1, 1)

    beta = cov / var_x
    r_squared = r ** 2

    t = r * np.sqrt(
        (n - 2) / (1 - r_squared)
    )

    p = 2 * stats.t.sf(
        np.abs(t),
        df=n - 2
    )

beta[~valid_snps] = np.nan
r_squared[~valid_snps] = np.nan
p[~valid_snps] = np.nan

# Attach SNP metadata

results = snps.copy()

results["Beta"] = beta
results["R_squared"] = r_squared
results["P_value"] = p
results["Sample_count"] = n

# Multiple testing correction

threshold = 0.05 / NUM_SNPS

results["Significant"] = (
    results["P_value"] < threshold
)

results["Neg_log10_p"] = -np.log10(
    results["P_value"].clip(
        lower=np.finfo(float).tiny
    )
)

# Sort and save

results = results.sort_values(
    ["P_value", "R_squared"],
    ascending=[True, False]
)

results.to_csv("gwas_results.csv", index=False)

print("\nSignificance threshold:", threshold)

print(
    "Significant SNPs:",
    results["Significant"].sum()
)

print("\nTop 20 SNPs:")
print(results.head(20).to_string(index=False))