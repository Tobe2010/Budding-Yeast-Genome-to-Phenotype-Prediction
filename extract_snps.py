import gzip
import glob
import time
import numpy as np
import pandas as pd


SNP_PATH = "ld_clumped_snps_150.csv"
GENO_PATTERN = "geno_data_*.txt.gz"

OUTPUT_FEATURES = "snp_features_150.npy"
OUTPUT_IDS = "snp_individual_ids.npy"
OUTPUT_ORDER = "snp_feature_order_150.csv"

NUM_SNPS = 41594
SNP_INDEX_BASE = 1
TARGET_SNPS = 150


start_time = time.time()

print("\n========== LOADING SELECTED SNPs ==========")

snps = pd.read_csv(SNP_PATH)

snps = (
    snps
    .sort_values("LD_Rank")
    .reset_index(drop=True)
)

if len(snps) != TARGET_SNPS:
    raise ValueError(
        f"Expected {TARGET_SNPS} SNPs, found {len(snps)}"
    )

if snps["SNP"].duplicated().any():
    raise ValueError("Duplicate SNPs detected.")

snp_names = snps["SNP"].astype(str).to_numpy()

snp_indices = np.array([
    int(snp.lower().replace("snp", "")) - SNP_INDEX_BASE
    for snp in snp_names
], dtype=np.int64)

if np.any(snp_indices < 0) or np.any(snp_indices >= NUM_SNPS):
    raise ValueError("SNP indices outside genotype bounds.")

print(f"Selected SNPs: {len(snp_indices)}")

print("\nTop 10 selected SNPs:")
print(snps.head(10).to_string(index=False))


print("\n========== EXTRACTING SNP DOSAGES ==========")

geno_files = sorted(glob.glob(GENO_PATTERN))

if not geno_files:
    raise FileNotFoundError(
        f"No files matching {GENO_PATTERN}"
    )

genotype_rows = []
individual_ids = []
loaded_ids = set()

for file_path in geno_files:

    print(f"\nReading {file_path}")

    file_count = 0

    with gzip.open(file_path, "rt") as f:

        for line in f:

            parts = line.strip().split()

            if not parts:
                continue

            strain_id = parts[0]

            if strain_id in loaded_ids:
                continue

            if len(parts) != NUM_SNPS + 1:
                raise ValueError(
                    f"Unexpected row length for "
                    f"{strain_id}: {len(parts)}"
                )

            values = np.empty(
                TARGET_SNPS,
                dtype=np.float32
            )

            for j, idx in enumerate(snp_indices):

                try:
                    value = float(parts[idx + 1])
                except ValueError:
                    value = np.nan

                if not np.isfinite(value) or not 0 <= value <= 1:
                    value = np.nan

                values[j] = value

            genotype_rows.append(values)
            individual_ids.append(strain_id)
            loaded_ids.add(strain_id)

            file_count += 1

            if len(individual_ids) % 5000 == 0:

                print(
                    f"Extracted "
                    f"{len(individual_ids):,} individuals"
                )

    print(f"Extracted from file: {file_count:,}")

if not genotype_rows:
    raise RuntimeError("No genotype rows extracted.")


print("\n========== BUILDING SNP MATRIX ==========")

X = np.stack(genotype_rows).astype(np.float32)

ids = np.asarray(
    individual_ids,
    dtype=str
)

del genotype_rows
del individual_ids
del loaded_ids

if X.shape != (len(ids), TARGET_SNPS):
    raise RuntimeError("Unexpected SNP matrix shape.")

if len(np.unique(ids)) != len(ids):
    raise RuntimeError("Duplicate individual IDs detected.")

print(f"SNP matrix shape: {X.shape}")
print(f"Individual IDs shape: {ids.shape}")
print(f"Data type: {X.dtype}")


print("\n========== CHECKING SNP FEATURES ==========")

missing_counts = np.isnan(X).sum(axis=0)

missing_total = int(missing_counts.sum())

missing_percentage = (
    missing_total / X.size
) * 100

print(f"Missing dosages: {missing_total:,}")
print(f"Missing percentage: {missing_percentage:.6f}%")

valid_counts = np.isfinite(X).sum(axis=0)

if np.any(valid_counts == 0):

    invalid_snps = snp_names[valid_counts == 0]

    raise ValueError(
        f"SNPs with no valid dosages: {invalid_snps}"
    )

snp_means = np.nanmean(X, axis=0)
snp_stds = np.nanstd(X, axis=0)

constant_snps = np.sum(snp_stds < 1e-8)

print(f"Constant SNPs: {constant_snps}")
print(f"Minimum dosage: {np.nanmin(X):.6f}")
print(f"Maximum dosage: {np.nanmax(X):.6f}")
print(f"Mean SNP standard deviation: {snp_stds.mean():.6f}")

if constant_snps > 0:

    print("\nWARNING: Constant SNPs detected:")

    print(snp_names[snp_stds < 1e-8])


print("\n========== SAVING SNP FEATURES ==========")

np.save(
    OUTPUT_FEATURES,
    X
)

np.save(
    OUTPUT_IDS,
    ids
)

feature_order = snps.copy()

feature_order.insert(
    0,
    "Feature_Index",
    np.arange(TARGET_SNPS)
)

feature_order["Genotype_Index"] = snp_indices
feature_order["Missing_Count"] = missing_counts
feature_order["Mean_Dosage"] = snp_means
feature_order["Std_Dosage"] = snp_stds

feature_order.to_csv(
    OUTPUT_ORDER,
    index=False
)


elapsed = time.time() - start_time

print("\n========== EXTRACTION COMPLETE ==========")

print(f"Individuals: {len(ids):,}")
print(f"SNPs per individual: {X.shape[1]}")
print(f"Total dosages: {X.size:,}")
print(f"Matrix size: {X.nbytes / 1024**2:.2f} MB")
print(f"Elapsed time: {elapsed:.2f} seconds")

print("\nFirst 5 individual IDs:")
print(ids[:5])

print("\nFirst 5 individuals, first 10 SNPs:")
print(X[:5, :10])

print("\nSaved files:")
print(OUTPUT_FEATURES)
print(OUTPUT_IDS)
print(OUTPUT_ORDER)