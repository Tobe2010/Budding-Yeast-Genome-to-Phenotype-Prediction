
import numpy as np
import pandas as pd
import gzip
from pathlib import Path

# ==========================================
# 1. Configuration
# ==========================================

DATA = Path(".")

GWAS_FILE = "gwas_results.csv"
TRAIN_IDS_FILE = "train_ids.npy"

NUM_SNPS = 41594

LD_THRESHOLD = 0.5
WINDOW_BP = 50_000

MAX_CANDIDATES = 10000
LD_SAMPLE_SIZE = 5000

RANDOM_SEED = 42
CORRELATION_BATCH_SIZE = 128

MIN_PAIR_SAMPLES = 100

# ==========================================
# 2. Load GWAS results
# ==========================================

gwas = pd.read_csv(GWAS_FILE)

gwas = gwas.dropna(
    subset=["R_squared", "Chromosome", "Position (bp)"]
).copy()

gwas = gwas.sort_values(
    "R_squared",
    ascending=False
).reset_index(drop=True)

candidates = gwas.head(MAX_CANDIDATES).copy()

candidates = candidates.reset_index(drop=True)

# Convert snp1, snp2, ... to genotype array indices
candidates["Genotype_Index"] = (
    candidates["SNP"]
    .str.extract(r"^snp(\d+)$")[0]
    .astype(int) - 1
)

candidate_indices = candidates[
    "Genotype_Index"
].to_numpy()

if np.any(candidate_indices < 0) or np.any(
    candidate_indices >= NUM_SNPS
):
    raise ValueError("Invalid SNP indices.")

num_candidates = len(candidates)

print("Total GWAS SNPs:", len(gwas))
print("Candidate SNPs:", num_candidates)

# ==========================================
# 3. Select training strains for LD estimation
# ==========================================

train_ids = np.unique(
    np.load(TRAIN_IDS_FILE)
)

rng = np.random.default_rng(RANDOM_SEED)

sample_size = min(
    LD_SAMPLE_SIZE,
    len(train_ids)
)

sample_ids = rng.choice(
    train_ids,
    size=sample_size,
    replace=False
)

sample_ids = set(sample_ids.tolist())

print("\nTraining strains:", len(train_ids))
print("Selected LD strains:", len(sample_ids))

# ==========================================
# 4. Load candidate SNP genotypes
# ==========================================

# Shape:
# (number of strains, number of candidate SNPs)

X = np.empty(
    (sample_size, num_candidates),
    dtype=np.float32
)

files = sorted(DATA.glob("geno_data_*.txt.gz"))

if not files:
    raise FileNotFoundError(
        "No genotype files found."
    )

processed = 0
seen = set()

for path in files:

    print("\nReading:", path.name)

    with gzip.open(path, "rt") as f:

        for line in f:

            strain_id, values = line.split(
                maxsplit=1
            )

            strain_id = int(strain_id)

            if strain_id not in sample_ids:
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
                    f"Unexpected genotype length "
                    f"for strain {strain_id}"
                )

            # Only retain candidate SNPs
            X[processed] = genotype[
                candidate_indices
            ]

            seen.add(strain_id)
            processed += 1

            if processed % 500 == 0:
                print("Loaded strains:", processed)

            if processed == sample_size:
                break

    if processed == sample_size:
        break

X = X[:processed]

if processed < MIN_PAIR_SAMPLES:
    raise ValueError(
        "Insufficient matched training strains."
    )

print("\nLoaded genotype matrix:", X.shape)

print(
    "Genotype matrix memory:",
    round(X.nbytes / 1e6, 2),
    "MB"
)

print("Unmatched sample IDs:", sample_size - processed)

# ==========================================
# 5. Calculate LD between one lead SNP
#    and multiple candidate SNPs
# ==========================================

def calculate_ld(lead_index, other_indices):

    lead = X[:, lead_index].astype(np.float64)

    ld_values = np.full(
        len(other_indices),
        np.nan,
        dtype=np.float64
    )

    for start in range(
        0,
        len(other_indices),
        CORRELATION_BATCH_SIZE
    ):

        end = start + CORRELATION_BATCH_SIZE

        batch_indices = other_indices[start:end]

        others = X[:, batch_indices].astype(
            np.float64
        )

        # Use only strains with valid genotypes
        # for both SNPs in each comparison
        valid = (
            np.isfinite(lead[:, None])
            & np.isfinite(others)
        )

        n = valid.sum(axis=0)

        x = np.where(
            valid,
            lead[:, None],
            0.0
        )

        y = np.where(
            valid,
            others,
            0.0
        )

        sx = x.sum(axis=0)
        sy = y.sum(axis=0)

        sxx = (x ** 2).sum(axis=0)
        syy = (y ** 2).sum(axis=0)
        sxy = (x * y).sum(axis=0)

        covariance = n * sxy - sx * sy

        var_x = n * sxx - sx ** 2
        var_y = n * syy - sy ** 2

        valid_pairs = (
            (n >= MIN_PAIR_SAMPLES)
            & (var_x > 0)
            & (var_y > 0)
        )

        r_squared = np.full(
            len(batch_indices),
            np.nan
        )

        r_squared[valid_pairs] = (
            covariance[valid_pairs] ** 2
            /
            (
                var_x[valid_pairs]
                * var_y[valid_pairs]
            )
        )

        ld_values[start:end] = np.clip(
            r_squared, 0, 1
        )

    return ld_values

# ==========================================
# 6. Initialize LD clumping
# ==========================================

chromosomes = candidates[
    "Chromosome"
].to_numpy(dtype=int)

positions = candidates[
    "Position (bp)"
].to_numpy(dtype=int)

removed = np.zeros(
    num_candidates,
    dtype=bool
)

lead_indices = []

clump_records = []

clump_sizes = {}

# ==========================================
# 7. Perform LD clumping
# ==========================================

print("\nStarting LD clumping...")

for i in range(num_candidates):

    # Skip SNPs already removed by a stronger SNP
    if removed[i]:
        continue

    # Current SNP becomes a lead SNP
    lead_indices.append(i)

    lead_snp = candidates.iloc[i]["SNP"]

    chromosome = chromosomes[i]
    position = positions[i]

    # Find weaker SNPs that:
    # 1. Are on the same chromosome
    # 2. Are within the specified window
    # 3. Have not already been removed

    nearby_indices = np.flatnonzero(
        (chromosomes == chromosome)
        & (np.abs(positions - position) <= WINDOW_BP)
        & (~removed)
        & (np.arange(num_candidates) > i)
    )

    clump_sizes[i] = 1

    if len(nearby_indices) == 0:
        continue

    # Calculate genotype correlation squared
    ld_values = calculate_ld(
        i,
        nearby_indices
    )

    # Remove highly correlated SNPs
    redundant_mask = ld_values >= LD_THRESHOLD

    redundant_indices = nearby_indices[
        redundant_mask
    ]

    redundant_ld = ld_values[
        redundant_mask
    ]

    removed[redundant_indices] = True

    clump_sizes[i] += len(redundant_indices)

    for j, ld in zip(
        redundant_indices,
        redundant_ld
    ):

        clump_records.append({
            "Lead_SNP": lead_snp,
            "Removed_SNP": candidates.iloc[j]["SNP"],
            "Chromosome": chromosome,
            "Lead_Position": position,
            "Removed_Position": positions[j],
            "Distance_bp": abs(
                positions[j] - position
            ),
            "LD_R_squared": ld,
            "Lead_GWAS_R_squared":
                candidates.iloc[i]["R_squared"],
            "Removed_GWAS_R_squared":
                candidates.iloc[j]["R_squared"]
        })

    if len(lead_indices) % 100 == 0:

        print(
            "Lead SNPs:", len(lead_indices),
            "| Removed SNPs:", removed.sum()
        )

# ==========================================
# 8. Save retained SNPs
# ==========================================

clumped = candidates.iloc[
    lead_indices
].copy()

clumped["Clump_Size"] = [
    clump_sizes[i]
    for i in lead_indices
]

clumped = clumped.sort_values(
    "R_squared",
    ascending=False
).reset_index(drop=True)

clumped.insert(
    0,
    "LD_Rank",
    np.arange(1, len(clumped) + 1)
)

clumped.to_csv(
    "ld_clumped_snps.csv",
    index=False
)

# Save removed SNPs and their lead SNPs

clump_df = pd.DataFrame(clump_records)

clump_df.to_csv(
    "ld_clump_members.csv",
    index=False
)

# ==========================================
# 9. Print results
# ==========================================

print("\n========== LD CLUMPING RESULTS ==========")

print("Original candidates:", num_candidates)

print("Retained SNPs:", len(clumped))

print("Removed SNPs:", removed.sum())

print(
    "Reduction percentage:",
    round(
        100 * removed.sum() / num_candidates,
        2
    )
)

print("\nTop 30 retained SNPs:")

print(
    clumped[
        [
            "LD_Rank",
            "SNP",
            "Chromosome",
            "Position (bp)",
            "R_squared",
            "Clump_Size"
        ]
    ].head(30).to_string(index=False)
)

print("\nRetained SNPs per chromosome:")

print(
    clumped["Chromosome"]
    .value_counts()
    .sort_index()
)