import gzip
import glob
import time
import numpy as np
import pandas as pd


GWAS_PATH = "gwas_results.csv"
TRAIN_IDS_PATH = "train_ids.npy"

GENO_PATTERN = "geno_data_*.txt.gz"

OUTPUT_SNPS = "ld_clumped_snps_150.csv"
OUTPUT_MEMBERS = "ld_clump_members_150.csv"

NUM_SNPS = 41594
SNP_INDEX_BASE = 1

TARGET_SNPS = 150
MAX_CANDIDATES = 10000

WINDOW_BP = 50_000
LD_SAMPLE_SIZE = 5000
MIN_PAIR_SAMPLES = 100

INITIAL_LD_THRESHOLD = 0.50
MAX_LD_THRESHOLD = 0.99
LD_THRESHOLD_STEP = 0.01

SEED = 42


start_time = time.time()

print("\n========== LOADING GWAS RESULTS ==========")

gwas = pd.read_csv(GWAS_PATH)

required_columns = [
    "SNP",
    "Chromosome",
    "Position (bp)",
    "R_squared"
]

for col in required_columns:
    if col not in gwas.columns:
        raise ValueError(f"Missing GWAS column: {col}")

gwas = (
    gwas
    .dropna(subset=required_columns)
    .sort_values("R_squared", ascending=False)
    .drop_duplicates(subset="SNP")
    .head(MAX_CANDIDATES)
    .reset_index(drop=True)
)

snp_names = gwas["SNP"].astype(str).to_numpy()
chromosomes = gwas["Chromosome"].astype(int).to_numpy()
positions = gwas["Position (bp)"].astype(int).to_numpy()
gwas_r2 = gwas["R_squared"].to_numpy()

num_candidates = len(gwas)

snp_indices = np.array([
    int(snp.lower().replace("snp", "")) - SNP_INDEX_BASE
    for snp in snp_names
], dtype=np.int64)

if np.any(snp_indices < 0) or np.any(snp_indices >= NUM_SNPS):
    raise ValueError("SNP indices are outside genotype bounds.")

print(f"Candidate SNPs: {num_candidates:,}")
print(f"Target SNPs: {TARGET_SNPS}")

print("\nTop GWAS SNPs:")
print(gwas.head(10))


print("\n========== LOADING TRAINING IDS ==========")

train_ids = np.load(
    TRAIN_IDS_PATH,
    allow_pickle=True
)

train_ids = np.unique(
    train_ids.astype(str).reshape(-1)
)

rng = np.random.default_rng(SEED)

sample_size = min(
    LD_SAMPLE_SIZE,
    len(train_ids)
)

sampled_ids = rng.choice(
    train_ids,
    size=sample_size,
    replace=False
)

sampled_ids = set(sampled_ids)

print(f"Training individuals: {len(train_ids):,}")
print(f"Individuals sampled for LD: {sample_size:,}")


print("\n========== LOADING GENOTYPES ==========")

geno_files = sorted(glob.glob(GENO_PATTERN))

if not geno_files:
    raise FileNotFoundError(
        f"No genotype files matching {GENO_PATTERN}"
    )

genotype_rows = []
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

            if strain_id not in sampled_ids:
                continue

            if strain_id in loaded_ids:
                continue

            if len(parts) != NUM_SNPS + 1:
                raise ValueError(
                    f"Unexpected genotype row length "
                    f"for {strain_id}: {len(parts)}"
                )

            selected_values = []

            for idx in snp_indices:

                value = parts[idx + 1]

                try:
                    value = float(value)
                except ValueError:
                    value = np.nan

                selected_values.append(value)

            genotype_rows.append(selected_values)
            loaded_ids.add(strain_id)

            file_count += 1

            if len(loaded_ids) % 500 == 0:
                print(
                    f"Loaded {len(loaded_ids):,} "
                    f"/ {sample_size:,}"
                )

            if len(loaded_ids) == sample_size:
                break

    print(f"Loaded from file: {file_count:,}")

    if len(loaded_ids) == sample_size:
        break

if len(genotype_rows) < MIN_PAIR_SAMPLES:
    raise RuntimeError(
        "Insufficient matching training individuals. "
        "Check the genotype file format and strain IDs."
    )

X = np.asarray(genotype_rows, dtype=np.float32)

X[(X < 0) | (X > 1)] = np.nan

print(f"\nGenotype matrix shape: {X.shape}")
print(f"Missing values: {np.isnan(X).sum():,}")

if len(loaded_ids) != sample_size:
    print(
        f"WARNING: Only matched {len(loaded_ids):,} "
        f"of {sample_size:,} sampled individuals."
    )


print("\n========== FILTERING SNPs ==========")

valid_counts = np.isfinite(X).sum(axis=0)

with np.errstate(invalid="ignore"):
    snp_std = np.nanstd(X, axis=0)

valid_snps = (
    (valid_counts >= MIN_PAIR_SAMPLES)
    & np.isfinite(snp_std)
    & (snp_std > 1e-8)
)

X = X[:, valid_snps]

gwas = (
    gwas.loc[valid_snps]
    .reset_index(drop=True)
)

snp_names = snp_names[valid_snps]
chromosomes = chromosomes[valid_snps]
positions = positions[valid_snps]
gwas_r2 = gwas_r2[valid_snps]

num_candidates = len(gwas)

print(f"Usable candidate SNPs: {num_candidates:,}")

if num_candidates < TARGET_SNPS:
    raise RuntimeError(
        "Fewer usable SNPs than the requested target."
    )


print("\n========== PREPARING LD CALCULATIONS ==========")

X = np.ascontiguousarray(X.T)

has_missing = np.isnan(X).any()

if not has_missing:

    X_centered = X - X.mean(
        axis=1,
        keepdims=True
    )

    norms = np.linalg.norm(
        X_centered,
        axis=1,
        keepdims=True
    )

    X_normalized = X_centered / np.maximum(
        norms,
        1e-12
    )

    del X_centered

else:

    X_normalized = None


print("\n========== IDENTIFYING LD NEIGHBORS ==========")

neighbors = []

for i in range(num_candidates):

    same_chromosome = (
        chromosomes == chromosomes[i]
    )

    within_window = (
        np.abs(positions - positions[i])
        <= WINDOW_BP
    )

    lower_rank = (
        np.arange(num_candidates) > i
    )

    nearby = np.flatnonzero(
        same_chromosome
        & within_window
        & lower_rank
    )

    neighbors.append(nearby)

print(
    f"Candidate LD pairs: "
    f"{sum(len(n) for n in neighbors):,}"
)


def calculate_ld(lead_idx, candidate_indices):

    if len(candidate_indices) == 0:
        return np.empty(0, dtype=np.float32)

    if X_normalized is not None:

        correlations = (
            X_normalized[candidate_indices]
            @ X_normalized[lead_idx]
        )

        return np.clip(
            correlations ** 2,
            0.0,
            1.0
        )

    lead = X[lead_idx]

    results = np.full(
        len(candidate_indices),
        np.nan,
        dtype=np.float32
    )

    for j, candidate_idx in enumerate(candidate_indices):

        candidate = X[candidate_idx]

        valid = (
            np.isfinite(lead)
            & np.isfinite(candidate)
        )

        if valid.sum() < MIN_PAIR_SAMPLES:
            continue

        a = lead[valid]
        b = candidate[valid]

        a = a - a.mean()
        b = b - b.mean()

        denominator = (
            np.linalg.norm(a)
            * np.linalg.norm(b)
        )

        if denominator <= 1e-12:
            continue

        correlation = np.dot(a, b) / denominator

        results[j] = np.clip(
            correlation ** 2,
            0.0,
            1.0
        )

    return results


ld_cache = {}


def get_ld(lead_idx):

    if lead_idx not in ld_cache:

        ld_cache[lead_idx] = calculate_ld(
            lead_idx,
            neighbors[lead_idx]
        )

    return ld_cache[lead_idx]


def run_ld_clumping(threshold, max_leads=None):

    removed = np.zeros(
        num_candidates,
        dtype=bool
    )

    lead_indices = []
    clump_members = {}

    for i in range(num_candidates):

        if removed[i]:
            continue

        lead_indices.append(i)

        nearby = neighbors[i]

        ld_values = get_ld(i)

        correlated = (
            np.isfinite(ld_values)
            & (ld_values >= threshold)
            & (~removed[nearby])
        )

        members = nearby[correlated]

        member_ld = ld_values[correlated]

        removed[members] = True

        clump_members[i] = list(
            zip(
                members.tolist(),
                member_ld.tolist()
            )
        )

        if max_leads is not None:
            if len(lead_indices) >= max_leads:
                break

    return lead_indices, clump_members


print("\n========== SEARCHING LD THRESHOLD ==========")

thresholds = np.arange(
    INITIAL_LD_THRESHOLD,
    MAX_LD_THRESHOLD + 1e-8,
    LD_THRESHOLD_STEP
)

best_threshold = None
best_leads = None
best_members = None

for threshold in thresholds:

    threshold = round(float(threshold), 4)

    leads, members = run_ld_clumping(
        threshold,
        max_leads=TARGET_SNPS
    )

    print(
        f"LD threshold: {threshold:.2f} | "
        f"Retained: {len(leads)}"
    )

    if len(leads) >= TARGET_SNPS:

        best_threshold = threshold
        best_leads = leads
        best_members = members

        break

if best_threshold is None:

    raise RuntimeError(
        f"Could not retain {TARGET_SNPS} SNPs "
        f"with LD threshold up to "
        f"{MAX_LD_THRESHOLD}. "
        "Consider reducing WINDOW_BP or "
        "increasing MAX_CANDIDATES."
    )

print(f"\nSelected LD threshold: {best_threshold:.2f}")


print("\n========== BUILDING OUTPUT ==========")

output_rows = []
member_rows = []

for rank, lead_idx in enumerate(
    best_leads,
    start=1
):

    lead_row = gwas.iloc[lead_idx].to_dict()

    members = best_members[lead_idx]

    lead_row["LD_Rank"] = rank

    lead_row["Clump_Size"] = len(members) + 1

    lead_row["LD_Threshold"] = best_threshold

    output_rows.append(lead_row)

    member_rows.append({
        "LD_Rank": rank,
        "Lead_SNP": snp_names[lead_idx],
        "Member_SNP": snp_names[lead_idx],
        "Chromosome": chromosomes[lead_idx],
        "Position (bp)": positions[lead_idx],
        "R_squared": gwas_r2[lead_idx],
        "LD_R_squared": 1.0,
        "Is_Lead": True
    })

    for member_idx, ld_r2 in members:

        member_rows.append({
            "LD_Rank": rank,
            "Lead_SNP": snp_names[lead_idx],
            "Member_SNP": snp_names[member_idx],
            "Chromosome": chromosomes[member_idx],
            "Position (bp)": positions[member_idx],
            "R_squared": gwas_r2[member_idx],
            "LD_R_squared": ld_r2,
            "Is_Lead": False
        })

clumped_df = pd.DataFrame(output_rows)

members_df = pd.DataFrame(member_rows)


clumped_df.to_csv(
    OUTPUT_SNPS,
    index=False
)

members_df.to_csv(
    OUTPUT_MEMBERS,
    index=False
)


elapsed = time.time() - start_time

reduction = (
    1 - len(clumped_df) / num_candidates
) * 100

print("\n========== LD CLUMPING COMPLETE ==========")

print(f"Candidate SNPs: {num_candidates:,}")
print(f"Retained SNPs: {len(clumped_df):,}")
print(f"Feature reduction: {reduction:.2f}%")
print(f"Selected LD threshold: {best_threshold:.2f}")
print(f"LD window: {WINDOW_BP:,} bp")
print(f"LD sample size: {len(loaded_ids):,}")
print(f"Mean clump size: {clumped_df['Clump_Size'].mean():.2f}")
print(f"Largest clump: {clumped_df['Clump_Size'].max()}")
print(f"Elapsed time: {elapsed:.2f} seconds")

print("\nSNP distribution by chromosome:")

print(
    clumped_df["Chromosome"]
    .value_counts()
    .sort_index()
)

print("\nTop 20 retained SNPs:")

print(
    clumped_df[[
        "LD_Rank",
        "SNP",
        "Chromosome",
        "Position (bp)",
        "R_squared",
        "Clump_Size"
    ]].head(20).to_string(index=False)
)

print("\nSaved files:")
print(OUTPUT_SNPS)
print(OUTPUT_MEMBERS)