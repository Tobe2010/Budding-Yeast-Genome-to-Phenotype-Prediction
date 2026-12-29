import numpy as np
import pandas as pd
import pysam

CHROMOSOME = 2
START = 450000
END = 500000

LEFT_OFFSET = -1
RIGHT_OFFSET = 4489

fasta = pysam.FastaFile("yeast.fa")

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

region = snps[
    (snps["Chromosome"] == CHROMOSOME) &
    (snps["Position (bp)"] >= START) &
    (snps["Position (bp)"] <= END) &
    (snps["BY allele"].isin(["A", "C", "G", "T"])) &
    (snps["RM allele"].isin(["A", "C", "G", "T"]))
].copy()

region = region.sort_values(
    "Position (bp)"
).reset_index(drop=True)

chrom = fasta.references[CHROMOSOME - 1]

positions = region[
    "Position (bp)"
].to_numpy(dtype=int)

by = region["BY allele"].to_numpy()

left_bases = np.array([
    fasta.fetch(
        chrom,
        p - 1 + LEFT_OFFSET,
        p + LEFT_OFFSET
    ).upper()
    for p in positions
])

right_bases = np.array([
    fasta.fetch(
        chrom,
        p - 1 + RIGHT_OFFSET,
        p + RIGHT_OFFSET
    ).upper()
    for p in positions
])

left_matches = left_bases == by
right_matches = right_bases == by

left_prefix = np.concatenate([
    [0],
    np.cumsum(left_matches)
])

right_suffix = np.concatenate([
    np.cumsum(right_matches[::-1])[::-1],
    [0]
])

scores = left_prefix + right_suffix

best_splits = np.where(
    scores == scores.max()
)[0]

first_split = best_splits.min()
last_split = best_splits.max()

print("SNPs examined:", len(region))

print(
    "Best match rate:",
    f"{100 * scores.max() / len(region):.2f}%"
)

print("Equally optimal transitions:", len(best_splits))

if first_split > 0:
    print(
        "Last confidently upstream SNP:",
        positions[first_split - 1]
    )

if last_split < len(region):
    print(
        "First confidently downstream SNP:",
        positions[last_split]
    )

region["Assigned_Offset"] = np.nan

region.loc[
    region.index < first_split,
    "Assigned_Offset"
] = LEFT_OFFSET

region.loc[
    region.index >= last_split,
    "Assigned_Offset"
] = RIGHT_OFFSET

region["Corrected_Position"] = (
    region["Position (bp)"]
    + region["Assigned_Offset"]
)

region["Left_Reference"] = left_bases
region["Right_Reference"] = right_bases

print("\nLYS2-associated SNP:")

print(
    region[
        region["SNP"] == "snp3016"
    ].to_string(index=False)
)

region.to_csv(
    "chromosome_2_breakpoint.csv",
    index=False
)

fasta.close()