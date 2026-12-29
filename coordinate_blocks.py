import numpy as np
import pandas as pd
import pysam

BLOCK_SIZE = 100
MAX_OFFSET = 20000
CHROMOSOME = 2
MIN_POSITION = 450000

fasta = pysam.FastaFile("yeast.fa")

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

bases = {"A", "C", "G", "T"}

snps = snps[
    snps["BY allele"].isin(bases) &
    snps["RM allele"].isin(bases)
].copy()

snps["Chromosome"] = snps["Chromosome"].astype(int)

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

offsets = np.arange(
    -MAX_OFFSET,
    MAX_OFFSET + 1
)

chrom = chromosome_map[CHROMOSOME]

sequence = np.frombuffer(
    fasta.fetch(chrom).upper().encode("ascii"),
    dtype=np.uint8
)

chrom_snps = snps[
    (snps["Chromosome"] == CHROMOSOME) &
    (snps["Position (bp)"] >= MIN_POSITION)
].sort_values("Position (bp)")

results = []

print("Chromosome:", CHROMOSOME)
print("SNPs:", len(chrom_snps))
print("Maximum offset:", MAX_OFFSET)

for start in range(
    0,
    len(chrom_snps),
    BLOCK_SIZE
):

    block = chrom_snps.iloc[
        start:start + BLOCK_SIZE
    ]

    if len(block) < 20:
        continue

    positions = block[
        "Position (bp)"
    ].to_numpy(dtype=int) - 1

    by = np.array([
        ord(base)
        for base in block["BY allele"]
    ])

    shifted = positions[:, None] + offsets[None, :]

    valid = (
        (shifted >= 0) &
        (shifted < len(sequence))
    )

    safe_positions = np.clip(
        shifted,
        0,
        len(sequence) - 1
    )

    reference = sequence[safe_positions]

    matches = (
        (reference == by[:, None]) &
        valid
    )

    training_scores = matches[::2].mean(axis=0)

    validation_scores = matches[1::2].mean(axis=0)

    best = np.argmax(training_scores)

    result = {
        "Chromosome": CHROMOSOME,
        "Start": positions.min() + 1,
        "End": positions.max() + 1,
        "SNP_Count": len(block),
        "Best_Offset": offsets[best],
        "Training_Match": 100 * training_scores[best],
        "Validation_Match": 100 * validation_scores[best],
        "Tied_Offsets": int(
            (
                training_scores == training_scores[best]
            ).sum()
        )
    }

    results.append(result)

    print(
        f"Region: {result['Start']}-{result['End']} | "
        f"Offset: {result['Best_Offset']} | "
        f"Training: {result['Training_Match']:.2f}% | "
        f"Validation: {result['Validation_Match']:.2f}% | "
        f"Ties: {result['Tied_Offsets']}"
    )

results = pd.DataFrame(results)

results.to_csv(
    "chromosome_2_offsets.csv",
    index=False
)

print("\nFinal results:")
print(results.round(2).to_string(index=False))

fasta.close()