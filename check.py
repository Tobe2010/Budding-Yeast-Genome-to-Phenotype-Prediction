import numpy as np
import pandas as pd
import pysam

fasta = pysam.FastaFile("yeast.fa")

snps = pd.read_csv("gene_window_snps.csv")
genes = pd.read_csv("ld_ranked_genes.csv")

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

MAX_OFFSET = 100

offsets = np.arange(
    -MAX_OFFSET,
    MAX_OFFSET + 1
)

chromosome_sequences = {}

for chrom_num, accession in chromosome_map.items():

    chromosome_sequences[chrom_num] = np.frombuffer(
        fasta.fetch(accession).upper().encode("ascii"),
        dtype=np.uint8
    )

results = []

for g, gene in genes.iterrows():

    window = snps[
        snps["Gene_Index"] == g
    ]

    chrom = int(gene["Chromosome"])

    sequence = chromosome_sequences[chrom]

    positions = window[
        "Position (bp)"
    ].to_numpy(dtype=int) - 1

    by = np.array([
        ord(base)
        for base in window["BY allele"]
    ])

    rm = np.array([
        ord(base)
        for base in window["RM allele"]
    ])

    scores = []
    by_scores = []

    for offset in offsets:

        shifted = positions + offset

        valid = (
            (shifted >= 0) &
            (shifted < len(sequence))
        )

        reference = sequence[shifted[valid]]

        either_match = (
            (reference == by[valid]) |
            (reference == rm[valid])
        )

        scores.append(
            either_match.sum() / len(positions)
        )

        by_scores.append(
            (reference == by[valid]).sum()
            / len(positions)
        )

    best = np.argmax(by_scores)

    results.append({
        "Gene": gene["Gene_Name"],
        "Chromosome": chrom,
        "SNP_Count": len(positions),
        "Best_Offset": offsets[best],
        "BY_Match": 100 * by_scores[best],
        "Either_Match": 100 * scores[best]
    })

results = pd.DataFrame(results)

print(
    results.round(2).to_string(index=False)
)

results.to_csv(
    "coordinate_offset_analysis.csv",
    index=False
)

fasta.close()