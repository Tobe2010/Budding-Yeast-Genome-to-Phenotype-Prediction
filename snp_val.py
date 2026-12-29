import pandas as pd
import pysam

fasta = pysam.FastaFile("yeast.fa")

snps = pd.read_csv("gene_window_snps.csv")

snps = snps.drop_duplicates("Index").copy()

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

complement = {
    "A": "T",
    "T": "A",
    "C": "G",
    "G": "C"
}

results = []

for _, snp in snps.iterrows():

    chrom_num = int(snp["Chromosome"])
    chrom = chromosome_map[chrom_num]

    position = int(snp["Position (bp)"])

    by = snp["BY allele"]
    rm = snp["RM allele"]

    row = {
        "SNP": snp["SNP"],
        "Chromosome": chrom_num,
        "Position": position,
        "BY": by,
        "RM": rm
    }

    for offset in [-2, -1, 0, 1, 2]:

        start = position - 1 + offset

        if start < 0:
            base = ""
        else:
            base = fasta.fetch(
                chrom,
                start,
                start + 1
            ).upper()

        row[f"Offset_{offset}"] = int(
            base in {by, rm}
        )

        if offset == 0:

            row["Reference"] = base

            row["BY_Match"] = int(base == by)

            row["Complement_Match"] = int(
                base in {
                    complement[by],
                    complement[rm]
                }
            )

    results.append(row)

results = pd.DataFrame(results)

columns = [
    "Offset_-2",
    "Offset_-1",
    "Offset_0",
    "Offset_1",
    "Offset_2",
    "BY_Match",
    "Complement_Match"
]

print("\nOverall match percentages:")

print(
    (results[columns].mean() * 100).round(2)
)

print("\nMatch percentages by chromosome:")

print(
    (
        results.groupby("Chromosome")[columns]
        .mean() * 100
    ).round(2).to_string()
)

mismatches = results[
    results["Offset_0"] == 0
]

print("\nTotal mismatches:", len(mismatches))

print(
    mismatches[
        [
            "SNP",
            "Chromosome",
            "Position",
            "BY",
            "RM",
            "Reference"
        ]
    ].head(20).to_string(index=False)
)

results.to_csv("snp_validation.csv", index=False)

fasta.close()