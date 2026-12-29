import pandas as pd
import pysam

snps = pd.read_csv("SNP_list.txt", sep="\t")

snps.columns = snps.columns.str.strip()

bases = {"A", "C", "G", "T"}

snps = snps[
    snps["BY allele"].isin(bases) &
    snps["RM allele"].isin(bases)
].copy()

fasta = pysam.FastaFile("sacCer2.fa")

roman = [
    "I", "II", "III", "IV",
    "V", "VI", "VII", "VIII",
    "IX", "X", "XI", "XII",
    "XIII", "XIV", "XV", "XVI"
]

chromosome_map = {
    i + 1: "chr" + name
    for i, name in enumerate(roman)
}

print("FASTA chromosomes:", fasta.references)

results = []

for _, snp in snps.iterrows():

    chromosome = int(snp["Chromosome"])

    chrom = chromosome_map[chromosome]

    position = int(snp["Position (bp)"])

    by = snp["BY allele"]
    rm = snp["RM allele"]

    for offset in [0, 1]:

        start = position - 1 + offset

        if 0 <= start < fasta.get_reference_length(chrom):

            base = fasta.fetch(
                chrom,
                start,
                start + 1
            ).upper()

        else:
            base = ""

        results.append({
            "Chromosome": chromosome,
            "Offset": offset,
            "BY_Match": int(base == by),
            "Either_Match": int(base in {by, rm})
        })

results = pd.DataFrame(results)

print("\nOverall percentages:")

print(
    (
        results.groupby("Offset")[
            ["BY_Match", "Either_Match"]
        ].mean() * 100
    ).round(4)
)

print("\nChromosome percentages:")

print(
    (
        results.groupby(
            ["Chromosome", "Offset"]
        )[["BY_Match", "Either_Match"]]
        .mean() * 100
    ).round(4)
)

fasta.close()