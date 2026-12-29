import pandas as pd
import pysam

genes = pd.read_csv("ld_ranked_genes.csv")

offsets = pd.read_csv(
    "coordinate_offset_analysis.csv"
)

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

fasta = pysam.FastaFile("yeast.fa")

assert len(genes) == len(offsets)

assert (
    genes["Gene_Name"].tolist()
    == offsets["Gene"].tolist()
)

genes["Coordinate_Offset"] = offsets[
    "Best_Offset"
].to_numpy()

genes.loc[
    genes["Gene_Name"] == "ISC1",
    "Coordinate_Offset"
] = 1097

genes.loc[
    genes["Gene_Name"] == "LYS2",
    "Coordinate_Offset"
] = 4489

genes["Original_SNP_Position"] = genes[
    "SNP_Position"
]

genes["Corrected_SNP_Position"] = (
    genes["Original_SNP_Position"]
    + genes["Coordinate_Offset"]
)

snp_alleles = snps.set_index("SNP")

reference_matches = []

for _, gene in genes.iterrows():

    chrom = fasta.references[
        int(gene["Chromosome"]) - 1
    ]

    position = int(
        gene["Corrected_SNP_Position"]
    )

    reference = fasta.fetch(
        chrom,
        position - 1,
        position
    ).upper()

    snp = snp_alleles.loc[gene["SNP"]]

    match = reference in {
        snp["BY allele"],
        snp["RM allele"]
    }

    reference_matches.append(match)

genes["Reference_Match"] = reference_matches

genes["Corrected_Intragenic"] = (
    (
        genes["Corrected_SNP_Position"]
        >= genes["Gene_Start"]
    ) &
    (
        genes["Corrected_SNP_Position"]
        <= genes["Gene_End"]
    )
)

genes["Original_Intragenic"] = (
    genes["Mapping_Type"] == "Intragenic"
)

genes["Mapping_Status_Changed"] = (
    genes["Corrected_Intragenic"]
    != genes["Original_Intragenic"]
)

columns = [
    "Gene_Name",
    "SNP",
    "Original_SNP_Position",
    "Coordinate_Offset",
    "Corrected_SNP_Position",
    "Reference_Match",
    "Original_Intragenic",
    "Corrected_Intragenic"
]

print(genes[columns].to_string(index=False))

print("\nReference match rate:")

print(
    f"{100 * genes['Reference_Match'].mean():.2f}%"
)

print("\nChanged mapping statuses:")

print(
    genes[
        genes["Mapping_Status_Changed"]
    ][columns].to_string(index=False)
)

genes.to_csv(
    "corrected_gene_snp_candidates.csv",
    index=False
)

fasta.close()