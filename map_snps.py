import pandas as pd
import pysam

SEQ_LEN = 16384

genes = pd.read_csv("ld_ranked_genes.csv")
snps = pd.read_csv("SNP_list.txt", sep="\t")

snps.columns = snps.columns.str.strip()

fasta = pysam.FastaFile("yeast.fa")

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16], start=1
    )
}

bases = {"A", "C", "G", "T"}

snps = snps[
    snps["BY allele"].isin(bases) &
    snps["RM allele"].isin(bases)
].copy()

snps["Chromosome"] = snps["Chromosome"].astype(int)
snps["Position (bp)"] = snps["Position (bp)"].astype(int)

gene_windows = []
gene_snps = []

for gene_index, gene in genes.iterrows():

    chrom_num = int(gene["Chromosome"])
    chrom = chromosome_map[chrom_num]

    gene_start = int(gene["Gene_Start"]) - 1
    gene_end = int(gene["Gene_End"])

    center = (gene_start + gene_end) // 2

    chrom_length = fasta.get_reference_length(chrom)

    window_start = max(
        0,
        min(
            center - SEQ_LEN // 2,
            chrom_length - SEQ_LEN
        )
    )

    window_end = window_start + SEQ_LEN

    window_snps = snps[
        (snps["Chromosome"] == chrom_num) &
        (snps["Position (bp)"] > window_start) &
        (snps["Position (bp)"] <= window_end)
    ].copy()

    window_snps["Gene_Index"] = gene_index
    window_snps["Gene_ID"] = gene["Gene_ID"]

    window_snps["Relative_Position"] = (
        window_snps["Position (bp)"]
        - 1
        - window_start
    )

    gene_snps.append(window_snps)

    gene_windows.append({
        "Gene_Index": gene_index,
        "Gene_ID": gene["Gene_ID"],
        "Gene_Name": gene["Gene_Name"],
        "Chromosome": chrom_num,
        "FASTA_Chromosome": chrom,
        "Gene_Start": gene_start,
        "Gene_End": gene_end,
        "Window_Start": window_start,
        "Window_End": window_end,
        "SNP_Count": len(window_snps)
    })

gene_windows = pd.DataFrame(gene_windows)
gene_snps = pd.concat(gene_snps, ignore_index=True)

gene_windows.to_csv("gene_windows.csv", index=False)
gene_snps.to_csv("gene_window_snps.csv", index=False)

print(gene_windows[["Gene_Name", "SNP_Count"]])

print("\nSNP count statistics:")
print(gene_windows["SNP_Count"].describe())

print("\nUnique SNPs:", gene_snps["SNP"].nunique())

fasta.close()