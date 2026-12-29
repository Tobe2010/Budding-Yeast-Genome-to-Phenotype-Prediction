import numpy as np
import pandas as pd
import pysam

SEQ_LEN = 16384

genes = pd.read_csv("ld_ranked_genes.csv")
snps = pd.read_csv("corrected_snp_list.csv")

genes["Gene_ID"] = (
    genes["Gene_ID"].str.replace(r"^gene:", "", regex=True)
)

genes["Gene_Name"] = (
    genes["Gene_Name"].str.replace(r"^gene:", "", regex=True)
)

genes = genes.sort_values("Gene_Rank").reset_index(drop=True)

snps = snps[
    snps["SNP"].str.fullmatch(r"snp\d+", na=False)
].copy()

for column in ["Index", "Chromosome", "Position (bp)"]:
    snps[column] = pd.to_numeric(snps[column]).astype(int)

snps["Corrected_Position"] = pd.to_numeric(
    snps["Corrected_Position"], errors="raise"
).astype("Int64")

for column in ["BY allele", "RM allele"]:
    snps[column] = snps[column].str.strip().str.upper()

assert genes["Gene_ID"].is_unique
assert snps["Index"].is_unique
assert snps["SNP"].is_unique

mapped = snps[
    snps["Coordinate_Status"].eq("Mapped")
].copy()

assert mapped["Corrected_Position"].notna().all()

unresolved = snps[
    ~snps["Coordinate_Status"].eq("Mapped")
].copy()

windows = []
window_snps = []
unresolved_records = []

with pysam.FastaFile("yeast.fa") as fasta:

    chromosome_map = {}

    for chromosome in range(1, 17):
        accession = f"NC_{1132 + chromosome:06d}"

        matches = [
            ref for ref in fasta.references
            if ref.split(".")[0] == accession
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Cannot identify chromosome {chromosome}"
            )

        chromosome_map[chromosome] = matches[0]

    for g, gene in genes.iterrows():

        chromosome = int(gene["Chromosome"])
        chrom = chromosome_map[chromosome]
        chrom_length = fasta.get_reference_length(chrom)

        gene_start = int(gene["Gene_Start"]) - 1
        gene_end = int(gene["Gene_End"])

        if not 0 <= gene_start < gene_end <= chrom_length:
            raise ValueError(f"Invalid coordinates: {gene['Gene_ID']}")

        if gene_end - gene_start > SEQ_LEN or chrom_length < SEQ_LEN:
            raise ValueError(f"Invalid window size: {gene['Gene_ID']}")

        center = (gene_start + gene_end) // 2

        window_start = max(
            0,
            min(
                center - SEQ_LEN // 2,
                chrom_length - SEQ_LEN
            )
        )

        window_end = window_start + SEQ_LEN

        seq = fasta.fetch(
            chrom, window_start, window_end
        ).upper()

        chrom_snps = mapped[
            mapped["Chromosome"] == chromosome
        ]

        selected = chrom_snps[
            (chrom_snps["Corrected_Position"] > window_start) &
            (chrom_snps["Corrected_Position"] <= window_end)
        ].copy().sort_values("Index")

        if selected["Corrected_Position"].duplicated().any():
            raise ValueError(
                f"Duplicate mapped positions in {gene['Gene_ID']}"
            )

        selected["Relative_Position"] = (
            selected["Corrected_Position"] - 1 - window_start
        ).astype(int)

        selected["Reference"] = [
            seq[p] for p in selected["Relative_Position"]
        ]

        valid = (
            selected["BY allele"].isin(list("ACGT")) &
            selected["RM allele"].isin(list("ACGT")) &
            (
                selected["Reference"].eq(selected["BY allele"]) |
                selected["Reference"].eq(selected["RM allele"])
            )
        )

        if not valid.all():
            raise ValueError(
                f"Reference allele mismatch in {gene['Gene_ID']}: "
                f"{selected.loc[~valid, 'SNP'].tolist()}"
            )

        lead = selected[
            selected["SNP"].eq(gene["SNP"])
        ]

        if len(lead) != 1 or (
            int(lead.iloc[0]["Corrected_Position"])
            != int(gene["SNP_Position"])
        ):
            raise ValueError(
                f"Lead SNP inconsistent for {gene['Gene_ID']}"
            )

        offsets = np.unique(np.r_[
            0,
            (
                chrom_snps["Corrected_Position"]
                - chrom_snps["Position (bp)"]
            ).to_numpy(dtype=int)
        ])

        unknown = unresolved[
            unresolved["Chromosome"] == chromosome
        ].copy()

        possible_positions = (
            unknown["Position (bp)"].to_numpy()[:, None]
            + offsets[None, :]
        )

        potentially_in_window = (
            (possible_positions > window_start) &
            (possible_positions <= window_end)
        ).any(axis=1)

        unknown = unknown[
            potentially_in_window
        ].copy()

        metadata = {
            "Gene_Index": g,
            "Gene_ID": gene["Gene_ID"],
            "Gene_Name": gene["Gene_Name"]
        }

        windows.append({
            **metadata,
            "Chromosome": chromosome,
            "Chrom": chrom,
            "Gene_Start": gene_start + 1,
            "Gene_End": gene_end,
            "Strand": gene["Strand"],
            "Window_Start": window_start,
            "Window_End": window_end,
            "SNP_Count": len(selected),
            "Potentially_Unresolved_SNPs": len(unknown),
            "Lead_SNP_Consistent": True
        })

        for key, value in metadata.items():
            selected[key] = value
            unknown[key] = value

        window_snps.append(selected)
        unresolved_records.append(unknown)

        print(
            gene["Gene_Name"],
            "| Mapped SNPs:", len(selected),
            "| Potentially unresolved:", len(unknown),
            "| Lead SNP: Verified"
        )

windows = pd.DataFrame(windows)

window_snps = pd.concat(
    window_snps, ignore_index=True
)

unresolved_records = pd.concat(
    unresolved_records, ignore_index=True
)

windows.to_csv(
    "gene_windows.csv", index=False
)

window_snps.to_csv(
    "gene_window_snps.csv", index=False
)

unresolved_records.to_csv(
    "unresolved_window_snps.csv", index=False
)

print("\n========== SNP MAPPING RESULTS ==========")

print("Genes:", len(windows))

print(
    "Unique mapped SNPs:",
    window_snps["Index"].nunique()
)

print(
    "Total gene-window SNP assignments:",
    len(window_snps)
)

print("Reference allele match rate: 100.00%")

print(
    "Verified lead SNPs:",
    windows["Lead_SNP_Consistent"].sum()
)

print(
    "Windows with potentially unresolved SNPs:",
    (windows["Potentially_Unresolved_SNPs"] > 0).sum()
)