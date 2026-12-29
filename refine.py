import pandas as pd
import numpy as np
import pysam

SEQ_LEN = 16384

snps = pd.read_csv("corrected_snp_list.csv")

genes = pd.read_csv("ld_ranked_genes.csv")

breakpoint = pd.read_csv(
    "chromosome_2_breakpoint.csv"
)

fasta = pysam.FastaFile("yeast.fa")

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

snps = snps.set_index("Index", drop=False)

assert snps.index.is_unique

if "Mapping_Method" not in snps.columns:

    snps["Mapping_Method"] = np.where(
        snps["Coordinate_Status"] == "Mapped",
        "Crossfit_blocks",
        "Unresolved"
    )

local_offsets = {
    "INP52": 6,
    "CPA2": 0,
    "PBR1": 3
}


def update_coordinate(
    index,
    position,
    offset,
    method
):

    if snps.loc[index, "Coordinate_Status"] == "Mapped":

        existing = int(
            snps.loc[index, "Corrected_Position"]
        )

        if existing != position:

            raise ValueError(
                f"Conflicting coordinate mappings for SNP {index}"
            )

    snps.loc[
        index, "Corrected_Position"
    ] = position

    snps.loc[
        index, "Coordinate_Offset"
    ] = offset

    snps.loc[
        index, "Coordinate_Status"
    ] = "Mapped"

    snps.loc[
        index, "Mapping_Method"
    ] = method


for gene_name, offset in local_offsets.items():

    gene = genes[
        genes["Gene_Name"] == gene_name
    ].iloc[0]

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

    candidates = snps[
        (snps["Chromosome"] == chrom_num) &
        (snps["Position (bp)"] + offset > window_start) &
        (snps["Position (bp)"] + offset <= window_end)
    ].copy()

    matches = []

    for index, snp in candidates.iterrows():

        corrected = int(
            snp["Position (bp)"] + offset
        )

        base = fasta.fetch(
            chrom,
            corrected - 1,
            corrected
        ).upper()

        matches.append(
            base == snp["BY allele"]
        )

    match_rate = np.mean(matches)

    print(
        gene_name,
        "| SNPs:", len(candidates),
        "| BY match:", f"{100 * match_rate:.2f}%"
    )

    if not all(matches):

        print("Local refinement rejected.")
        continue

    for index, snp in candidates.iterrows():

        corrected = int(
            snp["Position (bp)"] + offset
        )

        update_coordinate(
            index,
            corrected,
            offset,
            "Validated_local_window"
        )


breakpoint = breakpoint.dropna(
    subset=[
        "Assigned_Offset",
        "Corrected_Position"
    ]
)

chrom = chromosome_map[2]

recovered = 0

for _, snp in breakpoint.iterrows():

    index = int(snp["Index"])

    position = int(
        snp["Corrected_Position"]
    )

    offset = int(
        snp["Assigned_Offset"]
    )

    assert index in snps.index

    assert snps.loc[index, "SNP"] == snp["SNP"]

    reference = fasta.fetch(
        chrom,
        position - 1,
        position
    ).upper()

    if reference != snp["BY allele"]:
        continue

    if snps.loc[index, "Coordinate_Status"] == "Unresolved":

        recovered += 1

    update_coordinate(
        index,
        position,
        offset,
        "Validated_breakpoint"
    )

print(
    "\nAdditional chromosome II SNPs recovered:",
    recovered
)

snps["Corrected_Position"] = snps[
    "Corrected_Position"
].astype("Int64")

snps["Coordinate_Offset"] = snps[
    "Coordinate_Offset"
].astype("Int64")

snps = snps.reset_index(drop=True)

snps.to_csv(
    "corrected_snp_list.csv",
    index=False
)

print("\n========== LEAD SNP VALIDATION ==========")

for _, gene in genes.iterrows():

    lead = snps[
        snps["SNP"] == gene["SNP"]
    ]

    if len(lead) != 1:

        print("Missing:", gene["Gene_Name"])
        continue

    lead = lead.iloc[0]

    if pd.isna(lead["Corrected_Position"]):

        print(
            gene["Gene_Name"],
            "| Unresolved lead SNP"
        )

    elif int(lead["Corrected_Position"]) != int(
        gene["SNP_Position"]
    ):

        print(
            gene["Gene_Name"],
            "| Coordinate mismatch"
        )

    else:

        print(
            gene["Gene_Name"],
            "| Verified"
        )

print("\nTotal mapped SNPs:")

print(
    (snps["Coordinate_Status"] == "Mapped").sum()
)

fasta.close()