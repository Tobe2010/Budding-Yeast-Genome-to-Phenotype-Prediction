import pandas as pd
import numpy as np
import pysam

SEQ_LEN = 16384
MIN_LOCAL_MATCH = 0.95
LOCAL_WINDOW = 31

OFFSET_STATES = {
    2: [0, -1, 4489],
    5: [0, 1097],
    7: [0],
    10: [0, -1],
    12: [1],
    13: [0],
    14: [1, 3, 6, 5],
    15: [0]
}

fasta = pysam.FastaFile("yeast.fa")

snps = pd.read_csv("SNP_list.txt", sep="\t")
snps.columns = snps.columns.str.strip()

genes = pd.read_csv("ld_ranked_genes.csv")

snps = snps[
    snps["SNP"].str.fullmatch(r"snp\d+", na=False)
].copy()

snps["Chromosome"] = snps["Chromosome"].astype(int)

snps["Position (bp)"] = snps[
    "Position (bp)"
].astype(int)

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

snps["Corrected_Position"] = np.nan
snps["Coordinate_Offset"] = np.nan
snps["Local_Match_Rate"] = np.nan
snps["Coordinate_Status"] = "Unresolved"


def fit_states(matches, training_mask):

    n, k = matches.shape

    scores = (
        matches * training_mask[:, None]
    ).astype(np.int32)

    negative = -100000000

    forward = np.full(
        (n, k),
        negative,
        dtype=np.int32
    )

    backward = np.full(
        (n, k),
        negative,
        dtype=np.int32
    )

    forward[0, 0] = scores[0, 0]

    for i in range(1, n):

        previous = forward[i - 1]

        advance = np.concatenate([
            [negative],
            previous[:-1]
        ])

        forward[i] = (
            scores[i]
            + np.maximum(previous, advance)
        )

    backward[-1, -1] = scores[-1, -1]

    for i in range(n - 2, -1, -1):

        following = backward[i + 1]

        advance = np.concatenate([
            following[1:],
            [negative]
        ])

        backward[i] = (
            scores[i]
            + np.maximum(following, advance)
        )

    optimal_score = forward[-1, -1]

    possible = (
        forward + backward - scores
        == optimal_score
    )

    assignments = possible.argmax(axis=1)

    assignments[
        possible.sum(axis=1) != 1
    ] = -1

    return assignments


for chrom_num, candidates in OFFSET_STATES.items():

    chrom_snps = snps[
        (snps["Chromosome"] == chrom_num) &
        (snps["BY allele"].isin(["A", "C", "G", "T"])) &
        (snps["RM allele"].isin(["A", "C", "G", "T"]))
    ].sort_values("Position (bp)")

    if chrom_snps.empty:
        continue

    chrom = chromosome_map[chrom_num]

    sequence = np.frombuffer(
        fasta.fetch(chrom).upper().encode("ascii"),
        dtype=np.uint8
    )

    positions = chrom_snps[
        "Position (bp)"
    ].to_numpy(dtype=int)

    by = np.array([
        ord(base)
        for base in chrom_snps["BY allele"]
    ])

    rm = np.array([
        ord(base)
        for base in chrom_snps["RM allele"]
    ])

    offsets = np.array(candidates)

    shifted = (
        positions[:, None] - 1
        + offsets[None, :]
    )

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

    by_matches = (
        (reference == by[:, None]) &
        valid
    )

    either_matches = (
        (
            (reference == by[:, None]) |
            (reference == rm[:, None])
        ) &
        valid
    )

    even_mask = (
        np.arange(len(chrom_snps)) % 2 == 0
    )

    odd_mask = ~even_mask

    even_fit = fit_states(
        by_matches,
        even_mask
    )

    odd_fit = fit_states(
        by_matches,
        odd_mask
    )

    agreement = (
        (even_fit == odd_fit) &
        (even_fit >= 0)
    )

    safe_states = np.clip(
        even_fit,
        0,
        len(offsets) - 1
    )

    row_indices = np.arange(
        len(chrom_snps)
    )

    allele_match = either_matches[
        row_indices,
        safe_states
    ]

    heldout_states = np.where(
        even_mask,
        odd_fit,
        even_fit
    )

    safe_heldout = np.clip(
        heldout_states,
        0,
        len(offsets) - 1
    )

    heldout_match = (
        by_matches[
            row_indices,
            safe_heldout
        ] &
        (heldout_states >= 0)
    )

    local_rate = pd.Series(
        heldout_match.astype(float)
    ).rolling(
        LOCAL_WINDOW,
        center=True,
        min_periods=15
    ).mean().fillna(0).to_numpy()

    accepted = (
        agreement &
        allele_match &
        (local_rate >= MIN_LOCAL_MATCH)
    )

    selected_offsets = offsets[safe_states]

    corrected_positions = (
        positions + selected_offsets
    )

    accepted_indices = chrom_snps.index[
        accepted
    ]

    snps.loc[
        chrom_snps.index,
        "Local_Match_Rate"
    ] = local_rate

    snps.loc[
        accepted_indices,
        "Coordinate_Offset"
    ] = selected_offsets[accepted]

    snps.loc[
        accepted_indices,
        "Corrected_Position"
    ] = corrected_positions[accepted]

    snps.loc[
        accepted_indices,
        "Coordinate_Status"
    ] = "Mapped"

    print(
        f"Chromosome {chrom_num} | "
        f"SNPs: {len(chrom_snps)} | "
        f"Mapped: {accepted.sum()} | "
        f"Unresolved: {(~accepted).sum()} | "
        f"Coverage: {100 * accepted.mean():.2f}%"
    )


snps["Corrected_Position"] = snps[
    "Corrected_Position"
].astype("Int64")

snps["Coordinate_Offset"] = snps[
    "Coordinate_Offset"
].astype("Int64")

snps.to_csv(
    "corrected_snp_list.csv",
    index=False
)


print("\n========== GENE WINDOW COVERAGE ==========")

window_statistics = []

for _, gene in genes.iterrows():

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

    chrom_snps = snps[
        snps["Chromosome"] == chrom_num
    ]

    mapped = chrom_snps[
        (chrom_snps["Coordinate_Status"] == "Mapped") &
        (chrom_snps["Corrected_Position"] > window_start) &
        (chrom_snps["Corrected_Position"] <= window_end)
    ]

    unresolved = chrom_snps[
        chrom_snps["Coordinate_Status"] == "Unresolved"
    ]

    unresolved_positions = unresolved[
        "Position (bp)"
    ].to_numpy()

    possible_positions = (
        unresolved_positions[:, None]
        + np.array(
            OFFSET_STATES[chrom_num]
        )[None, :]
    )

    potentially_relevant = (
        (possible_positions > window_start) &
        (possible_positions <= window_end)
    ).any(axis=1)

    unresolved_count = potentially_relevant.sum()

    lead = chrom_snps[
        chrom_snps["SNP"] == gene["SNP"]
    ]

    lead_matches = (
        len(lead) == 1
        and lead["Coordinate_Status"].iloc[0] == "Mapped"
        and lead["Corrected_Position"].iloc[0]
        == int(gene["SNP_Position"])
    )

    window_statistics.append({
        "Gene_ID": gene["Gene_ID"],
        "Gene_Name": gene["Gene_Name"],
        "Mapped_SNPs": len(mapped),
        "Potentially_Unresolved_SNPs": unresolved_count,
        "Lead_SNP_Consistent": lead_matches
    })


statistics = pd.DataFrame(window_statistics)

print(statistics.to_string(index=False))

statistics.to_csv(
    "coordinate_window_statistics.csv",
    index=False
)

print("\nTotal mapped SNPs:")

print(
    (snps["Coordinate_Status"] == "Mapped").sum()
)

print("\nGene windows with unresolved SNPs:")

print(
    (
        statistics["Potentially_Unresolved_SNPs"] > 0
    ).sum()
)

print("\nInconsistent lead SNPs:")

print(
    (~statistics["Lead_SNP_Consistent"]).sum()
)

fasta.close()