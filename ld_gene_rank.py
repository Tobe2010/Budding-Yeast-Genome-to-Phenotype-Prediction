import pandas as pd
import numpy as np
import shutil

from pathlib import Path
from urllib.parse import unquote


LD_FILE = "ld_clumped_snps.csv"
GFF_FILE = "yeast.gff.gz"
CORRECTION_FILE = "corrected_gene_snp_candidates.csv"

OUTPUT_FILE = "ld_ranked_genes.csv"
MAPPING_FILE = "ld_snp_gene_mapping.csv"

TOP_N = 30
MAX_DISTANCE = 2000


original = pd.read_csv(OUTPUT_FILE)

original["Gene_ID"] = (
    original["Gene_ID"]
    .str.strip()
    .str.replace(r"(?i)^gene:", "", regex=True)
    .str.upper()
)

old_genes = set(original["Gene_ID"])


ROMAN = {
    "I": 1,
    "II": 2,
    "III": 3,
    "IV": 4,
    "V": 5,
    "VI": 6,
    "VII": 7,
    "VIII": 8,
    "IX": 9,
    "X": 10,
    "XI": 11,
    "XII": 12,
    "XIII": 13,
    "XIV": 14,
    "XV": 15,
    "XVI": 16
}


def normalize_chromosome(value):

    value = str(value).strip().upper()

    value = value.replace("CHROMOSOME", "")
    value = value.replace("CHR", "").strip()

    if value in ROMAN:
        return ROMAN[value]

    try:

        number = int(float(value))

        if 1 <= number <= 16:
            return number

    except ValueError:
        pass

    return None


snps = pd.read_csv(LD_FILE)

corrections = pd.read_csv(CORRECTION_FILE)

corrections = corrections[
    [
        "SNP",
        "Original_SNP_Position",
        "Coordinate_Offset",
        "Corrected_SNP_Position",
        "Reference_Match"
    ]
].drop_duplicates()

assert corrections["SNP"].is_unique

assert corrections["Reference_Match"].astype(
    str
).str.lower().eq("true").all()


snps = snps.merge(
    corrections,
    on="SNP",
    how="left",
    validate="one_to_one"
)

if snps["Corrected_SNP_Position"].isna().any():

    missing = snps.loc[
        snps["Corrected_SNP_Position"].isna(),
        "SNP"
    ].tolist()

    raise ValueError(
        f"Missing coordinate corrections: {missing}"
    )

assert np.array_equal(
    snps["Position (bp)"].to_numpy(dtype=int),
    snps["Original_SNP_Position"].to_numpy(dtype=int)
)

snps["Position (bp)"] = snps[
    "Corrected_SNP_Position"
].astype(int)

snps["Chromosome"] = snps["Chromosome"].apply(
    normalize_chromosome
)

snps["Position (bp)"] = pd.to_numeric(
    snps["Position (bp)"],
    errors="coerce"
)

snps["R_squared"] = pd.to_numeric(
    snps["R_squared"],
    errors="coerce"
)

snps = snps.dropna(
    subset=[
        "Chromosome",
        "Position (bp)",
        "R_squared"
    ]
).copy()

snps["Chromosome"] = snps[
    "Chromosome"
].astype(int)

snps = snps.sort_values(
    "R_squared",
    ascending=False
)

print("Valid retained SNPs:", len(snps))
print("Coordinate corrections applied:", len(snps))


columns = [
    "Chromosome",
    "Source",
    "Feature",
    "Start",
    "End",
    "Score",
    "Strand",
    "Phase",
    "Attributes"
]

gff = pd.read_csv(
    GFF_FILE,
    sep="\t",
    comment="#",
    names=columns,
    header=None,
    compression="infer"
)

genes = gff[
    gff["Feature"] == "gene"
].copy()

genes["Chromosome"] = genes["Chromosome"].apply(
    normalize_chromosome
)

genes = genes.dropna(
    subset=["Chromosome"]
)

genes["Chromosome"] = genes[
    "Chromosome"
].astype(int)

genes["Start"] = pd.to_numeric(
    genes["Start"],
    errors="coerce"
)

genes["End"] = pd.to_numeric(
    genes["End"],
    errors="coerce"
)

genes = genes.dropna(
    subset=["Start", "End"]
)


def parse_attributes(attributes):

    result = {}

    for item in str(attributes).split(";"):

        if "=" in item:

            key, value = item.split("=", 1)

            result[key] = unquote(value)

    return result


parsed = genes["Attributes"].apply(
    parse_attributes
)

genes["Gene_ID"] = parsed.apply(
    lambda x: x.get(
        "locus_tag",
        x.get("ID", x.get("Name"))
    )
)

genes["Gene_Name"] = parsed.apply(
    lambda x: x.get(
        "gene",
        x.get(
            "gene_name",
            x.get("Name", x.get("ID"))
        )
    )
)

genes = genes.dropna(
    subset=["Gene_ID", "Gene_Name"]
).copy()

for col in ["Gene_ID", "Gene_Name"]:

    genes[col] = (
        genes[col]
        .str.strip()
        .str.replace(
            r"(?i)^gene:",
            "",
            regex=True
        )
        .str.upper()
    )

print("Valid nuclear genes:", len(genes))

if genes.empty:

    raise ValueError(
        "No valid genes found. Check GFF chromosome naming."
    )

print(
    "Gene chromosomes:",
    sorted(genes["Chromosome"].unique())
)


mapped = []
unmapped = []

for _, snp in snps.iterrows():

    chromosome = int(snp["Chromosome"])
    position = int(snp["Position (bp)"])

    candidates = genes[
        genes["Chromosome"] == chromosome
    ].copy()

    if candidates.empty:

        unmapped.append(snp["SNP"])
        continue

    candidates["Distance"] = np.maximum(
        np.maximum(
            candidates["Start"] - position,
            position - candidates["End"]
        ),
        0
    )

    overlapping = candidates[
        candidates["Distance"] == 0
    ]

    if not overlapping.empty:

        selected = overlapping
        mapping_type = "Intragenic"

    else:

        minimum_distance = candidates[
            "Distance"
        ].min()

        if minimum_distance > MAX_DISTANCE:

            unmapped.append(snp["SNP"])
            continue

        selected = candidates[
            candidates["Distance"] == minimum_distance
        ]

        mapping_type = "Nearest"

    for _, gene in selected.iterrows():

        mapped.append({
            "Gene_ID": gene["Gene_ID"],
            "Gene_Name": gene["Gene_Name"],
            "Chromosome": chromosome,
            "Gene_Start": int(gene["Start"]),
            "Gene_End": int(gene["End"]),
            "Strand": gene["Strand"],
            "SNP": snp["SNP"],
            "SNP_Position": position,
            "Original_SNP_Position": int(
                snp["Original_SNP_Position"]
            ),
            "Coordinate_Offset": int(
                snp["Coordinate_Offset"]
            ),
            "R_squared": snp["R_squared"],
            "LD_Rank": snp["LD_Rank"],
            "Clump_Size": snp["Clump_Size"],
            "Distance_bp": int(gene["Distance"]),
            "Mapping_Type": mapping_type
        })


mapping = pd.DataFrame(mapped)

if mapping.empty:

    raise ValueError(
        "No SNPs could be mapped to genes."
    )

mapping["Mapped_SNP_Count"] = (
    mapping.groupby("Gene_ID")["SNP"]
    .transform("nunique")
)

mapping = mapping.sort_values(
    ["R_squared", "Distance_bp", "LD_Rank"],
    ascending=[False, True, True]
)

ranked = mapping.drop_duplicates(
    subset="Gene_ID",
    keep="first"
).copy()

ranked = ranked.reset_index(drop=True)

ranked.insert(
    0,
    "Gene_Rank",
    np.arange(1, len(ranked) + 1)
)


new_genes = set(ranked["Gene_ID"])

added = new_genes - old_genes
removed = old_genes - new_genes
retained = old_genes & new_genes


for filename in [OUTPUT_FILE, MAPPING_FILE]:

    path = Path(filename)

    backup = path.with_name(
        path.stem + "_backup" + path.suffix
    )

    if path.exists() and not backup.exists():

        shutil.copyfile(path, backup)

        print("Backup created:", backup)


mapping.to_csv(
    MAPPING_FILE,
    index=False
)

ranked.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n========== GENE MAPPING RESULTS ==========")

print("Input SNPs:", len(snps))

print(
    "Successfully mapped SNPs:",
    mapping["SNP"].nunique()
)

print("Unmapped SNPs:", len(unmapped))
print("Unique mapped genes:", len(ranked))

print(
    "Intragenic SNPs:",
    mapping.loc[
        mapping["Mapping_Type"] == "Intragenic",
        "SNP"
    ].nunique()
)

print(
    "Intergenic SNPs mapped:",
    mapping.loc[
        mapping["Mapping_Type"] == "Nearest",
        "SNP"
    ].nunique()
)


print("\n========== GENE SET COMPARISON ==========")

print("Original gene count:", len(old_genes))
print("Updated gene count:", len(new_genes))
print("Retained genes:", len(retained))
print("Added genes:", len(added))
print("Removed genes:", len(removed))

print("\nAdded genes:")

print(
    ranked[
        ranked["Gene_ID"].isin(added)
    ][
        [
            "Gene_ID",
            "Gene_Name",
            "SNP",
            "R_squared",
            "Mapping_Type"
        ]
    ].to_string(index=False)
)

print("\nRemoved genes:")

print(
    original[
        original["Gene_ID"].isin(removed)
    ][
        [
            "Gene_ID",
            "Gene_Name",
            "SNP",
            "R_squared"
        ]
    ].to_string(index=False)
)

print("\nMapping of snp3016:")

print(
    mapping[
        mapping["SNP"] == "snp3016"
    ].to_string(index=False)
)


print(f"\nTop {TOP_N} ranked genes:\n")

display_columns = [
    "Gene_Rank",
    "Gene_Name",
    "Chromosome",
    "SNP",
    "SNP_Position",
    "R_squared",
    "Mapped_SNP_Count",
    "Distance_bp",
    "Mapping_Type"
]

print(
    ranked[display_columns]
    .head(TOP_N)
    .to_string(index=False)
)

print("\nGenes updated:", OUTPUT_FILE)
print("Full mapping updated:", MAPPING_FILE)