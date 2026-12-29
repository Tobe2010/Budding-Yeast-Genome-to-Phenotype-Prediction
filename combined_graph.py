import json
import time
import numpy as np
import pandas as pd
import requests

from pathlib import Path
from datetime import datetime, timezone

BIOGRID_FILE = Path(
    "BIOGRID-ORGANISM-Saccharomyces_cerevisiae_S288c-5.0.263.tab2.txt"
)

STRING_API = "https://version-12-0.string-db.org/api"
REQUIRED_SCORE = 400
YEAST_TAXON = 4932

OUTPUT_DIR = Path("combined_graph")

nodes = pd.read_csv("embedding_gene_order.csv")

nodes["Gene_ID"] = (
    nodes["Gene_ID"]
    .str.replace(r"^gene:", "", regex=True)
    .str.upper()
)

nodes["Gene_Name"] = (
    nodes["Gene_Name"]
    .str.replace(r"^gene:", "", regex=True)
    .str.upper()
)

assert nodes["Gene_ID"].is_unique

assert np.array_equal(
    nodes["Gene_Index"],
    np.arange(len(nodes))
)

gene_ids = nodes["Gene_ID"].tolist()
gene_set = set(gene_ids)

node_index = dict(
    zip(gene_ids, nodes["Gene_Index"])
)

symbol_map = nodes[
    ~nodes["Gene_Name"].duplicated(keep=False)
].set_index("Gene_Name")["Gene_ID"].to_dict()


biogrid_columns = [
    "#BioGRID Interaction ID",
    "Systematic Name Interactor A",
    "Systematic Name Interactor B",
    "Official Symbol Interactor A",
    "Official Symbol Interactor B",
    "Experimental System",
    "Experimental System Type",
    "Pubmed ID",
    "Organism Interactor A",
    "Organism Interactor B"
]

bio = pd.read_csv(
    BIOGRID_FILE,
    sep="\t",
    usecols=biogrid_columns,
    dtype=str,
    keep_default_na=False,
    low_memory=False
)

taxa = {"4932", "559292"}

bio = bio[
    bio["Organism Interactor A"].str.strip().isin(taxa) &
    bio["Organism Interactor B"].str.strip().isin(taxa)
].copy()


def resolve_biogrid(side):

    systematic = bio[
        f"Systematic Name Interactor {side}"
    ].str.strip().str.upper()

    official = bio[
        f"Official Symbol Interactor {side}"
    ].str.strip().str.upper()

    return systematic.mask(
        systematic.isin(["", "-", "NA", "N/A"]),
        official.map(symbol_map)
    )


bio["A"] = resolve_biogrid("A")
bio["B"] = resolve_biogrid("B")

bio = bio[
    bio["A"].isin(gene_set) &
    bio["B"].isin(gene_set) &
    bio["A"].ne(bio["B"])
].copy()

bio["Source"] = bio[["A", "B"]].min(axis=1)
bio["Target"] = bio[["A", "B"]].max(axis=1)

assert bio[
    "#BioGRID Interaction ID"
].str.strip().ne("").all()

bio = bio.drop_duplicates(
    ["Source", "Target", "#BioGRID Interaction ID"]
)

interaction_type = bio[
    "Experimental System Type"
].str.strip().str.lower()

bio["Genetic"] = (
    interaction_type.eq("genetic").astype(int)
)

bio["Physical"] = (
    interaction_type.eq("physical").astype(int)
)

bio["Pubmed ID"] = (
    bio["Pubmed ID"]
    .str.strip()
    .str.extract(r"^([1-9][0-9]*)$", expand=False)
)

bio_edges = bio.groupby(
    ["Source", "Target"]
).agg(
    Genetic=("Genetic", "max"),
    Physical=("Physical", "max"),
    Evidence_Count=("#BioGRID Interaction ID", "size"),
    Study_Count=("Pubmed ID", "nunique"),
    Interaction_Types=(
        "Experimental System",
        lambda x: "; ".join(
            sorted(set(x) - {"", "-"})
        )
    )
).reset_index()

bio_edges["BioGRID"] = 1


def string_request(method, identifiers, extra=None):

    params = {
        "identifiers": "\r".join(identifiers),
        "species": YEAST_TAXON,
        "caller_identity": "budding_yeast_fitness_research"
    }

    if extra:
        params.update(extra)

    response = requests.post(
        f"{STRING_API}/json/{method}",
        data=params,
        timeout=90
    )

    response.raise_for_status()

    result = response.json()

    if not isinstance(result, list):
        raise ValueError(
            f"Unexpected STRING response: {result}"
        )

    return result


mapping_raw = string_request(
    "get_string_ids",
    gene_ids,
    {"echo_query": 1}
)

string_to_gene = {}

for row in mapping_raw:

    idx = int(row["queryIndex"])

    if not 0 <= idx < len(gene_ids):
        raise ValueError("Invalid STRING query index")

    gene = gene_ids[idx]
    string_id = str(row["stringId"])

    if (
        int(row["ncbiTaxonId"]) == YEAST_TAXON
        and string_id.upper() == f"{YEAST_TAXON}.{gene}"
    ):

        string_to_gene[string_id] = gene

string_mapped_genes = set(
    string_to_gene.values()
)

nodes["STRING_Mapped"] = nodes["Gene_ID"].isin(
    string_mapped_genes
).astype(int)

unmapped = nodes.loc[
    nodes["STRING_Mapped"] == 0,
    "Gene_ID"
].tolist()

print(
    "STRING mapped genes:",
    len(string_mapped_genes)
)

print("STRING unmapped genes:", unmapped)

if len(string_to_gene) < 2:
    raise ValueError(
        "Too few verified STRING identifiers"
    )

time.sleep(1)

network_raw = string_request(
    "network",
    list(string_to_gene),
    {
        "required_score": REQUIRED_SCORE,
        "network_type": "functional",
        "add_nodes": 0
    }
)

score_fields = {
    "score": "STRING_Score",
    "nscore": "STRING_Neighborhood",
    "fscore": "STRING_Fusion",
    "pscore": "STRING_Phylogenetic",
    "ascore": "STRING_Coexpression",
    "escore": "STRING_Experimental",
    "dscore": "STRING_Database",
    "tscore": "STRING_Textmining"
}

score_columns = list(score_fields.values())

string_records = []

for row in network_raw:

    a = string_to_gene.get(row["stringId_A"])
    b = string_to_gene.get(row["stringId_B"])

    if a is None or b is None:
        raise ValueError(
            "Unexpected STRING network endpoint"
        )

    if a == b:
        continue

    values = {
        column: float(row[field])
        for field, column in score_fields.items()
    }

    if not all(0 <= x <= 1 for x in values.values()):
        raise ValueError(
            "Unexpected STRING score range"
        )

    if values["STRING_Score"] < REQUIRED_SCORE / 1000:
        continue

    source, target = sorted([a, b])

    string_records.append({
        "Source": source,
        "Target": target,
        **values
    })

string_edges = pd.DataFrame(
    string_records,
    columns=["Source", "Target"] + score_columns
)

string_edges = string_edges.groupby(
    ["Source", "Target"],
    as_index=False
)[score_columns].max()

string_edges["STRING"] = 1


edges = bio_edges.merge(
    string_edges,
    on=["Source", "Target"],
    how="outer",
    validate="one_to_one"
)

integer_columns = [
    "BioGRID",
    "STRING",
    "Genetic",
    "Physical",
    "Evidence_Count",
    "Study_Count"
]

for column in integer_columns:

    edges[column] = (
        edges[column].fillna(0).astype(int)
    )

for column in score_columns:

    edges[column] = (
        edges[column].fillna(0.0).astype(float)
    )

edges["Interaction_Types"] = (
    edges["Interaction_Types"].fillna("")
)

edges["Evidence_Log"] = np.log1p(
    edges["Evidence_Count"]
)

edges["Study_Log"] = np.log1p(
    edges["Study_Count"]
)

edges["Source_Index"] = (
    edges["Source"].map(node_index)
)

edges["Target_Index"] = (
    edges["Target"].map(node_index)
)

assert edges["Source_Index"].notna().all()
assert edges["Target_Index"].notna().all()

edges = edges.sort_values(
    ["Source_Index", "Target_Index"]
).reset_index(drop=True)

feature_columns = [
    "BioGRID",
    "STRING",
    "Genetic",
    "Physical",
    "Evidence_Log",
    "Study_Log"
] + score_columns

forward = edges[
    ["Source_Index", "Target_Index"]
].to_numpy(dtype=np.int64).T

edge_index = np.concatenate(
    [forward, forward[::-1]],
    axis=1
)

features = edges[
    feature_columns
].to_numpy(dtype=np.float32)

edge_attr = np.concatenate(
    [features, features],
    axis=0
)

assert edge_index.shape == (2, 2 * len(edges))

assert edge_attr.shape == (
    2 * len(edges),
    len(feature_columns)
)

assert np.isfinite(edge_attr).all()

degree = np.bincount(
    edge_index[0],
    minlength=len(nodes)
)

nodes["Degree"] = degree

nodes["Isolated"] = (
    degree == 0
).astype(int)

connected_indices = np.flatnonzero(degree > 0)
isolated_indices = np.flatnonzero(degree == 0)


OUTPUT_DIR.mkdir(exist_ok=True)

bio.to_csv(
    OUTPUT_DIR / "biogrid_interaction_records.csv",
    index=False
)

bio_edges.to_csv(
    OUTPUT_DIR / "biogrid_edges.csv",
    index=False
)

string_edges.to_csv(
    OUTPUT_DIR / "string_edges.csv",
    index=False
)

edges.to_csv(
    OUTPUT_DIR / "graph_edges.csv",
    index=False
)

nodes.to_csv(
    OUTPUT_DIR / "graph_nodes.csv",
    index=False
)

np.save(
    OUTPUT_DIR / "edge_index.npy",
    edge_index
)

np.save(
    OUTPUT_DIR / "edge_attr.npy",
    edge_attr
)

np.save(
    OUTPUT_DIR / "connected_indices.npy",
    connected_indices
)

np.save(
    OUTPUT_DIR / "isolated_indices.npy",
    isolated_indices
)

(
    OUTPUT_DIR / "edge_feature_names.json"
).write_text(
    json.dumps(feature_columns, indent=2)
)

(
    OUTPUT_DIR / "string_mapping_raw.json"
).write_text(
    json.dumps(mapping_raw, indent=2)
)

(
    OUTPUT_DIR / "string_network_raw.json"
).write_text(
    json.dumps(network_raw, indent=2)
)

(
    OUTPUT_DIR / "metadata.json"
).write_text(json.dumps({
    "biogrid_file": BIOGRID_FILE.name,
    "string_api": STRING_API,
    "string_taxon": YEAST_TAXON,
    "string_required_score": REQUIRED_SCORE,
    "string_network_type": "functional",
    "retrieved_utc": datetime.now(timezone.utc).isoformat(),
    "string_unmapped_genes": unmapped
}, indent=2))

both = (
    (edges["BioGRID"] == 1) &
    (edges["STRING"] == 1)
)

print("\n========== COMBINED GRAPH ==========")

print("Nodes:", len(nodes))
print("BioGRID edges:", len(bio_edges))
print("STRING edges:", len(string_edges))
print("Edges in both:", int(both.sum()))
print("Unique combined edges:", len(edges))
print("Connected nodes:", len(connected_indices))
print("Isolated nodes:", len(isolated_indices))

print(
    "Isolated genes:",
    nodes.loc[degree == 0, "Gene_Name"].tolist()
)

print("edge_index:", edge_index.shape)
print("edge_attr:", edge_attr.shape)


try:

    import networkx as nx
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D

except ImportError:

    print(
        "Install networkx and matplotlib "
        "to generate the graph image."
    )

else:

    G = nx.Graph()

    G.add_nodes_from(gene_ids)

    for row in edges.itertuples(index=False):

        color = (
            "#8042a6" if row.BioGRID and row.STRING
            else "#3465b5" if row.BioGRID
            else "#28966b"
        )

        G.add_edge(
            row.Source,
            row.Target,
            color=color
        )

    assert G.number_of_nodes() == len(nodes)
    assert G.number_of_edges() == len(edges)

    print(
        "Connected components:",
        nx.number_connected_components(G)
    )

    positions = nx.spring_layout(
        G,
        seed=42,
        k=1.8 / np.sqrt(len(nodes)),
        iterations=300
    )

    fig, ax = plt.subplots(figsize=(17, 12))

    nx.draw_networkx(
        G,
        pos=positions,
        ax=ax,
        labels=dict(
            zip(nodes["Gene_ID"], nodes["Gene_Name"])
        ),
        node_color=[
            "#ef8379" if G.degree(n) == 0
            else "#8ecae6"
            for n in G.nodes
        ],
        edge_color=[
            G[a][b]["color"]
            for a, b in G.edges
        ],
        node_size=650,
        font_size=8,
        width=1.5
    )

    ax.legend(handles=[
        Line2D(
            [0], [0],
            color="#3465b5",
            label="BioGRID only"
        ),
        Line2D(
            [0], [0],
            color="#28966b",
            label="STRING only"
        ),
        Line2D(
            [0], [0],
            color="#8042a6",
            label="Both databases"
        ),
        Line2D(
            [0], [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#ef8379",
            markeredgecolor="none",
            label="Isolated gene"
        )
    ], loc="upper right")

    ax.set_title(
        "Combined BioGRID and STRING Network"
    )

    ax.set_axis_off()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "combined_graph.png",
        dpi=200
    )

    plt.close(fig)

print("Graph saved to:", OUTPUT_DIR)