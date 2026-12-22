import pandas as pd
import requests
import networkx as nx
import matplotlib.pyplot as plt
import time

# ==========================================
# 1. LOAD YOUR 58 GENES
# ==========================================

genes = pd.read_csv("ld_ranked_genes.csv")

gene_list = (
    genes["Gene_ID"]
    .str.strip()
    .str.replace(r"^gene:", "", regex=True)
    .str.upper()
    .dropna()
    .unique()
    .tolist()
)

print("Selected genes:", len(gene_list))

# ==========================================
# 2. STRING API CONFIGURATION
# ==========================================

API_URL = "https://version-12-5.string-db.org/api"

SPECIES = 4932       # Saccharomyces cerevisiae
REQUIRED_SCORE = 400 # Medium confidence


def string_request(method, params):
    response = requests.post(
        f"{API_URL}/json/{method}",
        data=params,
        timeout=60
    )

    response.raise_for_status()

    return response.json()


# ==========================================
# 3. MAP GENE IDS TO STRING IDS
# ==========================================

mapping = string_request(
    "get_string_ids",
    {
        "identifiers": "\r".join(gene_list),
        "species": SPECIES,
        "limit": 1,
        "echo_query": 1,
        "caller_identity": "yeast_growth_prediction"
    }
)

# Convert STRING identifiers back to gene IDs
string_to_gene = {}

for record in mapping:
    gene = gene_list[int(record["queryIndex"])]
    string_id = record["stringId"]

    if string_id in string_to_gene:
        if string_to_gene[string_id] != gene:
            raise ValueError(
                f"Ambiguous STRING mapping: {string_id}"
            )

    string_to_gene[string_id] = gene

mapped_genes = set(string_to_gene.values())
unmapped_genes = set(gene_list) - mapped_genes

print("Mapped genes:", len(mapped_genes))
print("Unmapped genes:", sorted(unmapped_genes))

if len(mapped_genes) < 2:
    raise ValueError("Insufficient mapped genes")

time.sleep(1)

# ==========================================
# 4. RETRIEVE STRING INTERACTIONS
# ==========================================

interactions = string_request(
    "network",
    {
        "identifiers": "\r".join(string_to_gene.keys()),
        "species": SPECIES,
        "required_score": REQUIRED_SCORE,
        "network_type": "functional",
        "add_nodes": 0,
        "caller_identity": "yeast_growth_prediction"
    }
)

# ==========================================
# 5. CONSTRUCT NETWORKX GRAPH
# ==========================================

G = nx.Graph()

# Preserve all 58 genes, including isolated genes
G.add_nodes_from(gene_list)

for interaction in interactions:

    source = string_to_gene.get(
        interaction["stringId_A"]
    )

    target = string_to_gene.get(
        interaction["stringId_B"]
    )

    if source is None or target is None:
        continue

    if source == target:
        continue

    G.add_edge(
        source,
        target,
        STRING_Score=float(interaction["score"]),
        Neighborhood=float(interaction["nscore"]),
        Fusion=float(interaction["fscore"]),
        Cooccurrence=float(interaction["pscore"]),
        Coexpression=float(interaction["ascore"]),
        Experimental=float(interaction["escore"]),
        Database=float(interaction["dscore"]),
        Textmining=float(interaction["tscore"])
    )

# ==========================================
# 6. EXPORT EDGE LIST
# ==========================================

edge_list = []

for source, target, features in G.edges(data=True):

    source, target = sorted([source, target])

    edge_list.append({
        "Source": source,
        "Target": target,
        **features
    })

columns = [
    "Source", "Target", "STRING_Score",
    "Neighborhood", "Fusion", "Cooccurrence",
    "Coexpression", "Experimental",
    "Database", "Textmining"
]

edges = pd.DataFrame(edge_list, columns=columns)

edges.to_csv("string_graph_edges.csv", index=False)

# ==========================================
# 7. GRAPH STATISTICS
# ==========================================

print("\n--- STRING GRAPH STATISTICS ---")

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Density:", nx.density(G))
print("Average degree:",
      2 * G.number_of_edges() / len(G))

print("Isolated nodes:", nx.number_of_isolates(G))

print("Connected components:",
      nx.number_connected_components(G))

print("Component sizes:", sorted(
    [len(c) for c in nx.connected_components(G)],
    reverse=True
))

print("Isolated genes:", list(nx.isolates(G)))

# ==========================================
# 8. VISUALIZE GRAPH
# ==========================================

plt.figure(figsize=(18, 14))

pos = nx.spring_layout(
    G,
    k=1.2,
    iterations=300,
    seed=42,
    weight=None
)

node_colors = [
    "salmon" if G.degree(node) == 0 else "skyblue"
    for node in G.nodes()
]

edge_widths = [
    G[u][v]["STRING_Score"] * 3
    for u, v in G.edges()
]

nx.draw_networkx(
    G,
    pos,
    node_size=400,
    font_size=8,
    node_color=node_colors,
    edge_color="gray",
    width=edge_widths
)

plt.title("STRING Functional Association Network")
plt.axis("off")
plt.tight_layout()
plt.show()