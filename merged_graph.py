import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

biogrid = pd.read_csv("graph_edges.csv")
string = pd.read_csv("string_graph_edges.csv")

biogrid["BioGRID_Available"] = 1
string["STRING_Available"] = 1

# Merge all edges from both databases
combined = pd.merge(
    biogrid,
    string,
    on=["Source", "Target"],
    how="outer",
    validate="one_to_one"
)

# Replace missing numerical features with 0
numeric_cols = combined.select_dtypes(
    include="number"
).columns

combined[numeric_cols] = combined[numeric_cols].fillna(0)

# Ensure log features exist
combined["Evidence_Log"] = np.log1p(
    combined["Evidence_Count"]
)

combined["Study_Log"] = np.log1p(
    combined["Study_Count"]
)

combined.to_csv("combined_graph_edges.csv", index=False)

print("BioGRID edges:", len(biogrid))
print("STRING edges:", len(string))
print("Combined edges:", len(combined))

print("Shared edges:", (
    (combined["BioGRID_Available"] == 1) &
    (combined["STRING_Available"] == 1)
).sum())


genes = pd.read_csv("ld_ranked_genes.csv")

gene_list = (
    genes["Gene_ID"]
    .str.replace(r"^gene:", "", regex=True)
    .str.strip()
    .str.upper()
    .unique()
    .tolist()
)

G = nx.from_pandas_edgelist(
    combined,
    source="Source",
    target="Target",
    edge_attr=True
)

G.add_nodes_from(gene_list)

assert set(G.nodes) == set(gene_list)

edge_colors = []

for u, v, data in G.edges(data=True):

    if data["BioGRID_Available"] and data["STRING_Available"]:
        edge_colors.append("purple")

    elif data["BioGRID_Available"]:
        edge_colors.append("royalblue")

    else:
        edge_colors.append("seagreen")

node_colors = [
    "salmon" if G.degree(node) == 0 else "skyblue"
    for node in G.nodes()
]

plt.figure(figsize=(18, 14))

pos = nx.spring_layout(
    G,
    k=1.2,
    iterations=300,
    seed=42
)

nx.draw_networkx(
    G,
    pos,
    node_color=node_colors,
    edge_color=edge_colors,
    node_size=400,
    font_size=8,
    width=1.5
)

plt.title("Combined BioGRID and STRING Network")
plt.axis("off")
plt.show()

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Isolated nodes:", nx.number_of_isolates(G))

print("Connected component sizes:", sorted(
    [len(c) for c in nx.connected_components(G)],
    reverse=True
))