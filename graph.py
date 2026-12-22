import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt


genes = pd.read_csv("ld_ranked_genes.csv")

print(genes.columns.tolist())
print(genes.head())
edges = pd.read_csv("graph_edges.csv")

gene_list = (
    genes["Gene_ID"]
    .str.strip()
    .str.replace(r"^gene:", "", regex=True)
    .str.upper()
    .dropna()
    .unique()
    .tolist()
)

G = nx.from_pandas_edgelist(
    edges,
    source="Source",
    target="Target",
    edge_attr=True
)

# Preserve isolated genes
G.add_nodes_from(gene_list)

print("Unexpected nodes:", set(G.nodes) - set(gene_list))
assert set(G.nodes) == set(gene_list)

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

print("Graph density:", nx.density(G))

print("Average degree:",
      sum(dict(G.degree()).values()) / len(G))

print("Isolated nodes:", nx.number_of_isolates(G))

print("Connected components:",
      nx.number_connected_components(G))

print("Largest connected component:",
      len(max(nx.connected_components(G), key=len)))

print("Isolated genes:", list(nx.isolates(G)))

plt.figure(figsize=(14, 10))

pos = nx.spring_layout(G, seed=42)

nx.draw_networkx(
    G,
    pos,
    node_size=600,
    font_size=7,
    node_color="skyblue",
    edge_color="gray",
    alpha=0.8
)

plt.axis("off")
plt.show()