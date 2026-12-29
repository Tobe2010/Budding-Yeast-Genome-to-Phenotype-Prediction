import argparse
import json
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


PROJECT_DIR = Path(__file__).resolve().parent

PATTERN_DIR = PROJECT_DIR / "genotype_patterns"
EMBED_DIR = PROJECT_DIR / "individual_embeddings"
GRAPH_DIR = PROJECT_DIR / "combined_graph"

PHENOTYPE_FILE = PROJECT_DIR / "phenoData/pheno_data_30C.txt.gz"

EMBED_DIM = 384


def resolve_phenotype_file(phenotype_file):

    path = Path(phenotype_file).expanduser()

    if not path.is_absolute():
        path = PROJECT_DIR / path

    path = path.resolve()

    if not path.is_file():

        available = (
            ", ".join(
                sorted(
                    p.name
                    for p in path.parent.iterdir()
                    if p.is_file()
                )
            )
            if path.parent.is_dir()
            else "Folder does not exist."
        )

        raise FileNotFoundError(
            f"Phenotype file not found: {path}\n"
            f"Files in expected folder: {available}"
        )

    return path


def load_arrays(
    phenotype_file=PHENOTYPE_FILE,
    representation="full"
):

    if representation not in ("full", "delta"):
        raise ValueError("Use full or delta embeddings")

    phenotype_file = resolve_phenotype_file(
        phenotype_file
    )

    print("Phenotype file:", phenotype_file)

    order = pd.read_csv(
        PROJECT_DIR / "embedding_gene_order.csv"
    )

    pattern_order = pd.read_csv(
        PATTERN_DIR / "gene_order.csv"
    )

    embed_order = pd.read_csv(
        EMBED_DIR / "gene_order.csv"
    )

    graph_order = pd.read_csv(
        GRAPH_DIR / "graph_nodes.csv"
    )

    columns = ["Gene_Index", "Gene_ID"]

    for other in [
        pattern_order,
        embed_order,
        graph_order
    ]:

        assert order[columns].equals(other[columns])

    n_genes = len(order)

    assert n_genes > 0
    assert order["Gene_ID"].is_unique

    assert np.array_equal(
        order["Gene_Index"],
        np.arange(n_genes)
    )

    with open(EMBED_DIR / "manifest.json") as f:

        manifest = json.load(f)

    assert manifest["format"] == "reference_delta_v1"
    assert manifest["embedding_dim"] == EMBED_DIM

    reference = np.load(
        PROJECT_DIR / "reference_embeddings.npy",
        allow_pickle=False
    )

    ids = np.load(
        PATTERN_DIR / "individual_ids.npy",
        allow_pickle=False
    )

    lookup = np.load(
        PATTERN_DIR / "embedding_lookup.npy",
        allow_pickle=False
    )

    uncertainty = np.load(
        PATTERN_DIR / "gene_uncertainty.npy",
        allow_pickle=False
    )

    assert ids.ndim == 1
    assert np.issubdtype(ids.dtype, np.integer)
    assert len(np.unique(ids)) == len(ids)

    assert reference.shape == (
        n_genes,
        EMBED_DIM
    )

    assert np.isfinite(reference).all()

    assert lookup.shape == (
        len(ids),
        n_genes
    )

    assert np.issubdtype(
        lookup.dtype,
        np.integer
    )

    assert uncertainty.shape == lookup.shape
    assert np.isfinite(uncertainty).all()

    assert (
        (uncertainty >= 0)
        & (uncertainty <= 0.5)
    ).all()

    bank_parts = []
    offsets = []

    offset = 0

    for g in range(n_genes):

        delta = np.load(
            EMBED_DIR / f"gene_{g}.npy",
            allow_pickle=False
        ).astype(np.float32)

        assert delta.ndim == 2
        assert delta.shape[1] == EMBED_DIM
        assert len(delta) > 0
        assert np.isfinite(delta).all()

        assert lookup[:, g].min() >= 0

        assert (
            lookup[:, g].max()
            < len(delta)
        )

        embedding = (
            delta + reference[g].astype(np.float32)
            if representation == "full"
            else delta
        )

        assert np.isfinite(embedding).all()

        offsets.append(offset)
        bank_parts.append(embedding)

        offset += len(embedding)

    bank = np.concatenate(
        bank_parts,
        axis=0
    )

    global_lookup = (
        lookup.astype(np.int64)
        + np.asarray(
            offsets,
            dtype=np.int64
        )[None, :]
    )

    phenotype = pd.read_csv(
        phenotype_file,
        sep="\t",
        compression="infer"
    )

    phenotype.columns = (
        phenotype.columns.str.strip()
    )

    phenotype["Number"] = (
        phenotype["Number"]
        .astype(str)
        .str.strip()
    )

    summary_rows = (
        phenotype["Number"]
        == "Individuals with phenotypes:"
    )

    print(
        "Summary rows removed:",
        summary_rows.sum()
    )

    phenotype = phenotype.loc[
        ~summary_rows
    ].copy()

    phenotype["Number"] = pd.to_numeric(
        phenotype["Number"],
        errors="raise"
    )

    assert phenotype["Number"].notna().all()

    assert np.equal(
        phenotype["Number"],
        np.floor(phenotype["Number"])
    ).all()

    phenotype["Number"] = (
        phenotype["Number"].astype(np.int64)
    )

    assert phenotype["Number"].is_unique

    phenotype["Fitness"] = pd.to_numeric(
        phenotype["Fitness"],
        errors="raise"
    )

    fitness = phenotype.set_index(
        "Number"
    )["Fitness"]

    id_index = pd.Index(ids)

    split_ids = {}

    for split in [
        "train",
        "val",
        "test"
    ]:

        arr = np.load(
            PROJECT_DIR / f"{split}_ids.npy",
            allow_pickle=False
        )

        assert arr.ndim == 1

        assert np.issubdtype(
            arr.dtype,
            np.integer
        )

        assert len(np.unique(arr)) == len(arr)

        split_ids[split] = arr.astype(
            np.int64
        )

    assert len(
        np.intersect1d(
            split_ids["train"],
            split_ids["val"]
        )
    ) == 0

    assert len(
        np.intersect1d(
            split_ids["train"],
            split_ids["test"]
        )
    ) == 0

    assert len(
        np.intersect1d(
            split_ids["val"],
            split_ids["test"]
        )
    ) == 0

    splits = {}

    for split, arr in split_ids.items():

        rows = id_index.get_indexer(arr)

        values = fitness.reindex(
            arr
        ).to_numpy(dtype=np.float64)

        valid = (
            (rows >= 0)
            & np.isfinite(values)
        )

        print(
            f"{split}: "
            f"{valid.sum()} retained / {len(arr)} original"
            f" | Missing genotype: {(rows < 0).sum()}"
            f" | Missing fitness: "
            f"{(~np.isfinite(values)).sum()}"
        )

        if not valid.any():

            raise ValueError(
                f"No usable individuals in {split}"
            )

        splits[split] = {
            "rows": rows[valid],
            "fitness": values[valid]
        }

    train_fitness = splits["train"]["fitness"]

    mean = float(
        train_fitness.mean()
    )

    std = float(
        train_fitness.std(ddof=0)
    )

    if not np.isfinite(std) or std <= 0:

        raise ValueError(
            "Training fitness has invalid variance"
        )

    stats = {
        "fitness_mean": mean,
        "fitness_std": std,
        "representation": representation,
        "num_genes": n_genes,
        "embedding_dim": EMBED_DIM
    }

    for split in splits.values():

        split["target"] = (
            (split["fitness"] - mean) / std
        ).astype(np.float32)

    edge_index = np.load(
        GRAPH_DIR / "edge_index.npy",
        allow_pickle=False
    )

    edge_attr = np.load(
        GRAPH_DIR / "edge_attr.npy",
        allow_pickle=False
    )

    connected = np.load(
        GRAPH_DIR / "connected_indices.npy",
        allow_pickle=False
    )

    isolated = np.load(
        GRAPH_DIR / "isolated_indices.npy",
        allow_pickle=False
    )

    assert edge_index.ndim == 2
    assert edge_index.shape[0] == 2

    assert np.issubdtype(
        edge_index.dtype,
        np.integer
    )

    assert edge_attr.ndim == 2

    assert (
        len(edge_attr)
        == edge_index.shape[1]
    )

    assert np.isfinite(edge_attr).all()

    assert (
        (edge_index >= 0)
        & (edge_index < n_genes)
    ).all()

    assert (
        edge_index[0] != edge_index[1]
    ).all()

    degree = np.bincount(
        edge_index[0],
        minlength=n_genes
    )

    assert np.array_equal(
        connected,
        np.flatnonzero(degree > 0)
    )

    assert np.array_equal(
        isolated,
        np.flatnonzero(degree == 0)
    )

    edge_pairs = set(
        map(tuple, edge_index.T)
    )

    assert (
        len(edge_pairs)
        == edge_index.shape[1]
    )

    assert all(
        (b, a) in edge_pairs
        for a, b in edge_pairs
    )

    remap = np.full(
        n_genes,
        -1,
        dtype=np.int64
    )

    remap[connected] = np.arange(
        len(connected)
    )

    connected_edge_index = remap[
        edge_index
    ]

    assert (
        connected_edge_index >= 0
    ).all()

    graph = {
        "edge_index": edge_index,
        "connected_edge_index": connected_edge_index,
        "edge_attr": edge_attr.astype(np.float32),
        "connected_indices": connected,
        "isolated_indices": isolated
    }

    return (
        bank,
        global_lookup,
        uncertainty,
        ids,
        splits,
        graph,
        stats
    )


class YeastDataset(Dataset):

    def __init__(
        self,
        bank,
        lookup,
        uncertainty,
        ids,
        split
    ):

        self.bank = bank
        self.lookup = lookup
        self.uncertainty = uncertainty
        self.ids = ids

        self.rows = torch.as_tensor(
            split["rows"],
            dtype=torch.long
        )

        self.targets = torch.as_tensor(
            split["target"],
            dtype=torch.float32
        )

        self.fitness = torch.as_tensor(
            split["fitness"],
            dtype=torch.float32
        )

    def __len__(self):

        return len(self.rows)

    def __getitem__(self, idx):

        row = self.rows[idx]

        return {
            "x": self.bank[self.lookup[row]],
            "uncertainty": self.uncertainty[row],
            "y": self.targets[idx],
            "fitness": self.fitness[idx],
            "individual_id": self.ids[row]
        }


def create_dataloaders(
    phenotype_file=PHENOTYPE_FILE,
    batch_size=64,
    representation="full",
    seed=42
):

    (
        bank,
        lookup,
        uncertainty,
        ids,
        splits,
        graph,
        stats
    ) = load_arrays(
        phenotype_file,
        representation
    )

    bank = torch.as_tensor(
        bank,
        dtype=torch.float32
    )

    lookup = torch.as_tensor(
        lookup,
        dtype=torch.long
    )

    uncertainty = torch.as_tensor(
        uncertainty,
        dtype=torch.float32
    )

    ids = torch.as_tensor(
        ids,
        dtype=torch.long
    )

    loaders = {}

    for name, split in splits.items():

        dataset = YeastDataset(
            bank,
            lookup,
            uncertainty,
            ids,
            split
        )

        loaders[name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(name == "train"),
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed)
        )

    graph = {
        key: torch.from_numpy(value)
        for key, value in graph.items()
    }

    return loaders, graph, stats


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "phenotype_file",
        nargs="?",
        default=PHENOTYPE_FILE
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64
    )

    parser.add_argument(
        "--representation",
        choices=["full", "delta"],
        default="full"
    )

    args = parser.parse_args()

    loaders, graph, stats = create_dataloaders(
        args.phenotype_file,
        batch_size=args.batch_size,
        representation=args.representation
    )

    batch = next(
        iter(loaders["train"])
    )

    print(
        "\n========== DATASET VALIDATION =========="
    )

    for key, value in batch.items():

        print(
            key,
            tuple(value.shape)
        )

    for key, value in graph.items():

        print(
            key,
            tuple(value.shape)
        )

    print(
        "Training fitness mean:",
        stats["fitness_mean"]
    )

    print(
        "Training fitness std:",
        stats["fitness_std"]
    )

    print("\nDataset ready for training")