import json
import numpy as np
import pandas as pd
import tensorflow as tf
import pysam

from pathlib import Path
from baskerville import seqnn
from shorkie.models.ensemble import make_input
from tqdm import tqdm


MODEL_DIR = (
    Path.home() / "shorkie-paper/data_local/models/shorkie_lm"
)

PARAMS_PATH = MODEL_DIR / "params.json"
WEIGHTS_PATH = MODEL_DIR / "train/model_best.h5"

FASTA_PATH = "yeast.fa"
GENES_PATH = "ld_ranked_genes.csv"

SEQ_LEN = 16384
EMBEDDING_DIM = 384
NUM_GENES = 58


with open(PARAMS_PATH) as f:
    params = json.load(f)

params["model"]["num_features"] = 170

model = seqnn.SeqNN(params["model"])

model.restore(
    str(WEIGHTS_PATH),
    trunk=False,
    by_name=False
)

keras_model = model.model
keras_model.trainable = False

print("Shorkie LM loaded successfully")


encoder = tf.keras.Model(
    inputs=keras_model.input,
    outputs=keras_model.get_layer(
        "multihead_attention"
    ).output
)

encoder.trainable = False

print("Encoder output shape:", encoder.output_shape)

print(
    "Available GPUs:",
    tf.config.list_physical_devices("GPU")
)


fasta = pysam.FastaFile(FASTA_PATH)

genes = pd.read_csv(GENES_PATH)

chromosome_map = {
    i: accession
    for i, accession in enumerate(
        fasta.references[:16],
        start=1
    )
}

assert len(genes) == NUM_GENES
assert genes["Gene_ID"].is_unique

print("Number of genes:", len(genes))


def get_gene_window(gene):

    chrom = chromosome_map[int(gene["Chromosome"])]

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

    if not (0 <= gene_start < gene_end <= chrom_length):
        raise ValueError(
            f"Invalid coordinates for {gene['Gene_ID']}"
        )

    if gene_start < window_start or gene_end > window_end:
        raise ValueError(
            f"Gene {gene['Gene_ID']} does not fit "
            "inside the sequence window"
        )

    return (
        chrom,
        gene_start,
        gene_end,
        window_start,
        window_end
    )


def embed_gene(gene):

    (
        chrom,
        gene_start,
        gene_end,
        window_start,
        window_end
    ) = get_gene_window(gene)

    x = make_input(
        fasta,
        chrom,
        window_start,
        window_end,
        seq_len=SEQ_LEN
    )

    embedding = encoder(
        x.numpy()[None, ...],
        training=False
    ).numpy()[0]

    bin_size = SEQ_LEN / embedding.shape[0]

    first_bin = int(
        np.floor(
            (gene_start - window_start) / bin_size
        )
    )

    last_bin = int(
        np.ceil(
            (gene_end - window_start) / bin_size
        )
    )

    first_bin = max(0, first_bin)
    last_bin = min(embedding.shape[0], last_bin)

    if last_bin <= first_bin:
        raise ValueError(
            f"No valid embedding bins for {gene['Gene_ID']}"
        )

    gene_embedding = embedding[
        first_bin:last_bin
    ].mean(axis=0)

    assert gene_embedding.shape == (EMBEDDING_DIM,)
    assert np.isfinite(gene_embedding).all()

    return gene_embedding


reference_embeddings = []

for _, gene in tqdm(
    genes.iterrows(),
    total=len(genes),
    desc="Embedding reference genes"
):

    embedding = embed_gene(gene)

    reference_embeddings.append(embedding)


reference_embeddings = np.stack(
    reference_embeddings,
    axis=0
).astype(np.float32)


assert reference_embeddings.shape == (
    NUM_GENES,
    EMBEDDING_DIM
)

assert np.isfinite(reference_embeddings).all()

print("\nReference embeddings completed")
print("Embedding shape:", reference_embeddings.shape)
print("Data type:", reference_embeddings.dtype)


np.save(
    "reference_embeddings.npy",
    reference_embeddings
)

genes[["Gene_ID", "Gene_Name"]].to_csv(
    "embedding_gene_order.csv",
    index=False
)

print("\nSaved reference_embeddings.npy")
print("Saved embedding_gene_order.csv")

fasta.close()