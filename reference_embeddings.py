import json
import numpy as np
import pandas as pd
import tensorflow as tf
import pysam

from pathlib import Path
from baskerville import seqnn
from shorkie.models.ensemble import make_input

SEQ_LEN = 16384

MODEL_DIR = (
    Path.home() / "shorkie-paper/data_local/models/shorkie_lm"
)

PARAMS_PATH = MODEL_DIR / "params.json"
WEIGHTS_PATH = MODEL_DIR / "train/model_best.h5"

windows = pd.read_csv("gene_windows.csv")

windows = windows.sort_values(
    "Gene_Index"
).reset_index(drop=True)

assert windows["Gene_ID"].is_unique

assert np.array_equal(
    windows["Gene_Index"].to_numpy(),
    np.arange(len(windows))
)

assert (
    windows["Window_End"] - windows["Window_Start"]
).eq(SEQ_LEN).all()

assert not windows.empty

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

encoder = tf.keras.Model(
    inputs=keras_model.input,
    outputs=keras_model.get_layer(
        "multihead_attention"
    ).output
)

encoder.trainable = False

print("Shorkie LM loaded successfully")
print("Encoder output shape:", encoder.output_shape)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))
print("Number of genes:", len(windows))

embeddings = []

with pysam.FastaFile("yeast.fa") as fasta:

    for _, gene in windows.iterrows():

        chrom = gene["Chrom"]

        window_start = int(gene["Window_Start"])
        window_end = int(gene["Window_End"])

        gene_start = int(gene["Gene_Start"]) - 1
        gene_end = int(gene["Gene_End"])

        if not (
            0 <= window_start <= gene_start < gene_end
            <= window_end <= fasta.get_reference_length(chrom)
        ):
            raise ValueError(
                f"Invalid gene window: {gene['Gene_ID']}"
            )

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

        if embedding.shape != (128, 384):
            raise ValueError(
                f"Unexpected encoder shape: {embedding.shape}"
            )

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

        assert 0 <= first_bin < last_bin <= embedding.shape[0]

        gene_embedding = embedding[
            first_bin:last_bin
        ].mean(axis=0).astype(np.float32)

        if not np.isfinite(gene_embedding).all():
            raise ValueError(
                f"Invalid embedding: {gene['Gene_ID']}"
            )

        embeddings.append(gene_embedding)

        print(
            f"{int(gene['Gene_Index']) + 1}/{len(windows)}",
            "|", gene["Gene_Name"],
            "| Bins:", last_bin - first_bin,
            "| Embedding:", gene_embedding.shape
        )

embeddings = np.stack(embeddings)

assert embeddings.shape == (len(windows), 384)

gene_order = windows[
    ["Gene_Index", "Gene_ID", "Gene_Name"]
].copy()

np.save("reference_embeddings.npy", embeddings)

gene_order.to_csv(
    "embedding_gene_order.csv",
    index=False
)

print("\n========== REFERENCE EMBEDDINGS ==========")
print("Final shape:", embeddings.shape)
print("Embeddings saved to reference_embeddings.npy")
print("Gene order saved to embedding_gene_order.csv")