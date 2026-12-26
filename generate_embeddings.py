import json
from pathlib import Path

import tensorflow as tf
import numpy as np
import pandas as pd
import pysam
import gzip

from baskerville import seqnn
from shorkie.models.ensemble import make_input

# Model directory
lm_dir = (
    Path.home()
    / "shorkie-paper"
    / "data_local"
    / "models"
    / "shorkie_lm"
)

with open(lm_dir / "params.json") as f:
    params = json.load(f)

params["model"]["num_features"] = 170

network = seqnn.SeqNN(params["model"])

network.restore(
    str(lm_dir / "train" / "model_best.h5"),
    trunk=False,
    by_name=False
)

model = network.model
model.trainable = False

encoder = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer("multihead_attention").output
)

encoder.trainable = False

print("Encoder loaded")
print(encoder.input_shape)
print(encoder.output_shape)

genes = pd.read_csv("ld_ranked_genes.csv")

genes["Gene_ID"] = (
    genes["Gene_ID"]
    .str.replace(r"^gene:", "", regex=True)
    .str.upper()
)

snps = pd.read_csv("SNP_list.txt", sep="\t")

snps = snps[snps["SNP"] != "END"].reset_index(drop=True)

assert len(snps) == 41594

# Ensure SNP ordering matches genotype columns
assert snps["SNP"].tolist() == [
    f"snp{i}" for i in range(1, 41595)
]

print("Genes:", len(genes))
print("SNPs:", len(snps))