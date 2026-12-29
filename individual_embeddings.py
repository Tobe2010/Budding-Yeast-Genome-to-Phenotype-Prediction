import hashlib
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import pysam

from pathlib import Path
from tqdm import tqdm
from baskerville import seqnn
from shorkie.models.ensemble import make_input

SEQ_LEN = 16384
NUM_BINS = 128
EMBED_DIM = 384
BATCH_SIZE = 4

MODEL_DIR = (
    Path.home() / "shorkie-paper/data_local/models/shorkie_lm"
)

PARAMS_PATH = MODEL_DIR / "params.json"
WEIGHTS_PATH = MODEL_DIR / "train/model_best.h5"

PATTERN_DIR = Path("genotype_patterns")
OUTPUT_DIR = Path("individual_embeddings")

windows = pd.read_csv("gene_windows.csv").sort_values(
    "Gene_Index"
).reset_index(drop=True)

gene_order = pd.read_csv("embedding_gene_order.csv")

pattern_order = pd.read_csv(
    PATTERN_DIR / "gene_order.csv"
)

order_columns = [
    "Gene_Index", "Gene_ID", "Gene_Name"
]

NUM_GENES = len(windows)

assert NUM_GENES > 0
assert windows["Gene_ID"].is_unique

assert windows[order_columns].equals(
    gene_order[order_columns]
)

assert gene_order[order_columns].equals(
    pattern_order[order_columns]
)

assert np.array_equal(
    windows["Gene_Index"].to_numpy(),
    np.arange(NUM_GENES)
)

gene_snps = pd.read_csv("gene_window_snps.csv").sort_values(
    ["Gene_Index", "Index"]
).reset_index(drop=True)

pattern_snps = pd.read_csv(
    PATTERN_DIR / "snp_order.csv"
)

snp_columns = [
    "Gene_Index",
    "Gene_ID",
    "Index",
    "SNP",
    "Corrected_Position",
    "Relative_Position",
    "BY allele",
    "RM allele",
    "Reference",
    "Coordinate_Status"
]

assert gene_snps[snp_columns].equals(
    pattern_snps[snp_columns]
), "SNP order changed after genotype preparation"

assert gene_snps["Coordinate_Status"].eq("Mapped").all()

reference = np.load(
    "reference_embeddings.npy",
    allow_pickle=False
)

assert reference.shape == (NUM_GENES, EMBED_DIM)
assert np.isfinite(reference).all()

lookup = np.load(
    PATTERN_DIR / "embedding_lookup.npy",
    allow_pickle=False
)

ids = np.load(
    PATTERN_DIR / "individual_ids.npy",
    allow_pickle=False
)

assert lookup.shape == (len(ids), NUM_GENES)
assert np.issubdtype(lookup.dtype, np.integer)
assert len(ids) > 0 and len(np.unique(ids)) == len(ids)

pattern_paths = [
    PATTERN_DIR / f"gene_{g}_patterns.npy"
    for g in range(NUM_GENES)
]

patterns = []

for g, path in enumerate(pattern_paths):

    p = np.load(path, allow_pickle=False)

    assert p.ndim == 2
    assert p.shape[0] > 0
    assert p.shape[1] == int(windows.iloc[g]["SNP_Count"])
    assert np.isin(p, [0, 1]).all()
    assert lookup[:, g].min() >= 0
    assert lookup[:, g].max() < len(p)

    patterns.append(
        p.astype(np.uint8, copy=False)
    )

total_patterns = sum(len(p) for p in patterns)


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


input_files = [
    Path("yeast.fa"),
    Path("gene_windows.csv"),
    Path("gene_window_snps.csv"),
    Path("embedding_gene_order.csv"),
    Path("reference_embeddings.npy"),
    PATTERN_DIR / "gene_order.csv",
    PATTERN_DIR / "snp_order.csv",
    PATTERN_DIR / "embedding_lookup.npy",
    PATTERN_DIR / "individual_ids.npy",
    PARAMS_PATH,
    WEIGHTS_PATH
] + pattern_paths

manifest = {
    "format": "reference_delta_v1",
    "sequence_length": SEQ_LEN,
    "encoder_layer": "multihead_attention",
    "embedding_dim": EMBED_DIM,
    "files": {
        str(path): sha256(path)
        for path in input_files
    }
}

OUTPUT_DIR.mkdir(exist_ok=True)

manifest_path = OUTPUT_DIR / "manifest.json"

if manifest_path.exists():

    with open(manifest_path) as f:
        previous = json.load(f)

    if previous != manifest:
        raise ValueError(
            "Inputs changed. Rename individual_embeddings and rerun."
        )

else:

    if any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(
            "Old embeddings found. Rename individual_embeddings and rerun."
        )

    manifest_path.write_text(
        json.dumps(manifest, indent=2)
    )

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
print("Individuals:", len(ids))
print("Genes:", NUM_GENES)
print("Unique sequence evaluations:", total_patterns)

base_to_index = {
    base: i for i, base in enumerate("ACGT")
}

one_hot = np.eye(4, dtype=np.float32)


@tf.function(reduce_retracing=True)
def encode_batch(x, first_bin, last_bin):

    z = encoder(x, training=False)

    tf.debugging.assert_equal(
        tf.shape(z)[1], NUM_BINS
    )

    tf.debugging.assert_equal(
        tf.shape(z)[2], EMBED_DIM
    )

    return tf.reduce_mean(
        z[:, first_bin:last_bin, :],
        axis=1
    )


completed = 0

with pysam.FastaFile("yeast.fa") as fasta, tqdm(
    total=total_patterns,
    unit="sequence",
    desc="Shorkie embeddings"
) as progress:

    for g, gene in windows.iterrows():

        p = patterns[g]
        count = len(p)

        output_path = OUTPUT_DIR / f"gene_{g}.npy"

        if output_path.exists():

            saved = np.load(
                output_path,
                allow_pickle=False
            )

            if (
                saved.shape == (count, EMBED_DIM)
                and np.isfinite(saved).all()
            ):

                completed += count
                progress.update(count)

                progress.write(
                    f"{gene['Gene_Name']} | Already completed"
                )

                continue

            raise ValueError(
                f"Invalid saved embedding: {output_path}"
            )

        chrom = gene["Chrom"]

        start = int(gene["Window_Start"])
        end = int(gene["Window_End"])

        gene_start = int(gene["Gene_Start"]) - 1
        gene_end = int(gene["Gene_End"])

        assert end - start == SEQ_LEN
        assert 0 <= start <= gene_start < gene_end <= end
        assert end <= fasta.get_reference_length(chrom)

        snps = gene_snps[
            gene_snps["Gene_Index"] == g
        ]

        positions = snps["Relative_Position"].to_numpy(
            dtype=np.int64
        )

        expected_positions = (
            snps["Corrected_Position"].to_numpy(
                dtype=np.int64
            ) - 1 - start
        )

        assert np.array_equal(
            positions, expected_positions
        )

        assert len(positions) == p.shape[1]
        assert np.unique(positions).size == len(positions)

        assert (
            (positions >= 0) &
            (positions < SEQ_LEN)
        ).all()

        assert snps["Gene_ID"].eq(gene["Gene_ID"]).all()

        by = np.array([
            base_to_index[a]
            for a in snps["BY allele"]
        ], dtype=np.int64)

        rm = np.array([
            base_to_index[a]
            for a in snps["RM allele"]
        ], dtype=np.int64)

        seq = fasta.fetch(
            chrom, start, end
        ).upper()

        reference_bases = np.array([
            seq[i] for i in positions
        ], dtype="U1")

        assert np.array_equal(
            reference_bases,
            snps["Reference"].to_numpy(dtype="U1")
        )

        ref_indices = np.array([
            base_to_index[a]
            for a in reference_bases
        ], dtype=np.int64)

        assert (
            (ref_indices == by) |
            (ref_indices == rm)
        ).all()

        x = make_input(
            fasta,
            chrom,
            start,
            end,
            seq_len=SEQ_LEN
        ).numpy().astype(np.float32)

        assert x.ndim == 2
        assert x.shape[0] == SEQ_LEN

        assert np.array_equal(
            x[positions, :4],
            one_hot[ref_indices]
        ), "Shorkie DNA channels do not match the reference"

        bin_size = SEQ_LEN / NUM_BINS

        first_bin = int(
            np.floor((gene_start - start) / bin_size)
        )

        last_bin = int(
            np.ceil((gene_end - start) / bin_size)
        )

        assert 0 <= first_bin < last_bin <= NUM_BINS

        first = tf.constant(
            first_bin, dtype=tf.int32
        )

        last = tf.constant(
            last_bin, dtype=tf.int32
        )

        check = encode_batch(
            tf.convert_to_tensor(x[None, ...]),
            first,
            last
        ).numpy()[0]

        if not np.allclose(
            check,
            reference[g],
            rtol=1e-4,
            atol=1e-4
        ):
            raise ValueError(
                f"Reference embedding mismatch for {gene['Gene_ID']}"
            )

        result = np.empty(
            (count, EMBED_DIM),
            dtype=np.float32
        )

        for lo in range(0, count, BATCH_SIZE):

            hi = min(lo + BATCH_SIZE, count)

            calls = p[lo:hi]

            alleles = np.where(
                calls == 1,
                rm[None, :],
                by[None, :]
            )

            batch = np.repeat(
                x[None, ...],
                hi - lo,
                axis=0
            )

            batch[:, positions, :4] = one_hot[alleles]

            z = encode_batch(
                tf.convert_to_tensor(batch),
                first,
                last
            ).numpy().astype(np.float32)

            assert z.shape == (hi - lo, EMBED_DIM)
            assert np.isfinite(z).all()

            result[lo:hi] = z - reference[g]

            progress.update(hi - lo)

        temp_path = OUTPUT_DIR / f"gene_{g}.tmp.npy"

        np.save(temp_path, result)
        temp_path.replace(output_path)

        completed += count

        progress.write(
            f"{gene['Gene_Name']} | Patterns: {count} | "
            f"Shape: {result.shape} | Saved"
        )

assert completed == total_patterns

gene_order.to_csv(
    OUTPUT_DIR / "gene_order.csv",
    index=False
)

print("\n========== INDIVIDUAL EMBEDDINGS ==========")
print("Individuals:", len(ids))
print("Genes:", NUM_GENES)
print("Unique embeddings:", completed)
print("Embedding dimension:", EMBED_DIM)

print(
    "Logical tensor shape:",
    (len(ids), NUM_GENES, EMBED_DIM)
)

print(
    "Saved reference-relative embeddings to:",
    OUTPUT_DIR
)