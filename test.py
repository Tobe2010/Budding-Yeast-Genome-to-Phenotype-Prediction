import json
import tensorflow as tf
import numpy as np

from baskerville import seqnn
from shorkie import config
from pathlib import Path


# Locate the pretrained model
lm_dir = Path(
    "/home/tobe3/shorkie-paper/data_local/models/shorkie_lm"
)


params_file = lm_dir / "params.json"
checkpoint = lm_dir / "train" / "model_best.h5"

print("Parameters exist:", params_file.exists())
print("Checkpoint exists:", checkpoint.exists())

# Load architecture
with open(params_file) as f:
    params = json.load(f)

params["model"]["num_features"] = 170

# Restore pretrained weights
network = seqnn.SeqNN(params["model"])

network.restore(
    str(checkpoint),
    trunk=False,
    by_name=False
)

model = network.model
model.trainable = False

# Extract intermediate representations
attention_layer = model.get_layer("multihead_attention")

encoder = tf.keras.Model(
    model.input,
    attention_layer.output
)

encoder.trainable = False

print("Model loaded successfully")
print("Encoder input:", encoder.input_shape)
print("Encoder output:", encoder.output_shape)

# Test forward pass with synthetic input
x = np.zeros((1, 16384, 170), dtype=np.float32)

hidden = encoder(x, training=False)

print("Hidden representation:", hidden.shape)

# Mean pooling across positions
embedding = tf.reduce_mean(hidden, axis=1)

print("Pooled embedding:", embedding.shape)
print("Finite values:", np.isfinite(embedding.numpy()).all())