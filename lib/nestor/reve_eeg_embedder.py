"""Frozen REVE backbone and electrode positions."""

import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "brain-bzh/reve-base",
    revision="fa9a2163a4b7c0a42c8e28b56077ef9c368944dc",
    trust_remote_code=True,
    torch_dtype="auto",
).eval()
pos_bank = AutoModel.from_pretrained(
    "brain-bzh/reve-positions",
    revision="befa5b57a455b77cf302daf610c2e9ed8140bace",
    trust_remote_code=True,
    torch_dtype="auto",
)
EGI_CHANNELS = sorted(f"E{i}" for i in range(1, 129)) + ["Cz"]
