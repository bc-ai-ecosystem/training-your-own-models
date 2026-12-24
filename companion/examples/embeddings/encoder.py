"""Qwen3-Embedding-0.6B as three plain steps: format, run the network, keep the last token's vector."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
INSTRUCTION = "Given a staff question about office equipment, retrieve the help article that answers it."
MAX_LENGTH = 128


def format_query(text):
    """Queries carry the instruction. Documents do not. Both rules come from the model's card."""
    return f"Instruct: {INSTRUCTION}\nQuery:{text}"


class Encoder:
    """The network, its tokenizer and an optional linear map applied to query vectors only."""

    def __init__(self, source=None, device="cuda", dtype=torch.bfloat16):
        where = {} if source else {"revision": REVISION}
        # Left padding puts the last real token of every row in the last column.
        self.tokenizer = AutoTokenizer.from_pretrained(source or MODEL, padding_side="left", **where)
        self.network = AutoModel.from_pretrained(source or MODEL, dtype=dtype, **where).to(device)
        self.network.config.use_cache = False
        self.device, self.query_map = device, None

    def vectors(self, texts):
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
        return F.normalize(self.network(**batch).last_hidden_state[:, -1].float(), dim=-1)

    @torch.no_grad()
    def encode(self, texts, batch_size=64):
        self.network.eval()
        return torch.cat([self.vectors(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])

    @torch.no_grad()
    def documents(self, corpus):
        return self.encode([d["text"] for d in corpus]).cpu().numpy()

    @torch.no_grad()
    def queries(self, queries):
        v = self.encode([format_query(q["text"]) for q in queries])
        if self.query_map is not None:
            v = F.normalize(v @ self.query_map.to(v.device), dim=-1)
        return v.cpu().numpy()

    def scores(self, corpus, queries):
        """Cosine similarity: a dot product, because every vector has length one."""
        return self.queries(queries) @ self.documents(corpus).T


def load_adapted(folder, local=None, device="cuda"):
    """Rebuild a saved encoder. `local` is an on-disk copy of the base model, if you keep one."""
    folder = Path(folder)
    contract = json.loads((folder / "contract.json").read_text())
    if contract["instruction"] != INSTRUCTION or contract["max_length"] != MAX_LENGTH:
        raise ValueError("this encoder was trained with a different query format")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    encoder = Encoder(folder / "network" if contract["mode"] == "full" else local, device, dtype)
    if contract["mode"] == "lora":
        from peft import PeftModel
        encoder.network = PeftModel.from_pretrained(encoder.network, folder / "adapter").merge_and_unload()
    if contract["mode"] == "map":
        encoder.query_map = torch.from_numpy(np.load(folder / "query_map.npy")).to(device)
    return encoder
