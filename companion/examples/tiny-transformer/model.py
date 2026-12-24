"""A small causal byte transformer, written to be read. Not a production architecture."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class Config:
    context: int = 192   # longest input, and the size of the position table
    width: int = 128     # numbers per position
    layers: int = 4
    heads: int = 4
    dropout: float = 0.1
    vocab: int = 256     # one ID per byte value


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.width % c.heads:
            raise ValueError("width must be divisible by heads")
        self.heads, self.head_size, self.dropout = c.heads, c.width // c.heads, c.dropout
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.projection = nn.Linear(c.width, c.width, bias=False)
        self.output_dropout = nn.Dropout(c.dropout)

    def forward(self, x, allowed=None):
        """allowed: optional Boolean [batch, 1, reader, source], True where reading is permitted."""
        b, t, d = x.shape
        q, k, v = [z.view(b, t, self.heads, self.head_size).transpose(1, 2)
                   for z in self.qkv(x).split(d, dim=-1)]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, is_causal=allowed is None,
            dropout_p=self.dropout if self.training else 0.0)
        return self.output_dropout(self.projection(y.transpose(1, 2).reshape(b, t, d)))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.width)
        self.attention = Attention(c)
        self.norm2 = nn.LayerNorm(c.width)
        self.feed_forward = nn.Sequential(
            nn.Linear(c.width, 4 * c.width), nn.GELU(),
            nn.Linear(4 * c.width, c.width), nn.Dropout(c.dropout))

    def forward(self, x, allowed=None):
        x = x + self.attention(self.norm1(x), allowed)
        return x + self.feed_forward(self.norm2(x))


class ByteTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.recompute = False  # True: activation checkpointing, less memory for more work
        self.token = nn.Embedding(c.vocab, c.width)
        self.position = nn.Embedding(c.context, c.width)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.layers)])
        self.norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        self.apply(self._init)
        self.head.weight = self.token.weight  # one table reads IDs in and scores IDs out

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, ids, allowed=None, positions=None):
        if ids.ndim != 2 or ids.shape[1] > self.config.context:
            raise ValueError("expected [batch, time] with time <= context")
        if positions is None:
            positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(positions)
        for block in self.blocks:
            if self.recompute and self.training:
                x = checkpoint(block, x, allowed, use_reentrant=False)
            else:
                x = block(x, allowed)
        return self.head(self.norm(x))
