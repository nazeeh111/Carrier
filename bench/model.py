"""Small decoder-only character transformer with deterministic paired batches."""

from __future__ import annotations

import hashlib
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


@dataclass(frozen=True)
class Config:
    width: int = 64
    heads: int = 4
    depth: int = 2
    seq: int = 64
    local_batch: int = 4
    validation_sequences: int = 128
    vocab: int = 65


class Corpus:
    def __init__(self, cfg, seed, *, development=False):
        raw = zlib.decompress((ROOT / "data/tinyshakespeare.zlib").read_bytes())
        if hashlib.sha256(raw).hexdigest() != DATA_SHA:
            raise ValueError("unexpected corpus")
        _, ids = np.unique(np.frombuffer(raw, dtype=np.uint8), return_inverse=True)
        t = torch.from_numpy(ids.astype(np.int64))
        self.train = t[: int(0.9 * len(t))]
        # Nonoverlapping development and held-out text. Each target appears once.
        start = int((0.9 if development else 0.95) * len(t))
        count = cfg.validation_sequences * cfg.seq
        if count + 1 > len(t) // 20:
            raise ValueError("validation windows exceed partition")
        self.valid = t[start : start + count + 1].unfold(0, cfg.seq + 1, cfg.seq)
        self.cfg = cfg
        self.rng = torch.Generator().manual_seed(9043 + seed)
        self.time = torch.arange(cfg.seq + 1)

    def batch(self):
        start = torch.randint(
            len(self.train) - self.cfg.seq, (2 * self.cfg.local_batch,), generator=self.rng
        )
        return self.train[start[:, None] + self.time]


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.width
        self.heads = cfg.heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.proj = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        )
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(z.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.token = nn.Embedding(cfg.vocab, cfg.width)
        self.pos = nn.Parameter(torch.empty(cfg.seq, cfg.width))
        self.blocks = nn.Sequential(*(Block(cfg) for _ in range(cfg.depth)))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        nn.init.normal_(self.pos, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.token(x) + self.pos[: x.size(1)])))

    def loss(self, sequences):
        logits = self(sequences[:, :-1])
        return F.cross_entropy(logits.flatten(0, 1), sequences[:, 1:].reshape(-1))


def seed_all(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def flatten(model, *, grad=False):
    return torch.cat([(p.grad if grad else p.detach()).reshape(-1) for p in model.parameters()])


@torch.no_grad()
def assign(model, flat):
    offset = 0
    for p in model.parameters():
        p.copy_(flat[offset : offset + p.numel()].view_as(p))
        offset += p.numel()
    if offset != flat.numel():
        raise ValueError("wrong parameter count")


def backward(model, sequences):
    model.zero_grad(set_to_none=True)
    loss = model.loss(sequences)
    loss.backward()
    return loss.item()


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    loss = sum(model.loss(part).item() * len(part) for part in batches.split(16)) / len(batches)
    model.train()
    if not math.isfinite(loss):
        raise ValueError("nonfinite validation loss")
    return loss
