"""Wire-real baselines. Each decoder consumes only a byte string and public sizes."""

from __future__ import annotations

import struct
import zlib

import numpy as np
import torch

from carrier.codec import pack_digits, unpack_digits
from carrier.protocol import Round

from .model import assign, flatten


def deflate(x):
    # Byte shuffle avoids interleaving high-entropy mantissas with exponents.
    raw = x.numpy().view(np.uint8).reshape(-1, 4)
    compressed = zlib.compress(raw.T.tobytes(), 1)
    return b"z" + compressed if len(compressed) < raw.size else b"r" + raw.tobytes()


def inflate(data, n):
    if data[:1] == b"z":
        raw = np.frombuffer(zlib.decompress(data[1:]), np.uint8).reshape(4, n).T.copy()
    elif data[:1] == b"r":
        raw = np.frombuffer(data[1:], np.uint8).copy().reshape(n, 4)
    else:
        raise ValueError("bad lossless packet")
    return torch.from_numpy(raw.view(np.float32).reshape(n))


def exponents(x):
    """Lossless fixed 24 raw bits plus nibble exponent with a byte escape."""
    w = x.numpy().view(np.uint32)
    e = ((w >> 23) & 255).astype(np.uint8)
    freq = np.bincount(e, minlength=256)
    base = int(np.convolve(freq, np.ones(15, dtype=int), mode="valid").argmax())
    digit = np.minimum(e - base, 15).astype(np.uint8)
    raw = (w & 0x007FFFFF) | ((w >> 8) & 0x00800000)
    tail = raw.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    return bytes([base]) + tail + pack_digits(digit, 4).tobytes() + e[digit == 15].tobytes()


def unexponents(data, n):
    raw = np.zeros((n, 4), np.uint8)
    raw[:, :3] = np.frombuffer(data, np.uint8, count=3 * n, offset=1).reshape(n, 3)
    size = (n + 1) // 2
    idx = 1 + 3 * n
    digit = unpack_digits(np.frombuffer(data, np.uint8, count=size, offset=idx), 4, n)
    e = digit + data[0]
    e[digit == 15] = np.frombuffer(data, np.uint8, offset=idx + size)
    w = raw.view(np.uint32).ravel()
    words = ((w & 0x00800000) << 8) | (e.astype(np.uint32) << 23) | (w & 0x007FFFFF)
    return torch.from_numpy(words.view(np.float32))


def lossless(momenta, name):
    encode, decode = (deflate, inflate) if name == "deflate" else (exponents, unexponents)
    a, b = momenta
    n = a.numel()
    x, y = encode(a), encode(b)
    # Explicit uint32 length prefixes are sent together before payloads.
    lx, ly = (struct.pack("<I", len(buf)) for buf in (x, y))
    p, q = decode(x, n), decode(y, n)
    if not torch.equal(a.view(torch.int32), p.view(torch.int32)) or not torch.equal(
        b.view(torch.int32), q.view(torch.int32)
    ):
        raise AssertionError("lossless round trip changed momentum")
    return ((a + q).sign(), (b + p).sign()), [
        Round("length", n, len(lx), len(ly)),
        Round(name, n, len(x), len(y)),
    ]


def sign_packet(x, rank):
    # Opposite choices for exact zero make a double zero abstain.
    return np.packbits((x >= 0 if rank == 0 else x > 0).numpy(), bitorder="little").tobytes()


def sign_read(buf, n):
    signs = np.unpackbits(np.frombuffer(buf, np.uint8), count=n, bitorder="little")
    return torch.from_numpy(signs.astype(np.float32) * 2 - 1)


def vote(m):
    n = m[0].numel()
    x, y = (sign_packet(a, r) for r, a in enumerate(m))
    d = (sign_read(x, n) + sign_read(y, n)).sign()
    return d, [Round("vote", n, len(x), len(y))]


def ef(grads, residual):
    """Constant-LR error-feedback SGD with one sign per value and one scale per rank."""
    n = grads[0].numel()
    packets = []
    for r, g in enumerate(grads):
        x = g + residual[r]
        scale = x.abs().mean().item()
        signs = sign_packet(x, r)
        packets.append(struct.pack("<f", scale) + signs)
        residual[r] = x - scale * sign_read(signs, n)
    x, y = (struct.unpack("<f", buf[:4])[0] * sign_read(buf[4:], n) for buf in packets)
    return (x + y) * 0.5, [Round("ef", n, len(packets[0]), len(packets[1]))]


def q4(x):
    # Block-scaled signed int4, little-endian scales, zero code 7.
    n = x.numel()
    chunks = np.pad(x.numpy(), (0, (-n) % 128)).reshape(-1, 128)
    scales = np.abs(chunks).max(1) / np.float32(7)
    safe = np.where(scales > 0, scales, 1)
    digits = np.rint(chunks / safe[:, None]).clip(-7, 7).astype(np.int8) + 7
    return (
        scales.astype("<f4").tobytes()
        + pack_digits(digits.ravel()[:n].astype(np.uint8), 4).tobytes()
    )


def uq4(packet, n):
    blocks = (n + 127) // 128
    scales = np.frombuffer(packet, dtype="<f4", count=blocks)
    digits = unpack_digits(np.frombuffer(packet, np.uint8, offset=4 * blocks), 4, n)
    return torch.from_numpy((digits.astype(np.float32) - 7) * np.repeat(scales, 128)[:n])


class Streaming:
    """A small-scale instantiation of Streaming DiLoCo, Algorithm 2."""

    def __init__(self, models, period=8, delay=2, alpha=0.5, outer_lr=0.7, mu=0.9):
        self.period, self.delay, self.alpha = period, delay, alpha
        self.outer_lr, self.mu = outer_lr, mu
        self.anchor = [flatten(model).clone() for model in models]
        self.velocity = [torch.zeros_like(p) for p in self.anchor]
        # Embedding + first block, then second block + output head.
        split = sum(
            p.numel()
            for name, p in models[0].named_parameters()
            if name == "pos" or name.startswith(("token.", "blocks.0."))
        )
        self.fragments = [slice(0, split), slice(split, None)]
        if period % 2 or not 0 <= delay < period // 2 or split == self.anchor[0].numel():
            raise ValueError("need two fragments and less than half-period delay")
        self.pending = {}

    @torch.no_grad()
    def after_step(self, models, t):
        trace = []
        if t >= self.period and t % (self.period // 2) == 0:
            sl = self.fragments[(t // (self.period // 2)) % 2]
            bufs = [q4(anc[sl] - flatten(model)[sl]) for anc, model in zip(self.anchor, models)]
            n = self.anchor[0][sl].numel()
            self.pending[t + self.delay] = (sl, n, bufs)
            trace.append(Round("stream4", n, len(bufs[0]), len(bufs[1])))
        if t in self.pending:
            sl, n, (a, b) = self.pending.pop(t)
            delta = (uq4(a, n) + uq4(b, n)) * 0.5
            for r, model in enumerate(models):
                local = flatten(model)
                v = self.velocity[r][sl]
                v.mul_(self.mu).add_(delta)
                proposed = self.anchor[r][sl] - self.outer_lr * (delta + self.mu * v)
                local[sl] = self.alpha * local[sl] + (1 - self.alpha) * proposed
                # The mixed fragment is this replica's reference at its next sync.
                self.anchor[r][sl] = local[sl]
                assign(model, local)
        return trace
