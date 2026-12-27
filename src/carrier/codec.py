"""Reference CPU wire encoding. Low digit first, no arithmetic on raw floats."""

import numpy as np
import torch

from .plan import keys


def pack_digits(labels: np.ndarray, bits: int) -> np.ndarray:
    k = 8 // bits
    if bits == 1:
        return np.packbits(labels, bitorder="little")
    if bits == 8:
        return labels.copy()
    buf = np.zeros((labels.size + k - 1) // k, dtype=np.uint8)
    for i in range(k):
        view = labels[i::k]
        buf[: view.size] |= view << (bits * i)
    return buf


def unpack_digits(packet: np.ndarray, bits: int, n: int) -> np.ndarray:
    if bits == 1:
        return np.unpackbits(packet, bitorder="little", count=n)
    if bits == 8:
        return packet[:n]
    k = 8 // bits
    labels = np.empty(n, dtype=np.uint8)
    for i in range(k):
        view = labels[i::k]
        view[:] = (packet[: view.size] >> (bits * i)) & ((1 << bits) - 1)
    return labels


class CPUCodec:
    def __init__(self, plan):
        self.plan = plan

    def keys(self, x, rank):
        v = keys(x.numpy())
        return torch.from_numpy(-v if rank else v)

    def pack(self, x, level):
        stage = self.plan.stages[level]
        idx = np.searchsorted(stage.cuts, x.numpy(), side="right")
        digit = (idx & ((1 << stage.bits) - 1)).astype(np.uint8)
        return torch.from_numpy(pack_digits(digit, stage.bits))

    def decide(self, x, remote, level, rank):
        stage = self.plan.stages[level]
        idx = np.searchsorted(stage.cuts, x.numpy(), side="right")
        own = idx & ((1 << stage.bits) - 1)
        peer = unpack_digits(remote.numpy(), stage.bits, x.numel())
        diff = np.sign(own - peer).astype(np.int8)
        if rank:
            diff = -diff
        diff[(diff == 0) & (np.diff(stage.intervals())[idx] > 1)] = 2
        return torch.from_numpy(diff)

    def verdict(self, x, y):
        a, b = x.numpy(), y.numpy()
        d = (a > b).astype(np.int8) - (a < b).astype(np.int8)
        buf = np.zeros((d.size + 4) // 5, dtype=np.uint8)
        for i in range(5):
            t = d[i::5]
            buf[: t.size] += (t + 1).astype(np.uint8) * (3**i)
        return torch.from_numpy(d), torch.from_numpy(buf)

    def answer(self, packet, n):
        out = np.empty(n, dtype=np.int8)
        for i in range(5):
            v = out[i::5]
            v[:] = ((packet.numpy()[: v.size] // (3**i)) % 3).astype(np.int8) - 1
        return torch.from_numpy(out)
