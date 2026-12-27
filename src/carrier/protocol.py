"""Endpoint state machine and two transports. Every yield is an actual wire buffer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from .codec import CPUCodec
from .kernels import cuda_codec
from .plan import Plan


@dataclass(frozen=True)
class Frame:
    name: str
    active: int
    send: torch.Tensor
    receive: int


class Round(NamedTuple):
    name: str
    active: int
    left: int
    right: int


def validate(x: torch.Tensor):
    if (
        x.layout != torch.strided
        or x.dtype != torch.float32
        or x.device.type not in ("cpu", "cuda")
    ):
        raise TypeError("expected strided CPU or CUDA FP32")
    if not 0 < x.numel() < (1 << 30):
        raise ValueError("expected 1 to 2^30-1 entries in a communication bucket")
    if not torch.isfinite(x).all().item():
        raise ValueError("nonfinite momentum")


def endpoint(momentum, rank, plan: Plan, codec=None):
    """After validation, run one rank. Peer data enters only through send()."""
    raw = momentum.detach().contiguous().view(-1)
    n = raw.numel()
    if plan.kind == "local":
        return None
    if plan.kind == "dense":
        peer = yield Frame("dense", n, raw.view(torch.uint8), 4 * n)
        return peer.view(torch.float32).view_as(momentum)
    if codec is None:
        codec = CPUCodec(plan) if not raw.is_cuda else cuda_codec(plan, raw.device)
    if codec.plan != plan or getattr(codec, "device", raw.device) != raw.device:
        raise ValueError("codec, plan or device mismatch")
    values = codec.keys(raw, rank)
    dest = torch.empty_like(raw, dtype=torch.int8)
    active = None
    for level, stage in enumerate(plan.stages):
        packet = codec.pack(values, level)
        peer = yield Frame(f"digit{stage.bits}", n, packet, packet.numel())
        decision = codec.decide(values, peer, level, rank)
        if active is None:
            dest.copy_(decision)
        else:
            dest[active] = decision
        keep = torch.nonzero(decision == 2).flatten()
        active = keep if active is None else active[keep]
        n = active.numel()
        if not n:
            return dest.float().view_as(momentum)
        values = values[keep]
    # Split the *surviving* order, even with sparse, noncontiguous ties.
    mid = n // 2
    first, second = slice(None, mid), slice(mid, None)
    offer, solve = (first, second) if rank == 0 else (second, first)
    mine, other = values[offer], values[solve]
    peer = yield Frame("words", n, mine.view(torch.uint8), 4 * other.numel())
    remote = peer.view(torch.int32)
    x, y = (other, remote) if rank == 0 else (remote, other)
    computed, reply = codec.verdict(x, y)
    packed = yield Frame("trits", n, reply, (mine.numel() + 4) // 5)
    returned = codec.answer(packed, mine.numel())
    complete = torch.empty(n, dtype=torch.int8, device=raw.device)
    complete[offer] = returned
    complete[solve] = computed
    if active is None:
        dest = complete
    else:
        dest[active] = complete
    return dest.float().view_as(momentum)


def _advance(gen, value):
    try:
        return gen.send(value), None
    except StopIteration as stop:
        return None, stop.value


def simulate(a, b, plan, codec=None, *, inspect=None):
    """Lockstep, isolated endpoints. Return rank payloads and the duplex transcript sizes."""
    validate(a)
    validate(b)
    if a.shape != b.shape or a.device != b.device:
        raise ValueError("ranks disagree on shape or device")
    left, right = endpoint(a, 0, plan, codec), endpoint(b, 1, plan, codec)
    tx = rx = None
    trace = []
    while True:
        f, r0 = _advance(left, rx)
        g, r1 = _advance(right, tx)
        if f is None and g is None:
            return r0, r1, trace
        if f is None or g is None or (f.name, f.active) != (g.name, g.active):
            raise RuntimeError("ranks diverged")
        if f.send.numel() != g.receive or g.send.numel() != f.receive:
            raise RuntimeError("asymmetric packet length")
        tx, rx = f.send.clone(), g.send.clone()
        trace.append(Round(f.name, f.active, tx.numel(), rx.numel()))
        if inspect is not None:
            inspect(f.name, tx, rx)


def _exchange(send, receive, rank):
    # CUDA NCCL requires a matching grouped send/recv. Never issue a zero-length op.
    incoming = torch.empty(receive, dtype=torch.uint8, device=send.device)
    ops = []
    if send.numel():
        ops.append(dist.P2POp(dist.isend, send, 1 - rank))
    if receive:
        ops.append(dist.P2POp(dist.irecv, incoming, 1 - rank))
    if ops:
        for work in dist.batch_isend_irecv(ops if rank == 0 else ops[::-1]):
            work.wait()
    return incoming


def distributed(x, plan, *, contract="", error=False, codec=None, transport=None):
    """Verify rank agreement before variable-size P2P. Count the preflight explicitly."""
    if transport is not None:
        rank, device, exchange = transport.rank, transport.device, transport.exchange
    else:
        if not dist.is_initialized() or dist.get_world_size() != 2:
            raise RuntimeError("initialize a two-rank default process group")
        rank = dist.get_rank()
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if dist.get_backend() == "nccl"
            else torch.device("cpu")
        )

        def exchange(buf, n):
            return _exchange(buf, n, rank)

    try:
        validate(x)
    except (ValueError, TypeError):
        error = True
    error |= x.device != device
    sig = json.dumps([plan.to_dict(), list(x.shape), contract], sort_keys=True).encode()
    header = torch.tensor(
        [int(error), *hashlib.sha256(sig).digest()], dtype=torch.uint8, device=device
    )
    remote = exchange(header, header.numel())
    if error or not torch.equal(remote, header):
        raise ValueError("invalid rank input or different plan, shape or optimizer contract")
    trace = [Round("preflight", x.numel(), header.numel(), header.numel())]
    gen = endpoint(x, rank, plan, codec)
    buf = None
    while True:
        frame, result = _advance(gen, buf)
        if frame is None:
            return result, trace
        buf = exchange(frame.send, frame.receive)
        counts = (frame.send.numel(), frame.receive)
        trace.append(Round(frame.name, frame.active, *(counts[::-1] if rank else counts)))
