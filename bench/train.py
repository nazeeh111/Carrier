"""Run paired transformer learning curves, independent of any link simulator."""

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import asdict

import torch

import carrier
from carrier.optimizer import momentum, update

from . import methods
from .model import Config, Corpus, Transformer, assign, backward, evaluate, flatten, seed_all


def digest(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        h.update(x.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def identical(x, y):
    return torch.equal(x.view(torch.int32), y.view(torch.int32))


def run(
    method,
    lr,
    seed,
    steps,
    *,
    cfg=None,
    development=False,
    every=10,
    plans=None,
    build=None,
    observer=None,
    controls=None,
    buckets=(),
):
    """One trajectory. Exact paths share backwards but independently compute the updates.

    serial runs the two logical shards consecutively on one model. 'single' uses
    one full batch and one FP32 momentum, which can round differently.
    """
    if method not in ("dense", "serial", "exact", "single", "adamw", "vote", "ef", "stream"):
        raise ValueError("unknown training method")
    cfg = cfg or Config()
    seed_all(seed)
    data = Corpus(cfg, seed, development=development)
    net = Transformer(cfg)
    two = method not in ("single", "serial", "adamw")
    models = [net, copy.deepcopy(net)] if two else [net]
    flat = flatten(net)
    n = flat.numel()
    buffers = [torch.zeros_like(flat) for _ in range(2)]
    if method == "exact":
        programs = {
            p.name: (
                carrier.compile(plan=p),
                carrier.KernelCodec(p, "cpu", build) if build and p.kind != "dense" else None,
            )
            for p in plans
        }
        if "dense" not in programs or len(programs) < 2:
            raise ValueError("provide dense plus at least one exact lowering")
        segments = {b.key: b for b in buckets}
        reference = [torch.zeros_like(flat), torch.zeros_like(flat)]
    if method in ("adamw", "stream"):
        optimizers = [
            torch.optim.AdamW(
                m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
            )
            for m in models
        ]
    if method == "stream":
        sync = methods.Streaming(models, **(controls or {}))
    initial = evaluate(net, data.valid)
    rows = []
    start = time.perf_counter()
    for t in range(1, steps + 1):
        then = time.perf_counter()
        batch = data.batch()
        shards = [batch] if method in ("single", "adamw") else batch.chunk(2)
        losses = []
        grads = []
        traffic = {}
        for r, part in enumerate(shards):
            model = models[r] if two else net
            losses.append(backward(model, part))
            if method in ("stream", "adamw"):
                optimizers[r].step()
            else:
                grads.append(flatten(model, grad=True))
        if method == "stream":
            traffic[method] = sync.after_step(models, t)
        elif method != "adamw":
            if method == "ef":
                direction, traffic[method] = methods.ef(grads, buffers)
            else:
                for r, g in enumerate(grads):
                    buffers[r] = momentum(buffers[r], g, 0.9)
                if observer is not None:
                    observer(t, buffers)
                if method == "single":
                    direction = buffers[0].sign()
                elif method == "vote":
                    direction, traffic[method] = methods.vote(buffers)
                elif method == "exact":
                    for r, g in enumerate(grads):
                        reference[r] = 0.9 * reference[r] + g
                        if not identical(reference[r], buffers[r]):
                            raise AssertionError(f"momentum differs at {seed=} {t=} {r=}")
                    direction = (reference[0] + reference[1]).sign()
                    expected = flat - lr * direction

                    def check(
                        label,
                        ds,
                        rounds,
                        *,
                        direction=direction,
                        t=t,
                        flat=flat,
                        expected=expected,
                        traffic=traffic,
                    ):
                        for rank, decision in enumerate(ds):
                            if not identical(direction, decision):
                                raise AssertionError(f"wrong sign at {seed=} {t=} {label=} {rank=}")
                            if not identical(update(flat, decision, lr), expected):
                                raise AssertionError(
                                    f"wrong parameter at {seed=} {t=} {label=} {rank=}"
                                )
                        traffic[label] = rounds

                    for label, (program, codec) in programs.items():
                        a, b, trace = program.pair(*buffers, codec=codec)
                        check(label, (a, b), trace)
                    for label, segment in segments.items():
                        program, codec = programs[segment.name]
                        sl = slice(segment.start, segment.end)
                        if segment.start == 0 and segment.end == n:
                            traffic[label] = traffic[segment.name]
                            continue
                        a, b, rounds = program.pair(buffers[0][sl], buffers[1][sl], codec=codec)
                        if not identical(a, direction[sl]) or not identical(a, b):
                            raise AssertionError(f"bad scheduled bucket at {seed=} {t=} {label=}")
                        traffic[label] = rounds
                    for label in ("deflate", "exponents"):
                        check(label, *methods.lossless(buffers, label))
                    if any(not identical(m, r) for m, r in zip(buffers, reference)):
                        raise AssertionError("a codec mutated private momentum")
                else:
                    direction = (buffers[0] + buffers[1]).sign()
            flat = update(flat, direction, lr)
            for model in models:
                assign(model, flat)
        row = {
            "step": t,
            "train": sum(losses) / len(losses),
            "frames": traffic,
            "local_ms": (time.perf_counter() - then) * 1000,
        }
        if method in ("exact", "serial"):
            if any(not identical(flatten(m), flat) for m in models):
                raise AssertionError("model replica drift")
            row["sha256"] = digest(flat, *buffers)
        if t % every == 0 or t == steps:
            before = time.perf_counter()
            valid = [evaluate(m, data.valid) for m in models]
            row.update(
                validation=max(valid), replicas=valid, eval_ms=(time.perf_counter() - before) * 1000
            )
            if method == "exact" and valid[0] != valid[1]:
                raise AssertionError("validation drift")
        rows.append(row)
    return {
        "method": method,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "config": asdict(cfg),
        "parameters": n,
        "initial": initial,
        "development": development,
        "rows": rows,
        "local_seconds": time.perf_counter() - start,
    }


def first_hit(curve, target):
    return next(
        (r["step"] for r in curve["rows"] if r.get("validation", float("inf")) <= target), None
    )
