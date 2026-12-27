"""Reproduce a cancellation sweep and a losslessly replayable duplex transcript."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

import carrier

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/stress"


def protocol(name):
    p = carrier.Plan.from_dict(json.loads((ROOT / f"artifacts/{name}.json").read_text()))
    return carrier.compile(plan=p), carrier.KernelCodec(p, "cpu", ROOT / "work/kernels")


def verify(program, codec, a, b, observer=None):
    x, y, trace = program.pair(a, b, codec=codec, inspect=observer)
    expected = (a + b).sign()
    if not torch.equal(x.view(torch.int32), expected.view(torch.int32)) or not torch.equal(x, y):
        raise AssertionError("rank mismatch")
    if trace != carrier.sizes(program.plan, a.numpy(), b.numpy()):
        raise AssertionError("byte count drift")
    return trace


def witness():
    bits = [0, 1, 2, 0x007FFFFF, 0x00800000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x7F7FFFFF]
    x = torch.tensor(bits, dtype=torch.int32).view(torch.float32)
    a = torch.cat([x, -x, x, torch.tensor([3.0, -2.0, 1.0, -1.0])])
    b = torch.cat([-x, x, -x.roll(1), torch.tensor([-2.0, 2.0, 1.0, -1.0])])
    program, codec = protocol("tree-1-2-2")
    messages = []

    def collect(stage, left, right):
        messages.append(
            {
                "stage": stage,
                "left_hex": left.numpy().tobytes().hex(),
                "right_hex": right.numpy().tobytes().hex(),
            }
        )

    rows = verify(program, codec, a, b, collect)
    for r, item in zip(rows, messages, strict=True):
        item["active"] = r.active
    out = {
        "plan": program.plan.to_dict(),
        "endianness": "little",
        "left_fp32": a.numpy().tobytes().hex(),
        "right_fp32": b.numpy().tobytes().hex(),
        "messages": messages,
        "result": (a + b).sign().int().tolist(),
    }
    return out


def sweep():
    sample = np.load(ROOT / "artifacts/calibration.npz", allow_pickle=False)["later"]
    a, b = torch.from_numpy(sample)
    order = torch.randperm(len(a), generator=torch.Generator().manual_seed(224))
    runners = [protocol(k) for k in ("owner", "tree-1-2-2", "tree-1-1-1-1-1-1")]
    for kind in ("cancellation", "one_ulp", "same_sign"):
        for fraction in (0, 0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.0):
            good = order[: round(fraction * len(a))]
            y = b.clone()
            if kind == "cancellation":
                y[good] = -a[good]
            elif kind == "one_ulp":
                y[good] = torch.nextafter(-a[good], torch.full_like(a[good], float("inf")))
                assert torch.all((a + y)[good] > 0)
            else:
                y[good] = a[good]
            dense = (a + y).sign()
            voted = ((a >= 0).int() + (y > 0).int() - 1).sign()
            disagreement = int((dense != voted).sum())
            zeros = int((dense == 0).sum())
            for program, codec in runners:
                trace = verify(program, codec, a, y)
                sent = sum(r.left + r.right for r in trace)
                yield {
                    "condition": kind,
                    "fraction": fraction,
                    "n": len(a),
                    "codec": program.plan.name,
                    "zeros": zeros,
                    "one_bit_errors": disagreement,
                    "exact_errors": 0,
                    "tail": sum(r.active for r in trace if r.name == "words"),
                    "rounds": len(trace),
                    "bytes": sent,
                    "bits_per_coordinate": sent * 8 / len(a),
                }


if __name__ == "__main__":
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "wire.json").write_text(json.dumps(witness(), indent=2) + "\n")
    data = list(sweep())
    with (DEST / "cancellation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(len(data), "verified stress cases")
    for r in data:
        if r["fraction"] in (0, 1) and r["codec"].endswith("-1-1"):
            print(r)
