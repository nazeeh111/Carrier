"""Command line entry points for small, reproducible examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .compiler import compile
from .kernels import emit
from .plan import Plan, bounds, fit
from .schedule import Link, Model, choose
from .step import compile_step


def demo():
    left = torch.tensor(
        [3.0, 1.0, -0.0, -2.0, torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()]
    )
    right = torch.tensor([-2.0, -1.0, 0.0, -0.5, -1.0])
    program = compile(plan=Plan.sign_first())
    a, b, trace = program.pair(left, right)
    want = (left + right).sign()
    assert torch.equal(a, want) and torch.equal(b, want)
    unsafe = compile(lambda x, y: ((x + y).sign(), x + y))
    return {
        "direction": a.int().tolist(),
        "equal_to_dense": True,
        "messages": [r._asdict() for r in trace],
        "when_sum_is_saved": unsafe.plan.kind,
    }


def main():
    parser = argparse.ArgumentParser(
        prog="carrier", description="Compile an exact two-rank sign update."
    )
    commands = parser.add_subparsers(dest="op", required=True)
    commands.add_parser("demo", help="check cancellation and live-state fallback")
    commands.add_parser("explain", help="show the split FX recurrence")
    b = commands.add_parser("bounds", help="worst-case payload in bits")
    b.add_argument("n", type=int)
    c = commands.add_parser("fit", help="learn a plan from paired FP32 samples in an NPZ")
    c.add_argument("samples", type=Path)
    c.add_argument("--widths", type=int, nargs="+", default=[1, 2, 2])
    e = commands.add_parser("emit", help="print CUDA C++ for a plan (default owner)")
    e.add_argument("plan", nargs="?", type=Path)
    s = commands.add_parser("schedule", help="select buckets from a calibration profile")
    s.add_argument("profile", type=Path)
    s.add_argument("--gbps", type=float, required=True)
    s.add_argument("--latency-us", type=float, required=True)
    s.add_argument("--second-hour", type=float, default=1.0)
    s.add_argument("--egress-gb", type=float, default=0.0)
    s.add_argument("--objective", choices=["time", "money"], default="time")
    args = parser.parse_args()
    if args.op == "demo":
        result = demo()
    elif args.op == "explain":
        result = compile_step().explain()
    elif args.op == "bounds":
        result = bounds(args.n)
    elif args.op == "fit":
        with np.load(args.samples, allow_pickle=False) as samples:
            result = fit(samples["left"], samples["right"], tuple(args.widths)).to_dict()
    elif args.op == "emit":
        plan = Plan.from_dict(json.loads(args.plan.read_text())) if args.plan else Plan()
        print(emit(plan), end="")
        return
    elif args.op == "schedule":
        profile = json.loads(args.profile.read_text())
        link = Link("custom", args.gbps, args.latency_us, 1.0, args.second_hour, args.egress_gb)
        result = choose(profile, link, Model(), objective=args.objective).to_dict()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
