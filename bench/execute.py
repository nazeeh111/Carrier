"""Run held-out learning curves only after checking a previously sealed forecast."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import torch

from carrier.plan import Plan
from carrier.schedule import Schedule

from .freeze import sha, verify
from .model import ROOT
from .scenarios import SEEDS
from .train import first_hit, run

ORDER = ("exact", "serial", "single", "adamw", "vote", "stream", "ef")
SMALL = "tree-1-1-1-1-1-1"


def plans_for(record):
    profile = json.loads((ROOT / "artifacts/profile.json").read_text())
    segments = {}
    for link in record["links"]:
        for option in link["options"].values():
            for bucket in Schedule.from_dict(option["schedule"]).buckets:
                segments[bucket.key] = bucket
    methods = {"owner", "dense", SMALL} | {b.name for b in segments.values()}
    return [Plan.from_dict(profile["plans"][n]) for n in sorted(methods)], list(segments.values())


def path_for(root, seed, name):
    return root / f"curves/{seed}-{name}.json.gz"


def read_curve(root, seed, method):
    return json.loads(gzip.decompress(path_for(root, seed, method).read_bytes()))


def one(root, seed, method, record):
    path = path_for(root, seed, method)
    rate = record["tuning"]["dense" if method in ("exact", "serial") else method]["selected"]["lr"]
    seal = sha(root / "forecast.json")
    if not path.exists():
        kw = {}
        if method == "exact":
            plans, segments = plans_for(record)
            kw = {"plans": plans, "buckets": segments, "build": ROOT / "work/kernels"}
        curve = run(method, rate, seed, record["cap"], every=record["every"], **kw)
        curve.update(forecast=seal, torch=str(torch.__version__))
        with path.open("xb") as f:
            f.write(
                gzip.compress(
                    json.dumps(curve, allow_nan=False, separators=(",", ":")).encode(),
                    compresslevel=6,
                    mtime=0,
                )
            )
    saved = read_curve(root, seed, method)
    if (
        saved["method"] != method
        or saved["lr"] != rate
        or saved["seed"] != seed
        or saved["config"] != record["config"]
        or saved["forecast"] != seal
        or saved["development"]
        or [r["step"] for r in saved["rows"]] != list(range(1, record["cap"] + 1))
    ):
        raise ValueError(f"inconsistent run {path}")
    print(
        seed,
        method,
        "hits",
        first_hit(saved, record["target"]),
        first_hit(saved, record["secondary"]),
        "local seconds",
        round(saved["local_seconds"], 1),
        flush=True,
    )
    return saved


def execute(root, seeds=SEEDS):
    record = verify(root)
    (root / "curves").mkdir(exist_ok=True)
    for seed in seeds:
        if seed not in record["seeds"]:
            raise ValueError("unregistered seed")
        curves = {}
        for method in ORDER:
            curves[method] = one(root, seed, method, record)
            if method == "serial":
                for ref, got in zip(curves["serial"]["rows"], curves["exact"]["rows"], strict=True):
                    if ref["sha256"] != got["sha256"] or ref.get("validation") != got.get(
                        "validation"
                    ):
                        raise AssertionError(f"dense serial divergence {seed=} step={got['step']}")
                print("verified serial trajectory", seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    execute(args.folder, args.seeds)
