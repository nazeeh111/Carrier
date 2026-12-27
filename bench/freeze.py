"""Write-once protocol predictions. This module never replays a held-out link."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from carrier.schedule import Model, choose

from .events import Channel
from .model import DATA_SHA, ROOT, Config
from .scenarios import CALIBRATION, CAP, CHECK_EVERY, HELD_OUT, PRIMARY, SECONDARY, SEEDS
from .train import first_hit
from .tune import RATES, SEED, STEPS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibration():
    # Independent synthetic calibration sites. Each row stores a median of 31 pings.
    rows = []
    for l in CALIBRATION:
        channel = Channel(l, "training")
        for n in (33, 512, 4096, 16384, 65536, 256000, 448000):
            elapsed = [channel.duplex(n, n)[0] for _ in range(31)]
            rows.append([l.name, n, l.latency_us, n * 0.008 / l.gbps, float(np.median(elapsed))])
    x = np.array([[1, r[2], r[3]] for r in rows])
    y = np.array([r[4] for r in rows])
    # Relative least squares prevents high-latency rows dominating fabric probes.
    theta = np.linalg.lstsq(x / y[:, None], np.ones_like(y), rcond=None)[0]
    if min(theta) < 0:
        raise ValueError("nonphysical fitted coefficient")
    return Model(*map(float, theta)), rows


def tuning_results(folder, names=RATES):
    best = {}
    for method in names:
        candidates = []
        for i, lr in enumerate(RATES[method]):
            path = folder / f"{method}-{i}.json"
            curve = json.loads(path.read_text())
            if (
                curve["method"] != method
                or curve["lr"] != lr
                or curve["seed"] != SEED
                or curve["steps"] != STEPS
                or not curve["development"]
                or curve["config"] != asdict(Config())
                or len(curve["rows"]) != STEPS
            ):
                raise ValueError(f"bad development record {path}")
            hit = first_hit(curve, PRIMARY)
            candidates.append({"lr": lr, "first": hit, "last": curve["rows"][-1]["validation"]})
        selected = min(candidates, key=lambda r: (r["first"] or STEPS + 1, r["last"], r["lr"]))
        best[method] = {"grid": candidates, "selected": selected}
    return best


def predict(profile, tuning):
    model, probes = calibration()
    links = []
    adam_steps = tuning["adamw"]["selected"]["first"]
    adam_time = (model.full + 30) * adam_steps + model.validate * (1 + adam_steps // CHECK_EVERY)

    dev_steps = tuning["dense"]["selected"]["first"]
    single_steps = tuning["single"]["selected"]["first"]
    if not single_steps or not dev_steps:
        raise ValueError("cannot estimate matched steps from censored reference")
    if tuning["dense"]["selected"]["lr"] != profile["lr"]:
        raise ValueError("thresholds calibrated for a different optimizer")
    for link in HELD_OUT:
        fastest = choose(profile, link, model)
        cheapest = choose(profile, link, model, objective="money")
        fixed = choose(profile, link, model, allow=["dense"])
        unsplit = choose(profile, link, model, split=False)
        base = model.full * single_steps + model.validate * (1 + single_steps // CHECK_EVERY)
        dollars = link.cost(base, 0, 1)
        serial_time = 2 * model.half * dev_steps + model.validate * (1 + dev_steps // CHECK_EVERY)
        records = {}
        for objective, s in (
            ("time", fastest),
            ("money", cheapest),
            ("dense_dp", fixed),
            ("fused", unsplit),
        ):
            elapsed = s.finish * dev_steps + model.validate * (1 + dev_steps // CHECK_EVERY)
            bill = link.cost(elapsed, s.payload * dev_steps)
            records[objective] = {
                "schedule": s.to_dict(),
                "us": elapsed,
                "usd": bill,
                "faster": bool(elapsed < base),
                "cheaper": bool(bill < dollars),
                "speedup": base / elapsed,
                "cost_ratio": bill / dollars,
                "vs_adamw": {
                    "speedup": adam_time / elapsed,
                    "cost_ratio": bill / link.cost(adam_time, 0, 1),
                },
                "vs_serial": {
                    "speedup": serial_time / elapsed,
                    "cost_ratio": bill / link.cost(serial_time, 0, 1),
                },
            }
        links.append({"link": asdict(link), "one_us": base, "one_usd": dollars, "options": records})
    return {
        "schema": 1,
        "kind": "prospective simulation",
        "reference": "single",
        "target": PRIMARY,
        "secondary": SECONDARY,
        "cap": CAP,
        "seeds": SEEDS,
        "every": CHECK_EVERY,
        "config": asdict(Config()),
        "data": DATA_SHA,
        "tuning": tuning,
        "model": asdict(model),
        "calibration": probes,
        "links": links,
    }


def sources():
    return {
        str(p.relative_to(ROOT)): sha(p)
        for p in sorted(
            [
                *ROOT.glob("src/carrier/*.py"),
                *ROOT.glob("bench/*.py"),
                ROOT / "artifacts/profile.json",
                ROOT / "artifacts/calibration.npz",
                *ROOT.glob("results/dev/*.json"),
            ]
        )
        if p.name not in ("report.py", "verify.py", "explorer.py", "analysis.py")
    }


def verify(root, *, strict=True):
    path = root / "forecast.json"
    if (root / "forecast.sha256").read_text().strip() != sha(path):
        raise ValueError("prediction digest mismatch")
    record = json.loads(path.read_text())
    if strict:
        for name, expected in record["sources"].items():
            if sha(ROOT / name) != expected:
                raise ValueError(f"source changed since prediction: {name}")
    return record


def freeze(root):
    root.mkdir(exist_ok=True, parents=True)
    if any(
        (root / name).exists()
        for name in ("forecast.json", "forecast.sha256", "curves", "scores.csv")
    ):
        raise FileExistsError("use a fresh study folder for new predictions")
    profile = json.loads((ROOT / "artifacts/profile.json").read_text())
    record = predict(profile, tuning_results(ROOT / "results/dev"))
    record.update(sources=sources(), created=datetime.now(UTC).isoformat())
    path = root / "forecast.json"
    with path.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
    with (root / "forecast.sha256").open("x") as f:
        f.write(sha(path) + "\n")
    verify(root)
    print("sealed", sha(path), path)
    for row in record["links"]:
        time = row["options"]["time"]
        cost = row["options"]["money"]
        print(
            row["link"]["name"],
            f"{time['speedup']:.3f}x",
            f"{cost['cost_ratio']:.3f} cost",
            "+".join(x["name"] for x in time["schedule"]["buckets"]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    freeze(args.folder)
