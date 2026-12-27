"""Replay actual messages and observed stopping steps on simulated held-out links."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from dataclasses import asdict
from pathlib import Path

from carrier.schedule import Link, Schedule

from .events import replay
from .execute import ORDER, SMALL, read_curve
from .freeze import sha, verify
from .scenarios import BASELINES, FULL

POLICIES = {
    "carrier": "time",
    "carrier_cost": "money",
    "dense_scheduled": "dense_dp",
    "carrier_fused": "fused",
}


def scores(root, record):
    seal = sha(root / "forecast.json")
    for seed in record["seeds"]:
        curves = {name: read_curve(root, seed, name) for name in ORDER}
        if any(
            c["forecast"] != seal or c["seed"] != seed or c["development"] for c in curves.values()
        ):
            raise ValueError("curve belongs to a different study")
        for case in record["links"]:
            link = Link(**case["link"])
            for target in (record["target"], record["secondary"]):
                for name in (*FULL, *BASELINES, SMALL, *POLICIES):
                    schedule = None
                    if name in POLICIES:
                        option = case["options"][POLICIES[name]]
                        schedule = Schedule.from_dict(option["schedule"])
                    curve = curves.get(name, curves["exact"])
                    trace = (
                        []
                        if (
                            seed == record["seeds"][0]
                            and target == record["target"]
                            and link.name in ("fabric100", "campus5", "wan100")
                            and name in ("carrier", "stream", "dense_scheduled")
                        )
                        else None
                    )
                    outcome = replay(link, seed, curve, name, target, schedule, timeline=trace)
                    if trace is not None:
                        # Keep the opening twelve steps, including a delayed sync.
                        events = [e for e in trace if e["args"]["step"] <= 12]
                        buf = json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}).encode()
                        (root / f"traces/{link.name}-{name}.json.gz").write_bytes(
                            gzip.compress(buf, mtime=0)
                        )
                    yield {
                        "link": link.name,
                        "seed": seed,
                        "method": name,
                        "target": target,
                        "censored": int(outcome.hit is None),
                        "steps_run": outcome.hit or curve["steps"],
                        "final_validation": curve["rows"][(outcome.hit or curve["steps"]) - 1][
                            "validation"
                        ],
                        **asdict(outcome),
                    }


def score(root):
    record = verify(root)
    (root / "traces").mkdir(exist_ok=True)
    rows = list(scores(root, record))
    with (root / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "simulated comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    score(parser.parse_args().folder)
