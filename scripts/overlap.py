"""Post-study sensitivity to readiness, holding the selected schedules fixed."""

import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import median

from bench.events import replay
from bench.execute import read_curve
from bench.freeze import verify
from carrier.schedule import Link, Schedule

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/study"


def audit_scheduled(folder, seed=211):
    peer = [json.loads((folder / f"rank-{i}.json").read_text()) for i in range(2)]
    ref = read_curve(STUDY, seed, "exact")
    jobs = next(c for c in verify(STUDY)["links"] if c["link"]["name"] == "campus5")
    schedule = Schedule.from_dict(jobs["options"]["time"]["schedule"])
    for rank, log in enumerate(peer):
        assert log["rank"] == rank and log["seed"] == seed and log["resume"] == 100
        assert log["serial_checked"] and log["plan"] == {"scheduled": "campus5"}
        for got, base in zip(log["steps"], ref["rows"], strict=True):
            assert got["state_sha"] == base["sha256"]
            assert got.get("validation") == base.get("validation")
            frames = []
            last_end = 0
            for event, b in zip(got["events"], schedule.buckets, strict=True):
                assert event["bucket"] == b.key
                assert event["dispatch_us"] <= event["start_us"] <= event["finish_us"]
                assert event["start_us"] >= last_end
                last_end = event["finish_us"]
                frames.extend([["preflight", b.end - b.start, 33, 33], *base["frames"][b.key]])
            assert got["frames"] == frames
    for x, y in zip(peer[0]["steps"], peer[1]["steps"], strict=True):
        assert x["parameter_sha"] == y["parameter_sha"] and x["momentum_sha"] != y["momentum_sha"]
    counts = []
    for log in peer:
        events = [s["events"][0] for s in log["steps"]]
        counts.append(
            (
                sum(e["dispatch_us"] < e["backward_end_us"] for e in events),
                sum(e["start_us"] < e["backward_end_us"] for e in events),
            )
        )
    return counts


def stress():
    record = verify(STUDY)
    with (STUDY / "scores.csv").open() as f:
        scores = {
            (r["link"], int(r["seed"]), r["method"]): r
            for r in csv.DictReader(f)
            if float(r["target"]) == record["target"]
        }
    curves = {i: read_curve(STUDY, i, "exact") for i in record["seeds"]}
    for case in record["links"]:
        link = Link(**case["link"])
        original = Schedule.from_dict(case["options"]["time"]["schedule"])
        late = replace(original, buckets=tuple(replace(b, ready=1.0) for b in original.buckets))
        speeds = []
        delayed = []
        fused = []
        for seed, curve in curves.items():
            timed = replay(link, seed, curve, "carrier", record["target"], original)
            check = scores[link.name, seed, "carrier"]
            assert math.isclose(timed.elapsed_us, float(check["elapsed_us"]), rel_tol=1e-12)
            deferred = replay(link, seed, curve, "carrier", record["target"], late)
            assert timed.hit == deferred.hit and timed.payload == deferred.payload
            base = float(scores[link.name, seed, "single"]["elapsed_us"])
            speeds.append(base / timed.elapsed_us)
            delayed.append(base / deferred.elapsed_us)
            fused.append(base / float(scores[link.name, seed, "carrier_fused"]["elapsed_us"]))
        yield {
            "link": link.name,
            "buckets": len(late.buckets),
            "original_speedup": median(speeds),
            "one_bucket_speedup": median(fused),
            "no_overlap_speedup": median(delayed),
            "changed_call": int((median(speeds) > 1) != (median(delayed) > 1)),
        }


if __name__ == "__main__":
    counts = audit_scheduled(ROOT / "results/scheduled-211")
    print("host dispatch and start before end of backward", counts, flush=True)
    rows = list(stress())
    with (STUDY / "overlap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("wins without overlap", sum(r["no_overlap_speedup"] > 1 for r in rows))
    print("flips", [r["link"] for r in rows if r["changed_call"]])
