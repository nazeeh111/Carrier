"""Independent standard-library audit of the public study files.

Checks primitive fields and recomputes stopping, payload and billing from the logs.
No caller imports Carrier or the simulator. Dynamic network timing is a separate
replay check.
"""

import csv
import gzip
import hashlib
import itertools
import json
import math
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "results/study"
FIXED = ("serial", "single", "adamw", "vote", "ef", "stream")
CODECS = ("dense", "owner", "tree-1-1-1-1-1-1", "exponents", "deflate")
POLICY = {
    "carrier": "time",
    "carrier_cost": "money",
    "dense_scheduled": "dense_dp",
    "carrier_fused": "fused",
}
METHODS = (*FIXED, *CODECS, *POLICY)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def check_frames(key, frames, n):
    if key in ("exponents", "deflate"):
        assert frames[0] == ["length", n, 4, 4] and frames[1][0] == key and frames[1][1] == n
        assert all(0 < m <= 5 * n + 1 for m in frames[1][2:])
        return
    if key == "dense":
        assert frames == [["dense", n, 4 * n, 4 * n]]
        return
    digits = [] if key == "owner" else list(map(int, key.split("-")[1:]))
    for width in digits:
        if not frames:
            return
        k, left, a, b = frames[0]
        assert k == f"digit{width}" and 0 < left <= n and a == b == (left * width + 7) // 8
        frames = frames[1:]
        n = left
    if not frames:
        assert digits
        return
    rem = frames[0][1]
    assert 0 < rem <= n
    u, v = rem // 2, rem - rem // 2
    assert frames == [["words", rem, 4 * u, 4 * v], ["trits", rem, (v + 4) // 5, (u + 4) // 5]]


def volume(row, name, link):
    if name in ("serial", "single", "adamw"):
        return 0
    if name == "stream":
        return sum(a + b for _, _, a, b in row["frames"]["stream"])
    if name in POLICY:
        buckets = link["options"][POLICY[name]]["schedule"]["buckets"]
        keys = [f"{b['lo']}:{b['hi']}:{b['name']}" for b in buckets]
    else:
        keys = [name]
    return sum(66 + sum(a + b for _, _, a, b in row["frames"][key]) for key in keys)


def check_curves(folder, f, seed, seal):
    curves = {k: read(folder / f"curves/{seed}-{k}.json.gz") for k in (*FIXED, "exact")}
    n = curves["exact"]["parameters"]
    profile = json.loads((ROOT / "artifacts/profile.json").read_text())
    assert n == profile["parameters"] == 112000
    assert len({c["initial"] for c in curves.values()}) == 1
    for key, c in curves.items():
        assert c["forecast"] == seal and c["seed"] == seed and c["method"] == key
        assert (
            c["lr"] == f["tuning"]["dense" if key in ("serial", "exact") else key]["selected"]["lr"]
        )
        assert c["config"] == f["config"] and c["steps"] == len(c["rows"]) == f["cap"]
        assert not c["development"]
        for t, row in enumerate(c["rows"], 1):
            assert row["step"] == t and math.isfinite(row["train"])
            assert ("validation" in row) == (t % f["every"] == 0)
            if "validation" in row:
                assert row["validation"] == max(row["replicas"]) and math.isfinite(
                    row["validation"]
                )
            if key in ("vote", "ef"):
                count = (n + 7) // 8 + 4 * (key == "ef")
                assert row["frames"][key] == [[key, n, count, count]]
            if key == "stream":
                frames = row["frames"]["stream"]
                assert len(frames) == int(t >= 8 and t % 4 == 0)
                if frames:
                    label, m, a, b = frames[0]
                    assert label == "stream4" and a == b == (m + 1) // 2 + 4 * ((m + 127) // 128)
            if key != "exact":
                continue
            reference = curves["serial"]["rows"][t - 1]
            assert row["sha256"] == reference["sha256"] and row["train"] == reference["train"]
            assert row.get("validation") == reference.get("validation")
            if "validation" in row:
                assert row["replicas"] == [row["validation"]] * 2
            for label, frames in row["frames"].items():
                method = label
                dim = n
                if ":" in label:
                    lo, hi, method = label.split(":")
                    dim = (
                        profile["groups"][int(lo)]["end"] - profile["groups"][int(hi) - 1]["start"]
                    )
                assert frames and frames[0][1] == dim
                check_frames(method, frames, dim)
    return curves


def audit(folder=FOLDER):
    f = json.loads((folder / "forecast.json").read_text())
    seal = sha(folder / "forecast.json")
    assert seal == (folder / "forecast.sha256").read_text().strip()
    for file, value in f["sources"].items():
        path = (ROOT / file).resolve()
        assert ROOT in path.parents and sha(path) == value, file
    data = zlib.decompress((ROOT / "data/tinyshakespeare.zlib").read_bytes())
    assert hashlib.sha256(data).hexdigest() == f["data"]
    cases = {item["link"]["name"]: item for item in f["links"]}
    assert len(cases) == 18 and not set(cases).intersection(r[0] for r in f["calibration"])
    curves = {seed: check_curves(folder, f, seed, seal) for seed in f["seeds"]}
    counts = Counter()
    with (folder / "scores.csv").open() as src:
        for row in csv.DictReader(src):
            name = row["method"]
            seed = int(row["seed"])
            case = cases[row["link"]]
            link = case["link"]
            target = float(row["target"])
            assert name in METHODS and target in (f["target"], f["secondary"])
            counts[(name, seed, link["name"], target)] += 1
            curve = curves[seed][name if name in FIXED else "exact"]
            hit = next(
                (v["step"] for v in curve["rows"] if v.get("validation", 1e12) <= target), None
            )
            assert row["hit"] == ("" if hit is None else str(hit))
            assert int(row["censored"]) == int(hit is None)
            length = hit or f["cap"]
            assert int(row["steps_run"]) == length
            assert float(row["final_validation"]) == curve["rows"][length - 1]["validation"]
            expected = sum(volume(v, name, case) for v in curve["rows"][:length])
            assert expected == int(row["payload"]) <= int(row["framed"])
            us = float(row["elapsed_us"])
            assert 0 <= float(row["blocked_us"]) <= us and math.isfinite(us) and us > 0
            hourly = link["first_hour"] + (
                link["second_hour"] if name not in ("single", "serial", "adamw") else 0
            )
            assert math.isclose(
                float(row["cost"]),
                us / 1e6 / 3600 * hourly + expected / 1e9 * link["egress_gb"],
                rel_tol=1e-12,
            )
    assert set(counts.values()) == {1}
    assert len(counts) == len(f["seeds"]) * len(cases) * len(METHODS) * 2
    traces = list((folder / "traces").glob("*.json.gz"))
    assert len(traces) == 9
    for path in traces:
        events = read(path)["traceEvents"]
        assert all(v["ph"] == "X" and v["dur"] > 0 and 0 <= v["args"]["step"] <= 12 for v in events)
        wire = [v for v in events if v["tid"] == "link"]
        assert wire and all(
            a["ts"] + a["dur"] <= b["ts"] + 0.0002 for a, b in itertools.pairwise(wire)
        )
    a, b = [json.loads((ROOT / f"results/pipe-107/rank-{r}.json").read_text()) for r in range(2)]
    assert a["seed"] == b["seed"] == 107 and a["resume"] == b["resume"] == 100
    for x, y, z in zip(a["steps"], b["steps"], curves[107]["serial"]["rows"], strict=True):
        assert x["parameter_sha"] == y["parameter_sha"] and x["momentum_sha"] != y["momentum_sha"]
        assert x["state_sha"] == y["state_sha"] == z["sha256"] and x["frames"] == y["frames"]
        assert x.get("validation") == y.get("validation") == z.get("validation")
        assert x["frames"][0] == ["preflight", 112000, 33, 33]
        check_frames("tree-1-2-2", x["frames"][1:], 112000)
    print(
        f"Verified {len(counts)} rows, {len(traces)} timelines, 600 serial step hashes and 200 process-pair updates"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without python -O")
    audit()
