"""Export measured samples and the frozen model into the offline viewer."""

import argparse
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from carrier.schedule import Model

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"


def data():
    root = ROOT / "results/study"
    f = json.loads((root / "forecast.json").read_text())
    model = Model(**f["model"])
    p = json.loads((ROOT / "artifacts/profile.json").read_text())
    jobs = []
    for key, trials in p["profiles"].items():
        lo, hi, name = key.split(":")
        features = []
        for trial in trials:
            rows = [["preflight", trial[0][1], 33, 33], *trial]
            features.append(
                [
                    sum(model.codec(k, n) for k, n, _, _ in rows),
                    len(rows),
                    sum(max(a, b) for _, _, a, b in rows),
                    sum(a + b for _, _, a, b in rows),
                ]
            )
        jobs.append([int(lo), int(hi), name, *map(mean, zip(*features, strict=True))])
    rows = defaultdict(dict)
    if (root / "scores.csv").exists():
        with (root / "scores.csv").open() as source:
            for r in csv.DictReader(source):
                rows[r["link"] + "/" + r["target"]].setdefault(r["method"], []).append(
                    [
                        int(r["seed"]),
                        int(r["hit"]) if r["hit"] else None,
                        float(r["elapsed_us"]),
                        float(r["cost"]),
                    ]
                )
    return {
        "groups": p["groups"],
        "model": f["model"],
        "jobs": jobs,
        "n": p["parameters"],
        "links": [item["link"] for item in f["links"]],
        "hits": {k: i["selected"]["first"] for k, i in f["tuning"].items()},
        "every": f["every"],
        "results": rows,
        "seeds": f["seeds"],
        "cap": f["cap"],
    }


def bundle():
    html = (LAB / "index.html").read_text()
    css = (LAB / "style.css").read_text()
    font = base64.b64encode((LAB / "fonts/public-sans.ttf").read_bytes()).decode()
    css = css.replace("fonts/public-sans.ttf", "data:font/ttf;base64," + font)
    license = (LAB / "fonts/OFL.txt").read_text()
    html = html.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>/*{license}*/\n{css}</style>"
    )
    for asset in ("data.js", "planner.js", "app.js"):
        source = (LAB / asset).read_text()
        if "</script" in source.lower():
            raise ValueError("unsafe inline content")
        html = html.replace(
            f'<script src="{asset}"></script>', "<script>\n" + source + "\n</script>"
        )
    (ROOT / "dist").mkdir(exist_ok=True)
    (ROOT / "dist/Carrier-lab.html").write_text(html)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", action="store_true")
    args = ap.parse_args()
    (LAB / "data.js").write_text(
        "globalThis.study = " + json.dumps(data(), separators=(",", ":"), allow_nan=False) + ";\n"
    )
    if args.bundle:
        bundle()
