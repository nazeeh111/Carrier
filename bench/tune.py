"""Modest equal-budget learning-rate selection on development text only."""

import json
from pathlib import Path

from .model import ROOT
from .train import first_hit, run

RATES = {
    "dense": [0.001, 0.002, 0.004],
    "single": [0.001, 0.002, 0.004],
    "vote": [0.001, 0.002, 0.004],
    "adamw": [0.0015, 0.003, 0.006],
    "stream": [0.0015, 0.003, 0.006],
    "ef": [0.1, 0.35, 1.0],
}
TARGET = 2.85
SECONDARY = 2.65
SEED = 42
STEPS = 120


def tune(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    best = {}
    for name, grid in RATES.items():
        scores = []
        for index, lr in enumerate(grid):
            dest = folder / f"{name}-{index}.json"
            if not dest.exists():
                curve = run(name, lr, SEED, STEPS, development=True)
                with dest.open("x") as f:
                    json.dump(curve, f, allow_nan=False)
            curve = json.loads(dest.read_text())
            if (
                curve["lr"],
                curve["seed"],
                curve["steps"],
                curve["method"],
                curve["development"],
            ) != (lr, SEED, STEPS, name, True):
                raise ValueError(f"mismatched trial at {dest}")
            hit = first_hit(curve, TARGET)
            score = (hit or STEPS + 1, curve["rows"][-1]["validation"], lr)
            scores.append(score)
            print(name, lr, hit, round(score[1], 4), round(curve["local_seconds"], 1), flush=True)
        best[name] = min(scores)[-1]
    print("selected", best, flush=True)
    return best


if __name__ == "__main__":
    tune(ROOT / "results/dev")
