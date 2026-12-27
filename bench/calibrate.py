"""Learn threshold tables and a readiness profile without any test links or text."""

from __future__ import annotations

import json
import time

import numpy as np

import carrier
from carrier.plan import Plan, sizes

from .model import ROOT, Config, Corpus, Transformer, backward, seed_all
from .train import run

WIDTHS = [
    (1,),
    (2,),
    (4,),
    (8,),
    (1, 1),
    (1, 2),
    (2, 2),
    (4, 2),
    (1, 2, 2),
    (2, 2, 2),
    (1, 1, 2, 2),
    (1,) * 6,
]
PILOT = 314159


def groups(model):
    labels = ["head", "second", "first", "embed"]

    def index(name):
        if name.startswith(("norm.", "head.")):
            return 0
        if name.startswith("blocks.1."):
            return 1
        return 2 if name.startswith("blocks.0.") else 3

    order = [index(name) for name, _ in model.named_parameters()]
    assert order == sorted(order, reverse=True)
    n = sum(p.numel() for p in model.parameters())
    spans = []
    for i, label in enumerate(labels):
        size = sum(p.numel() for name, p in model.named_parameters() if index(name) == i)
        spans.append({"group": label, "start": n - size, "end": n})
        n -= size
    return spans, index


def probe(cfg):
    # Hooks are only for timing the pilot. They never modify live gradients.
    seed_all(PILOT)
    net = Transformer(cfg)
    data = Corpus(cfg, PILOT, development=True)
    spans, index = groups(net)
    arrivals = {}

    def hook(i):
        def record(grad):
            arrivals[i] = time.perf_counter()

        return record

    handles = [p.register_hook(hook(index(name))) for name, p in net.named_parameters()]
    probes = []
    for _ in range(13):
        x = data.batch()[: cfg.local_batch]
        arrivals.clear()
        start = time.perf_counter()
        backward(net, x)
        end = time.perf_counter()
        probes.append([(arrivals[i] - start) / (end - start) for i in range(len(spans))])
    for h in handles:
        h.remove()
    median = np.median(probes[2:], axis=0)
    for g, t in zip(spans, np.maximum.accumulate(median), strict=True):
        g["ready"] = round(float(t), 5)
    spans[-1]["ready"] = 1.0
    return spans, probes[2:]


def collect(folder, lr):
    folder.mkdir(exist_ok=True, parents=True)
    pilot = folder / "pilot.json"
    raw = folder / "pilot.npz"
    if pilot.exists() and raw.exists():
        study = json.loads(pilot.read_text())
        if study["curve"]["lr"] != lr:
            raise ValueError("pilot rate changed")
        return study, np.load(raw)["samples"]
    cfg = Config()
    groups, times = probe(cfg)
    captures = []

    def capture(step, states):
        if step == 1 or step % 5 == 0:
            captures.append(np.stack([m.numpy() for m in states]))

    curve = run("dense", lr, PILOT, 120, development=True, observer=capture)
    samples = np.stack(captures)
    np.savez(raw, samples=samples)
    study = {"groups": groups, "readiness_probes": times, "curve": curve}
    pilot.write_text(json.dumps(study, allow_nan=False))
    return study, samples


def generate(study, samples, folder):
    # Fit on even snapshots, estimate traffic on odd snapshots.
    rng = np.random.default_rng(59)
    idx = np.sort(rng.choice(samples.shape[-1], 4096, replace=False))
    fit_data = samples[::2][:, :, idx]
    np.savez_compressed(
        folder / "calibration.npz",
        left=fit_data[:, 0],
        right=fit_data[:, 1],
        sample=samples[1],
        later=samples[-1],
    )
    plans = [Plan("dense"), Plan()] + [
        carrier.fit(fit_data[:, 0], fit_data[:, 1], w) for w in WIDTHS
    ]
    tables = {p.name: p.to_dict() for p in plans}
    profiles = {}
    groups = study["groups"]
    for lo in range(len(groups)):
        for hi in range(lo + 1, len(groups) + 1):
            sl = slice(groups[hi - 1]["start"], groups[lo]["end"])
            for plan in plans:
                frames = [sizes(plan, a[sl], b[sl]) for a, b in samples[1::2]]
                profiles[f"{lo}:{hi}:{plan.name}"] = frames
    report = {
        "groups": groups,
        "profiles": profiles,
        "plans": tables,
        "readiness_probes": study["readiness_probes"],
        "pilot_seed": PILOT,
        "lr": study["curve"]["lr"],
        "parameters": study["curve"]["parameters"],
    }
    (folder / "profile.json").write_text(json.dumps(report, separators=(",", ":")))
    return report


if __name__ == "__main__":
    work = ROOT / "work/pilot"
    trials = [json.loads((ROOT / f"results/dev/dense-{i}.json").read_text()) for i in range(3)]
    from .train import first_hit
    from .tune import TARGET

    rate = min(
        trials, key=lambda r: (first_hit(r, TARGET) or 121, r["rows"][-1]["validation"], r["lr"])
    )["lr"]
    study, samples = collect(work, rate)
    print("pilot", study["groups"], samples.shape, flush=True)
    report = generate(study, samples, ROOT / "artifacts")
    for name in report["plans"]:
        traces = report["profiles"][f"0:4:{name}"]
        print(
            name,
            round(
                np.mean([sum(a + b for _, _, a, b in t) for t in traces]) * 8 / samples.shape[-1], 4
            ),
        )
