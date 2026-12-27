"""Rebuild the Markdown report, per-link decision table and figure from raw traces."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/study"
FORECAST = json.loads((STUDY / "forecast.json").read_text())
SEEDS = FORECAST["seeds"]
T = FORECAST["target"]
T2 = FORECAST["secondary"]
LINKS = {c["link"]["name"]: c for c in FORECAST["links"]}
with (STUDY / "scores.csv").open() as source:
    ROWS = {
        (r["link"], float(r["target"]), int(r["seed"]), r["method"]): r
        for r in csv.DictReader(source)
    }
NAMES = {
    "single": "One GPU · sign",
    "serial": "Serial shards",
    "adamw": "One GPU · AdamW",
    "dense": "Dense",
    "dense_scheduled": "Scheduled dense",
    "owner": "Owner",
    "exponents": "Exponent window",
    "deflate": "DEFLATE",
    "tree-1-1-1-1-1-1": "Six digits",
    "carrier_fused": "Carrier · one bucket",
    "carrier": "Carrier · time",
    "carrier_cost": "Carrier · cost",
    "vote": "One-bit vote",
    "ef": "EF sign",
    "stream": "Streaming DiLoCo",
}


def med(values):
    present = [v for v in values if v is not None]
    return median(present) if present else None


def rows(link, method, target=T):
    return [ROWS[link, target, i, method] for i in SEEDS]


def metric(link, method, field, target=T):
    return med(float(r[field]) if r["hit"] else None for r in rows(link, method, target))


def ratio(link, a, b, field="elapsed_us", target=T):
    return med(
        float(x[field]) / float(y[field]) if x["hit"] and y["hit"] else None
        for x, y in zip(rows(link, a, target), rows(link, b, target), strict=True)
    )


def decisions():
    for link, case in LINKS.items():
        t, m = case["options"]["time"], case["options"]["money"]
        for method in ("single", "serial", "adamw"):
            speed = ratio(link, method, "carrier")
            bill = ratio(link, "carrier_cost", method, "cost")
            p = t if method == "single" else t["vs_" + method]
            q = m if method == "single" else m["vs_" + method]
            prices = []
            for a, b in zip(rows(link, method), rows(link, "carrier_cost"), strict=True):
                room = float(a["cost"]) - float(b["payload"]) * case["link"]["egress_gb"] / 1e9
                prices.append(room * 3.6e9 / float(b["elapsed_us"]) - case["link"]["first_hour"])
            yield {
                "link": link,
                "reference": method,
                "forecast_speedup": p["speedup"],
                "paired_speedup": speed,
                "time_correct": int((speed > 1) == (p["speedup"] > 1)),
                "forecast_cost_ratio": q["cost_ratio"],
                "paired_cost_ratio": bill,
                "cost_correct": int((bill < 1) == (q["cost_ratio"] < 1)),
                "max_second_usd_per_hour": median(prices),
            }


def plot(dec):
    width = 980
    height = 696
    it = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 696" width="980" height="696" role="img" aria-labelledby="title desc">',
        '<title id="title">Carrier against a single full-batch sign worker</title>',
        '<desc id="desc">Median paired speedup on eighteen simulated links. Ten exceed one. Circles mark the frozen forecast.</desc>',
        f'<rect width="{width}" height="{height}" fill="#131217"/>',
        '<g font-family="system-ui, sans-serif" fill="#f5f5f6" font-size="15">',
    ]

    def label(x, y, s, color="#efeff0", anchor="start", size=15):
        it.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{s}</text>'
        )

    def line(a, b, c, d, color, sw=1):
        it.append(f'<path d="M{a} {b}L{c} {d}" stroke="{color}" stroke-width="{sw}" fill="none"/>')

    def px(r):
        return round(244 + r * 364, 1)

    label(32, 42, "Time to 2.85 nats per character", size=25)
    label(
        32,
        72,
        "Speedup over one full-batch sign worker · median of three paired runs",
        color="#b6b6bf",
    )
    label(946, 42, "Simulated links", color="#9ba0ac", anchor="end")
    for k in [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5]:
        line(px(k), 119, px(k), 621, "#abaab1" if k == 1 else "#2f2e35")
        label(px(k), 109, f"{k:g}×", anchor="middle", size=13, color="#c6c6ce")
    label(32, 109, "Profile", size=13, color="#c6c6ce")
    label(940, 109, "Replay", size=13, color="#c6c6ce", anchor="end")
    for pos, row in enumerate(dec):
        y = 134 + pos * 28
        replay = row["paired_speedup"]
        actual = px(replay)
        label(32, y + 5, row["link"])
        line(px(1), y, actual, y, "#64d8b9" if replay > 1 else "#8b8e9b", 7)
        it.append(
            f'<circle cx="{px(row["forecast_speedup"])}" cy="{y}" r="5" stroke="#f5f5f6" fill="#131217" stroke-width="1.5"/>'
        )
        label(940, y + 5, f"{replay:.3f}×", anchor="end")
    it.append('<circle cx="38" cy="663" r="5" stroke="#f5f5f6" fill="#131217" stroke-width="1.5"/>')
    label(54, 668, "Forecast", size=14)
    line(189, 663, 213, 663, "#64d8b9", 7)
    label(226, 668, "Faster with two", size=14)
    line(408, 663, 432, 663, "#8b8e9b", 7)
    label(445, 668, "Slower with two", size=14)
    label(940, 668, "1× = break-even", anchor="end", size=14, color="#b6b6bf")
    it.append("</g></svg>")
    (STUDY / "time.svg").write_text("\n".join(it) + "\n")


def report():
    draw = list(decisions())
    with (STUDY / "decisions.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(draw[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(draw)
    primary = [x for x in draw if x["reference"] == "single"]
    plot(primary)
    assert len(ROWS) == 1620
    out = []
    put = out.append
    put("# Carrier results")
    put(
        "Real transformer learning, software-checked messages and simulated accelerator time. "
        "GPU rates, bandwidth, overlap and prices are assumptions. None of the timings below are hardware measurements."
    )
    put(
        "At 2.85 nats per character the time-selected policy beat one full-batch sign worker on "
        f"**{sum(x['paired_speedup'] > 1 for x in primary)} of 18** links. The cost-selected policy saved money on "
        f"**{sum(x['paired_cost_ratio'] < 1 for x in primary)}**. If a change of optimizer is acceptable, other methods were faster."
    )
    put(
        "[Frozen forecast](https://github.com/nazeeh111/Carrier/blob/9e0588a21f6e4b55aacc3cb9907ce5b605188dfd/results/study/forecast.md) · "
        "[All 1,620 rows](study/scores.csv) · [Decisions and break-even prices](study/decisions.csv) · "
        "[Experimental design](../docs/study.md) · [Curves](study/curves) · [Traces](study/traces)"
    )
    put("![Paired speedup for all simulated links](study/time.svg)")
    put("## Prospective score")
    put(
        "Each decision uses the median of paired ratios across three seeds. A tie is no gain. "
        "Speedup divides one-device time by two-device time. Cost ratio divides the two-device bill by the one-device bill. "
        "Use the time plan for speed and the bill plan for cost."
    )
    table = [
        "| One-device reference | Faster, predicted / replay | Cheaper, predicted / replay | Time calls | Cost calls | Median absolute speedup error |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for base in ("single", "serial", "adamw"):
        group = [x for x in draw if x["reference"] == base]
        at = sum(d["forecast_speedup"] > 1 for d in group)
        bt = sum(d["paired_speedup"] > 1 for d in group)
        ac = sum(d["forecast_cost_ratio"] < 1 for d in group)
        bc = sum(d["paired_cost_ratio"] < 1 for d in group)
        err = median(abs(d["paired_speedup"] - d["forecast_speedup"]) for d in group)
        table.append(
            f"| {NAMES[base]} | {at} / {bt} | {ac} / {bc} | {sum(d['time_correct'] for d in group)}/18 | {sum(d['cost_correct'] for d in group)}/18 | {err:.3f}× |"
        )
    put("\n".join(table))
    for x in primary:
        if not x["time_correct"]:
            put(
                f"**Time miss on {x['link']}.** Predicted {x['forecast_speedup']:.4f}×, replayed {x['paired_speedup']:.4f}×. "
                "The sign of a small difference should be treated as uncertain."
            )
        if not x["cost_correct"]:
            put(
                f"**Cost miss on {x['link']}.** Predicted {x['forecast_cost_ratio']:.4f}×, replayed {x['paired_cost_ratio']:.4f}×. "
                f"The second GPU cost ${LINKS[x['link']]['link']['second_hour']:.2f}/h. Its median break-even rate in replay was ${x['max_second_usd_per_hour']:.4f}/h."
            )
    put(
        "Always choosing one full-batch sign worker for cost gets **18/18** here. "
        "The high raw cost accuracy is not evidence that this model identifies profitable links. "
        "Time predictions are also conditional on convergence. AdamW reached the target in 40 steps on every fresh seed, "
        "while the exact recurrence hit in 50, 100 and 50. The forecast used 50 and 100 respectively. "
        "The 18 links share the same three sets of gradients and a simulation family. They are not independent hardware trials."
    )
    put("## Where the advantage disappears")
    table = [
        "| Link | Gbit/s | µs one way | Forecast | Time vs one | Time vs scheduled dense | Bill vs one | Second GPU break-even |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for x in primary:
        name = x["link"]
        l = LINKS[name]["link"]
        rate = x["max_second_usd_per_hour"]
        cap = f"${rate:.3f}/h" if rate >= 0 else "None"
        table.append(
            f"| {name} | {l['gbps']} | {l['latency_us']} | {x['forecast_speedup']:.3f}× | {x['paired_speedup']:.3f}× | "
            f"{ratio(name, 'dense_scheduled', 'carrier'):.3f}× | {x['paired_cost_ratio']:.3f}× | {cap} |"
        )
    put("\n".join(table))
    put(
        "Break-even holds the cost-selected schedule and egress tariff fixed. “None” means that even a free second GPU would cost too much in first-device time or egress. "
        "The table is a set of scenarios, not a monotone bandwidth curve. Egress, latency and second-device price also vary."
    )
    put(
        "**Fast fabric.** On fabric400, sending dense values for late gradients is inexpensive. Codec and launch overhead make the time policy slightly slower than scheduled dense. "
        "**Narrow links.** On broadband200 the same policy substantially improves on dense, yet still loses to one device. "
        "**Long paths.** On wan100 the compiler selects dense exchange. Bandwidth cannot erase the round-trip dependency."
    )
    put("## Matched-loss comparisons")
    put(
        "Median wall time and bill over hits, in **ms / micro-USD**. A micro-USD is one millionth of a dollar. "
        "All 15 rules are shown at the primary target. Each target observation includes validation and charges the time of both workers. "
        "One-device controls pay for one device. Tiny totals assume continuous per-second billing without minimums."
    )
    example = ["fabric100", "campus5", "office1", "wan100", "broadband200"]
    table = [
        "| Method | Steps at 2.85 | Steps at 2.65 | " + " | ".join(example) + " |",
        "| --- | --- | --- |" + " ---: |" * len(example),
    ]

    def steps(method, target):
        return " / ".join(v["hit"] or "miss" for v in rows(example[0], method, target))

    for key, label in NAMES.items():
        values = [
            f"{metric(l, key, 'elapsed_us') / 1e3:.1f} / {metric(l, key, 'cost') * 1e6:.1f}"
            for l in example
        ]
        table.append(
            f"| {label} | {steps(key, T)} | {steps(key, T2)} | " + " | ".join(values) + " |"
        )
    put("\n".join(table))
    winners = Counter(min(NAMES, key=lambda k: metric(l, k, "elapsed_us")) for l in LINKS)
    put(
        "Lowest median time at 2.85 across the 18 links went to "
        + ", ".join(f"**{NAMES[k]}** on {v}" for k, v in winners.most_common())
        + ". These are winners among the tested configurations. Error feedback took 150 steps on seed 211, so a median alone understates variability."
    )
    put(
        "Steps are listed in seed order 107 / 211 / 307. A miss means no crossing by step 200. The CSV retains the actual cost and time spent on misses. "
        "The one-bit vote missed 2.65 on two seeds. Its one successful result at that target should not be ranked against three-run medians."
    )
    put("## Payload and state")
    table = [
        "| Full bucket | Mean aggregate bits per coordinate | Dense / payload |",
        "| --- | ---: | ---: |",
    ]
    traces = [
        json.loads(gzip.decompress((STUDY / f"curves/{i}-exact.json.gz").read_bytes()))
        for i in SEEDS
    ]
    for key in ("dense", "owner", "deflate", "exponents", "tree-1-2-2", "tree-1-1-1-1-1-1"):
        vals = [
            sum(a + b for _, _, a, b in r["frames"][key]) * 8 / c["parameters"]
            for c in traces
            for r in c["rows"]
        ]
        table.append(
            f"| {NAMES.get(key, 'Digits 1 · 2 · 2')} | {mean(vals):.3f} | {64 / mean(vals):.2f}× |"
        )
    put("\n".join(table))
    put(
        "Averages include every coordinate of all 600 steps and both directions, with padding. These figures exclude the 66-byte synchronous preflight, which is included in time and bill replay. "
        "The six-digit tree is a fixed codec. The time and bill policies may use different codecs and several buckets, including raw FP32."
    )
    put(
        "Each simulated rank computed exact packet answers on real momentum. Signs and proposed updates were compared bitwise before commit. "
        "Independent serial retraining reproduced 600/600 combined state digests and the complete validation curves. "
        "A separate [two-process run](pipe-107) using the public optimizer with a 1 · 2 · 2 tree reloaded at step 100. "
        "Both replicas matched the reference for 200 steps. Its post-commit audit exchanges are logged separately and are excluded from the projected schedule."
    )
    put("## Check these results")
    put(
        "```sh\npython scripts/verify_study.py\npython scripts/ptx_check.py\npython scripts/report.py\nnode lab/check.cjs\n```"
    )
    put(
        "See [the reproduction guide](../docs/study.md) for retraining and forecasting. "
        "The first check uses only the Python standard library. It independently recounts packet sizes, validation hits and charges. "
        "Open the compressed Chrome trace JSON in a local trace viewer to inspect the first twelve simulated steps."
    )
    (ROOT / "results/README.md").write_text("\n\n".join(out) + "\n")
    print("time winners", winners)
    print(*table, sep="\n")


if __name__ == "__main__":
    report()
