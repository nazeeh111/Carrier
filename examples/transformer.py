"""Train two independent transformer workers through Carrier's public optimizer.

Run from a source checkout with python -m examples.transformer --pipes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from bench.execute import read_curve
from bench.model import ROOT, Config, Corpus, Transformer, backward, evaluate, flatten, seed_all
from bench.train import digest
from carrier import Carrier, Plan
from carrier.buckets import ScheduledCarrier
from carrier.pipes import launch
from carrier.schedule import Schedule


def worker(rank, transport, args):
    seed_all(args.seed)
    device = torch.device(args.device)
    cfg = Config()
    plan = Plan.from_dict(json.loads(args.plan.read_text()))

    def optimizer(model):
        if not args.link:
            return Carrier(model.parameters(), lr=0.001, beta=0.9, plan=plan, transport=transport)
        profile = json.loads((ROOT / "artifacts/profile.json").read_text())
        study = json.loads((ROOT / "results/study/forecast.json").read_text())
        case = next(x for x in study["links"] if x["link"]["name"] == args.link)
        schedule = Schedule.from_dict(case["options"]["time"]["schedule"])
        return ScheduledCarrier(
            model.parameters(), lr=0.001, schedule=schedule, profile=profile, transport=transport
        )

    data = Corpus(cfg, args.seed)
    net = Transformer(cfg).to(device)
    opt = optimizer(net)
    ref = read_curve(args.audit, args.seed, "serial") if args.audit else None
    if ref and (
        ref["lr"] != 0.001 or ref["steps"] < args.steps or ref["config"]["width"] != cfg.width
    ):
        raise ValueError("not the corresponding serial control")
    records = []
    valid = data.valid.to(device)
    initial = evaluate(net, valid)
    for i in range(1, args.steps + 1):
        if args.resume and i == args.resume + 1:
            # Reload from a real torch serialization, including the data cursor.
            tmp = io.BytesIO()
            torch.save(
                (net.state_dict(), opt.state_dict(), data.rng.get_state(), torch.get_rng_state()),
                tmp,
            )
            tmp.seek(0)
            if args.link:
                opt.close()
            weights, state, cursor, rng = torch.load(tmp, weights_only=True, map_location=device)
            net = Transformer(cfg).to(device)
            net.load_state_dict(weights)
            opt = optimizer(net)
            opt.load_state_dict(state)
            data.rng.set_state(cursor.cpu())
            torch.set_rng_state(rng.cpu())
        local = data.batch().chunk(2)[rank].to(device)
        if args.link:
            opt.backward_step(net.loss(local))
        else:
            backward(net, local)
            opt.step()
        packets = [list(r) for r in opt.last_trace]
        m = torch.cat([opt.state[p]["momentum_buffer"].flatten() for p in net.parameters()])
        if any(opt.state[p]["step"] != i for p in net.parameters()):
            raise AssertionError("bad local step counter")
        values = flatten(net)
        item = {
            "step": i,
            "frames": packets,
            "parameter_sha": digest(values.cpu()),
            "momentum_sha": digest(m.cpu()),
        }
        if args.link:
            item["events"] = opt.last_events
        if ref:
            # A separate post-commit instrumentation exchange. No training
            # operation consumes the result. Count its cost separately.
            remote = transport.exchange(m.view(torch.uint8), 4 * m.numel()).view(torch.float32)
            pair = (remote, m) if rank else (m, remote)
            item["oracle_send_bytes"] = m.numel() * 4
            item["state_sha"] = digest(values, *pair)
            if item["state_sha"] != ref["rows"][i - 1]["sha256"]:
                raise AssertionError(f"serial discrepancy at {rank=} {i=}")
        if i % 10 == 0 or i == args.steps:
            item["validation"] = evaluate(net, valid)
            if ref and i % 10 == 0 and item["validation"] != ref["rows"][i - 1]["validation"]:
                raise AssertionError("validation discrepancy")
        records.append(item)
    if args.link:
        opt.close()
    path = args.out / f"rank-{rank}.json"
    with path.open("x") as f:
        json.dump(
            {
                "seed": args.seed,
                "initial": initial,
                "backend": "pipes" if transport else dist.get_backend(),
                "device": args.device,
                "rank": rank,
                "resume": args.resume,
                "plan": {"scheduled": args.link} if args.link else plan.to_dict(),
                "serial_checked": bool(ref),
                "steps": records,
            },
            f,
            allow_nan=False,
        )
    print(
        rank, len(records), records[-1]["validation"], hashlib.sha256(path.read_bytes()).hexdigest()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pipes", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--resume", type=int, default=0, help="reload after this step")
    parser.add_argument("--audit", type=Path, help="CPU pipes only. Path to the study folder.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=ROOT / "artifacts/tree-1-2-2.json")
    parser.add_argument("--link", help="Execute a frozen gradient-ready time schedule by link name")
    args = parser.parse_args()
    if args.audit and not args.pipes:
        parser.error("the serial audit requires local pipes")
    if not 0 <= args.resume < args.steps:
        parser.error("resume step outside run")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.pipes:
        if args.device != "cpu":
            parser.error("pipes require CPU")
        if any(args.out.glob("rank-*.json")):
            parser.error("choose a fresh output directory")
        launch(worker, args, timeout=7200)
        a, b = [json.loads((args.out / f"rank-{i}.json").read_text()) for i in (0, 1)]
        for x, y in zip(a["steps"], b["steps"], strict=True):
            for field in ("parameter_sha", "frames", "validation", "state_sha"):
                if x.get(field) != y.get(field):
                    raise AssertionError(f"rank disagreement in {field}")
        print("replicas matched", len(a["steps"]), "updates")
    else:
        if args.device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
        try:
            worker(dist.get_rank(), None, args)
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
