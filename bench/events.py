"""A stochastic event simulation. Does not call the predictor or its cost functions."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Outcome:
    elapsed_us: float
    cost: float
    payload: int
    framed: int
    blocked_us: float
    hit: int | None


class Channel:
    """Serializes each direction independently, then joins the round.

    Adds small frames, per-link derating, a two-state congestion process, DMA,
    and sparse retry stalls. No stream uses the predictor's fitted parameters.
    """

    def __init__(self, link, seed):
        self.link = link
        site = random.Random("site/" + link.name)
        self.rate = [link.gbps * site.uniform(0.84, 0.995) for _ in range(2)]
        self.mtu = site.choice([1448, 4096, 8960])
        self.delay = link.latency_us * site.uniform(0.96, 1.10)
        self.rng = random.Random(f"channel/{link.name}/{seed}")
        self.busy = False

    def duplex(self, x, y):
        rng = self.rng
        self.busy = rng.random() < (0.65 if self.busy else 0.04)
        delay = self.delay * (1 + rng.expovariate(35))
        tails = []
        total = 0
        for n, gb in zip((x, y), self.rate):
            if not n:
                tails.append(0)
                continue
            count = math.ceil(n / self.mtu)
            wire = n + count * 78
            total += wire
            # Packet train with line-rate serialization, DMA limit and jitter.
            line = gb * 1e9 / 8 * (rng.uniform(0.55, 0.85) if self.busy else 1)
            service = wire / min(45e9, line) * 1e6
            if rng.random() < 1 - (1 - 0.00003) ** count:
                service += 2 * delay + 20
            tails.append(service + delay + 1.8 + rng.expovariate(2))
        return max(tails), total


# A separate launch/throughput table drives the replay. Terms are microseconds
# per invocation and effective nanoseconds per element on the critical rank.
DEVICE = {
    "preflight": (7, 0.065),
    "dense": (3.5, 0.034),
    "words": (6.8, 0.076),
    "trits": (6.6, 0.079),
    "digit1": (14, 0.175),
    "digit2": (15, 0.2),
    "digit4": (15, 0.23),
    "digit8": (16, 0.28),
    "length": (3, 0.012),
    "deflate": (18, 3.6),
    "exponents": (21, 0.4),
    "vote": (7.4, 0.05),
    "ef": (13, 0.12),
    "stream4": (14, 0.145),
}


def replay(link, seed, curve, method, target, schedule=None, *, timeline=None, delay=2):
    """Use physical packet counts and readiness dependency edges from a frozen plan.

    A step includes all syncs except an in-flight Streaming DiLoCo fragment.
    Validation runs on each replica concurrently. Charge through the first
    scheduled validation at target or the last observed step on a miss.
    """
    channel = Channel(link, seed)
    rng = random.Random(f"compute/{seed}")
    codec_rng = random.Random(f"codec/{seed}/{link.name}")
    single = method in ("serial", "single", "adamw")
    now = 0.0
    payload = framed = 0
    blocked = 0.0
    pending = {}
    hit = None

    def event(name, lane, start, stop, **args):
        if timeline is not None and stop > start:
            timeline.append(
                {
                    "name": name,
                    "ph": "X",
                    "pid": 1,
                    "tid": lane,
                    "ts": round(start, 4),
                    "dur": round(stop - start, 4),
                    "args": args,
                }
            )

    def exchange(frames, t, step, bucket, *, check=True):
        nonlocal payload, framed
        stream = [("preflight", frames[0][1], 33, 33), *frames] if check else frames
        for op, n, a, b in stream:
            fixed, ns = DEVICE[op]
            codec = (fixed + ns * n / 1000) * codec_rng.uniform(0.94, 1.12)
            event(op + " codec", "codec", t, t + codec, step=step, bucket=bucket, active=n)
            t += codec
            duration, traffic = channel.duplex(a, b)
            event(
                op,
                "link",
                t,
                t + duration,
                step=step,
                bucket=bucket,
                left=a,
                right=b,
                framed=traffic,
            )
            t += duration
            payload += a + b
            framed += traffic
        return t

    def validation(t, step):
        end = t + 5100 * rng.uniform(0.97, 1.04)
        event("validation", "model", t, end, step=step)
        return end

    now = validation(now, 0)
    for row in curve["rows"]:
        step = row["step"]
        start = now
        # Conditional on identical models, data and seeds, no link affects learning.
        workers = 1 if single else 2
        jit = max(rng.lognormvariate(0, 0.035) for _ in range(workers))
        duration = (
            {"serial": 1935.0, "single": 1620.0, "adamw": 1650.0, "stream": 1000.0}.get(
                method, 967.0
            )
        ) * jit
        now = start + duration
        event("forward + backward", "model", start, now, step=step)
        if single:
            pass
        elif method == "stream":
            frames = row["frames"]["stream"]
            if frames:
                pending[step + delay] = exchange(frames, now, step, "fragment", check=False)
            if step in pending:
                finish = pending.pop(step)
                blocked += max(finish - now, 0)
                now = max(now, finish) + 18.0
        else:
            if schedule is None:
                jobs = [(1.0, method, row["frames"][method])]
            else:
                jobs = [(b.ready, b.key, row["frames"][b.key]) for b in schedule.buckets]
            lane = start
            for ready, name, frames in jobs:
                # Release-time noise for early gradients. Last bucket needs all of backward.
                r = 1.0 if ready == 1.0 else min(1.0, max(0.0, ready + codec_rng.gauss(0, 0.035)))
                lane = exchange(frames, max(lane, start + r * duration), step, name)
            # Compute/communication contention during overlap.
            penalty = 0 if len(jobs) == 1 else 0.045 * (1 - jobs[0][0]) * duration
            blocked += max(lane - now, 0) + penalty
            now = max(now, lane) + penalty
        if "validation" in row:
            now = validation(now, step)
            if row["validation"] <= target:
                hit = step
                break
    # Charge the complete last dispatched transfer, without applying it early.
    if pending:
        finish = max(pending.values())
        blocked += max(finish - now, 0)
        now = max(now, finish)
    price = link.first_hour + (0 if single else link.second_hour)
    cost = price * now / 3_600_000_000 + payload * link.egress_gb / 1_000_000_000
    return Outcome(now, cost, payload, framed, blocked, hit)
