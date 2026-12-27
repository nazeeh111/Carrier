"""A communication schedule compiler for a single ordered duplex lane."""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import mean


@dataclass(frozen=True)
class Link:
    name: str
    gbps: float
    latency_us: float
    first_hour: float = 1.0
    second_hour: float = 1.0
    egress_gb: float = 0.0

    def __post_init__(self):
        if (
            not self.name
            or self.gbps <= 0
            or self.first_hour <= 0
            or not all(
                isfinite(v) and v >= 0
                for v in (
                    self.gbps,
                    self.latency_us,
                    self.first_hour,
                    self.second_hour,
                    self.egress_gb,
                )
            )
        ):
            raise ValueError("invalid link")

    def cost(self, us, nbytes, workers=2):
        rate = self.first_hour + (self.second_hour if workers == 2 else 0)
        return us * rate / 3.6e9 + self.egress_gb * nbytes / 1e9


@dataclass(frozen=True)
class Model:
    """Times in microseconds. Decimal Gbit/s. Codec work is charged on both endpoints in parallel."""

    intercept: float = 2.0
    delay: float = 1.0
    serialization: float = 1.0
    launch: float = 3.0
    half: float = 970.0
    full: float = 1610.0
    validate: float = 5000.0

    def wire(self, link, a, b):
        return (
            self.intercept
            + self.delay * link.latency_us
            + self.serialization * max(a, b) * 0.008 / link.gbps
        )

    def codec(self, op, n):
        # Launches and effective nanoseconds per active element. Includes compaction.
        launches, ns = {
            "preflight": (2, 0.055),
            "dense": (1, 0.035),
            "words": (2, 0.06),
            "trits": (2, 0.06),
            "digit1": (4, 0.16),
            "digit2": (4, 0.17),
            "digit4": (4, 0.195),
            "digit8": (4, 0.24),
            "length": (1, 0),
            "exponents": (6, 0.35),
            "deflate": (4, 3.0),
            "vote": (2, 0.045),
            "ef": (4, 0.1),
            "stream4": (4, 0.12),
        }[op]
        return launches * self.launch + ns * n / 1000

    def bucket(self, link, frames):
        n = frames[0][1]
        messages = [("preflight", n, 33, 33), *frames]
        us = sum(self.codec(op, k) + self.wire(link, a, b) for op, k, a, b in messages)
        return us, sum(a + b for _, _, a, b in messages)


@dataclass(frozen=True)
class Bucket:
    lo: int
    hi: int
    start: int
    end: int
    ready: float
    name: str
    duration_us: float
    payload: float

    @property
    def key(self):
        return f"{self.lo}:{self.hi}:{self.name}"


@dataclass(frozen=True)
class Schedule:
    buckets: tuple[Bucket, ...]
    finish: float
    payload: float

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(Bucket(**b) for b in d["buckets"]), d["finish"], d["payload"])


def frontier(profile, link, model=Model(), *, allow=None, split=True):
    """Enumerate the exact time/byte Pareto frontier of contiguous bucketizations.

    A communication stream can advance while later layers finish backward. Keeping
    only the fastest prefix can lose the cheapest solution when the next bucket
    waits on compute. Dominance in *both* time and bytes is safe.
    """
    groups = profile["groups"]
    n = len(groups)
    if n == 0 or any(g["end"] <= g["start"] or not 0 <= g["ready"] <= 1 for g in groups):
        raise ValueError("invalid ready groups")
    if (
        groups[0]["end"] != profile["parameters"]
        or groups[-1]["start"] != 0
        or groups[-1]["ready"] != 1
        or any(
            a["start"] != b["end"] or a["ready"] > b["ready"] for a, b in itertools.pairwise(groups)
        )
    ):
        raise ValueError("groups must partition the tensor in reverse readiness order")
    names = list(profile["plans"]) if allow is None else list(allow)
    if not names:
        raise ValueError("empty schedule search")
    paths = [[Schedule((), 0, 0)]]
    for hi in range(1, n + 1):
        candidates = []
        for lo in range(hi) if split else [0]:
            g = groups[hi - 1]
            ready = g["ready"] * model.half
            for name in names:
                trials = profile["profiles"][f"{lo}:{hi}:{name}"]
                times, volumes = zip(*(model.bucket(link, r) for r in trials))
                b = Bucket(
                    lo,
                    hi,
                    g["start"],
                    groups[lo]["end"],
                    g["ready"],
                    name,
                    mean(times),
                    mean(volumes),
                )
                for prefix in paths[lo]:
                    finish = max(ready, prefix.finish) + b.duration_us
                    candidates.append(
                        Schedule(prefix.buckets + (b,), finish, prefix.payload + b.payload)
                    )
        kept = []
        for s in sorted(candidates, key=lambda x: (x.finish, x.payload, len(x.buckets))):
            if not kept or s.payload < kept[-1].payload:
                kept.append(s)
        paths.append(kept)
    return paths[-1]


def choose(profile, link, model=Model(), *, objective="time", **options):
    options = frontier(profile, link, model, **options)
    if objective == "time":
        return options[0]
    if objective == "money":
        return min(options, key=lambda s: link.cost(s.finish, s.payload))
    raise ValueError("objective must be time or money")
