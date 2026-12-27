"""Synthesize a sequence of ordered partitions for exact two-party comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import accumulate
from math import ceil, log2

import numpy as np

MAX = 0x7F7FFFFF  # largest finite magnitude bit pattern
VALUES = 2 * MAX + 1
OWNER_BITS = 32 + 8 / 5  # five ternary answers per byte


def bounds(n: int) -> dict[str, int | float]:
    """Worst-case bits, including an actual balanced two-round construction."""
    if n < 1:
        raise ValueError("positive dimension required")
    a, b = n // 2, n - n // 2
    return {
        "dimension": n,
        "interactive_lower": ceil(n * log2(3 * VALUES - 2)),
        "simultaneous_lower": 2 * ceil(n * log2(VALUES)),
        "owner": 32 * n + 8 * ((a + 4) // 5 + (b + 4) // 5),
        "dense": 64 * n,
    }


def keys(x: np.ndarray) -> np.ndarray:
    """Canonical order key. Bit operations also work with subnormals and signed zero."""
    if x.dtype != np.float32:
        raise TypeError("expected FP32")
    i = x.view(np.int32)
    mag = i & 0x7FFFFFFF
    if np.any(mag > MAX):
        raise ValueError("nonfinite operand")
    return np.where(i < 0, -mag, mag)


@dataclass(frozen=True)
class Stage:
    bits: int
    cuts: tuple[int, ...]

    def intervals(self) -> np.ndarray:
        return np.array((-MAX, *self.cuts, MAX + 1), dtype=np.int64)


@dataclass(frozen=True)
class Plan:
    """Each table refines its predecessor. Only the new path digits go on the wire."""

    kind: str = "owner"
    stages: tuple[Stage, ...] = ()

    def __post_init__(self):
        if self.kind not in ("owner", "dense", "tree", "local"):
            raise ValueError("unknown lowering")
        if bool(self.stages) != (self.kind == "tree"):
            raise ValueError("only tree plans use stages")
        prev = ()
        depth = 0
        for s in self.stages:
            if s.bits not in (1, 2, 4, 8):
                raise ValueError("digits must divide a byte")
            depth += s.bits
            if depth > 12 or len(s.cuts) != 2**depth - 1:
                raise ValueError("invalid tree width")
            if any(type(x) is not int or x < -MAX or x > MAX + 1 for x in s.cuts):
                raise ValueError("invalid boundary")
            if tuple(sorted(s.cuts)) != s.cuts or s.cuts[(1 << s.bits) - 1 :: 1 << s.bits] != prev:
                raise ValueError("partitions must be sorted and nested")
            prev = s.cuts

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, spec):
        return cls(spec["kind"], tuple(Stage(s["bits"], tuple(s["cuts"])) for s in spec["stages"]))

    @property
    def name(self):
        return self.kind + "".join(f"-{s.bits}" for s in self.stages)

    @classmethod
    def sign_first(cls):
        return cls("tree", (Stage(1, (0,)),))


def fit(
    left: np.ndarray,
    right: np.ndarray,
    widths: tuple[int, ...] = (1, 2, 2),
    grid: int = 64,
) -> Plan:
    """Minimize empirical payload on a finite threshold grid by interval DP.

    Inputs are paired local momenta. Each column must be a genuine pair. A split
    removes exactly those pairs that straddle it. All ties in non-singleton
    intervals eventually reach the lossless owner exchange.
    """
    if left.size == 0 or left.shape != right.shape:
        raise ValueError("need aligned nonempty calibration samples")
    if not widths or any(w not in (1, 2, 4, 8) for w in widths) or sum(widths) > 12:
        raise ValueError("invalid digit schedule")
    if not 2 <= grid <= 256:
        raise ValueError("grid must be in [2, 256]")
    x, y = keys(left).ravel(), -keys(right).ravel()
    data = np.concatenate((x, y))
    pivots = np.quantile(data, np.arange(1, grid) / grid, method="nearest")
    cuts = np.unique(np.r_[-MAX, 0, 1, pivots.astype(np.int64), MAX + 1])
    m = cuts.size
    i, j = np.searchsorted(cuts, (x, y), side="right") - 1
    hist = np.bincount(i * (m - 1) + j, minlength=(m - 1) ** 2).reshape(m - 1, m - 1)
    p = np.pad(hist.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    # mass[a,b] counts pairs with both endpoints in [cuts[a], cuts[b]).
    diag = p.diagonal()
    mass = np.triu(diag[:, None] + diag[None, :] - p - p.T, 1)
    mass[cuts[None, :] - cuts[:, None] == 1] = 0  # forced equality
    levels = list(accumulate(widths))
    charges = dict(zip([0, *levels[:-1]], (2 * w for w in widths), strict=True))
    cost = mass * OWNER_BITS
    choices = []
    for d in reversed(range(sum(widths))):
        # Permit empty branches (duplicate boundary). Restrict splits to [a,b].
        both = cost[:, :, None] + cost[None, :, :]
        both[np.tril_indices(m, -1)] = np.inf
        both = np.where(np.triu(np.ones((m, m), bool))[None, :, :], both, np.inf)
        split = both.argmin(1)
        choices.append(split)
        cost = np.triu(both.min(1) + charges.get(d, 0) * mass)
    parts = [(0, m - 1)]
    stages = []
    for depth, split in enumerate(reversed(choices), 1):
        parts = [pair for a, b in parts for pair in ((a, split[a, b]), (split[a, b], b))]
        if depth in levels:
            stages.append(Stage(widths[len(stages)], tuple(int(cuts[b]) for _, b in parts[:-1])))
    return Plan("tree", tuple(stages))


def sizes(plan: Plan, left: np.ndarray, right: np.ndarray):
    """Exact schedule simulator. Counts per-direction payload after byte padding."""
    x, y = keys(left).ravel(), -keys(right).ravel()
    n = x.size
    if n != y.size or not n:
        raise ValueError("need paired nonempty operands")
    if plan.kind == "local":
        return []
    if plan.kind == "dense":
        return [("dense", n, 4 * n, 4 * n)]
    result = []
    for s in plan.stages:
        b = (n * s.bits + 7) // 8
        result.append((f"digit{s.bits}", n, b, b))
        c = s.intervals()
        a, other = np.searchsorted(c, (x, y), side="right") - 1
        keep = (a == other) & (np.diff(c)[a] > 1)
        x, y = x[keep], y[keep]
        n = x.size
        if not n:
            return result
    a = n // 2
    b = n - a
    return [*result, ("words", n, 4 * a, 4 * b), ("trits", n, (b + 4) // 5, (a + 4) // 5)]
