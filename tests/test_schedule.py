import itertools
import json
from statistics import mean

import pytest

from bench.events import replay
from bench.freeze import calibration, verify
from bench.model import ROOT
from carrier.schedule import Link, Model, Schedule, choose, frontier


def test_dynamic_schedule_against_all_partitions():
    profile = json.loads((ROOT / "artifacts/profile.json").read_text())
    m = Model()
    allowed = ["dense", "owner", "tree-4"]
    link = Link("example", 13, 6, 1, 0.25, 0.01)
    got = frontier(profile, link, m, allow=allowed)
    groups = profile["groups"]
    candidates = []
    for mask in itertools.product([0, 1], repeat=3):
        ends = [i + 1 for i, v in enumerate(mask) if v] + [4]
        for names in itertools.product(allowed, repeat=len(ends)):
            t = v = lo = 0
            for hi, name in zip(ends, names, strict=True):
                trials = profile["profiles"][f"{lo}:{hi}:{name}"]
                times, volumes = zip(*(m.bucket(link, r) for r in trials))
                t = max(t, m.half * groups[hi - 1]["ready"]) + mean(times)
                v += mean(volumes)
                lo = hi
            candidates.append((t, v))
    assert min(candidates) == (got[0].finish, got[0].payload)
    best = min(link.cost(t, v) for t, v in candidates)
    cheap = choose(profile, link, m, objective="money", allow=allowed)
    assert link.cost(cheap.finish, cheap.payload) == pytest.approx(best)
    assert Schedule.from_dict(cheap.to_dict()) == cheap
    assert all(a.finish < b.finish and a.payload > b.payload for a, b in itertools.pairwise(got))


def test_simulation_stopping_and_billing():
    link = Link("test", 1, 10, 1, 0.5, 0.03)
    rows = [
        {"step": i, "frames": {"vote": [["vote", 800, 100, 100]]}, "validation": 3 - i * 0.25}
        for i in range(1, 4)
    ]
    out = replay(link, 22, {"rows": rows}, "vote", 2.6)
    assert out.hit == 2 and out.payload == 532 and out.framed > out.payload
    assert out.cost == pytest.approx(link.cost(out.elapsed_us, out.payload))
    slow = replay(Link("test", 0.001, 10), 22, {"rows": rows}, "vote", 2.6)
    assert slow.elapsed_us > out.elapsed_us
    miss = replay(link, 22, {"rows": rows}, "vote", 1.5)
    assert miss.hit is None and miss.elapsed_us > out.elapsed_us


def test_stream_overlap_credit_and_pending_transfer():
    rows = [
        {
            "step": i,
            "frames": {"stream": [["stream4", 500, 256, 256]] if i == 1 else []},
            "validation": 3 - i * 0.25,
        }
        for i in range(1, 4)
    ]
    slow = Link("delay", 1, 12000)
    visible = replay(slow, 987, {"rows": rows}, "stream", 2.0)
    assert visible.blocked_us > 0
    drained = replay(slow, 987, {"rows": rows}, "stream", 3.0)
    assert drained.hit == 1 and drained.blocked_us > 0
    assert drained.payload == 512
    fast = replay(Link("delay", 1, 1), 987, {"rows": rows}, "stream", 2.0)
    assert fast.blocked_us == 0


def test_forecast_guard(tmp_path):
    (tmp_path / "forecast.json").write_text("{}")
    (tmp_path / "forecast.sha256").write_text("different")
    with pytest.raises(ValueError, match="digest"):
        verify(tmp_path)
    model, probes = calibration()
    assert model.serialization > 0 and model.delay > 0 and len(probes) == 35
