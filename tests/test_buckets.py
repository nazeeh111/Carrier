from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from queue import Queue

import pytest
import torch

from carrier.buckets import ScheduledCarrier
from carrier.plan import Plan
from carrier.schedule import Bucket, Schedule


class Endpoint:
    device = torch.device("cpu")

    def __init__(self, rank, queues):
        self.rank = rank
        self.queues = queues

    def exchange(self, buf, n):
        self.queues[1 - self.rank].put(buf.clone())
        received = self.queues[self.rank].get(timeout=45)
        assert len(received) == n
        return received


def bucket(lo, start, end, name):
    return Bucket(lo, lo + 1, start, end, 1.0, name, 1.0, 1.0)


@contextmanager
def pair(mismatch=False):
    ports = Queue(), Queue()
    profile = {
        "parameters": 9,
        "plans": {p.name: p.to_dict() for p in (Plan("dense"), Plan(), Plan.sign_first())},
    }
    opts = []
    models = []
    for rank in range(2):
        ps = [torch.nn.Parameter(torch.ones(i)) for i in (4, 5)]
        models.append(ps)
        jobs = (bucket(0, 4, 9, "tree-1"), bucket(1, 0, 4, "owner"))
        if rank and mismatch:
            jobs = (bucket(0, 0, 9, "dense"),)
        opts.append(
            ScheduledCarrier(
                ps,
                0.1,
                schedule=Schedule(jobs, 0, 0),
                profile=profile,
                transport=Endpoint(rank, ports),
            )
        )
    try:
        yield models, opts
    finally:
        for opt in opts:
            opt.close()


def run_both(opts, losses=None):
    with ThreadPoolExecutor(max_workers=2) as pool:
        if losses is not None:
            jobs = [pool.submit(opt.backward_step, loss) for opt, loss in zip(opts, losses)]
        else:
            jobs = [pool.submit(opt.step) for opt in opts]
    return jobs


def test_ready_pipeline_and_atomic_failure():
    with pair() as (models, opts):
        losses = []
        for rank, (x, y) in enumerate(models):
            losses.append((x * float(1 - 2 * rank)).sum() + (y * float(3 - 4 * rank)).sum())
        for job in run_both(opts, losses):
            job.result()
        for ps, opt in zip(models, opts):
            assert torch.equal(ps[0], torch.ones_like(ps[0]))
            assert torch.equal(ps[1], torch.full_like(ps[1], 0.9))
            assert len(opt.last_events) == 2
            assert opt.last_events[1]["start_us"] >= opt.last_events[0]["finish_us"]
            assert [x.name for x in opt.last_trace].count("preflight") == 2
        # Last bucket invalid on the second rank. Keep the first bucket's
        # successful proposal out of the live model and state on both sides.
        snapshots = [
            [opt.state[p]["momentum_buffer"].clone() for p in ps] for ps, opt in zip(models, opts)
        ]
        models[1][0].grad = None
        for job in run_both(opts):
            assert isinstance(job.exception(), ValueError)
        for ps, opt, saved in zip(models, opts, snapshots, strict=True):
            assert torch.equal(ps[1], torch.full_like(ps[1], 0.9))
            for p, s in zip(ps, saved):
                assert opt.state[p]["step"] == 1
                assert torch.equal(opt.state[p]["momentum_buffer"], s)


def test_schedule_disagreement_stops_after_first_header():
    with pair(mismatch=True) as (models, opts):
        for ps in models:
            for p in ps:
                p.grad = torch.ones_like(p)
        errors = [job.exception() for job in run_both(opts)]
        assert all(isinstance(e, ValueError) for e in errors)
        assert all(not opt.state for opt in opts)
        assert all(q.empty() for q in opts[0].transport.queues)


def test_partial_parameter_partition_rejected():
    schedule = Schedule((bucket(0, 2, 5, "owner"),), 0, 0)
    with pytest.raises(ValueError, match="complete parameters"):
        ScheduledCarrier(
            [torch.nn.Parameter(torch.randn(5))], 0.1, schedule=schedule, profile={"parameters": 5}
        )
