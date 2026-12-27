"""Run the selected schedule in gradient-ready order on one communication lane."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import accumulate
from time import perf_counter_ns

import torch

from .optimizer import Carrier
from .plan import Plan
from .schedule import Schedule
from .step import compile_step


class ScheduledCarrier(Carrier):
    """An opt-in executor for whole-parameter schedules, with deferred commit.

    Use backward_step(loss) for one ordinary backward with no gradient
    transformations after accumulation. Use step() after your own backward
    for the same protocol without overlap. No parameter changes until the
    final bucket has returned and every rank preflight has succeeded.
    """

    def __init__(self, params, lr, *, schedule: Schedule, profile, beta=0.9, transport=None):
        super().__init__(params, lr, beta, transport=transport)
        self.schedule = schedule
        self._params = tuple(self.param_groups[0]["params"])
        edges = list(accumulate((p.numel() for p in self._params), initial=0))
        if profile["parameters"] != edges[-1] or any(not p.requires_grad for p in self._params):
            raise ValueError("schedule requires all trainable parameters in profile order")
        self._groups = []
        self._steps = []
        self._signature = []
        end = edges[-1]
        for bucket in schedule.buckets:
            if bucket.end != end or bucket.start not in edges or bucket.start >= end:
                raise ValueError("buckets must cover complete parameters in reverse order")
            group = self._params[edges.index(bucket.start) : edges.index(end)]
            p = Plan.from_dict(profile["plans"][bucket.name])
            if p.kind == "local" or p.name != bucket.name:
                raise ValueError("plan name mismatch")
            self._groups.append(group)
            self._steps.append(compile_step(plan=p))
            self._signature.append((bucket.start, end, p.to_dict()))
            end = bucket.start
        if end != 0:
            raise ValueError("incomplete schedule")
        self._lane = ThreadPoolExecutor(max_workers=1, thread_name_prefix="carrier")
        self._device = self._params[0].device
        self._stream = (
            torch.cuda.Stream(device=self._device) if self._device.type == "cuda" else None
        )
        self.last_events = []

    def close(self):
        self._lane.shutdown(wait=True)

    @torch.no_grad()
    def _propose(self, j, ready, events, contract, beta, lr, prior):
        # If the first preflight finds different bucket counts, no later job
        # may contact a peer that has already aborted the transaction.
        if prior is not None:
            prior.result()
        start = perf_counter_ns()
        group = self._groups[j]
        stream = self._stream
        with (
            torch.cuda.device(self._device) if stream is not None else nullcontext(),
            torch.cuda.stream(stream) if stream is not None else nullcontext(),
        ):
            if stream is not None:
                for event in events:
                    stream.wait_event(event)
            invalid = any(p.grad is None or p.grad.layout != torch.strided for p in group)
            params = torch.cat([p.view(-1) for p in group])
            gradients = (
                torch.zeros_like(params)
                if invalid
                else torch.cat([p.grad.reshape(-1) for p in group])
            )
            previous = []
            for p in group:
                m = self.state.get(p, {}).get("momentum_buffer")
                previous.append((torch.zeros_like(p) if m is None else m).view(-1))
            values, trace = self._steps[j].rank(
                params,
                torch.cat(previous),
                gradients,
                beta,
                lr,
                contract=contract,
                error=invalid,
                transport=self.transport,
            )
            if stream is not None:
                # The next bucket is data-dependent. Keep tensor lifetimes through
                # completion, including if a later rank preflight fails.
                stream.synchronize()
        return values, trace, (ready, start, perf_counter_ns())

    def _run(self, loss):
        group = self._check()
        if tuple(map(id, group["params"])) != tuple(map(id, self._params)):
            raise ValueError("parameter layout changed after compilation")
        lr, beta = float(group["lr"]), float(group["beta"])
        ids = [(tuple(p.shape), self.state.get(p, {}).get("step", 0)) for p in self._params]
        contract = repr((self._signature, lr, beta, ids))
        jobs = []
        handles = []
        counts = [len(ps) for ps in self._groups]
        signals = [[] for _ in counts]
        start = perf_counter_ns()

        def dispatch():
            while len(jobs) < len(counts) and counts[len(jobs)] == 0:
                j = len(jobs)
                jobs.append(
                    self._lane.submit(
                        self._propose,
                        j,
                        perf_counter_ns(),
                        signals[j],
                        contract,
                        beta,
                        lr,
                        jobs[-1] if jobs else None,
                    )
                )

        def on_ready(j):
            def hook(_):
                if self._stream is not None:
                    signals[j].append(torch.cuda.current_stream(self._device).record_event())
                counts[j] -= 1
                dispatch()

            return hook

        if loss is not None:
            self.zero_grad(set_to_none=True)
            try:
                for j, ps in enumerate(self._groups):
                    for p in ps:
                        handles.append(p.register_post_accumulate_grad_hook(on_ready(j)))
                loss.backward()
            finally:
                for h in handles:
                    h.remove()
        backward_end = perf_counter_ns()
        # Flush incomplete buckets as well. Missing gradients must produce an
        # invalid preflight at both endpoints, never a silently skipped P2P.
        for j in range(len(jobs), len(counts)):
            if self._stream is not None:
                signals[j].append(torch.cuda.current_stream(self._device).record_event())
            counts[j] = 0
        dispatch()
        # The final future depends on every earlier result, including exceptions.
        jobs[-1].result()
        results = [job.result() for job in jobs]
        self.last_trace = []
        self.last_events = []
        with torch.no_grad():
            for bucket, ps, ((value, momentum), trace, times) in zip(
                self.schedule.buckets, self._groups, results, strict=True
            ):
                sizes = [p.numel() for p in ps]
                for p, v, m in zip(ps, value.split(sizes), momentum.split(sizes), strict=True):
                    step = self.state.get(p, {}).get("step", 0)
                    p.copy_(v.view_as(p))
                    self.state[p] = {"step": step + 1, "momentum_buffer": m.view_as(p)}
                self.last_trace.extend(trace)
                self.last_events.append(
                    {
                        "bucket": bucket.key,
                        "dispatch_us": (times[0] - start) / 1000,
                        "start_us": (times[1] - start) / 1000,
                        "finish_us": (times[2] - start) / 1000,
                        "backward_end_us": (backward_end - start) / 1000,
                    }
                )
        return loss

    def backward_step(self, loss):
        """Clear old gradients, run backward with overlapped proposals, commit."""
        return self._run(loss)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._run(None)
        return loss
