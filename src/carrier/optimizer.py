"""Two-rank FP32 optimizer. Each rank must save its own state_dict."""

from __future__ import annotations

import itertools

import torch

from .step import compile_step


def momentum(previous, gradient, beta):
    # Two distinct FP32 operations. No all-reduce or averaging of the state.
    return previous.mul(beta).add_(gradient)


def update(parameter, direction, lr):
    return parameter - direction.mul(lr)


class Carrier(torch.optim.Optimizer):
    def __init__(self, params, lr, beta=0.9, *, plan=None, transport=None):
        super().__init__(params, {"lr": lr, "beta": beta})
        self.program = compile_step(plan=plan)
        self.transport = transport
        self.last_trace = []
        self._check()

    def _check(self):
        if len(self.param_groups) != 1:
            raise ValueError("Carrier uses one parameter group")
        group = self.param_groups[0]
        if not 0 <= group["beta"] < 1 or not 0 < group["lr"] <= torch.finfo(torch.float32).max:
            raise ValueError("invalid beta or lr")
        params = group["params"]
        if not params or any(
            p.dtype != torch.float32
            or p.device != params[0].device
            or p.layout != torch.strided
            or not p.is_contiguous()
            or not p.numel()
            for p in params
        ):
            raise ValueError("need nonempty contiguous FP32 parameters on one device")
        # Reject aliasing so the order of in-place commit cannot affect the result.
        spans = sorted((p.data_ptr(), p.data_ptr() + 4 * p.numel()) for p in params)
        if any(b > c for (_, b), (c, _) in itertools.pairwise(spans)):
            raise ValueError("overlapping parameters")
        return group

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        group = self._check()
        params = group["params"]
        states = [self.state.get(p, {}) for p in params]
        lr, beta = float(group["lr"]), float(group["beta"])
        invalid = any(p.grad is None or p.grad.layout != torch.strided for p in params)
        parameter = torch.cat([p.detach().view(-1) for p in params])
        previous = torch.cat(
            [
                s["momentum_buffer"].view(-1)
                if "momentum_buffer" in s
                else torch.zeros_like(p).view(-1)
                for p, s in zip(params, states)
            ]
        )
        gradient = (
            torch.zeros_like(parameter)
            if invalid
            else torch.cat([p.grad.reshape(-1) for p in params])
        )
        contract = repr(
            (lr, beta, [tuple(p.shape) for p in params], [s.get("step", 0) for s in states])
        )
        (value, next_m), trace = self.program.rank(
            parameter,
            previous,
            gradient,
            beta,
            lr,
            contract=contract,
            error=invalid,
            transport=self.transport,
        )
        lengths = [p.numel() for p in params]
        for p, s, v, m in zip(
            params, states, value.split(lengths), next_m.split(lengths), strict=True
        ):
            p.copy_(v.view_as(p))
            self.state[p] = {"step": s.get("step", 0) + 1, "momentum_buffer": m.view_as(p)}
        self.last_trace = trace
        return loss
