"""A small FX compiler for a two-operand, pure optimizer communication boundary."""

from __future__ import annotations

import operator
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import fx

from . import protocol
from .plan import Plan


def sign_sum(local, peer):
    return torch.sign(local + peer)


# A deliberate whitelist. In particular, random, in-place and out= operations
# would make ordinary backward liveness insufficient.
_PURE = {
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.neg,
    operator.lt,
    operator.gt,
    operator.le,
    operator.ge,
    operator.eq,
    operator.ne,
    torch.add,
    torch.sub,
    torch.mul,
    torch.div,
    torch.neg,
    torch.abs,
    torch.sign,
    torch.lt,
    torch.gt,
    torch.le,
    torch.ge,
    torch.eq,
    torch.ne,
    torch.square,
    torch.where,
    torch.clamp,
    torch.relu,
    torch.sum,
}
_METHODS = {
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "abs",
    "sign",
    "square",
    "sum",
    "clamp",
    "lt",
    "gt",
    "le",
    "ge",
    "eq",
    "ne",
    "relu",
}
_COMPARE = {
    operator.gt,
    operator.lt,
    operator.ge,
    operator.le,
    operator.ne,
    operator.eq,
    torch.gt,
    torch.lt,
    torch.ge,
    torch.le,
    torch.ne,
    torch.eq,
    "lt",
    "gt",
    "le",
    "ge",
    "eq",
    "ne",
}


def _is_sum(node, local, peer):
    return (
        isinstance(node, fx.Node)
        and node.target in (operator.add, torch.add, "add")
        and node.args in ((local, peer), (peer, local))
        and not node.kwargs
    )


@dataclass
class Program:
    source: fx.GraphModule
    residual: fx.GraphModule
    plan: Plan
    reason: str

    def explain(self):
        return {
            "plan": self.plan.to_dict(),
            "reason": self.reason,
            "original": self.source.code,
            "residual": self.residual.code,
        }

    def pair(self, a, b, *, codec=None, inspect=None):
        x, y, trace = protocol.simulate(a, b, self.plan, codec, inspect=inspect)
        return self.residual(a, x), self.residual(b, y), trace

    def rank(self, local, *, contract="", error=False, codec=None, transport=None):
        other, trace = protocol.distributed(
            local,
            self.plan,
            contract=self.source.code + contract,
            error=error,
            codec=codec,
            transport=transport,
        )
        return self.residual(local, other), trace


def compile(combine: Callable = sign_sum, *, plan: Plan | None = None) -> Program:
    """Compile all returned values, including state. Trace trusted, pure functions only."""
    source = fx.symbolic_trace(combine)
    graph = source.graph
    inputs = [x for x in graph.nodes if x.op == "placeholder"]
    if len(inputs) != 2:
        raise TypeError("expected combine(local, peer)")
    local, peer = inputs
    for n in graph.nodes:
        if n.op in ("placeholder", "output"):
            continue
        if (
            not (
                (n.op == "call_method" and n.target in _METHODS)
                or (n.op == "call_function" and n.target in _PURE)
            )
            or "out" in n.kwargs
        ):
            raise TypeError(f"unsupported or impure FX operation {n.target}")
    graph.eliminate_dead_code()
    source.recompile()
    if not peer.users:
        return Program(source, source, Plan("local"), "no live use of peer")
    if plan is not None and plan.kind == "dense":
        return Program(source, source, plan, "explicit dense exchange")
    # Replace observations whose complete value is a function of trichotomy.
    # If *any* path from peer remains live after the cut, retain the original.
    out = fx.Graph()
    a = out.placeholder("local")
    d = out.placeholder("direction")
    # A temporary placeholder detects uncaptured live uses, including state.
    raw = out.placeholder("raw_peer")
    env = {local: a, peer: raw}
    for n in graph.nodes:
        if n in env:
            continue
        if (
            n.target in (torch.sign, "sign")
            and len(n.args) == 1
            and not n.kwargs
            and _is_sum(n.args[0], local, peer)
        ):
            env[n] = d
        elif (
            n.target in _COMPARE
            and len(n.args) == 2
            and not n.kwargs
            and _is_sum(n.args[0], local, peer)
            and type(n.args[1]) in (int, float)
            and n.args[1] == 0
        ):
            env[n] = out.create_node(n.op, n.target, (d, 0), {})
        else:
            env[n] = out.node_copy(n, lambda node: env[node])
    out.eliminate_dead_code()
    if raw.users:
        return Program(
            source, source, Plan("dense"), "live peer magnitude or unsupported observation"
        )
    if plan is not None and plan.kind == "local":
        raise ValueError("cannot omit all communication for a live comparison")
    out.erase_node(raw)
    out.lint()
    return Program(
        source,
        fx.GraphModule({}, out),
        plan or Plan(),
        "all live peer uses factor through sign(local + peer)",
    )
