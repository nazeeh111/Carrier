"""Extract a single collective from a functional optimizer recurrence."""

from __future__ import annotations

import operator
from dataclasses import dataclass

import torch
from torch import fx

from . import protocol
from .compiler import _COMPARE, _METHODS, _PURE
from .plan import Plan


def sum_workers(x):
    """FX collective marker. Each invocation supplies one rank's local contribution."""
    if isinstance(x, fx.Proxy):
        return x.tracer.create_proxy("call_function", sum_workers, (x,), {})
    raise TypeError("sum_workers is a marker for carrier.compile_step")


def sign_momentum(parameter, previous, gradient, beta, lr):
    local = previous * beta + gradient
    direction = torch.sign(sum_workers(local))
    return parameter - direction * lr, local


@dataclass
class Step:
    before: fx.GraphModule
    after: fx.GraphModule
    plan: Plan
    reason: str

    def explain(self):
        return {
            "before": self.before.code,
            "after": self.after.code,
            "plan": self.plan.to_dict(),
            "reason": self.reason,
        }

    def pair(self, left, right, *, codec=None):
        a, b = self.before(*left), self.before(*right)
        x, y, trace = protocol.simulate(a, b, self.plan, codec)
        return self.after(*left, a, x), self.after(*right, b, y), trace

    def rank(self, *args, contract="", error=False, transport=None, codec=None):
        local = self.before(*args)
        peer, trace = protocol.distributed(
            local,
            self.plan,
            contract=self.before.code + self.after.code + contract,
            error=error,
            transport=transport,
            codec=codec,
        )
        return self.after(*args, local, peer), trace


def _observation(user, marker):
    if user.kwargs or not user.args or user.args[0] is not marker:
        return False
    if user.target in (torch.sign, "sign") and len(user.args) == 1:
        return True
    return (
        user.target in _COMPARE
        and len(user.args) == 2
        and type(user.args[1]) in (float, int)
        and user.args[1] == 0
    )


def compile_step(fn=sign_momentum, *, plan=None):
    """Slice a pure rank-local step at its single live sum_workers marker."""
    source = fx.symbolic_trace(fn)
    for node in source.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue
        if (
            (node.op != "call_method" or node.target not in _METHODS)
            and (node.op != "call_function" or node.target not in _PURE | {sum_workers})
            or "out" in node.kwargs
        ):
            raise TypeError(f"unsupported or impure FX operation {node.target}")
    source.graph.eliminate_dead_code()
    markers = [n for n in source.graph.nodes if n.target is sum_workers]
    if len(markers) != 1:
        raise ValueError("a step requires exactly one live sum_workers")
    marker = markers[0]
    msg = marker.args[0]
    if not isinstance(msg, fx.Node):
        raise TypeError("collective argument must be a tensor expression")
    compressed = all(_observation(u, marker) for u in marker.users)
    if not compressed:
        plan = Plan("dense")
        reason = "a live use needs the FP32 sum, including any state returned"
    elif plan is not None and plan.kind == "dense":
        reason = "explicit dense exchange"
    else:
        reason = "every live consumer factors through trichotomy"
        plan = plan or Plan()
    if plan.kind == "local":
        raise ValueError("cannot erase a live collective")

    prep = fx.Graph()
    post = fx.Graph()
    left = {}
    right = {}
    for node in source.graph.nodes:
        if node.op == "placeholder":
            if node.args:
                raise TypeError("step arguments must be positional without defaults")
            left[node] = prep.placeholder(node.target)
            right[node] = post.placeholder(node.target)
    local = post.placeholder("_carrier_message")
    incoming = post.placeholder("_carrier_received")
    right[msg] = local
    for node in source.graph.nodes:
        if node is marker:
            break
        if node not in left:
            left[node] = prep.node_copy(node, left.__getitem__)
    prep.output(left[msg])
    prep.eliminate_dead_code()
    for node in source.graph.nodes:
        if node in right:
            continue
        if node is marker:
            right[node] = (
                post.call_function(operator.add, (local, incoming))
                if plan.kind == "dense"
                else incoming
            )
        elif (
            plan.kind != "dense" and node.target in (torch.sign, "sign") and node.args[0] is marker
        ):
            right[node] = incoming
        else:
            right[node] = post.node_copy(node, right.__getitem__)
    post.eliminate_dead_code()
    prep.lint()
    post.lint()
    return Step(fx.GraphModule({}, prep), fx.GraphModule({}, post), plan, reason)
