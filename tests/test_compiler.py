import operator

import pytest
import torch

import carrier


def test_state_path_forces_dense_even_if_update_is_sign():
    def unsafe(x, y):
        z = x + y
        return torch.sign(z), (z.square(), x)

    program = carrier.compile(unsafe, plan=carrier.Plan.sign_first())
    assert program.plan.kind == "dense"
    a = torch.tensor([3.0, 5.0])
    b = torch.tensor([-2.0, 4.0])
    l, r, trace = program.pair(a, b)
    assert trace == [("dense", 2, 8, 8)]
    for own, other, actual in ((a, b, l), (b, a, r)):
        torch.testing.assert_close(actual, unsafe(own, other), rtol=0, atol=0)


def test_unused_peer_path_and_no_remote_use():
    def pure(x, y):
        _discarded = y.abs() + 1
        return (x + y).sign(), x, x + 1

    a, b = torch.randn(2, 20)
    s = carrier.compile(pure)
    assert s.plan.kind == "owner"
    torch.testing.assert_close(s.pair(a, b)[0], pure(a, b))
    q = carrier.compile(lambda x, y: (x, x.square()))
    assert q.plan.kind == "local" and not q.pair(a, b)[2]


@pytest.mark.parametrize(
    "op", [operator.gt, operator.lt, operator.ne, operator.eq, torch.ge, torch.le, torch.ne]
)
def test_rewrite_predicates(op):
    def combine(local, peer):
        z = torch.add(peer, local)
        return torch.where(op(z, 0), z.sign(), local), torch.sign(local + peer), local

    a, b = torch.randn(2, 20)
    b[:5] = -a[:5]
    s = carrier.compile(combine)
    assert s.plan.kind == "owner"
    for i, (x, y) in enumerate([(a, b), (b, a)]):
        torch.testing.assert_close(s.pair(a, b)[i], combine(x, y), atol=0, rtol=0)


def test_conservative_fallback_and_rejection():
    for fn in (
        lambda x, y: torch.sign(torch.add(x, y, alpha=2)),
        lambda x, y: torch.sign(x + y + 0.25),
        lambda x, y: (x + y) > 1.0,
        lambda x, y: y,
        lambda x, y: (x + y).sum().sign(),
    ):
        assert carrier.compile(fn).plan.kind == "dense"
    with pytest.raises(TypeError):
        carrier.compile(lambda x, y: y.add_(x))
    with pytest.raises(TypeError):
        carrier.compile(lambda x, y: torch.rand_like(y))
    with pytest.raises(TypeError):
        carrier.compile(lambda x, y, z: x + y + z)
    with pytest.raises(ValueError):
        carrier.compile(plan=carrier.Plan("local"))
