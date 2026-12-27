import pytest
import torch

from carrier import Plan, compile_step, sum_workers
from carrier.cli import demo


def test_step():
    a, b = torch.randn(2, 3, 89)
    b[2, :21] = -a[2, :21]
    b[1, :21] = -a[1, :21]
    step = compile_step(plan=Plan.sign_first())
    x, y, t = step.pair((*a, 0.9, 0.1), (*b, 0.9, 0.1))
    m = a[1] * 0.9 + a[2]
    n = b[1] * 0.9 + b[2]
    d = (m + n).sign()
    torch.testing.assert_close(x, (a[0] - d * 0.1, m), atol=0, rtol=0)
    torch.testing.assert_close(y, (b[0] - d * 0.1, n), atol=0, rtol=0)
    assert t[0].name == "digit1"
    assert demo()["direction"] == [1, 0, 0, -1, 1]


def test_live_aggregate_in_state_disables_optimization():
    def fn(p, m, g):
        v = m * 0.8 + g
        z = sum_workers(v)
        return p - 0.1 * z.sign(), v, z.square()

    a, b = torch.randn(2, 3, 17)
    step = compile_step(fn, plan=Plan.sign_first())
    assert step.plan.kind == "dense"
    x, y, trace = step.pair(a, b)
    assert trace == [("dense", 17, 68, 68)]
    v, w = a[1] * 0.8 + a[2], b[1] * 0.8 + b[2]
    z = v + w
    for r, p, state in ((x, a[0], v), (y, b[0], w)):
        torch.testing.assert_close(r, (p - 0.1 * z.sign(), state, z.square()), rtol=0, atol=0)


def test_reject_second_sum_or_effect():
    for fn in (lambda x: sum_workers(x) + sum_workers(x + 1), lambda x: x + 1):
        with pytest.raises(ValueError):
            compile_step(fn)
    with pytest.raises(TypeError):
        compile_step(lambda x: sum_workers(x.add_(1)))


def test_zero_predicate_and_direct_message():
    def fn(x):
        z = sum_workers(x)
        return z > 0, z == 0, x

    x, y = torch.randn(2, 17)
    y[0:3] = -x[0:3]
    step = compile_step(fn)
    assert step.plan.kind == "owner"
    left, right, _ = step.pair((x,), (y,))
    torch.testing.assert_close(left, ((x + y) > 0, (x + y) == 0, x))
    torch.testing.assert_close(right, ((x + y) > 0, (x + y) == 0, y))
