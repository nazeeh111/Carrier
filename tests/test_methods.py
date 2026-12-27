import numpy as np
import pytest
import torch

from bench.methods import Streaming, deflate, ef, exponents, inflate, q4, unexponents, uq4, vote
from bench.model import Config, Transformer, assign, flatten


@pytest.mark.parametrize("n", [1, 2, 7, 127, 128, 129, 1301])
def test_payloads(n):
    rng = np.random.default_rng(n)
    w = rng.integers(0, 2**32, size=n, dtype=np.uint32)
    x = torch.from_numpy(w.view("f"))
    for encode, decode in ((exponents, unexponents), (deflate, inflate)):
        assert torch.equal(decode(encode(x), n).view(torch.int32), x.view(torch.int32))
    v = torch.randn(n)
    p = q4(v)
    assert len(p) == 4 * ((n + 127) // 128) + (n + 1) // 2
    assert (uq4(p, n) - v).abs().max() <= v.abs().max() / 14 + 1e-6
    assert torch.equal(uq4(q4(torch.zeros(n)), n), torch.zeros(n))


def test_distinct_onebit_semantics():
    x, y = torch.tensor([3.0, -2.0, 0.0]), torch.tensor([-2.0, -2.0, 0.0])
    d, r = vote([x, y])
    assert d.tolist() == [0, -1, 0] and r[0].left == 1
    assert d[0] != (x + y).sign()[0]
    residual = [torch.zeros_like(x), torch.zeros_like(y)]
    mean, r = ef([x, y], residual)
    torch.testing.assert_close(mean + sum(residual) * 0.5, (x + y) * 0.5)
    assert r[0].left == 5


def test_streaming_delayed_and_staggered():
    import copy

    m = Transformer(Config(width=8, heads=2))
    models = [m, copy.deepcopy(m)]
    s = Streaming(models, period=4, delay=1)
    p = flatten(m)
    for i, v in enumerate(models):
        assign(v, p + (i + 1.0))
    for t in range(1, 4):
        assert not s.after_step(models, t)
    f = s.after_step(models, 4)
    assert f[0].active == len(p[s.fragments[0]])
    assert torch.equal(flatten(m), p + 1.0)
    assert not s.after_step(models, 5)
    assert not torch.equal(flatten(m), p + 1.0)
    assert torch.equal(flatten(m)[s.fragments[1]], (p + 1.0)[s.fragments[1]])
    assert s.after_step(models, 6)[0].active == len(p[s.fragments[1]])
