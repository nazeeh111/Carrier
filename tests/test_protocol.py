import itertools

import numpy as np
import pytest
import torch

from carrier import KernelCodec, Plan, Stage, bounds, compile, fit, sizes
from carrier.optimizer import momentum, update
from carrier.plan import MAX, keys


@pytest.fixture(scope="module")
def tree():
    a, b = np.random.default_rng(11).normal(size=(2, 5000)).astype("f")
    return fit(a, b, (1, 2, 4))


def bit_equal(a, b):
    assert torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def check(a, b, plan, codec=None):
    program = compile(plan=plan)
    l, r, trace = program.pair(a, b, codec=codec)
    want = torch.sign(a + b)
    bit_equal(l, want)
    bit_equal(r, want)
    assert trace == sizes(plan, a.numpy(), b.numpy())
    return trace


def test_edges_and_cancellation(tree, tmp_path):
    v = torch.tensor(
        [
            0,
            1,
            2,
            3,
            0x7FFFFE,
            0x7FFFFF,
            0x800000,
            0x800001,
            0x3F7FFFFF,
            0x3F800000,
            0x3F800001,
            MAX - 1,
            MAX,
        ],
        dtype=torch.int32,
    ).view(torch.float32)
    v = torch.cat([v, -v])
    a, b = torch.cartesian_prod(v, v).T
    for plan in (Plan("dense"), Plan(), Plan.sign_first(), tree):
        check(a, b, plan)
        if plan.kind != "dense":
            check(a, b, plan, KernelCodec(plan, "cpu", tmp_path))


def test_partial_digits_and_empty_owners(tree, tmp_path):
    rng = np.random.default_rng(77)
    x, y = rng.uniform(-3, 3, size=(2, 1001)).astype(np.float32)
    a, b = torch.from_numpy(x), torch.from_numpy(y)
    b[:50] = -a[:50]
    for plan in (Plan(), tree, fit(x, y, (8,))):
        code = KernelCodec(plan, "cpu", tmp_path)
        program = compile(plan=plan)
        for n in [*range(1, 23), 31, 32, 33, 65, 79, 97, 101, 1001]:
            expected = []
            actual = []
            out = program.pair(
                a[:n],
                b[:n],
                inspect=lambda _, x, y, t=expected: t.append(
                    (x.numpy().tobytes(), y.numpy().tobytes())
                ),
            )
            got = program.pair(
                a[:n],
                b[:n],
                codec=code,
                inspect=lambda _, x, y, t=actual: t.append(
                    (x.numpy().tobytes(), y.numpy().tobytes())
                ),
            )
            assert expected == actual
            assert out[2] == got[2]
            bit_equal(got[0], torch.sign(a[:n] + b[:n]))
            bit_equal(got[1], got[0])


def test_padding_and_short_circuit():
    p = Plan.sign_first()
    assert check(torch.ones(21), torch.ones(21), p) == [("digit1", 21, 3, 3)]
    t = check(torch.ones(21), -torch.ones(21), p)
    assert t[-1][1] == 21
    assert bounds(1)["interactive_lower"] == 34
    assert bounds(10)["owner"] == 336
    for n in [1, 2, 3, 7, 10, 999, 1000]:
        x = torch.randn(n)
        t = check(x, -x, Plan())
        assert 8 * sum(f.left + f.right for f in t) == bounds(n)["owner"]


def test_exhaustive_reduced_order_and_bound(tree):
    # Largest real rank partitions for strict comparisons and equality.
    for n in range(2, 9):
        i, j = np.indices((n, n))
        mats = [(i == j) * 1, (i < j) * 1, (i > j) * 1]
        assert sum(np.linalg.matrix_rank(m) for m in mats) == 3 * n - 2
        if n <= 4:
            assert (
                sum(
                    np.linalg.matrix_rank(np.kron(x, y))
                    for x, y in itertools.product(mats, repeat=2)
                )
                == (3 * n - 2) ** 2
            )
    x = torch.arange(-65, 66).float()
    a, b = torch.cartesian_prod(x, x).T
    check(a, b, tree)


def test_finite_domain_random_bits(tree):
    rng = np.random.default_rng(523)
    v = rng.integers(-MAX, MAX + 1, size=(2, 131073), dtype=np.int32)
    w = np.where(v < 0, (-v.astype(np.int64)) | (1 << 31), v).astype(np.uint32).view(np.float32)
    assert np.array_equal(keys(w), v)
    a, b = torch.from_numpy(w)
    b[::8] = -a[::8]
    check(a, b, tree)


def test_multistep_private_state(tree):
    g = torch.Generator().manual_seed(221)
    p = torch.randn(97, generator=g)
    copies = [p.clone(), p.clone()]
    base = torch.zeros(2, 97)
    states = torch.zeros_like(base)
    program = compile(plan=tree)
    for t in range(64):
        grads = torch.randn(2, 97, generator=g)
        grads[1, :9] = -grads[0, :9]
        grads[1, 10] = torch.nextafter(-grads[0, 10], torch.tensor(float("inf")))
        base = base * 0.9 + grads
        p = p - 0.002 * torch.sign(base[0] + base[1])
        for r in range(2):
            states[r] = momentum(states[r], grads[r], 0.9)
        a, b, _ = program.pair(*states)
        bit_equal(base, states)
        for r, d in enumerate([a, b]):
            copies[r] = update(copies[r], d, 0.002)
            bit_equal(copies[r], p)


def test_invalid_inputs_and_plans(tree):
    assert Plan.from_dict(tree.to_dict()) == tree
    for x in (torch.empty(0), torch.tensor([float("nan")]), torch.tensor([float("inf")])):
        with pytest.raises(ValueError):
            compile().pair(x, x)
    with pytest.raises(TypeError):
        compile().pair(torch.randn(1).half(), torch.randn(1))
    with pytest.raises(ValueError):
        compile().pair(torch.randn(2), torch.randn(3))
    for stages in (
        (Stage(1, (1,)), Stage(1, (0, 2, 3))),
        (Stage(1, (MAX + 2,)),),
        (Stage(2, (1, 0, 3)),),
        (Stage(1, ()),),
        (Stage(3, ()),),
    ):
        with pytest.raises(ValueError):
            Plan("tree", stages)


def test_grid_dp_matches_exhaustive_small_partition():
    x = np.array([0, 1, -1, 3, 0, -3, 2, 3, 3], np.float32)
    y = np.array([1, -1, 2, -3, 0, -1, -3, -2, -2], np.float32)
    plan = fit(x, y, (1, 1), grid=64)
    options = sorted(set(keys(x)) | set(-keys(y)) | {0, 1, -MAX, MAX + 1})

    def objective(p):
        t = sizes(p, x, y)
        return sum(n * (2 if k.startswith("digit") else 33.6) for k, n, _, _ in t if k != "trits")

    candidates = (
        Plan("tree", (Stage(1, (int(b),)), Stage(1, tuple(map(int, (a, b, c))))))
        for a, b, c in itertools.combinations_with_replacement(options, 3)
    )
    assert objective(plan) == pytest.approx(min(map(objective, candidates)))
