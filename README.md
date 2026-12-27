# Carrier

**Which bits of an optimizer update need to cross the wire?**

Carrier traces a PyTorch optimizer step, finds what the other worker actually needs and generates a communication protocol and CUDA C++ kernels. It starts with two workers that keep private FP32 momentum and take the sign of their sum.

If one worker has +3 and the other has −2, a sign vote ties. Carrier returns +1. If the values are +2 and −2, it returns zero. If a later step needs the magnitude of the sum, the compiler keeps dense exchange.

**Research prototype** · Two ranks · CPU tests and real transformer learning curves · Simulated links and accelerator costs · [PTX checked offline](artifacts/ptx) · GPU execution unverified

[Download 0.1.0](downloads/v0.1.0) · [Results](results/README.md) · [Link Lab](lab/README.md) · [Theory](docs/theory.md) · [Lean proof](formal/LowerBound.lean) · [Compiler](docs/compiler.md) · [Research](docs/related-work.md) · [Benchmark design](docs/study.md) · [License](LICENSE)

## The result

Across **600 transformer steps**, the tested protocols matched dense exchange on every sign, parameter update and private momentum. [Two independent processes](results/pipe-107) repeated 200 steps with a checkpoint reload. The smallest fixed tree averaged **5.07 instead of 64 payload bits per coordinate** across both directions.

At matched loss on 18 simulated links the time-selected schedule beat a single full-batch sign worker on **10** links. The cost-selected schedule saved money on **none**. The [public forecast](https://github.com/nazeeh111/Carrier/blob/9e0588a21f6e4b55aacc3cb9907ce5b605188dfd/results/study/forecast.md) got 17 of 18 decisions right for each objective. Always choosing one device for cost would have scored 18/18.

![Time to validation target on 18 simulated links](results/study/time.svg)

When changing the update rule was allowed, error feedback had the lowest median time on 12 links, Streaming DiLoCo on four and single-device AdamW on two. See [all controls, failures and prices](results/README.md), [raw scores](results/study/scores.csv) and [traces](results/study/traces). The timing model has no physical GPU calibration.

Try the [offline Link Lab](lab/README.md) to change the bandwidth, latency and price. Inspect the [cancellation sweep](results/stress) for a case where the tree expands to 45.56 bits per coordinate and the two-round owner plan wins.

## Try the cancellation check

Use Python 3.11 or later and a PyTorch-supported platform. Run in a fresh environment.

```sh
git clone https://github.com/nazeeh111/Carrier.git
cd Carrier
python -m pip install -e '.[dev]'
carrier demo
python examples/two_rank.py --pipes
```

The demo returns `[1, 0, 0, -1, 1]` and reports that saving the sum selects dense exchange. The two-process example verifies private momentum, reloads a checkpoint at step six and rejects a bad gradient on one rank. It uses anonymous pipes on one machine.

## Compile a step

```python
import torch
import carrier

def step(p, m, g, beta, lr):
    local = m * beta + g
    direction = carrier.sum_workers(local).sign()
    return p - direction * lr, local

program = carrier.compile_step(step, plan=carrier.Plan.sign_first())
zero = torch.zeros(3)
left = (zero, zero, torch.tensor([3., 2., -1.]), .9, .01)
right = (zero, zero, torch.tensor([-2., -2., -4.]), .9, .01)
(a, m0), (b, m1), trace = program.pair(left, right)
assert torch.equal(a, b)
print(a, trace)
```

The marker identifies a worker sum. FX checks every live consumer, including returned state. Sign and zero predicates need only a three-way comparison. The compiler can emit a local-only residual, a dense exchange, a balanced two-round protocol, or a tree of comparisons with an exact fallback. The [implementation](src/carrier/step.py) is intentionally small enough to audit.

## What the traffic numbers mean

| Protocol | Aggregate bits per coordinate | Payload rounds |
| --- | ---: | ---: |
| Dense FP32 | 64.00 | 1 |
| Balanced owner | 33.60 | 2 |
| One learned four-bit digit + fallback | 11.47 | ≤3 |
| Six learned single bits + fallback | 5.06 | ≤8 |

These are [pilot payloads](artifacts/profile.json) on a 112,000-parameter character transformer, averaged over 12 development snapshots. Counts include byte padding across both directions and exclude transport preflight. Only the first two rows have input-independent size here. The [interactive lower bound](docs/theory.md) is about 33.579 bits per coordinate **in the worst case**. A tree can send more than the owner protocol under concentrated cancellation.

The second compilation pass [schedules buckets](src/carrier/schedule.py) using readiness, latency, throughput and codec costs. A longer protocol can lose to dense exchange on a fast or high-latency link. A second accelerator may improve time while increasing cost. A different optimizer can reach the target in fewer steps.

In a [second two-process experiment](results/scheduled-211), the scheduled optimizer queued messages while backward was running. If the same buckets have to wait until backward finishes, the simulated time wins drop from 10 to 5. Selecting a fresh protocol for a single bucket recovers 10 wins in this study.

## Inspect and reproduce

```sh
carrier bounds 1000000
carrier explain
carrier emit artifacts/tree-1-2-2.json > candidate.cu
carrier schedule artifacts/profile.json --gbps 5 --latency-us 40
python -m pytest -q
python scripts/ptx_check.py
python scripts/verify_study.py
```

Tests use a C++17 compiler to execute the generated kernel bodies on the CPU. [Compiler details](docs/compiler.md) cover GPU prerequisites, rank setup, checkpoints and limits. The [reference environment](results/environment.md) records versions. The [study protocol](docs/study.md) defines the forecast, controls, held-out text and simulated billing. The [data](data/README.md) are included for offline runs.

Carrier is distributed under the [MIT license](LICENSE). [Contributions](CONTRIBUTING.md) that include a counterexample or a reproducible measurement are particularly useful.
