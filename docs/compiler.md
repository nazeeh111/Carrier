# Compilation and execution

## Two entry points

`carrier.compile_step(fn)` traces a pure function with a single live `carrier.sum_workers(local)` marker. The prefix produces the message. The residual receives the original inputs, materialized message and the compiled observation. Return every value that the next step can see, including state. `program.explain()` shows both graphs and the reason for the chosen lowering. [A generated step](../artifacts/step.json) is included.

`carrier.compile(combine)` handles the smaller boundary `combine(local, peer)`. It removes dead expressions and recognizes a direct FP32 addition whose live results are all sign observations or comparisons against zero. The pass rewrites those uses and checks whether the raw peer still reaches the outputs. A live raw use selects dense exchange. If the peer has no live uses the residual requires no peer tensor.

FX tracing executes Python. Only trace trusted pure functions. The supported pointwise operations, reductions and rejection rules are in [compiler.py](../src/carrier/compiler.py). Hidden mutation, stochastic side effects, data-dependent Python control flow, alias-sensitive state, multiple collectives and arbitrary optimizers are outside this interface. Every retained operator runs with PyTorch semantics. The implementation does not reassociate arithmetic.

## Learn and inspect a protocol

```sh
carrier fit artifacts/calibration.npz --widths 1 2 2 > learned.json
carrier emit learned.json > learned.cu
carrier schedule artifacts/profile.json --gbps 5 --latency-us 40
```

A training NPZ contains equally shaped FP32 arrays `left` and `right` of paired momenta. Fit offline and ship the same validated plan to both ranks. No examples or learned state are transferred by the steady-state algorithm. Plans specify nested, monotone integer cuts. Repeated boundaries permit empty intervals. The CLI schedule command uses the default timing assumptions. The prospective study fits its three wire coefficients separately.

Read [the derivation](theory.md) for why this is enough. The [wire state machine](../src/carrier/protocol.py) runs once per rank. The simulator connects those endpoints without letting either inspect the other's input. A shared active mask follows from the exchanged digits. A local nonzero operation compacts undecided entries in ascending order and can synchronize CUDA with the host. This is a real latency risk.

## Use the optimizer

Launch two ordinary model replicas with identical initial parameters and ordered parameter lists. Do not wrap them in an additional gradient-reducing DDP module. Initialize the default process group before stepping.

```python
import json
from pathlib import Path
import carrier

plan = carrier.Plan.from_dict(json.loads(Path("artifacts/tree-1-2-2.json").read_text()))
optimizer = carrier.Carrier(model.parameters(), lr=0.001, beta=0.9, plan=plan)
optimizer.zero_grad(set_to_none=True)
loss = model.loss(local_batch)
loss.backward()
optimizer.step()
print(optimizer.last_trace)
```

Every parameter needs a dense gradient. The optimizer requires one FP32 group on a single device, contiguous parameters and nonoverlapping storage. Both ranks must use the same group order, rates, step and plan. Explicitly save and restore **each rank's own** optimizer state, the model, data position and RNG state. Validate inputs and loaded state shapes on both ranks before a distributed launch. A 33-byte preflight per side exchanges an invalid flag and a digest of the plan, program, sizes and scalar contract. It detects mismatches before variable-size transfers. It assumes a functioning reliable transport and coordinated entry into the step. It cannot recover a failed process.

## Backends

| Path | What it verifies |
| --- | --- |
| `carrier demo` | Reference CPU encoder, both endpoint answers, live-state fallback |
| `python examples/two_rank.py --pipes` | Two Python processes, private state, bad inputs, odd lengths, resume |
| `python -m pytest -q` | Additional rank, arithmetic, codec, scheduling and simulator checks. A C++17 compiler runs the generated thread bodies under a serial shim. |
| `torchrun --standalone --nproc-per-node=2 examples/two_rank.py` | Optional Gloo integration with the same collective contract |
| `torchrun --standalone --nproc-per-node=2 examples/two_rank.py --device cuda --plan artifacts/tree-1-2-2.json` | Optional CUDA/NCCL integration requiring two visible GPUs |

For two physical hosts, use one process per host, one exclusive CUDA device and the same rendezvous address on both. Substitute the address of the first host on a trusted network. Run the following from the same revision on each host.

```sh
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$RANK_ZERO_HOST" --master-port=29500 \
  examples/two_rank.py --device cuda --plan artifacts/tree-1-2-2.json
```

Set `NODE_RANK` to 0 or 1. Use a matching CUDA-enabled PyTorch and CuPy installation. The optional `cuda` extra targets CUDA 12. CuPy compiles [generated CUDA C++](../artifacts/tree-1-2-2.cu) with NVRTC. The kernels create integer keys, pack ordered digits, resolve comparisons, pack five trits per byte and unpack answers. They share PyTorch buffers through DLPack on the current stream. PyTorch still performs compaction, optimizer arithmetic and grouped sends/receives. Use the script as a correctness gate before measuring a real network.

No CUDA device was available during the reported study. Host emulation checks algorithmic thread bodies, without validating CUDA compilation, concurrency, device performance or NCCL. A local Gloo test was blocked at socket binding. The experiment uses a two-process pipe test and in-memory endpoint replay. The default optimizer sends one flat bucket. The timing study simulates a compiled multi-bucket launch schedule using real per-bucket packets. The optional scheduled executor has since been checked on CPU. The projected GPU overlap remains unmeasured.

The [offline PTX build and instruction checker](../artifacts/ptx) provide a second check of emitted device code for sm_80. All 27 entries were exercised in software. NVRTC and execution on physical devices remain unverified.

## Execute a selected schedule

Use the same calibrated parameter layout and profile on each rank. The profile describes the exact flattened parameter boundaries, in model order. For a different model, record a fresh profile. A generic shape match alone cannot tell whether parameters have been reordered.

```python
import json
from pathlib import Path
from carrier.buckets import ScheduledCarrier
from carrier.schedule import Link, choose

profile = json.loads(Path("artifacts/profile.json").read_text())
schedule = choose(profile, Link("example", gbps=5, latency_us=40))
optimizer = ScheduledCarrier(model.parameters(), lr=0.001, schedule=schedule, profile=profile)
try:
    optimizer.backward_step(model.loss(local_batch))
finally:
    optimizer.close()
```

This operation clears gradients, performs one standard backward, dispatches ready buckets on a single worker and defers commit until all proposals succeed. Every rank must call it with compatible models, losses and schedules. It assumes one backward with no gradient mutations after accumulation. Do not use post-accumulation transforms, reentrant backward or multiple outstanding steps. Use the conventional `step()` after your own backward if overlap is inappropriate. Set `split=False` in `choose` to select a one-bucket alternative. Unexpected worker or backward failure requires coordinated process-group recovery. The executor does not implement process failover.

An [independent two-process exercise](../results/scheduled-211) checks every stored model and state digest against serial execution. The operational example uses the exact frozen campus5 schedule, while the short snippet above uses the default analytical coefficients.
