# Running the wire schedule during backward

This follow-up uses the time plan selected for campus5 by the [original forecast](../study/forecast.json). It is an execution check on a Mac with **two independent PyTorch CPU processes** connected by anonymous pipes. It is separate from the frozen simulator and does not revise any predictions.

The first transfer covers the output projection and normalization, 4,288 coordinates with a 1 · 1 · 2 · 2 tree. The remaining 107,712 use a four-bit partition. The optimizer registers post-accumulation hooks and queues work in the agreed order. On CUDA the lane is designed to wait on gradient events before reading tensors. At commit, all proposals must have succeeded. There is no update while an earlier backward is still reading parameters.

[Rank 0](rank-0.json) and [rank 1](rank-1.json) reproduced the **200/200** serial parameter and private momentum digests for seed 211, including a reload after step 100. Validation loss ended at 2.611499 nats. Both ranks' message lengths agreed with all corresponding in-memory traces, plus the 33-byte preflight in each direction for each bucket. The dense post-commit oracle audit is logged separately, as in [the one-bucket run](../pipe-107).

## What overlap is worth

In the recorded run the first bucket was queued before backward returned on every step. The worker thread started processing it before backward returned on 122 steps on rank 0 and 124 steps on rank 1. Starting the worker is a weaker condition than hiding the full transfer. Times are local microseconds relative to the start of each backward. Clocks are unsynchronized and host load was high.

The [sensitivity table](../study/overlap.csv) repeats the primary timing comparison with the selected buckets, protocols and payloads held fixed but with every group ready only at the end of backward. This removes compute overlap and its contention penalty. Simulated speedups over one sign worker fall from 10 of 18 links to **5 of 18**. Five decisions flip. On campus5, 1.102× becomes 0.922×.

The previously frozen **one-bucket** alternative recovers 10 wins without relying on overlap. It selects a different protocol for the combined vector. If a target machine cannot launch work early, benchmark that simpler alternative before using multiple buckets. The experiment does not establish GPU overlap or a hardware speedup.

## Reproduce

```sh
python -m examples.transformer --pipes --seed 211 --link campus5 \
  --steps 200 --resume 100 --audit results/study --out work/scheduled-run
python -m scripts.overlap
```

The second command checks the shipped run and writes the sensitivity table. Proposal timings vary between runs. [The executor](../../src/carrier/buckets.py) supports whole-parameter boundaries and a single backward. Use the unscheduled path for gradient accumulation or globally coupled postprocessing.
