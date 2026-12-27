# Prospective simulated two-host study

## What is measured

We train a 112,000-parameter causal character transformer in FP32 on [Tiny Shakespeare](../data/README.md). The decoder has two pre-norm blocks, width 64, four heads, GELU feed-forward layers of width 256 and context length 64. Each of two ranks sees four sequences per step. The global batch is 512 next-character predictions. The same seeded starts and initial weights are reused across methods. No dropout, clipping or external pretrained model is used. Validation covers 128 disjoint sequences, 8,192 target characters. We use the worse local replica loss when weights differ.

* The primary metric is the first scheduled validation at or below **2.85 nats per character**. The secondary target is 2.65. Evaluate every ten steps up to 200. Retain misses as censored and charge their observed budget, with no extrapolated crossing. Training continues for complete curves even after a hit.
* Development uses seed 42 and a different text partition. Three learning rates per training rule get 120 steps each. Select the earliest primary crossing, then lower final development loss, then smaller rate. The two logical-shard serial control uses the exact recurrence's rate. The pilot informed the target. This is a small, single-development-seed sweep.
* Pilot seed 314159 supplies paired momenta at step 1 and every five steps through 120. Fit on 4,096 fixed coordinates from the 13 even-indexed snapshots. Profile bytes on the other 12 complete snapshots. Pilot backward hooks supply normalized gradient release times. The [profile](../artifacts/profile.json) and [samples](../artifacts/calibration.npz) are pinned inputs.
* Evaluation seeds are 107, 211 and 307. The exact paths reuse the same backward gradients, compare both directions and proposed parameters bitwise and check momentum before and after communication. A separate serial retraining uses one model and performs the two logical backwards in sequence. Its step digests cover all parameters and both private momenta. The validation trajectories must agree. The other methods train independently.

## Controls

| Name | Rule |
| --- | --- |
| single | One full global batch, one momentum, sign update. Primary one-device reference. Its rounding can differ from the two-backward recurrence. |
| serial | One device with sequential shard backwards and two local states. Exact trajectory control. |
| adamw | One device with full-batch AdamW. An important alternative if the optimizer may change. |
| dense, dense_scheduled | Exchange all FP32 momentum, one flat bucket or the best dense-only grouping. |
| owner | Divide work in half, send keys, return three-way decisions. |
| deflate | Shuffle bytes by significance and DEFLATE at level one. Use raw fallback if smaller. |
| exponents | Lossless sign and mantissa plus 4-bit exponent-window codes, one-byte escapes and window base. Both lossless codecs send length prefixes and verify reconstructed words. |
| vote | Send one sign per local momentum. Opposite signs cancel. At zero rank 0 chooses +1 and rank 1 chooses −1. |
| ef | Error-feedback SGD. Quantize corrected gradients with one FP32 mean-absolute scale per rank and packed signs. Keep the residual on each rank. |
| stream | [Streaming DiLoCo](https://arxiv.org/pdf/2501.18512#page=4) variant with two contiguous fragments, period 8, offset 4, overlap delay 2, mixing 0.5 and outer Nesterov momentum 0.9 at rate 0.7. The local mixed fragment becomes the next anchor. Pack signed int4 with one scale per 128 values and reconstruct before FP32 averaging. Local AdamW and single-device AdamW use betas (0.9, 0.95) and decay 0.01. This is a small-scale implementation, not a replication of the paper's exact format or scale. |
| carrier, carrier_cost, carrier_fused | Respectively optimize predicted finish time, expected bill, or finish time constrained to one flat bucket. Dense exchange remains eligible. A separate fixed six-digit tree tests the smallest pilot payload. |

## What is simulated

All GPU microseconds, link service, overlap, prices and dollars are hypothetical. They are useful for conditional decisions. Local CPU timing includes instrumentation and shared-host load. The exact loop audits multiple protocols per step. Its timing cannot compare accelerator throughput.

The predictor sees only the 18 [nominal held-out link descriptions](../bench/scenarios.py), development learning curves, pilot profiles and calibration probes from **five other links**. It fits a relative least-squares wire-time model using medians of 31 synthetic pings at seven sizes. A full-duplex round pays startup plus one-way latency plus serialization of the larger payload. Preflight adds 33 bytes per rank per synchronous bucket. Codec work adds a launch term and an active-element term. The compute prior is 970 µs for half a batch, 1,610 µs for a full batch and 5,000 µs per evaluation including step zero.

The [scheduler](../src/carrier/schedule.py) considers contiguous groups in reverse parameter order. For every feasible final bucket, finish at the later of its ready time and the preceding bucket's finish, plus that bucket's cost. Discard a prefix only if another finishes no later with no more bytes. This gives the time/byte Pareto frontier for the profiled one-lane model. There is no bandwidth-free overlap or oracle access to future packet sizes.

The [event replay](../bench/events.py) uses a different model with per-site variability, asymmetric service rates, packet framing, DMA limits, jitter, congestion episodes, rare retry stalls, measured message lengths, replica stragglers, perturbed readiness, launch costs and a contention penalty. It joins both directions after each exchange. Streaming has a separate pending dependency, charging stalls only when a delayed result is due and draining the final transfer at stop. Validation and both devices' time are charged. All methods share the same accelerator class. Cheap second devices are hypothetical discounts. The cost in USD is elapsed hours times the sum of active device rates plus both directions' decimal payload GB times the egress rate. Framing is counted separately. No startup provisioning, compute compilation, billing minimum or pilot collection is amortized. All price assumptions are scenario inputs.

An exact plan beats a reference time $T_1$ if $T_2<T_1$. With per-hour rates $r_1,r_2$, egress $E$ dollars and times in hours, saving money requires $(r_1+r_2)T_2+E<r_1T_1$. Equal rates and zero egress require speedup above 2. The nominal matched-loss prediction uses development hitting steps. It can fail through network modeling error or learning-curve error.

## Reproduction

Run from the repository root after installation. The included profile fixes the original release fractions. Re-running `python -m bench.calibrate` on another machine measures new ones and changes the study input. Use a separate checkout for recalibration.

```sh
python -m bench.tune
python -m bench.freeze work/new-study
python -m bench.execute work/new-study
python -m bench.score work/new-study
```

The tuning command validates and reuses existing development records. The freeze writes a new file with the assumptions, rates, plans, input hashes and predictions. The execute command verifies that seal before training. It reads back completed curves on resume. Simulated per-seed outcomes include all misses, payload and framed bytes and exposed communication. The benchmark intentionally shares the generated model trajectories across links. Link replay cannot change synchronous semantics or the specified delay in local steps. A held-out link here tests model transfer **inside a simulation family**. Neither link count nor number of training seeds establishes real-world generalization.

## Scoring decisions

For each link compare the time-optimal schedule to one full-batch sign worker for elapsed time and the bill-optimal schedule for cost. Also score both against one-device AdamW and the serial two-shard control. Use the median of paired ratios over seeds that hit on both sides, report the number of pairs and flag missing targets. A tie counts as no improvement. The forecast charges 30 extra µs per step for full-batch AdamW and twice the half-batch compute prior for the serial control. Distinguish the frozen point estimate from any later sensitivity analysis.
