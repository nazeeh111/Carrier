# Carrier results

Real transformer learning, software-checked messages and simulated accelerator time. GPU rates, bandwidth, overlap and prices are assumptions. None of the timings below are hardware measurements.

At 2.85 nats per character the time-selected policy beat one full-batch sign worker on **10 of 18** links. The cost-selected policy saved money on **0**. If a change of optimizer is acceptable, other methods were faster.

[Frozen forecast](https://github.com/nazeeh111/Carrier/blob/9e0588a21f6e4b55aacc3cb9907ce5b605188dfd/results/study/forecast.md) · [All 1,620 rows](study/scores.csv) · [Decisions and break-even prices](study/decisions.csv) · [Experimental design](../docs/study.md) · [Curves](study/curves) · [Traces](study/traces)

![Paired speedup for all simulated links](study/time.svg)

## Prospective score

Each decision uses the median of paired ratios across three seeds. A tie is no gain. Speedup divides one-device time by two-device time. Cost ratio divides the two-device bill by the one-device bill. Use the time plan for speed and the bill plan for cost.

| One-device reference | Faster, predicted / replay | Cheaper, predicted / replay | Time calls | Cost calls | Median absolute speedup error |
| --- | ---: | ---: | ---: | ---: | ---: |
| One GPU · sign | 9 / 10 | 1 / 0 | 17/18 | 17/18 | 0.024× |
| Serial shards | 12 / 12 | 5 / 5 | 16/18 | 18/18 | 0.027× |
| One GPU · AdamW | 0 / 4 | 0 / 0 | 14/18 | 18/18 | 0.296× |

**Cost miss on fabric100.** Predicted 0.9594×, replayed 1.0010×. The second GPU cost $0.32/h. Its median break-even rate in replay was $0.3187/h.

**Time miss on fiber750.** Predicted 0.9851×, replayed 1.0113×. The sign of a small difference should be treated as uncertain.

Always choosing one full-batch sign worker for cost gets **18/18** here. The high raw cost accuracy is not evidence that this model identifies profitable links. Time predictions are also conditional on convergence. AdamW reached the target in 40 steps on every fresh seed, while the exact recurrence hit in 50, 100 and 50. The forecast used 50 and 100 respectively. The 18 links share the same three sets of gradients and a simulation family. They are not independent hardware trials.

## Where the advantage disappears

| Link | Gbit/s | µs one way | Forecast | Time vs one | Time vs scheduled dense | Bill vs one | Second GPU break-even |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fabric400 | 400 | 0.9 | 1.396× | 1.346× | 0.982× | 1.485× | $0.346/h |
| fabric100 | 100 | 4 | 1.376× | 1.319× | 0.978× | 1.001× | $0.319/h |
| rack50 | 50 | 8 | 1.350× | 1.298× | 0.982× | 1.541× | $0.298/h |
| rack25 | 25 | 16 | 1.303× | 1.258× | 1.002× | 1.049× | $0.258/h |
| campus10 | 10 | 25 | 1.223× | 1.191× | 1.114× | 1.679× | $0.191/h |
| campus5 | 5 | 40 | 1.136× | 1.102× | 1.260× | 1.071× | $0.102/h |
| metro40 | 40 | 225 | 1.022× | 1.008× | 1.000× | 1.191× | $0.008/h |
| metro10 | 10 | 125 | 0.996× | 0.974× | 1.014× | 2.994× | None |
| regional25 | 25 | 450 | 0.818× | 0.825× | 1.000× | 1.637× | None |
| wan100 | 100 | 2400 | 0.331× | 0.316× | 1.000× | 3.483× | None |
| studio2 | 2 | 28 | 1.080× | 1.075× | 1.796× | 1.042× | $0.075/h |
| office1 | 1 | 18 | 1.019× | 1.031× | 2.613× | 1.144× | $0.031/h |
| metered1 | 1 | 70 | 0.877× | 0.876× | 2.364× | 6.188× | None |
| fiber750 | 0.75 | 12 | 0.985× | 1.011× | 3.032× | 1.088× | $0.011/h |
| fiber500 | 0.5 | 25 | 0.858× | 0.894× | 3.955× | 1.287× | None |
| broadband200 | 0.2 | 180 | 0.455× | 0.483× | 4.958× | 2.194× | None |
| distant2 | 2 | 6500 | 0.127× | 0.130× | 1.000× | 18.686× | None |
| satellite50 | 0.05 | 24000 | 0.019× | 0.020× | 1.225× | 72.557× | None |

Break-even holds the cost-selected schedule and egress tariff fixed. “None” means that even a free second GPU would cost too much in first-device time or egress. The table is a set of scenarios, not a monotone bandwidth curve. Egress, latency and second-device price also vary.

**Fast fabric.** On fabric400, sending dense values for late gradients is inexpensive. Codec and launch overhead make the time policy slightly slower than scheduled dense. **Narrow links.** On broadband200 the same policy substantially improves on dense, yet still loses to one device. **Long paths.** On wan100 the compiler selects dense exchange. Bandwidth cannot erase the round-trip dependency.

## Matched-loss comparisons

Median wall time and bill over hits, in **ms / micro-USD**. A micro-USD is one millionth of a dollar. All 15 rules are shown at the primary target. Each target observation includes validation and charges the time of both workers. One-device controls pay for one device. Tiny totals assume continuous per-second billing without minimums.

| Method | Steps at 2.85 | Steps at 2.65 | fabric100 | campus5 | office1 | wan100 | broadband200 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| One GPU · sign | 50 / 100 / 50 | 70 / 190 / 70 | 112.3 / 31.2 | 112.3 / 31.2 | 112.3 / 31.2 | 112.3 / 31.2 | 112.3 / 31.2 |
| Serial shards | 50 / 100 / 50 | 70 / 190 / 70 | 128.2 / 35.6 | 128.2 / 35.6 | 128.2 / 35.6 | 128.2 / 35.6 | 128.2 / 35.6 |
| One GPU · AdamW | 40 / 40 / 40 | 70 / 70 / 70 | 91.4 / 25.4 | 91.4 / 25.4 | 91.4 / 25.4 | 91.4 / 25.4 | 91.4 / 25.4 |
| Dense | 50 / 100 / 50 | 70 / 190 / 70 | 84.3 / 30.9 | 129.9 / 42.6 | 302.7 / 99.2 | 355.7 / 108.7 | 1202.9 / 354.2 |
| Scheduled dense | 50 / 100 / 50 | 70 / 190 / 70 | 83.3 / 30.5 | 127.6 / 41.8 | 284.6 / 93.3 | 355.7 / 108.7 | 1192.8 / 351.2 |
| Owner | 50 / 100 / 50 | 70 / 190 / 70 | 84.9 / 31.1 | 112.0 / 36.7 | 196.4 / 64.4 | 468.1 / 143.0 | 702.9 / 207.0 |
| Exponent window | 50 / 100 / 50 | 70 / 190 / 70 | 87.7 / 32.1 | 129.1 / 42.3 | 281.4 / 92.2 | 479.8 / 146.6 | 1079.7 / 317.9 |
| DEFLATE | 50 / 100 / 50 | 70 / 190 / 70 | 105.9 / 38.8 | 146.7 / 48.1 | 296.7 / 97.3 | 498.1 / 152.2 | 1081.2 / 318.4 |
| Six digits | 50 / 100 / 50 | 70 / 190 / 70 | 91.2 / 33.4 | 112.0 / 36.7 | 112.4 / 36.8 | 1246.5 / 380.9 | 260.0 / 76.5 |
| Carrier · one bucket | 50 / 100 / 50 | 70 / 190 / 70 | 84.3 / 30.9 | 100.4 / 32.9 | 109.8 / 36.0 | 355.7 / 108.7 | 242.0 / 71.2 |
| Carrier · time | 50 / 100 / 50 | 70 / 190 / 70 | 85.2 / 31.2 | 101.6 / 33.3 | 110.6 / 36.3 | 355.7 / 108.7 | 242.0 / 71.2 |
| Carrier · cost | 50 / 100 / 50 | 70 / 190 / 70 | 85.2 / 31.2 | 101.6 / 33.3 | 110.6 / 36.3 | 355.7 / 108.7 | 242.0 / 71.2 |
| One-bit vote | 110 / 40 / 120 | miss / 70 / miss | 173.9 / 63.7 | 185.3 / 60.7 | 190.9 / 62.6 | 736.6 / 225.1 | 291.0 / 85.7 |
| EF sign | 40 / 150 / 30 | 60 / 190 / 60 | 67.5 / 24.8 | 71.7 / 23.5 | 73.7 / 24.2 | 271.1 / 82.8 | 110.2 / 32.4 |
| Streaming DiLoCo | 50 / 50 / 40 | 80 / 80 / 70 | 81.9 / 30.0 | 81.9 / 26.8 | 81.9 / 26.8 | 86.7 / 26.5 | 81.9 / 24.1 |

Lowest median time at 2.85 across the 18 links went to **EF sign** on 12, **Streaming DiLoCo** on 4, **One GPU · AdamW** on 2. These are winners among the tested configurations. Error feedback took 150 steps on seed 211, so a median alone understates variability.

Steps are listed in seed order 107 / 211 / 307. A miss means no crossing by step 200. The CSV retains the actual cost and time spent on misses. The one-bit vote missed 2.65 on two seeds. Its one successful result at that target should not be ranked against three-run medians.

## Payload and state

| Full bucket | Mean aggregate bits per coordinate | Dense / payload |
| --- | ---: | ---: |
| Dense | 64.000 | 1.00× |
| Owner | 33.600 | 1.90× |
| DEFLATE | 55.363 | 1.16× |
| Exponent window | 56.107 | 1.14× |
| Digits 1 · 2 · 2 | 6.254 | 10.23× |
| Six digits | 5.072 | 12.62× |

Averages include every coordinate of all 600 steps and both directions, with padding. These figures exclude the 66-byte synchronous preflight, which is included in time and bill replay. The six-digit tree is a fixed codec. The time and bill policies may use different codecs and several buckets, including raw FP32.

Each simulated rank computed exact packet answers on real momentum. Signs and proposed updates were compared bitwise before commit. Independent serial retraining reproduced 600/600 combined state digests and the complete validation curves. A separate [two-process run](pipe-107) using the public optimizer with a 1 · 2 · 2 tree reloaded at step 100. Both replicas matched the reference for 200 steps. Its post-commit audit exchanges are logged separately and are excluded from the projected schedule.

## Check these results

```sh
python scripts/verify_study.py
python scripts/ptx_check.py
python scripts/report.py
node lab/check.cjs
```

See [the reproduction guide](../docs/study.md) for retraining and forecasting. The first check uses only the Python standard library. It independently recounts packet sizes, validation hits and charges. Open the compressed Chrome trace JSON in a local trace viewer to inspect the first twelve simulated steps.
