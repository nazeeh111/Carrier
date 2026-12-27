# Cancellation and ambiguity

[Replay a full 31-coordinate transcript](wire.json) or [read the 81 sweep rows](cancellation.csv). Each transmitted buffer is represented as hexadecimal bytes in the transcript. The first word is the lowest coordinate. Digits and base-three symbols are packed least significant first. Metadata names the stage and active count for inspection. Both ranks derive those values locally. The file omits transport preflight.

For the sweep, begin with the last full development momentum pair in [calibration.npz](../../artifacts/calibration.npz). In a fixed random order, replace 0%, 1%, 10%, 25%, 50%, 75%, 90%, 99% or 100% of rank 1. Use one of three replacements at a time. Let rank 0 hold $x$.

| All coordinates replaced with | Zero sums | Sign-vote errors | Six-digit bits/coordinate | Owner bits/coordinate |
| --- | ---: | ---: | ---: | ---: |
| $x$ | 128 | 0 | 2.011 | 33.600 |
| $-x$ | 112,000 | 0 | 45.562 | 33.600 |
| Next FP32 above $-x$ | 0 | 111,872 | 45.562 | 33.600 |

**All exact paths returned zero wrong signs.** A vote ties on equal and nearly equal opposite magnitudes. At exact cancellation that happens to be correct. In the adjacent case every answer should be positive. The difference in error count comes from 128 zero coordinates and the baseline's zero convention. The learned tree pays for refinement and the complete fallback on 111,872 coordinates in both hard cases. The owner plan wins on bytes and rounds there.

Recreate with `python scripts/stress.py` using the CPU execution of the generated C++ thread bodies. This is a diagnostic after the frozen study. It changes no training curves or forecasts.
