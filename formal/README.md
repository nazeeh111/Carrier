# A second proof of the bit bound

[LowerBound.lean](LowerBound.lean) gives a combinatorial proof independent of the real-rank calculation in [the theory note](../docs/theory.md).

For alphabet size $N$, select all $N$ diagonal pairs and both orientations of the $N-1$ adjacent pairs. A monochromatic rectangle cannot contain two different selected pairs. For example, two different adjacent increasing pairs have at least one crossed pair that is equal or decreasing. Apply the same argument independently in every coordinate. The $(3N-2)^d$ resulting witnesses must have distinct transcripts for $d$ coordinates.

The definition `PrivateBits` models an interactive protocol padded to $b$ bits. On each realized prefix a speaker's local input determines the next bit. `rectangle` derives the crossed-transcript property from that definition. The theorem `interactive` takes separate left and right decoders, each using only its own input and the transcript. It proves $(3N-2)^d \le 2^b$. The corollary `finiteFP32` instantiates $N=4{,}278{,}190{,}079$.

The formal statement concerns ordered keys. The mapping from finite FP32, rounding assumptions, protocol implementation and measured results are outside the Lean proof.

## Recheck

With Lean and mathlib 4.36.0, run in this directory.

```sh
lake update
lake exe cache get
lake env lean LowerBound.lean
```

The recorded check used Lean 4.36.0, matching prebuilt mathlib modules and `lean -j1 LowerBound.lean` with the module search path set. The file ends with `#print axioms finiteFP32`. Its output lists only `propext`, `Classical.choice` and `Quot.sound`. There are no proof holes or user axioms.
