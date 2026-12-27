# How many bits does a sign update need?

## Contract

Two ranks start with the same FP32 parameters. Each owns its own previous momentum. With an identical sequence of gradients, materialize the following operations in this order. Each RN is a separate binary32 round-to-nearest, ties-to-even operation with gradual underflow.

$$
m_i' = \mathrm{RN}(\mathrm{RN}(\beta m_i)+g_i), \qquad
d = \mathrm{sign}(\mathrm{RN}(m_0'+m_1')), \qquad
p' = \mathrm{RN}(p-\mathrm{RN}(\eta d)).
$$

Each rank retains its private $m_i'$. No averaging, residual, weight decay, clipping, or momentum synchronization is implicit. Both ranks need the same $d$ including a third answer, zero. Preserve the sign observation even if a tiny learning rate happens to round two parameter updates to the same word. Momentum signed zeros are preserved. A sign output of zero is canonical +0. The distributed optimizer requires finite, representable hyperparameters, compatible dense gradients, one contiguous FP32 parameter group and a common model layout. Provide finite parameter trajectories. Invalid or nonfinite messages fail before parameter and momentum commit. FP32 overflow of the **sum** to infinity is harmless for this sign observation.

The equivalence claim concerns the same FP32 operations and input bits at both sides of the comparison, including fixed data order and randomness. It does not equate two partial backwards with a concatenated-batch backward, or different hardware, nondeterministic kernels, fused arithmetic or flush-to-zero modes. Batches, random generators, samplers and model buffers remain the training loop's responsibility.

## Exact reduction

Canonicalize an FP32 word to the signed integer formed from its 31-bit magnitude and its sign. Both signed zeros map to 0. This is monotone on the finite values. Use $x=k(m_0')$ and $y=-k(m_1')$. The result is the three-way comparison of $x$ with $y$. Use comparisons, since the integer difference could overflow.

Every finite binary32 value is an integer multiple of $2^{-149}$. Every nonzero exact sum has magnitude at least that quantum. Gradual underflow and correct rounding preserve its sign, including across the normal/subnormal boundary. Exact opposites are the only way to obtain a zero sum. For example, +1 and −1 cancel, whereas the successor of +1 and −1 produce a positive sign. Local signs alone are identical in both examples.

## Deterministic interactive bound

Fix a block of $n$ coordinates. Inputs range independently over the full alphabet of **finite numerical values**, with the two zeros identified. Write $M=\mathtt{0x7f7fffff}$ and $N=2M+1=4{,}278{,}190{,}079$. A protocol is a deterministic binary communication tree, the next speaker is known from the transcript, and **both** parties must learn the entire answer. Count both directions. No free timing, stopping information, message lengths, cell indices or side channel. Shared plans and a fixed past are public. This is a worst-case one-step theorem with unrestricted current operands.

1. A leaf is a rectangle $A\times B$. Both outputs agree for every pair in it. Holding one local input fixed and varying the other shows the output is constant across the rectangle.
2. Consider the indicator matrices of each possible scalar output on the $N$ by $N$ ordered comparison table. Equality is the identity of real rank $N$. Each strict comparison is triangular of rank $N-1$ by its nonzero offset diagonal and its all-zero edge row.
3. For an answer vector the indicator matrix is the Kronecker product of its scalar indicators. Ranks multiply. The disjoint rectangles of the corresponding color sum to this indicator. Each rectangle has rank one, so at least that many leaves of the color are necessary.
4. Sum over all colors. At least $(N+2(N-1))^n$ leaves are required. A depth-$b$ binary tree has at most $2^b$ leaves.

$$
b \ \ge\ \left\lceil n\log_2(3N-2)\right\rceil
\quad \text{or about }33.579315\text{ bits per coordinate.}
$$

This uses the [standard rectangle and rank methods](https://cs-people.bu.edu/mbun/courses/591_F19/notes/lec2.pdf). Adding the ranks over output colors is stronger here than restricting to the equality diagonal alone. The rank calculation is checked on small alphabets and tensor products in [the test suite](../tests/test_protocol.py). An independent [Lean proof](../formal/README.md) establishes the same bound for all dimensions using diagonal and adjacent-pair witnesses. It derives the rectangle property from private-bit transcripts and uses both local decoders.

**Tight leaf count.** Reveal one side's vector and return the comparison answer. An interior value admits three answers and a boundary value two. The resulting number of leaves is exactly $(3N-2)^n$. For a vector $x$, let $q_x$ be the number of attainable answers. Give $x$ a prefix of length $\lceil\log_2((3N-2)^n/q_x)\rceil$. Kraft's inequality holds because the $q_x$ sum to $(3N-2)^n$. A fixed-length index among its $q_x$ answers costs $\lceil\log_2 q_x\rceil$ more bits. The sum is at most one bit above the block lower bound. This theoretical construction would require cumbersome block codes.

**Practical two-round plan.** Split the ordered coordinates in half. Each rank sends its 32-bit keys on one half. The receiver compares with its own keys and returns five trits per byte. Total payload for $a=\lfloor n/2\rfloor$ is

$$
32n+8\left(\lceil a/5\rceil +\lceil(n-a)/5\rceil\right).
$$

At one million coordinates the lower bound is **33,579,316 bits**, and Carrier sends **33,600,000**. The implementation spends about 0.062% above the bound before framing. A strict one-round simultaneous exchange has a different bound. If two inputs on either side shared a message, the opposite side could supply the first input as its comparison key and distinguish equality from inequality. Both encodings must be injective, giving at least $2\lceil n\log_2 N\rceil$ bits for fixed-length messages. A 64-bit dense duplex exchange is already close.

## How average traffic can be lower

For each coordinate, both ranks locate their key in an ordered public partition. Send only the next digit of the interval number. Different digits decide order because surviving keys are in the same parent. Equal digits in a singleton integer interval prove equality. Otherwise both ranks compact the same ordered list of unresolved indices, without communicating indices. At the end only that list needs the owner exchange. Both sides split it by the surviving count, so even a cluster of ties on one layer stays balanced. Every length follows from the public transcript. Padding and the transport preflight are reported separately.

Thresholds affect the number of undecided coordinates. They have no influence over correctness. For a grid interval $I$, let $m(I)$ count sampled endpoint pairs wholly inside it. Set $m(I)=0$ for a singleton. At the terminal depth the modeled tail cost is $33.6m(I)$. Work backward through binary levels of the tree. Charge $c_d=2w$ at the first level of each $w$-bit digit and zero within that digit. The recurrence is

$$
C_d(I)=c_d m(I)+\min_s\{C_{d+1}(I_{\lt s})+C_{d+1}(I_{\ge s})\}.
$$

The alternatives partition a fixed ordered grid. Empty children are allowed. A 2D prefix table counts paired samples, so training uses actual correlation. The DP minimizes empirical unpadded payload over these grids for the fixed digit schedule. Kernel and latency costs enter a second search over feasible plans and buckets. There is no assertion of universal average-case optimality.

At full nonzero cancellation nearly everything can survive. Six single-bit rounds plus the tail approach **45.6** bits per coordinate and eight payload rounds. One round of comparison improves on going directly to owner only if it eliminates more than $2w/33.6$ of coordinates before padding. Extra startup, packing and synchronization move the time threshold further. Neither this expected-case strategy nor the compact empirical pilot violates a worst-case bound.

## State preservation by induction

The FX cut is legal only if all live aggregate users can be reconstructed from trichotomy. A returned squared sum, norm or future accumulator forces dense exchange. A dead sum need not be sent. Unsupported effects are rejected. Given identical input parameters and local optimizer states, the local FP32 proposal is unchanged. The protocol returns the exact observation, the residual evaluates the same consumers and the optimizer commits the same next parameters and private states. Induct over steps. This reasoning requires callers to return **all** live functional state. The simple custom optimizer stores both momentum and step, and a checkpoint is per rank.
