# What Carrier has to establish

Build an open-source PyTorch compiler for the information needed by a distributed optimizer. Begin with two ranks, a private FP32 momentum at each, and a replicated update driven by sign of their sum. Preserve all updates, local state and any other live values. Generate GPU kernels and a protocol. Treat cancellation as a first-class input.

Derive a lower bound with stated assumptions. Look for stronger protocols beyond that setting. Understand distributed optimizers, communication complexity and accelerator scheduling. Compare against full exchange, lossless compression, one-bit methods, Streaming DiLoCo and one accelerator at matched validation loss. Include traces, break-even conditions and reproducible failures.

The requested host experiment uses simulation. Train an actual transformer. Freeze predictions of time and cost on held-out links before using those links. Keep emulated accelerator time and prices separate from measured local work. Expose assumptions, errors, censored runs, and places where an exact protocol or a second worker loses. Supply runnable code for a future physical test within a separately available allocation.
