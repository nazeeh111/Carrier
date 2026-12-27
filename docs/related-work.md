# Research notes

Carrier asks a narrower question than achieving comparable convergence with a compressed optimizer. For a fixed distributed recurrence, what part of the remote operand can be removed without changing any live result? The [proof](theory.md) and [FX passes](../src/carrier/step.py) spell out that scope.

| Work | What matters here |
| --- | --- |
| [signSGD](https://proceedings.mlr.press/v80/bernstein18a.html) and [majority vote](https://arxiv.org/abs/1810.05291) | Local signs compress the message. With two ranks a split vote can mean unequal opposing magnitudes or true cancellation. Benchmark voting as a different recurrence. |
| [Error Feedback Fixes SignSGD](https://proceedings.mlr.press/v97/karimireddy19a.html) | Error correction uses a persistent residual. Implement a scaled sign SGD baseline with two private residuals and account for scales. |
| [Distributed Lion](https://arxiv.org/abs/2404.00438), [Lion Cub](https://arxiv.org/abs/2411.16462) and [distributed sign momentum with local steps](https://arxiv.org/abs/2411.17866) | Sign-based optimizers and specialized collectives already exist. The exact local momentum rule here is a specific test case, with no claim of equivalence to centralized Lion. |
| [DiLoCo](https://arxiv.org/abs/2311.08105) and [Streaming DiLoCo, Algorithm 2](https://arxiv.org/pdf/2501.18512#page=4) | Fragment synchronization, delay, mixing and quantization reduce bandwidth by changing the training trajectory. Use a small-scale variant with local AdamW and outer Nesterov. |
| [GeoMesh](https://arxiv.org/abs/2609.18388) | A current example of the interaction between workload imbalance, communication and local training across regions. Heterogeneous *compute* remains outside this two-equal-device simulation. |
| [ZipCCL](https://arxiv.org/abs/2604.27844) | A lossless transport has to reconstruct words. Carrier includes both a byte-shuffled DEFLATE baseline and a transparent exponent-window codec. The latter is our own reference, not a benchmark of ZipCCL. |
| [Communication complexity notes](https://cs-people.bu.edu/mbun/courses/591_F19/notes/lec2.pdf) and [zero-error function compression](https://arxiv.org/abs/2305.06619) | The observable function matters. Use rectangles, output-specific ranks and explicit communication models. Do not transfer rates from a different input promise. |
| [On the Utility of Gradient Compression](https://arxiv.org/abs/2103.00543) | Reduced traffic alone is a weak predictor of training time. Charge codec work, round trips and the validation target. |
| [MG-WFBP](https://arxiv.org/abs/1912.09268), [TACCL](https://arxiv.org/abs/2111.04867) and [AutoOverlap](https://arxiv.org/abs/2601.20595) | Both tensor grouping and communication scheduling can change the exposed tail. Search contiguous ready buckets and protocol options under an explicit single-lane model. |
| [ASTRA-sim 3.0](https://arxiv.org/abs/2606.10440) | Distributed simulations have multiple fidelity levels. This project ships a small event replay with inspectable timings and assumptions. It has no hardware calibration. |

## Implementation references

[PyTorch FX](https://docs.pytorch.org/docs/stable/fx.html) exposes the use graph. The compiler accepts a restricted set of pure tensor operations. [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) and [NCCL point-to-point operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/p2p.html) motivate matching receives, consistent order and grouped duplex sends. [CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html) loads the specialized CUDA C++ and [DLPack interoperability](https://docs.cupy.dev/en/stable/user_guide/interoperability.html) shares buffers with PyTorch. [Denormal handling](https://docs.pytorch.org/docs/stable/generated/torch.set_flush_denormal.html) is a real precondition for the dense numerical reference.

These references motivate the comparison and engineering choices. They provide no performance evidence for Carrier. No novelty or priority claim is implied.
