# Two independent workers

Run from the repository root in the reference environment with the shipped serial control.

```sh
python -m examples.transformer --pipes --steps 200 --resume 100 \
  --audit results/study --out work/two-rank-reproduction
```

The parent starts two independent CPU processes. Each initializes a transformer, uses one half of each deterministic global batch and calls `Carrier.step()` with the [1 · 2 · 2 plan](../../artifacts/tree-1-2-2.json). At step 100 each worker serializes and reloads its weights, optimizer, random state and data cursor. The [first](rank-0.json) and [second](rank-1.json) logs contain SHA-256 digests, loss and byte counts. The combined digest covers FP32 model parameters followed by rank 0 and rank 1 momentum.

To compare with the serial reference, the optional audit exchanges **448,000 additional bytes per worker after each commit**. They are logged separately. They do not affect the next gradient and are excluded from the modeled performance experiment. Omit `--audit` to run using just the optimizer traffic and check the two model digests locally at the end.

For a future physical smoke test on two allocated CUDA hosts, run the following command on both hosts with the same project and data, a shared rendezvous endpoint, one device per rank, a trusted network and a fresh output directory on each host. This is a correctness runner. It includes logging and explicit synchronization and is unsuited to measuring peak throughput.

```sh
torchrun --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$RANK_ZERO_HOST" --master-port=29500 \
  --module examples.transformer --device cuda --steps 20 --out work/cuda-trial
```

[Backend prerequisites and limitations](../../docs/compiler.md) apply. Bitwise trajectory checks against a saved curve require the same numerical environment. A different accelerator or library version can alter gradients before any communication.
