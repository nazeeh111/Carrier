# Reproduction environment

The release was generated on an arm64 macOS host with CPython 3.12.13, PyTorch 2.15.0, NumPy 2.5.5 and Apple Clang 21.0.0. CPU training and the serial reference used one intra-op thread and PyTorch deterministic algorithms. Set `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `PYTHONHASHSEED=0`. The tests used pytest 9.2.0. See the separate [device compilation](../artifacts/ptx/build.json) and [Lean](../formal/README.md) records.

A [minimal training requirements file](../requirements-study.txt) pins the primary Python packages. The included development and calibration artifacts let you replay the frozen forecast without repeating pilot instrumentation. Training on another platform or PyTorch build can change the hitting step. The budget and validation rule should stay fixed in cross-platform comparisons.

The host had other work running. Local wall durations are saved only as diagnostics. They include Python instrumentation, multiple audits and host load. No CPU duration is used as an accelerator benchmark. The schedule uses normalized release fractions measured on CPU as a proxy. Network and GPU costs are explicitly synthetic.
