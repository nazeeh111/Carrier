# Offline GPU compilation and instruction checks

The three [CUDA sources](../) were cross-compiled for **sm_80, PTX 7.5**. [The build record](build.json) includes the exact front-end and back-end versions, entry points and SHA-256 digests. This path uses Clang's CUDA device front end and LLVM's NVPTX back end. No NVIDIA driver or GPU was present. The live CUDA backend uses CuPy/NVRTC independently.

| Module | Entry points | Stages |
| --- | ---: | --- |
| [owner](owner.ptx) | 3 | key transform, packed verdict, unpack |
| [tree-1-2-2](tree-1-2-2.ptx) | 9 | owner plus three digit pack/compare pairs |
| [tree-1-1-1-1-1-1](tree-1-1-1-1-1-1.ptx) | 15 | owner plus six digit pack/compare pairs |

From the repository root, check the published PTX with Python and NumPy.

```sh
python scripts/ptx_check.py
```

The checker parses the actual PTX, keeps independent register files and interprets the integer instructions with typed widths. It runs a grid of two blocks with seven threads each in reverse order. Inputs include signed zeros, subnormals, the normal boundary, adjacent values, both finite extremes and random magnitudes. The 67-element vector exercises grid-stride iteration and partially filled bytes. Compare both orientations and require complete, nonoverlapping output writes. The script also checks the source and PTX digests. It supports this emitted subset only. It cannot establish device timing, warp behavior, driver acceptance, or synchronization across kernels.

To cross-compile again with Clang's CUDA builtin headers and a build of llvmlite with NVPTX enabled, run the following. Different compiler versions may emit different instructions.

```sh
python -m pip install llvmlite==0.50.0
python scripts/compile_ptx.py --out work/ptx
```

This complements the C++ host execution tests, which compare entire message transcripts on larger inputs. See the [backend notes](../../docs/compiler.md) for the physical device test.
