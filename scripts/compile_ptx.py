"""Cross-compile standalone Carrier device programs without a CUDA driver.

Requires Clang with its CUDA headers and llvmlite with the NVPTX backend.
This is a separate build check from the CuPy NVRTC runtime path.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import llvmlite
from llvmlite import binding as llvm

# The generated kernels only use thread/block indices and integer instructions.
# No CUDA runtime headers or libdevice functions are needed.
HEADER = """
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __constant__ __attribute__((constant))
#define __forceinline__ __attribute__((always_inline)) inline
#include <__clang_cuda_builtin_vars.h>
"""


def build(path: Path, compiler="clang++"):
    source = path.read_text()
    cmd = [
        compiler,
        "-x",
        "cuda",
        "--cuda-device-only",
        "-nocudainc",
        "-nocudalib",
        "--cuda-gpu-arch=sm_80",
        "-O3",
        "-S",
        "-emit-llvm",
        "-",
        "-o",
        "-",
    ]
    ir = subprocess.check_output(cmd, text=True, input=HEADER + source)
    m = llvm.parse_assembly(ir)
    m.verify()
    if m.triple != "nvptx64-nvidia-cuda":
        raise RuntimeError(m.triple)
    target = llvm.Target.from_triple(m.triple)
    machine = target.create_target_machine(cpu="sm_80", features="+ptx75")
    ptx = machine.emit_assembly(m)
    expected = re.findall(r"^ENTRY (\w+)\(", source, re.MULTILINE)
    found = re.findall(r"^\.visible \.entry (\w+)\(", ptx, re.MULTILINE)
    if not found or set(expected) != set(found) or ".extern .func" in ptx:
        raise RuntimeError(f"device entry mismatch {expected} vs {found}")
    for token in (".target sm_80", "%ctaid.x", "%tid.x", "%ntid.x", "%nctaid.x"):
        if token not in ptx:
            raise RuntimeError(f"missing launch semantics {token}")
    # LLVM inserts whitespace on blank lines. Normalize it for reproducible diffs.
    clean = "\n".join(line.rstrip() for line in ptx.splitlines()).strip() + "\n"
    return clean, found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/ptx"))
    parser.add_argument("--clang", default=os.getenv("CLANGXX", "clang++"))
    args = parser.parse_args()
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    report = {
        "clang": subprocess.check_output([args.clang, "--version"], text=True).splitlines()[0],
        "llvmlite": llvmlite.__version__,
        "llvm": list(llvm.llvm_version_info),
        "target": "sm_80",
        "ptx": "7.5",
        "execution": "offline compilation only",
        "modules": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.source.glob("*.cu")):
        text, entries = build(path, args.clang)
        out = args.out / path.with_suffix(".ptx").name
        out.write_text(text)
        report["modules"][path.name] = {
            "entries": entries,
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "ptx_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        }
        print(path.name, len(entries), out.stat().st_size, flush=True)
    if not report["modules"]:
        raise ValueError("no kernels found")
    (args.out / "build.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
