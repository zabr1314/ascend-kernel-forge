"""Immutable, framework-owned NPU evaluation harnesses for AscendKernelForge.

Untrusted LLM-generated kernel source is NEVER executed directly as the benchmark
entry script; instead, these framework-owned harnesses compile/import the candidate,
run strict correctness + anti-cheat checks (zero-row, wide-K, 50x mutated replays,
L2-cold rings), and write machine-verified results directly to `--result-json`.
"""
from __future__ import annotations

import pathlib

HARNESS_DIR = pathlib.Path(__file__).resolve().parent


def get_harness_path(operator_name: str, backend: str) -> pathlib.Path:
    if backend == "triton-ascend":
        return HARNESS_DIR / "triton_swiglu_quant_harness.py"
    if backend == "ascend-c":
        return HARNESS_DIR / "ascendc_gemm_pdl_harness.py"
    raise ValueError(f"No framework harness registered for operator={operator_name!r}, backend={backend!r}.")
