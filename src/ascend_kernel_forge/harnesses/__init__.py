"""Immutable, framework-owned evaluation harnesses for KernelForge (Ascend, MetaX, NVIDIA, ML Training).

Untrusted LLM-generated source is NEVER executed directly as the benchmark driver;
framework-owned harnesses import/compile candidates, run strict anti-cheat checks,
and write machine-verified results directly to `--result-json`.
"""
from __future__ import annotations

import pathlib

HARNESS_DIR = pathlib.Path(__file__).resolve().parent


def get_harness_path(operator_name: str, backend: str) -> pathlib.Path:
    if backend == "triton-ascend":
        return HARNESS_DIR / "triton_swiglu_quant_harness.py"
    if backend == "ascend-c":
        return HARNESS_DIR / "ascendc_gemm_pdl_harness.py"
    if backend in ("metax-triton", "metax-maca"):
        return HARNESS_DIR / "metax_triton_harness.py"
    if backend in ("rocm-triton", "amd-rocm-triton"):
        return HARNESS_DIR / "amd_rocm_triton_harness.py"
    if backend in ("nvidia-triton", "nvidia-cuda"):
        return HARNESS_DIR / "nvidia_triton_harness.py"
    if backend == "pytorch-train":
        return HARNESS_DIR / "ml_training_harness.py"
    raise ValueError(f"No framework harness registered for operator={operator_name!r}, backend={backend!r}.")
