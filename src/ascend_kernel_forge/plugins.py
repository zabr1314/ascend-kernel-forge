"""Unified Multi-Backend Plugin Registry for KernelForge.

Unifies four proven Verifiable AI-for-Systems battlefields behind ONE core engine:
  1. `ascend`      : Huawei Ascend NPU (dav-c220 910B4 verified / arch35 experimental; Triton-Ascend & Ascend C)
  2. `metax`       : MetaX C500/C550 64GB GPU (MXMACA Triton; 64KB SMEM & GQA-packed FlagGems-sglang#514 verified)
  3. `nvidia`      : NVIDIA GPU (A100 / H100 / L4 / B200; CUDA & Triton; GPU MODE Peak 16/32 #1 invariants)
  4. `ml_training` : PyTorch / NumPy Model Training & Optimizer Evolution (multi-seed t-test, zero-eigh AST gate)
"""
from __future__ import annotations

from dataclasses import dataclass

from .harnesses import get_harness_path


@dataclass(frozen=True)
class BackendPlugin:
    name: str
    display_name: str
    hardware_family: str
    default_kb_target: str
    default_soc: str
    default_operator: str
    default_backend: str
    supported_backends: tuple[str, ...]
    verification_profile: str  # "single_op" | "gemm_pdl" | "ml_training"
    summary: str

    def harness_path(self, operator_name: str | None = None, backend: str | None = None):
        return get_harness_path(operator_name or self.default_operator, backend or self.default_backend)


PLUGIN_REGISTRY: dict[str, BackendPlugin] = {
    "ascend": BackendPlugin(
        name="ascend",
        display_name="Huawei Ascend NPU",
        hardware_family="domestic_npu",
        default_kb_target="dav-c220",
        default_soc="Ascend910B4",
        default_operator="swiglu_quant",
        default_backend="triton-ascend",
        supported_backends=("triton-ascend", "ascend-c"),
        verification_profile="single_op",
        summary="Live 910B4 verified dav-c220 silicon KB (512KB L1, 32KB L0 dual-bank, 192KB UB) + experimental arch35.",
    ),
    "metax": BackendPlugin(
        name="metax",
        display_name="MetaX C500/C550 64GB GPU (MXMACA)",
        hardware_family="domestic_gpu",
        default_kb_target="metax",
        default_soc="MetaX_C550_64GB",
        default_operator="metax_extend_attention",
        default_backend="metax-triton",
        supported_backends=("metax-triton", "metax-maca"),
        verification_profile="single_op",
        summary="Live C550 64GB verified (#514/#515/fla#2311, 75 min / ¥7.67): 64KB SMEM, Wave64 <=16 warps, 4KB/thread pri_mem, ABBA.",
    ),
    "amd_rocm": BackendPlugin(
        name="amd_rocm",
        display_name="AMD Instinct MI300X (CDNA 3 gfx942 ROCm — Experimental)",
        hardware_family="amd_gpu",
        default_kb_target="amd_rocm",
        default_soc="AMD_MI300X_gfx942",
        default_operator="amd_rocm_rmsnorm",
        default_backend="rocm-triton",
        supported_backends=("rocm-triton",),
        verification_profile="single_op",
        summary="CPU contract-verified CDNA 3 profile (Wave64 <=16 warps, 64KB LDS, 384MB Infinity Cache flush); pending live ROCm run.",
    ),
    "nvidia": BackendPlugin(
        name="nvidia",
        display_name="NVIDIA GPU (Ampere / Hopper / Ada / Blackwell)",
        hardware_family="nvidia_gpu",
        default_kb_target="nvidia",
        default_soc="NVIDIA_H100",
        default_operator="nvidia_rmsnorm",
        default_backend="nvidia-triton",
        supported_backends=("nvidia-triton", "nvidia-cuda"),
        verification_profile="single_op",
        summary="GPU MODE PMPP v3 (Peak 16/32 #1) invariants: >128MB L2 flush, interleaved TDP-safe CUDA events, 50x mutated replays.",
    ),
    "ml_training": BackendPlugin(
        name="ml_training",
        display_name="ML Training & Optimizer Recipe Evolution",
        hardware_family="ml_training",
        default_kb_target="ml-training",
        default_soc="MULTI_SEED_CPU_OR_GPU",
        default_operator="optimizer_step_efficiency",
        default_backend="pytorch-train",
        supported_backends=("pytorch-train",),
        verification_profile="ml_training",
        summary="DualPolarMuon & modded-nanogpt Track 3 rigor: n>=4 multi-seed paired t-test (p<0.05), zero-eigh AST check, wall-clock parity.",
    ),
}


def get_plugin(name: str) -> BackendPlugin:
    key = name.strip().lower()
    if key not in PLUGIN_REGISTRY:
        raise KeyError(f"Unknown plugin '{name}'. Available plugins: {sorted(PLUGIN_REGISTRY)}")
    return PLUGIN_REGISTRY[key]


def list_plugins() -> list[BackendPlugin]:
    return [PLUGIN_REGISTRY[k] for k in ("ascend", "metax", "amd_rocm", "nvidia", "ml_training")]
