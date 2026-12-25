"""Hardware Silicon & Scientific Rigor Knowledge Base + Static SRAM / UB / AST Lint Gate."""
from __future__ import annotations

import ast
import io
import json
import math
import pathlib
import re
import tokenize
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from .triton_ascend_linter import lint_ascend_triton_source

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "hardware_kb"

KB_ALIASES = {
    "dav-c220": "dav_c220_910b4.json",
    "dav-c220-910b4": "dav_c220_910b4.json",
    "910b4": "dav_c220_910b4.json",
    "ascend910b4": "dav_c220_910b4.json",
    "arch22": "dav_c220_910b4.json",
    "910c": "ascend_910c_triton.json",
    "ascend910c": "ascend_910c_triton.json",
    "ascend910_9362": "ascend_910c_triton.json",
    "910c-triton": "ascend_910c_triton.json",
    "ascend-910c-triton": "ascend_910c_triton.json",
    "atlas-a3": "ascend_910c_triton.json",
    "arch35": "arch35_ascend950.json",
    "950": "arch35_ascend950.json",
    "950pr": "arch35_ascend950.json",
    "950dt": "arch35_ascend950.json",
    "ascend950dt": "arch35_ascend950.json",
    "a5": "arch35_ascend950.json",
    "nvidia": "nvidia_hopper_ampere.json",
    "h100": "nvidia_hopper_ampere.json",
    "a100": "nvidia_hopper_ampere.json",
    "sm_80": "nvidia_hopper_ampere.json",
    "sm_90": "nvidia_hopper_ampere.json",
    "metax": "metax_c550.json",
    "c550": "metax_c550.json",
    "c500": "metax_c550.json",
    "mxmaca": "metax_c550.json",
    "maca": "metax_c550.json",
    "amd": "amd_rocm_mi300x.json",
    "rocm": "amd_rocm_mi300x.json",
    "amd_rocm": "amd_rocm_mi300x.json",
    "amd-rocm": "amd_rocm_mi300x.json",
    "mi300x": "amd_rocm_mi300x.json",
    "gfx942": "amd_rocm_mi300x.json",
    "ml-training": "ml_training_rigor.json",
    "pytorch-train": "ml_training_rigor.json",
    "optimizer": "ml_training_rigor.json",
}

UNVERIFIED_SKU_WARNINGS = {
    "910b": "Target '910b' is ambiguous across 910B1/B2 (24 AIC/64GB) and 910B4 (20 AIC/32GB); defaulting to verified 910B4 profile — recalibrate AIC core count before production use on 910B1/B2/B3.",
}


@dataclass
class HardwareKB:
    arch_id: str
    raw: dict[str, Any]
    sku_warning: str = ""

    @property
    def is_live_verified(self) -> bool:
        if self.sku_warning:
            return False
        ver = self.raw.get("verified_on", {})
        if "live_silicon_verified" in ver:
            return bool(ver["live_silicon_verified"])
        return bool(ver.get("soc"))

    @property
    def verification_status(self) -> str:
        if self.sku_warning:
            return "SKU_FALLBACK_RECALIBRATION_REQUIRED"
        if "verification_status" in self.raw:
            return str(self.raw["verification_status"])
        return "LIVE_SILICON_VERIFIED" if self.is_live_verified else "EXPERIMENTAL_UNVERIFIED"

    @property
    def aic_cores(self) -> int:
        return int(self.raw.get("topology", {}).get("aic_cores", 0))

    @property
    def aiv_cores(self) -> int:
        return int(self.raw.get("topology", {}).get("aiv_cores", 0))

    @property
    def l1_bytes(self) -> int:
        return int(self.raw.get("sram_bytes", {}).get("l1", 0))

    @property
    def ub_bytes(self) -> int:
        return int(self.raw.get("sram_bytes", {}).get("ub", 0))

    @property
    def l0a_bank_bytes(self) -> int:
        return int(self.raw.get("sram_bytes", {}).get("l0a_bank", 0))

    @property
    def l0b_bank_bytes(self) -> int:
        return int(self.raw.get("sram_bytes", {}).get("l0b_bank", 0))

    @property
    def l0c_bytes(self) -> int:
        return int(self.raw.get("sram_bytes", {}).get("l0c", 0))

    @property
    def invariants(self) -> list[dict[str, str]]:
        return list(self.raw.get("hard_invariants", []))

    def format_prompt_constraints(self) -> str:
        lines = [
            f"Target Architecture / Profile: {self.arch_id} ({', '.join(self.raw.get('soc_examples', []))})",
            f"Verification Status: {self.verification_status}",
        ]
        if self.sku_warning:
            lines.append(f"[SKU WARNING] {self.sku_warning}")
        elif not self.is_live_verified:
            lines.append(
                "[EXPERIMENTAL — NOT LIVE-SILICON VERIFIED; PUBLIC-SOURCE ESTIMATE ONLY] "
                "Do NOT treat SRAM capacities or core counts below as confirmed hardware specs."
            )
        topo = self.raw.get("topology", {})
        sram = self.raw.get("sram_bytes", {})
        if "aic_cores" in topo and "l1" in sram:
            lines.append(
                f"Topology: {self.aic_cores} AIC + {self.aiv_cores} AIV | "
                f"SRAM: L1={self.l1_bytes // 1024}KB, UB={self.ub_bytes // 1024}KB, "
                f"L0A_bank={self.l0a_bank_bytes // 1024}KB, L0B_bank={self.l0b_bank_bytes // 1024}KB, "
                f"L0C={self.l0c_bytes // 1024}KB"
            )
        elif topo:
            topo_str = ", ".join(f"{k}={v}" for k, v in topo.items())
            sram_str = ", ".join(f"{k}={v}" for k, v in sram.items())
            lines.append(f"Profile Parameters: {topo_str}" + (f" | Memory: {sram_str}" if sram_str else ""))
        lines.append("Mandatory Hardware / Rigor Invariants:")
        for inv in self.invariants:
            lines.append(f"  - [{inv['severity'].upper()}] {inv['id']}: {inv['rule']}")
        probes = self.raw.get("measured_microprobes_us", {})
        if probes and not self.sku_warning:
            lines.append("Verified Micro-Probe Latencies (us):")
            for k, v in probes.items():
                lines.append(f"  - {k}: {v:.2f} us")
        return "\n".join(lines)


@dataclass
class SRAMCheckResult:
    ok: bool
    l1_used_bytes: int
    l1_limit_bytes: int
    l0a_slot_bytes: int
    l0b_slot_bytes: int
    l0c_used_bytes: int
    cube_erratum_needed: bool
    max_core_n_cols: int
    min_core_n_cols: int
    n_wave_imbalance_ratio: float
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class StaticKernelLintResult:
    ok: bool
    backend: str
    estimated_ub_bytes: int | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _read_bundled_kb(fname: str) -> dict[str, Any]:
    try:
        pkg_file = resources.files("ascend_kernel_forge").joinpath("hardware_kb_data", fname)
        if pkg_file.is_file():
            return json.loads(pkg_file.read_text(encoding="utf-8"))
    except Exception:
        pass
    repo_path = KB_DIR / fname
    if repo_path.exists():
        return json.loads(repo_path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Bundled hardware KB '{fname}' not found in package data or {KB_DIR}.")


def load_kb(target: str = "dav-c220") -> HardwareKB:
    key = target.strip().lower()
    sku_warning = UNVERIFIED_SKU_WARNINGS.get(key, "")
    if sku_warning:
        data = _read_bundled_kb("dav_c220_910b4.json")
        return HardwareKB(arch_id=data["arch_id"], raw=data, sku_warning=sku_warning)
    fname = KB_ALIASES.get(key)
    if fname is not None:
        data = _read_bundled_kb(fname)
        return HardwareKB(arch_id=data["arch_id"], raw=data)
    path = pathlib.Path(target)
    if not path.exists():
        raise FileNotFoundError(
            f"Unknown hardware KB target '{target}'. Available: {sorted(list(KB_ALIASES) + list(UNVERIFIED_SKU_WARNINGS))}"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return HardwareKB(arch_id=data["arch_id"], raw=data)


def check_gemm_tile(
    kb: HardwareKB,
    *,
    M: int,
    N: int,
    K: int,
    BM: int,
    BN_CAP: int,
    BK_L1: int,
    BK_L0: int,
    L1B_STAGES: int,
    resident_l1a: bool,
    elem_bytes: int = 2,
    acc_bytes: int = 4,
    l0_slot_stride_bytes: int = 32768,
) -> SRAMCheckResult:
    """Statically validate an Ascend Cube GEMM tile config against silicon SRAM & bank rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if kb.sku_warning:
        warnings.append(kb.sku_warning)
    elif not kb.is_live_verified:
        warnings.append(
            f"{kb.arch_id} is an experimental public-source profile (live_silicon_verified=false); "
            "re-verify SRAM limits on real hardware."
        )

    if M <= 0 or N <= 0 or K <= 0:
        errors.append(f"Matrix dimensions M={M}, N={N}, K={K} must all be positive.")
    if L1B_STAGES < 1:
        errors.append(f"L1B_STAGES={L1B_STAGES} must be >= 1.")
    if BM <= 0 or BM % 16 != 0:
        errors.append(f"BM={BM} must be a positive multiple of 16.")
    if BN_CAP <= 0 or BN_CAP % 16 != 0:
        errors.append(f"BN_CAP={BN_CAP} must be a positive multiple of 16.")
    if BK_L1 <= 0 or BK_L0 <= 0 or BK_L1 % BK_L0 != 0:
        errors.append(f"BK_L1={BK_L1} must be divisible by BK_L0={BK_L0}.")
    elif (BK_L1 // BK_L0) % 2 != 0:
        errors.append(f"NUM_SUB=BK_L1/BK_L0={BK_L1 // BK_L0} must be even for static ping-pong unroll-by-2.")
    if K > 0 and BK_L1 > 0 and K % BK_L1 != 0:
        errors.append(f"K={K} must be divisible by BK_L1={BK_L1}.")
    if N > 0 and N % 16 != 0:
        errors.append(f"N={N} must be divisible by 16 (Cube fractal N).")

    l1a_bytes = (BM * K * elem_bytes) if resident_l1a else (2 * BM * BK_L1 * elem_bytes)
    l1b_bytes = max(L1B_STAGES, 0) * BN_CAP * BK_L1 * elem_bytes
    l1_used = l1a_bytes + l1b_bytes
    if l1_used > kb.l1_bytes:
        errors.append(
            f"L1 overflow on {kb.arch_id}: L1A({l1a_bytes // 1024}KB) + L1B({l1b_bytes // 1024}KB) "
            f"= {l1_used // 1024}KB > {kb.l1_bytes // 1024}KB."
        )

    l0a_slot = BM * BK_L0 * elem_bytes
    l0b_slot = BN_CAP * BK_L0 * elem_bytes
    if l0a_slot > kb.l0a_bank_bytes:
        errors.append(f"L0A slot {l0a_slot // 1024}KB > physical bank {kb.l0a_bank_bytes // 1024}KB.")
    if l0b_slot > kb.l0b_bank_bytes:
        errors.append(f"L0B slot {l0b_slot // 1024}KB > physical bank {kb.l0b_bank_bytes // 1024}KB.")
    if l0_slot_stride_bytes < kb.l0a_bank_bytes:
        errors.append(
            f"L0 ping-pong stride {l0_slot_stride_bytes}B < {kb.l0a_bank_bytes}B physical bank size "
            "(triggers hardware error 507015 on dav-c220)."
        )

    l0c_used = BM * BN_CAP * acc_bytes
    if l0c_used > kb.l0c_bytes:
        errors.append(f"L0C overflow: {l0c_used // 1024}KB > {kb.l0c_bytes // 1024}KB.")

    total_fracts = max(N, 0) // 16
    base_f = total_fracts // kb.aic_cores
    rem_f = total_fracts % kb.aic_cores
    max_n = (base_f + (1 if rem_f > 0 else 0)) * 16
    min_n = base_f * 16
    if max_n > BN_CAP and BN_CAP > 0:
        waves_max = math.ceil(max_n / BN_CAP)
        if waves_max > 1:
            warnings.append(
                f"Max core assigns {max_n} cols > BN_CAP={BN_CAP} ({waves_max} N-tiles/core); "
                "consider raising BN_CAP to match max_core_n_cols for 1-wave execution."
            )
    imbalance = (max_n / min_n) if min_n > 0 else float("inf")
    if min_n == 0:
        warnings.append(
            f"N={N} < {kb.aic_cores * 16}: {kb.aic_cores - total_fracts} AIC cores have my_n_total=0 "
            "(ensure idle AIC cores still consume/clear PDL flags or CrossCoreWaitFlag)."
        )

    eff_bn = min(max_n, BN_CAP) if max_n > 0 else BN_CAP
    cube_erratum = (BM // 16) * (eff_bn // 16) < 10
    if cube_erratum:
        warnings.append(
            f"Cube tile ({BM // 16}x{eff_bn // 16} < 10 fractals): PipeBarrier<PIPE_M>() is required after Mmad."
        )

    return SRAMCheckResult(
        ok=len(errors) == 0,
        l1_used_bytes=l1_used,
        l1_limit_bytes=kb.l1_bytes,
        l0a_slot_bytes=l0a_slot,
        l0b_slot_bytes=l0b_slot,
        l0c_used_bytes=l0c_used,
        cube_erratum_needed=cube_erratum,
        max_core_n_cols=max_n,
        min_core_n_cols=min_n,
        n_wave_imbalance_ratio=imbalance,
        errors=errors,
        warnings=warnings,
    )


def check_ub_usage(
    kb: HardwareKB,
    buffers_bytes: dict[str, int],
    *,
    reserve_bytes: int = 8192,
) -> tuple[bool, int, int, list[str]]:
    """Validate AIV Unified Buffer allocation against target UB capacity."""
    total = sum(buffers_bytes.values())
    usable = kb.ub_bytes - reserve_bytes
    errs: list[str] = []
    if total > kb.ub_bytes:
        errs.append(f"UB hard overflow on {kb.arch_id}: {total // 1024}KB > {kb.ub_bytes // 1024}KB.")
    elif total > usable:
        errs.append(
            f"UB exceeds safe margin ({usable // 1024}KB with {reserve_bytes // 1024}KB reserve): {total // 1024}KB."
        )
    return (len(errs) == 0, total, kb.ub_bytes, errs)


def _safe_int(val: Any, default: int = 0) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _infer_block_k_from_triton_code(code: str) -> int:
    candidates: list[int] = []
    for pat in (
        r"BLOCK_K(?:\s*:\s*tl\.constexpr)?\s*=\s*(\d+)",
        r"tl\.arange\(\s*0\s*,\s*(\d+)\s*\)",
    ):
        for m in re.finditer(pat, code):
            candidates.append(int(m.group(1)))
    return max(candidates) if candidates else 0


def _strip_python_comments(code: str) -> str:
    """Remove Python `# ...` comments so comment strings cannot bypass static code checks."""
    try:
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)
        return tokenize.untokenize(tok for tok in tokens if tok.type != tokenize.COMMENT)
    except (tokenize.TokenError, IndentationError):
        return re.sub(r"#[^\n]*", "", code)


_ZERO_SCALE_GUARD_RE = re.compile(
    r"(?:"
    r"tl\.where\s*\([^)]*(?:absmax|row_max|max_abs|scale|denom)[^)]*(?:==|<=|>|!=)\s*0(?:\.0)?"
    r"|inv_scale\s*=\s*tl\.where\s*\("
    r"|safe_scale\s*="
    r"|tl\.maximum\s*\([^)]*(?:absmax|row_max|max_abs|scale)[^)]*,\s*1e-?\d+"
    r"|(?:absmax|row_max|max_abs|scale)\s*\+\s*1e-?\d+"
    r")",
    re.IGNORECASE,
)


def static_lint_kernel_source(
    kb: HardwareKB,
    code: str,
    *,
    backend: str = "triton-ascend",
    tile_spec: dict[str, Any] | None = None,
    require_zero_scale_guard: bool = False,
    forbid_eigh_svd: bool = False,
) -> StaticKernelLintResult:
    """Pre-compile static safety gate across Ascend, NVIDIA GPU, and ML Training backends."""
    errors: list[str] = []
    warnings: list[str] = []
    est_ub: int | None = None
    spec = tile_spec or {}

    if not code or not code.strip():
        errors.append("Generated candidate source is empty.")
        return StaticKernelLintResult(False, backend, None, errors, warnings)

    if backend == "triton-ascend":
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"Python/Triton syntax error at line {exc.lineno}: {exc.msg}")
        if "@triton.jit" not in code:
            errors.append("Triton-Ascend candidate must define at least one @triton.jit kernel.")
        if "tl.program_id" not in code:
            errors.append("Triton-Ascend kernel must index program blocks via tl.program_id(...).")

        spec_bk = _safe_int(spec.get("BLOCK_K", spec.get("BK_L1")), 0)
        spec_bm = _safe_int(spec.get("BLOCK_M", spec.get("BM", 1)), 1)
        spec_st = _safe_int(spec.get("num_stages", spec.get("L1B_STAGES", 1)), 1)
        if spec_bk is None or spec_bm is None or spec_st is None:
            errors.append("Non-integer tile_spec parameter(s) provided for Triton-Ascend kernel.")
            spec_bk, spec_bm, spec_st = spec_bk or 0, spec_bm or 1, spec_st or 1

        inferred_bk = _infer_block_k_from_triton_code(code)
        block_k = max(spec_bk, inferred_bk)
        block_m = max(1, spec_bm)
        stages = max(1, spec_st)
        if block_k > 0 and kb.ub_bytes > 0:
            elem_factor = _safe_int(spec.get("ub_bytes_per_elem", 14), 14) or 14
            est_ub = block_m * block_k * elem_factor * min(stages, 2)
            usable = kb.ub_bytes - 8192
            if est_ub > kb.ub_bytes:
                errors.append(
                    f"Triton UB overflow risk on {kb.arch_id}: estimated {est_ub // 1024}KB "
                    f"(BLOCK_M={block_m}, BLOCK_K={block_k}, stages={stages}) > {kb.ub_bytes // 1024}KB physical UB."
                )
            elif est_ub > usable:
                warnings.append(
                    f"Triton UB near limit on {kb.arch_id}: estimated {est_ub // 1024}KB > safe {usable // 1024}KB."
                )
        code_no_comments = _strip_python_comments(code)
        if require_zero_scale_guard and not _ZERO_SCALE_GUARD_RE.search(code_no_comments):
            errors.append(
                "Missing explicit zero-scale guard (e.g., inv_scale = tl.where(row_max > 0.0, 127.0 / row_max, 0.0)) "
                "for dynamic quantization kernel (bare tl.clamp on output does not prevent 0/0 NaN)."
            )
        if "extract_slice" in code and block_k >= 4096:
            warnings.append("Using extract_slice with wide BLOCK_K >= 4096 often inflates UB pressure on dav-c220.")

        # Ascend 910C / Triton-Ascend AST pre-flight rules (livelock, 507035 ADDR_MISALIGN, launch tax)
        triton_rep = lint_ascend_triton_source(code, target=kb.arch_id)
        for finding in triton_rep.findings:
            if finding.rule_id == "TRITON_SYNTAX_ERROR":
                continue
            formatted = f"{finding.rule_id} (line {finding.line}): {finding.message} Fix: {finding.fix_hint}"
            if finding.severity == "error":
                errors.append(formatted)
            else:
                warnings.append(formatted)

    elif backend == "ascend-c":
        if "KERNEL_TYPE_AIV_ONLY" in code and re.search(r"SyncAll\s*<\s*true\s*>\s*\(\s*\)", code):
            errors.append(
                "Forbidden zero-arg SyncAll<true>() inside KERNEL_TYPE_AIV_ONLY (hangs indefinitely on dav-c220)."
            )
        if "KERNEL_TYPE_AIV_ONLY" in code and "KERNEL_TYPE_AIC_ONLY" in code:
            errors.append("Multiple KERNEL_TASK_TYPE definitions in one translation unit (split AIV/AIC/MIX files).")
        stride_m = re.search(r"L0_SLOT_STRIDE_BYTES\s*=\s*(\d+)", code)
        if stride_m:
            stride = int(stride_m.group(1))
            if kb.l0a_bank_bytes > 0 and stride < kb.l0a_bank_bytes:
                errors.append(
                    f"L0_SLOT_STRIDE_BYTES={stride} < {kb.l0a_bank_bytes}B dual-bank spacing "
                    "(triggers error 507015 on dav-c220)."
                )
        if "CrossCoreSetFlag<0x0" in code and "AIV" in code:
            warnings.append("Verify CrossCoreSetFlag mode: AIV->AIC in MIX requires mode <0x2>, not <0x0>.")

    elif backend in ("metax-triton", "metax-maca"):
        if backend == "metax-triton":
            try:
                ast.parse(code)
            except SyntaxError as exc:
                errors.append(f"Python/Triton syntax error at line {exc.lineno}: {exc.msg}")
            if "@triton.jit" not in code:
                errors.append("MetaX Triton candidate must define at least one @triton.jit kernel.")
            if "tl.program_id" not in code:
                errors.append("MetaX Triton kernel must index grid blocks via tl.program_id(...).")
            if re.search(r"input_precision\s*=\s*['\"]ieee['\"]", code):
                errors.append(
                    "METAX_FORBID_IEEE_DOT_ON_16BIT: input_precision='ieee' disables native 16-bit MMA on MetaX C550; "
                    "use tl.dot(..., allow_tf32=False) with FP32 accumulator instead."
                )
        smem_cap = int(kb.raw.get("sram_bytes", {}).get("shared_mem_per_ap", 65536))
        smem_est = _safe_int(spec.get("shared_mem_bytes", 0), 0)
        head_d = _safe_int(spec.get("BLOCK_D", spec.get("head_dim", 0)), 0) or 0
        bn = _safe_int(spec.get("BLOCK_N", 0), 0) or 0
        bm = _safe_int(spec.get("BLOCK_M", 0), 0) or 0
        stages = _safe_int(spec.get("num_stages", 2), 2) or 2
        spec_nw = _safe_int(spec.get("num_warps", 4), 4)
        code_nws = [int(m.group(1)) for m in re.finditer(r"num_warps\s*=\s*(\d+)", code)]
        eff_nw = max([spec_nw or 0, *code_nws])
        if eff_nw > 16:
            errors.append(
                f"METAX_WAVE64_MAX_WARPS_16: num_warps={eff_nw} exceeds Wave64 1,024-thread launch cap on MetaX C550 "
                "(warp_size=64 -> num_warps <= 16; validated on fla-org/flash-linear-attention#2311)."
            )
        if (spec_nw == 8 or 8 in code_nws) and head_d >= 128 and "tl.dot" in code:
            errors.append(
                "METAX_FLAT_GRID_NO_NUM_WARPS_8: num_warps=8 on D>=128 tl.dot causes silent numerical corruption "
                "(diff > 0.2) in Triton 3.6.0 MACA; use num_warps=2 or 4."
            )
        if bm >= 128 and head_d >= 128 and eff_nw <= 2:
            errors.append(
                f"METAX_PRI_MEM_4KB_PER_THREAD: BLOCK_M={bm}, BLOCK_D={head_d}, num_warps={eff_nw} risks exceeding "
                "MACA's 4 KB/thread private-memory hard cap (pri_mem_sz); cap BT<=64 with num_warps>=4."
            )
        if smem_est is None:
            errors.append("Non-integer shared_mem_bytes in MetaX tile_spec.")
        else:
            # Estimate attention K+V+Q SMEM footprint if explicit bytes not provided:
            # (BLOCK_M * BLOCK_D + 2 * stages * BLOCK_N * BLOCK_D) * 2 bytes (BF16/FP16)
            inferred_smem = (bm * head_d + 2 * stages * bn * head_d) * 2 if (head_d > 0 and bn > 0) else 0
            eff_smem = max(smem_est, inferred_smem)
            if eff_smem > smem_cap:
                errors.append(
                    f"METAX_SMEM_64KB_LIMIT: estimated shared memory {eff_smem}B ({eff_smem // 1024}KB) > "
                    f"{smem_cap}B (64KB) per-AP cap on MetaX C550 (use BLOCK_N=16 and BLOCK_M=32 for D=256)."
                )
            if stages < 2:
                warnings.append(
                    "METAX_KEEP_NUM_STAGES_2: num_stages=1 loses software pipelining (~3.8x slower on MetaX C550); "
                    "shrink BLOCK_N to 16 instead of dropping num_stages."
                )

    elif backend in ("rocm-triton", "amd-rocm-triton"):
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"Python/Triton syntax error at line {exc.lineno}: {exc.msg}")
        if "@triton.jit" not in code:
            errors.append("AMD ROCm Triton candidate must define at least one @triton.jit kernel.")
        if "tl.program_id" not in code:
            errors.append("AMD ROCm Triton kernel must index grid blocks via tl.program_id(...).")
        spec_nw = _safe_int(spec.get("num_warps", 4), 4)
        code_nws = [int(m.group(1)) for m in re.finditer(r"num_warps\s*=\s*(\d+)", code)]
        eff_nw = max([spec_nw or 0, *code_nws])
        if eff_nw <= 0 or eff_nw > 16:
            errors.append(
                f"ROCM_WAVE64_MAX_WARPS_16: num_warps={eff_nw} invalid on CDNA 3 Wave64 (must be in 1..16)."
            )
        lds_cap = int(kb.raw.get("sram_bytes", {}).get("lds_per_cu", 65536))
        smem_est = _safe_int(spec.get("shared_mem_bytes", 0), 0)
        if smem_est is not None and smem_est > lds_cap:
            errors.append(f"ROCM_LDS_64KB_CAP: shared memory {smem_est}B exceeds gfx942 64KB LDS/CU cap.")

    elif backend == "nvidia-triton":
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"Python/Triton syntax error at line {exc.lineno}: {exc.msg}")
        if "@triton.jit" not in code:
            errors.append("NVIDIA Triton candidate must define at least one @triton.jit kernel.")
        if "tl.program_id" not in code:
            errors.append("NVIDIA Triton kernel must index grid blocks via tl.program_id(...).")
        spec_nw = _safe_int(spec.get("num_warps", 4), 4)
        if spec_nw is None or spec_nw <= 0 or (spec_nw & (spec_nw - 1)) != 0 or spec_nw > 32:
            errors.append(f"Invalid NVIDIA Triton num_warps={spec.get('num_warps')} (must be power of 2 in 1..32).")
        smem_est = _safe_int(spec.get("shared_mem_bytes", 0), 0)
        h100_cap = int(kb.raw.get("sram_bytes", {}).get("h100_smem_per_sm", 233472))
        if smem_est is not None and smem_est > h100_cap:
            errors.append(f"NVIDIA shared memory {smem_est // 1024}KB exceeds H100 SM cap ({h100_cap // 1024}KB).")

    elif backend == "nvidia-cuda":
        if "__global__" not in code:
            errors.append("NVIDIA CUDA candidate must define a `__global__` kernel.")
        smem_est = _safe_int(spec.get("shared_mem_bytes", 0), 0)
        h100_cap = int(kb.raw.get("sram_bytes", {}).get("h100_smem_per_sm", 233472))
        if smem_est is not None and smem_est > h100_cap:
            errors.append(f"NVIDIA CUDA shared memory {smem_est // 1024}KB exceeds H100 SM cap ({h100_cap // 1024}KB).")

    elif backend == "pytorch-train":
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"Python syntax error at line {exc.lineno}: {exc.msg}")
            tree = None
        if "def optimizer_step" not in code:
            errors.append("ML training candidate must export `def optimizer_step(params, grads, state, lr, step_idx)`.")
        if tree is not None and forbid_eigh_svd:
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        if alias.name in ("eigh", "svd", "svdvals", "eig", "pinv"):
                            errors.append(
                                f"FORBIDDEN_EIGH_SVD: AST detected disallowed import `{alias.name}` "
                                "(use zero-eigh Newton-Schulz or diagonal/EMA preconditioning)."
                            )
                elif isinstance(node, ast.Call):
                    fn = node.func
                    name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                    if name in ("eigh", "svd", "svdvals", "eig", "pinv"):
                        errors.append(
                            f"FORBIDDEN_EIGH_SVD: AST detected disallowed `{name}()` call "
                            "(use zero-eigh Newton-Schulz or diagonal/EMA preconditioning)."
                        )
    else:
        errors.append(
            f"Unsupported backend '{backend}'. Expected one of: "
            "'triton-ascend', 'ascend-c', 'metax-triton', 'metax-maca', 'rocm-triton', 'nvidia-triton', 'nvidia-cuda', 'pytorch-train'."
        )

    return StaticKernelLintResult(
        ok=len(errors) == 0,
        backend=backend,
        estimated_ub_bytes=est_ub,
        errors=errors,
        warnings=warnings,
    )
