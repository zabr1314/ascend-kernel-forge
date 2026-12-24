"""Hardware Silicon Knowledge Base & Static SRAM / Wave-Balance Validator."""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
KB_DIR = REPO_ROOT / "hardware_kb"

KB_ALIASES = {
    "dav-c220": "dav_c220_910b4.json",
    "910b": "dav_c220_910b4.json",
    "910b4": "dav_c220_910b4.json",
    "ascend910b4": "dav_c220_910b4.json",
    "910c": "dav_c220_910b4.json",
    "arch22": "dav_c220_910b4.json",
    "arch35": "arch35_ascend950.json",
    "950": "arch35_ascend950.json",
    "950pr": "arch35_ascend950.json",
    "950dt": "arch35_ascend950.json",
    "ascend950dt": "arch35_ascend950.json",
    "a5": "arch35_ascend950.json",
}


@dataclass
class HardwareKB:
    arch_id: str
    raw: dict[str, Any]

    @property
    def aic_cores(self) -> int:
        return int(self.raw["topology"]["aic_cores"])

    @property
    def aiv_cores(self) -> int:
        return int(self.raw["topology"]["aiv_cores"])

    @property
    def l1_bytes(self) -> int:
        return int(self.raw["sram_bytes"]["l1"])

    @property
    def ub_bytes(self) -> int:
        return int(self.raw["sram_bytes"]["ub"])

    @property
    def l0a_bank_bytes(self) -> int:
        return int(self.raw["sram_bytes"]["l0a_bank"])

    @property
    def l0b_bank_bytes(self) -> int:
        return int(self.raw["sram_bytes"]["l0b_bank"])

    @property
    def l0c_bytes(self) -> int:
        return int(self.raw["sram_bytes"]["l0c"])

    @property
    def invariants(self) -> list[dict[str, str]]:
        return list(self.raw.get("hard_invariants", []))

    def format_prompt_constraints(self) -> str:
        lines = [
            f"Target Ascend Architecture: {self.arch_id} ({', '.join(self.raw.get('soc_examples', []))})",
            (
                f"Topology: {self.aic_cores} AIC + {self.aiv_cores} AIV | "
                f"SRAM: L1={self.l1_bytes // 1024}KB, UB={self.ub_bytes // 1024}KB, "
                f"L0A_bank={self.l0a_bank_bytes // 1024}KB, L0B_bank={self.l0b_bank_bytes // 1024}KB, "
                f"L0C={self.l0c_bytes // 1024}KB"
            ),
            "Mandatory Hardware Invariants:",
        ]
        for inv in self.invariants:
            lines.append(f"  - [{inv['severity'].upper()}] {inv['id']}: {inv['rule']}")
        probes = self.raw.get("measured_microprobes_us", {})
        if probes:
            lines.append("Verified Micro-Probe Latencies (NPUGraph P50 us):")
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


def load_kb(target: str = "dav-c220") -> HardwareKB:
    key = target.strip().lower()
    fname = KB_ALIASES.get(key)
    if fname is not None:
        path = KB_DIR / fname
    else:
        path = pathlib.Path(target)
    if not path.exists():
        raise FileNotFoundError(f"Unknown hardware KB target '{target}'. Available: {sorted(KB_ALIASES)}")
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
    """Statically validate an Ascend Cube GEMM tile config against real silicon SRAM & bank rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if BM <= 0 or BM % 16 != 0:
        errors.append(f"BM={BM} must be a positive multiple of 16.")
    if BN_CAP <= 0 or BN_CAP % 16 != 0:
        errors.append(f"BN_CAP={BN_CAP} must be a positive multiple of 16.")
    if BK_L1 <= 0 or BK_L0 <= 0 or BK_L1 % BK_L0 != 0:
        errors.append(f"BK_L1={BK_L1} must be divisible by BK_L0={BK_L0}.")
    elif (BK_L1 // BK_L0) % 2 != 0:
        errors.append(f"NUM_SUB=BK_L1/BK_L0={BK_L1 // BK_L0} must be even for static ping-pong unroll-by-2.")
    if K % BK_L1 != 0:
        errors.append(f"K={K} must be divisible by BK_L1={BK_L1}.")
    if N % 16 != 0:
        errors.append(f"N={N} must be divisible by 16 (Cube fractal N).")

    l1a_bytes = (BM * K * elem_bytes) if resident_l1a else (2 * BM * BK_L1 * elem_bytes)
    l1b_bytes = L1B_STAGES * BN_CAP * BK_L1 * elem_bytes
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

    # Fractal-aligned N partitioning across AIC cores
    total_fracts = N // 16
    base_f = total_fracts // kb.aic_cores
    rem_f = total_fracts % kb.aic_cores
    max_n = (base_f + (1 if rem_f > 0 else 0)) * 16
    min_n = base_f * 16
    if max_n > BN_CAP:
        waves_max = math.ceil(max_n / BN_CAP)
        waves_min = math.ceil(min_n / BN_CAP) if min_n > 0 else 0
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
