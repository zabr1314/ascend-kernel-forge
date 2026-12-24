"""Anti-Cheat Benchmark Log Parser & Verification Gate for AscendKernelForge."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


@dataclass
class ShapeBenchRow:
    regime: str  # "L2-HOT" | "L2-COLD"
    shape: tuple[int, int, int]
    aclnn_pair_us: float
    aclnn_out_us: float
    aclnn_nz_us: float | None
    aclnn_lin_us: float
    our_aic_us: float
    serial_us: float
    pdl_us: float
    mix_us: float

    @property
    def pdl_vs_serial_pct(self) -> float:
        return (self.serial_us - self.pdl_us) / self.serial_us * 100.0

    @property
    def pdl_vs_out_pct(self) -> float:
        return (self.aclnn_out_us - self.pdl_us) / self.aclnn_out_us * 100.0

    @property
    def pdl_vs_nz_pct(self) -> float | None:
        if self.aclnn_nz_us is None:
            return None
        return (self.aclnn_nz_us - self.pdl_us) / self.aclnn_nz_us * 100.0

    @property
    def pdl_vs_mix_us(self) -> float:
        return self.mix_us - self.pdl_us


@dataclass
class AntiCheatPolicy:
    max_abs_err: float = 2e-2
    require_mutated_replays: bool = True
    require_n_lt_320_edge_case: bool = True
    require_k_gt_4096_edge_case: bool = True
    require_aclnn_out: bool = True
    require_aclnn_nz: bool = True
    require_l2_cold: bool = True
    forbid_nan: bool = True


@dataclass
class VerificationReport:
    passed_anti_cheat: bool
    correctness_shapes: int
    max_observed_abs_err: float
    mutated_replays_verified: bool
    n_lt_320_verified: bool
    k_gt_4096_verified: bool
    nz_baseline_enabled: bool
    microprobes_us: dict[str, float] = field(default_factory=dict)
    rows: list[ShapeBenchRow] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def summarize(self, regime: str = "L2-COLD") -> dict[str, float | int]:
        sub = [r for r in self.rows if r.regime == regime]
        if not sub:
            return {"count": 0}
        win_out = sum(1 for r in sub if r.pdl_us < r.aclnn_out_us)
        win_nz = sum(1 for r in sub if r.aclnn_nz_us is not None and r.pdl_us < r.aclnn_nz_us)
        win_ser = sum(1 for r in sub if r.pdl_us < r.serial_us)
        win_mix = sum(1 for r in sub if r.pdl_us < r.mix_us)
        gm_out = math.exp(sum(math.log(r.aclnn_out_us / r.pdl_us) for r in sub) / len(sub))
        nz_rows = [r for r in sub if r.aclnn_nz_us is not None]
        gm_nz = math.exp(sum(math.log(r.aclnn_nz_us / r.pdl_us) for r in nz_rows) / len(nz_rows)) if nz_rows else 0.0
        gm_ser = math.exp(sum(math.log(r.serial_us / r.pdl_us) for r in sub) / len(sub))
        return {
            "count": len(sub),
            "pdl_wins_vs_aclnn_out": win_out,
            "pdl_wins_vs_aclnn_nz": win_nz,
            "pdl_wins_vs_serial": win_ser,
            "pdl_wins_vs_mix": win_mix,
            "geomean_speedup_vs_aclnn_out": round(gm_out, 4),
            "geomean_speedup_vs_aclnn_nz": round(gm_nz, 4),
            "geomean_pure_overlap_vs_serial": round(gm_ser, 4),
        }


_PROBE_RE = re.compile(r"^\s+([A-Za-z0-9_<>|()+>-]+)\s*:\s*P50=\s*([0-9.]+)\s*us")
_PASS_RE = re.compile(
    r"^\s+\(\s*(\d+),\s*(\d+),\s*(\d+)\)\s+PASS:\s+Serial=([0-9.eE+-]+)\s+PDL\w*=([0-9.eE+-]+)\s+MIX\w*=([0-9.eE+-]+)"
)
_ROW_RE = re.compile(
    r"^\(\s*(\d+),\s*(\d+),\s*(\d+)\)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+|N/A)\s*\|\s*"
    r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)"
)


def parse_benchmark_log(log_text: str) -> VerificationReport:
    """Parse a verbatim AscendKernelForge / run_bench.py log."""
    probes: dict[str, float] = {}
    rows: list[ShapeBenchRow] = []
    corr_shapes: list[tuple[int, int, int]] = []
    max_err = 0.0
    mutated_ok = False
    nz_ok = False
    regime = "NONE"

    for line in log_text.splitlines():
        if "L2-HOT" in line and "===" in line:
            regime = "L2-HOT"
        elif "L2-COLD" in line and "===" in line:
            regime = "L2-COLD"
        if "mutated ACLGraph replays" in line and "PASS" in line:
            mutated_ok = True
        if "FRACTAL_NZ" in line and "enabled: True" in line:
            nz_ok = True

        pm = _PROBE_RE.match(line)
        if pm:
            probes[pm.group(1)] = float(pm.group(2))
            continue

        cm = _PASS_RE.match(line)
        if cm:
            m, n, k = int(cm.group(1)), int(cm.group(2)), int(cm.group(3))
            corr_shapes.append((m, n, k))
            for g in (4, 5, 6):
                max_err = max(max_err, float(cm.group(g)))
            continue

        if regime in ("L2-HOT", "L2-COLD"):
            rm = _ROW_RE.match(line)
            if rm:
                nz_str = rm.group(6)
                rows.append(
                    ShapeBenchRow(
                        regime=regime,
                        shape=(int(rm.group(1)), int(rm.group(2)), int(rm.group(3))),
                        aclnn_pair_us=float(rm.group(4)),
                        aclnn_out_us=float(rm.group(5)),
                        aclnn_nz_us=None if nz_str == "N/A" else float(nz_str),
                        aclnn_lin_us=float(rm.group(7)),
                        our_aic_us=float(rm.group(8)),
                        serial_us=float(rm.group(9)),
                        pdl_us=float(rm.group(10)),
                        mix_us=float(rm.group(11)),
                    )
                )

    return VerificationReport(
        passed_anti_cheat=True,
        correctness_shapes=len(corr_shapes),
        max_observed_abs_err=max_err,
        mutated_replays_verified=mutated_ok,
        n_lt_320_verified=any(n < 320 for _, n, _ in corr_shapes),
        k_gt_4096_verified=any(k > 4096 for _, _, k in corr_shapes),
        nz_baseline_enabled=nz_ok,
        microprobes_us=probes,
        rows=rows,
    )


def verify_benchmark_log(log_text: str, policy: AntiCheatPolicy | None = None) -> VerificationReport:
    """Parse log and enforce strict anti-cheat gates."""
    pol = policy or AntiCheatPolicy()
    rep = parse_benchmark_log(log_text)
    violations: list[str] = []

    if pol.forbid_nan and re.search(r"\berr=nan\b|\bnan\b", log_text, re.IGNORECASE):
        violations.append("Log contains NaN values.")
    if rep.correctness_shapes == 0:
        violations.append("No correctness PASS lines parsed.")
    if rep.max_observed_abs_err > pol.max_abs_err:
        violations.append(f"max_abs_err={rep.max_observed_abs_err:.2e} exceeds threshold {pol.max_abs_err:.2e}.")
    if pol.require_mutated_replays and not rep.mutated_replays_verified:
        violations.append("Missing 50x mutated-input reused-address ACLGraph replay verification.")
    if pol.require_n_lt_320_edge_case and not rep.n_lt_320_verified:
        violations.append("Missing N < 320 idle-AIC edge-case verification.")
    if pol.require_k_gt_4096_edge_case and not rep.k_gt_4096_verified:
        violations.append("Missing K > 4096 streaming-L1A edge-case verification.")
    if pol.require_l2_cold and not any(r.regime == "L2-COLD" for r in rep.rows):
        violations.append("Missing L2-COLD (>320 MB distinct weight ring) benchmark section.")
    if pol.require_aclnn_nz and not rep.nz_baseline_enabled:
        violations.append("FRACTAL_NZ (format=29) aclnnNZ baseline was not verified/enabled.")
    if pol.require_aclnn_out and not rep.rows:
        violations.append("Missing pre-allocated aclnnOut benchmark rows.")

    rep.violations = violations
    rep.passed_anti_cheat = len(violations) == 0
    return rep
