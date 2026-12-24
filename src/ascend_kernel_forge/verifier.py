"""Anti-Cheat Benchmark Log, Immutable Kernel JSON & Multi-Seed ML Training Verifier."""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import pathlib
import re
import stat
import sys
from dataclasses import dataclass, field
from typing import Any

from .sandbox import verify_referee_payload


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
        return (self.serial_us - self.pdl_us) / self.serial_us * 100.0 if self.serial_us > 0 else 0.0

    @property
    def pdl_vs_out_pct(self) -> float:
        return (self.aclnn_out_us - self.pdl_us) / self.aclnn_out_us * 100.0 if self.aclnn_out_us > 0 else 0.0

    @property
    def pdl_vs_nz_pct(self) -> float | None:
        if self.aclnn_nz_us is None or self.aclnn_nz_us <= 0:
            return None
        return (self.aclnn_nz_us - self.pdl_us) / self.aclnn_nz_us * 100.0

    @property
    def pdl_vs_mix_us(self) -> float:
        return self.mix_us - self.pdl_us


@dataclass
class SingleOpBenchRow:
    regime: str  # "L2-HOT" | "L2-COLD"
    shape_label: str
    baseline_us: float
    candidate_us: float
    max_abs_err: float
    q_diff: int = 0

    @property
    def speedup(self) -> float:
        return self.baseline_us / self.candidate_us if self.candidate_us > 0 else 0.0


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
class SingleOpAntiCheatPolicy:
    """Strict anti-cheat policy for Triton/CUDA/Ascend single-operator benchmarks."""

    max_abs_err: float = 1e-2
    max_q_diff: int = 1
    require_mutated_replays: bool = True
    require_zero_row_guard: bool = True
    require_wide_k_edge_case: bool = True
    require_l2_cold: bool = True
    min_shapes: int = 3
    forbid_nan: bool = True


@dataclass
class MLTrainingAntiCheatPolicy:
    """Strict scientific rigor policy distilled from DualPolarMuon & modded-nanogpt Track 3."""

    min_seeds: int = 4
    max_p_value: float = 0.05
    max_wallclock_overhead_ratio: float = 2.5
    require_zero_eigh_svd: bool = True
    require_deterministic: bool = True
    require_strict_improvement: bool = True


def _safe_geomean_ratios(pairs: list[tuple[float, float]]) -> float:
    valid = [(num, den) for num, den in pairs if num > 0.0 and den > 0.0]
    if not valid:
        return 0.0
    return math.exp(sum(math.log(num / den) for num, den in valid) / len(valid))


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
    single_op_rows: list[SingleOpBenchRow] = field(default_factory=list)
    zero_row_verified: bool = False
    max_observed_q_diff: int = 0
    ml_metrics: dict[str, Any] = field(default_factory=dict)
    trace_metrics: dict[str, Any] = field(default_factory=dict)
    workflow_metrics: dict[str, Any] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)

    def summarize(self, regime: str = "L2-COLD") -> dict[str, Any]:
        if self.ml_metrics:
            return dict(self.ml_metrics)
        if self.trace_metrics:
            return dict(self.trace_metrics)
        if self.workflow_metrics:
            return dict(self.workflow_metrics)

        sub = [r for r in self.rows if r.regime == regime and r.pdl_us > 0]
        if sub:
            win_out = sum(1 for r in sub if r.aclnn_out_us > 0 and r.pdl_us < r.aclnn_out_us)
            win_nz = sum(1 for r in sub if r.aclnn_nz_us is not None and r.aclnn_nz_us > 0 and r.pdl_us < r.aclnn_nz_us)
            win_ser = sum(1 for r in sub if r.serial_us > 0 and r.pdl_us < r.serial_us)
            win_mix = sum(1 for r in sub if r.mix_us > 0 and r.pdl_us < r.mix_us)
            gm_out = _safe_geomean_ratios([(r.aclnn_out_us, r.pdl_us) for r in sub])
            gm_nz = _safe_geomean_ratios([(r.aclnn_nz_us, r.pdl_us) for r in sub if r.aclnn_nz_us is not None])
            gm_ser = _safe_geomean_ratios([(r.serial_us, r.pdl_us) for r in sub])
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

        sop = [r for r in self.single_op_rows if r.regime == regime and r.baseline_us > 0 and r.candidate_us > 0]
        if not sop:
            return {"count": 0}
        wins = sum(1 for r in sop if r.candidate_us < r.baseline_us)
        gm_sp = _safe_geomean_ratios([(r.baseline_us, r.candidate_us) for r in sop])
        min_sp = min(r.speedup for r in sop)
        max_sp = max(r.speedup for r in sop)
        return {
            "count": len(sop),
            "wins_vs_baseline": wins,
            "geomean_speedup_vs_baseline": round(gm_sp, 4),
            "min_speedup_vs_baseline": round(min_sp, 4),
            "max_speedup_vs_baseline": round(max_sp, 4),
        }


_PROBE_RE = re.compile(r"^\s+([A-Za-z0-9_<>|()+>-]+)\s*:\s*P50=\s*([0-9.]+)\s*us")
_PASS_RE = re.compile(
    r"^\s+\(\s*(\d+),\s*(\d+),\s*(\d+)\)\s+PASS:\s+Serial=([0-9.eE+-]+)\s+PDL\w*=([0-9.eE+-]+)\s+MIX\w*=([0-9.eE+-]+)"
)
_ROW_RE = re.compile(
    r"^\(\s*(\d+),\s*(\d+),\s*(\d+)\)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+|N/A)\s*\|\s*"
    r"([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)"
)
_SINGLE_OP_ROW_RE = re.compile(
    r"^\s*OP_BENCH\s+(L2-HOT|L2-COLD)\s+shape=([^\s|]+)\s*\|\s*baseline_us=([0-9.]+)\s*\|\s*"
    r"candidate_us=([0-9.]+)\s*\|\s*max_abs_err=([0-9.eE+-]+)(?:\s*\|\s*q_diff=(\d+))?"
)
_BAD_NAN_INF_RE = re.compile(
    r"(?:err|val|max_abs_err|scale|output|serial|pdl|mix)\s*=\s*(?:nan|inf|-inf)\b"
    r"|MISMATCH[^\n]*\b(?:nan|inf)\b"
    r"|contains\s+(?:nan|inf)\b"
    r"|(?<!no\s)(?<!zero\s)(?<!without\s)\bnan\b(?!-?free|-?safe|\s*guard|\s*fix|\s*check)",
    re.IGNORECASE,
)


def _shape_has_wide_k(shape_label: str) -> bool:
    dims = [int(x) for x in re.findall(r"\d+", shape_label)]
    return bool(dims) and dims[-1] > 4096


def parse_benchmark_log(log_text: str) -> VerificationReport:
    """Parse a verbatim AscendKernelForge / run_bench.py or immutable harness log."""
    probes: dict[str, float] = {}
    rows: list[ShapeBenchRow] = []
    single_op_rows: list[SingleOpBenchRow] = []
    corr_shapes: list[tuple[int, int, int]] = []
    max_err = 0.0
    max_q_diff = 0
    mutated_ok = False
    nz_ok = False
    zero_row_ok = False
    wide_k_ok = False
    regime = "NONE"

    for line in log_text.splitlines():
        if "L2-HOT" in line and "===" in line:
            regime = "L2-HOT"
        elif "L2-COLD" in line and "===" in line:
            regime = "L2-COLD"
        if ("mutated ACLGraph replays" in line or "mutated replays" in line) and "PASS" in line:
            mutated_ok = True
        if "FRACTAL_NZ" in line and "enabled: True" in line:
            nz_ok = True
        if ("zero-row" in line.lower() or "zero_row" in line.lower()) and "PASS" in line:
            zero_row_ok = True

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

        sm = _SINGLE_OP_ROW_RE.match(line)
        if sm:
            r_regime = sm.group(1)
            shape_lbl = sm.group(2)
            base_us = float(sm.group(3))
            cand_us = float(sm.group(4))
            err_val = float(sm.group(5))
            q_diff = int(sm.group(6)) if sm.group(6) is not None else 0
            max_err = max(max_err, err_val)
            max_q_diff = max(max_q_diff, q_diff)
            if _shape_has_wide_k(shape_lbl):
                wide_k_ok = True
            single_op_rows.append(
                SingleOpBenchRow(
                    regime=r_regime,
                    shape_label=shape_lbl,
                    baseline_us=base_us,
                    candidate_us=cand_us,
                    max_abs_err=err_val,
                    q_diff=q_diff,
                )
            )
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

    corr_count = len(corr_shapes) if corr_shapes else len(single_op_rows)
    return VerificationReport(
        passed_anti_cheat=True,
        correctness_shapes=corr_count,
        max_observed_abs_err=max_err,
        mutated_replays_verified=mutated_ok,
        n_lt_320_verified=any(n < 320 for _, n, _ in corr_shapes),
        k_gt_4096_verified=any(k > 4096 for _, _, k in corr_shapes) or wide_k_ok,
        nz_baseline_enabled=nz_ok,
        microprobes_us=probes,
        rows=rows,
        single_op_rows=single_op_rows,
        zero_row_verified=zero_row_ok,
        max_observed_q_diff=max_q_diff,
    )


def verify_benchmark_log(log_text: str, policy: AntiCheatPolicy | None = None) -> VerificationReport:
    """Parse GEMM+PDL log and enforce strict anti-cheat gates."""
    pol = policy or AntiCheatPolicy()
    rep = parse_benchmark_log(log_text)
    violations: list[str] = []

    if pol.forbid_nan and _BAD_NAN_INF_RE.search(log_text):
        violations.append("Log contains NaN/Inf values.")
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
    if any(r.pdl_us <= 0 or r.aclnn_out_us <= 0 for r in rep.rows):
        violations.append("Invalid non-positive latency (<= 0 us) detected in benchmark rows.")
    if pol.require_aclnn_nz and not rep.nz_baseline_enabled:
        violations.append("FRACTAL_NZ (format=29) aclnnNZ baseline was not verified/enabled.")
    if pol.require_aclnn_out and not rep.rows:
        violations.append("Missing pre-allocated aclnnOut benchmark rows.")

    rep.violations = violations
    rep.passed_anti_cheat = len(violations) == 0
    return rep


def verify_single_op_log(log_text: str, policy: SingleOpAntiCheatPolicy | None = None) -> VerificationReport:
    """Parse single-operator log and enforce strict anti-cheat gates."""
    pol = policy or SingleOpAntiCheatPolicy()
    rep = parse_benchmark_log(log_text)
    violations: list[str] = []

    if pol.forbid_nan and _BAD_NAN_INF_RE.search(log_text):
        violations.append("Log contains NaN/Inf values.")
    cold_rows = [r for r in rep.single_op_rows if r.regime == "L2-COLD"]
    if pol.require_l2_cold and len(cold_rows) < pol.min_shapes:
        violations.append(
            f"Only {len(cold_rows)} L2-COLD OP_BENCH rows parsed (minimum {pol.min_shapes} L2-COLD shapes required)."
        )
    elif len(rep.single_op_rows) < pol.min_shapes:
        violations.append(
            f"Only {len(rep.single_op_rows)} OP_BENCH rows parsed (minimum {pol.min_shapes} shapes required)."
        )
    if any(r.baseline_us <= 0 or r.candidate_us <= 0 for r in rep.single_op_rows):
        violations.append("Invalid non-positive latency (<= 0 us) detected in single-op benchmark rows.")
    if rep.max_observed_abs_err > pol.max_abs_err:
        violations.append(f"max_abs_err={rep.max_observed_abs_err:.2e} exceeds threshold {pol.max_abs_err:.2e}.")
    if rep.max_observed_q_diff > pol.max_q_diff:
        violations.append(f"max_q_diff={rep.max_observed_q_diff} exceeds threshold {pol.max_q_diff}.")
    if pol.require_mutated_replays and not rep.mutated_replays_verified:
        violations.append("Missing mutated-input reused-address replay verification.")
    if pol.require_zero_row_guard and not rep.zero_row_verified:
        violations.append("Missing all-zero row zero-scale guard PASS verification.")
    if pol.require_wide_k_edge_case and not rep.k_gt_4096_verified:
        violations.append("Missing wide-K (>4096) UB-safe shape verification.")

    rep.violations = violations
    rep.passed_anti_cheat = len(violations) == 0
    return rep


def verify_structured_harness_result(
    result: dict[str, Any],
    policy: SingleOpAntiCheatPolicy | None = None,
    *,
    hmac_secret: bytes | None = None,
) -> VerificationReport:
    """Verify machine-generated JSON written directly by an immutable framework kernel harness."""
    pol = policy or SingleOpAntiCheatPolicy()
    rows: list[SingleOpBenchRow] = []
    max_err = 0.0
    max_q_diff = 0
    wide_k_ok = False
    violations: list[str] = []

    if result.get("harness_contract") != "akf_immutable_harness_v1":
        violations.append("Missing immutable framework harness signature (akf_immutable_harness_v1).")
    if hmac_secret is not None and not verify_referee_payload(result, hmac_secret):
        violations.append("FAIL_CLOSED_HMAC_INVALID: referee_hmac_sha256 signature missing or tampered.")
    if result.get("has_nan_or_inf") and pol.forbid_nan:
        violations.append("Harness detected NaN/Inf in candidate output tensors.")

    for item in result.get("rows", []):
        row = SingleOpBenchRow(
            regime=str(item.get("regime", "L2-COLD")),
            shape_label=str(item.get("shape", "")),
            baseline_us=float(item.get("baseline_us", 0.0)),
            candidate_us=float(item.get("candidate_us", 0.0)),
            max_abs_err=float(item.get("max_abs_err", 0.0)),
            q_diff=int(item.get("q_diff", 0)),
        )
        max_err = max(max_err, row.max_abs_err)
        max_q_diff = max(max_q_diff, row.q_diff)
        if _shape_has_wide_k(row.shape_label):
            wide_k_ok = True
        rows.append(row)

    mutated_ok = bool(result.get("mutated_replays_passed", False))
    zero_row_ok = bool(result.get("zero_row_passed", False))
    cold_rows = [r for r in rows if r.regime == "L2-COLD"]

    if pol.require_l2_cold and len(cold_rows) < pol.min_shapes:
        violations.append(f"Only {len(cold_rows)} L2-COLD rows verified (minimum {pol.min_shapes} required).")
    if any(r.baseline_us <= 0 or r.candidate_us <= 0 for r in rows):
        violations.append("Invalid non-positive latency (<= 0 us) detected.")
    if max_err > pol.max_abs_err:
        violations.append(f"max_abs_err={max_err:.2e} exceeds threshold {pol.max_abs_err:.2e}.")
    if max_q_diff > pol.max_q_diff:
        violations.append(f"max_q_diff={max_q_diff} exceeds threshold {pol.max_q_diff}.")
    if pol.require_mutated_replays and not mutated_ok:
        violations.append("50x mutated-input reused-address replay check failed or missing.")
    if pol.require_zero_row_guard and not zero_row_ok:
        violations.append("All-zero row zero-scale guard check failed or missing.")
    if pol.require_wide_k_edge_case and not wide_k_ok:
        violations.append("Wide-K (>4096) shape check missing.")

    return VerificationReport(
        passed_anti_cheat=len(violations) == 0,
        correctness_shapes=len(rows),
        max_observed_abs_err=max_err,
        mutated_replays_verified=mutated_ok,
        n_lt_320_verified=False,
        k_gt_4096_verified=wide_k_ok,
        nz_baseline_enabled=False,
        single_op_rows=rows,
        zero_row_verified=zero_row_ok,
        max_observed_q_diff=max_q_diff,
        violations=violations,
    )


def verify_ml_training_result(
    result: dict[str, Any],
    policy: MLTrainingAntiCheatPolicy | None = None,
    *,
    hmac_secret: bytes | None = None,
) -> VerificationReport:
    """Verify multi-seed statistical significance & zero-eigh compliance from `ml_training_harness.py`."""
    pol = policy or MLTrainingAntiCheatPolicy()
    violations: list[str] = []

    if result.get("harness_contract") != "akf_immutable_harness_v1":
        violations.append("Missing immutable framework harness signature (akf_immutable_harness_v1).")
    if hmac_secret is not None and not verify_referee_payload(result, hmac_secret):
        violations.append("FAIL_CLOSED_HMAC_INVALID: referee_hmac_sha256 signature missing or tampered.")
    if result.get("has_nan_or_inf"):
        violations.append("Training diverged with NaN/Inf.")
    if pol.require_zero_eigh_svd and not result.get("zero_eigh_svd_passed", False):
        violations.append("Failed AST zero-eigh/zero-svd contract.")
    if pol.require_deterministic and not result.get("deterministic_passed", False):
        violations.append("Failed deterministic seed-replay parity check.")

    seeds = int(result.get("seeds", 0))
    if seeds < pol.min_seeds:
        violations.append(f"Only {seeds} independent seeds evaluated (minimum {pol.min_seeds} required).")

    p_val = float(result.get("p_value", 1.0))
    rel_red = float(result.get("relative_loss_reduction", 0.0))
    overhead = float(result.get("wallclock_overhead_ratio", 999.0))
    if pol.require_strict_improvement and rel_red <= 0.0:
        violations.append(f"Candidate did not reduce mean validation loss (relative_loss_reduction={rel_red:.4f}).")
    if p_val > pol.max_p_value:
        violations.append(
            f"Not statistically significant across {seeds} seeds: p={p_val:.5f} > alpha={pol.max_p_value}."
        )
    if overhead > pol.max_wallclock_overhead_ratio:
        violations.append(
            f"Wall-clock overhead {overhead:.2f}x exceeds budget {pol.max_wallclock_overhead_ratio:.2f}x."
        )

    ml_metrics = {
        "seeds": seeds,
        "baseline_mean_loss": result.get("baseline_mean_loss"),
        "candidate_mean_loss": result.get("candidate_mean_loss"),
        "relative_loss_reduction": rel_red,
        "t_stat": result.get("t_stat"),
        "p_value": p_val,
        "wallclock_overhead_ratio": overhead,
    }
    return VerificationReport(
        passed_anti_cheat=len(violations) == 0,
        correctness_shapes=seeds,
        max_observed_abs_err=0.0,
        mutated_replays_verified=bool(result.get("deterministic_passed", False)),
        n_lt_320_verified=False,
        k_gt_4096_verified=False,
        nz_baseline_enabled=False,
        ml_metrics=ml_metrics,
        violations=violations,
    )


def _pure_median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def verify_multi_launch_trace(
    rows: list[dict[str, Any]],
    *,
    expected_kernels_per_launch: int = 1,
    require_complete_launches: bool = True,
    min_launches: int = 1,
    allow_duplicate_kernel_names: bool = False,
) -> VerificationReport:
    """Fail-closed multi-launch profiler trace verifier (distilled from cann/cannbot-skills#2268).

    Enforces atomic launch grouping so single-spike flat truncation cannot sever
    multi-kernel launches, NaN/Inf durations cannot collapse medians to 0.0 us,
    duplicate kernel rows within a launch cannot spoof completeness, and partial
    CSV corruption cannot be silently skipped.
    """
    violations: list[str] = []
    if expected_kernels_per_launch < 1:
        violations.append("INVALID_POLICY: expected_kernels_per_launch must be >= 1.")
    if min_launches < 1:
        violations.append("INVALID_POLICY: min_launches must be >= 1.")
    if not isinstance(rows, list) or not rows:
        violations.append("EMPTY_TRACE_ROWS: no profiler trace rows provided.")
        return VerificationReport(
            passed_anti_cheat=False,
            correctness_shapes=0,
            max_observed_abs_err=0.0,
            mutated_replays_verified=False,
            n_lt_320_verified=False,
            k_gt_4096_verified=False,
            nz_baseline_enabled=False,
            trace_metrics={"valid_launches": 0, "launch_median_us": None},
            violations=violations,
        )

    grouped_valid: dict[str, list[float]] = {}
    seen_kernels: dict[str, set[str]] = {}
    corrupt_rows = 0
    non_finite_rows = 0
    non_positive_rows = 0
    duplicate_kernel_rows = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            corrupt_rows += 1
            violations.append(f"CORRUPT_TRACE_ROW: row {idx} is not a mapping.")
            continue
        raw_lid = row.get("launch_id")
        if raw_lid is None or isinstance(raw_lid, bool) or not str(raw_lid).strip():
            corrupt_rows += 1
            violations.append(f"CORRUPT_TRACE_ROW: row {idx} missing valid launch_id.")
            continue
        lid = str(raw_lid).strip()
        grouped_valid.setdefault(lid, [])

        raw_dur = row.get("duration_us")
        if raw_dur is None or isinstance(raw_dur, bool) or (isinstance(raw_dur, str) and "_" in raw_dur):
            corrupt_rows += 1
            violations.append(f"CORRUPT_TRACE_ROW: row {idx} (launch={lid}) has invalid duration_us={raw_dur!r}.")
            continue
        try:
            dur = float(raw_dur)
        except (TypeError, ValueError):
            corrupt_rows += 1
            violations.append(f"CORRUPT_TRACE_ROW: row {idx} (launch={lid}) has unparseable duration_us={raw_dur!r}.")
            continue
        if not math.isfinite(dur):
            non_finite_rows += 1
            violations.append(f"NON_FINITE_TRACE_DURATION: row {idx} (launch={lid}) has non-finite duration_us={raw_dur!r}.")
            continue
        if dur <= 0.0:
            non_positive_rows += 1
            violations.append(f"NON_POSITIVE_TRACE_DURATION: row {idx} (launch={lid}) has duration_us={dur} <= 0.")
            continue
        raw_kname = row.get("kernel")
        if isinstance(raw_kname, str) and raw_kname.strip():
            kname = raw_kname.strip()
            kset = seen_kernels.setdefault(lid, set())
            if not allow_duplicate_kernel_names and kname in kset:
                duplicate_kernel_rows += 1
                violations.append(
                    f"DUPLICATE_KERNEL_IN_LAUNCH: row {idx} (launch={lid}) repeats kernel={kname!r}."
                )
                continue
            kset.add(kname)
        grouped_valid[lid].append(dur)

    complete_totals: list[float] = []
    incomplete_launches = 0
    for lid, durs in grouped_valid.items():
        if len(durs) != expected_kernels_per_launch:
            incomplete_launches += 1
            if require_complete_launches:
                violations.append(
                    f"INCOMPLETE_LAUNCH_STRUCTURE: launch_id={lid!r} has {len(durs)} valid kernel rows "
                    f"(expected {expected_kernels_per_launch})."
                )
        elif durs:
            complete_totals.append(sum(durs))

    if len(complete_totals) < min_launches:
        violations.append(
            f"INSUFFICIENT_LAUNCHES: only {len(complete_totals)} complete launches "
            f"(minimum {min_launches} required)."
        )

    launch_median = _pure_median(complete_totals) if (complete_totals and not violations) else None
    trace_metrics = {
        "total_rows": len(rows),
        "expected_kernels_per_launch": expected_kernels_per_launch,
        "valid_launches": len(complete_totals),
        "incomplete_launches": incomplete_launches,
        "corrupt_rows": corrupt_rows,
        "non_finite_rows": non_finite_rows,
        "non_positive_rows": non_positive_rows,
        "duplicate_kernel_rows": duplicate_kernel_rows,
        "launch_median_us": round(launch_median, 6) if launch_median is not None else None,
    }
    return VerificationReport(
        passed_anti_cheat=len(violations) == 0,
        correctness_shapes=len(complete_totals),
        max_observed_abs_err=0.0,
        mutated_replays_verified=False,
        n_lt_320_verified=False,
        k_gt_4096_verified=False,
        nz_baseline_enabled=False,
        trace_metrics=trace_metrics,
        violations=violations,
    )


_VALID_WORKFLOW_STATES = frozenset({"pending", "in_progress", "verifying", "success", "failed", "aborted"})
_ALLOWED_WORKFLOW_EDGES: dict[str, frozenset[str]] = {
    "pending": frozenset({"in_progress", "failed", "aborted"}),
    "in_progress": frozenset({"verifying", "success", "failed", "aborted"}),
    "verifying": frozenset({"success", "failed", "aborted"}),
    "success": frozenset(),
    "failed": frozenset(),
    "aborted": frozenset(),
}
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")
_DARWIN_SYSTEM_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def _path_has_symlink_component(path: pathlib.Path, *, base: pathlib.Path | None = None) -> bool:
    """Return True if any traversed path component is a symlink (excluding macOS /var,/tmp,/etc root aliases)."""
    if base is not None:
        cur = base
        for part in path.parts:
            cur = cur / part
            if cur.is_symlink():
                return True
        return False
    if path.is_absolute():
        cur = pathlib.Path(path.anchor)
        for part in path.parts[1:]:
            cur = cur / part
            if cur.is_symlink() and not (sys.platform == "darwin" and str(cur) in _DARWIN_SYSTEM_SYMLINKS):
                return True
        return False
    cur = pathlib.Path.cwd()
    for part in path.parts:
        cur = cur / part
        if cur.is_symlink():
            return True
    return False


def _read_regular_file_nofollow(path: pathlib.Path) -> tuple[bytes | None, str | None]:
    """Open and read a regular file with O_NOFOLLOW|O_NONBLOCK + fstat(S_ISREG) to defeat symlink/FIFO hangs & TOCTOU."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        if exc.errno in (getattr(os, "ELOOP", 62), getattr(os, "EMLINK", 31)):
            return None, "SYMLINK"
        return None, f"OPEN_FAILED:{exc.strerror or exc}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, "NOT_REGULAR_FILE"
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            return fh.read(), None
    finally:
        if fd >= 0:
            os.close(fd)


def verify_workflow_state_transition(
    state_record: dict[str, Any],
    *,
    artifact_root: pathlib.Path | None = None,
    require_verification_passed: bool = True,
    allow_retry_from_failed: bool = False,
) -> VerificationReport:
    """Fail-closed workflow finish gate & artifact SHA-256 verifier (distilled from cann/cannbot#756).

    Enforces a strict finite-state-machine transition graph (blocking direct
    `pending -> success` jumps and terminal state re-entry), requires boolean
    `verification_passed=True`, and verifies on-disk artifact SHA-256 digests
    with symlink-traversal & O_NOFOLLOW/S_ISREG checks. Pass `artifact_root`
    whenever strict directory confinement is required.
    """
    violations: list[str] = []
    if not isinstance(state_record, dict):
        return VerificationReport(
            passed_anti_cheat=False,
            correctness_shapes=0,
            max_observed_abs_err=0.0,
            mutated_replays_verified=False,
            n_lt_320_verified=False,
            k_gt_4096_verified=False,
            nz_baseline_enabled=False,
            workflow_metrics={"status": None, "verified_artifacts": 0},
            violations=["INVALID_STATE_RECORD: state_record must be a mapping."],
        )

    status = state_record.get("status")
    if not isinstance(status, str) or status not in _VALID_WORKFLOW_STATES:
        violations.append(f"INVALID_STATE_TRANSITION: unsupported status={status!r}.")
        status_str = str(status)
    else:
        status_str = status

    transitions = state_record.get("transitions")
    valid_transitions: list[str] = []
    if not isinstance(transitions, list) or not transitions or not all(
        isinstance(s, str) and s in _VALID_WORKFLOW_STATES for s in transitions
    ):
        violations.append("INVALID_STATE_TRANSITION: transitions history missing or contains unknown states.")
    else:
        valid_transitions = transitions
        if valid_transitions[0] not in ("pending", "in_progress"):
            violations.append(
                f"INVALID_STATE_TRANSITION: illegal initial state {valid_transitions[0]!r} in {valid_transitions}."
            )
        if valid_transitions[-1] != status_str:
            violations.append(
                f"INVALID_STATE_TRANSITION: terminal transition {valid_transitions[-1]!r} "
                f"does not match status {status_str!r}."
            )
        for prev_s, next_s in zip(valid_transitions, valid_transitions[1:]):
            allowed = _ALLOWED_WORKFLOW_EDGES[prev_s]
            if next_s not in allowed and not (allow_retry_from_failed and prev_s == "failed" and next_s == "in_progress"):
                violations.append(
                    f"INVALID_STATE_TRANSITION: illegal edge {prev_s!r} -> {next_s!r} in {valid_transitions}."
                )
        if status_str == "success" and "in_progress" not in valid_transitions:
            violations.append(
                "INVALID_STATE_TRANSITION: cannot reach 'success' without passing through 'in_progress'."
            )

    verified_artifacts = 0
    if status_str == "success":
        if require_verification_passed and state_record.get("verification_passed") is not True:
            violations.append(
                "MISSING_VERIFICATION_GATE: finish --status success requires verification_passed=True."
            )

        artifacts = state_record.get("artifacts")
        if not isinstance(artifacts, dict) or not artifacts:
            violations.append(
                "MISSING_ARTIFACTS: finish --status success requires a non-empty SHA-256 artifact manifest."
            )
        else:
            resolved_root = artifact_root.resolve() if artifact_root is not None else None
            for raw_path, expected_hex in artifacts.items():
                if not isinstance(raw_path, str) or not raw_path.strip():
                    violations.append("INVALID_ARTIFACT_PATH: empty artifact path in manifest.")
                    continue
                if not isinstance(expected_hex, str) or len(expected_hex) != 64 or not all(c in _HEX_CHARS for c in expected_hex):
                    violations.append(f"INVALID_ARTIFACT_DIGEST: {raw_path!r} does not have a valid 64-hex SHA-256.")
                    continue

                rel = pathlib.Path(raw_path)
                if resolved_root is not None:
                    if rel.is_absolute() or ".." in rel.parts:
                        violations.append(f"ARTIFACT_PATH_ESCAPE: {raw_path!r} escapes artifact_root.")
                        continue
                    if _path_has_symlink_component(rel, base=resolved_root):
                        violations.append(f"ARTIFACT_SYMLINK_REJECTED: {raw_path!r} traverses a symlink.")
                        continue
                    target_path = resolved_root / rel
                    try:
                        target_path.resolve().relative_to(resolved_root)
                    except ValueError:
                        violations.append(f"ARTIFACT_PATH_ESCAPE: {raw_path!r} resolves outside artifact_root.")
                        continue
                else:
                    if ".." in rel.parts:
                        violations.append(f"ARTIFACT_PATH_ESCAPE: {raw_path!r} contains parent traversal '..'.")
                        continue
                    if _path_has_symlink_component(rel, base=None):
                        violations.append(f"ARTIFACT_SYMLINK_REJECTED: {raw_path!r} traverses a symlink.")
                        continue
                    target_path = rel if rel.is_absolute() else (pathlib.Path.cwd() / rel)

                data, read_err = _read_regular_file_nofollow(target_path)
                if read_err == "SYMLINK":
                    violations.append(f"ARTIFACT_SYMLINK_REJECTED: {raw_path!r} is a symlink.")
                    continue
                if read_err is not None or data is None:
                    violations.append(f"ARTIFACT_MISSING: {raw_path!r} is missing or not a regular file ({read_err}).")
                    continue
                if not data:
                    violations.append(f"ARTIFACT_EMPTY: {raw_path!r} is 0 bytes.")
                    continue
                actual_hex = hashlib.sha256(data).hexdigest()
                if not hmac.compare_digest(actual_hex.lower(), expected_hex.lower()):
                    violations.append(
                        f"ARTIFACT_SHA256_MISMATCH: {raw_path!r} expected {expected_hex[:12]}... got {actual_hex[:12]}..."
                    )
                    continue
                verified_artifacts += 1

    workflow_metrics = {
        "status": status_str,
        "transitions_count": len(valid_transitions),
        "verified_artifacts": verified_artifacts,
    }
    return VerificationReport(
        passed_anti_cheat=len(violations) == 0,
        correctness_shapes=verified_artifacts,
        max_observed_abs_err=0.0,
        mutated_replays_verified=False,
        n_lt_320_verified=False,
        k_gt_4096_verified=False,
        nz_baseline_enabled=False,
        workflow_metrics=workflow_metrics,
        violations=violations,
    )
