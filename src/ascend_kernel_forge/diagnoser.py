"""Ascend C / bisheng / CANN Runtime & 50 MHz Cycle Timeline Diagnoser."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class DiagnosticFinding:
    code: str
    severity: str  # "fatal" | "correctness" | "perf"
    summary: str
    root_cause: str
    recommended_patch: str


@dataclass
class DiagnosticReport:
    findings: list[DiagnosticFinding] = field(default_factory=list)

    @property
    def has_fatal(self) -> bool:
        return any(f.severity in ("fatal", "correctness") for f in self.findings)

    def to_prompt_feedback(self) -> str:
        if not self.findings:
            return "No hardware/compiler failure signatures detected."
        lines = ["Automated Ascend Hardware Diagnostic Findings:"]
        for i, f in enumerate(self.findings, 1):
            lines.append(
                f"{i}. [{f.severity.upper()}] {f.code}: {f.summary}\n"
                f"   Root Cause: {f.root_cause}\n"
                f"   Required Fix: {f.recommended_patch}"
            )
        return "\n".join(lines)


_ERROR_RULES: list[tuple[re.Pattern[str], DiagnosticFinding]] = [
    (
        re.compile(r"507015|L0A read/write conflict|L0B read/write conflict", re.IGNORECASE),
        DiagnosticFinding(
            code="L0_BANK_CONFLICT_507015",
            severity="fatal",
            summary="Hardware L0A/L0B read-write conflict during overlapped LoadData + Mmad.",
            root_cause=(
                "Ping and pong L0A/L0B slots share the same physical 32 KB bank on dav-c220, "
                "or bisheng emitted dynamic-register SET_FLAG/WAIT_FLAG inside a non-unrolled loop."
            ),
            recommended_patch=(
                "Space ping/pong L0A & L0B slots by exact 32768 bytes (16384 halfs: 0x0 and 0x8000), "
                "statically unroll the inner sub-loop by 2 with compile-time EVENT_ID3/EVENT_ID4, "
                "and add PipeBarrier<PIPE_M>() after Mmad when (BM/16)*(BN/16) < 10."
            ),
        ),
    ),
    (
        re.compile(r"write on-chip buffer is out of bounds|L1 > 512KB|out of L1|buffer overflow.*L1", re.IGNORECASE),
        DiagnosticFinding(
            code="L1_SRAM_OVERFLOW",
            severity="fatal",
            summary="MTE instruction exceeded physical L1 SRAM bounds (512 KB on Ascend 910B4).",
            root_cause=(
                "Combined L1A + L1B buffers exceeded 512 KB, or RESIDENT_L1A was used with K > 4096 "
                "without falling back to double-buffered streaming L1A."
            ),
            recommended_patch=(
                "Enforce static_assert(L1A_bytes + L1B_bytes <= 512 * 1024), reduce L1B_STAGES or BK_L1, "
                "and guard RESIDENT_L1A with K <= 4096."
            ),
        ),
    ),
    (
        re.compile(r"UB.*overflow|exceed.*unified buffer|out of UB|UB memory.*not enough", re.IGNORECASE),
        DiagnosticFinding(
            code="UB_OVERFLOW",
            severity="fatal",
            summary="Vector kernel Unified Buffer allocation exceeded 192 KB (dav-c220).",
            root_cause="Row/tile working buffers (FP16 + FP32 + double-buffering) exceeded 192 KB UB.",
            recommended_patch=(
                "Tile along K (e.g., CHUNK=1024 or 2048 elements) or reduce active FP32 scratch buffers "
                "so total UB stays <= 184 KB."
            ),
        ),
    ),
    (
        re.compile(r"EXIT=124|TIMEOUT|timed out|SyncAll.*hang", re.IGNORECASE),
        DiagnosticFinding(
            code="KERNEL_HANG_OR_TIMEOUT",
            severity="fatal",
            summary="Kernel hung or hit execution timeout.",
            root_cause=(
                "Common causes on dav-c220: (1) calling zero-arg SyncAll<true>() inside KERNEL_TYPE_AIV_ONLY; "
                "(2) mismatched CrossCoreSetFlag<0x0> instead of <0x2> across AIV->AIC; "
                "(3) idle AIC cores returning early before consuming flags/CrossCoreWaitFlag; "
                "(4) unbalanced SetFlag/WaitFlag pairs."
            ),
            recommended_patch=(
                "Never call SyncAll<true>() in AIV_ONLY; use mode <0x2> for AIV->AIC CrossCoreSetFlag in MIX; "
                "ensure all 20 AIC cores always execute flag wait/clear before my_n_total == 0 early return."
            ),
        ),
    ),
    (
        re.compile(r"stale flags", re.IGNORECASE),
        DiagnosticFinding(
            code="STALE_PDL_FLAGS",
            severity="correctness",
            summary="Zero-epoch PDL flags or aiv_done slots remained non-zero after kernel completion.",
            root_cause=(
                "Either an idle AIC core (N < 320) skipped poll_and_clear_flag, or host verification summed "
                "uninitialized cacheline padding ints instead of strided flags[::16]."
            ),
            recommended_patch=(
                "Execute poll_and_clear_flag unconditionally on all 20 AIC cores before checking my_n_total == 0, "
                "and verify flags[::16].sum() == 0."
            ),
        ),
    ),
    (
        re.compile(r"err=nan|MISMATCH.*nan|\bnan\b", re.IGNORECASE),
        DiagnosticFinding(
            code="CROSS_STREAM_NAN_OR_UNSYNCED_INIT",
            severity="correctness",
            summary="NaN observed in kernel output.",
            root_cause=(
                "Often caused by launching a custom stream kernel before torch.npu.synchronize() completes "
                "default-stream random tensor initialization, or missing MTE3_S fence before SyncAll<true>()."
            ),
            recommended_patch=(
                "Call torch.npu.synchronize() after allocating/initializing inputs before custom-stream launch, "
                "and insert SetFlag/WaitFlag<MTE3_S> before SyncAll<true>() in MIX kernels."
            ),
        ),
    ),
    (
        re.compile(r"Multiple kernel functions are detected", re.IGNORECASE),
        DiagnosticFinding(
            code="MULTI_KERNEL_PER_TU_WARNING",
            severity="perf",
            summary="bisheng warned about multiple __global__ kernels in one translation unit.",
            root_cause="Multiple kernels share a single .cpp file (safe if same KERNEL_TASK_TYPE, dangerous if mixed).",
            recommended_patch=(
                "Ensure every .cpp file uses strictly one KERNEL_TASK_TYPE (separate AIV_ONLY, AIC_ONLY, MIX files)."
            ),
        ),
    ),
    (
        re.compile(r"no matching function for call to.*(CrossCore|SyncAll|Fixpipe|Silu)", re.IGNORECASE),
        DiagnosticFinding(
            code="ASCENDC_API_MISMATCH",
            severity="fatal",
            summary="Ascend C intrinsic signature mismatch or disallowed call inside non-MIX TU.",
            root_cause="MIX-only intrinsics instantiated inside AIV_ONLY/AIC_ONLY TU or unsupported template arg.",
            recommended_patch=(
                "Guard MIX-only CrossCoreSetFlag/CrossCoreWaitFlag/SyncAll<true> behind `if constexpr` template flags "
                "so they are discarded in AIV_ONLY/AIC_ONLY translation units."
            ),
        ),
    ),
]


def diagnose_failure(log_text: str) -> DiagnosticReport:
    """Analyze compiler, CANN runtime, or verifier failure output into structured patch guidance."""
    findings: list[DiagnosticFinding] = []
    seen_codes: set[str] = set()
    for pattern, template in _ERROR_RULES:
        if pattern.search(log_text) and template.code not in seen_codes:
            findings.append(template)
            seen_codes.add(template.code)
    return DiagnosticReport(findings=findings)


def diagnose_timeline(
    *,
    aiv_standalone_us: float,
    aiv_in_pdl_us: float,
    handoff_us: float,
    pdl_e2e_us: float,
    mix_e2e_us: float,
    serial_e2e_us: float,
) -> DiagnosticReport:
    """Detect subtle microarchitectural performance pathologies from 50 MHz cycle timelines."""
    findings: list[DiagnosticFinding] = []
    if aiv_standalone_us > 0 and aiv_in_pdl_us > aiv_standalone_us * 1.6:
        findings.append(
            DiagnosticFinding(
                code="L2_COHERENCE_STORM",
                severity="perf",
                summary=(
                    f"AIV runtime inflated {aiv_in_pdl_us / aiv_standalone_us:.2f}x under PDL "
                    f"({aiv_standalone_us:.2f} -> {aiv_in_pdl_us:.2f} us)."
                ),
                root_cause="20 AIC cores polling gm_dcci too aggressively or serial AIV gm_dcci saturating L2 directory.",
                recommended_patch=(
                    "Use 1-shot MTE2/MTE3 flag bursts on AIV (zero gm_dcci) and add ~64-iter scalar backoff on AIC."
                ),
            )
        )
    if handoff_us > 1.5:
        findings.append(
            DiagnosticFinding(
                code="HIGH_HANDOFF_LATENCY",
                severity="perf",
                summary=f"Cross-core handoff delay is {handoff_us:.2f} us (> 1.5 us target).",
                root_cause="AIV barrier polling cadence too coarse or AIC backoff interval too long.",
                recommended_patch="Tune AIC scalar backoff to 32-64 iters and broadcast all 20 flags in 1 MTE3 burst.",
            )
        )
    if pdl_e2e_us > serial_e2e_us:
        findings.append(
            DiagnosticFinding(
                code="PDL_FORK_JOIN_EXCEEDS_OVERLAP",
                severity="perf",
                summary=f"PDL ({pdl_e2e_us:.2f} us) is slower than Serial ({serial_e2e_us:.2f} us).",
                root_cause="Tiny shape overlap window is smaller than dual-stream fork/join + flag sync overhead.",
                recommended_patch="Dispatch Serial path automatically for tiny shapes below the overlap threshold.",
            )
        )
    if mix_e2e_us > pdl_e2e_us + 2.0:
        findings.append(
            DiagnosticFinding(
                code="SINGLE_OP_MIX_FFTS_TAX",
                severity="perf",
                summary=f"Single-op MIX ({mix_e2e_us:.2f} us) trails Dual-Stream PDL ({pdl_e2e_us:.2f} us) by {mix_e2e_us - pdl_e2e_us:.2f} us.",
                root_cause="Single-op FFTS+ MIX launch/teardown + barrier tax (~4.6-7.5 us) exceeds in-kernel savings.",
                recommended_patch="Use Zero-Epoch Dual-Stream PDL for single Producer-Consumer pairs; fuse multiple stages before choosing MIX.",
            )
        )
    return DiagnosticReport(findings=findings)
