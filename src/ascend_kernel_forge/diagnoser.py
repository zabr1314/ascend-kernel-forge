"""Ascend C / Triton-Ascend / bisheng / CANN Runtime & 50 MHz Cycle Timeline Diagnoser."""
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
        re.compile(
            r"OutOfResources|out of resource.*ub|vector register spill|ub size.*exceed",
            re.IGNORECASE,
        ),
        DiagnosticFinding(
            code="TRITON_UB_OVERFLOW",
            severity="fatal",
            summary="Triton-Ascend kernel exceeded physical Unified Buffer capacity (192 KB on dav-c220).",
            root_cause=(
                "BLOCK_K / BLOCK_M / num_stages kept too many simultaneous FP16/FP32 vector tensors live "
                "in UB (or extract_slice doubled live temporaries) for wide K (e.g. K >= 8192)."
            ),
            recommended_patch=(
                "Loop/tile along K with BLOCK_K <= 2048 (or 1024 for FP32 accumulators), drop unnecessary "
                "extract_slice copies, set num_stages=1 or 2, and load x1/x2 directly by pointer offset."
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
        re.compile(r"static_assert\s+failed", re.IGNORECASE),
        DiagnosticFinding(
            code="STATIC_ASSERT_FAILED",
            severity="fatal",
            summary="Compile-time static_assert invariant failed inside Ascend C kernel.",
            root_cause="Tile dimensions or buffer bytes violated an explicit compile-time SRAM/alignment static_assert.",
            recommended_patch="Read the failing static_assert expression in the compiler stderr tail and adjust BM/BN/BK_L1/stages accordingly.",
        ),
    ),
    (
        re.compile(r"CMake Error|error:\s+[^\n]+(?:was not declared|expected|undeclared|cannot convert)|bisheng.*error:", re.IGNORECASE),
        DiagnosticFinding(
            code="CMAKE_OR_BISHENG_BUILD_ERROR",
            severity="fatal",
            summary="CMake or bisheng/Ascend C C++ compilation failed.",
            root_cause="Missing header/symbol, template type mismatch, or syntax error in generated Ascend C source.",
            recommended_patch="Inspect the exact line number and symbol in the raw compiler stderr tail and patch the C++ code cleanly.",
        ),
    ),
    (
        re.compile(r"CompilationError|Failed to compile.*triton|triton\.runtime\.errors", re.IGNORECASE),
        DiagnosticFinding(
            code="TRITON_COMPILATION_ERROR",
            severity="fatal",
            summary="Triton-Ascend compiler failed to lower kernel IR to CANN/BiSheng.",
            root_cause="Unsupported Triton op/dtype lowering or invalid constexpr shape/stride signature.",
            recommended_patch=(
                "Replace unsupported ops with explicit tl.load/tl.store + FP32 math, keep block sizes power-of-2 "
                "or 16-aligned, and guard NPU-specific extension calls behind capability checks."
            ),
        ),
    ),
    (
        re.compile(r"Traceback \(most recent call last\)|(?:SyntaxError|NameError|TypeError|AttributeError|ImportError):", re.IGNORECASE),
        DiagnosticFinding(
            code="PYTHON_RUNTIME_TRACEBACK",
            severity="fatal",
            summary="Python/Triton candidate raised a host-side exception during import or launch.",
            root_cause="Syntax error, undefined identifier, wrong launch signature, or missing import in candidate module.",
            recommended_patch="Check the traceback in the raw stderr tail and ensure the module exposes the exact harness entrypoint contract.",
        ),
    ),
    (
        re.compile(r"EZ9999|507035|aclrtLaunchKernel.*failed|RuntimeError:.*NPU error", re.IGNORECASE),
        DiagnosticFinding(
            code="CANN_RUNTIME_ERROR",
            severity="fatal",
            summary="CANN runtime / AICore execution fault (EZ9999 / 507035 / launch failure).",
            root_cause="Out-of-bounds global memory address, misaligned pointer/stride, or illegal core grid.",
            recommended_patch=(
                "Verify tl.load/tl.store masks on tail tiles, enforce 16-element/32B alignment, and verify "
                "grid dimensions respect hardware AIC/AIV core limits."
            ),
        ),
    ),
    (
        re.compile(r"group_list.*mismatch|sentinel.*not written|stride-2.*fail", re.IGNORECASE),
        DiagnosticFinding(
            code="GROUP_LIST_STRIDE_MISMATCH",
            severity="correctness",
            summary="MoE group_list boundary or sentinel indexing mismatch (stride-2 / empty group).",
            root_cause="Kernel assumed contiguous stride-1 group offsets instead of honoring stride/sentinel pairs.",
            recommended_patch=(
                "Index group_list with explicit stride parameter and write sentinel/zero-token rows cleanly "
                "without skipping empty groups."
            ),
        ),
    ),
    (
        re.compile(
            r"zero[- ]scale\s*(?:fail|error|nan|inf|violation)|scale\s*==\s*0\.0.*(?:nan|inf|fail)|inf in quant|q_diff\s*(?:!=|>)\s*1|q_diff\s*=\s*(?:[2-9]|\d{2,})",
            re.IGNORECASE,
        ),
        DiagnosticFinding(
            code="QUANT_SCALE_OR_BITEXACT_FAIL",
            severity="correctness",
            summary="Dynamic quantization produced zero-scale NaN/Inf or excessive q_diff (> 1 LSB) vs reference.",
            root_cause="All-zero activation row divided by 0.0, missing scale store, or quantization math diverged from FP32 spec.",
            recommended_patch=(
                "Set scale = row_max / 127.0 and inv_scale = tl.where(row_max > 0.0, 127.0 / row_max, 0.0), "
                "store per-row scale to scale_ptr, and compute absmax/rounding in FP32."
            ),
        ),
    ),
    (
        re.compile(r"ACCURACY_FAIL|max_abs_err\s*exceeded|AssertionError:.*(?:mismatch|max_abs|err=)", re.IGNORECASE),
        DiagnosticFinding(
            code="NUMERIC_ACCURACY_MISMATCH",
            severity="correctness",
            summary="Candidate output exceeded numeric accuracy tolerance vs PyTorch reference.",
            root_cause="Indexing bug (e.g., missing tl.program_id row stride), wrong mask, or precision loss in FP16 accumulation.",
            recommended_patch="Verify row/col pointer math with tl.program_id(0), accumulate reductions in FP32, and check boundary masks.",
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
        re.compile(r"(?:err|output|scale|val)\s*=\s*nan\b|MISMATCH[^\n]*\bnan\b|contains\s+nan\b", re.IGNORECASE),
        DiagnosticFinding(
            code="CROSS_STREAM_NAN_OR_UNSYNCED_INIT",
            severity="correctness",
            summary="NaN observed in kernel output.",
            root_cause=(
                "Often caused by launching a custom stream kernel before torch.npu.synchronize() completes "
                "default-stream random tensor initialization, division by zero on all-zero rows, or missing MTE3_S fence."
            ),
            recommended_patch=(
                "Call torch.npu.synchronize() after allocating/initializing inputs before custom-stream launch, "
                "guard division by zero in FP32, and insert SetFlag/WaitFlag<MTE3_S> before SyncAll<true>()."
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
    """Analyze compiler, CANN runtime, Triton-Ascend, or verifier failure output into structured patch guidance."""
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
