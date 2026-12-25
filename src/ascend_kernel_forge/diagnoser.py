"""Multi-Backend Compiler, Runtime, Statistical & 50 MHz Cycle Timeline Diagnoser.

Covers Huawei Ascend (Ascend C / Triton-Ascend / CANN / bisheng),
NVIDIA GPU (CUDA / Triton / ptxas), and ML Training / Optimizer rigor.
"""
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
        lines = ["Automated Multi-Backend Diagnostic Findings:"]
        for i, f in enumerate(self.findings, 1):
            lines.append(
                f"{i}. [{f.severity.upper()}] {f.code}: {f.summary}\n"
                f"   Root Cause: {f.root_cause}\n"
                f"   Required Fix: {f.recommended_patch}"
            )
        return "\n".join(lines)


_ERROR_RULES: list[tuple[re.Pattern[str], DiagnosticFinding]] = [
    # --- Huawei Ascend dav-c220 / CANN / Triton-Ascend ---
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
            r"ub overflow,\s*requires\s+\d+\s+bits\s+while\s+\d+\s+bits\s+available|OutOfResources(?![^\n]*shared\s*memory)[^\n]*ub|out of resource.*ub|vector register spill|ub size.*exceed",
            re.IGNORECASE,
        ),
        DiagnosticFinding(
            code="TRITON_UB_OVERFLOW",
            severity="fatal",
            summary="Triton-Ascend kernel exceeded physical Unified Buffer capacity (192 KiB / 1,572,864 bits on Ascend 910B/910C).",
            root_cause=(
                "BLOCK_K / BLOCK_M / 3D broadcast tiles (e.g. FP32 (2, 128, 128) double-buffered = 256 KiB = 2,097,152 bits "
                "in Ascend/sglang#1238) kept too many simultaneous FP16/FP32 tensors live in UB."
            ),
            recommended_patch=(
                "Flatten contiguous 3D copies to UB-bounded 1D chunks (<= 16 KiB payload, BLOCK_SIZE <= 4096 FP32) or tile "
                "along K/V with BLOCK_K <= 2048 (or 2D <= 64x64 FP32); drop extract_slice copies and run `akf lint-triton`."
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
            recommended_patch="Tile along K (CHUNK=1024/2048) or reduce active FP32 scratch buffers <= 184 KB.",
        ),
    ),
    # --- MetaX C500/C550 MXMACA / Triton ---
    (
        re.compile(r"Required:\s*\d+\s*>\s*65536|shared\s*memory.*65536|exceeds.*64\s*KB.*shared", re.IGNORECASE),
        DiagnosticFinding(
            code="METAX_SMEM_64KB_OVERFLOW",
            severity="fatal",
            summary="MetaX C550 per-AP shared memory overflow (> 65,536 bytes / 64 KB).",
            root_cause="BLOCK_N=64 with num_stages=2 at D=128 or generic D=256 tile requested > 65,536 B shared memory.",
            recommended_patch=(
                "Keep num_stages=2 (do NOT drop to num_stages=1) and set BLOCK_N=16 (with BLOCK_M=32 for D=256 "
                "or high-batch short extend) so shared memory stays <= 65,536 B."
            ),
        ),
    ),
    (
        re.compile(r"maca.*error|mcError|mxmaca.*fail|hipError", re.IGNORECASE),
        DiagnosticFinding(
            code="METAX_MACA_RUNTIME_ERROR",
            severity="fatal",
            summary="MetaX MXMACA runtime execution fault.",
            root_cause="Out-of-bounds KV index (e.g. unguarded negative kv_indices), int32 offset overflow, or invalid grid.",
            recommended_patch="Normalize negative kv_indices cleanly, cast large offsets to int64, and guard tail masks.",
        ),
    ),
    # --- NVIDIA CUDA / Triton / ptxas ---
    (
        re.compile(r"spill stores|spill loads|bytes stack frame|local memory spill", re.IGNORECASE),
        DiagnosticFinding(
            code="PTXAS_REGISTER_SPILL",
            severity="perf",
            summary="NVIDIA ptxas spilled registers to local memory.",
            root_cause="Live accumulator / unrolled tile footprint exceeded per-thread register cap (255 regs/thread).",
            recommended_patch="Reduce BLOCK_K / num_stages or use __launch_bounds__ / warp-level shuffle reductions.",
        ),
    ),
    (
        re.compile(r"out of resource:\s*shared memory|exceeds.*shared memory|cudaErrorInvalidConfiguration.*shared", re.IGNORECASE),
        DiagnosticFinding(
            code="CUDA_SHARED_MEM_OVERFLOW",
            severity="fatal",
            summary="NVIDIA kernel exceeded physical per-SM shared memory limit (164 KB A100 / 228 KB H100).",
            root_cause="Pipeline stages * tile footprint exceeded dynamic SMEM budget.",
            recommended_patch="Reduce num_stages or tile size and call cudaFuncSetAttribute(MaxDynamicSharedMemorySize) if needed.",
        ),
    ),
    (
        re.compile(r"illegal memory access|CUDA error:\s*an illegal|misaligned address", re.IGNORECASE),
        DiagnosticFinding(
            code="CUDA_ILLEGAL_MEMORY_ACCESS",
            severity="fatal",
            summary="NVIDIA GPU illegal or misaligned global/shared memory access.",
            root_cause="Missing boundary mask on tail tiles, out-of-bounds block index, or unaligned vectorized load.",
            recommended_patch="Guard all loads/stores with `mask = offs < N` and check pointer alignment before float4/int4 vectorization.",
        ),
    ),
    # --- ML Training & Optimizer Rigor ---
    (
        re.compile(r"FORBIDDEN_EIGH_SVD", re.IGNORECASE),
        DiagnosticFinding(
            code="FORBIDDEN_EIGH_SVD",
            severity="fatal",
            summary="Candidate violated zero-eigh / zero-svd AST contract.",
            root_cause="Candidate called linalg.eigh/svd instead of lightweight Newton-Schulz or diagonal/EMA preconditioning.",
            recommended_patch="Remove all eigh/svd calls; use O(d) diagonal/EMA RMS preconditioning or 3-5 step Newton-Schulz.",
        ),
    ),
    (
        re.compile(r"TRAINING_LOSS_DIVERGED", re.IGNORECASE),
        DiagnosticFinding(
            code="TRAINING_LOSS_DIVERGED",
            severity="fatal",
            summary="Training/optimizer candidate diverged to NaN/Inf.",
            root_cause="Step size amplification or unguarded denominator caused exploding updates.",
            recommended_patch="Add eps >= 1e-8 to preconditioning denominators, clip per-step update norm, and keep effective LR bounded.",
        ),
    ),
    # --- Generic Compiler / Runtime / Verification ---
    (
        re.compile(r"static_assert\s+failed", re.IGNORECASE),
        DiagnosticFinding(
            code="STATIC_ASSERT_FAILED",
            severity="fatal",
            summary="Compile-time static_assert invariant failed.",
            root_cause="Tile dimensions or buffer bytes violated an explicit compile-time SRAM/alignment static_assert.",
            recommended_patch="Inspect the failing static_assert expression in the raw compiler stderr tail and adjust tile parameters.",
        ),
    ),
    (
        re.compile(r"CMake Error|error:\s+[^\n]+(?:was not declared|expected|undeclared|cannot convert)|bisheng.*error:", re.IGNORECASE),
        DiagnosticFinding(
            code="CMAKE_OR_BISHENG_BUILD_ERROR",
            severity="fatal",
            summary="CMake or C++/Ascend C compilation failed.",
            root_cause="Missing header/symbol, template type mismatch, or syntax error in generated source.",
            recommended_patch="Inspect the exact line number and symbol in the raw compiler stderr tail and patch cleanly.",
        ),
    ),
    (
        re.compile(r"CompilationError|Failed to compile.*triton|triton\.runtime\.errors", re.IGNORECASE),
        DiagnosticFinding(
            code="TRITON_COMPILATION_ERROR",
            severity="fatal",
            summary="Triton compiler failed to lower kernel IR.",
            root_cause="Unsupported Triton op/dtype lowering or invalid constexpr signature.",
            recommended_patch="Replace unsupported ops with explicit tl.load/tl.store + FP32 math and power-of-2 block sizes.",
        ),
    ),
    (
        re.compile(r"Traceback \(most recent call last\)|(?:SyntaxError|NameError|TypeError|AttributeError|ImportError):", re.IGNORECASE),
        DiagnosticFinding(
            code="PYTHON_RUNTIME_TRACEBACK",
            severity="fatal",
            summary="Candidate raised a host-side Python exception during import or launch.",
            root_cause="Syntax error, undefined identifier, wrong harness entrypoint signature, or missing import.",
            recommended_patch="Check the traceback in the raw stderr tail and match the exact harness entrypoint contract.",
        ),
    ),
    (
        re.compile(
            r"ADDR_MISALIGN|vec error info:\s*0x(?:d000000fb|ad000000cc)|errcode:\(0,\s*0x10000,\s*0\)",
            re.IGNORECASE,
        ),
        DiagnosticFinding(
            code="A910C_ADDR_MISALIGN_507035",
            severity="fatal",
            summary="Ascend 910C AIVEC 507035 ADDR_MISALIGN fault (`errcode:(0, 0x10000, 0)`).",
            root_cause=(
                "Live-verified on Ascend910_9362 (CANN 9.0.0 / Triton 3.2.0): triggered either by (1) a two-sided "
                "vector range mask `(offs >= lo) & (offs < hi)` when `lo` lands mid-block (`vec error info: 0xad000000cc`), "
                "or (2) a 2D `int8`/`uint8` flag buffer viewed as `int32` whose row stride is 32B-aligned (`stride_i32 % 16 == 8`) "
                "instead of 64B-aligned (`vec error info: 0xd000000fb`)."
            ),
            recommended_patch=(
                "1) Replace two-sided `(offs >= lo) & (offs < hi)` with rebased 1-sided prefix mask "
                "`out_lo = tl.maximum(start, lo); lane < (out_hi - out_lo)`; "
                "2) Pad 2D packed `int8->int32` row width to an even word count (`padded_words = (num_words + 1) & ~1`, 64B / 16*int32 stride); "
                "3) Run `akf lint-triton <file.py>` on CPU before launching NPU."
            ),
        ),
    ),
    (
        re.compile(
            r"(?:int64.*atomic_add|atomic_or).*(?:livelock|hang|timeout|124)|CANN 9\.0\.0.*livelock",
            re.IGNORECASE,
        ),
        DiagnosticFinding(
            code="A910C_ATOMIC_LIVELOCK",
            severity="fatal",
            summary="Ascend 910C CANN 9.0.0 / Triton 3.2.0 atomic livelock (100% AICore hang).",
            root_cause=(
                "Un-narrowed `int64` indirect scatter indices or `int64` values in `tl.atomic_add`, or any `tl.atomic_or` "
                "call on AIV cores, livelocks on Ascend910_9362 under CANN 9.0.0 / Triton 3.2.0."
            ),
            recommended_patch=(
                "Ban `tl.atomic_or`; keep scalar row bases in `tl.int64`, explicitly cast indirect vector scatter indices "
                "with `.to(tl.int32)`, pass `tl.int32` values, and coalesce duplicates in UB (`K_OUT=64`) on `int64`/tiny-vocab paths."
            ),
        ),
    ),
    (
        re.compile(r"EZ9999|507035|aclrtLaunchKernel.*failed|RuntimeError:.*NPU error", re.IGNORECASE),
        DiagnosticFinding(
            code="CANN_RUNTIME_ERROR",
            severity="fatal",
            summary="CANN runtime / AICore execution fault (EZ9999 / 507035 / launch failure).",
            root_cause="Out-of-bounds global memory address, misaligned pointer/stride, or illegal core grid.",
            recommended_patch="Verify masks on tail tiles, enforce 16-element/32B (64B for 910C pack) alignment, and check core grid limits.",
        ),
    ),
    (
        re.compile(r"group_list.*mismatch|sentinel.*not written|stride-2.*fail", re.IGNORECASE),
        DiagnosticFinding(
            code="GROUP_LIST_STRIDE_MISMATCH",
            severity="correctness",
            summary="MoE group_list boundary or sentinel indexing mismatch.",
            root_cause="Kernel assumed contiguous stride-1 group offsets instead of honoring stride/sentinel pairs.",
            recommended_patch="Index group_list with explicit stride parameter and handle empty groups cleanly.",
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
            root_cause="All-zero activation row divided by 0.0, missing scale store, or quantization rounding diverged.",
            recommended_patch="Use inv_scale = tl.where(row_max > 0.0, 127.0 / row_max, 0.0), store per-row scale, and round in FP32.",
        ),
    ),
    (
        re.compile(r"ACCURACY_FAIL|max_abs_err\s*exceeded|AssertionError:.*(?:mismatch|max_abs|err=)", re.IGNORECASE),
        DiagnosticFinding(
            code="NUMERIC_ACCURACY_MISMATCH",
            severity="correctness",
            summary="Candidate output exceeded numeric accuracy tolerance vs reference.",
            root_cause="Indexing bug (e.g., missing tl.program_id row stride), wrong mask, or FP16 accumulation drift.",
            recommended_patch="Verify row/col pointer math with tl.program_id(0), accumulate reductions in FP32, and check masks.",
        ),
    ),
    (
        re.compile(r"EXIT=124|TIMEOUT|timed out|SyncAll.*hang", re.IGNORECASE),
        DiagnosticFinding(
            code="KERNEL_HANG_OR_TIMEOUT",
            severity="fatal",
            summary="Kernel or run hung / hit execution timeout.",
            root_cause=(
                "Barrier deadlock, SyncAll<true>() in AIV_ONLY, unconsumed PDL flag, infinite loop, "
                "or Ascend 910C CANN 9.0.0 / Triton 3.2.0 `tl.atomic_or` / `int64 tl.atomic_add` livelock."
            ),
            recommended_patch=(
                "Never call SyncAll<true>() in AIV_ONLY; ensure idle cores clear flags before early return; "
                "on Ascend 910C Triton, ban `tl.atomic_or` and narrow indirect `tl.atomic_add` scatter indices with `.to(tl.int32)`."
            ),
        ),
    ),
    (
        re.compile(r"stale flags", re.IGNORECASE),
        DiagnosticFinding(
            code="STALE_PDL_FLAGS",
            severity="correctness",
            summary="Zero-epoch PDL flags remained non-zero after kernel completion.",
            root_cause="Idle AIC core (N < 320) skipped poll_and_clear_flag or host summed padding ints.",
            recommended_patch="Run poll_and_clear_flag unconditionally on all 20 AIC cores before my_n_total == 0 return.",
        ),
    ),
    (
        re.compile(r"(?:err|output|scale|val|val_loss)\s*=\s*nan\b|MISMATCH[^\n]*\bnan\b|contains\s+nan\b", re.IGNORECASE),
        DiagnosticFinding(
            code="CROSS_STREAM_NAN_OR_UNSYNCED_INIT",
            severity="correctness",
            summary="NaN observed in candidate output.",
            root_cause="Division by zero, unsynced stream init, or diverging update.",
            recommended_patch="Sync device after init, guard zero denominators in FP32, and add MTE3_S fence before SyncAll.",
        ),
    ),
    (
        re.compile(r"Multiple kernel functions are detected", re.IGNORECASE),
        DiagnosticFinding(
            code="MULTI_KERNEL_PER_TU_WARNING",
            severity="perf",
            summary="bisheng warned about multiple __global__ kernels in one translation unit.",
            root_cause="Multiple kernels share a single .cpp file.",
            recommended_patch="Keep strictly one KERNEL_TASK_TYPE per .cpp file.",
        ),
    ),
    (
        re.compile(r"no matching function for call to.*(CrossCore|SyncAll|Fixpipe|Silu)", re.IGNORECASE),
        DiagnosticFinding(
            code="ASCENDC_API_MISMATCH",
            severity="fatal",
            summary="Ascend C intrinsic signature mismatch or disallowed call inside non-MIX TU.",
            root_cause="MIX-only intrinsics instantiated inside AIV_ONLY/AIC_ONLY TU.",
            recommended_patch="Guard MIX-only intrinsics behind `if constexpr` template flags.",
        ),
    ),
]


_SUBSUMED_CODES: dict[str, set[str]] = {
    "TRITON_UB_OVERFLOW": {"UB_OVERFLOW"},
    "A910C_ADDR_MISALIGN_507035": {"CANN_RUNTIME_ERROR"},
}


def diagnose_failure(log_text: str) -> DiagnosticReport:
    """Analyze compiler, runtime, or statistical failure output into structured patch guidance."""
    findings: list[DiagnosticFinding] = []
    seen_codes: set[str] = set()
    for pattern, template in _ERROR_RULES:
        if pattern.search(log_text) and template.code not in seen_codes:
            findings.append(template)
            seen_codes.add(template.code)
    suppressed: set[str] = set()
    for code in seen_codes:
        suppressed |= _SUBSUMED_CODES.get(code, set())
    if suppressed:
        findings = [f for f in findings if f.code not in suppressed]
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
                recommended_patch="Use 1-shot MTE2/MTE3 flag bursts on AIV (zero gm_dcci) and ~64-iter scalar backoff on AIC.",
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
