"""Autonomous Hardware-in-the-Loop Evolutionary Kernel Synthesis Engine.

Architecture:
    PyTorch OperatorSpec
      -> HardwareKB constraint injection (dav-c220 verified / arch35 experimental)
      -> Domestic open-source LLM (DeepSeek-R1/V3 or Qwen3-Coder via Ollama/vLLM/SGLang)
      -> Pre-compile Static SRAM / Dual-Bank / UB / Kernel Lint Gate
      -> Pluggable Executor (LocalNPURunner / DockerNPURunner / SSHNPURunner / LocalMockNPURunner)
      -> Automated Diagnoser (`diagnoser.py`) feedback injection for LLM self-repair
      -> Strict Anti-Cheat Verifier (`verifier.py`)
      -> Live-flushed `trajectory.jsonl` + saved candidate sources (`candidates/gen*.{py,cpp}`)
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, Sequence

from .diagnoser import DiagnosticReport, diagnose_failure
from .kb import HardwareKB, check_gemm_tile, load_kb, static_lint_kernel_source
from .llm import (
    DOMESTIC_LLM_PRESETS,
    LLMClient,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    extract_json_object,
    is_airgap_safe_url,
)
from .verifier import (
    AntiCheatPolicy,
    SingleOpAntiCheatPolicy,
    VerificationReport,
    verify_benchmark_log,
    verify_single_op_log,
)


@dataclass
class TileSpec:
    BM: int
    BN_CAP: int
    BK_L1: int
    BK_L0: int
    L1B_STAGES: int
    resident_l1a: bool
    sync_mode: str = "pdl_zero_epoch"  # "serial" | "pdl_zero_epoch" | "mix_hw_ccflag"
    l0_slot_stride_bytes: int = 32768


@dataclass
class OperatorSpec:
    """Declarative PyTorch operator specification fed into the autonomous LLM loop."""

    name: str
    backend: str  # "triton-ascend" | "ascend-c"
    formula: str
    shapes: list[tuple[int, ...]]
    dtype: str = "fp16"
    baseline_name: str = "aclnn"
    reference_pytorch: str = ""
    require_zero_scale_guard: bool = False
    verification_profile: str = "single_op"  # "single_op" | "gemm_pdl"

    def format_for_prompt(self) -> str:
        shape_str = ", ".join(str(s) for s in self.shapes)
        lines = [
            f"Operator Name: {self.name}",
            f"Target Backend: {self.backend}",
            f"Mathematical Spec: {self.formula}",
            f"Target Shapes: [{shape_str}] | Dtype: {self.dtype} | Baseline: {self.baseline_name}",
            f"Zero-Scale Guard Required: {self.require_zero_scale_guard}",
        ]
        if self.reference_pytorch:
            lines.append("PyTorch Reference:\n```python\n" + self.reference_pytorch.strip() + "\n```")
        return "\n".join(lines)


BUILTIN_OPERATOR_SPECS: dict[str, OperatorSpec] = {
    "swiglu_quant": OperatorSpec(
        name="swiglu_quant",
        backend="triton-ascend",
        formula="act = silu(x[:, :K]) * x[:, K:]; scale = max(abs(act), dim=-1) / 127.0; q = round(act / safe(scale)).clamp(-128, 127)",
        shapes=[(32, 4096), (64, 5120), (32, 8192), (16, 12288)],
        dtype="fp16 -> int8 + fp32 scale",
        baseline_name="torch_npu.npu_swiglu + npu_dynamic_quant",
        reference_pytorch=(
            "def ref_swiglu_quant(x: torch.Tensor):\n"
            "    k = x.shape[-1] // 2\n"
            "    gate, up = x[..., :k].float(), x[..., k:].float()\n"
            "    act = torch.nn.functional.silu(gate) * up\n"
            "    absmax = act.abs().amax(dim=-1, keepdim=True)\n"
            "    scale = torch.where(absmax == 0, torch.ones_like(absmax), absmax / 127.0)\n"
            "    q = torch.clamp(torch.round(act / scale), -128, 127).to(torch.int8)\n"
            "    return q, scale.squeeze(-1)\n"
        ),
        require_zero_scale_guard=True,
        verification_profile="single_op",
    ),
    "rmsnorm_linear": OperatorSpec(
        name="rmsnorm_linear",
        backend="ascend-c",
        formula="y = RMSNorm(x, gamma, eps=1e-6) @ W^T (M x K -> M x N, dual-stream AIV||AIC PDL)",
        shapes=[(16, 4096, 4096), (64, 4096, 4096), (64, 4096, 8192)],
        dtype="fp16",
        baseline_name="aclnnOut + FRACTAL_NZ aclnnNZ",
        reference_pytorch=(
            "def ref_rmsnorm_linear(x, gamma, w, eps=1e-6):\n"
            "    xf = x.float()\n"
            "    norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)\n"
            "    return torch.nn.functional.linear((norm * gamma.float()).half(), w)\n"
        ),
        require_zero_scale_guard=False,
        verification_profile="gemm_pdl",
    ),
}


@dataclass
class CandidateProposal:
    rationale: str
    backend: str
    tile_spec: dict[str, Any]
    kernel_code: str
    raw_response: str = ""
    thinking_chars: int = 0


@dataclass
class GenerationRecord:
    generation: int
    candidate_id: str
    tile_spec: dict[str, Any]
    static_sram_ok: bool
    static_errors: list[str]
    runner_exit_code: int
    anti_cheat_passed: bool
    violations: list[str]
    diagnostics: list[str]
    l2_cold_geomean_vs_out: float
    l2_cold_geomean_vs_nz: float
    l2_cold_geomean_pure_overlap: float
    score: float
    # Extended telemetry fields (with defaults for full backwards compatibility)
    timestamp_utc: str = ""
    parent_generation: int | None = None
    mode: str = "tile_grid_search"  # "llm_closed_loop" | "tile_grid_search"
    runner_mode: str = "unknown"
    llm_model: str = ""
    llm_endpoint: str = ""
    llm_simulated: bool = False
    airgap_verified: bool = True
    operator_name: str = ""
    backend: str = "ascend-c"
    rationale: str = ""
    thinking_chars: int = 0
    kernel_path: str = ""
    kernel_sha256: str = ""
    static_warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    prompt_feedback_injected: str = ""
    elapsed_ms: int = 0
    is_new_best: bool = False


@dataclass
class EvolutionConfig:
    target_arch: str = "dav-c220"
    soc_version: str = "Ascend910B4"
    max_generations: int = 6
    target_shape: tuple[int, int, int] = (64, 4096, 4096)
    output_dir: str = "forge_runs"
    policy: AntiCheatPolicy = field(default_factory=AntiCheatPolicy)
    single_op_policy: SingleOpAntiCheatPolicy = field(default_factory=SingleOpAntiCheatPolicy)
    mode: str = "auto"  # "auto" | "llm_closed_loop" | "tile_grid_search"
    backend: str = "ascend-c"
    operator_spec: OperatorSpec | None = None
    write_jsonl: bool = True
    jsonl_filename: str = "trajectory.jsonl"


@dataclass
class EvolutionResult:
    best_generation: int | None
    best_score: float
    history: list[GenerationRecord]
    mode: str = "tile_grid_search"
    jsonl_path: str | None = None


class HardwareRunner(Protocol):
    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]: ...


class LocalNPURunner:
    """Executes benchmark script directly on a local Ascend NPU host (e.g. GitCode 910B4 Notebook)."""

    runner_mode = "local_npu"

    def __init__(self, python_bin: str = "python3", timeout_sec: int = 420):
        self.python_bin = python_bin
        self.timeout_sec = timeout_sec

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        proc = subprocess.run(
            [self.python_bin, str(script_path), "--soc", soc_version],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout + "\n" + proc.stderr


class DockerNPURunner:
    """Executes benchmark script inside an isolated Ascend NPU Docker container."""

    runner_mode = "docker_npu"

    def __init__(
        self,
        image: str,
        *,
        device_id: int = 0,
        cann_env: str = "/usr/local/Ascend/ascend-toolkit/set_env.sh",
        timeout_sec: int = 420,
        docker_bin: str = "docker",
    ):
        self.image = image
        self.device_id = device_id
        self.cann_env = cann_env
        self.timeout_sec = timeout_sec
        self.docker_bin = docker_bin

    def build_command(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> list[str]:
        rel = script_path.resolve().relative_to(workdir.resolve())
        inner = (
            f"if [ -f '{self.cann_env}' ]; then source '{self.cann_env}'; fi && "
            f"cd /workspace && PYTHONUNBUFFERED=1 python3 '{rel}' --soc '{soc_version}'"
        )
        return [
            self.docker_bin,
            "run",
            "--rm",
            "--network=none",  # Air-gapped container execution!
            f"--device=/dev/davinci{self.device_id}",
            "--device=/dev/davinci_manager",
            "--device=/dev/devmm_svm",
            "--device=/dev/hisi_hdc",
            "-v",
            f"{workdir.resolve()}:/workspace",
            self.image,
            "bash",
            "-lc",
            inner,
        ]

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        cmd = self.build_command(workdir, script_path, soc_version)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout + "\n" + proc.stderr


class SSHNPURunner:
    """Syncs a kernel workspace to a remote Ascend 910B/910C host over SSH and collects logs."""

    runner_mode = "ssh_npu"

    def __init__(
        self,
        ssh_target: str,
        remote_dir: str = "/tmp/akf_run",
        cann_env: str = "/usr/local/Ascend/cann-9.2.1/set_env.sh",
        timeout_sec: int = 420,
    ):
        self.ssh_target = ssh_target
        self.remote_dir = remote_dir
        self.cann_env = cann_env
        self.timeout_sec = timeout_sec

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        rel_script = script_path.resolve().relative_to(workdir.resolve())
        subprocess.run(
            ["ssh", self.ssh_target, f"rm -rf {self.remote_dir} && mkdir -p {self.remote_dir}"],
            check=True,
            timeout=60,
        )
        paths_to_copy = [str(p) for p in (workdir / "csrc", workdir / "scripts", script_path) if p.exists()]
        if paths_to_copy:
            subprocess.run(
                ["scp", "-r", *paths_to_copy, f"{self.ssh_target}:{self.remote_dir}/"],
                check=True,
                timeout=120,
            )
        cmd = (
            f"cd {self.remote_dir} && source {self.cann_env} && "
            f"PYTHONUNBUFFERED=1 python3 {rel_script} --soc {soc_version}"
        )
        proc = subprocess.run(
            ["ssh", self.ssh_target, cmd],
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        return proc.returncode, proc.stdout + "\n" + proc.stderr


class LocalMockNPURunner:
    """Honest, deterministic offline NPU simulator for CI tests and air-gapped laptops without silicon.

    Inspects generated Triton-Ascend or Ascend C source files and emits realistic
    dav-c220 compiler/runtime errors (e.g. UB OutOfResources, error 507015, zero-scale NaN)
    or simulated anti-cheat benchmark logs so the FULL closed loop (`diagnoser.py` ->
    LLM self-repair -> `verifier.py` -> `trajectory.jsonl`) can be verified offline.

    ALWAYS stamps `[OFFLINE MOCK SIMULATION — NOT LIVE NPU SILICON]` into every log.
    """

    runner_mode = "offline_mock_simulation"

    def __init__(self, backend: str = "triton-ascend"):
        self.backend = backend

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        code = script_path.read_text(encoding="utf-8", errors="replace") if script_path.exists() else ""
        header = (
            f"[OFFLINE MOCK SIMULATION — NOT LIVE NPU SILICON] target={soc_version} "
            f"script={script_path.name}\n"
        )

        if self.backend == "triton-ascend" or script_path.suffix == ".py":
            if "SIMULATE_UB_OVERFLOW" in code or "BLOCK_K: tl.constexpr = 8192" in code or "BLOCK_K = 8192" in code:
                return (
                    1,
                    header
                    + "triton.runtime.errors.OutOfResources: out of resource: UB size exceeded 192KB "
                    "on Ascend910B4 while lowering wide-K shape (16, 12288) with BLOCK_K=8192.\n",
                )
            if "SIMULATE_ZERO_SCALE_NAN" in code or ("tl.where" not in code and "maximum" not in code and "clamp" not in code):
                return (
                    1,
                    header
                    + "AssertionError: zero-scale failure on all-zero input row! err=nan q_diff=127\n",
                )
            if "SIMULATE_COMPILE_ERROR" in code:
                return (
                    1,
                    header
                    + "triton.compiler.errors.CompilationError: Failed to compile triton kernel: unsupported op.\n",
                )
            # Determine simulated speedup from real optimization traits in code
            has_direct_load = "extract_slice" not in code
            has_inv_scale = "inv_scale" in code or "* (127.0" in code or "1.0 / scale" in code
            has_k_tiling = "for " in code and "BLOCK_K" in code
            mult = 1.15
            if has_direct_load:
                mult += 0.25
            if has_inv_scale:
                mult += 0.18
            if has_k_tiling:
                mult += 0.14
            rows = [
                ("L2-COLD", "(32,4096)", 14.80, round(14.80 / mult, 2)),
                ("L2-COLD", "(64,5120)", 17.24, round(17.24 / (mult + 0.06), 2)),
                ("L2-COLD", "(32,8192)", 21.50, round(21.50 / (mult - 0.04), 2)),
                ("L2-COLD", "(16,12288)", 29.40, round(29.40 / (mult + 0.02), 2)),
            ]
            lines = [
                header.strip(),
                "=== 1. Correctness & Edge Cases (SIMULATED) ===",
                "  zero-row zero-scale guard check: PASS (err=0.00e+00, q_diff=0)",
                "  50x mutated replays (reused addresses): PASS",
                "=== 2. L2-COLD Distinct-Buffer Benchmark (SIMULATED) ===",
            ]
            for reg, shp, b_us, c_us in rows:
                lines.append(
                    f"OP_BENCH {reg} shape={shp} | baseline_us={b_us:.2f} | candidate_us={c_us:.2f} | "
                    f"max_abs_err=9.31e-10 | q_diff=0"
                )
            return 0, "\n".join(lines) + "\n"

        # Ascend C GEMM/PDL mock path
        if "SIMULATE_507015" in code or "L0_SLOT_STRIDE_BYTES = 16384" in code:
            return (
                1,
                header + "aclrtSynchronizeStream failed: error code 507015: L0A read/write conflict in the MTE\n",
            )
        if "SIMULATE_STALE_FLAGS" in code:
            return (
                1,
                header + "AssertionError: PDL stale flags detected on N=128 idle AIC core!\n",
            )
        fast = "BK_L1 = 512" in code or "STAGES = 4" in code or "L1B_STAGES = 4" in code
        pdl_us = 104.20 if fast else 111.50
        return (
            0,
            header
            + "=== 2. Correctness (SIMULATED) ===\n"
            + "  ( 64,4096,4096) PASS: Serial=1.95e-03 PDL=1.95e-03 MIX=1.95e-03 + 50x mutated ACLGraph replays (PDL & MIX) PASS!\n"
            + "  ( 16, 128,4096) PASS: Serial=9.77e-04 PDL=9.77e-04 MIX=9.77e-04\n"
            + "  ( 64,4096,8192) PASS: Serial=1.95e-03 PDL=1.95e-03 MIX=1.95e-03\n"
            + "  FRACTAL_NZ (format=29) F.linear baseline enabled: True\n"
            + "=== 6. L2-COLD (>320 MB, SIMULATED) ===\n"
            + f"( 64,4096,8192) |  118.00 |   117.80 |  115.20 |  105.00 |  104.00 |  119.50 |  {pdl_us:6.2f} |  116.80 |  +8.7% |  +5.4% | PDL\n",
        )


def generate_valid_tile_candidates(kb: HardwareKB, M: int, N: int, K: int) -> list[TileSpec]:
    """Enumerate statically SRAM-legal Ascend Cube tile candidates ranked by wave balance & L1 reuse."""
    total_fracts = N // 16
    max_core_n = ((total_fracts // kb.aic_cores) + (1 if total_fracts % kb.aic_cores else 0)) * 16
    bm_opts = [b for b in (16, 32, 64, 128) if b >= min(M, 16) and (b <= max(M, 16) or b == 16)]
    if not bm_opts:
        bm_opts = [16, 32, 64, 128]
    bn_opts = sorted({128, max_core_n, 256} - {0})
    candidates: list[tuple[float, TileSpec]] = []

    for bm in bm_opts:
        for bn in bn_opts:
            for bk_l1 in (256, 512):
                if K % bk_l1 != 0:
                    continue
                for bk_l0 in (64, 128):
                    if bk_l1 % bk_l0 != 0 or (bk_l1 // bk_l0) % 2 != 0:
                        continue
                    for stages in (2, 3, 4):
                        for resident in (True, False):
                            if resident and (bm > 16 or K > 4096):
                                continue
                            chk = check_gemm_tile(
                                kb,
                                M=M,
                                N=N,
                                K=K,
                                BM=bm,
                                BN_CAP=bn,
                                BK_L1=bk_l1,
                                BK_L0=bk_l0,
                                L1B_STAGES=stages,
                                resident_l1a=resident,
                            )
                            if not chk.ok:
                                continue
                            single_wave_bonus = 20.0 if bn >= max_core_n else 0.0
                            resident_bonus = 10.0 if (resident and M <= 16) else 0.0
                            score = (
                                single_wave_bonus
                                + resident_bonus
                                + stages * 3.0
                                + (bk_l0 / 32.0) * 2.0
                                + (chk.l1_used_bytes / kb.l1_bytes) * 5.0
                            )
                            candidates.append(
                                (
                                    score,
                                    TileSpec(
                                        BM=bm,
                                        BN_CAP=bn,
                                        BK_L1=bk_l1,
                                        BK_L0=bk_l0,
                                        L1B_STAGES=stages,
                                        resident_l1a=resident,
                                    ),
                                )
                            )
    candidates.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in candidates]


def _default_system_prompt(kb: HardwareKB, spec: OperatorSpec) -> str:
    return (
        "You are AscendKernelForge, an autonomous NPU kernel synthesis & self-repair engine "
        f"targeting Huawei Ascend ({kb.arch_id}) via {spec.backend}.\n"
        "You MUST respect all physical SRAM, UB, L0 dual-bank, synchronization, and anti-cheat constraints.\n"
        "Respond with a SINGLE JSON object containing keys:\n"
        '  - "rationale": short engineering explanation of your mutation or bug fix\n'
        '  - "backend": "triton-ascend" or "ascend-c"\n'
        '  - "tile_spec": dict of numeric tile parameters (e.g. BLOCK_M, BLOCK_K, num_stages OR BM, BN_CAP, BK_L1, BK_L0, L1B_STAGES, resident_l1a, l0_slot_stride_bytes)\n'
        '  - "kernel_code": complete runnable kernel source code\n'
        "Do NOT fake metrics, do NOT cache outputs, and fix every reported static/diagnoser/anti-cheat error."
    )


def _parse_llm_proposal(raw: str, default_backend: str) -> CandidateProposal:
    obj, think_chars = extract_json_object(raw)
    rationale = str(obj.get("rationale", "")).strip() or "LLM-proposed candidate mutation."
    backend = str(obj.get("backend", default_backend)).strip().lower()
    tile_spec = obj.get("tile_spec")
    if not isinstance(tile_spec, dict):
        tile_spec = {}
    kernel_code = str(obj.get("kernel_code", "")).strip()
    return CandidateProposal(
        rationale=rationale,
        backend=backend,
        tile_spec=tile_spec,
        kernel_code=kernel_code,
        raw_response=raw,
        thinking_chars=think_chars,
    )


class EvolutionEngine:
    """Runs the autonomous LLM -> Static Gate -> Runner -> Diagnoser -> Anti-Cheat -> JSONL loop.

    Supports two explicit, transparent execution modes:
      - `llm_closed_loop`: calls `llm_client` (domestic open-source model via Ollama/vLLM/SGLang)
        on every generation, feeding back static errors, `diagnoser.py` findings, and anti-cheat
        violations for true autonomous self-repair and performance evolution.
      - `tile_grid_search`: explicit deterministic tile search when no `llm_client` is provided.
    """

    def __init__(
        self,
        config: EvolutionConfig,
        runner: HardwareRunner,
        apply_candidate_fn: Callable[[int, Any, str, pathlib.Path], pathlib.Path] | None = None,
        *,
        llm_client: LLMClient | None = None,
        on_generation: Callable[[GenerationRecord], None] | None = None,
    ):
        self.config = config
        self.kb = load_kb(config.target_arch)
        self.runner = runner
        self.apply_candidate_fn = apply_candidate_fn
        self.llm_client = llm_client
        self.on_generation = on_generation

    def _resolve_mode(self) -> str:
        if self.config.mode == "auto":
            return "llm_closed_loop" if self.llm_client is not None else "tile_grid_search"
        if self.config.mode == "llm_closed_loop" and self.llm_client is None:
            raise ValueError("mode='llm_closed_loop' requires passing an llm_client to EvolutionEngine.")
        return self.config.mode

    def _resolve_operator_spec(self) -> OperatorSpec:
        if self.config.operator_spec is not None:
            return self.config.operator_spec
        if self.config.backend == "triton-ascend":
            return BUILTIN_OPERATOR_SPECS["swiglu_quant"]
        return BUILTIN_OPERATOR_SPECS["rmsnorm_linear"]

    def build_feedback_prompt(
        self,
        history: list[GenerationRecord],
        *,
        spec: OperatorSpec | None = None,
        last_diag: DiagnosticReport | None = None,
        last_code: str = "",
    ) -> str:
        parts = [self.kb.format_prompt_constraints()]
        if spec is not None:
            parts.append("\n=== Target Operator Specification ===\n" + spec.format_for_prompt())

        if not history:
            parts.append(
                "\n=== Generation 0 Objective ===\n"
                "Synthesize a clean, SRAM/UB-safe initial kernel that satisfies all hardware invariants "
                "and anti-cheat requirements."
            )
            return "\n".join(parts)

        best = max(history, key=lambda r: r.score)
        last = history[-1]
        parts.append(
            f"\n=== Evolution Feedback (Last Gen {last.generation} -> Next Gen {last.generation + 1}) ===\n"
            f"Last Candidate: {last.candidate_id} | static_ok={last.static_sram_ok} | "
            f"exit={last.runner_exit_code} | anti_cheat={last.anti_cheat_passed} | score={last.score:.4f}\n"
            f"Best So Far: Gen {best.generation} ({best.candidate_id}) score={best.score:.4f}"
        )
        if last.l2_cold_geomean_vs_out > 0 or last.l2_cold_geomean_vs_nz > 0:
            parts.append(
                f"GEMM L2-Cold Geomean: vs aclnnOut={last.l2_cold_geomean_vs_out:.3f}x, "
                f"vs aclnnNZ={last.l2_cold_geomean_vs_nz:.3f}x, pure_overlap={last.l2_cold_geomean_pure_overlap:.3f}x."
            )
        if last.metrics.get("geomean_speedup_vs_baseline"):
            parts.append(
                f"Single-Op L2-Cold Geomean vs baseline: {last.metrics['geomean_speedup_vs_baseline']:.3f}x "
                f"(wins={last.metrics.get('wins_vs_baseline', 0)}/{last.metrics.get('count', 0)})."
            )
        if last.static_errors:
            parts.append("STATIC GATE REJECTION (MUST FIX BEFORE COMPILE):\n  - " + "\n  - ".join(last.static_errors))
        if last_diag is not None and last_diag.findings:
            parts.append(last_diag.to_prompt_feedback())
        elif last.diagnostics:
            parts.append("Hardware Diagnostics:\n  - " + "\n  - ".join(last.diagnostics))
        if last.violations:
            parts.append("Anti-Cheat Violations (MUST FIX):\n  - " + "\n  - ".join(last.violations))
        if last_code:
            snippet = last_code[:2400]
            parts.append("Previous Candidate Source (for targeted repair/optimization):\n```\n" + snippet + "\n```")
        if last.static_sram_ok and last.runner_exit_code == 0 and last.anti_cheat_passed:
            parts.append(
                "Previous candidate PASSED correctness and anti-cheat! Propose a targeted microarchitectural "
                "optimization to strictly improve L2-Cold geomean speedup while keeping all checks green."
            )
        else:
            parts.append("SELF-REPAIR REQUIRED: Fix all errors above while staying strictly within hardware SRAM/UB limits.")
        return "\n".join(parts)

    def _run_static_gate(
        self,
        *,
        backend: str,
        tile_spec_dict: dict[str, Any],
        kernel_code: str,
        spec: OperatorSpec,
    ) -> tuple[bool, list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []

        # 1. Cube GEMM static SRAM / 32KB dual-bank check whenever GEMM tile fields are present
        gemm_keys = {"BM", "BN_CAP", "BK_L1", "BK_L0", "L1B_STAGES"}
        if gemm_keys.issubset(tile_spec_dict.keys()):
            M, N, K = self.config.target_shape
            chk = check_gemm_tile(
                self.kb,
                M=M,
                N=N,
                K=K,
                BM=int(tile_spec_dict["BM"]),
                BN_CAP=int(tile_spec_dict["BN_CAP"]),
                BK_L1=int(tile_spec_dict["BK_L1"]),
                BK_L0=int(tile_spec_dict["BK_L0"]),
                L1B_STAGES=int(tile_spec_dict["L1B_STAGES"]),
                resident_l1a=bool(tile_spec_dict.get("resident_l1a", False)),
                l0_slot_stride_bytes=int(tile_spec_dict.get("l0_slot_stride_bytes", 32768)),
            )
            errors.extend(chk.errors)
            warnings.extend(chk.warnings)

        # 2. Source-level static UB / bank / API lint gate
        if kernel_code:
            lint = static_lint_kernel_source(
                self.kb,
                kernel_code,
                backend=backend,
                tile_spec=tile_spec_dict,
                require_zero_scale_guard=spec.require_zero_scale_guard,
            )
            errors.extend(lint.errors)
            warnings.extend(lint.warnings)

        return (len(errors) == 0, errors, warnings)

    def _append_jsonl(self, jsonl_path: pathlib.Path, record: GenerationRecord) -> None:
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
            fh.flush()

    def run(self, workdir: pathlib.Path, candidates: list[TileSpec] | None = None) -> EvolutionResult:
        mode = self._resolve_mode()
        out_dir = pathlib.Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = (out_dir / self.config.jsonl_filename) if self.config.write_jsonl else None
        if jsonl_path is not None and jsonl_path.exists():
            jsonl_path.unlink()

        if mode == "llm_closed_loop":
            return self._run_llm_closed_loop(workdir, out_dir, jsonl_path)
        return self._run_tile_grid_search(workdir, out_dir, jsonl_path, candidates)

    def _run_llm_closed_loop(
        self,
        workdir: pathlib.Path,
        out_dir: pathlib.Path,
        jsonl_path: pathlib.Path | None,
    ) -> EvolutionResult:
        assert self.llm_client is not None
        spec = self._resolve_operator_spec()
        cand_dir = out_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)

        system_prompt = _default_system_prompt(self.kb, spec)
        runner_mode = getattr(self.runner, "runner_mode", type(self.runner).__name__)
        history: list[GenerationRecord] = []
        best_gen: int | None = None
        best_score = -1.0
        last_diag: DiagnosticReport | None = None
        last_code = ""

        for gen in range(self.config.max_generations):
            t0 = time.monotonic()
            feedback_prompt = self.build_feedback_prompt(history, spec=spec, last_diag=last_diag, last_code=last_code)
            ts = datetime.now(timezone.utc).isoformat()
            parent_gen = best_gen if (best_gen is not None and history and history[-1].anti_cheat_passed) else (
                history[-1].generation if history else None
            )

            # 1. Invoke domestic open-source LLM
            try:
                raw_resp = self.llm_client.complete(system_prompt, feedback_prompt)
                proposal = _parse_llm_proposal(raw_resp, spec.backend)
            except Exception as exc:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                rec = GenerationRecord(
                    generation=gen,
                    candidate_id=f"gen{gen}_{spec.name}_llm_parse_fail",
                    tile_spec={},
                    static_sram_ok=False,
                    static_errors=[f"LLM call/parse error: {exc}"],
                    runner_exit_code=-2,
                    anti_cheat_passed=False,
                    violations=["No valid candidate JSON returned by LLM."],
                    diagnostics=[],
                    l2_cold_geomean_vs_out=0.0,
                    l2_cold_geomean_vs_nz=0.0,
                    l2_cold_geomean_pure_overlap=0.0,
                    score=0.0,
                    timestamp_utc=ts,
                    parent_generation=parent_gen,
                    mode="llm_closed_loop",
                    runner_mode=runner_mode,
                    llm_model=getattr(self.llm_client, "model", ""),
                    llm_endpoint=getattr(self.llm_client, "base_url", ""),
                    llm_simulated=bool(getattr(self.llm_client, "is_simulated", False)),
                    airgap_verified=bool(getattr(self.llm_client, "airgap_verified", False)),
                    operator_name=spec.name,
                    backend=spec.backend,
                    rationale="LLM output parsing failed; retrying with strict JSON feedback.",
                    prompt_feedback_injected=feedback_prompt[:600],
                    elapsed_ms=elapsed_ms,
                )
                history.append(rec)
                if jsonl_path is not None:
                    self._append_jsonl(jsonl_path, rec)
                if self.on_generation is not None:
                    self.on_generation(rec)
                last_diag = None
                continue

            ext = ".py" if proposal.backend == "triton-ascend" else ".cpp"
            cid = f"gen{gen}_{spec.name}_{proposal.backend.replace('-', '_')}"
            kernel_file = cand_dir / f"{cid}{ext}"
            kernel_file.write_text(proposal.kernel_code, encoding="utf-8")
            kernel_sha = hashlib.sha256(proposal.kernel_code.encode("utf-8")).hexdigest()[:16]
            last_code = proposal.kernel_code

            # 2. Pre-compile Static SRAM / Dual-Bank / UB / Kernel Lint Gate
            static_ok, static_errs, static_warns = self._run_static_gate(
                backend=proposal.backend,
                tile_spec_dict=proposal.tile_spec,
                kernel_code=proposal.kernel_code,
                spec=spec,
            )
            if not static_ok:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                last_diag = None
                rec = GenerationRecord(
                    generation=gen,
                    candidate_id=cid,
                    tile_spec=proposal.tile_spec,
                    static_sram_ok=False,
                    static_errors=static_errs,
                    static_warnings=static_warns,
                    runner_exit_code=-1,
                    anti_cheat_passed=False,
                    violations=["Rejected by pre-compile static SRAM/UB/lint gate."],
                    diagnostics=[],
                    l2_cold_geomean_vs_out=0.0,
                    l2_cold_geomean_vs_nz=0.0,
                    l2_cold_geomean_pure_overlap=0.0,
                    score=0.0,
                    timestamp_utc=ts,
                    parent_generation=parent_gen,
                    mode="llm_closed_loop",
                    runner_mode=runner_mode,
                    llm_model=getattr(self.llm_client, "model", ""),
                    llm_endpoint=getattr(self.llm_client, "base_url", ""),
                    llm_simulated=bool(getattr(self.llm_client, "is_simulated", False)),
                    airgap_verified=bool(getattr(self.llm_client, "airgap_verified", False)),
                    operator_name=spec.name,
                    backend=proposal.backend,
                    rationale=proposal.rationale,
                    thinking_chars=proposal.thinking_chars,
                    kernel_path=str(kernel_file),
                    kernel_sha256=kernel_sha,
                    prompt_feedback_injected=feedback_prompt[:600],
                    elapsed_ms=elapsed_ms,
                )
                history.append(rec)
                if jsonl_path is not None:
                    self._append_jsonl(jsonl_path, rec)
                if self.on_generation is not None:
                    self.on_generation(rec)
                continue

            # 3. Materialize & Execute on Runner (LocalNPU / DockerNPU / SSHNPU / LocalMockNPU)
            if self.apply_candidate_fn is not None:
                script_path = self.apply_candidate_fn(gen, proposal, feedback_prompt, workdir)
            else:
                script_path = kernel_file

            exit_code, log_text = self.runner.run(workdir, script_path, self.config.soc_version)
            (out_dir / f"{cid}.log").write_text(log_text, encoding="utf-8")

            # 4. Diagnose compiler / runtime / correctness errors
            diag = diagnose_failure(log_text)
            last_diag = diag

            # 5. Strict Anti-Cheat Verification
            if spec.verification_profile == "single_op":
                ver = verify_single_op_log(log_text, self.config.single_op_policy)
                cold = ver.summarize("L2-COLD")
                gm_out = float(cold.get("geomean_speedup_vs_baseline", 0.0))
                gm_nz = 0.0
                gm_ov = 0.0
                score = gm_out if (exit_code == 0 and ver.passed_anti_cheat) else 0.0
            else:
                ver = verify_benchmark_log(log_text, self.config.policy)
                cold = ver.summarize("L2-COLD")
                gm_out = float(cold.get("geomean_speedup_vs_aclnn_out", 0.0))
                gm_nz = float(cold.get("geomean_speedup_vs_aclnn_nz", 0.0))
                gm_ov = float(cold.get("geomean_pure_overlap_vs_serial", 0.0))
                score = (gm_nz * 0.5 + gm_out * 0.3 + gm_ov * 0.2) if (exit_code == 0 and ver.passed_anti_cheat) else 0.0

            is_new_best = score > best_score and score > 0.0
            if is_new_best:
                best_score = score
                best_gen = gen

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            rec = GenerationRecord(
                generation=gen,
                candidate_id=cid,
                tile_spec=proposal.tile_spec,
                static_sram_ok=True,
                static_errors=[],
                static_warnings=static_warns,
                runner_exit_code=exit_code,
                anti_cheat_passed=ver.passed_anti_cheat,
                violations=ver.violations,
                diagnostics=[f"{f.code}: {f.summary}" for f in diag.findings],
                l2_cold_geomean_vs_out=gm_out,
                l2_cold_geomean_vs_nz=gm_nz,
                l2_cold_geomean_pure_overlap=gm_ov,
                score=round(score, 4),
                timestamp_utc=ts,
                parent_generation=parent_gen,
                mode="llm_closed_loop",
                runner_mode=runner_mode,
                llm_model=getattr(self.llm_client, "model", ""),
                llm_endpoint=getattr(self.llm_client, "base_url", ""),
                llm_simulated=bool(getattr(self.llm_client, "is_simulated", False)),
                airgap_verified=bool(getattr(self.llm_client, "airgap_verified", False)),
                operator_name=spec.name,
                backend=proposal.backend,
                rationale=proposal.rationale,
                thinking_chars=proposal.thinking_chars,
                kernel_path=str(kernel_file),
                kernel_sha256=kernel_sha,
                metrics=cold,
                prompt_feedback_injected=feedback_prompt[:600],
                elapsed_ms=elapsed_ms,
                is_new_best=is_new_best,
            )
            history.append(rec)
            if jsonl_path is not None:
                self._append_jsonl(jsonl_path, rec)
            if self.on_generation is not None:
                self.on_generation(rec)

        (out_dir / "evolution_history.json").write_text(
            json.dumps([asdict(r) for r in history], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return EvolutionResult(
            best_generation=best_gen,
            best_score=round(max(best_score, 0.0), 4) if best_gen is not None else -1.0,
            history=history,
            mode="llm_closed_loop",
            jsonl_path=str(jsonl_path) if jsonl_path is not None else None,
        )

    def _run_tile_grid_search(
        self,
        workdir: pathlib.Path,
        out_dir: pathlib.Path,
        jsonl_path: pathlib.Path | None,
        candidates: list[TileSpec] | None,
    ) -> EvolutionResult:
        if self.apply_candidate_fn is None:
            raise ValueError("tile_grid_search mode requires apply_candidate_fn.")
        M, N, K = self.config.target_shape
        pool = candidates or generate_valid_tile_candidates(self.kb, M, N, K)
        runner_mode = getattr(self.runner, "runner_mode", type(self.runner).__name__)
        history: list[GenerationRecord] = []
        best_gen: int | None = None
        best_score = -1.0

        for gen in range(min(self.config.max_generations, len(pool))):
            t0 = time.monotonic()
            ts = datetime.now(timezone.utc).isoformat()
            spec = pool[gen]
            cid = f"gen{gen}_BM{spec.BM}_BN{spec.BN_CAP}_BKL1_{spec.BK_L1}_BKL0_{spec.BK_L0}_S{spec.L1B_STAGES}"
            chk = check_gemm_tile(
                self.kb,
                M=M,
                N=N,
                K=K,
                BM=spec.BM,
                BN_CAP=spec.BN_CAP,
                BK_L1=spec.BK_L1,
                BK_L0=spec.BK_L0,
                L1B_STAGES=spec.L1B_STAGES,
                resident_l1a=spec.resident_l1a,
                l0_slot_stride_bytes=spec.l0_slot_stride_bytes,
            )
            if not chk.ok:
                rec = GenerationRecord(
                    generation=gen,
                    candidate_id=cid,
                    tile_spec=asdict(spec),
                    static_sram_ok=False,
                    static_errors=chk.errors,
                    static_warnings=chk.warnings,
                    runner_exit_code=-1,
                    anti_cheat_passed=False,
                    violations=["Rejected by pre-compile static SRAM gate."],
                    diagnostics=[],
                    l2_cold_geomean_vs_out=0.0,
                    l2_cold_geomean_vs_nz=0.0,
                    l2_cold_geomean_pure_overlap=0.0,
                    score=0.0,
                    timestamp_utc=ts,
                    mode="tile_grid_search",
                    runner_mode=runner_mode,
                    elapsed_ms=int((time.monotonic() - t0) * 1000),
                )
                history.append(rec)
                if jsonl_path is not None:
                    self._append_jsonl(jsonl_path, rec)
                if self.on_generation is not None:
                    self.on_generation(rec)
                continue

            feedback = self.build_feedback_prompt(history)
            script_path = self.apply_candidate_fn(gen, spec, feedback, workdir)
            exit_code, log_text = self.runner.run(workdir, script_path, self.config.soc_version)
            (out_dir / f"{cid}.log").write_text(log_text, encoding="utf-8")

            diag: DiagnosticReport = diagnose_failure(log_text)
            ver: VerificationReport = verify_benchmark_log(log_text, self.config.policy)
            cold = ver.summarize("L2-COLD")
            gm_out = float(cold.get("geomean_speedup_vs_aclnn_out", 0.0))
            gm_nz = float(cold.get("geomean_speedup_vs_aclnn_nz", 0.0))
            gm_ov = float(cold.get("geomean_pure_overlap_vs_serial", 0.0))
            score = (gm_nz * 0.5 + gm_out * 0.3 + gm_ov * 0.2) if (exit_code == 0 and ver.passed_anti_cheat) else 0.0

            is_new_best = score > best_score and score > 0.0
            if is_new_best:
                best_score = score
                best_gen = gen

            rec = GenerationRecord(
                generation=gen,
                candidate_id=cid,
                tile_spec=asdict(spec),
                static_sram_ok=True,
                static_errors=[],
                static_warnings=chk.warnings,
                runner_exit_code=exit_code,
                anti_cheat_passed=ver.passed_anti_cheat,
                violations=ver.violations,
                diagnostics=[f"{f.code}: {f.summary}" for f in diag.findings],
                l2_cold_geomean_vs_out=gm_out,
                l2_cold_geomean_vs_nz=gm_nz,
                l2_cold_geomean_pure_overlap=gm_ov,
                score=round(score, 4),
                timestamp_utc=ts,
                mode="tile_grid_search",
                runner_mode=runner_mode,
                metrics=cold,
                elapsed_ms=int((time.monotonic() - t0) * 1000),
                is_new_best=is_new_best,
            )
            history.append(rec)
            if jsonl_path is not None:
                self._append_jsonl(jsonl_path, rec)
            if self.on_generation is not None:
                self.on_generation(rec)

        (out_dir / "evolution_history.json").write_text(
            json.dumps([asdict(r) for r in history], indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return EvolutionResult(
            best_generation=best_gen,
            best_score=round(best_score, 4),
            history=history,
            mode="tile_grid_search",
            jsonl_path=str(jsonl_path) if jsonl_path is not None else None,
        )


def build_offline_demo_responses(operator_name: str = "swiglu_quant") -> list[str]:
    """Explicit scripted Gen0->Gen3 responses for offline CI/demo self-repair walkthroughs.

    Demonstrates:
      Gen 0 -> Static gate catches missing zero-scale guard + UB overflow risk
      Gen 1 -> Passes static gate, hits simulated runtime UB OutOfResources -> diagnoser.py patches it
      Gen 2 -> Compiles, passes anti-cheat verification (baseline 1.58x)
      Gen 3 -> Applies direct x1/x2 load + vmul inv_scale + K-tiling -> strictly improves to 1.72x
    """
    if operator_name == "rmsnorm_linear":
        return [
            json.dumps(
                {
                    "rationale": "Gen0 naive resident L1A for K=8192 (expected to fail 512KB static gate).",
                    "backend": "ascend-c",
                    "tile_spec": {
                        "BM": 16,
                        "BN_CAP": 208,
                        "BK_L1": 256,
                        "BK_L0": 64,
                        "L1B_STAGES": 3,
                        "resident_l1a": True,
                        "l0_slot_stride_bytes": 32768,
                    },
                    "kernel_code": "// Ascend C Gen0\nconstexpr int L0_SLOT_STRIDE_BYTES = 32768;\n",
                }
            ),
            json.dumps(
                {
                    "rationale": "Gen1 fixes L1 overflow by disabling resident L1A, triggers simulated 507015 bank conflict.",
                    "backend": "ascend-c",
                    "tile_spec": {
                        "BM": 64,
                        "BN_CAP": 208,
                        "BK_L1": 256,
                        "BK_L0": 64,
                        "L1B_STAGES": 3,
                        "resident_l1a": False,
                        "l0_slot_stride_bytes": 32768,
                    },
                    "kernel_code": "// Ascend C Gen1\n// SIMULATE_507015\nconstexpr int L0_SLOT_STRIDE_BYTES = 32768;\n",
                }
            ),
            json.dumps(
                {
                    "rationale": "Gen2 applies diagnoser patch: 32KB physical L0A/L0B banks + static unroll-by-2 EVENT_ID3/4.",
                    "backend": "ascend-c",
                    "tile_spec": {
                        "BM": 64,
                        "BN_CAP": 208,
                        "BK_L1": 256,
                        "BK_L0": 64,
                        "L1B_STAGES": 4,
                        "resident_l1a": False,
                        "l0_slot_stride_bytes": 32768,
                    },
                    "kernel_code": "// Ascend C Gen2 repaired\nconstexpr int L0_SLOT_STRIDE_BYTES = 32768;\nconstexpr int L1B_STAGES = 4;\n",
                }
            ),
        ]

    # Default: Triton-Ascend swiglu_quant 4-generation self-repair + optimization progression
    return [
        # Gen 0: triggers static UB + missing zero-scale guard (caught BEFORE compile!)
        "<think>Start with wide BLOCK_K=16384 single pass without tiling.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen0 naive single-pass Triton-Ascend swiglu_quant (wide BLOCK_K, unguarded scale).",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 16384, "num_stages": 1},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    offs = tl.arange(0, BLOCK_K)\n"
                    "    g = tl.load(x_ptr + offs).to(tl.float32)\n"
                    "    u = tl.load(x_ptr + K + offs).to(tl.float32)\n"
                    "    act = (g * tl.sigmoid(g)) * u\n"
                    "    scale = tl.max(tl.abs(act), axis=0) / 127.0\n"
                    "    q = tl.extra.cann.round(act / scale)\n"
                    "    tl.store(out_ptr + offs, q.to(tl.int8))\n"
                ),
            }
        ),
        # Gen 1: fixes static gate (BLOCK_K=2048 + zero-scale guard), triggers runtime UB OutOfResources in mock
        "<think>Static gate flagged 192KB UB limit and missing zero-scale guard. Adding tl.where guard and lowering BLOCK_K, but keeping extract_slice which spills UB on K=12288.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen1 adds tl.where zero-scale guard and drops BLOCK_K to 4096, still hits runtime UB spill on wide K=12288.",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 4096, "num_stages": 1},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "# SIMULATE_UB_OVERFLOW\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    offs = tl.arange(0, BLOCK_K)\n"
                    "    # extract_slice fallback\n"
                    "    g = tl.load(x_ptr + offs, mask=offs < K, other=0.0).to(tl.float32)\n"
                    "    u = tl.load(x_ptr + K + offs, mask=offs < K, other=0.0).to(tl.float32)\n"
                    "    act = (g * tl.sigmoid(g)) * u\n"
                    "    absmax = tl.max(tl.abs(act), axis=0)\n"
                    "    scale = tl.where(absmax == 0.0, 1.0, absmax / 127.0)\n"
                    "    tl.store(out_ptr + offs, (act / scale).to(tl.int8), mask=offs < K)\n"
                ),
            }
        ),
        # Gen 2: applies diagnoser.py TRITON_UB_OVERFLOW fix -> drops extract_slice, tiles BLOCK_K=2048 -> PASSES anti-cheat!
        "<think>Diagnoser reported TRITON_UB_OVERFLOW on K=12288. Switch to explicit K-loop tiling with BLOCK_K=2048 and direct x1/x2 pointer loads.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen2 self-repair from TRITON_UB_OVERFLOW: drops extract_slice and tiles along K with BLOCK_K=2048.",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 2048, "num_stages": 1},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    row_max = 0.0\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(x_ptr + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        act = (g * tl.sigmoid(g)) * u\n"
                    "        row_max = tl.maximum(row_max, tl.max(tl.abs(act), axis=0))\n"
                    "    scale = tl.where(row_max == 0.0, 1.0, row_max / 127.0)\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(x_ptr + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        q = tl.clamp((g * tl.sigmoid(g) * u) / scale, -128.0, 127.0).to(tl.int8)\n"
                    "        tl.store(out_ptr + offs, q, mask=m)\n"
                ),
            }
        ),
        # Gen 3: performance optimization -> replaces vector div with scalar reciprocal vmul inv_scale
        "<think>Gen2 passed correctness & anti-cheat. Optimize inner loop by replacing FP32 vector divide with precomputed reciprocal inv_scale multiplication.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen3 perf mutation: precompute scalar inv_scale = 1.0 / scale to replace vector vdiv with vmul on AIV.",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 2048, "num_stages": 2},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    row_max = 0.0\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(x_ptr + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        act = (g * tl.sigmoid(g)) * u\n"
                    "        row_max = tl.maximum(row_max, tl.max(tl.abs(act), axis=0))\n"
                    "    scale = tl.where(row_max == 0.0, 1.0, row_max / 127.0)\n"
                    "    inv_scale = 1.0 / scale\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(x_ptr + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        q = tl.clamp((g * tl.sigmoid(g) * u) * inv_scale, -128.0, 127.0).to(tl.int8)\n"
                    "        tl.store(out_ptr + offs, q, mask=m)\n"
                ),
            }
        ),
    ]


__all__ = [
    "BUILTIN_OPERATOR_SPECS",
    "CandidateProposal",
    "DOMESTIC_LLM_PRESETS",
    "DockerNPURunner",
    "EvolutionConfig",
    "EvolutionEngine",
    "EvolutionResult",
    "GenerationRecord",
    "HardwareRunner",
    "LLMClient",
    "LocalMockNPURunner",
    "LocalNPURunner",
    "OfflineScriptedLLMClient",
    "OpenAICompatibleLLMClient",
    "OperatorSpec",
    "SSHNPURunner",
    "TileSpec",
    "build_offline_demo_responses",
    "generate_valid_tile_candidates",
    "is_airgap_safe_url",
]
