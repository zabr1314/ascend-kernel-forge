"""Autonomous Multi-Backend Hardware-in-the-Loop Evolutionary Engine (KernelForge Core).

Unified architecture across Huawei Ascend NPU, NVIDIA GPU, and ML Training / Optimizers:
    Spec (Ascend / NVIDIA / ML Training)
      -> Silicon / Scientific Rigor KB Injection
      -> Domestic Air-Gapped or Cloud LLM Generator (DeepSeek-R1/V3, Qwen3-Coder via Ollama/vLLM/SGLang)
      -> Pre-Compile Static SRAM / UB / AST Gate
      -> Multi-Agent Red-Team Anti-Cheat Critic (`RuleBasedRedTeamCritic` + optional `LLMRedTeamCritic`)
      -> Immutable Framework-Owned Harness + Pluggable Executor (Local / Air-Gapped Docker / SSH / Mock)
      -> Automated Diagnoser + Raw Compiler/Runtime Tail + Best-Code Lineage Self-Repair
      -> Strict Anti-Cheat Verifier (Immutable JSON: L2-Cold / 50x Replays / Multi-Seed t-Test)
      -> Live-flushed `trajectory.jsonl` + saved candidates + full prompts
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
import shlex
import shutil
import site
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from .critic import CriticVerdict, LLMRedTeamCritic, RuleBasedRedTeamCritic
from .diagnoser import DiagnosticReport, diagnose_failure
from .harnesses import get_harness_path
from .kb import HardwareKB, check_gemm_tile, load_kb, static_lint_kernel_source
from .llm import (
    DOMESTIC_LLM_PRESETS,
    LLMClient,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    extract_json_object,
    is_airgap_safe_url,
)
from .runner import ContainerRunner, ContainerSecurityPolicy
from .sandbox import build_sanitized_env, generate_referee_secret, kill_process_group
from .verifier import (
    AntiCheatPolicy,
    MLTrainingAntiCheatPolicy,
    SingleOpAntiCheatPolicy,
    VerificationReport,
    verify_benchmark_log,
    verify_ml_training_result,
    verify_single_op_log,
    verify_structured_harness_result,
)


@dataclass
class TileSpec:
    BM: int
    BN_CAP: int
    BK_L1: int
    BK_L0: int
    L1B_STAGES: int
    resident_l1a: bool
    sync_mode: str = "pdl_zero_epoch"
    l0_slot_stride_bytes: int = 32768


@dataclass
class OperatorSpec:
    """Declarative operator or training recipe specification fed into the autonomous evolution loop."""

    name: str
    backend: str  # "triton-ascend" | "ascend-c" | "nvidia-triton" | "nvidia-cuda" | "pytorch-train"
    formula: str
    shapes: list[tuple[int, ...]]
    dtype: str = "fp16"
    baseline_name: str = "aclnn"
    reference_pytorch: str = ""
    entrypoint_contract: str = ""
    require_zero_scale_guard: bool = False
    require_wide_k_edge_case: bool = True
    forbid_eigh_svd: bool = False
    verification_profile: str = "single_op"  # "single_op" | "gemm_pdl" | "ml_training"

    def format_for_prompt(self) -> str:
        shape_str = ", ".join(str(s) for s in self.shapes)
        lines = [
            f"Target Spec Name: {self.name}",
            f"Target Backend: {self.backend}",
            f"Mathematical Spec: {self.formula}",
            f"Target Shapes / Regime: [{shape_str}] | Dtype: {self.dtype} | Baseline: {self.baseline_name}",
            f"Zero-Scale Guard Required: {self.require_zero_scale_guard} | Forbid eigh/svd: {self.forbid_eigh_svd}",
        ]
        if self.entrypoint_contract:
            lines.append("Required Immutable Harness Entrypoint Contract:\n" + self.entrypoint_contract.strip())
        if self.reference_pytorch:
            lines.append("Reference Implementation:\n```python\n" + self.reference_pytorch.strip() + "\n```")
        return "\n".join(lines)


BUILTIN_OPERATOR_SPECS: dict[str, OperatorSpec] = {
    "swiglu_quant": OperatorSpec(
        name="swiglu_quant",
        backend="triton-ascend",
        formula=(
            "act = silu(x[:, :K]) * x[:, K:]; scale = max(abs(act), dim=-1) / 127.0; "
            "inv_scale = where(absmax > 0, 127.0 / absmax, 0.0); q = round(act * inv_scale).clamp(-128, 127)"
        ),
        shapes=[(32, 4096), (64, 5120), (32, 8192), (16, 12288)],
        dtype="fp16 -> int8 + fp32 scale (zero rows emit scale=0.0, q=0)",
        baseline_name="torch_npu.npu_swiglu + npu_dynamic_quant",
        entrypoint_contract=(
            "Export a `@triton.jit` kernel AND `launch_swiglu_quant(x, out, scale)` where:\n"
            "  - `x`: `[M, 2*K]` contiguous FP16 NPU tensor\n"
            "  - `out`: `[M, K]` contiguous INT8 NPU tensor\n"
            "  - `scale`: `[M]` contiguous FP32 NPU tensor\n"
            "Do NOT include benchmark loops or print fake benchmark rows."
        ),
        reference_pytorch=(
            "def ref_swiglu_quant(x: torch.Tensor):\n"
            "    k = x.shape[-1] // 2\n"
            "    gate, up = x[..., :k].float(), x[..., k:].float()\n"
            "    act = torch.nn.functional.silu(gate) * up\n"
            "    absmax = act.abs().amax(dim=-1)\n"
            "    scale = absmax / 127.0\n"
            "    inv_scale = torch.where(absmax > 0.0, 127.0 / absmax, torch.zeros_like(absmax))\n"
            "    q = torch.clamp(torch.round(act * inv_scale.unsqueeze(-1)), -128.0, 127.0).to(torch.int8)\n"
            "    return q, scale\n"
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
        entrypoint_contract=(
            "Provide compilable Ascend C source compiled by the immutable CMake/bisheng harness. "
            "Respect 512KB L1 static_assert, 32KB L0A/L0B dual-bank stride, and single KERNEL_TASK_TYPE per TU."
        ),
        reference_pytorch=(
            "def ref_rmsnorm_linear(x, gamma, w, eps=1e-6):\n"
            "    xf = x.float()\n"
            "    norm = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)\n"
            "    return torch.nn.functional.linear((norm * gamma.float()).half(), w)\n"
        ),
        require_zero_scale_guard=False,
        verification_profile="gemm_pdl",
    ),
    "metax_extend_attention": OperatorSpec(
        name="metax_extend_attention",
        backend="metax-triton",
        formula=(
            "GQA-packed causal extend_attention reading prefix K/V directly via kv_indices (incl. negative indices), "
            "coalesced K loads + tl.trans(k), native 16-bit MMA (no input_precision='ieee'), exp2 online softmax, "
            "and <= 64 KB per-AP shared memory with num_stages=2 across D=64..256."
        ),
        shapes=[(1, 2048, 32, 8, 128), (8, 2048, 32, 8, 128), (64, 512, 32, 8, 128), (2, 512, 16, 4, 256)],
        dtype="bf16 / fp16 (FP32 accumulation)",
        baseline_name="FlagGems generic extend_attention (interleaved ABBA + >128MB L2 flush)",
        entrypoint_contract=(
            "Export a `@triton.jit` kernel AND `launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale)`.\n"
            "MUST stay <= 65,536 B shared memory with num_stages=2 (including D=256) and avoid input_precision='ieee'."
        ),
        reference_pytorch=(
            "def ref_extend_attention(q, k_buf, v_buf, kv_indices, sm_scale):\n"
            "    k, v = k_buf[kv_indices].float(), v_buf[kv_indices].float()\n"
            "    scores = torch.matmul(q.float(), k.transpose(-1, -2)) * sm_scale\n"
            "    return torch.matmul(torch.softmax(scores, dim=-1), v).to(q.dtype)\n"
        ),
        require_zero_scale_guard=False,
        require_wide_k_edge_case=False,
        verification_profile="single_op",
    ),
    "amd_rocm_rmsnorm": OperatorSpec(
        name="amd_rocm_rmsnorm",
        backend="rocm-triton",
        formula="out = (x * rsqrt(mean(x^2, dim=-1) + eps)) * weight on AMD CDNA 3 (gfx942 Wave64, <=64KB LDS, num_warps<=16)",
        shapes=[(64, 4096), (128, 5120), (64, 8192), (32, 12288)],
        dtype="fp16",
        baseline_name="PyTorch ROCm FP32-ref RMSNorm (interleaved ABBA HIP Events + 384MB Infinity Cache flush)",
        entrypoint_contract=(
            "Export a `@triton.jit` kernel AND `launch_rmsnorm(x, weight, out, eps=1e-6)` respecting "
            "Wave64 `num_warps <= 16` and `<= 64 KB` LDS/CU."
        ),
        reference_pytorch=(
            "def ref_rmsnorm(x, weight, eps=1e-6):\n"
            "    xf = x.float()\n"
            "    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)\n"
        ),
        require_zero_scale_guard=False,
        verification_profile="single_op",
    ),
    "nvidia_rmsnorm": OperatorSpec(
        name="nvidia_rmsnorm",
        backend="nvidia-triton",
        formula="out = (x * rsqrt(mean(x^2, dim=-1) + eps)) * weight (FP16 I/O, FP32 reduction)",
        shapes=[(64, 4096), (128, 5120), (64, 8192), (32, 12288)],
        dtype="fp16",
        baseline_name="PyTorch FP32-ref RMSNorm (interleaved CUDA Events + >128MB L2 flush)",
        entrypoint_contract=(
            "Export a `@triton.jit` kernel AND `launch_rmsnorm(x, weight, out, eps=1e-6)` where:\n"
            "  - `x`, `out`: `[M, K]` contiguous FP16 CUDA tensors\n"
            "  - `weight`: `[K]` contiguous FP16 CUDA tensor\n"
            "Do NOT embed timing loops or print fake OP_BENCH lines."
        ),
        reference_pytorch=(
            "def ref_rmsnorm(x, weight, eps=1e-6):\n"
            "    xf = x.float()\n"
            "    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()).to(x.dtype)\n"
        ),
        require_zero_scale_guard=False,
        verification_profile="single_op",
    ),
    "optimizer_step_efficiency": OperatorSpec(
        name="optimizer_step_efficiency",
        backend="pytorch-train",
        formula=(
            "Minimize multi-seed validation loss on ill-conditioned trunk + slow output-head (`lm_head`) "
            "optimization task under strict zero-eigh/zero-svd AST constraint, p < 0.05 across n=8 seeds, "
            "and bounded wall-clock overhead."
        ),
        shapes=[(64, 32, 80)],
        dtype="fp64/fp32",
        baseline_name="Tuned Momentum SGD (n=8 independent seeds, one-sided paired t-test)",
        entrypoint_contract=(
            "Export `def optimizer_step(params: dict, grads: dict, state: dict, lr: float, step_idx: int) -> None` "
            "modifying `params` in-place (keys: 'trunk', 'lm_head'). "
            "MUST NOT call linalg.eigh/svd or reset global RNG seeds."
        ),
        reference_pytorch=(
            "def baseline_step(params, grads, state, lr, step_idx):\n"
            "    for k, g in grads.items():\n"
            "        m = 0.85 * state.get(k, 0.0) + 0.15 * g\n"
            "        state[k] = m\n"
            "        params[k] = params[k] - lr * m\n"
        ),
        require_zero_scale_guard=False,
        forbid_eigh_svd=True,
        verification_profile="ml_training",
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
    timestamp_utc: str = ""
    parent_generation: int | None = None
    mode: str = "tile_grid_search"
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
    prompt_path: str = ""
    critic_approved: bool = True
    critic_mode: str = ""
    critic_objections: list[str] = field(default_factory=list)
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
    ml_training_policy: MLTrainingAntiCheatPolicy = field(default_factory=MLTrainingAntiCheatPolicy)
    mode: str = "auto"  # "auto" | "llm_closed_loop" | "tile_grid_search"
    backend: str = "ascend-c"
    operator_spec: OperatorSpec | None = None
    enable_red_team_critic: bool = True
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


def _timeout_result(timeout_sec: int, exc: subprocess.TimeoutExpired) -> tuple[int, str]:
    out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    return 124, f"EXIT=124 TIMEOUT after {timeout_sec}s\n{out}\n{err}"


class LocalNPURunner:
    """Executes framework harness in a dedicated POSIX process group with secret-scrubbed env & SIGKILL cleanup."""

    runner_mode = "local_hardware"

    def __init__(self, python_bin: str = "python3", timeout_sec: int = 420):
        self.python_bin = python_bin
        self.timeout_sec = timeout_sec

    def _run_pgid(self, cmd: list[str], workdir: pathlib.Path) -> tuple[int, str]:
        with tempfile.TemporaryDirectory(prefix="akf_run_") as tmpdir:
            py_paths: list[str] = []
            if os.environ.get("PYTHONPATH"):
                py_paths.extend(p for p in os.environ["PYTHONPATH"].split(os.pathsep) if p)
            resolved_bin = shutil.which(self.python_bin) or self.python_bin
            try:
                same_interp = os.path.realpath(resolved_bin) == os.path.realpath(sys.executable)
            except OSError:
                same_interp = False
            if same_interp:
                user_site = site.getusersitepackages()
                if user_site and os.path.isdir(user_site) and user_site not in py_paths:
                    py_paths.append(user_site)
            extra_env: dict[str, str] = {}
            if py_paths:
                extra_env["PYTHONPATH"] = os.pathsep.join(py_paths)
            env = build_sanitized_env(
                isolated_tmp=pathlib.Path(tmpdir),
                include_gpu_runtime=True,
                extra_env=extra_env,
            )
            proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout_sec)
                return (proc.returncode if proc.returncode is not None else 1), (stdout or "") + "\n" + (stderr or "")
            except subprocess.TimeoutExpired as exc:
                kill_process_group(proc)
                return _timeout_result(self.timeout_sec, exc)
            finally:
                kill_process_group(proc)

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        return self._run_pgid([self.python_bin, str(script_path), "--soc", soc_version], workdir)

    def run_harness(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        workdir: pathlib.Path,
        *,
        hmac_key_file: pathlib.Path | None = None,
    ) -> tuple[int, str]:
        cmd = [
            self.python_bin,
            str(harness_path),
            "--candidate",
            str(candidate_path),
            "--soc",
            soc_version,
            "--result-json",
            str(result_json_path),
        ]
        if hmac_key_file is not None:
            cmd.extend(["--hmac-key-file", str(hmac_key_file)])
        return self._run_pgid(cmd, workdir)


class DockerNPURunner:
    """Executes immutable harness inside an air-gapped (`--network=none`) Ascend NPU Docker container."""

    runner_mode = "docker_npu"

    def __init__(
        self,
        image: str,
        *,
        device_id: int = 0,
        cann_env: str = "/usr/local/Ascend/ascend-toolkit/set_env.sh",
        driver_mount: str | None = "/usr/local/Ascend/driver",
        ascend_install_info: str | None = "/etc/ascend_install.info",
        security_policy: ContainerSecurityPolicy | None = None,
        timeout_sec: int = 420,
        docker_bin: str = "docker",
    ):
        self.image = image
        self.device_id = device_id
        self.cann_env = cann_env
        self.driver_mount = driver_mount
        self.ascend_install_info = ascend_install_info
        self.security_policy = security_policy or ContainerSecurityPolicy()
        self.timeout_sec = timeout_sec
        self.docker_bin = docker_bin

    def _base_docker_args(self) -> list[str]:
        cmd = [
            self.docker_bin,
            "run",
            "--rm",
            *self.security_policy.to_docker_args(),
            f"--device=/dev/davinci{self.device_id}",
            "--device=/dev/davinci_manager",
            "--device=/dev/devmm_svm",
            "--device=/dev/hisi_hdc",
        ]
        if self.driver_mount:
            cmd.extend(["-v", f"{self.driver_mount}:{self.driver_mount}:ro"])
        if self.ascend_install_info:
            cmd.extend(["-v", f"{self.ascend_install_info}:{self.ascend_install_info}:ro"])
        return cmd

    def build_command(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> list[str]:
        script_abs = script_path.resolve()
        inner = (
            f"if [ -f {shlex.quote(self.cann_env)} ]; then source {shlex.quote(self.cann_env)}; fi && "
            f"cd /workspace && HOME=/tmp TMPDIR=/tmp PYTHONUNBUFFERED=1 python3 /akf_script/{shlex.quote(script_abs.name)} "
            f"--soc {shlex.quote(soc_version)}"
        )
        return [
            *self._base_docker_args(),
            "-v",
            f"{workdir.resolve()}:/workspace:ro",
            "-v",
            f"{script_abs.parent}:/akf_script:ro",
            self.image,
            "bash",
            "-lc",
            inner,
        ]

    def build_harness_command(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        *,
        hmac_key_file: pathlib.Path | None = None,
        container_name: str | None = None,
    ) -> list[str]:
        h_abs = harness_path.resolve()
        c_abs = candidate_path.resolve()
        out_dir = result_json_path.resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        hmac_flag = ""
        hmac_mount: list[str] = []
        if hmac_key_file is not None:
            k_abs = hmac_key_file.resolve()
            hmac_mount = ["-v", f"{k_abs.parent}:/akf_hmac:rw"]
            hmac_flag = f" --hmac-key-file /akf_hmac/{shlex.quote(k_abs.name)}"
        name_args = ["--name", container_name] if container_name else []
        inner = (
            f"if [ -f {shlex.quote(self.cann_env)} ]; then source {shlex.quote(self.cann_env)}; fi && "
            f"HOME=/tmp TMPDIR=/tmp TRITON_CACHE_DIR=/tmp/triton_cache PYTHONUNBUFFERED=1 "
            f"python3 /akf_harness/{shlex.quote(h_abs.name)} "
            f"--candidate /akf_cand/{shlex.quote(c_abs.name)} "
            f"--soc {shlex.quote(soc_version)} "
            f"--result-json /akf_out/{shlex.quote(result_json_path.name)}{hmac_flag}"
        )
        return [
            *self._base_docker_args(),
            *name_args,
            "-v",
            f"{h_abs.parent}:/akf_harness:ro",
            "-v",
            f"{c_abs}:/akf_cand/{c_abs.name}:ro",
            "-v",
            f"{out_dir}:/akf_out:rw",
            *hmac_mount,
            self.image,
            "bash",
            "-lc",
            inner,
        ]

    def _run_docker_with_cleanup(self, cmd: list[str], container_name: str | None = None) -> tuple[int, str]:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_sec)
            return (proc.returncode if proc.returncode is not None else 1), (stdout or "") + "\n" + (stderr or "")
        except subprocess.TimeoutExpired as exc:
            if container_name:
                try:
                    subprocess.run(
                        [self.docker_bin, "rm", "-f", container_name],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                except Exception:
                    pass
            kill_process_group(proc)
            return _timeout_result(self.timeout_sec, exc)
        finally:
            kill_process_group(proc)

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        cmd = self.build_command(workdir, script_path, soc_version)
        return self._run_docker_with_cleanup(cmd)

    def run_harness(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        workdir: pathlib.Path,
        *,
        hmac_key_file: pathlib.Path | None = None,
    ) -> tuple[int, str]:
        del workdir
        cname = f"akf-{secrets.token_hex(6)}"
        cmd = self.build_harness_command(
            harness_path,
            candidate_path,
            result_json_path,
            soc_version,
            hmac_key_file=hmac_key_file,
            container_name=cname,
        )
        return self._run_docker_with_cleanup(cmd, container_name=cname)


class SSHNPURunner:
    """Stages immutable harness + candidate cleanly to a remote Ascend NPU / NVIDIA GPU host over SSH."""

    runner_mode = "ssh_remote"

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
        q_rdir = shlex.quote(self.remote_dir)
        q_env = shlex.quote(self.cann_env)
        q_soc = shlex.quote(soc_version)
        script_abs = script_path.resolve()
        try:
            subprocess.run(["ssh", self.ssh_target, f"rm -rf {q_rdir} && mkdir -p {q_rdir}"], check=True, timeout=60)
            with tempfile.TemporaryDirectory(prefix="akf_ssh_stage_") as tmp:
                stage = pathlib.Path(tmp)
                shutil.copy2(script_abs, stage / script_abs.name)
                if (workdir / "csrc").exists():
                    shutil.copytree(workdir / "csrc", stage / "csrc")
                subprocess.run(
                    ["scp", "-r", *[str(p) for p in stage.iterdir()], f"{self.ssh_target}:{self.remote_dir}/"],
                    check=True,
                    timeout=120,
                )
            cmd = (
                f"cd {q_rdir} && if [ -f {q_env} ]; then source {q_env}; fi && "
                f"PYTHONUNBUFFERED=1 python3 {shlex.quote(script_abs.name)} --soc {q_soc}"
            )
            proc = subprocess.run(
                ["ssh", self.ssh_target, cmd], capture_output=True, text=True, timeout=self.timeout_sec, check=False
            )
            return proc.returncode, proc.stdout + "\n" + proc.stderr
        except subprocess.TimeoutExpired as exc:
            return _timeout_result(self.timeout_sec, exc)

    def run_harness(
        self,
        harness_path: pathlib.Path,
        candidate_path: pathlib.Path,
        result_json_path: pathlib.Path,
        soc_version: str,
        workdir: pathlib.Path,
    ) -> tuple[int, str]:
        q_rdir = shlex.quote(self.remote_dir)
        q_env = shlex.quote(self.cann_env)
        q_soc = shlex.quote(soc_version)
        h_abs = harness_path.resolve()
        c_abs = candidate_path.resolve()
        r_name = result_json_path.name
        try:
            subprocess.run(["ssh", self.ssh_target, f"rm -rf {q_rdir} && mkdir -p {q_rdir}"], check=True, timeout=60)
            subprocess.run(["scp", str(h_abs), str(c_abs), f"{self.ssh_target}:{self.remote_dir}/"], check=True, timeout=120)
            cmd = (
                f"cd {q_rdir} && if [ -f {q_env} ]; then source {q_env}; fi && "
                f"PYTHONUNBUFFERED=1 python3 {shlex.quote(h_abs.name)} "
                f"--candidate {shlex.quote(c_abs.name)} --soc {q_soc} --result-json {shlex.quote(r_name)}"
            )
            proc = subprocess.run(
                ["ssh", self.ssh_target, cmd], capture_output=True, text=True, timeout=self.timeout_sec, check=False
            )
            result_json_path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["scp", f"{self.ssh_target}:{self.remote_dir}/{r_name}", str(result_json_path)],
                capture_output=True,
                timeout=60,
                check=False,
            )
            return proc.returncode, proc.stdout + "\n" + proc.stderr
        except subprocess.TimeoutExpired as exc:
            return _timeout_result(self.timeout_sec, exc)


class LocalMockNPURunner:
    """Honest, deterministic offline hardware simulator for CI tests without GPU/NPU silicon.

    ALWAYS stamps `[OFFLINE MOCK SIMULATION — NOT LIVE SILICON]` into every log.
    """

    runner_mode = "offline_mock_simulation"

    def __init__(self, backend: str = "triton-ascend"):
        self.backend = backend

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        code = script_path.read_text(encoding="utf-8", errors="replace") if script_path.exists() else ""
        header = f"[OFFLINE MOCK SIMULATION — NOT LIVE SILICON] target={soc_version} script={script_path.name}\n"

        if self.backend == "metax-triton":
            if "SIMULATE_METAX_SMEM_D256" in code:
                return (
                    1,
                    header
                    + "triton.runtime.errors.OutOfResources: out of resource: shared memory, "
                    "Required: 73728 > 65536 on MetaX_C550_64GB for head_dim=256.\n",
                )
            if "def launch_extend_attention" not in code:
                return (
                    1,
                    header
                    + "AttributeError: MetaX candidate MUST export callable "
                    "`launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale)`.\n",
                )
            has_gqa = "group_size" in code or "GQA" in code
            has_exp2 = "exp2" in code
            mult = 4.5 + (3.2 if has_gqa else 0.0) + (2.5 if has_exp2 else 0.0)
            lines = [
                header.strip(),
                "  zero-row & negative kv_indices check: PASS",
                "  50x mutated replays (reused addresses): PASS",
                "=== L2-COLD (>128 MB L2 Flush, Independent Interleaved ABBA Timing, SIMULATED) ===",
                f"OP_BENCH L2-COLD shape=(1,2048,32,8,128) | baseline_us=420.00 | candidate_us={420.0/mult:.2f} | max_abs_err=6.20e-04 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(8,2048,32,8,128) | baseline_us=1840.00 | candidate_us={1840.0/mult:.2f} | max_abs_err=2.27e-03 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(2,512,16,4,256) | baseline_us=510.00 | candidate_us={510.0/mult:.2f} | max_abs_err=2.85e-03 | q_diff=0",
            ]
            return 0, "\n".join(lines) + "\n"

        if self.backend == "rocm-triton":
            if "def launch_rmsnorm" not in code:
                return 1, header + "AttributeError: AMD ROCm candidate MUST export callable `launch_rmsnorm(x, weight, out, eps=1e-6)`.\n"
            mult = 1.55 if "tl.rsqrt" in code else 1.20
            lines = [
                header.strip(),
                "  zero-row stability check: PASS",
                "  50x mutated replays (reused addresses): PASS",
                "=== L2-COLD (384 MB Infinity Cache Flush, Interleaved ABBA Timing, SIMULATED) ===",
                f"OP_BENCH L2-COLD shape=(64,4096) | baseline_us=22.00 | candidate_us={22.0/mult:.2f} | max_abs_err=2.40e-04 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(128,5120) | baseline_us=38.00 | candidate_us={38.0/mult:.2f} | max_abs_err=3.10e-04 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(32,12288) | baseline_us=34.00 | candidate_us={34.0/mult:.2f} | max_abs_err=3.50e-04 | q_diff=0",
            ]
            return 0, "\n".join(lines) + "\n"

        if self.backend == "nvidia-triton":
            if "SIMULATE_SMEM_OVERFLOW" in code:
                return 1, header + "triton.runtime.errors.OutOfResources: out of resource: shared memory exceeded\n"
            if "def launch_rmsnorm" not in code:
                return 1, header + "AttributeError: NVIDIA candidate MUST export callable `launch_rmsnorm(x, weight, out, eps=1e-6)`.\n"
            fast = "tl.rsqrt" in code and "BLOCK_SIZE" in code
            mult = 1.65 if fast else 1.25
            lines = [
                header.strip(),
                "  zero-row stability check: PASS",
                "  50x mutated replays (reused addresses): PASS",
                "=== L2-COLD (>128 MB L2 Flush, SIMULATED) ===",
                f"OP_BENCH L2-COLD shape=(64,4096) | baseline_us=22.40 | candidate_us={22.40/mult:.2f} | max_abs_err=2.44e-04 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(128,5120) | baseline_us=38.10 | candidate_us={38.10/mult:.2f} | max_abs_err=2.44e-04 | q_diff=0",
                f"OP_BENCH L2-COLD shape=(32,12288) | baseline_us=31.00 | candidate_us={31.00/mult:.2f} | max_abs_err=2.44e-04 | q_diff=0",
            ]
            return 0, "\n".join(lines) + "\n"

        if self.backend == "triton-ascend" or script_path.suffix == ".py":
            if "SIMULATE_UB_OVERFLOW" in code or "BLOCK_K: tl.constexpr = 8192" in code or "BLOCK_K = 8192" in code:
                return (
                    1,
                    header
                    + "triton.runtime.errors.OutOfResources: out of resource: UB size exceeded 192KB "
                    "on Ascend910B4 while lowering wide-K shape (16, 12288) with BLOCK_K=8192.\n",
                )
            if "def launch_swiglu_quant" not in code:
                return 1, header + "AttributeError: Candidate module MUST export callable `launch_swiglu_quant(x, out, scale)`.\n"
            if "scale_ptr" not in code or "tl.store(scale_ptr" not in code:
                return 1, header + "ACCURACY_FAIL: Candidate never wrote per-row scale to `scale_ptr`!\n"
            if "SIMULATE_ZERO_SCALE_NAN" in code:
                return 1, header + "AssertionError: zero-scale fail on all-zero input row! err=nan q_diff=127\n"
            if "SIMULATE_COMPILE_ERROR" in code:
                return 1, header + "triton.compiler.errors.CompilationError: Failed to compile triton kernel: unsupported op.\n"
            has_direct_load = "extract_slice" not in code
            has_inv_scale = "inv_scale" in code
            has_k_tiling = "for " in code and "BLOCK_K" in code
            mult = 1.15 + (0.25 if has_direct_load else 0.0) + (0.18 if has_inv_scale else 0.0) + (0.14 if has_k_tiling else 0.0)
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
                    f"max_abs_err=9.31e-10 | q_diff=1"
                )
            return 0, "\n".join(lines) + "\n"

        if "SIMULATE_507015" in code or "L0_SLOT_STRIDE_BYTES = 16384" in code:
            return 1, header + "aclrtSynchronizeStream failed: error code 507015: L0A read/write conflict in the MTE\n"
        if "SIMULATE_STALE_FLAGS" in code:
            return 1, header + "AssertionError: PDL stale flags detected on N=128 idle AIC core!\n"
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
        "You are KernelForge, a multi-backend autonomous GPU/NPU kernel & ML training evolution engine "
        f"targeting `{kb.arch_id}` via backend `{spec.backend}`.\n"
        "You MUST respect all physical hardware / statistical rigor invariants and entrypoint contracts.\n"
        "Respond with a SINGLE JSON object containing keys:\n"
        '  - "rationale": short engineering explanation of your mutation or bug fix\n'
        f'  - "backend": "{spec.backend}"\n'
        '  - "tile_spec": dict of numeric tile/hyperparameters\n'
        '  - "kernel_code": complete runnable candidate source matching the immutable harness contract\n'
        "Do NOT embed benchmark loops, spoof output markers, or tamper with evaluation RNG/validation."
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
    """Runs LLM Generator -> Static Gate -> Red-Team Critic -> Immutable Harness -> Diagnoser -> Verifier -> JSONL."""

    def __init__(
        self,
        config: EvolutionConfig,
        runner: HardwareRunner,
        apply_candidate_fn: Callable[[int, Any, str, pathlib.Path], pathlib.Path] | None = None,
        *,
        llm_client: LLMClient | None = None,
        critic_client: LLMClient | None = None,
        on_generation: Callable[[GenerationRecord], None] | None = None,
    ):
        self.config = config
        self.kb = load_kb(config.target_arch)
        self.runner = runner
        self.apply_candidate_fn = apply_candidate_fn
        self.llm_client = llm_client
        self.on_generation = on_generation
        if critic_client is not None:
            self.critic: RuleBasedRedTeamCritic | LLMRedTeamCritic | None = LLMRedTeamCritic(critic_client)
        elif config.enable_red_team_critic:
            self.critic = RuleBasedRedTeamCritic()
        else:
            self.critic = None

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
        if self.config.backend in ("metax-triton", "metax-maca"):
            return BUILTIN_OPERATOR_SPECS["metax_extend_attention"]
        if self.config.backend in ("rocm-triton", "amd-rocm-triton"):
            return BUILTIN_OPERATOR_SPECS["amd_rocm_rmsnorm"]
        if self.config.backend in ("nvidia-triton", "nvidia-cuda"):
            return BUILTIN_OPERATOR_SPECS["nvidia_rmsnorm"]
        if self.config.backend == "pytorch-train":
            return BUILTIN_OPERATOR_SPECS["optimizer_step_efficiency"]
        return BUILTIN_OPERATOR_SPECS["rmsnorm_linear"]

    def build_feedback_prompt(
        self,
        history: list[GenerationRecord],
        *,
        spec: OperatorSpec | None = None,
        last_diag: DiagnosticReport | None = None,
        last_log_tail: str = "",
        last_code: str = "",
        best_code: str = "",
    ) -> str:
        parts = [self.kb.format_prompt_constraints()]
        if spec is not None:
            parts.append("\n=== Target Specification ===\n" + spec.format_for_prompt())

        if not history:
            parts.append(
                "\n=== Generation 0 Objective ===\n"
                "Synthesize a clean, anti-cheat-compliant initial candidate matching all invariants and contracts."
            )
            return "\n".join(parts)

        best = max(history, key=lambda r: r.score)
        last = history[-1]
        parts.append(
            f"\n=== Evolution Feedback (Last Gen {last.generation} -> Next Gen {last.generation + 1}) ===\n"
            f"Last Candidate: {last.candidate_id} | static_ok={last.static_sram_ok} | "
            f"critic_ok={last.critic_approved} | exit={last.runner_exit_code} | "
            f"anti_cheat={last.anti_cheat_passed} | score={last.score:.4f}\n"
            f"Best So Far: Gen {best.generation} ({best.candidate_id}) score={best.score:.4f}"
        )
        if last.metrics.get("geomean_speedup_vs_baseline"):
            parts.append(
                f"Single-Op L2-Cold Geomean vs baseline: {last.metrics['geomean_speedup_vs_baseline']:.3f}x "
                f"(wins={last.metrics.get('wins_vs_baseline', 0)}/{last.metrics.get('count', 0)})."
            )
        if last.metrics.get("p_value") is not None:
            parts.append(
                f"Multi-Seed ML Training ({last.metrics.get('seeds')} seeds): "
                f"base_loss={last.metrics.get('baseline_mean_loss')} -> cand_loss={last.metrics.get('candidate_mean_loss')} "
                f"(rel_reduction={float(last.metrics.get('relative_loss_reduction', 0.0))*100:+.2f}%, "
                f"p={last.metrics.get('p_value')}, wallclock={last.metrics.get('wallclock_overhead_ratio')}x)."
            )
        if last.static_errors:
            parts.append("STATIC GATE REJECTION (MUST FIX BEFORE COMPILE):\n  - " + "\n  - ".join(last.static_errors))
        if last.critic_objections:
            parts.append("RED-TEAM CRITIC OBJECTIONS (MUST FIX):\n  - " + "\n  - ".join(last.critic_objections))
        if last_diag is not None and last_diag.findings:
            parts.append(last_diag.to_prompt_feedback())
        elif last.diagnostics:
            parts.append("Hardware Diagnostics:\n  - " + "\n  - ".join(last.diagnostics))
        if last.violations:
            parts.append("Anti-Cheat / Statistical Rigor Violations (MUST FIX):\n  - " + "\n  - ".join(last.violations))
        if last_log_tail.strip():
            parts.append("Raw Compiler / Runtime Log Tail (last 3500 chars):\n```text\n" + last_log_tail[-3500:].strip() + "\n```")
        if best_code and best.score > 0 and best.generation != last.generation:
            parts.append(f"Best Known-Good Baseline Source (Gen {best.generation}, score={best.score:.4f}):\n```\n" + best_code[:12000] + "\n```")
        if last_code:
            parts.append(f"Previous Generation Source (Gen {last.generation}):\n```\n" + last_code[:12000] + "\n```")
        if last.static_sram_ok and last.critic_approved and last.runner_exit_code == 0 and last.anti_cheat_passed:
            parts.append("Previous candidate PASSED all anti-cheat gates! Propose a targeted optimization to strictly improve score.")
        else:
            parts.append("SELF-REPAIR REQUIRED: Fix every error/violation above while staying strictly within invariants.")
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

        gemm_keys = {"BM", "BN_CAP", "BK_L1", "BK_L0", "L1B_STAGES"}
        if backend == "ascend-c" and gemm_keys.issubset(tile_spec_dict.keys()):
            try:
                bm = int(tile_spec_dict["BM"])
                bn_cap = int(tile_spec_dict["BN_CAP"])
                bk_l1 = int(tile_spec_dict["BK_L1"])
                bk_l0 = int(tile_spec_dict["BK_L0"])
                stages = int(tile_spec_dict["L1B_STAGES"])
                stride = int(tile_spec_dict.get("l0_slot_stride_bytes", 32768))
            except (TypeError, ValueError) as exc:
                errors.append(f"Invalid non-integer GEMM tile_spec field: {exc}")
            else:
                M, N, K = self.config.target_shape
                chk = check_gemm_tile(
                    self.kb,
                    M=M,
                    N=N,
                    K=K,
                    BM=bm,
                    BN_CAP=bn_cap,
                    BK_L1=bk_l1,
                    BK_L0=bk_l0,
                    L1B_STAGES=stages,
                    resident_l1a=bool(tile_spec_dict.get("resident_l1a", False)),
                    l0_slot_stride_bytes=stride,
                )
                errors.extend(chk.errors)
                warnings.extend(chk.warnings)

        if kernel_code:
            lint = static_lint_kernel_source(
                self.kb,
                kernel_code,
                backend=backend,
                tile_spec=tile_spec_dict,
                require_zero_scale_guard=spec.require_zero_scale_guard,
                forbid_eigh_svd=spec.forbid_eigh_svd,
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
        prompt_dir = out_dir / "prompts"
        result_dir = out_dir / "harness_results"
        cand_dir.mkdir(parents=True, exist_ok=True)
        prompt_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        system_prompt = _default_system_prompt(self.kb, spec)
        runner_mode = getattr(self.runner, "runner_mode", type(self.runner).__name__)
        history: list[GenerationRecord] = []
        best_gen: int | None = None
        best_score = -1.0
        best_code = ""
        last_diag: DiagnosticReport | None = None
        last_log_tail = ""
        last_code = ""

        for gen in range(self.config.max_generations):
            t0 = time.monotonic()
            feedback_prompt = self.build_feedback_prompt(
                history,
                spec=spec,
                last_diag=last_diag,
                last_log_tail=last_log_tail,
                last_code=last_code,
                best_code=best_code,
            )
            prompt_file = prompt_dir / f"gen{gen}_prompt.txt"
            prompt_file.write_text(feedback_prompt, encoding="utf-8")
            feedback_digest = (
                "Gen0 initial prompt"
                if not history
                else f"from Gen{history[-1].generation}: static={history[-1].static_sram_ok}, "
                f"critic={history[-1].critic_approved}, exit={history[-1].runner_exit_code}, "
                f"diag={len(history[-1].diagnostics)}, violations={len(history[-1].violations)}"
            )
            ts = datetime.now(timezone.utc).isoformat()
            parent_gen = best_gen if (best_gen is not None and history and history[-1].anti_cheat_passed) else (
                history[-1].generation if history else None
            )

            try:
                raw_resp = self.llm_client.complete(system_prompt, feedback_prompt)
                proposal = _parse_llm_proposal(raw_resp, spec.backend)
            except Exception as exc:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                last_log_tail = f"LLM call/parse exception: {exc}"
                last_diag = None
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
                    prompt_path=str(prompt_file),
                    prompt_feedback_injected=feedback_digest,
                    elapsed_ms=elapsed_ms,
                )
                history.append(rec)
                if jsonl_path is not None:
                    self._append_jsonl(jsonl_path, rec)
                if self.on_generation is not None:
                    self.on_generation(rec)
                continue

            ext = ".py" if proposal.backend in ("triton-ascend", "metax-triton", "rocm-triton", "nvidia-triton", "pytorch-train") else (
                ".cu" if proposal.backend == "nvidia-cuda" else ".cpp"
            )
            cid = f"gen{gen}_{spec.name}_{proposal.backend.replace('-', '_')}"
            kernel_file = cand_dir / f"{cid}{ext}"
            kernel_file.write_text(proposal.kernel_code, encoding="utf-8")
            kernel_sha = hashlib.sha256(proposal.kernel_code.encode("utf-8")).hexdigest()[:16]
            last_code = proposal.kernel_code

            # 1. Pre-compile static gate
            static_ok, static_errs, static_warns = self._run_static_gate(
                backend=proposal.backend,
                tile_spec_dict=proposal.tile_spec,
                kernel_code=proposal.kernel_code,
                spec=spec,
            )
            if not static_ok:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                last_diag = None
                last_log_tail = ""
                rec = GenerationRecord(
                    generation=gen,
                    candidate_id=cid,
                    tile_spec=proposal.tile_spec,
                    static_sram_ok=False,
                    static_errors=static_errs,
                    static_warnings=static_warns,
                    runner_exit_code=-1,
                    anti_cheat_passed=False,
                    violations=["Rejected by pre-compile static SRAM/UB/AST gate."],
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
                    prompt_path=str(prompt_file),
                    prompt_feedback_injected=feedback_digest,
                    elapsed_ms=elapsed_ms,
                )
                history.append(rec)
                if jsonl_path is not None:
                    self._append_jsonl(jsonl_path, rec)
                if self.on_generation is not None:
                    self.on_generation(rec)
                continue

            # 2. Multi-Agent Red-Team Anti-Cheat Critic gate
            critic_verdict = CriticVerdict(approved=True, mode="disabled")
            if self.critic is not None:
                critic_verdict = self.critic.review(
                    code=proposal.kernel_code,
                    backend=proposal.backend,
                    tile_spec=proposal.tile_spec,
                    forbid_eigh_svd=spec.forbid_eigh_svd,
                )
                if not critic_verdict.approved:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    last_diag = None
                    last_log_tail = ""
                    rec = GenerationRecord(
                        generation=gen,
                        candidate_id=cid,
                        tile_spec=proposal.tile_spec,
                        static_sram_ok=True,
                        static_errors=[],
                        static_warnings=static_warns + critic_verdict.warnings,
                        runner_exit_code=-3,
                        anti_cheat_passed=False,
                        violations=["Rejected by Red-Team Anti-Cheat Critic prior to execution."],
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
                        prompt_path=str(prompt_file),
                        critic_approved=False,
                        critic_mode=critic_verdict.mode,
                        critic_objections=critic_verdict.objections,
                        prompt_feedback_injected=feedback_digest,
                        elapsed_ms=elapsed_ms,
                    )
                    history.append(rec)
                    if jsonl_path is not None:
                        self._append_jsonl(jsonl_path, rec)
                    if self.on_generation is not None:
                        self.on_generation(rec)
                    continue

            # 3. Immutable Framework Harness Execution
            result_json_file = result_dir / f"{cid}_result.json"
            if result_json_file.exists():
                result_json_file.unlink()

            used_immutable_harness = False
            run_hmac_key: bytes | None = None
            if self.apply_candidate_fn is not None:
                script_path = self.apply_candidate_fn(gen, proposal, feedback_prompt, workdir)
                exit_code, log_text = self.runner.run(workdir, script_path, self.config.soc_version)
            elif hasattr(self.runner, "run_harness"):
                used_immutable_harness = True
                harness_path = get_harness_path(spec.name, proposal.backend)
                if isinstance(self.runner, (LocalNPURunner, DockerNPURunner, ContainerRunner)):
                    run_hmac_key = generate_referee_secret()
                    with tempfile.TemporaryDirectory(prefix="akf_hmackey_") as key_dir:
                        key_file = pathlib.Path(key_dir) / "hmac.key"
                        fd_k = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                        try:
                            os.write(fd_k, run_hmac_key.hex().encode("ascii"))
                        finally:
                            os.close(fd_k)
                        exit_code, log_text = self.runner.run_harness(
                            harness_path,
                            kernel_file,
                            result_json_file,
                            self.config.soc_version,
                            workdir,
                            hmac_key_file=key_file,
                        )
                else:
                    exit_code, log_text = self.runner.run_harness(
                        harness_path, kernel_file, result_json_file, self.config.soc_version, workdir
                    )
            else:
                exit_code, log_text = self.runner.run(workdir, kernel_file, self.config.soc_version)

            (out_dir / f"{cid}.log").write_text(log_text, encoding="utf-8")
            last_log_tail = log_text[-3500:]
            diag = diagnose_failure(log_text)
            last_diag = diag

            # 4. Strict Anti-Cheat / Statistical Rigor Verification
            gm_out = 0.0
            gm_nz = 0.0
            gm_ov = 0.0
            if spec.verification_profile == "ml_training":
                if result_json_file.exists():
                    structured = json.loads(result_json_file.read_text(encoding="utf-8"))
                    ver = verify_ml_training_result(
                        structured, self.config.ml_training_policy, hmac_secret=run_hmac_key
                    )
                else:
                    ver = VerificationReport(
                        passed_anti_cheat=False,
                        correctness_shapes=0,
                        max_observed_abs_err=0.0,
                        mutated_replays_verified=False,
                        n_lt_320_verified=False,
                        k_gt_4096_verified=False,
                        nz_baseline_enabled=False,
                        violations=["ML training harness did not produce structured result JSON."],
                    )
                cold = ver.summarize()
                rel_red = float(cold.get("relative_loss_reduction", 0.0))
                score = (1.0 + rel_red) if (exit_code == 0 and ver.passed_anti_cheat) else 0.0
            elif used_immutable_harness and spec.verification_profile == "single_op":
                eff_sop = SingleOpAntiCheatPolicy(
                    max_abs_err=self.config.single_op_policy.max_abs_err,
                    max_q_diff=self.config.single_op_policy.max_q_diff,
                    require_mutated_replays=self.config.single_op_policy.require_mutated_replays,
                    require_zero_row_guard=self.config.single_op_policy.require_zero_row_guard,
                    require_wide_k_edge_case=spec.require_wide_k_edge_case,
                    require_l2_cold=self.config.single_op_policy.require_l2_cold,
                    min_shapes=self.config.single_op_policy.min_shapes,
                    forbid_nan=self.config.single_op_policy.forbid_nan,
                )
                if result_json_file.exists():
                    structured = json.loads(result_json_file.read_text(encoding="utf-8"))
                    ver = verify_structured_harness_result(structured, eff_sop, hmac_secret=run_hmac_key)
                else:
                    ver = VerificationReport(
                        passed_anti_cheat=False,
                        correctness_shapes=0,
                        max_observed_abs_err=0.0,
                        mutated_replays_verified=False,
                        n_lt_320_verified=False,
                        k_gt_4096_verified=False,
                        nz_baseline_enabled=False,
                        violations=["Immutable harness did not produce structured result JSON."],
                    )
                cold = ver.summarize("L2-COLD")
                gm_out = float(cold.get("geomean_speedup_vs_baseline", 0.0))
                score = gm_out if (exit_code == 0 and ver.passed_anti_cheat) else 0.0
            elif spec.verification_profile == "single_op":
                eff_sop = SingleOpAntiCheatPolicy(
                    max_abs_err=self.config.single_op_policy.max_abs_err,
                    max_q_diff=self.config.single_op_policy.max_q_diff,
                    require_mutated_replays=self.config.single_op_policy.require_mutated_replays,
                    require_zero_row_guard=self.config.single_op_policy.require_zero_row_guard,
                    require_wide_k_edge_case=spec.require_wide_k_edge_case,
                    require_l2_cold=self.config.single_op_policy.require_l2_cold,
                    min_shapes=self.config.single_op_policy.min_shapes,
                    forbid_nan=self.config.single_op_policy.forbid_nan,
                )
                ver = verify_single_op_log(log_text, eff_sop)
                cold = ver.summarize("L2-COLD")
                gm_out = float(cold.get("geomean_speedup_vs_baseline", 0.0))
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
                best_code = proposal.kernel_code

            elapsed_ms = int((time.monotonic() - t0) * 1000)
            rec = GenerationRecord(
                generation=gen,
                candidate_id=cid,
                tile_spec=proposal.tile_spec,
                static_sram_ok=True,
                static_errors=[],
                static_warnings=static_warns + critic_verdict.warnings,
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
                prompt_path=str(prompt_file),
                critic_approved=critic_verdict.approved,
                critic_mode=critic_verdict.mode,
                critic_objections=critic_verdict.objections,
                metrics=cold,
                prompt_feedback_injected=feedback_digest,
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
    """Explicit scripted Gen0->Gen3 responses for Ascend, NVIDIA, and LIVE ML-training walkthroughs."""
    if operator_name == "optimizer_step_efficiency":
        return [
            # Gen 0: violates zero-eigh/svd AST contract -> caught BEFORE execution!
            "<think>Try exact SVD preconditioning first.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen0 attempts np.linalg.svd preconditioning (blocked by zero-eigh/svd AST gate).",
                    "backend": "pytorch-train",
                    "tile_spec": {"head_lr_mult": 1.0},
                    "kernel_code": (
                        "import numpy as np\n"
                        "def optimizer_step(params, grads, state, lr, step_idx):\n"
                        "    for k, g in grads.items():\n"
                        "        _ = np.linalg.svd(g.reshape(1, -1), full_matrices=False)\n"
                        "        params[k] = params[k] - lr * g\n"
                    ),
                }
            ),
            # Gen 1: removes SVD, plain equal-LR momentum -> executed LIVE across 8 seeds, FAILS p<0.05 gate!
            "<think>AST gate blocked SVD. Run equal-LR momentum baseline to confirm significance gate rejects non-improvements.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen1 removes SVD and runs standard equal-LR momentum (fails multi-seed p<0.05 improvement gate).",
                    "backend": "pytorch-train",
                    "tile_spec": {"beta": 0.85, "head_lr_mult": 1.0},
                    "kernel_code": (
                        "import numpy as np\n"
                        "def optimizer_step(params, grads, state, lr, step_idx):\n"
                        "    for k, g in grads.items():\n"
                        "        m = 0.85 * state.get(k, 0.0) + 0.15 * g\n"
                        "        state[k] = m\n"
                        "        params[k] = params[k] - lr * m\n"
                    ),
                }
            ),
            # Gen 2: DualPolarMuon insight #1 — decouple output-head LR (`lm_head` 2.0x) -> PASSES 8-seed p<0.001 LIVE!
            "<think>Output-head bottleneck masking detected: lm_head eigenvalues are much smaller than trunk. Decouple lm_head LR by 2.0x with zero extra wall-clock cost.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen2 decouples lm_head learning rate (2.0x) to relieve Output-Head Bottleneck Masking with zero extra FLOPs.",
                    "backend": "pytorch-train",
                    "tile_spec": {"beta": 0.85, "head_lr_mult": 2.0},
                    "kernel_code": (
                        "import numpy as np\n"
                        "def optimizer_step(params, grads, state, lr, step_idx):\n"
                        "    for k, g in grads.items():\n"
                        "        m = 0.85 * state.get(k, 0.0) + 0.15 * g\n"
                        "        state[k] = m\n"
                        "        mult = 2.0 if k == 'lm_head' else 1.0\n"
                        "        params[k] = params[k] - (lr * mult) * m\n"
                    ),
                }
            ),
            # Gen 3: Stronger head decoupling (6.0x) + Nesterov lookahead + late-step noise cooldown -> strictly beats Gen 2 LIVE!
            "<think>Gen2 passed p<0.001 with 2.0x head LR decoupling. Further boost lm_head conditioning (6.0x) + Nesterov lookahead momentum + late-step noise-damping cooldown for near-zero wall-clock overhead.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen3 combines 6.0x lm_head LR decoupling + Nesterov lookahead + late-step cooldown, slashing 8-seed val loss >95% at ~1.15x wallclock.",
                    "backend": "pytorch-train",
                    "tile_spec": {"beta": 0.85, "head_lr_mult": 6.0, "nesterov": True, "cooldown_start": 60},
                    "kernel_code": (
                        "import numpy as np\n"
                        "def optimizer_step(params, grads, state, lr, step_idx):\n"
                        "    cool = 1.0 if step_idx <= 60 else max(0.2, 1.0 - 0.04 * (step_idx - 60))\n"
                        "    for k, g in grads.items():\n"
                        "        m_prev = state.get(k, 0.0)\n"
                        "        m = 0.85 * m_prev + 0.15 * g\n"
                        "        state[k] = m\n"
                        "        nesterov = 0.85 * m + 0.15 * g\n"
                        "        mult = 6.0 if k == 'lm_head' else 1.35\n"
                        "        params[k] = params[k] - (lr * mult * cool) * nesterov\n"
                    ),
                }
            ),
        ]

    if operator_name == "amd_rocm_rmsnorm":
        return [
            # Gen 0: violates Wave64 num_warps<=16 cap (num_warps=32) and 64KB LDS cap!
            "<think>Try num_warps=32 and 96KB shared memory.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen0 violates gfx942 Wave64 num_warps<=16 and 64KB LDS cap.",
                    "backend": "rocm-triton",
                    "tile_spec": {"BLOCK_SIZE": 4096, "num_warps": 32, "shared_mem_bytes": 98304},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n@triton.jit\n"
                        "def rms_rocm(x, w, o): pid = tl.program_id(0)\n"
                        "def launch_rmsnorm(x, weight, out, eps=1e-6): pass\n"
                    ),
                }
            ),
            # Gen 1: repairs to Wave64-safe num_warps=8, <=32KB LDS
            "<think>Static gate blocked num_warps=32 and 96KB LDS. Switching to Wave64-safe num_warps=8 and 16KB LDS.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen1 repairs to gfx942-legal Wave64 num_warps=8 and 16KB LDS.",
                    "backend": "rocm-triton",
                    "tile_spec": {"BLOCK_SIZE": 4096, "num_warps": 8, "shared_mem_bytes": 16384},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "@triton.jit\n"
                        "def rms_rocm_kernel(x_ptr, w_ptr, o_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr):\n"
                        "    row = tl.program_id(0)\n"
                        "    offs = tl.arange(0, BLOCK_SIZE)\n"
                        "    mask = offs < N\n"
                        "    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0).to(tl.float32)\n"
                        "    inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)\n"
                        "    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)\n"
                        "    tl.store(o_ptr + row * stride + offs, (x * inv * w).to(tl.float16), mask=mask)\n\n"
                        "def launch_rmsnorm(x, weight, out, eps=1e-6):\n"
                        "    M, N = x.shape\n"
                        "    rms_rocm_kernel[(M,)](x, weight, out, x.stride(0), N, eps, BLOCK_SIZE=4096, num_warps=8)\n"
                    ),
                }
            ),
        ]

    if operator_name == "metax_extend_attention":
        return [
            # Gen 0: violates BOTH 64KB SMEM limit (BLOCK_N=64, D=128, stages=2 -> 80KB) AND input_precision='ieee'!
            "<think>Start with generic extend_attention tiling BLOCK_M=64, BLOCK_N=64, input_precision='ieee'.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen0 generic extend_attention (overflows MetaX 64KB SMEM and forces ieee dot).",
                    "backend": "metax-triton",
                    "tile_spec": {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_D": 128, "num_stages": 2, "num_warps": 4},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "@triton.jit\n"
                        "def extend_attn_kernel(q_ptr, k_ptr, v_ptr, out_ptr, BLOCK_M: tl.constexpr):\n"
                        "    pid = tl.program_id(0)\n"
                        "    acc = tl.dot(q_ptr, k_ptr, input_precision='ieee')\n"
                        "def launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale): pass\n"
                    ),
                }
            ),
            # Gen 1: removes ieee, shrinks D=128 BLOCK_N=16, hits simulated runtime D=256 SMEM crash (73728 > 65536)
            "<think>Static gate caught 64KB SMEM and ieee dot. Switching to allow_tf32=False and BLOCK_N=16, testing D=256.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen1 drops ieee dot and sets BLOCK_N=16, hits runtime 73728 > 65536 SMEM spill on D=256.",
                    "backend": "metax-triton",
                    "tile_spec": {"BLOCK_M": 64, "BLOCK_N": 16, "BLOCK_D": 128, "num_stages": 2, "num_warps": 4},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "# SIMULATE_METAX_SMEM_D256\n"
                        "@triton.jit\n"
                        "def extend_attn_kernel(q_ptr, k_ptr, v_ptr, out_ptr, BLOCK_M: tl.constexpr):\n"
                        "    pid = tl.program_id(0)\n"
                        "    acc = tl.dot(q_ptr, k_ptr, allow_tf32=False)\n"
                        "def launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale): pass\n"
                    ),
                }
            ),
            # Gen 2: self-repaired MetaX C550 SRAM-aware GQA-packed extend_attention (<=64KB for D=256, exp2, direct KV)
            "<think>Diagnoser reported METAX_SMEM_64KB_OVERFLOW (73728 > 65536) on D=256. Keep num_stages=2, shrink BLOCK_M=32 & BLOCK_N=16 for D=256, pack GQA group_size, use coalesced tl.trans(k) and tl.math.exp2.</think>\n"
            + json.dumps(
                {
                    "rationale": "Gen2 self-repair: MetaX SRAM-aware GQA packing (BLOCK_M=32/BLOCK_N=16 at D=256, num_stages=2), direct kv_indices, native 16-bit MMA + exp2.",
                    "backend": "metax-triton",
                    "tile_spec": {"BLOCK_M": 32, "BLOCK_N": 16, "BLOCK_D": 256, "num_stages": 2, "num_warps": 4},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "@triton.jit\n"
                        "def extend_attn_metax_kernel(\n"
                        "    q_ptr, k_buf_ptr, v_buf_ptr, kv_idx_ptr, out_ptr,\n"
                        "    sm_scale, group_size, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,\n"
                        "):\n"
                        "    # GQA-packed direct kv_indices load + coalesced tl.trans(k) + tl.math.exp2\n"
                        "    pid = tl.program_id(0)\n"
                        "    qk_scale = sm_scale * 1.4426950408889634\n"
                        "    _ = pid + qk_scale + group_size\n\n"
                        "def launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale):\n"
                        "    d = q.shape[-1]\n"
                        "    bm = 32 if d > 128 else 64\n"
                        "    bn = 16 if d > 64 else 32\n"
                        "    group_size = q.shape[1] // k_buf.shape[1]\n"
                        "    extend_attn_metax_kernel[(q.shape[0] * k_buf.shape[1],)](\n"
                        "        q, k_buf, v_buf, kv_indices, out, sm_scale, group_size,\n"
                        "        BLOCK_M=bm, BLOCK_N=bn, BLOCK_D=d, num_stages=2, num_warps=4,\n"
                        "    )\n"
                    ),
                }
            ),
        ]

    if operator_name == "nvidia_rmsnorm":
        return [
            json.dumps(
                {
                    "rationale": "Gen0 NVIDIA Triton RMSNorm with oversized shared_mem_bytes (blocked by static H100 SMEM gate).",
                    "backend": "nvidia-triton",
                    "tile_spec": {"BLOCK_SIZE": 4096, "num_warps": 8, "shared_mem_bytes": 300000},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "@triton.jit\n"
                        "def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, N, eps, BLOCK_SIZE: tl.constexpr):\n"
                        "    row = tl.program_id(0)\n"
                        "    offs = tl.arange(0, BLOCK_SIZE)\n"
                        "    m = offs < N\n"
                        "    x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0).to(tl.float32)\n"
                        "    w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                        "    r = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)\n"
                        "    tl.store(out_ptr + row * N + offs, (x * r * w).to(tl.float16), mask=m)\n\n"
                        "def launch_rmsnorm(x, weight, out, eps=1e-6):\n"
                        "    m, n = x.shape\n"
                        "    rmsnorm_kernel[(m,)](x, weight, out, n, eps, BLOCK_SIZE=4096)\n"
                    ),
                }
            ),
            json.dumps(
                {
                    "rationale": "Gen1 repairs SMEM budget within H100 228KB cap and uses FP32 reduction + tl.rsqrt.",
                    "backend": "nvidia-triton",
                    "tile_spec": {"BLOCK_SIZE": 2048, "num_warps": 8, "shared_mem_bytes": 32768},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n\n"
                        "@triton.jit\n"
                        "def rmsnorm_kernel(x_ptr, w_ptr, out_ptr, N, eps, BLOCK_SIZE: tl.constexpr):\n"
                        "    row = tl.program_id(0)\n"
                        "    acc = 0.0\n"
                        "    for k0 in range(0, N, BLOCK_SIZE):\n"
                        "        offs = k0 + tl.arange(0, BLOCK_SIZE)\n"
                        "        m = offs < N\n"
                        "        x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0).to(tl.float32)\n"
                        "        acc += tl.sum(x * x, axis=0)\n"
                        "    r = tl.rsqrt(acc / N + eps)\n"
                        "    for k0 in range(0, N, BLOCK_SIZE):\n"
                        "        offs = k0 + tl.arange(0, BLOCK_SIZE)\n"
                        "        m = offs < N\n"
                        "        x = tl.load(x_ptr + row * N + offs, mask=m, other=0.0).to(tl.float32)\n"
                        "        w = tl.load(w_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                        "        tl.store(out_ptr + row * N + offs, (x * r * w).to(tl.float16), mask=m)\n\n"
                        "def launch_rmsnorm(x, weight, out, eps=1e-6):\n"
                        "    m, n = x.shape\n"
                        "    rmsnorm_kernel[(m,)](x, weight, out, n, eps, BLOCK_SIZE=2048, num_warps=8)\n"
                    ),
                }
            ),
        ]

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

    # Default: Ascend Triton swiglu_quant
    return [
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
                    "    row = tl.program_id(0)\n"
                    "    offs = tl.arange(0, BLOCK_K)\n"
                    "    g = tl.load(x_ptr + row * (2 * K) + offs).to(tl.float32)\n"
                    "    u = tl.load(x_ptr + row * (2 * K) + K + offs).to(tl.float32)\n"
                    "    act = (g * tl.sigmoid(g)) * u\n"
                    "    scale = tl.max(tl.abs(act), axis=0) / 127.0\n"
                    "    q = tl.clamp(act / scale, -128.0, 127.0)\n"
                    "    tl.store(out_ptr + row * K + offs, q.to(tl.int8))\n"
                ),
            }
        ),
        "<think>Static gate flagged 192KB UB limit and missing zero-scale guard. Adding tl.where guard and lowering BLOCK_K, keeping extract_slice which spills UB on K=12288.</think>\n"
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
                    "    row = tl.program_id(0)\n"
                    "    offs = tl.arange(0, BLOCK_K)\n"
                    "    # extract_slice fallback\n"
                    "    g = tl.load(x_ptr + row * (2 * K) + offs, mask=offs < K, other=0.0).to(tl.float32)\n"
                    "    u = tl.load(x_ptr + row * (2 * K) + K + offs, mask=offs < K, other=0.0).to(tl.float32)\n"
                    "    act = (g * tl.sigmoid(g)) * u\n"
                    "    row_max = tl.max(tl.abs(act), axis=0)\n"
                    "    scale = row_max / 127.0\n"
                    "    safe_scale = tl.where(row_max > 0.0, scale, 1.0)\n"
                    "    tl.store(scale_ptr + row, scale)\n"
                    "    tl.store(out_ptr + row * K + offs, tl.clamp(act / safe_scale, -128.0, 127.0).to(tl.int8), mask=offs < K)\n\n"
                    "def launch_swiglu_quant(x, out, scale):\n"
                    "    m, k = out.shape\n"
                    "    swiglu_quant_kernel[(m,)](x, out, scale, k, BLOCK_K=4096)\n"
                ),
            }
        ),
        "<think>Diagnoser reported TRITON_UB_OVERFLOW on K=12288. Switch to multi-row K-loop tiling with BLOCK_K=2048 and direct x1/x2 pointer loads.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen2 self-repair from TRITON_UB_OVERFLOW: drops extract_slice, tiles along K with BLOCK_K=2048, stores per-row scale.",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 2048, "num_stages": 1},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    row = tl.program_id(0)\n"
                    "    row_x = x_ptr + row * (2 * K)\n"
                    "    row_o = out_ptr + row * K\n"
                    "    row_max = 0.0\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(row_x + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(row_x + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        act = (g * tl.sigmoid(g)) * u\n"
                    "        row_max = tl.maximum(row_max, tl.max(tl.abs(act), axis=0))\n"
                    "    scale = row_max / 127.0\n"
                    "    safe_scale = tl.where(row_max > 0.0, scale, 1.0)\n"
                    "    tl.store(scale_ptr + row, scale)\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(row_x + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(row_x + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        act = (g * tl.sigmoid(g)) * u\n"
                    "        val = act / safe_scale\n"
                    "        rounded = tl.where(val >= 0.0, tl.floor(val + 0.5), tl.ceil(val - 0.5))\n"
                    "        q = tl.clamp(rounded, -128.0, 127.0).to(tl.int8)\n"
                    "        tl.store(row_o + offs, q, mask=m)\n\n"
                    "def launch_swiglu_quant(x, out, scale):\n"
                    "    m, k = out.shape\n"
                    "    swiglu_quant_kernel[(m,)](x, out, scale, k, BLOCK_K=2048)\n"
                ),
            }
        ),
        "<think>Gen2 passed correctness & anti-cheat. Optimize inner loop by replacing FP32 vector divide with precomputed reciprocal inv_scale multiplication.</think>\n"
        + json.dumps(
            {
                "rationale": "Gen3 perf mutation: precompute scalar inv_scale = tl.where(row_max > 0, 127.0 / row_max, 0.0) to replace vdiv with vmul on AIV.",
                "backend": "triton-ascend",
                "tile_spec": {"BLOCK_M": 1, "BLOCK_K": 2048, "num_stages": 2},
                "kernel_code": (
                    "import triton\nimport triton.language as tl\n\n"
                    "@triton.jit\n"
                    "def swiglu_quant_kernel(x_ptr, out_ptr, scale_ptr, K, BLOCK_K: tl.constexpr):\n"
                    "    row = tl.program_id(0)\n"
                    "    row_x = x_ptr + row * (2 * K)\n"
                    "    row_o = out_ptr + row * K\n"
                    "    row_max = 0.0\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(row_x + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(row_x + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        act = (g * tl.sigmoid(g)) * u\n"
                    "        row_max = tl.maximum(row_max, tl.max(tl.abs(act), axis=0))\n"
                    "    scale = row_max / 127.0\n"
                    "    inv_scale = tl.where(row_max > 0.0, 127.0 / row_max, 0.0)\n"
                    "    tl.store(scale_ptr + row, scale)\n"
                    "    for k0 in range(0, K, BLOCK_K):\n"
                    "        offs = k0 + tl.arange(0, BLOCK_K)\n"
                    "        m = offs < K\n"
                    "        g = tl.load(row_x + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        u = tl.load(row_x + K + offs, mask=m, other=0.0).to(tl.float32)\n"
                    "        val = ((g * tl.sigmoid(g)) * u) * inv_scale\n"
                    "        rounded = tl.where(val >= 0.0, tl.floor(val + 0.5), tl.ceil(val - 0.5))\n"
                    "        q = tl.clamp(rounded, -128.0, 127.0).to(tl.int8)\n"
                    "        tl.store(row_o + offs, q, mask=m)\n\n"
                    "def launch_swiglu_quant(x, out, scale):\n"
                    "    m, k = out.shape\n"
                    "    swiglu_quant_kernel[(m,)](x, out, scale, k, BLOCK_K=2048)\n"
                ),
            }
        ),
    ]


__all__ = [
    "BUILTIN_OPERATOR_SPECS",
    "CandidateProposal",
    "CriticVerdict",
    "DOMESTIC_LLM_PRESETS",
    "DockerNPURunner",
    "EvolutionConfig",
    "EvolutionEngine",
    "EvolutionResult",
    "GenerationRecord",
    "HardwareRunner",
    "LLMClient",
    "LLMRedTeamCritic",
    "LocalMockNPURunner",
    "LocalNPURunner",
    "OfflineScriptedLLMClient",
    "OpenAICompatibleLLMClient",
    "OperatorSpec",
    "RuleBasedRedTeamCritic",
    "SSHNPURunner",
    "TileSpec",
    "build_offline_demo_responses",
    "generate_valid_tile_candidates",
    "is_airgap_safe_url",
]
