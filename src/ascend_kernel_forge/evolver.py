"""Autonomous Hardware-in-the-Loop Evolutionary Kernel Synthesis Engine."""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol

from .diagnoser import DiagnosticReport, diagnose_failure
from .kb import HardwareKB, check_gemm_tile, load_kb
from .verifier import AntiCheatPolicy, VerificationReport, verify_benchmark_log


@dataclass
class TileSpec:
    BM: int
    BN_CAP: int
    BK_L1: int
    BK_L0: int
    L1B_STAGES: int
    resident_l1a: bool
    sync_mode: str = "pdl_zero_epoch"  # "serial" | "pdl_zero_epoch" | "mix_hw_ccflag"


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


@dataclass
class EvolutionConfig:
    target_arch: str = "dav-c220"
    soc_version: str = "Ascend910B4"
    max_generations: int = 6
    target_shape: tuple[int, int, int] = (64, 4096, 4096)
    output_dir: str = "forge_runs"
    policy: AntiCheatPolicy = field(default_factory=AntiCheatPolicy)


@dataclass
class EvolutionResult:
    best_generation: int | None
    best_score: float
    history: list[GenerationRecord]


class HardwareRunner(Protocol):
    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]: ...


class LocalNPURunner:
    """Executes benchmark script directly on a local Ascend NPU host."""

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


class SSHNPURunner:
    """Syncs a kernel workspace to a remote Ascend 910B/910C/950 host over SSH and collects logs."""

    def __init__(self, ssh_target: str, remote_dir: str = "/tmp/akf_run", cann_env: str = "/usr/local/Ascend/cann-9.2.1/set_env.sh"):
        self.ssh_target = ssh_target
        self.remote_dir = remote_dir
        self.cann_env = cann_env

    def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
        rel_script = script_path.relative_to(workdir)
        subprocess.run(["ssh", self.ssh_target, f"rm -rf {self.remote_dir} && mkdir -p {self.remote_dir}"], check=True)
        subprocess.run(["scp", "-r", str(workdir / "csrc"), str(workdir / "scripts"), f"{self.ssh_target}:{self.remote_dir}/"], check=True)
        cmd = f"cd {self.remote_dir} && source {self.cann_env} && PYTHONUNBUFFERED=1 python3 {rel_script} --soc {soc_version}"
        proc = subprocess.run(["ssh", self.ssh_target, cmd], capture_output=True, text=True, check=False)
        return proc.returncode, proc.stdout + "\n" + proc.stderr


class OpenAICompatibleLLMClient:
    """Minimal zero-dependency OpenAI-compatible client for autonomous kernel mutation prompts."""

    def __init__(self, model: str, api_key: str | None = None, base_url: str = "https://api.openai.com/v1"):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError("Missing API key for OpenAICompatibleLLMClient (set OPENAI_API_KEY).")
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]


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
                            # Prefer single N-wave per core, high L1 prefetch depth, larger BK_L0, and resident L1A for small M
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


class EvolutionEngine:
    """Runs the Generate -> Static SRAM Gate -> Hardware Run -> Diagnose -> Anti-Cheat Verify loop."""

    def __init__(
        self,
        config: EvolutionConfig,
        runner: HardwareRunner,
        apply_candidate_fn: Callable[[int, TileSpec, str, pathlib.Path], pathlib.Path],
    ):
        self.config = config
        self.kb = load_kb(config.target_arch)
        self.runner = runner
        self.apply_candidate_fn = apply_candidate_fn

    def build_feedback_prompt(self, history: list[GenerationRecord]) -> str:
        parts = [self.kb.format_prompt_constraints()]
        if history:
            last = history[-1]
            parts.append(
                f"\nPrevious Generation {last.generation} ({last.candidate_id}): "
                f"exit={last.runner_exit_code}, anti_cheat={last.anti_cheat_passed}, "
                f"L2-Cold geomean vs aclnnOut={last.l2_cold_geomean_vs_out:.3f}x, "
                f"vs aclnnNZ={last.l2_cold_geomean_vs_nz:.3f}x, "
                f"pure overlap={last.l2_cold_geomean_pure_overlap:.3f}x."
            )
            if last.static_errors:
                parts.append("Static SRAM Errors: " + "; ".join(last.static_errors))
            if last.diagnostics:
                parts.append("Hardware Diagnostics: " + "; ".join(last.diagnostics))
            if last.violations:
                parts.append("Anti-Cheat Violations: " + "; ".join(last.violations))
        return "\n".join(parts)

    def run(self, workdir: pathlib.Path, candidates: list[TileSpec] | None = None) -> EvolutionResult:
        M, N, K = self.config.target_shape
        pool = candidates or generate_valid_tile_candidates(self.kb, M, N, K)
        history: list[GenerationRecord] = []
        best_gen: int | None = None
        best_score = -1.0

        out_dir = pathlib.Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        for gen in range(min(self.config.max_generations, len(pool))):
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
            )
            if not chk.ok:
                history.append(
                    GenerationRecord(
                        generation=gen,
                        candidate_id=cid,
                        tile_spec=asdict(spec),
                        static_sram_ok=False,
                        static_errors=chk.errors,
                        runner_exit_code=-1,
                        anti_cheat_passed=False,
                        violations=["Rejected by pre-compile static SRAM gate."],
                        diagnostics=[],
                        l2_cold_geomean_vs_out=0.0,
                        l2_cold_geomean_vs_nz=0.0,
                        l2_cold_geomean_pure_overlap=0.0,
                        score=0.0,
                    )
                )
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

            rec = GenerationRecord(
                generation=gen,
                candidate_id=cid,
                tile_spec=asdict(spec),
                static_sram_ok=True,
                static_errors=[],
                runner_exit_code=exit_code,
                anti_cheat_passed=ver.passed_anti_cheat,
                violations=ver.violations,
                diagnostics=[f"{f.code}: {f.summary}" for f in diag.findings],
                l2_cold_geomean_vs_out=gm_out,
                l2_cold_geomean_vs_nz=gm_nz,
                l2_cold_geomean_pure_overlap=gm_ov,
                score=round(score, 4),
            )
            history.append(rec)
            if score > best_score:
                best_score = score
                best_gen = gen

        (out_dir / "evolution_history.json").write_text(
            json.dumps([asdict(r) for r in history], indent=2), encoding="utf-8"
        )
        return EvolutionResult(best_generation=best_gen, best_score=round(best_score, 4), history=history)
