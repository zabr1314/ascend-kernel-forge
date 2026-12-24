#!/usr/bin/env python3
"""One-click terminal walkthrough & 90s demo runner for AscendKernelForge.

Supports:
  1. Live Air-Gapped Domestic Open-Source LLM + Immutable NPU Harness:
       python3 scripts/demo_closed_loop.py --preset ollama --model qwen3-coder:30b --runner local
       python3 scripts/demo_closed_loop.py --preset vllm --base-url http://10.0.0.8:8000/v1 --model DeepSeek-R1 --runner docker --docker-image ascend-cann:9.2.1
  2. Explicitly Badged Offline Simulation Demo (for CI & laptops without NPU/LLM):
       python3 scripts/demo_closed_loop.py --offline-demo
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascend_kernel_forge import (  # noqa: E402
    BUILTIN_OPERATOR_SPECS,
    DOMESTIC_LLM_PRESETS,
    DockerNPURunner,
    EvolutionConfig,
    EvolutionEngine,
    LocalMockNPURunner,
    LocalNPURunner,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    SSHNPURunner,
    build_offline_demo_responses,
    is_airgap_safe_url,
    load_kb,
)


class _Style:
    def __init__(self, enabled: bool):
        self.on = enabled

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def bold(self, t: str) -> str:
        return self._w("1", t)

    def cyan(self, t: str) -> str:
        return self._w("36", t)

    def green(self, t: str) -> str:
        return self._w("32", t)

    def yellow(self, t: str) -> str:
        return self._w("33", t)

    def red(self, t: str) -> str:
        return self._w("31", t)

    def dim(self, t: str) -> str:
        return self._w("2", t)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AscendKernelForge Closed-Loop Terminal Demo")
    parser.add_argument("--operator", choices=sorted(BUILTIN_OPERATOR_SPECS), default="swiglu_quant")
    parser.add_argument("--target", default="dav-c220")
    parser.add_argument("--soc", default="Ascend910B4")
    parser.add_argument("--preset", choices=[*sorted(DOMESTIC_LLM_PRESETS), "custom"], default="ollama")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--allow-host", action="append", help="Allowlist internal intranet hostname under airgap_strict")
    parser.add_argument("--no-airgap-strict", action="store_true")
    parser.add_argument("--runner", choices=["mock", "local", "docker", "ssh"], default="mock")
    parser.add_argument("--docker-image", default=None)
    parser.add_argument("--ssh-target", default=None)
    parser.add_argument("--max-gens", type=int, default=4)
    parser.add_argument("--output-dir", default="forge_runs/demo_run")
    parser.add_argument("--offline-demo", action="store_true", help="Run explicitly labeled offline simulation demo")
    parser.add_argument("--pace", type=float, default=0.0, help="Optional sleep seconds between steps for screen recording")
    args = parser.parse_args(argv)

    st = _Style(sys.stdout.isatty())
    spec = BUILTIN_OPERATOR_SPECS[args.operator]
    kb = load_kb(args.target)

    print(st.bold("=" * 78))
    print(st.bold("  AscendKernelForge — Air-Gapped Domestic Open-Source LLM Closed-Loop Demo"))
    print(st.bold("=" * 78))
    if args.offline_demo or args.runner == "mock":
        print(
            st.yellow(
                "  [NOTICE] Offline Simulation Mode Active — exercises exact static gate,\n"
                "           diagnoser self-repair, anti-cheat verifier & JSONL trajectory.\n"
                "           Metrics below are SIMULATED, NOT live Ascend 910B4 silicon."
            )
        )
    print()

    print(st.cyan("[1/4] Air-Gap Intranet Security Firewall Check (Zero Overseas Cloud API Dependency)"))
    blocked_ok, blocked_reason = is_airgap_safe_url("https://api.openai.com/v1")
    print(f"  -> Probing https://api.openai.com/v1       : {st.red('BLOCKED') if not blocked_ok else 'ALLOWED'}")
    print(f"     {st.dim(blocked_reason)}")
    target_url = args.base_url or DOMESTIC_LLM_PRESETS.get(args.preset, {}).get("base_url", "http://127.0.0.1:11434/v1")
    allowed_hosts = [h.strip() for h in (args.allow_host or []) if h.strip()]
    local_ok, local_reason = is_airgap_safe_url(target_url, allowed_hosts)
    print(f"  -> Probing {target_url:<30}: {st.green('VERIFIED') if local_ok else st.red('BLOCKED')}")
    print(f"     {st.dim(local_reason)}")
    if args.pace > 0:
        time.sleep(args.pace)

    print()
    print(st.cyan("[2/4] Injecting PyTorch Operator Spec + Silicon Knowledge Base"))
    print(f"  -> Operator : {st.bold(spec.name)} ({spec.backend}) | Baseline: {spec.baseline_name}")
    print(
        f"  -> Target KB: {st.bold(kb.arch_id)} [{kb.verification_status}] | "
        f"{kb.aic_cores} AIC + {kb.aiv_cores} AIV | L1={kb.l1_bytes // 1024}KB | UB={kb.ub_bytes // 1024}KB"
    )
    if args.pace > 0:
        time.sleep(args.pace)

    if args.offline_demo:
        llm = OfflineScriptedLLMClient(build_offline_demo_responses(args.operator), label=f"demo-{args.operator}")
    else:
        llm = OpenAICompatibleLLMClient.from_preset(
            args.preset,
            model=args.model,
            base_url=args.base_url,
            airgap_strict=not args.no_airgap_strict,
            allowed_hosts=allowed_hosts,
        )

    if args.runner == "mock":
        runner = LocalMockNPURunner(backend=spec.backend)
    elif args.runner == "local":
        runner = LocalNPURunner()
    elif args.runner == "docker":
        if not args.docker_image:
            print("ERROR: --docker-image required for --runner docker", file=sys.stderr)
            return 2
        runner = DockerNPURunner(image=args.docker_image)
    else:
        if not args.ssh_target:
            print("ERROR: --ssh-target required for --runner ssh", file=sys.stderr)
            return 2
        runner = SSHNPURunner(ssh_target=args.ssh_target)

    print()
    print(st.cyan(f"[3/4] Running Autonomous Closed Loop (Gen 0 -> Gen {args.max_gens - 1})"))
    print(f"  -> LLM Model  : {llm.model}")
    print(f"  -> Runner Mode: {getattr(runner, 'runner_mode', type(runner).__name__)}")
    print()

    def _on_gen(rec):
        passed = rec.static_sram_ok and rec.runner_exit_code == 0 and rec.anti_cheat_passed
        tag = st.green("PASS") if passed else st.red("FAIL")
        best_tag = st.green(" ★ NEW BEST") if rec.is_new_best else ""
        print(
            f"  Gen {rec.generation} [{tag}] score={rec.score:.4f} | static={rec.static_sram_ok} | "
            f"exit={rec.runner_exit_code} | anti_cheat={rec.anti_cheat_passed}{best_tag}",
            flush=True,
        )
        print(f"        rationale : {rec.rationale}", flush=True)
        if rec.static_errors:
            print(f"        static_err: {st.yellow(rec.static_errors[0])}", flush=True)
        if rec.diagnostics:
            print(f"        diagnoser : {st.yellow(rec.diagnostics[0])}", flush=True)
        if rec.metrics.get("geomean_speedup_vs_baseline"):
            print(
                f"        l2_cold   : {st.green(str(rec.metrics['geomean_speedup_vs_baseline']) + 'x')} "
                f"({rec.metrics.get('wins_vs_baseline', 0)}/{rec.metrics.get('count', 0)} shapes)",
                flush=True,
            )
        if args.pace > 0:
            time.sleep(args.pace)

    cfg = EvolutionConfig(
        target_arch=args.target,
        soc_version=args.soc,
        max_generations=args.max_gens,
        output_dir=args.output_dir,
        mode="llm_closed_loop",
        backend=spec.backend,
        operator_spec=spec,
    )
    engine = EvolutionEngine(cfg, runner, llm_client=llm, on_generation=_on_gen)
    res = engine.run(REPO_ROOT)

    print()
    print(st.cyan("[4/4] Reproducible Audit Trail & Live-Silicon Command"))
    print(f"  -> Best Gen        : {res.best_generation} (score={res.best_score:.4f})")
    print(f"  -> Trajectory JSONL: {res.jsonl_path}")
    if res.jsonl_path and pathlib.Path(res.jsonl_path).exists():
        lines = pathlib.Path(res.jsonl_path).read_text(encoding="utf-8").strip().splitlines()
        last_obj = json.loads(lines[-1])
        print(
            f"  -> JSONL Records   : {len(lines)} lines | last kernel_sha256={last_obj.get('kernel_sha256')} "
            f"| runner_mode={last_obj.get('runner_mode')}"
        )
    print()
    print(st.dim("  To run on live Ascend 910B4 + local Ollama/vLLM/SGLang via immutable NPU harness:"))
    print(st.dim("    akf evolve --operator swiglu_quant --preset ollama --model qwen3-coder:30b --runner local"))
    return 0 if res.best_generation is not None else 1


if __name__ == "__main__":
    sys.exit(main())
