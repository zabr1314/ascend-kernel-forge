"""Command-Line Interface (`akf`) for AscendKernelForge."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .diagnoser import diagnose_failure
from .evolver import (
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
    generate_valid_tile_candidates,
)
from .kb import check_gemm_tile, load_kb
from .verifier import verify_benchmark_log, verify_single_op_log


def cmd_kb(args: argparse.Namespace) -> int:
    kb = load_kb(args.target)
    print(kb.format_prompt_constraints())
    return 0


def cmd_check_sram(args: argparse.Namespace) -> int:
    kb = load_kb(args.target)
    res = check_gemm_tile(
        kb,
        M=args.M,
        N=args.N,
        K=args.K,
        BM=args.BM,
        BN_CAP=args.BN,
        BK_L1=args.BK_L1,
        BK_L0=args.BK_L0,
        L1B_STAGES=args.stages,
        resident_l1a=args.resident_l1a,
    )
    print(
        f"SRAM Check ({kb.arch_id}): ok={res.ok} | "
        f"L1={res.l1_used_bytes // 1024}/{res.l1_limit_bytes // 1024}KB | "
        f"L0A_slot={res.l0a_slot_bytes // 1024}KB | L0B_slot={res.l0b_slot_bytes // 1024}KB | "
        f"L0C={res.l0c_used_bytes // 1024}KB | "
        f"N_per_core=[{res.min_core_n_cols}..{res.max_core_n_cols}] | "
        f"cube_erratum={res.cube_erratum_needed}"
    )
    for e in res.errors:
        print(f"  [ERROR] {e}")
    for w in res.warnings:
        print(f"  [WARN]  {w}")
    return 0 if res.ok else 1


def cmd_suggest_tiles(args: argparse.Namespace) -> int:
    kb = load_kb(args.target)
    cands = generate_valid_tile_candidates(kb, args.M, args.N, args.K)[: args.top]
    print(f"Top {len(cands)} SRAM-legal tile candidates for ({args.M},{args.N},{args.K}) on {kb.arch_id}:")
    for i, c in enumerate(cands, 1):
        print(
            f"  {i}. BM={c.BM:3d} BN_CAP={c.BN_CAP:3d} BK_L1={c.BK_L1:3d} BK_L0={c.BK_L0:3d} "
            f"STAGES={c.L1B_STAGES} RESIDENT_L1A={c.resident_l1a}"
        )
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    text = pathlib.Path(args.log).read_text(encoding="utf-8", errors="replace")
    rep = diagnose_failure(text)
    print(rep.to_prompt_feedback())
    return 1 if rep.has_fatal else 0


def cmd_verify(args: argparse.Namespace) -> int:
    text = pathlib.Path(args.log).read_text(encoding="utf-8", errors="replace")
    if args.profile == "single_op":
        rep = verify_single_op_log(text)
    else:
        rep = verify_benchmark_log(text)
    out = {
        "profile": args.profile,
        "passed_anti_cheat": rep.passed_anti_cheat,
        "correctness_shapes": rep.correctness_shapes,
        "max_observed_abs_err": rep.max_observed_abs_err,
        "max_observed_q_diff": rep.max_observed_q_diff,
        "mutated_replays_verified": rep.mutated_replays_verified,
        "zero_row_verified": rep.zero_row_verified,
        "n_lt_320_verified": rep.n_lt_320_verified,
        "k_gt_4096_verified": rep.k_gt_4096_verified,
        "nz_baseline_enabled": rep.nz_baseline_enabled,
        "l2_hot_summary": rep.summarize("L2-HOT"),
        "l2_cold_summary": rep.summarize("L2-COLD"),
        "violations": rep.violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if rep.passed_anti_cheat else 1


def cmd_evolve(args: argparse.Namespace) -> int:
    spec = BUILTIN_OPERATOR_SPECS[args.operator]
    backend = args.backend or spec.backend

    if args.offline_demo:
        llm_client = OfflineScriptedLLMClient(
            build_offline_demo_responses(args.operator),
            label=f"offline-demo-{args.operator}",
        )
    else:
        allowed_hosts = [h.strip() for h in (args.allow_host or []) if h.strip()]
        llm_client = OpenAICompatibleLLMClient.from_preset(
            args.preset,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            airgap_strict=not args.no_airgap_strict,
            allowed_hosts=allowed_hosts,
            temperature=args.temperature,
        )

    if args.runner == "mock":
        runner = LocalMockNPURunner(backend=backend)
    elif args.runner == "local":
        runner = LocalNPURunner()
    elif args.runner == "docker":
        if not args.docker_image:
            print("ERROR: --docker-image is required when --runner=docker", file=sys.stderr)
            return 2
        runner = DockerNPURunner(image=args.docker_image)
    elif args.runner == "ssh":
        if not args.ssh_target:
            print("ERROR: --ssh-target is required when --runner=ssh", file=sys.stderr)
            return 2
        runner = SSHNPURunner(ssh_target=args.ssh_target)
    else:
        print(f"ERROR: Unsupported runner '{args.runner}'", file=sys.stderr)
        return 2

    cfg = EvolutionConfig(
        target_arch=args.target,
        soc_version=args.soc,
        max_generations=args.max_gens,
        output_dir=args.output_dir,
        mode="llm_closed_loop",
        backend=backend,
        operator_spec=spec,
    )

    def _on_gen(rec):
        status = "PASS" if (rec.static_sram_ok and rec.runner_exit_code == 0 and rec.anti_cheat_passed) else "FAIL"
        badge = " *NEW BEST*" if rec.is_new_best else ""
        print(
            f"[Gen {rec.generation}] {status:4s} | score={rec.score:.4f} | static={rec.static_sram_ok} | "
            f"exit={rec.runner_exit_code} | anti_cheat={rec.anti_cheat_passed} | "
            f"diag={len(rec.diagnostics)}{badge}",
            flush=True,
        )
        if rec.static_errors:
            print(f"        static_errors: {rec.static_errors[0]}", flush=True)
        if rec.diagnostics:
            print(f"        diagnoser:     {rec.diagnostics[0]}", flush=True)

    engine = EvolutionEngine(cfg, runner, llm_client=llm_client, on_generation=_on_gen)
    res = engine.run(pathlib.Path(args.workdir))
    summary = {
        "mode": res.mode,
        "runner_mode": getattr(runner, "runner_mode", type(runner).__name__),
        "llm_model": llm_client.model,
        "llm_endpoint": llm_client.base_url,
        "llm_simulated": llm_client.is_simulated,
        "airgap_verified": llm_client.airgap_verified,
        "best_generation": res.best_generation,
        "best_score": res.best_score,
        "generations_run": len(res.history),
        "trajectory_jsonl": res.jsonl_path,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if res.best_generation is not None else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="akf", description="AscendKernelForge CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kb = sub.add_parser("kb", help="Print Silicon Knowledge Base constraints")
    p_kb.add_argument("--target", default="dav-c220", help="dav-c220 (910B/910C) or arch35 (Ascend 950 experimental)")
    p_kb.set_defaults(func=cmd_kb)

    p_sram = sub.add_parser("check-sram", help="Statically validate an Ascend Cube GEMM tile configuration")
    p_sram.add_argument("--target", default="dav-c220")
    p_sram.add_argument("--M", type=int, required=True)
    p_sram.add_argument("--N", type=int, required=True)
    p_sram.add_argument("--K", type=int, required=True)
    p_sram.add_argument("--BM", type=int, required=True)
    p_sram.add_argument("--BN", type=int, required=True)
    p_sram.add_argument("--BK-L1", dest="BK_L1", type=int, required=True)
    p_sram.add_argument("--BK-L0", dest="BK_L0", type=int, required=True)
    p_sram.add_argument("--stages", type=int, default=3)
    p_sram.add_argument("--resident-l1a", action="store_true")
    p_sram.set_defaults(func=cmd_check_sram)

    p_sug = sub.add_parser("suggest-tiles", help="Suggest top SRAM-legal tile specs for a shape")
    p_sug.add_argument("--target", default="dav-c220")
    p_sug.add_argument("--M", type=int, required=True)
    p_sug.add_argument("--N", type=int, required=True)
    p_sug.add_argument("--K", type=int, required=True)
    p_sug.add_argument("--top", type=int, default=5)
    p_sug.set_defaults(func=cmd_suggest_tiles)

    p_diag = sub.add_parser("diagnose", help="Diagnose Ascend C / Triton-Ascend / CANN runtime failure log")
    p_diag.add_argument("log", help="Path to build/runtime log file")
    p_diag.set_defaults(func=cmd_diagnose)

    p_ver = sub.add_parser("verify", help="Verify a benchmark log against strict anti-cheat gates")
    p_ver.add_argument("log", help="Path to verbatim benchmark log")
    p_ver.add_argument("--profile", choices=["gemm_pdl", "single_op"], default="gemm_pdl")
    p_ver.set_defaults(func=cmd_verify)

    p_evo = sub.add_parser(
        "evolve",
        help="Run air-gapped domestic open-source LLM closed-loop kernel evolution",
    )
    p_evo.add_argument("--operator", choices=sorted(BUILTIN_OPERATOR_SPECS), default="swiglu_quant")
    p_evo.add_argument("--backend", choices=["triton-ascend", "ascend-c"], default=None)
    p_evo.add_argument("--target", default="dav-c220")
    p_evo.add_argument("--soc", default="Ascend910B4")
    p_evo.add_argument("--preset", choices=[*sorted(DOMESTIC_LLM_PRESETS), "custom"], default="ollama")
    p_evo.add_argument("--base-url", default=None, help="Override OpenAI-compatible intranet LLM base URL")
    p_evo.add_argument("--model", default=None, help="Domestic open-source model name (e.g. qwen3-coder:30b, deepseek-r1:32b)")
    p_evo.add_argument("--api-key", default=None, help="Optional Bearer token (not needed for local Ollama/vLLM/SGLang)")
    p_evo.add_argument("--allow-host", action="append", help="Allowlist an internal intranet hostname under airgap_strict")
    p_evo.add_argument("--no-airgap-strict", action="store_true", help="Disable strict local/RFC1918 intranet firewall")
    p_evo.add_argument("--temperature", type=float, default=0.2)
    p_evo.add_argument("--runner", choices=["mock", "local", "docker", "ssh"], default="mock")
    p_evo.add_argument("--docker-image", default=None)
    p_evo.add_argument("--ssh-target", default=None)
    p_evo.add_argument("--max-gens", type=int, default=4)
    p_evo.add_argument("--workdir", default=".")
    p_evo.add_argument("--output-dir", default="forge_runs/latest")
    p_evo.add_argument(
        "--offline-demo",
        action="store_true",
        help="Run explicitly badged offline simulation demo (no live LLM/NPU required)",
    )
    p_evo.set_defaults(func=cmd_evolve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
