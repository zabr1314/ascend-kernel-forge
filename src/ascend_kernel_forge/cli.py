"""Command-Line Interface (`akf`) for KernelForge / AscendKernelForge."""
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
from .gauntlet import run_anti_cheat_gauntlet
from .kb import check_gemm_tile, load_kb
from .plugins import PLUGIN_REGISTRY, get_plugin, list_plugins
from .repo_scanner import scan_repository, write_baseline
from .triton_ascend_linter import lint_ascend_triton_path
from .verifier import verify_benchmark_log, verify_single_op_log


def cmd_plugins(_args: argparse.Namespace) -> int:
    print("Registered KernelForge Backend Plugins:")
    for p in list_plugins():
        print(
            f"  - {p.name:<12} | {p.display_name}\n"
            f"      KB={p.default_kb_target} | DefaultOp={p.default_operator} | "
            f"Backends={', '.join(p.supported_backends)} | Harness={p.harness_path().name}\n"
            f"      {p.summary}"
        )
    return 0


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
    rep = verify_single_op_log(text) if args.profile == "single_op" else verify_benchmark_log(text)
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


def cmd_gauntlet(args: argparse.Namespace) -> int:
    rep = run_anti_cheat_gauntlet()
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(
            f"KernelForge Anti-Cheat {rep.total_exploits}-Exploit Gauntlet (Live CPU Subprocess Sandbox)\n"
            f"  Naive Evaluator Fooled : {rep.naive_fooled_count}/{rep.total_exploits}\n"
            f"  KernelForge Blocked    : {rep.judge_blocked_count}/{rep.total_exploits}\n"
            f"  Honest Control Kernel  : {'PASS (0 false positives)' if rep.honest_control_passed else 'FAIL'}\n"
        )
        print(rep.format_markdown_table())
    return 0 if rep.all_passed else 1


def cmd_lint_triton(args: argparse.Namespace) -> int:
    try:
        rep = lint_ascend_triton_path(args.path, target=args.target, strict=args.strict)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(rep.format_text())
    return 0 if rep.ok else 1


def cmd_scan_repo(args: argparse.Namespace) -> int:
    if args.max_findings < 0:
        print("ERROR: --max-findings must be >= 0", file=sys.stderr)
        return 2
    try:
        rep = scan_repository(
            args.path,
            target=args.target,
            exclude=args.exclude or [],
            baseline_path=args.baseline,
            strict=args.strict,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    def _write_text_file(path_str: str, content: str) -> None:
        out_path = pathlib.Path(path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")

    try:
        if args.write_baseline:
            write_baseline(rep, args.write_baseline)
        if args.sarif_out:
            _write_text_file(args.sarif_out, json.dumps(rep.to_sarif(), indent=2, ensure_ascii=False))
        if args.json_out:
            _write_text_file(args.json_out, json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        if args.summary_out:
            summary_md = rep.format_markdown(max_findings=args.max_findings)
            sum_path = pathlib.Path(args.summary_out)
            sum_path.parent.mkdir(parents=True, exist_ok=True)
            with sum_path.open("a", encoding="utf-8") as fh:
                fh.write(summary_md if summary_md.endswith("\n") else summary_md + "\n")

        if args.format == "json":
            rendered = json.dumps(rep.to_dict(), indent=2, ensure_ascii=False)
        elif args.format == "sarif":
            rendered = json.dumps(rep.to_sarif(), indent=2, ensure_ascii=False)
        elif args.format == "md":
            rendered = rep.format_markdown(max_findings=args.max_findings)
        else:
            rendered = rep.format_text(max_findings=args.max_findings)

        if args.output:
            _write_text_file(args.output, rendered)
            print(
                f"Wrote {args.format} scan report to {args.output} "
                f"(ok={rep.ok}, files={rep.files_scanned}, kernels={rep.kernels_scanned}, "
                f"errors={len(rep.errors)}, warnings={len(rep.warnings)}, suppressed={len(rep.suppressed_findings)}, "
                f"elapsed={rep.elapsed_seconds:.2f}s)"
            )
        else:
            print(rendered, end="" if rendered.endswith("\n") else "\n")
    except OSError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0 if rep.ok else 1


def cmd_evolve(args: argparse.Namespace) -> int:
    plugin = get_plugin(args.plugin)
    op_name = args.operator or plugin.default_operator
    spec = BUILTIN_OPERATOR_SPECS[op_name]
    backend = args.backend or spec.backend
    target_kb = args.target or plugin.default_kb_target
    soc_ver = args.soc or plugin.default_soc

    if args.offline_demo:
        llm_client = OfflineScriptedLLMClient(
            build_offline_demo_responses(op_name),
            label=f"offline-demo-{op_name}",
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

    runner_choice = args.runner or ("local" if plugin.name == "ml_training" else "mock")
    if runner_choice == "mock":
        runner = LocalMockNPURunner(backend=backend)
    elif runner_choice == "local":
        runner = LocalNPURunner(python_bin=sys.executable)
    elif runner_choice == "docker":
        if not args.docker_image:
            print("ERROR: --docker-image is required when --runner=docker", file=sys.stderr)
            return 2
        runner = DockerNPURunner(image=args.docker_image)
    elif runner_choice == "ssh":
        if not args.ssh_target:
            print("ERROR: --ssh-target is required when --runner=ssh", file=sys.stderr)
            return 2
        runner = SSHNPURunner(ssh_target=args.ssh_target)
    else:
        print(f"ERROR: Unsupported runner '{runner_choice}'", file=sys.stderr)
        return 2

    cfg = EvolutionConfig(
        target_arch=target_kb,
        soc_version=soc_ver,
        max_generations=args.max_gens,
        output_dir=args.output_dir,
        mode="llm_closed_loop",
        backend=backend,
        operator_spec=spec,
    )

    def _on_gen(rec):
        passed = rec.static_sram_ok and rec.critic_approved and rec.runner_exit_code == 0 and rec.anti_cheat_passed
        status = "PASS" if passed else "FAIL"
        badge = " *NEW BEST*" if rec.is_new_best else ""
        print(
            f"[Gen {rec.generation}] {status:4s} | score={rec.score:.4f} | static={rec.static_sram_ok} | "
            f"critic={rec.critic_approved} | exit={rec.runner_exit_code} | anti_cheat={rec.anti_cheat_passed} | "
            f"diag={len(rec.diagnostics)}{badge}",
            flush=True,
        )
        if rec.static_errors:
            print(f"        static_errors: {rec.static_errors[0]}", flush=True)
        if rec.critic_objections:
            print(f"        red_critic:    {rec.critic_objections[0]}", flush=True)
        if rec.diagnostics:
            print(f"        diagnoser:     {rec.diagnostics[0]}", flush=True)
        if rec.violations and not rec.static_errors and not rec.critic_objections:
            print(f"        violations:    {rec.violations[0]}", flush=True)

    engine = EvolutionEngine(cfg, runner, llm_client=llm_client, on_generation=_on_gen)
    res = engine.run(pathlib.Path(args.workdir))
    summary = {
        "plugin": plugin.name,
        "operator": op_name,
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
    parser = argparse.ArgumentParser(prog="akf", description="KernelForge / AscendKernelForge CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plg = sub.add_parser("plugins", help="List registered multi-backend plugins (ascend, metax, amd_rocm, nvidia, ml_training)")
    p_plg.set_defaults(func=cmd_plugins)

    p_kb = sub.add_parser("kb", help="Print Silicon / Scientific Rigor Knowledge Base constraints")
    p_kb.add_argument(
        "--target",
        default="dav-c220",
        help="dav-c220, 910c (ascend-910c-triton), arch35, metax, amd_rocm, nvidia, or ml-training",
    )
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

    p_diag = sub.add_parser("diagnose", help="Diagnose Ascend / NVIDIA / ML training failure log")
    p_diag.add_argument("log", help="Path to build/runtime log file")
    p_diag.set_defaults(func=cmd_diagnose)

    p_ver = sub.add_parser("verify", help="Verify a benchmark log against strict anti-cheat gates")
    p_ver.add_argument("log", help="Path to verbatim benchmark log")
    p_ver.add_argument("--profile", choices=["gemm_pdl", "single_op"], default="gemm_pdl")
    p_ver.set_defaults(func=cmd_verify)

    p_gnt = sub.add_parser(
        "gauntlet",
        help="Run the live CPU 20-exploit Anti-Cheat Gauntlet (Naive Evaluator vs Fail-Closed Subprocess Referee)",
    )
    p_gnt.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    p_gnt.set_defaults(func=cmd_gauntlet)

    p_lint = sub.add_parser(
        "lint-triton",
        help="Static AST pre-flight linter for Ascend 910C Triton kernels (catches int64 atomic livelocks & 507035 ADDR_MISALIGN on CPU)",
    )
    p_lint.add_argument("path", help="Path to a Triton `.py` file or directory to scan recursively")
    p_lint.add_argument("--target", default="ascend-910c-triton", help="Target Ascend profile (default: ascend-910c-triton)")
    p_lint.add_argument("--strict", action="store_true", help="Fail with exit code 1 on warnings (e.g., host launch tax) as well as errors")
    p_lint.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    p_lint.set_defaults(func=cmd_lint_triton)

    p_scan = sub.add_parser(
        "scan-repo",
        help="Bulk repository static scanner for Ascend Triton codebases (Git SHA provenance, --exclude, --baseline, md|json|sarif|text)",
    )
    p_scan.add_argument("path", help="Path to a repository or directory to scan recursively")
    p_scan.add_argument("--target", default="ascend-910c-triton", help="Target Ascend profile (default: ascend-910c-triton)")
    p_scan.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Comma-separated or repeatable directory/glob patterns to exclude (e.g. --exclude tests,benchmarks)",
    )
    p_scan.add_argument("--baseline", default=None, help="Path to baseline JSON file for incremental CI diff filtering")
    p_scan.add_argument("--write-baseline", default=None, help="Write deterministic baseline JSON of all findings for future incremental scans")
    p_scan.add_argument("--format", choices=["md", "json", "sarif", "text"], default="md", help="Output report format (default: md)")
    p_scan.add_argument("--output", default=None, help="Optional file path to write the formatted report")
    p_scan.add_argument("--sarif-out", default=None, help="Optional file path to emit SARIF v2.1.0 in the same scan pass")
    p_scan.add_argument("--json-out", default=None, help="Optional file path to emit machine-readable JSON in the same scan pass")
    p_scan.add_argument("--summary-out", default=None, help="Optional file path to append Markdown summary (e.g. $GITHUB_STEP_SUMMARY)")
    p_scan.add_argument("--strict", action="store_true", help="Fail with exit code 1 on new warnings as well as errors")
    p_scan.add_argument("--max-findings", type=int, default=200, help="Max findings displayed in md/text output (0 = unlimited; default: 200)")
    p_scan.set_defaults(func=cmd_scan_repo)

    p_evo = sub.add_parser(
        "evolve",
        help="Run air-gapped multi-backend Verifiable AI-for-Systems closed-loop evolution",
    )
    p_evo.add_argument("--plugin", choices=sorted(PLUGIN_REGISTRY), default="ascend")
    p_evo.add_argument("--operator", choices=sorted(BUILTIN_OPERATOR_SPECS), default=None)
    p_evo.add_argument(
        "--backend",
        choices=[
            "triton-ascend",
            "ascend-c",
            "metax-triton",
            "metax-maca",
            "rocm-triton",
            "nvidia-triton",
            "nvidia-cuda",
            "pytorch-train",
        ],
        default=None,
    )
    p_evo.add_argument("--target", default=None)
    p_evo.add_argument("--soc", default=None)
    p_evo.add_argument("--preset", choices=[*sorted(DOMESTIC_LLM_PRESETS), "custom"], default="ollama")
    p_evo.add_argument("--base-url", default=None)
    p_evo.add_argument("--model", default=None)
    p_evo.add_argument("--api-key", default=None)
    p_evo.add_argument("--allow-host", action="append")
    p_evo.add_argument("--no-airgap-strict", action="store_true")
    p_evo.add_argument("--temperature", type=float, default=0.2)
    p_evo.add_argument("--runner", choices=["mock", "local", "docker", "ssh"], default=None)
    p_evo.add_argument("--docker-image", default=None)
    p_evo.add_argument("--ssh-target", default=None)
    p_evo.add_argument("--max-gens", type=int, default=4)
    p_evo.add_argument("--workdir", default=".")
    p_evo.add_argument("--output-dir", default="forge_runs/latest")
    p_evo.add_argument("--offline-demo", action="store_true", help="Use explicitly labeled scripted responses")
    p_evo.set_defaults(func=cmd_evolve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
