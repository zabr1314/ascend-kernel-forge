"""Command-Line Interface (`akf`) for AscendKernelForge."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .diagnoser import diagnose_failure
from .evolver import generate_valid_tile_candidates
from .kb import check_gemm_tile, load_kb
from .verifier import verify_benchmark_log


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
    rep = verify_benchmark_log(text)
    out = {
        "passed_anti_cheat": rep.passed_anti_cheat,
        "correctness_shapes": rep.correctness_shapes,
        "max_observed_abs_err": rep.max_observed_abs_err,
        "mutated_replays_verified": rep.mutated_replays_verified,
        "n_lt_320_verified": rep.n_lt_320_verified,
        "k_gt_4096_verified": rep.k_gt_4096_verified,
        "nz_baseline_enabled": rep.nz_baseline_enabled,
        "l2_hot_summary": rep.summarize("L2-HOT"),
        "l2_cold_summary": rep.summarize("L2-COLD"),
        "violations": rep.violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if rep.passed_anti_cheat else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="akf", description="AscendKernelForge CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_kb = sub.add_parser("kb", help="Print Silicon Knowledge Base constraints")
    p_kb.add_argument("--target", default="dav-c220", help="dav-c220 (910B/910C) or arch35 (Ascend 950)")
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

    p_diag = sub.add_parser("diagnose", help="Diagnose Ascend C compiler or CANN runtime failure log")
    p_diag.add_argument("log", help="Path to build/runtime log file")
    p_diag.set_defaults(func=cmd_diagnose)

    p_ver = sub.add_parser("verify", help="Verify a benchmark log against strict anti-cheat gates")
    p_ver.add_argument("log", help="Path to verbatim benchmark log")
    p_ver.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
