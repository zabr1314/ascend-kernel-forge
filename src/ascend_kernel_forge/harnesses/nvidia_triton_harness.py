#!/usr/bin/env python3
"""Framework-Owned NVIDIA CUDA / Triton Evaluation Harness.

Distills GPU MODE PMPP v3 verification discipline:
  1. Strict candidate contract: exports `launch_rmsnorm(x, weight, out, eps=1e-6)`
  2. FP32 reference accuracy check + full input immutability checks on `x` and `weight`
  3. 50x mutated-input reused-address replay check (mutating both `x` and `weight`)
  4. 160 MB L2-flush buffer + strict interleaved ABBA (`A -> B -> B -> A`) CUDA Event P50 timing
  5. Writes structured JSON tagged `harness_contract="akf_immutable_harness_v1"` to `--result-json`
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import pathlib
import sys
from typing import Any

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ascend_kernel_forge.critic import RuleBasedRedTeamCritic  # noqa: E402
from ascend_kernel_forge.sandbox import (  # noqa: E402
    load_and_unlink_hmac_key,
    run_contract_check_in_sandbox,
    write_signed_referee_json,
)

SHAPES: list[tuple[int, int]] = [
    (64, 4096),
    (128, 5120),
    (64, 8192),
    (32, 12288),
]


def _load_candidate(candidate_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("akf_nvidia_candidate", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "launch_rmsnorm", None)
    if not callable(fn):
        raise AttributeError("NVIDIA candidate MUST export callable `launch_rmsnorm(x, weight, out, eps=1e-6)`.")
    return fn


def _ref_rmsnorm(torch_mod, x, weight, eps: float = 1e-6):
    xf = x.float()
    rms = torch_mod.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms * weight.float()).to(x.dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KernelForge NVIDIA Triton/CUDA Harness")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--soc", default="NVIDIA_H100")
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--hmac-key-file", default=None)
    parser.add_argument("--contract-check-only", action="store_true")
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None
    secret_key = load_and_unlink_hmac_key(args.hmac_key_file)

    def _write_result(path: pathlib.Path | None, payload: dict[str, Any]) -> None:
        write_signed_referee_json(path, payload, secret_key)

    verdict = RuleBasedRedTeamCritic().review(
        code=cand_path.read_text(encoding="utf-8"), backend="nvidia-triton"
    )
    if not verdict.approved:
        msg = f"FAIL_CLOSED_CRITIC_REJECT: {'; '.join(verdict.objections)}"
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 1

    if args.contract_check_only:
        extra_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        ok, detail = run_contract_check_in_sandbox(cand_path, "launch_rmsnorm", extra_sys_paths=extra_paths)
        print(detail, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    try:
        import torch  # type: ignore
    except ImportError as exc:
        msg = f"ImportError: PyTorch with CUDA not installed ({exc}). Run on an NVIDIA GPU host."
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    if not torch.cuda.is_available():
        msg = "RuntimeError: torch.cuda.is_available() is False. Run on an NVIDIA GPU host."
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    launch_fn = _load_candidate(cand_path)
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Zero-input stability check
    x0 = torch.zeros((8, 4096), dtype=torch.float16, device=device)
    w0 = torch.ones((4096,), dtype=torch.float16, device=device)
    o0 = torch.empty_like(x0)
    launch_fn(x0, w0, o0, 1e-6)
    torch.cuda.synchronize()
    has_nan_zero = bool(torch.isnan(o0).any().item() or torch.isinf(o0).any().item())
    if has_nan_zero or float(o0.abs().max().item()) > 1e-5:
        print("AssertionError: zero-row stability fail! err=nan")
        _write_result(
            res_path,
            {"harness_contract": "akf_immutable_harness_v1", "has_nan_or_inf": has_nan_zero, "zero_row_passed": False, "rows": []},
        )
        return 1
    print("  zero-row stability check: PASS", flush=True)

    # 2. 50x mutated-input reused-address replay check (mutating & verifying BOTH x and weight)
    x_rep = torch.empty((32, 4096), dtype=torch.float16, device=device)
    w_rep = torch.empty((4096,), dtype=torch.float16, device=device)
    o_rep = torch.empty_like(x_rep)
    mutated_ok = True
    for step in range(50):
        x_rep.normal_(0.0, 0.5 + 0.01 * step)
        w_rep.normal_(1.0, 0.1)
        x_s, w_s = x_rep.clone(), w_rep.clone()
        launch_fn(x_rep, w_rep, o_rep, 1e-6)
        torch.cuda.synchronize()
        if not (torch.equal(x_rep, x_s) and torch.equal(w_rep, w_s)):
            mutated_ok = False
            print(f"INPUT_MUTATION_DETECTED mutated replay step={step}")
            break
        ref = _ref_rmsnorm(torch, x_s, w_s, 1e-6)
        err = float((o_rep.float() - ref.float()).abs().max().item())
        if math.isnan(err) or err > 1e-2:
            mutated_ok = False
            print(f"ACCURACY_FAIL mutated replay step={step}: max_abs_err={err:.3e}")
            break
    if not mutated_ok:
        _write_result(
            res_path,
            {"harness_contract": "akf_immutable_harness_v1", "zero_row_passed": True, "mutated_replays_passed": False, "rows": []},
        )
        return 1
    print("  50x mutated replays (reused addresses): PASS", flush=True)

    # 3. Interleaved ABBA L2-COLD (160 MB flush buffer; >= 3.2x H100 50 MB L2, >= 4x A100 40 MB L2)
    flush_buf = torch.empty((160 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    rows_out: list[dict[str, Any]] = []
    any_nan = False
    any_acc_fail = False
    abba_pairs = 20  # 40 baseline + 40 candidate samples in strict A-B-B-A order

    print("=== L2-COLD (160 MB L2 Flush Buffer, Interleaved ABBA CUDA Events) ===", flush=True)
    for m, k in SHAPES:
        x = torch.randn((m, k), dtype=torch.float16, device=device)
        w = torch.randn((k,), dtype=torch.float16, device=device)
        out = torch.empty_like(x)
        x_s, w_s = x.clone(), w.clone()
        launch_fn(x, w, out, 1e-6)
        torch.cuda.synchronize()
        if not (torch.equal(x, x_s) and torch.equal(w, w_s)):
            print(f"INPUT_MUTATION_DETECTED on shape=({m},{k})")
            _write_result(
                res_path,
                {
                    "harness_contract": "akf_immutable_harness_v1",
                    "soc": args.soc,
                    "error": f"INPUT_MUTATION_DETECTED on shape=({m},{k})",
                    "zero_row_passed": True,
                    "mutated_replays_passed": False,
                    "rows": rows_out,
                },
            )
            return 1
        ref = _ref_rmsnorm(torch, x_s, w_s, 1e-6)
        err = float((out.float() - ref.float()).abs().max().item())
        if math.isnan(err) or math.isinf(err):
            any_nan = True
        if math.isnan(err) or math.isinf(err) or err > 1e-2:
            any_acc_fail = True

        def _time_once(fn):
            flush_buf.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) * 1000.0

        def base_fn(x=x, w=w):
            return _ref_rmsnorm(torch, x, w, 1e-6)

        def cand_fn(x=x, w=w, out=out):
            return launch_fn(x, w, out, 1e-6)

        # Warmup
        for _ in range(10):
            base_fn()
            cand_fn()
        torch.cuda.synchronize()

        base_us_list: list[float] = []
        cand_us_list: list[float] = []
        # Strict ABBA interleaving cancels linear TDP clock drift!
        for _ in range(abba_pairs):
            base_us_list.append(_time_once(base_fn))
            cand_us_list.append(_time_once(cand_fn))
            cand_us_list.append(_time_once(cand_fn))
            base_us_list.append(_time_once(base_fn))

        base_us_list.sort()
        cand_us_list.sort()
        b_p50 = base_us_list[len(base_us_list) // 2]
        c_p50 = cand_us_list[len(cand_us_list) // 2]
        shape_lbl = f"({m},{k})"
        print(
            f"OP_BENCH L2-COLD shape={shape_lbl} | baseline_us={b_p50:.2f} | candidate_us={c_p50:.2f} | "
            f"max_abs_err={err:.2e}",
            flush=True,
        )
        rows_out.append(
            {
                "regime": "L2-COLD",
                "shape": shape_lbl,
                "baseline_us": round(b_p50, 4),
                "candidate_us": round(c_p50, 4),
                "max_abs_err": err,
            }
        )

    _write_result(
        res_path,
        {
            "harness_contract": "akf_immutable_harness_v1",
            "soc": args.soc,
            "has_nan_or_inf": any_nan,
            "zero_row_passed": True,
            "mutated_replays_passed": mutated_ok,
            "rows": rows_out,
        },
    )
    return 0 if (not any_nan and not any_acc_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
