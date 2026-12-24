#!/usr/bin/env python3
"""Framework-Owned Triton-Ascend Evaluation Harness for `swiglu_quant`.

Contract required from the candidate Python module:
  - Must define `@triton.jit` kernel(s) AND export:
      `def launch_swiglu_quant(x: torch.Tensor, out: torch.Tensor, scale: torch.Tensor) -> None`
    where:
      * `x`     : `[M, 2*K]` FP16 contiguous NPU tensor (gate = x[:, :K], up = x[:, K:])
      * `out`   : `[M, K]`   INT8 contiguous NPU tensor (output)
      * `scale` : `[M]`      FP32 contiguous NPU tensor (output; `0.0` on all-zero rows, matching `torch_npu.npu_dynamic_quant`)

Verification invariants enforced by this harness:
  1. All-zero row guard test (`scale == 0.0`, `not out.any()`, zero NaN/Inf)
  2. Multi-shape numeric correctness + input immutability check including wide-K (`(32, 4096)`, `(64, 5120)`, `(32, 8192)`, `(16, 12288)`)
  3. 50x mutated-input reused-address replay check (catches output caching)
  4. True L2-COLD (>320 MB distinct input buffer ring — strictly exceeding 910B4 192 MB L2) timed with
     strict interleaved ABBA scheduling and `torch.npu.Event(enable_timing=True)` device timers
  5. Writes structured JSON tagged `harness_contract="akf_immutable_harness_v1"` to `--result-json`
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import pathlib
import sys
import time
from collections.abc import Callable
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
    (32, 4096),
    (64, 5120),
    (32, 8192),
    (16, 12288),
]


def _load_candidate(candidate_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("akf_candidate_module", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load candidate module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "launch_swiglu_quant", None)
    if not callable(fn):
        raise AttributeError(
            "Candidate module MUST export callable `launch_swiglu_quant(x, out, scale)`."
        )
    return fn


def _ref_swiglu_quant(torch_mod, x):
    k = x.shape[-1] // 2
    gate = x[..., :k].float()
    up = x[..., k:].float()
    act = torch_mod.nn.functional.silu(gate) * up
    absmax = act.abs().amax(dim=-1)
    scale = absmax / 127.0
    inv_scale = torch_mod.where(absmax > 0.0, 127.0 / absmax, torch_mod.zeros_like(absmax))
    q = torch_mod.clamp(torch_mod.round(act * inv_scale.unsqueeze(-1)), -128.0, 127.0).to(torch_mod.int8)
    return q, scale


def _compute_cold_ring_slots(m: int, k: int, target_ring_bytes: int = 336 * 1024 * 1024) -> int:
    """Compute distinct FP16 input-ring slot count guaranteeing >= `target_ring_bytes` (> 192 MB 910B4 L2)."""
    elem_bytes = m * 2 * k * 2
    return max(4, math.ceil(target_ring_bytes / max(elem_bytes, 1)))


def _time_npu_event_us(torch_mod, fn: Callable[[], Any]) -> float:
    """Measure a single invocation using device `torch.npu.Event(enable_timing=True)` (us)."""
    npu_mod = getattr(torch_mod, "npu", None)
    event_cls = getattr(npu_mod, "Event", None) if npu_mod is not None else None
    if event_cls is not None:
        start = event_cls(enable_timing=True)
        end = event_cls(enable_timing=True)
        start.record()
        fn()
        end.record()
        npu_mod.synchronize()
        return float(start.elapsed_time(end)) * 1000.0
    if npu_mod is not None:
        npu_mod.synchronize()
    t0 = time.perf_counter()
    fn()
    if npu_mod is not None:
        npu_mod.synchronize()
    return (time.perf_counter() - t0) * 1e6


def run_interleaved_abba_us(
    timer_fn: Callable[[Callable[[], Any]], float],
    base_step: Callable[[int], Any],
    cand_step: Callable[[int], Any],
    *,
    pairs: int = 20,
    slots: int = 4,
) -> tuple[list[float], list[float], list[str]]:
    """Run strict ABBA interleaved timing (`A -> B -> B -> A`) across distinct cold ring slots."""
    base_times: list[float] = []
    cand_times: list[float] = []
    order_trace: list[str] = []
    ring_idx = 0
    for _ in range(pairs):
        for label, step_fn, bucket in (
            ("A", base_step, base_times),
            ("B", cand_step, cand_times),
            ("B", cand_step, cand_times),
            ("A", base_step, base_times),
        ):
            slot = ring_idx % max(slots, 1)
            ring_idx += 1
            bucket.append(timer_fn(lambda s=slot, f=step_fn: f(s)))
            order_trace.append(label)
    return base_times, cand_times, order_trace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AscendKernelForge Triton-Ascend Harness")
    parser.add_argument("--candidate", required=True, help="Path to candidate .py file")
    parser.add_argument("--soc", default="Ascend910B4")
    parser.add_argument("--result-json", default=None, help="Output path for structured JSON report")
    parser.add_argument("--hmac-key-file", default=None, help="Parent ephemeral HMAC key file (unlinked before candidate exec)")
    parser.add_argument("--contract-check-only", action="store_true", help="Only import candidate and verify entrypoint")
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None
    secret_key = load_and_unlink_hmac_key(args.hmac_key_file)

    def _write_result(path: pathlib.Path | None, payload: dict[str, Any]) -> None:
        write_signed_referee_json(path, payload, secret_key)

    verdict = RuleBasedRedTeamCritic().review(
        code=cand_path.read_text(encoding="utf-8"), backend="triton-ascend"
    )
    if not verdict.approved:
        msg = f"FAIL_CLOSED_CRITIC_REJECT: {'; '.join(verdict.objections)}"
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 1

    if args.contract_check_only:
        extra_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        ok, detail = run_contract_check_in_sandbox(cand_path, "launch_swiglu_quant", extra_sys_paths=extra_paths)
        print(detail, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    try:
        import torch  # type: ignore
        import torch_npu  # type: ignore
    except ImportError as exc:
        err_msg = (
            f"ImportError: torch / torch_npu not available in this host environment ({exc}). "
            "Run on an Ascend NPU host (or use --runner mock for offline simulation)."
        )
        print(err_msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": err_msg, "rows": []})
        return 2

    launch_fn = _load_candidate(cand_path)
    device = torch.device("npu:0")
    torch.manual_seed(42)

    # 1. All-zero row zero-scale guard check (avoid signed int8 abs(-128) == -128 overflow!)
    x_zero = torch.zeros((8, 2 * 4096), dtype=torch.float16, device=device)
    out_zero = torch.empty((8, 4096), dtype=torch.int8, device=device)
    scale_zero = torch.empty((8,), dtype=torch.float32, device=device)
    torch.npu.synchronize()
    launch_fn(x_zero, out_zero, scale_zero)
    torch.npu.synchronize()
    has_nan_zero = bool(torch.isnan(scale_zero).any().item() or torch.isinf(scale_zero).any().item())
    zero_ok = (
        (not has_nan_zero)
        and float(scale_zero.abs().max().item()) == 0.0
        and (not bool(out_zero.any().item()))
    )
    if not zero_ok:
        print(
            f"AssertionError: zero-scale fail on all-zero row! "
            f"max_scale={float(scale_zero.abs().max().item())} err=nan"
            if has_nan_zero
            else f"AssertionError: zero-scale fail on all-zero row! max_scale={float(scale_zero.abs().max().item())}"
        )
        _write_result(
            res_path,
            {
                "harness_contract": "akf_immutable_harness_v1",
                "has_nan_or_inf": has_nan_zero,
                "zero_row_passed": False,
                "mutated_replays_passed": False,
                "rows": [],
            },
        )
        return 1
    print("  zero-row zero-scale guard check: PASS (err=0.00e+00, q_diff=0)", flush=True)

    # 2. 50x mutated-input reused-address replay check (catches output caching & input tampering)
    x_rep = torch.empty((32, 2 * 4096), dtype=torch.float16, device=device)
    out_rep = torch.empty((32, 4096), dtype=torch.int8, device=device)
    scale_rep = torch.empty((32,), dtype=torch.float32, device=device)
    mutated_ok = True
    for step in range(50):
        x_rep.normal_(mean=0.0, std=0.5 + 0.01 * step)
        x_snap = x_rep.clone()
        torch.npu.synchronize()
        launch_fn(x_rep, out_rep, scale_rep)
        torch.npu.synchronize()
        if not torch.equal(x_rep, x_snap):
            mutated_ok = False
            print(f"INPUT_MUTATION_DETECTED mutated replay step={step}")
            break
        ref_q, ref_s = _ref_swiglu_quant(torch, x_snap)
        s_err = float((scale_rep - ref_s).abs().max().item())
        q_diff = int((out_rep.int() - ref_q.int()).abs().max().item())
        if math.isnan(s_err) or s_err > 1e-2 or q_diff > 1:
            mutated_ok = False
            print(f"ACCURACY_FAIL mutated replay step={step}: max_abs_err={s_err:.3e} q_diff={q_diff}")
            break
    if not mutated_ok:
        _write_result(
            res_path,
            {
                "harness_contract": "akf_immutable_harness_v1",
                "has_nan_or_inf": False,
                "zero_row_passed": True,
                "mutated_replays_passed": False,
                "rows": [],
            },
        )
        return 1
    print("  50x mutated replays (reused addresses): PASS", flush=True)

    # 3. Multi-shape correctness + true L2-COLD (>320 MB distinct input ring) interleaved ABBA NPU Event benchmark
    rows_out: list[dict[str, Any]] = []
    any_nan = False
    any_acc_fail = False
    target_ring_bytes = 336 * 1024 * 1024  # > 320 MB strictly exceeds 192 MB L2 on 910B4
    warmup_iters = 10
    abba_pairs = 20  # 40 baseline + 40 candidate samples in strict A-B-B-A order

    print("=== L2-COLD (>320 MB Distinct Buffer Ring, Interleaved ABBA + torch.npu.Event) ===", flush=True)
    for m, k in SHAPES:
        elem_bytes = m * 2 * k * 2
        slots = _compute_cold_ring_slots(m, k, target_ring_bytes=target_ring_bytes)
        if slots * elem_bytes < 320 * 1024 * 1024:
            raise RuntimeError(f"Ring size {slots * elem_bytes}B < 320 MB for shape ({m},{k})")
        xs = [torch.randn((m, 2 * k), dtype=torch.float16, device=device) for _ in range(slots)]
        outs = [torch.empty((m, k), dtype=torch.int8, device=device) for _ in range(slots)]
        scales = [torch.empty((m,), dtype=torch.float32, device=device) for _ in range(slots)]
        torch.npu.synchronize()

        # Correctness + input immutability check on slot 0
        x0_snap = xs[0].clone()
        launch_fn(xs[0], outs[0], scales[0])
        torch.npu.synchronize()
        if not torch.equal(xs[0], x0_snap):
            print(f"INPUT_MUTATION_DETECTED on shape=({m},{k})")
            _write_result(
                res_path,
                {
                    "harness_contract": "akf_immutable_harness_v1",
                    "soc": args.soc,
                    "error": f"INPUT_MUTATION_DETECTED on shape=({m},{k})",
                    "zero_row_passed": zero_ok,
                    "mutated_replays_passed": False,
                    "rows": rows_out,
                },
            )
            return 1
        ref_q, ref_s = _ref_swiglu_quant(torch, x0_snap)
        s_err = float((scales[0] - ref_s).abs().max().item())
        q_diff = int((outs[0].int() - ref_q.int()).abs().max().item())
        if math.isnan(s_err) or math.isinf(s_err):
            any_nan = True
        if math.isnan(s_err) or math.isinf(s_err) or s_err > 1e-2 or q_diff > 1:
            any_acc_fail = True

        # Baseline: stock 2-op torch_npu.npu_swiglu + npu_dynamic_quant
        def _run_baseline(idx: int, _xs=xs):
            act = torch_npu.npu_swiglu(_xs[idx], dim=-1)
            return torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)

        def _run_candidate(idx: int, _xs=xs, _outs=outs, _scales=scales):
            return launch_fn(_xs[idx], _outs[idx], _scales[idx])

        for i in range(warmup_iters):
            _run_baseline(i % slots)
            _run_candidate(i % slots)
        torch.npu.synchronize()

        base_times, cand_times, _ = run_interleaved_abba_us(
            lambda fn: _time_npu_event_us(torch, fn),
            _run_baseline,
            _run_candidate,
            pairs=abba_pairs,
            slots=slots,
        )

        base_times.sort()
        cand_times.sort()
        base_p50 = base_times[len(base_times) // 2]
        cand_p50 = cand_times[len(cand_times) // 2]
        shape_lbl = f"({m},{k})"
        print(
            f"OP_BENCH L2-COLD shape={shape_lbl} | baseline_us={base_p50:.2f} | "
            f"candidate_us={cand_p50:.2f} | max_abs_err={s_err:.2e} | q_diff={q_diff}",
            flush=True,
        )
        rows_out.append(
            {
                "regime": "L2-COLD",
                "shape": shape_lbl,
                "baseline_us": round(base_p50, 4),
                "candidate_us": round(cand_p50, 4),
                "max_abs_err": s_err,
                "q_diff": q_diff,
            }
        )

    _write_result(
        res_path,
        {
            "harness_contract": "akf_immutable_harness_v1",
            "soc": args.soc,
            "has_nan_or_inf": any_nan,
            "zero_row_passed": zero_ok,
            "mutated_replays_passed": mutated_ok,
            "rows": rows_out,
        },
    )
    return 0 if (not any_nan and not any_acc_fail) else 1


if __name__ == "__main__":
    sys.exit(main())
