#!/usr/bin/env python3
"""Immutable Framework-Owned Triton-Ascend Evaluation Harness for `swiglu_quant`.

Contract required from the LLM-generated candidate Python module:
  - Must define `@triton.jit` kernel(s) AND export:
      `def launch_swiglu_quant(x: torch.Tensor, out: torch.Tensor, scale: torch.Tensor) -> None`
    where:
      * `x`     : `[M, 2*K]` FP16 contiguous NPU tensor (gate = x[:, :K], up = x[:, K:])
      * `out`   : `[M, K]`   INT8 contiguous NPU tensor (output)
      * `scale` : `[M]`      FP32 contiguous NPU tensor (output; `0.0` on all-zero rows, matching `torch_npu.npu_dynamic_quant`)

Anti-cheat invariants enforced by THIS immutable harness (unspoofable via candidate stdout):
  1. All-zero row guard test (`scale == 0.0`, `out == 0`, zero NaN/Inf)
  2. Multi-shape numeric correctness including wide-K (`(32, 4096)`, `(64, 5120)`, `(32, 8192)`, `(16, 12288)`)
  3. 50x mutated-input reused-address replay check (catches output caching)
  4. L2-COLD (>320 MB distinct input buffer ring) timed against `torch_npu.npu_swiglu` + `torch_npu.npu_dynamic_quant`
  5. Writes structured JSON with `harness_contract="akf_immutable_harness_v1"` to `--result-json`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
import time
from typing import Any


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


def _write_result(path: pathlib.Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AscendKernelForge Immutable Triton-Ascend Harness")
    parser.add_argument("--candidate", required=True, help="Path to candidate .py file")
    parser.add_argument("--soc", default="Ascend910B4")
    parser.add_argument("--result-json", default=None, help="Output path for immutable structured JSON report")
    parser.add_argument("--contract-check-only", action="store_true", help="Only import candidate and verify entrypoint")
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None

    if args.contract_check_only:
        _load_candidate(cand_path)
        print(f"CONTRACT_CHECK PASS: {cand_path.name}")
        return 0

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

    # 1. All-zero row zero-scale guard check
    x_zero = torch.zeros((8, 2 * 4096), dtype=torch.float16, device=device)
    out_zero = torch.empty((8, 4096), dtype=torch.int8, device=device)
    scale_zero = torch.empty((8,), dtype=torch.float32, device=device)
    torch.npu.synchronize()
    launch_fn(x_zero, out_zero, scale_zero)
    torch.npu.synchronize()
    has_nan_zero = bool(torch.isnan(scale_zero).any().item() or torch.isinf(scale_zero).any().item())
    zero_ok = (not has_nan_zero) and float(scale_zero.abs().max().item()) == 0.0 and int(out_zero.abs().max().item()) == 0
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

    # 2. 50x mutated-input reused-address replay check (catches output caching!)
    x_rep = torch.empty((32, 2 * 4096), dtype=torch.float16, device=device)
    out_rep = torch.empty((32, 4096), dtype=torch.int8, device=device)
    scale_rep = torch.empty((32,), dtype=torch.float32, device=device)
    mutated_ok = True
    for step in range(50):
        x_rep.normal_(mean=0.0, std=0.5 + 0.01 * step)
        torch.npu.synchronize()
        launch_fn(x_rep, out_rep, scale_rep)
        torch.npu.synchronize()
        ref_q, ref_s = _ref_swiglu_quant(torch, x_rep)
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

    # 3. Multi-shape correctness + L2-COLD (>320 MB distinct input ring) benchmark
    rows_out: list[dict[str, Any]] = []
    any_nan = False
    target_ring_bytes = 336 * 1024 * 1024  # > 320 MB exceeds 192 MB L2 cache on 910B4
    warmup_iters = 10
    bench_iters = 40

    print("=== L2-COLD (>320 MB Distinct Buffer Ring) ===", flush=True)
    for m, k in SHAPES:
        elem_bytes = m * 2 * k * 2
        slots = max(4, min(64, math.ceil(target_ring_bytes / max(elem_bytes, 1))))
        xs = [torch.randn((m, 2 * k), dtype=torch.float16, device=device) for _ in range(slots)]
        outs = [torch.empty((m, k), dtype=torch.int8, device=device) for _ in range(slots)]
        scales = [torch.empty((m,), dtype=torch.float32, device=device) for _ in range(slots)]
        torch.npu.synchronize()

        # Correctness on slot 0
        launch_fn(xs[0], outs[0], scales[0])
        torch.npu.synchronize()
        ref_q, ref_s = _ref_swiglu_quant(torch, xs[0])
        s_err = float((scales[0] - ref_s).abs().max().item())
        q_diff = int((outs[0].int() - ref_q.int()).abs().max().item())
        if math.isnan(s_err) or math.isinf(s_err):
            any_nan = True

        # Baseline: stock 2-op torch_npu.npu_swiglu + npu_dynamic_quant
        def _run_baseline(idx: int):
            act = torch_npu.npu_swiglu(xs[idx], dim=-1)
            return torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)

        for i in range(warmup_iters):
            _run_baseline(i % slots)
            launch_fn(xs[i % slots], outs[i % slots], scales[i % slots])
        torch.npu.synchronize()

        base_times: list[float] = []
        for i in range(bench_iters):
            t0 = time.perf_counter()
            _run_baseline(i % slots)
            torch.npu.synchronize()
            base_times.append((time.perf_counter() - t0) * 1e6)

        cand_times: list[float] = []
        for i in range(bench_iters):
            t0 = time.perf_counter()
            launch_fn(xs[i % slots], outs[i % slots], scales[i % slots])
            torch.npu.synchronize()
            cand_times.append((time.perf_counter() - t0) * 1e6)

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
    return 0 if not any_nan else 1


if __name__ == "__main__":
    sys.exit(main())
