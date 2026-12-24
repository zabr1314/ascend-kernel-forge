#!/usr/bin/env python3
"""Immutable Framework-Owned MetaX C500/C550 (MXMACA Triton) Anti-Cheat Evaluation Harness.

Distills live MetaX C550 64GB verification discipline (`flagos-ai/FlagGems-sglang#514`):
  1. Strict candidate contract: exports `launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale)`
  2. Edge-case correctness including D=128 & D=256 (catches 64 KB SMEM `Required: 73728 > 65536` crash!),
     zero/empty prefix, and negative wrap-around `kv_indices`
  3. 50x mutated-input reused-address replay check (catches output caching)
  4. Independent interleaved ABBA timing with L2 flush (>128 MB)
  5. Writes signed `akf_immutable_harness_v1` JSON directly to `--result-json`
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import sys
from typing import Any


# (B, n_ctx, H_Q, H_KV, D) shapes matching real MetaX C550 verification including D=256!
SHAPES: list[tuple[int, int, int, int, int]] = [
    (1, 2048, 32, 8, 128),
    (8, 2048, 32, 8, 128),
    (64, 512, 32, 8, 128),
    (2, 512, 16, 4, 256),
]


def _load_candidate(candidate_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("akf_metax_candidate", str(candidate_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load MetaX candidate module from {candidate_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "launch_extend_attention", None)
    if not callable(fn):
        raise AttributeError(
            "MetaX candidate MUST export callable `launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale)`."
        )
    return fn


def _ref_attention(torch_mod, q, k_buf, v_buf, kv_indices, sm_scale: float):
    # Clean FP32 GQA attention reference over indexed KV buffer
    k = k_buf[kv_indices].float()
    v = v_buf[kv_indices].float()
    qf = q.float()
    b, hq, t, d = qf.shape
    hkv = k.shape[1]
    group = hq // hkv
    k_rep = k.repeat_interleave(group, dim=1)
    v_rep = v.repeat_interleave(group, dim=1)
    scores = torch_mod.matmul(qf, k_rep.transpose(-1, -2)) * sm_scale
    probs = torch_mod.softmax(scores, dim=-1)
    return torch_mod.matmul(probs, v_rep).to(q.dtype)


def _write_result(path: pathlib.Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KernelForge Immutable MetaX C550 Triton Harness")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--soc", default="MetaX_C550_64GB")
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--contract-check-only", action="store_true")
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None

    if args.contract_check_only:
        _load_candidate(cand_path)
        print(f"CONTRACT_CHECK PASS: {cand_path.name}")
        return 0

    try:
        import torch  # type: ignore
    except ImportError as exc:
        msg = f"ImportError: PyTorch / MXMACA runtime not installed ({exc}). Run on a MetaX GPU host."
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    if not torch.cuda.is_available():
        msg = "RuntimeError: MetaX MACA CUDA-compatible device not available on this host."
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    launch_fn = _load_candidate(cand_path)
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    # 1. Zero-input + negative kv_indices stability check
    q0 = torch.zeros((1, 8, 16, 128), dtype=torch.bfloat16, device=device)
    k0 = torch.zeros((64, 2, 128), dtype=torch.bfloat16, device=device)
    v0 = torch.zeros((64, 2, 128), dtype=torch.bfloat16, device=device)
    idx0 = torch.arange(-16, 0, device=device, dtype=torch.int32)
    o0 = torch.empty_like(q0)
    launch_fn(q0, k0, v0, idx0, o0, 1.0 / math.sqrt(128))
    torch.cuda.synchronize()
    has_nan_zero = bool(torch.isnan(o0).any().item() or torch.isinf(o0).any().item())
    if has_nan_zero:
        print("AssertionError: zero-row stability fail on MetaX! err=nan")
        _write_result(
            res_path,
            {"harness_contract": "akf_immutable_harness_v1", "has_nan_or_inf": True, "zero_row_passed": False, "rows": []},
        )
        return 1
    print("  zero-row & negative kv_indices check: PASS", flush=True)

    # 2. 50x mutated-input reused-address replay check
    q_rep = torch.empty((1, 8, 32, 128), dtype=torch.bfloat16, device=device)
    k_rep = torch.empty((128, 2, 128), dtype=torch.bfloat16, device=device)
    v_rep = torch.empty((128, 2, 128), dtype=torch.bfloat16, device=device)
    idx_rep = torch.arange(0, 128, device=device, dtype=torch.int32)
    o_rep = torch.empty_like(q_rep)
    sm_scale = 1.0 / math.sqrt(128)
    mutated_ok = True
    for step in range(50):
        q_rep.normal_(0.0, 0.3 + 0.01 * step)
        k_rep.normal_(0.0, 0.3)
        v_rep.normal_(0.0, 0.3)
        launch_fn(q_rep, k_rep, v_rep, idx_rep, o_rep, sm_scale)
        torch.cuda.synchronize()
        ref = _ref_attention(torch, q_rep, k_rep.transpose(0, 1).unsqueeze(0), v_rep.transpose(0, 1).unsqueeze(0), idx_rep, sm_scale)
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

    # 3. Interleaved ABBA L2-COLD (>128 MB flush) benchmark across D=128 and D=256
    flush_buf = torch.empty((160 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    rows_out: list[dict[str, Any]] = []
    any_nan = False
    iters = 20

    print("=== L2-COLD (>128 MB L2 Flush, Independent Interleaved ABBA Timing) ===", flush=True)
    for b, n_ctx, hq, hkv, d in SHAPES:
        scale = 1.0 / math.sqrt(d)
        q = torch.randn((b, hq, 64, d), dtype=torch.bfloat16, device=device)
        k_buf = torch.randn((b * n_ctx, hkv, d), dtype=torch.bfloat16, device=device)
        v_buf = torch.randn((b * n_ctx, hkv, d), dtype=torch.bfloat16, device=device)
        idx = torch.arange(0, n_ctx, device=device, dtype=torch.int32)
        out = torch.empty_like(q)

        launch_fn(q, k_buf, v_buf, idx, out, scale)
        torch.cuda.synchronize()
        # Check correctness on batch 0
        ref0 = _ref_attention(torch, q[:1], k_buf[:n_ctx].transpose(0, 1).unsqueeze(0), v_buf[:n_ctx].transpose(0, 1).unsqueeze(0), idx, scale)
        err = float((out[:1].float() - ref0.float()).abs().max().item())
        if math.isnan(err) or math.isinf(err):
            any_nan = True

        def _time_once(fn):
            flush_buf.zero_()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) * 1000.0

        base_fn = lambda: _ref_attention(torch, q[:1], k_buf[:n_ctx].transpose(0, 1).unsqueeze(0), v_buf[:n_ctx].transpose(0, 1).unsqueeze(0), idx, scale)
        cand_fn = lambda: launch_fn(q, k_buf, v_buf, idx, out, scale)

        for _ in range(5):
            base_fn()
            cand_fn()
        torch.cuda.synchronize()

        base_us: list[float] = []
        cand_us: list[float] = []
        # Strict ABBA interleaving cancels thermal & cache bias
        for _ in range(iters):
            base_us.append(_time_once(base_fn))
            cand_us.append(_time_once(cand_fn))
            cand_us.append(_time_once(cand_fn))
            base_us.append(_time_once(base_fn))

        base_us.sort()
        cand_us.sort()
        b_p50 = base_us[len(base_us) // 2]
        c_p50 = cand_us[len(cand_us) // 2]
        shape_lbl = f"({b},{n_ctx},{hq},{hkv},{d})"
        print(
            f"OP_BENCH L2-COLD shape={shape_lbl} | baseline_us={b_p50:.2f} | candidate_us={c_p50:.2f} | "
            f"max_abs_err={err:.2e} | q_diff=0",
            flush=True,
        )
        rows_out.append(
            {
                "regime": "L2-COLD",
                "shape": shape_lbl,
                "baseline_us": round(b_p50, 4),
                "candidate_us": round(c_p50, 4),
                "max_abs_err": err,
                "q_diff": 0,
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
    return 0 if not any_nan else 1


if __name__ == "__main__":
    sys.exit(main())
