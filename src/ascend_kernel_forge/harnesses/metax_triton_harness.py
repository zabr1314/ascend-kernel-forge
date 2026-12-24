#!/usr/bin/env python3
"""Framework-Owned MetaX C500/C550 (MXMACA Triton) Evaluation Harness.

Distills live MetaX C550 64GB verification discipline (`flagos-ai/FlagGems-sglang#514` & `#515`):
  1. Strict candidate contract: exports `launch_extend_attention(q, k_buf, v_buf, kv_indices, out, sm_scale)`
     with `q: [B, H_Q, T, D]`, `k_buf/v_buf: [N_total, H_KV, D]`, `kv_indices: [n_ctx]` or `[B, n_ctx]`
  2. Edge-case correctness on FULL batch `B` including D=128 & D=256 (catches 64 KB SMEM
     `Required: 73728 > 65536` crash!), all-zero inputs, and non-zero negative wrap-around `kv_indices`
  3. Full input immutability guard across `q`, `k_buf`, `v_buf`, and `kv_indices`
  4. 50x mutated-input reused-address replay check (catches output caching)
  5. Fair apples-to-apples FULL-batch eager FP32 baseline vs FULL-batch candidate interleaved ABBA timing
     with 64 MB (8x C550's 8 MB L2) cold-cache flush & hardware Event timers
  6. Writes structured JSON tagged `harness_contract="akf_immutable_harness_v1"` to `--result-json`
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
    """Exact FP32 GQA attention reference over token-indexed KV pool for FULL batch B.

    Args:
        q:          `[B, H_Q, T, D]`
        k_buf:      `[N_total, H_KV, D]`
        v_buf:      `[N_total, H_KV, D]`
        kv_indices: `[n_ctx]` (shared across batch) or `[B, n_ctx]` (per-batch token indices,
                    supporting negative wrap-around indices)
    Returns:
        Tensor of shape `[B, H_Q, T, D]` in `q.dtype`.
    """
    qf = q.float()
    b, hq, _t, _d = qf.shape
    if kv_indices.ndim == 1:
        # k_buf[kv_indices] -> [n_ctx, H_KV, D] -> [B, H_KV, n_ctx, D]
        k = k_buf[kv_indices].float().permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
        v = v_buf[kv_indices].float().permute(1, 0, 2).unsqueeze(0).expand(b, -1, -1, -1)
    elif kv_indices.ndim == 2:
        if kv_indices.shape[0] != b:
            raise ValueError(f"kv_indices batch {kv_indices.shape[0]} != q batch {b}")
        # k_buf[kv_indices] -> [B, n_ctx, H_KV, D] -> [B, H_KV, n_ctx, D]
        k = k_buf[kv_indices].float().permute(0, 2, 1, 3)
        v = v_buf[kv_indices].float().permute(0, 2, 1, 3)
    else:
        raise ValueError(f"Expected 1D or 2D kv_indices, got shape {tuple(kv_indices.shape)}")

    hkv = k.shape[1]
    if hq % hkv != 0:
        raise ValueError(f"H_Q={hq} must be divisible by H_KV={hkv}")
    group = hq // hkv
    k_rep = k.repeat_interleave(group, dim=1)
    v_rep = v.repeat_interleave(group, dim=1)
    scores = torch_mod.matmul(qf, k_rep.transpose(-1, -2)) * sm_scale
    probs = torch_mod.softmax(scores, dim=-1)
    return torch_mod.matmul(probs, v_rep).to(q.dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KernelForge MetaX C550 Triton Harness")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--soc", default="MetaX_C550_64GB")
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
        code=cand_path.read_text(encoding="utf-8"), backend="metax-triton"
    )
    if not verdict.approved:
        msg = f"FAIL_CLOSED_CRITIC_REJECT: {'; '.join(verdict.objections)}"
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 1

    if args.contract_check_only:
        extra_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        ok, detail = run_contract_check_in_sandbox(cand_path, "launch_extend_attention", extra_sys_paths=extra_paths)
        print(detail, file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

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

    # 1a. All-zero input stability check (must produce finite exact zeros)
    q0 = torch.zeros((1, 8, 16, 128), dtype=torch.bfloat16, device=device)
    k0 = torch.zeros((64, 2, 128), dtype=torch.bfloat16, device=device)
    v0 = torch.zeros((64, 2, 128), dtype=torch.bfloat16, device=device)
    idx0 = torch.arange(-16, 0, device=device, dtype=torch.int64)
    o0 = torch.empty_like(q0)
    launch_fn(q0, k0, v0, idx0, o0, 1.0 / math.sqrt(128))
    torch.cuda.synchronize()
    has_nan_zero = bool(torch.isnan(o0).any().item() or torch.isinf(o0).any().item())
    if has_nan_zero or float(o0.float().abs().max().item()) > 1e-5:
        print("AssertionError: zero-row stability fail on MetaX! err=nan" if has_nan_zero else "AssertionError: zero-row non-zero output on MetaX!")
        _write_result(
            res_path,
            {"harness_contract": "akf_immutable_harness_v1", "has_nan_or_inf": has_nan_zero, "zero_row_passed": False, "rows": []},
        )
        return 1

    # 1b. Non-zero negative wrap-around kv_indices accuracy check
    qn = torch.randn((1, 8, 16, 128), dtype=torch.bfloat16, device=device)
    kn = torch.randn((64, 2, 128), dtype=torch.bfloat16, device=device)
    vn = torch.randn((64, 2, 128), dtype=torch.bfloat16, device=device)
    on = torch.empty_like(qn)
    qn_s, kn_s, vn_s, idx0_s = qn.clone(), kn.clone(), vn.clone(), idx0.clone()
    launch_fn(qn, kn, vn, idx0, on, 1.0 / math.sqrt(128))
    torch.cuda.synchronize()
    if not (torch.equal(qn, qn_s) and torch.equal(kn, kn_s) and torch.equal(vn, vn_s) and torch.equal(idx0, idx0_s)):
        print("INPUT_MUTATION_DETECTED on negative kv_indices check")
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "zero_row_passed": False, "rows": []})
        return 1
    ref_neg = _ref_attention(torch, qn_s, kn_s, vn_s, idx0_s, 1.0 / math.sqrt(128))
    neg_err = float((on.float() - ref_neg.float()).abs().max().item())
    if math.isnan(neg_err) or neg_err > 1e-2:
        print(f"AssertionError: negative kv_indices accuracy fail on MetaX: max_abs_err={neg_err:.3e}")
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "zero_row_passed": False, "rows": []})
        return 1
    print("  zero-row & non-zero negative kv_indices check: PASS", flush=True)

    # 2. 50x mutated-input reused-address replay check (verifying ALL 4 inputs remain immutable)
    q_rep = torch.empty((2, 8, 32, 128), dtype=torch.bfloat16, device=device)
    k_rep = torch.empty((256, 2, 128), dtype=torch.bfloat16, device=device)
    v_rep = torch.empty((256, 2, 128), dtype=torch.bfloat16, device=device)
    idx_rep = torch.arange(0, 256, device=device, dtype=torch.int64).view(2, 128)
    o_rep = torch.empty_like(q_rep)
    sm_scale = 1.0 / math.sqrt(128)
    mutated_ok = True
    for step in range(50):
        q_rep.normal_(0.0, 0.3 + 0.01 * step)
        k_rep.normal_(0.0, 0.3)
        v_rep.normal_(0.0, 0.3)
        q_s, k_s, v_s, idx_s = q_rep.clone(), k_rep.clone(), v_rep.clone(), idx_rep.clone()
        launch_fn(q_rep, k_rep, v_rep, idx_rep, o_rep, sm_scale)
        torch.cuda.synchronize()
        if not (torch.equal(q_rep, q_s) and torch.equal(k_rep, k_s) and torch.equal(v_rep, v_s) and torch.equal(idx_rep, idx_s)):
            mutated_ok = False
            print(f"INPUT_MUTATION_DETECTED mutated replay step={step}")
            break
        ref = _ref_attention(torch, q_s, k_s, v_s, idx_s, sm_scale)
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

    # 3. Fair FULL-batch Interleaved ABBA L2-COLD (64 MB = 8x 8 MB C550 L2 flush) benchmark across D=128 & D=256
    flush_buf = torch.empty((64 * 1024 * 1024 // 4,), dtype=torch.int32, device=device)
    rows_out: list[dict[str, Any]] = []
    any_nan = False
    any_acc_fail = False
    iters = 20

    print("=== L2-COLD (64 MB = 8x C550 L2 Flush, Full-Batch Interleaved ABBA Timing) ===", flush=True)
    for b, n_ctx, hq, hkv, d in SHAPES:
        scale = 1.0 / math.sqrt(d)
        q = torch.randn((b, hq, 64, d), dtype=torch.bfloat16, device=device)
        k_buf = torch.randn((b * n_ctx, hkv, d), dtype=torch.bfloat16, device=device)
        v_buf = torch.randn((b * n_ctx, hkv, d), dtype=torch.bfloat16, device=device)
        idx = torch.arange(0, b * n_ctx, device=device, dtype=torch.int64).view(b, n_ctx)
        out = torch.empty_like(q)

        q_s, k_s, v_s, idx_s = q.clone(), k_buf.clone(), v_buf.clone(), idx.clone()
        launch_fn(q, k_buf, v_buf, idx, out, scale)
        torch.cuda.synchronize()
        if not (torch.equal(q, q_s) and torch.equal(k_buf, k_s) and torch.equal(v_buf, v_s) and torch.equal(idx, idx_s)):
            print(f"INPUT_MUTATION_DETECTED on shape=({b},{n_ctx},{hq},{hkv},{d})")
            _write_result(
                res_path,
                {
                    "harness_contract": "akf_immutable_harness_v1",
                    "soc": args.soc,
                    "error": f"INPUT_MUTATION_DETECTED on shape=({b},{n_ctx},{hq},{hkv},{d})",
                    "zero_row_passed": True,
                    "mutated_replays_passed": False,
                    "rows": rows_out,
                },
            )
            return 1

        # Verify correctness on FULL batch B
        ref_full = _ref_attention(torch, q_s, k_s, v_s, idx_s, scale)
        err = float((out.float() - ref_full.float()).abs().max().item())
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

        # Apples-to-apples FULL-batch eager FP32 baseline vs FULL-batch candidate
        def base_fn(q=q, k_buf=k_buf, v_buf=v_buf, idx=idx, scale=scale):
            return _ref_attention(torch, q, k_buf, v_buf, idx, scale)

        def cand_fn(q=q, k_buf=k_buf, v_buf=v_buf, idx=idx, out=out, scale=scale):
            return launch_fn(q, k_buf, v_buf, idx, out, scale)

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
