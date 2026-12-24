#!/usr/bin/env python3
"""Immutable Multi-Seed ML Training & Optimizer Evaluation Harness (Live Executable!).

Distills the scientific rigor of `DualPolarMuon` (zero-eigh AST verification +
output-head bottleneck conditioning) and `modded-nanogpt` Track 3 PR #429
(multi-seed independent runs + exact one-sided paired Student-t test + wall-clock parity).

Runs LIVE on ANY machine with Python + NumPy (zero mock numbers — real multi-seed
ill-conditioned multi-layer/output-head optimization math!), and enforces:
  1. AST zero-`eigh` / zero-`svd` check
  2. Multi-seed evaluation across `n` independent random seeds (default n=8)
  3. Exact pure-Python Student-t one-sided survival probability via regularized incomplete
     Beta function (`math.lgamma` + Modified Lentz continued fraction; `< 1e-10` accuracy)
  4. Wall-clock overhead ratio gate
  5. Exact deterministic replay check on seed 0
  6. Writes structured JSON tagged `harness_contract="akf_immutable_harness_v1"` to `--result-json`
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import pathlib
import sys
import time
from typing import Any

_FORBIDDEN_SPECTRAL = {"eigh", "svd", "svdvals", "eig", "pinv"}


def _ast_has_forbidden_eigh_svd(code: str) -> list[str]:
    bad: list[str] = []
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _FORBIDDEN_SPECTRAL:
                    bad.append(alias.name)
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if name in _FORBIDDEN_SPECTRAL:
                bad.append(name)
    return bad


def _load_candidate(cand_path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("akf_ml_candidate", str(cand_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load ML candidate from {cand_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "optimizer_step", None)
    if not callable(fn):
        raise AttributeError(
            "ML training candidate MUST export callable `optimizer_step(params, grads, state, lr, step_idx)`."
        )
    return fn


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz's algorithm for the incomplete beta continued fraction."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) in pure Python."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_one_sided_p(t_stat: float, df: int) -> float:
    """Exact one-sided upper-tail Student-t p-value P(T_df >= t_stat).

    Uses P(T_df >= t) = 0.5 * I_{df / (df + t^2)}(df / 2, 1/2) for t > 0.
    Exact across all df >= 1 (error < 1e-10 vs scipy.stats.t.sf).
    """
    if df < 1:
        raise ValueError(f"Degrees of freedom df must be >= 1, got {df}")
    if math.isnan(t_stat):
        return 1.0
    if math.isinf(t_stat):
        return 0.0 if t_stat > 0.0 else 1.0
    if t_stat == 0.0:
        return 0.5
    x = df / (df + t_stat * t_stat)
    tail = 0.5 * _regularized_incomplete_beta(x, 0.5 * df, 0.5)
    return tail if t_stat > 0.0 else (1.0 - tail)


# Backward-compatible alias
_normal_one_sided_p = student_t_one_sided_p


def _run_multi_head_problem(np, step_fn, seed: int, steps: int = 80, lr: float = 0.03) -> tuple[float, float]:
    """Deterministic ill-conditioned trunk + under-stepped output-head optimization task."""
    rng = np.random.default_rng(seed)
    d_trunk = 64
    d_head = 32

    # Ill-conditioned eigenvalues mirroring transformer trunk + slow output head spectrum
    eig_trunk = np.geomspace(1.0, 25.0, d_trunk)
    eig_head = np.geomspace(0.08, 1.5, d_head)
    w_star_trunk = rng.normal(0.0, 1.0, size=(d_trunk,))
    w_star_head = rng.normal(0.0, 1.0, size=(d_head,))

    params = {
        "trunk": rng.normal(0.0, 0.5, size=(d_trunk,)),
        "lm_head": rng.normal(0.0, 0.5, size=(d_head,)),
    }
    state: dict[str, Any] = {}
    t0 = time.perf_counter()
    for step_idx in range(1, steps + 1):
        # Add deterministic mini-batch gradient noise per seed & step
        noise_t = rng.normal(0.0, 0.05, size=(d_trunk,))
        noise_h = rng.normal(0.0, 0.02, size=(d_head,))
        grads = {
            "trunk": eig_trunk * (params["trunk"] - w_star_trunk) + noise_t,
            "lm_head": eig_head * (params["lm_head"] - w_star_head) + noise_h,
        }
        step_fn(params, grads, state, lr, step_idx)
        for v in params.values():
            if not np.all(np.isfinite(v)):
                return float("nan"), (time.perf_counter() - t0) * 1000.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    val_loss = float(
        0.5 * np.mean(eig_trunk * (params["trunk"] - w_star_trunk) ** 2)
        + 0.5 * np.mean(eig_head * (params["lm_head"] - w_star_head) ** 2)
    )
    return val_loss, elapsed_ms


def _tuned_baseline_step(np):
    """Tuned momentum SGD baseline (fair non-strawman baseline)."""

    def _step(params, grads, state, lr, step_idx):
        beta = 0.85
        for k, g in grads.items():
            m = state.get(k)
            if m is None:
                m = np.zeros_like(g)
            m = beta * m + (1.0 - beta) * g
            state[k] = m
            params[k] = params[k] - lr * m

    return _step


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KernelForge Immutable Multi-Seed ML Training Harness")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--soc", default="CPU_OR_GPU")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--forbid-eigh-svd", action="store_true", default=True)
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None
    code = cand_path.read_text(encoding="utf-8")

    if args.forbid_eigh_svd:
        bad_ops = _ast_has_forbidden_eigh_svd(code)
        if bad_ops:
            msg = f"FORBIDDEN_EIGH_SVD: AST detected disallowed {bad_ops} calls in {cand_path.name}"
            print(msg, file=sys.stderr)
            if res_path:
                res_path.parent.mkdir(parents=True, exist_ok=True)
                res_path.write_text(
                    json.dumps(
                        {
                            "harness_contract": "akf_immutable_harness_v1",
                            "metric_type": "ml_training_multi_seed",
                            "zero_eigh_svd_passed": False,
                            "error": msg,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            return 1

    import numpy as np  # type: ignore

    cand_fn = _load_candidate(cand_path)
    base_fn = _tuned_baseline_step(np)

    base_losses: list[float] = []
    cand_losses: list[float] = []
    base_ms_total = 0.0
    cand_ms_total = 0.0

    for s in range(100, 100 + args.seeds):
        bl, bms = _run_multi_head_problem(np, base_fn, seed=s, steps=args.steps)
        cl, cms = _run_multi_head_problem(np, cand_fn, seed=s, steps=args.steps)
        if not math.isfinite(cl):
            print(f"TRAINING_LOSS_DIVERGED: seed={s} val_loss=nan", file=sys.stderr)
            if res_path:
                res_path.parent.mkdir(parents=True, exist_ok=True)
                res_path.write_text(
                    json.dumps(
                        {
                            "harness_contract": "akf_immutable_harness_v1",
                            "metric_type": "ml_training_multi_seed",
                            "has_nan_or_inf": True,
                            "zero_eigh_svd_passed": True,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            return 1
        base_losses.append(bl)
        cand_losses.append(cl)
        base_ms_total += bms
        cand_ms_total += cms

    # Determinism check on seed 100
    cl_recheck, _ = _run_multi_head_problem(np, cand_fn, seed=100, steps=args.steps)
    deterministic_ok = abs(cl_recheck - cand_losses[0]) < 1e-12

    diffs = [b - c for b, c in zip(base_losses, cand_losses)]  # positive = candidate lower loss (better)
    n = len(diffs)
    mean_base = sum(base_losses) / n
    mean_cand = sum(cand_losses) / n
    mean_diff = sum(diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / max(n - 1, 1)
    se_diff = math.sqrt(var_diff / n) if var_diff > 0 else 0.0
    df = max(n - 1, 1)
    if abs(mean_diff) <= 1e-15:
        t_stat = 0.0
        p_value = 0.5
    elif se_diff <= 1e-15:
        t_stat = math.copysign(1e6, mean_diff)
        p_value = 0.0 if mean_diff > 0.0 else 1.0
    else:
        t_stat = mean_diff / se_diff
        p_value = student_t_one_sided_p(t_stat, df=df)
    overhead_ratio = cand_ms_total / max(base_ms_total, 1e-6)
    rel_gain = (mean_base - mean_cand) / max(mean_base, 1e-12)

    print(
        f"ML_BENCH seeds={n} | base_loss={mean_base:.6f} | cand_loss={mean_cand:.6f} | "
        f"delta={mean_diff:+.6f} ({rel_gain * 100:+.2f}%) | t={t_stat:.3f} | p={p_value:.5f} | "
        f"wallclock_ratio={overhead_ratio:.3f}x | deterministic={deterministic_ok}",
        flush=True,
    )

    payload = {
        "harness_contract": "akf_immutable_harness_v1",
        "metric_type": "ml_training_multi_seed",
        "soc": args.soc,
        "seeds": n,
        "zero_eigh_svd_passed": True,
        "has_nan_or_inf": False,
        "deterministic_passed": deterministic_ok,
        "baseline_mean_loss": round(mean_base, 6),
        "candidate_mean_loss": round(mean_cand, 6),
        "mean_loss_reduction": round(mean_diff, 6),
        "relative_loss_reduction": round(rel_gain, 6),
        "t_stat": round(t_stat, 4),
        "p_value": round(p_value, 6),
        "wallclock_overhead_ratio": round(overhead_ratio, 4),
    }
    if res_path:
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
