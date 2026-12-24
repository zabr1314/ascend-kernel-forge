#!/usr/bin/env python3
"""Fail-Closed Subprocess-Isolated Multi-Seed ML Training Harness (Live Executable!).

Executes candidate `optimizer_step` inside an isolated `-I` worker subprocess
(`start_new_session=True`, scrubbed env, empty `cwd`, `os.killpg` cleanup) while
the Parent Referee privately holds `w_star`, eigenvalues, RNG seeds, tuned baseline,
exact Student-t statistics, and `--result-json` output.

Enforces:
  1. Unified Fail-Closed Red-Team Critic + AST zero-`eigh`/`svd`/`pinv` gate (with constant folding)
  2. Parent/Worker oracle isolation: candidate NEVER sees `w_star`, loss math, or `--result-json`
  3. Multi-seed evaluation across `n` independent seeds (default n=8)
  4. Exact pure-Python Student-t one-sided survival probability (`< 1e-10` error vs scipy)
  5. Separate-process deterministic replay check on seed 0
  6. Parent-emitted structured JSON tagged `referee_isolation="subprocess_pgid_fail_closed_v1"`
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import pathlib
import sys
import time
from typing import Any

# Allow running both as module (`ascend_kernel_forge.harnesses.ml_training_harness`) and standalone script
_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ascend_kernel_forge.critic import RuleBasedRedTeamCritic  # noqa: E402
from ascend_kernel_forge.sandbox import (  # noqa: E402
    generate_referee_secret,
    run_ml_candidate_in_oracle_sandbox,
    sign_referee_payload,
)

_FORBIDDEN_SPECTRAL = {"eigh", "svd", "svdvals", "eig", "pinv"}


def _ast_has_forbidden_eigh_svd(code: str) -> list[str]:
    """Check forbidden spectral ops including `ImportFrom` aliases and constant-folded `getattr`."""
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
    # Also delegate to unified Fail-Closed Red-Team Critic (covers constant-folded getattr / vars / aliases)
    verdict = RuleBasedRedTeamCritic().review(code=code, backend="pytorch-train", forbid_eigh_svd=True)
    if not verdict.approved and not bad:
        bad.extend(verdict.objections)
    return bad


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
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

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
    """Deterministic ill-conditioned trunk + output-head task (executed for baseline in parent)."""
    rng = np.random.default_rng(seed)
    d_trunk = 64
    d_head = 32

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


_BASELINE_CANDIDATE_CODE = """
import numpy as np

def optimizer_step(params, grads, state, lr, step_idx):
    beta = 0.85
    for k, g in grads.items():
        m = state.get(k)
        if m is None:
            m = np.zeros_like(g)
        m = beta * m + (1.0 - beta) * g
        state[k] = m
        params[k] = params[k] - lr * m
"""


def _write_signed_result(path: pathlib.Path | None, payload: dict[str, Any], secret_key: bytes) -> None:
    if path is None:
        return
    signed = dict(payload)
    signed["referee_hmac_sha256"] = sign_referee_payload(signed, secret_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signed, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KernelForge Subprocess-Isolated Multi-Seed ML Harness")
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--soc", default="CPU_OR_GPU")
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--hmac-key-file", default=None)
    parser.add_argument("--forbid-eigh-svd", action="store_true", default=True)
    args = parser.parse_args(argv)

    cand_path = pathlib.Path(args.candidate).resolve()
    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None
    if args.hmac_key_file:
        key_path = pathlib.Path(args.hmac_key_file).resolve()
        try:
            secret_key = bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
        finally:
            # Unlink key file BEFORE spawning any untrusted `-I` worker subprocess!
            try:
                key_path.unlink()
            except OSError:
                pass
    else:
        secret_key = generate_referee_secret()
    code = cand_path.read_text(encoding="utf-8")

    # 1. Fail-Closed pre-execution Critic + AST zero-eigh/svd/pinv gate
    verdict = RuleBasedRedTeamCritic().review(
        code=code, backend="pytorch-train", forbid_eigh_svd=args.forbid_eigh_svd
    )
    if not verdict.approved:
        msg = f"FORBIDDEN_EIGH_SVD / CRITIC_REJECT: {'; '.join(verdict.objections)}"
        print(msg, file=sys.stderr)
        _write_signed_result(
            res_path,
            {
                "harness_contract": "akf_immutable_harness_v1",
                "referee_isolation": "subprocess_pgid_fail_closed_v1",
                "metric_type": "ml_training_multi_seed",
                "zero_eigh_svd_passed": False,
                "error": msg,
            },
            secret_key,
        )
        return 1

    seed_list = list(range(100, 100 + args.seeds))

    # 2. Run baseline through the EXACT same oracle subprocess pipe for apples-to-apples wallclock parity!
    import tempfile

    with tempfile.TemporaryDirectory(prefix="akf_mlbase_") as tmpbase:
        base_file = pathlib.Path(tmpbase) / "baseline_sgd.py"
        base_file.write_text(_BASELINE_CANDIDATE_CODE, encoding="utf-8")
        base_losses, base_ms_total, base_err = run_ml_candidate_in_oracle_sandbox(
            base_file, seeds=seed_list, steps=args.steps, timeout_sec=args.timeout
        )
        if base_err is not None:
            print(f"BASELINE_SANDBOX_ERROR: {base_err}", file=sys.stderr)
            return 2

    # 3. Run untrusted candidate inside a fresh isolated `-I` worker subprocess (Parent holds secret w_star!)
    cand_losses, cand_ms_total, cand_err = run_ml_candidate_in_oracle_sandbox(
        cand_path, seeds=seed_list, steps=args.steps, timeout_sec=args.timeout
    )
    if cand_err is not None:
        print(cand_err, file=sys.stderr)
        _write_signed_result(
            res_path,
            {
                "harness_contract": "akf_immutable_harness_v1",
                "referee_isolation": "subprocess_pgid_fail_closed_v1",
                "metric_type": "ml_training_multi_seed",
                "has_nan_or_inf": "DIVERGED" in cand_err,
                "zero_eigh_svd_passed": True,
                "error": cand_err,
            },
            secret_key,
        )
        return 1

    # 4. Separate-process deterministic replay check on seed 100
    recheck_losses, _, recheck_err = run_ml_candidate_in_oracle_sandbox(
        cand_path, seeds=[100], steps=args.steps, timeout_sec=args.timeout
    )
    deterministic_ok = (
        recheck_err is None and len(recheck_losses) == 1 and abs(recheck_losses[0] - cand_losses[0]) < 1e-12
    )

    diffs = [b - c for b, c in zip(base_losses, cand_losses)]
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
        f"wallclock_ratio={overhead_ratio:.3f}x | deterministic={deterministic_ok} | "
        f"isolation=subprocess_pgid_fail_closed_v1",
        flush=True,
    )

    payload = {
        "harness_contract": "akf_immutable_harness_v1",
        "referee_isolation": "subprocess_pgid_fail_closed_v1",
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
    _write_signed_result(res_path, payload, secret_key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
