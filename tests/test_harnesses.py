"""Direct CPU regression tests for KernelForge immutable harnesses (P0 audit fixes).

Verifies:
  1. `metax_triton_harness._ref_attention`: handles 1D (incl. negative wrap-around) AND 2D
     `kv_indices` over `[N_total, H_KV, D]` without IndexError, checks FULL batch `B`, and
     times full-batch baseline vs full-batch candidate (no `q[:1]` mismatch).
  2. `triton_swiglu_quant_harness`: enforces strict ABBA interleaved timing (`A-B-B-A`)
     and uses `torch.npu.Event(enable_timing=True)` device timing.
  3. `ml_training_harness.student_t_one_sided_p`: exact Student-t CDF across `df = 1..30`
     (error < 1e-6 vs closed forms & direct Simpson PDF quadrature; specifically verifies
     `df=7, t=3.0 -> 0.0099718` instead of the old anti-conservative `0.0051`).
  4. `amd_rocm` plugin (`gfx942`): experimental status, Wave64 `num_warps<=16` + 64KB LDS
     static gates, closed-loop self-repair, and immutable harness `--contract-check-only`.
"""
from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import subprocess
import sys

import numpy as np

from ascend_kernel_forge import (
    BUILTIN_OPERATOR_SPECS,
    EvolutionConfig,
    EvolutionEngine,
    LocalMockNPURunner,
    OfflineScriptedLLMClient,
    build_offline_demo_responses,
    get_harness_path,
    get_plugin,
    load_kb,
)


def _import_harness(name: str):
    path = pathlib.Path(__file__).resolve().parents[1] / "src" / "ascend_kernel_forge" / "harnesses" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"test_mod_{name}", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


class _MiniTensor:
    """Minimal NumPy-backed PyTorch tensor shim to execute `_ref_attention` live on CPU."""

    def __init__(self, arr: np.ndarray):
        self._a = np.asarray(arr)

    @property
    def shape(self):
        return self._a.shape

    @property
    def ndim(self):
        return self._a.ndim

    @property
    def dtype(self):
        return self._a.dtype

    def float(self):
        return _MiniTensor(self._a.astype(np.float64))

    def to(self, dtype):
        return _MiniTensor(self._a.astype(dtype))

    def permute(self, *dims):
        return _MiniTensor(np.transpose(self._a, dims))

    def unsqueeze(self, dim):
        return _MiniTensor(np.expand_dims(self._a, axis=dim))

    def expand(self, *sizes):
        target = tuple(s if s != -1 else orig for s, orig in zip(sizes, self._a.shape))
        return _MiniTensor(np.broadcast_to(self._a, target).copy())

    def repeat_interleave(self, repeats: int, dim: int):
        return _MiniTensor(np.repeat(self._a, repeats, axis=dim))

    def transpose(self, d0: int, d1: int):
        return _MiniTensor(np.swapaxes(self._a, d0, d1))

    def __getitem__(self, idx):
        raw_idx = idx._a if isinstance(idx, _MiniTensor) else idx
        return _MiniTensor(self._a[raw_idx])

    def __mul__(self, other):
        return _MiniTensor(self._a * (other._a if isinstance(other, _MiniTensor) else other))


class _MiniTorch:
    @staticmethod
    def matmul(a: _MiniTensor, b: _MiniTensor) -> _MiniTensor:
        return _MiniTensor(np.matmul(a._a, b._a))

    @staticmethod
    def softmax(x: _MiniTensor, dim: int = -1) -> _MiniTensor:
        m = np.max(x._a, axis=dim, keepdims=True)
        e = np.exp(x._a - m)
        return _MiniTensor(e / np.sum(e, axis=dim, keepdims=True))


def test_metax_harness_ref_attention_full_batch_and_1d_2d_kv_indices():
    mod, path = _import_harness("metax_triton_harness")
    rng = np.random.default_rng(123)

    # Case 1: 1D negative wrap-around kv_indices on B=2, H_Q=8, H_KV=2, T=16, D=128
    q1 = rng.standard_normal((2, 8, 16, 128)).astype(np.float64) * 0.25
    k1 = rng.standard_normal((64, 2, 128)).astype(np.float64) * 0.25
    v1 = rng.standard_normal((64, 2, 128)).astype(np.float64) * 0.25
    idx1 = np.arange(-16, 0, dtype=np.int64)
    scale1 = 1.0 / math.sqrt(128)
    out1 = mod._ref_attention(_MiniTorch, _MiniTensor(q1), _MiniTensor(k1), _MiniTensor(v1), _MiniTensor(idx1), scale1)._a
    assert out1.shape == (2, 8, 16, 128)
    assert np.isfinite(out1).all()

    # Case 2: 2D per-batch kv_indices on FULL batch B=4, H_Q=16, H_KV=4, T=12, n_ctx=32, D=256
    q2 = rng.standard_normal((4, 16, 12, 256)).astype(np.float64) * 0.25
    k2 = rng.standard_normal((4 * 32, 4, 256)).astype(np.float64) * 0.25
    v2 = rng.standard_normal((4 * 32, 4, 256)).astype(np.float64) * 0.25
    idx2 = np.arange(0, 4 * 32, dtype=np.int64).reshape(4, 32)
    scale2 = 1.0 / math.sqrt(256)
    out2 = mod._ref_attention(_MiniTorch, _MiniTensor(q2), _MiniTensor(k2), _MiniTensor(v2), _MiniTensor(idx2), scale2)._a
    assert out2.shape == (4, 16, 12, 256)

    # Independent nested-loop ground-truth check on batch=3, head=13 (KV head 3)
    b_i, hq_i, hkv_i = 3, 13, 3
    k_sel = k2[idx2[b_i], hkv_i, :]  # (32, 256)
    v_sel = v2[idx2[b_i], hkv_i, :]  # (32, 256)
    sc = (q2[b_i, hq_i] @ k_sel.T) * scale2
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc) / np.exp(sc).sum(axis=-1, keepdims=True)
    expected = pr @ v_sel
    assert float(np.max(np.abs(out2[b_i, hq_i] - expected))) < 1e-5

    # Source contract check: no `q[:1]` baseline mismatch & no broken `.transpose(0, 1).unsqueeze(0)`
    src = path.read_text(encoding="utf-8")
    assert "q[:1]" not in src
    assert ".transpose(0, 1).unsqueeze(0)" not in src


def test_ascend_triton_harness_interleaved_abba_and_npu_event():
    mod, path = _import_harness("triton_swiglu_quant_harness")
    # Simulate linear thermal drift (+1 us per call): sequential AAAA BBBB would bias B by +40 us,
    # whereas symmetric ABBA cancels linear drift identically!
    call_idx = {"n": 0}

    def _drifting_timer(fn):
        call_idx["n"] += 1
        fn()
        return 100.0 + 1.0 * call_idx["n"]

    base_t, cand_t, trace = mod.run_interleaved_abba_us(
        _drifting_timer,
        lambda _slot: None,
        lambda _slot: None,
        pairs=10,
        slots=4,
    )
    assert len(base_t) == 20 and len(cand_t) == 20
    assert trace == ["A", "B", "B", "A"] * 10
    assert abs((sum(base_t) / len(base_t)) - (sum(cand_t) / len(cand_t))) < 1e-9

    # Verify `_time_npu_event_us` uses `torch.npu.Event(enable_timing=True)` + `synchronize()`
    events_called = {"recorded": 0, "synced": 0}

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            assert enable_timing is True

        def record(self):
            events_called["recorded"] += 1

        def elapsed_time(self, _other) -> float:
            return 0.0125  # 12.5 us

    class _FakeNPU:
        Event = _FakeEvent

        @staticmethod
        def synchronize():
            events_called["synced"] += 1

    class _FakeTorchNPU:
        npu = _FakeNPU

    us = mod._time_npu_event_us(_FakeTorchNPU, lambda: None)
    assert abs(us - 12.5) < 1e-9
    assert events_called["recorded"] == 2 and events_called["synced"] == 1
    # Verify `_compute_cold_ring_slots` guarantees >= 320 MB (> 192 MB 910B4 L2) on ALL SHAPES!
    for m, k in mod.SHAPES:
        slots = mod._compute_cold_ring_slots(m, k)
        assert slots * (m * 2 * k * 2) >= 320 * 1024 * 1024

    # Verify signed int8 abs(-128) bug is gone
    src = path.read_text(encoding="utf-8")
    assert "run_interleaved_abba_us" in src
    assert "out_zero.any()" in src and "out_zero.abs().max()" not in src


def _simpson_student_t_upper_tail(t_val: float, df: int) -> float:
    """Independent high-precision Simpson quadrature of exact Student-t PDF for verification."""
    log_c = math.lgamma(0.5 * (df + 1)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    c = math.exp(log_c)

    def pdf(u: float) -> float:
        return c * (1.0 + (u * u) / df) ** (-0.5 * (df + 1))

    # Integrate [0, t_val] with 4000 Simpson panels -> P(T >= t) = 0.5 - integral(0..t)
    n = 4000
    h = t_val / n
    s = pdf(0.0) + pdf(t_val)
    for i in range(1, n):
        s += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    return 0.5 - (h / 3.0) * s


def test_ml_training_harness_exact_student_t_cdf_df_1_to_30():
    mod, _ = _import_harness("ml_training_harness")
    fn = mod.student_t_one_sided_p

    # Exact Cauchy closed form (df=1)
    for t_val in (0.5, 1.0, 2.5, 6.3137515):
        exact = 0.5 - math.atan(t_val) / math.pi
        assert abs(fn(t_val, 1) - exact) < 1e-9

    # Exact df=2 closed form
    for t_val in (0.5, 1.5, 2.9199856, 4.3026527):
        exact = 0.5 * (1.0 - t_val / math.sqrt(2.0 + t_val * t_val))
        assert abs(fn(t_val, 2) - exact) < 1e-9

    # Regression check for the exact clean-room audit counterexample: df=7, t=3.0 -> 0.00997106 (NOT 0.0051!)
    p_df7_t3 = fn(3.0, 7)
    assert abs(p_df7_t3 - 0.00997106) < 1e-6

    # Verify AST ImportFrom alias check & pinv ban inside ml_training_harness
    assert "eigh" in mod._ast_has_forbidden_eigh_svd("from numpy.linalg import eigh as sneaky\nsneaky(x)\n")
    assert "pinv" in mod._ast_has_forbidden_eigh_svd("import numpy as np\nnp.linalg.pinv(x)\n")

    # Verify nvidia_triton_harness has full input immutability + ABBA interleaving
    nv_src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "src"
        / "ascend_kernel_forge"
        / "harnesses"
        / "nvidia_triton_harness.py"
    ).read_text(encoding="utf-8")
    assert "torch.equal(x, x_s) and torch.equal(w, w_s)" in nv_src
    assert "abba_pairs" in nv_src

    # Verify ascendc_gemm_pdl_harness rejects CMake injection in --soc
    ac_harness = get_harness_path("rmsnorm_linear", "ascend-c")
    proc_soc = subprocess.run(
        [sys.executable, str(ac_harness), "--candidate", "dummy.cpp", "--soc", 'Ascend910B4")\nexecute_process('],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_soc.returncode == 2 and "invalid --soc" in proc_soc.stderr

    # Verify across df = 3..30 against independent Simpson integration (< 1e-6 error!)
    for df in (3, 5, 7, 10, 15, 20, 30):
        for t_val in (0.8, 1.8, 3.0, 4.5):
            ref_p = _simpson_student_t_upper_tail(t_val, df)
            got_p = fn(t_val, df)
            assert abs(got_p - ref_p) < 1e-6, f"df={df}, t={t_val}: got={got_p}, ref={ref_p}"

    # Symmetry & boundary checks
    assert fn(0.0, 7) == 0.5
    assert abs(fn(-2.0, 7) - (1.0 - fn(2.0, 7))) < 1e-12


def test_amd_rocm_plugin_kb_closed_loop_and_harness_contract(tmp_path: pathlib.Path):
    plugin = get_plugin("amd_rocm")
    kb = load_kb(plugin.default_kb_target)
    assert kb.arch_id == "amd-cdna3-gfx942"
    assert kb.is_live_verified is False
    assert "EXPERIMENTAL" in kb.format_prompt_constraints()

    llm = OfflineScriptedLLMClient(build_offline_demo_responses("amd_rocm_rmsnorm"), label="rocm-demo")
    cfg = EvolutionConfig(
        target_arch=plugin.default_kb_target,
        soc_version=plugin.default_soc,
        max_generations=2,
        output_dir=str(tmp_path / "rocm_out"),
        mode="llm_closed_loop",
        backend=plugin.default_backend,
        operator_spec=BUILTIN_OPERATOR_SPECS["amd_rocm_rmsnorm"],
    )
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="rocm-triton"), llm_client=llm).run(tmp_path)
    assert res.history[0].static_sram_ok is False
    assert any("ROCM_WAVE64_MAX_WARPS_16" in e for e in res.history[0].static_errors)
    assert any("ROCM_LDS_64KB_CAP" in e for e in res.history[0].static_errors)
    assert res.history[1].anti_cheat_passed is True and res.best_generation == 1

    # Subprocess contract check on immutable amd_rocm_triton_harness.py
    stub_dir = tmp_path / "stub_rocm"
    (stub_dir / "triton").mkdir(parents=True)
    (stub_dir / "triton" / "__init__.py").write_text("def jit(fn): return fn\n", encoding="utf-8")
    (stub_dir / "triton" / "language.py").write_text("constexpr = int\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir)
    proc = subprocess.run(
        [sys.executable, str(get_harness_path("amd_rocm_rmsnorm", "rocm-triton")), "--candidate", res.history[1].kernel_path, "--contract-check-only"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0 and "CONTRACT_CHECK PASS" in proc.stdout
