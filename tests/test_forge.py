"""Comprehensive unit tests for AscendKernelForge (KB, SRAM validator, diagnoser, verifier, evolver)."""
from __future__ import annotations

import pathlib

from ascend_kernel_forge import (
    AntiCheatPolicy,
    EvolutionConfig,
    EvolutionEngine,
    check_gemm_tile,
    check_ub_usage,
    diagnose_failure,
    diagnose_timeline,
    load_kb,
    verify_benchmark_log,
)
from ascend_kernel_forge.evolver import TileSpec, generate_valid_tile_candidates


def test_kb_loading_and_constraints():
    kb220 = load_kb("dav-c220")
    assert kb220.aic_cores == 20
    assert kb220.aiv_cores == 40
    assert kb220.l1_bytes == 512 * 1024
    assert kb220.ub_bytes == 192 * 1024
    assert "512KB" in kb220.format_prompt_constraints()

    kb950 = load_kb("ascend950dt")
    assert kb950.arch_id == "arch35"
    assert kb950.raw["programming_model"]["direct_cube_to_ub"] is True
    assert kb950.raw["programming_model"]["simt_vector"] is True
    assert kb950.raw["programming_model"]["native_fp8"] is True


def test_static_sram_validator_catches_real_910b4_bugs():
    kb = load_kb("dav-c220")

    # 1. Valid V6 config for (64, 4096, 4096): 64KB L1A + 3*208*256*2=312KB L1B = 376KB <= 512KB
    ok_res = check_gemm_tile(kb, M=64, N=4096, K=4096, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=False)
    assert ok_res.ok
    assert ok_res.max_core_n_cols == 208
    assert ok_res.min_core_n_cols == 192
    assert not ok_res.cube_erratum_needed

    # 2. Catch 512KB L1 overflow (e.g., resident L1A with K=8192 -> 256KB + 312KB = 568KB > 512KB)
    l1_bad = check_gemm_tile(kb, M=16, N=4096, K=8192, BM=16, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=True)
    assert not l1_bad.ok
    assert any("L1 overflow" in e for e in l1_bad.errors)

    # 3. Catch 32KB L0 bank conflict stride (< 32768B triggers error 507015)
    l0_bad = check_gemm_tile(
        kb, M=16, N=2560, K=4096, BM=16, BN_CAP=128, BK_L1=512, BK_L0=128, L1B_STAGES=3, resident_l1a=True, l0_slot_stride_bytes=4096
    )
    assert not l0_bad.ok
    assert any("507015" in e for e in l0_bad.errors)

    # 4. Detect Cube (m/16)*(n/16) < 10 erratum and N < 320 idle-AIC warning
    small_res = check_gemm_tile(kb, M=16, N=128, K=4096, BM=16, BN_CAP=128, BK_L1=512, BK_L0=128, L1B_STAGES=3, resident_l1a=True)
    assert small_res.ok
    assert small_res.cube_erratum_needed is True
    assert any("my_n_total=0" in w for w in small_res.warnings)

    # 5. UB check for SwiGLU (54KB << 192KB) vs overflowing UB (220KB > 192KB)
    ub_ok, used, _, _ = check_ub_usage(kb, {"g": 8192, "u": 8192, "o": 8192, "f32": 24576, "flags": 6400})
    assert ub_ok and used < 60 * 1024
    ub_bad, _, _, errs = check_ub_usage(kb, {"huge": 220 * 1024})
    assert not ub_bad and errs


def test_diagnoser_rules_and_timeline():
    d1 = diagnose_failure("aclrtSynchronizeStream failed: error code 507015: L0A read/write conflict in the MTE")
    assert d1.has_fatal and any(f.code == "L0_BANK_CONFLICT_507015" for f in d1.findings)

    d2 = diagnose_failure("MTE instruction to write on-chip buffer is out of bounds")
    assert d2.has_fatal and any(f.code == "L1_SRAM_OVERFLOW" for f in d2.findings)

    d3 = diagnose_failure("AssertionError: PDL stale flags! f=-24165869588\nEXIT=124")
    codes = {f.code for f in d3.findings}
    assert "STALE_PDL_FLAGS" in codes and "KERNEL_HANG_OR_TIMEOUT" in codes

    dt = diagnose_timeline(
        aiv_standalone_us=8.1,
        aiv_in_pdl_us=21.6,
        handoff_us=2.1,
        pdl_e2e_us=28.0,
        mix_e2e_us=33.0,
        serial_e2e_us=29.5,
    )
    tcodes = {f.code for f in dt.findings}
    assert "L2_COHERENCE_STORM" in tcodes
    assert "HIGH_HANDOFF_LATENCY" in tcodes
    assert "SINGLE_OP_MIX_FFTS_TAX" in tcodes


def test_verifier_on_real_v6_910b4_log():
    v6_log = pathlib.Path("/Users/hyx/.gemini/antigravity/scratch/ascend-pdl-rmsnorm-linear/results/910b4_cann921_v6.log")
    if v6_log.exists():
        rep = verify_benchmark_log(v6_log.read_text(encoding="utf-8"))
        assert rep.passed_anti_cheat, f"Violations: {rep.violations}"
        assert rep.correctness_shapes == 15
        assert rep.mutated_replays_verified
        assert rep.n_lt_320_verified
        assert rep.k_gt_4096_verified
        assert rep.nz_baseline_enabled
        cold = rep.summarize("L2-COLD")
        assert cold["count"] == 18
        assert cold["pdl_wins_vs_aclnn_out"] == 18
        assert cold["pdl_wins_vs_aclnn_nz"] == 18
        assert cold["pdl_wins_vs_serial"] == 18
        assert cold["pdl_wins_vs_mix"] == 18
        assert cold["geomean_speedup_vs_aclnn_nz"] > 1.03

    # Verify anti-cheat REJECTS a cherry-picked / NaN / missing-NZ log!
    bad_log = "  ( 64,4096,4096) PASS: Serial=0.00e+00 PDL=0.00e+00 MIX=0.00e+00\nerr=nan\n"
    bad_rep = verify_benchmark_log(bad_log, AntiCheatPolicy())
    assert not bad_rep.passed_anti_cheat
    assert len(bad_rep.violations) >= 4


def test_verifier_on_live_swiglu_downproj_gen2_log():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    gen2_log = repo_root / "kernels" / "swiglu_downproj" / "results" / "910b4_swiglu_downproj_gen2.log"
    assert gen2_log.exists()
    rep = verify_benchmark_log(gen2_log.read_text(encoding="utf-8"))
    assert rep.passed_anti_cheat, f"Violations: {rep.violations}"
    assert rep.correctness_shapes == 13
    assert rep.max_observed_abs_err < 1e-3
    hot = rep.summarize("L2-HOT")
    cold = rep.summarize("L2-COLD")
    assert hot["pdl_wins_vs_aclnn_out"] == 18
    assert hot["pdl_wins_vs_aclnn_nz"] == 18
    assert hot["pdl_wins_vs_mix"] == 18
    assert hot["geomean_speedup_vs_aclnn_out"] > 1.24
    assert cold["pdl_wins_vs_aclnn_out"] == 16
    assert cold["pdl_wins_vs_aclnn_nz"] == 13
    assert cold["pdl_wins_vs_mix"] == 18


def test_evolution_engine_end_to_end_with_mock_runner(tmp_path: pathlib.Path):
    kb = load_kb("dav-c220")
    cands = generate_valid_tile_candidates(kb, 64, 4096, 8192)
    assert len(cands) > 0
    # Ensure K=8192 never proposes illegal resident_l1a=True
    assert all(not c.resident_l1a for c in cands)

    synthetic_pass_log = """
=== 2. Correctness ===
  ( 64,4096,4096) PASS: Serial=1.95e-03 PDL=1.95e-03 MIX=1.95e-03 + 50x mutated ACLGraph replays (PDL & MIX) PASS!
  ( 16, 128,4096) PASS: Serial=9.77e-04 PDL=9.77e-04 MIX=9.77e-04
  ( 64,4096,8192) PASS: Serial=1.95e-03 PDL=1.95e-03 MIX=1.95e-03
  FRACTAL_NZ (format=29) F.linear baseline enabled: True
=== 6. L2-COLD (>320 MB) ===
( 64,4096,8192) |  118.00 |   117.80 |  115.20 |  105.00 |  104.00 |  119.50 |  109.10 |  113.00 |  +8.7% |  +5.4% | PDL  +7.4%
"""

    class FakeRunner:
        def __init__(self):
            self.calls = 0

        def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
            self.calls += 1
            if self.calls == 1:
                return 1, "error code 507015: L0A read/write conflict in the MTE"
            return 0, synthetic_pass_log

    cfg = EvolutionConfig(target_arch="dav-c220", max_generations=3, target_shape=(64, 4096, 8192), output_dir=str(tmp_path / "out"))
    engine = EvolutionEngine(cfg, FakeRunner(), lambda gen, spec, fb, wd: wd / "run_bench.py")
    # Inject 1 illegal candidate (L1 overflow) + 2 legal candidates to verify static gate + diagnoser + verifier!
    mixed_cands = [
        TileSpec(BM=16, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=True),  # rejected statically!
        cands[0],  # triggers FakeRunner error 507015 -> diagnosed!
        cands[1],  # passes anti-cheat & scores > 1.0!
    ]
    res = engine.run(tmp_path, candidates=mixed_cands)
    assert res.history[0].static_sram_ok is False
    assert "L0_BANK_CONFLICT_507015" in res.history[1].diagnostics[0]
    assert res.history[2].anti_cheat_passed is True
    assert res.best_generation == 2
    assert res.best_score > 1.05
