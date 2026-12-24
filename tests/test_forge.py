"""Comprehensive unit & integration tests for AscendKernelForge.

Covers:
  - Hardware KB (verified dav-c220 & honest experimental arch35 disclaimer)
  - Static SRAM / 32KB L0 dual-bank / UB / Triton-Ascend & Ascend C lint gate
  - Air-gap intranet firewall & real local HTTP OpenAI-compatible LLM client (DeepSeek-R1 <think> + Ollama/vLLM/SGLang)
  - True LLM closed-loop EvolutionEngine (static rejection -> diagnoser self-repair -> anti-cheat pass -> JSONL)
  - Pluggable runners (LocalMockNPURunner, DockerNPURunner command safety)
  - Diagnoser rules (Ascend C + Triton-Ascend + 50 MHz timeline)
  - Anti-cheat verifier (live 910B4 logs + single-op policy rejection)
  - CLI (`akf evolve --offline-demo`, `akf kb --target arch35`) & demo script
"""
from __future__ import annotations

import http.server
import json
import pathlib
import subprocess
import sys
import threading

import pytest

from ascend_kernel_forge import (
    AntiCheatPolicy,
    BUILTIN_OPERATOR_SPECS,
    DockerNPURunner,
    EvolutionConfig,
    EvolutionEngine,
    LocalMockNPURunner,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    SingleOpAntiCheatPolicy,
    build_offline_demo_responses,
    check_gemm_tile,
    check_ub_usage,
    diagnose_failure,
    diagnose_timeline,
    is_airgap_safe_url,
    load_kb,
    static_lint_kernel_source,
    verify_benchmark_log,
    verify_single_op_log,
)
from ascend_kernel_forge.cli import main as cli_main
from ascend_kernel_forge.evolver import TileSpec, generate_valid_tile_candidates
from ascend_kernel_forge.llm import extract_json_object, strip_thinking_blocks


def test_kb_loading_and_honest_experimental_arch35():
    kb220 = load_kb("dav-c220")
    assert kb220.is_live_verified is True
    assert kb220.aic_cores == 20
    assert kb220.aiv_cores == 40
    assert kb220.l1_bytes == 512 * 1024
    assert kb220.ub_bytes == 192 * 1024
    assert "512KB" in kb220.format_prompt_constraints()
    assert "EXPERIMENTAL" not in kb220.format_prompt_constraints()

    kb950 = load_kb("ascend950dt")
    assert kb950.arch_id == "arch35"
    assert kb950.is_live_verified is False
    assert kb950.verification_status == "EXPERIMENTAL_PUBLIC_SOURCE_ONLY"
    assert kb950.raw["verified_on"]["live_silicon_verified"] is False
    assert kb950.raw["verified_on"]["public_source_only"] is True
    assert "NOT verified on live Ascend 950 silicon" in kb950.raw["verified_on"]["nda_disclaimer"]
    prompt950 = kb950.format_prompt_constraints()
    assert "EXPERIMENTAL" in prompt950
    assert "NOT LIVE-SILICON VERIFIED" in prompt950


def test_static_sram_validator_and_kernel_lint():
    kb = load_kb("dav-c220")

    # 1. Valid V6 config for (64, 4096, 4096): 64KB L1A + 3*208*256*2=312KB L1B = 376KB <= 512KB
    ok_res = check_gemm_tile(kb, M=64, N=4096, K=4096, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=False)
    assert ok_res.ok
    assert ok_res.max_core_n_cols == 208
    assert ok_res.min_core_n_cols == 192
    assert not ok_res.cube_erratum_needed

    # 2. Catch 512KB L1 overflow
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

    # 5. UB check
    ub_ok, used, _, _ = check_ub_usage(kb, {"g": 8192, "u": 8192, "o": 8192, "f32": 24576, "flags": 6400})
    assert ub_ok and used < 60 * 1024
    ub_bad, _, _, errs = check_ub_usage(kb, {"huge": 220 * 1024})
    assert not ub_bad and errs

    # 6. Static lint catches Triton UB overflow + missing zero-scale guard + Ascend C AIV SyncAll hang
    bad_triton = static_lint_kernel_source(
        kb,
        "@triton.jit\ndef k(): pass",
        backend="triton-ascend",
        tile_spec={"BLOCK_M": 1, "BLOCK_K": 16384, "num_stages": 1},
        require_zero_scale_guard=True,
    )
    assert not bad_triton.ok
    assert any("Triton UB overflow" in e for e in bad_triton.errors)
    assert any("zero-scale guard" in e for e in bad_triton.errors)

    bad_ascendc = static_lint_kernel_source(
        kb,
        "// KERNEL_TYPE_AIV_ONLY\nconstexpr int L0_SLOT_STRIDE_BYTES = 16384;\nSyncAll<true>();\n",
        backend="ascend-c",
    )
    assert not bad_ascendc.ok
    assert any("SyncAll<true>" in e for e in bad_ascendc.errors)
    assert any("507015" in e for e in bad_ascendc.errors)


def test_airgap_firewall_and_think_json_extraction():
    # Overseas / public endpoints MUST be blocked under strict air-gap
    for bad_url in (
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1",
        "https://generativelanguage.googleapis.com/v1beta",
        "http://8.8.8.8:8000/v1",
    ):
        ok, _ = is_airgap_safe_url(bad_url)
        assert not ok
        with pytest.raises(PermissionError):
            OpenAICompatibleLLMClient(model="gpt-4o", base_url=bad_url, airgap_strict=True)

    # Localhost & RFC1918 intranet endpoints MUST pass with ZERO API key required
    for good_url in (
        "http://127.0.0.1:11434/v1",
        "http://localhost:8000/v1",
        "http://10.12.34.56:30000/v1",
        "http://192.168.1.50:8000/v1",
        "http://vllm.npu.internal:8000/v1",
    ):
        ok, _ = is_airgap_safe_url(good_url)
        assert ok
        cli = OpenAICompatibleLLMClient(model="qwen3-coder:30b", base_url=good_url, airgap_strict=True)
        assert cli.airgap_verified is True
        assert cli.is_simulated is False

    # DeepSeek-R1 <think>...</think> + fenced JSON extraction
    raw = '<think>Check UB: 2048 * 14B = 28KB <= 192KB.</think>\nHere is the fix:\n```json\n{"rationale": "ok", "tile_spec": {"BLOCK_K": 2048}, "kernel_code": "@triton.jit"}\n```'
    cleaned, removed = strip_thinking_blocks(raw)
    assert "<think>" not in cleaned and removed > 10
    parsed, think_chars = extract_json_object(raw)
    assert parsed["tile_spec"]["BLOCK_K"] == 2048
    assert think_chars == removed


def test_diagnoser_rules_ascendc_triton_and_timeline():
    d1 = diagnose_failure("aclrtSynchronizeStream failed: error code 507015: L0A read/write conflict in the MTE")
    assert d1.has_fatal and any(f.code == "L0_BANK_CONFLICT_507015" for f in d1.findings)

    d2 = diagnose_failure("MTE instruction to write on-chip buffer is out of bounds")
    assert d2.has_fatal and any(f.code == "L1_SRAM_OVERFLOW" for f in d2.findings)

    d3 = diagnose_failure("AssertionError: PDL stale flags! f=-24165869588\nEXIT=124")
    codes = {f.code for f in d3.findings}
    assert "STALE_PDL_FLAGS" in codes and "KERNEL_HANG_OR_TIMEOUT" in codes

    # New Triton-Ascend + CANN + quant diagnoser rules
    d4 = diagnose_failure("triton.runtime.errors.OutOfResources: UB size exceeded 192KB")
    assert d4.has_fatal and any(f.code == "TRITON_UB_OVERFLOW" for f in d4.findings)

    d5 = diagnose_failure("AssertionError: zero-scale failure! err=nan q_diff=42")
    c5 = {f.code for f in d5.findings}
    assert "QUANT_SCALE_OR_BITEXACT_FAIL" in c5 and "CROSS_STREAM_NAN_OR_UNSYNCED_INIT" in c5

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


def test_verifier_on_real_logs_and_single_op_anti_cheat():
    v6_log = pathlib.Path("/Users/hyx/.gemini/antigravity/scratch/ascend-pdl-rmsnorm-linear/results/910b4_cann921_v6.log")
    if v6_log.exists():
        rep = verify_benchmark_log(v6_log.read_text(encoding="utf-8"))
        assert rep.passed_anti_cheat, f"Violations: {rep.violations}"
        assert rep.correctness_shapes == 15
        cold = rep.summarize("L2-COLD")
        assert cold["pdl_wins_vs_aclnn_out"] == 18
        assert cold["pdl_wins_vs_aclnn_nz"] == 18

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    gen2_log = repo_root / "kernels" / "swiglu_downproj" / "results" / "910b4_swiglu_downproj_gen2.log"
    assert gen2_log.exists()
    rep2 = verify_benchmark_log(gen2_log.read_text(encoding="utf-8"))
    assert rep2.passed_anti_cheat, f"Violations: {rep2.violations}"
    assert rep2.summarize("L2-HOT")["pdl_wins_vs_aclnn_out"] == 18
    assert rep2.summarize("L2-COLD")["pdl_wins_vs_aclnn_out"] == 16

    # Reject cherry-picked GEMM log
    bad_log = "  ( 64,4096,4096) PASS: Serial=0.00e+00 PDL=0.00e+00 MIX=0.00e+00\nerr=nan\n"
    bad_rep = verify_benchmark_log(bad_log, AntiCheatPolicy())
    assert not bad_rep.passed_anti_cheat
    assert len(bad_rep.violations) >= 4

    # Single-op anti-cheat policy: rejects missing zero-row guard, q_diff > 0, missing wide-K
    bad_single_op = (
        "OP_BENCH L2-HOT shape=(32,4096) | baseline_us=14.0 | candidate_us=9.0 | max_abs_err=1e-4 | q_diff=1\n"
    )
    bad_sop = verify_single_op_log(bad_single_op, SingleOpAntiCheatPolicy())
    assert not bad_sop.passed_anti_cheat
    assert len(bad_sop.violations) >= 4


def test_real_http_domestic_llm_closed_loop_self_repair_and_jsonl(tmp_path: pathlib.Path):
    """End-to-end test over REAL loopback HTTP (OpenAI-compatible /v1/chat/completions) simulating local Ollama/vLLM."""
    scripted = build_offline_demo_responses("swiglu_quant")
    received_requests: list[dict] = []

    class _StubOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append(body)
            idx = min(len(received_requests) - 1, len(scripted) - 1)
            resp = {
                "id": f"chatcmpl-test-{idx}",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": scripted[idx]}}],
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        llm = OpenAICompatibleLLMClient.from_preset(
            "ollama",
            model="qwen3-coder:30b",
            base_url=f"http://127.0.0.1:{port}/v1",
            airgap_strict=True,
        )
        cfg = EvolutionConfig(
            target_arch="dav-c220",
            soc_version="Ascend910B4",
            max_generations=4,
            output_dir=str(tmp_path / "llm_out"),
            mode="llm_closed_loop",
            backend="triton-ascend",
            operator_spec=BUILTIN_OPERATOR_SPECS["swiglu_quant"],
        )
        runner = LocalMockNPURunner(backend="triton-ascend")
        engine = EvolutionEngine(cfg, runner, llm_client=llm)
        res = engine.run(tmp_path)

        assert res.mode == "llm_closed_loop"
        assert len(received_requests) == 4
        assert received_requests[0]["model"] == "qwen3-coder:30b"

        # Gen 0 rejected by static gate -> Gen 1 prompt MUST include the static UB & zero-scale feedback!
        assert res.history[0].static_sram_ok is False
        assert "Triton UB overflow" in received_requests[1]["messages"][1]["content"]
        assert "zero-scale guard" in received_requests[1]["messages"][1]["content"]

        # Gen 1 hits simulated UB OutOfResources -> diagnoser.py finding MUST be fed into Gen 2 prompt!
        assert res.history[1].static_sram_ok is True
        assert res.history[1].runner_exit_code == 1
        assert any("TRITON_UB_OVERFLOW" in d for d in res.history[1].diagnostics)
        assert "TRITON_UB_OVERFLOW" in received_requests[2]["messages"][1]["content"]

        # Gen 2 self-repairs and passes anti-cheat with ZERO false-positive diagnostics!
        assert res.history[2].anti_cheat_passed is True
        assert res.history[2].diagnostics == []
        assert res.history[2].score > 1.3

        # Gen 3 applies inv_scale optimization and strictly improves over Gen 2 with ZERO diagnostics!
        assert res.history[3].anti_cheat_passed is True
        assert res.history[3].diagnostics == []
        assert res.history[3].score > res.history[2].score
        assert res.best_generation == 3

        # Verify JSONL trajectory & saved candidate source files
        assert res.jsonl_path is not None
        jsonl_file = pathlib.Path(res.jsonl_path)
        assert jsonl_file.exists()
        lines = [json.loads(line) for line in jsonl_file.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 4
        assert lines[3]["mode"] == "llm_closed_loop"
        assert lines[3]["runner_mode"] == "offline_mock_simulation"
        assert lines[3]["airgap_verified"] is True
        assert lines[3]["thinking_chars"] > 0
        assert pathlib.Path(lines[3]["kernel_path"]).exists()
    finally:
        server.shutdown()
        server.server_close()


def test_ascend_c_closed_loop_507015_self_repair(tmp_path: pathlib.Path):
    llm = OfflineScriptedLLMClient(build_offline_demo_responses("rmsnorm_linear"), label="test-rmsnorm")
    cfg = EvolutionConfig(
        target_arch="dav-c220",
        max_generations=3,
        target_shape=(64, 4096, 8192),
        output_dir=str(tmp_path / "ascendc_out"),
        mode="llm_closed_loop",
        backend="ascend-c",
        operator_spec=BUILTIN_OPERATOR_SPECS["rmsnorm_linear"],
    )
    engine = EvolutionEngine(cfg, LocalMockNPURunner(backend="ascend-c"), llm_client=llm)
    res = engine.run(tmp_path)
    assert res.history[0].static_sram_ok is False
    assert any("L0_BANK_CONFLICT_507015" in d for d in res.history[1].diagnostics)
    assert res.history[2].anti_cheat_passed is True
    assert res.best_generation == 2
    assert res.history[2].llm_simulated is True


def test_docker_npu_runner_builds_airgapped_command(tmp_path: pathlib.Path):
    script = tmp_path / "bench.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    runner = DockerNPURunner(image="ascend-cann:9.2.1", device_id=3)
    cmd = runner.build_command(tmp_path, script, "Ascend910B4")
    assert "--network=none" in cmd
    assert "--device=/dev/davinci3" in cmd
    assert "ascend-cann:9.2.1" in cmd
    assert "Ascend910B4" in cmd[-1]


def test_legacy_tile_grid_search_mode_preserved(tmp_path: pathlib.Path):
    kb = load_kb("dav-c220")
    cands = generate_valid_tile_candidates(kb, 64, 4096, 8192)
    assert len(cands) > 0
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
        runner_mode = "fake_unit_test"

        def __init__(self):
            self.calls = 0

        def run(self, workdir: pathlib.Path, script_path: pathlib.Path, soc_version: str) -> tuple[int, str]:
            self.calls += 1
            if self.calls == 1:
                return 1, "error code 507015: L0A read/write conflict in the MTE"
            return 0, synthetic_pass_log

    cfg = EvolutionConfig(target_arch="dav-c220", max_generations=3, target_shape=(64, 4096, 8192), output_dir=str(tmp_path / "out"))
    engine = EvolutionEngine(cfg, FakeRunner(), lambda gen, spec, fb, wd: wd / "run_bench.py")
    mixed_cands = [
        TileSpec(BM=16, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=True),
        cands[0],
        cands[1],
    ]
    res = engine.run(tmp_path, candidates=mixed_cands)
    assert res.mode == "tile_grid_search"
    assert res.history[0].static_sram_ok is False
    assert "L0_BANK_CONFLICT_507015" in res.history[1].diagnostics[0]
    assert res.history[2].anti_cheat_passed is True
    assert res.best_generation == 2
    assert res.best_score > 1.05


def test_cli_evolve_and_demo_script_offline_smoke(tmp_path: pathlib.Path):
    out_dir = tmp_path / "cli_evo"
    rc = cli_main(
        [
            "evolve",
            "--operator",
            "swiglu_quant",
            "--offline-demo",
            "--runner",
            "mock",
            "--max-gens",
            "4",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "trajectory.jsonl").exists()

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    demo_out = tmp_path / "demo_out"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "demo_closed_loop.py"), "--offline-demo", "--output-dir", str(demo_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BLOCKED" in proc.stdout
    assert "TRITON_UB_OVERFLOW" in proc.stdout
    assert (demo_out / "trajectory.jsonl").exists()
