"""Comprehensive unit & integration tests for AscendKernelForge.

Covers:
  - Hardware KB (verified 910B4, SKU fallback warning for 910B/910C, honest experimental arch35)
  - Static SRAM / 32KB L0 dual-bank / AST-inferred UB / zero-scale bypass resistance
  - Air-gap firewall (public host block, HTTP_PROXY bypass block, 3xx redirect block, no OPENAI_API_KEY leak)
  - Real loopback HTTP LLM loop (DeepSeek-R1 `reasoning_content` & unclosed `</think>`, raw stderr tail feedback,
    TimeoutExpired EXIT=124 recovery, `best_code` lineage preservation, immutable harness JSON verification, JSONL)
  - Immutable harness contract verification & anti-spoofing gate (`verify_structured_harness_result`)
  - Hardened `DockerNPURunner` (`--network=none`, `:ro` mounts, Ascend driver mounts, `shlex.quote`)
  - Diagnoser rules (Ascend C, Triton-Ascend, CMake/bisheng, Python tracebacks, 50 MHz timeline)
  - Verifier edge cases (<=0 timing guard, benign "zero NaN", numeric wide-K > 4096, live 910B4 Gen2 log)
  - CLI (`akf evolve --offline-demo`) & demo script smoke test
"""
from __future__ import annotations

import http.server
import json
import os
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
    LocalNPURunner,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    SingleOpAntiCheatPolicy,
    build_offline_demo_responses,
    check_gemm_tile,
    check_ub_usage,
    diagnose_failure,
    diagnose_timeline,
    get_harness_path,
    is_airgap_safe_url,
    load_kb,
    static_lint_kernel_source,
    verify_benchmark_log,
    verify_single_op_log,
    verify_structured_harness_result,
)
from ascend_kernel_forge.cli import main as cli_main
from ascend_kernel_forge.evolver import TileSpec, generate_valid_tile_candidates
from ascend_kernel_forge.llm import extract_json_object, strip_thinking_blocks


def test_kb_verified_910b4_sku_warning_and_experimental_arch35():
    kb220 = load_kb("dav-c220")
    assert kb220.is_live_verified is True
    assert kb220.aic_cores == 20
    assert kb220.aiv_cores == 40
    assert kb220.l1_bytes == 512 * 1024
    assert kb220.ub_bytes == 192 * 1024
    assert "512KB" in kb220.format_prompt_constraints()
    assert "EXPERIMENTAL" not in kb220.format_prompt_constraints()

    # 910C must NOT silently pretend to be verified 20-AIC 910B4!
    kb910c = load_kb("910c")
    assert kb910c.is_live_verified is False
    assert kb910c.verification_status == "SKU_FALLBACK_RECALIBRATION_REQUIRED"
    assert "SKU WARNING" in kb910c.format_prompt_constraints()

    kb950 = load_kb("ascend950dt")
    assert kb950.arch_id == "arch35"
    assert kb950.is_live_verified is False
    assert kb950.verification_status == "EXPERIMENTAL_PUBLIC_SOURCE_ONLY"
    assert kb950.raw["verified_on"]["live_silicon_verified"] is False
    assert kb950.raw["verified_on"]["public_source_only"] is True
    assert "NOT verified on live Ascend 950 silicon" in kb950.raw["verified_on"]["nda_disclaimer"]
    prompt950 = kb950.format_prompt_constraints()
    assert "EXPERIMENTAL" in prompt950 and "NOT LIVE-SILICON VERIFIED" in prompt950


def test_static_sram_validator_and_bypass_resistant_kernel_lint():
    kb = load_kb("dav-c220")

    ok_res = check_gemm_tile(kb, M=64, N=4096, K=4096, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=False)
    assert ok_res.ok and ok_res.max_core_n_cols == 208 and ok_res.min_core_n_cols == 192

    # Catch L1B_STAGES=0 and K=0
    bad_stages = check_gemm_tile(kb, M=64, N=4096, K=0, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=0, resident_l1a=False)
    assert not bad_stages.ok
    assert any("L1B_STAGES" in e for e in bad_stages.errors)
    assert any("positive" in e for e in bad_stages.errors)

    # Catch L1 overflow & 32KB L0 bank conflict
    assert not check_gemm_tile(kb, M=16, N=4096, K=8192, BM=16, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=True).ok
    l0_bad = check_gemm_tile(
        kb, M=16, N=2560, K=4096, BM=16, BN_CAP=128, BK_L1=512, BK_L0=128, L1B_STAGES=3, resident_l1a=True, l0_slot_stride_bytes=4096
    )
    assert not l0_bad.ok and any("507015" in e for e in l0_bad.errors)

    # UB check
    ub_ok, used, _, _ = check_ub_usage(kb, {"g": 8192, "u": 8192, "o": 8192, "f32": 24576, "flags": 6400})
    assert ub_ok and used < 60 * 1024
    assert not check_ub_usage(kb, {"huge": 220 * 1024})[0]

    # Bypass-resistance test 1: bare `tl.clamp` MUST NOT satisfy zero-scale guard!
    # Bypass-resistance test 2: empty `tile_spec={}` MUST NOT bypass UB check (inferred from code)!
    tricky_triton = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\n"
        "def k(x, o):\n"
        "    offs = tl.arange(0, 16384)\n"
        "    q = tl.clamp(x / scale, -128.0, 127.0)\n"
    )
    bad_triton = static_lint_kernel_source(kb, tricky_triton, backend="triton-ascend", tile_spec={}, require_zero_scale_guard=True)
    assert not bad_triton.ok
    assert any("tl.program_id" in e for e in bad_triton.errors)
    assert any("Triton UB overflow" in e for e in bad_triton.errors)
    assert any("zero-scale guard" in e for e in bad_triton.errors)

    # Non-integer tile_spec must produce clean static error (never unhandled ValueError)
    non_int = static_lint_kernel_source(
        kb,
        "@triton.jit\ndef k():\n    r = tl.program_id(0)\n",
        backend="triton-ascend",
        tile_spec={"BLOCK_K": "auto"},
    )
    assert not non_int.ok and any("Non-integer" in e for e in non_int.errors)

    # Ascend C lint
    bad_ascendc = static_lint_kernel_source(
        kb,
        "// KERNEL_TYPE_AIV_ONLY\nconstexpr int L0_SLOT_STRIDE_BYTES = 16384;\nSyncAll<true>();\n",
        backend="ascend-c",
    )
    assert not bad_ascendc.ok
    assert any("SyncAll<true>" in e for e in bad_ascendc.errors)
    assert any("507015" in e for e in bad_ascendc.errors)


def test_airgap_firewall_redirects_proxies_api_key_and_think_parsers(monkeypatch):
    # Public / overseas hosts blocked
    for bad_url in (
        "https://api.openai.com/v1",
        "https://api.anthropic.com/v1",
        "https://generativelanguage.googleapis.com/v1beta",
        "http://8.8.8.8:8000/v1",
    ):
        assert not is_airgap_safe_url(bad_url)[0]
        with pytest.raises(PermissionError):
            OpenAICompatibleLLMClient(model="gpt-4o", base_url=bad_url, airgap_strict=True)

    # Must NOT auto-leak OPENAI_API_KEY onto local endpoints
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.delenv("AKF_LLM_API_KEY", raising=False)
    cli_local = OpenAICompatibleLLMClient(model="qwen3-coder:30b", base_url="http://127.0.0.1:11434/v1", airgap_strict=True)
    assert cli_local.api_key == ""
    assert cli_local.airgap_verified is True

    # Test 3xx redirect block AND reasoning_content handling over real loopback HTTP
    seen_headers: list[dict] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen_headers.append(dict(self.headers))
            if self.path == "/redirect/chat/completions":
                self.send_response(302)
                self.send_header("Location", "https://api.openai.com/v1/chat/completions")
                self.end_headers()
                return
            resp = {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "reasoning_content": "Internal DeepSeek-R1 reasoning trace {not json}",
                            "content": '{"rationale": "ok", "tile_spec": {"BLOCK_K": 2048}, "kernel_code": "@triton.jit"}',
                        },
                    }
                ]
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # 3xx redirect MUST be blocked under airgap_strict=True
        redir_cli = OpenAICompatibleLLMClient(model="m", base_url=f"http://127.0.0.1:{port}/redirect", airgap_strict=True)
        with pytest.raises(PermissionError, match="redirect"):
            redir_cli.complete("sys", "usr")

        # HTTP_PROXY env var MUST be ignored under airgap_strict=True, and reasoning_content captured
        monkeypatch.setenv("HTTP_PROXY", "http://198.51.100.1:9999")
        ok_cli = OpenAICompatibleLLMClient(model="deepseek-r1", base_url=f"http://127.0.0.1:{port}/v1", airgap_strict=True)
        out = ok_cli.complete("sys", "usr")
        assert ok_cli.last_reasoning_chars > 10
        assert "Authorization" not in seen_headers[-1]
        parsed, think_chars = extract_json_object(out)
        assert parsed["tile_spec"]["BLOCK_K"] == 2048 and think_chars > 10
    finally:
        srv.shutdown()
        srv.server_close()

    # Prompt-injected unclosed `...</think>\n{...}` stripping
    unclosed = 'reasoning mentions {"decoy": 1} before closing</think>\n{"rationale": "real", "tile_spec": {"BLOCK_K": 1024}, "kernel_code": "x"}'
    cleaned, removed = strip_thinking_blocks(unclosed)
    assert "decoy" not in cleaned and removed > 20
    parsed2, _ = extract_json_object(unclosed)
    assert parsed2["rationale"] == "real" and parsed2["tile_spec"]["BLOCK_K"] == 1024


def test_diagnoser_rules_and_timeline():
    assert diagnose_failure("aclrtSynchronizeStream failed: error code 507015").has_fatal
    assert any(f.code == "L1_SRAM_OVERFLOW" for f in diagnose_failure("MTE instruction to write on-chip buffer is out of bounds").findings)
    assert any(f.code == "TRITON_UB_OVERFLOW" for f in diagnose_failure("triton.runtime.errors.OutOfResources: UB size exceeded 192KB").findings)
    assert any(f.code == "CMAKE_OR_BISHENG_BUILD_ERROR" for f in diagnose_failure("CMake Error at CMakeLists.txt:5").findings)
    assert any(f.code == "STATIC_ASSERT_FAILED" for f in diagnose_failure("error: static_assert failed: L1 > 512KB").findings)
    assert any(f.code == "PYTHON_RUNTIME_TRACEBACK" for f in diagnose_failure("Traceback (most recent call last):\nNameError: foo").findings)
    assert any(f.code == "KERNEL_HANG_OR_TIMEOUT" for f in diagnose_failure("EXIT=124 TIMEOUT after 420s").findings)

    # Passing log with q_diff=1 (Triton FP32) and "zero-row zero-scale guard check: PASS" must produce ZERO false positives!
    clean_log = "zero-row zero-scale guard check: PASS (err=0.00e+00, q_diff=0)\nOP_BENCH L2-COLD shape=(32,4096) | baseline_us=14.8 | candidate_us=9.1 | max_abs_err=1e-6 | q_diff=1\n"
    assert diagnose_failure(clean_log).findings == []

    dt = diagnose_timeline(aiv_standalone_us=8.1, aiv_in_pdl_us=21.6, handoff_us=2.1, pdl_e2e_us=28.0, mix_e2e_us=33.0, serial_e2e_us=29.5)
    tcodes = {f.code for f in dt.findings}
    assert {"L2_COHERENCE_STORM", "HIGH_HANDOFF_LATENCY", "SINGLE_OP_MIX_FFTS_TAX"}.issubset(tcodes)


def test_verifier_edge_cases_and_immutable_harness_anti_spoofing():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    gen2_log = repo_root / "kernels" / "swiglu_downproj" / "results" / "910b4_swiglu_downproj_gen2.log"
    rep2 = verify_benchmark_log(gen2_log.read_text(encoding="utf-8"))
    assert rep2.passed_anti_cheat
    assert rep2.summarize("L2-HOT")["pdl_wins_vs_aclnn_out"] == 18
    assert rep2.summarize("L2-COLD")["pdl_wins_vs_aclnn_out"] == 16

    # Rejects 0.0 us timing without crashing math.log / ZeroDivisionError
    zero_time_log = (
        "zero-row check PASS (zero NaN, NaN-free)\n"
        "50x mutated replays PASS\n"
        "OP_BENCH L2-COLD shape=(32,4096) | baseline_us=14.0 | candidate_us=0.0 | max_abs_err=1e-5 | q_diff=0\n"
        "OP_BENCH L2-COLD shape=(32,6144) | baseline_us=18.0 | candidate_us=10.0 | max_abs_err=1e-5 | q_diff=0\n"
        "OP_BENCH L2-COLD shape=(32,14336) | baseline_us=24.0 | candidate_us=12.0 | max_abs_err=1e-5 | q_diff=0\n"
    )
    zrep = verify_single_op_log(zero_time_log)
    assert not zrep.passed_anti_cheat
    assert any("non-positive latency" in v for v in zrep.violations)
    assert not any("NaN" in v for v in zrep.violations)  # "zero NaN, NaN-free" must NOT false-positive!
    assert zrep.k_gt_4096_verified is True  # K=6144 and K=14336 parsed dynamically!
    assert zrep.summarize("L2-COLD")["count"] == 2

    # Immutable harness JSON gate rejects missing signature
    spoofed = verify_structured_harness_result({"rows": []})
    assert not spoofed.passed_anti_cheat
    assert any("akf_immutable_harness_v1" in v for v in spoofed.violations)

    valid_structured = verify_structured_harness_result(
        {
            "harness_contract": "akf_immutable_harness_v1",
            "has_nan_or_inf": False,
            "zero_row_passed": True,
            "mutated_replays_passed": True,
            "rows": [
                {"regime": "L2-COLD", "shape": "(32,4096)", "baseline_us": 14.8, "candidate_us": 9.0, "max_abs_err": 1e-6, "q_diff": 1},
                {"regime": "L2-COLD", "shape": "(64,5120)", "baseline_us": 17.2, "candidate_us": 10.1, "max_abs_err": 1e-6, "q_diff": 1},
                {"regime": "L2-COLD", "shape": "(16,12288)", "baseline_us": 29.4, "candidate_us": 16.5, "max_abs_err": 1e-6, "q_diff": 1},
            ],
        }
    )
    assert valid_structured.passed_anti_cheat
    assert valid_structured.summarize("L2-COLD")["geomean_speedup_vs_baseline"] > 1.6


def test_real_http_closed_loop_raw_stderr_best_lineage_and_timeout_recovery(tmp_path: pathlib.Path):
    """End-to-end loopback HTTP test covering static gate, diagnoser, raw stderr, best_code lineage & JSONL."""
    scripted = build_offline_demo_responses("swiglu_quant")
    received_requests: list[dict] = []

    class _StubOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            received_requests.append(body)
            idx = min(len(received_requests) - 1, len(scripted) - 1)
            resp = {"choices": [{"finish_reason": "stop", "message": {"content": scripted[idx]}}]}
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
    threading.Thread(target=server.serve_forever, daemon=True).start()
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
        engine = EvolutionEngine(cfg, LocalMockNPURunner(backend="triton-ascend"), llm_client=llm)
        res = engine.run(tmp_path)

        assert res.mode == "llm_closed_loop" and len(received_requests) == 4
        assert res.history[0].static_sram_ok is False
        assert "Triton UB overflow" in received_requests[1]["messages"][1]["content"]
        assert "zero-scale guard" in received_requests[1]["messages"][1]["content"]

        # Gen 1 fails with OutOfResources -> BOTH diagnoser AND raw log tail injected into Gen 2 prompt
        assert any("TRITON_UB_OVERFLOW" in d for d in res.history[1].diagnostics)
        assert "TRITON_UB_OVERFLOW" in received_requests[2]["messages"][1]["content"]
        assert "Raw Compiler / Runtime Log Tail" in received_requests[2]["messages"][1]["content"]

        # Gen 2 & Gen 3 pass cleanly with ZERO false-positive diagnostics and strictly improve
        assert res.history[2].anti_cheat_passed is True and res.history[2].diagnostics == []
        assert res.history[3].anti_cheat_passed is True and res.history[3].diagnostics == []
        assert res.history[3].score > res.history[2].score
        assert res.best_generation == 3

        # Verify full prompt file & JSONL schema
        lines = [json.loads(line) for line in pathlib.Path(res.jsonl_path).read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 4
        assert pathlib.Path(lines[3]["prompt_path"]).exists()
        assert pathlib.Path(lines[3]["kernel_path"]).exists()
    finally:
        server.shutdown()
        server.server_close()

    # Verify LocalNPURunner catches subprocess.TimeoutExpired -> EXIT=124 instead of crashing!
    slow_script = tmp_path / "hang.py"
    slow_script.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    rc, log = LocalNPURunner(python_bin=sys.executable, timeout_sec=1).run(tmp_path, slow_script, "Ascend910B4")
    assert rc == 124 and "EXIT=124 TIMEOUT" in log
    assert any(f.code == "KERNEL_HANG_OR_TIMEOUT" for f in diagnose_failure(log).findings)


def test_immutable_harness_blocks_stdout_spoofing_and_verifies_contract(tmp_path: pathlib.Path):
    # Even if an untrusted candidate prints fake OP_BENCH lines on import, immutable harness requires result-json!
    harness_path = get_harness_path("swiglu_quant", "triton-ascend")
    assert harness_path.exists()

    # Test real subprocess execution of immutable harness `--contract-check-only` with a clean stub triton
    stub_dir = tmp_path / "stub_pkg"
    (stub_dir / "triton").mkdir(parents=True)
    (stub_dir / "triton" / "__init__.py").write_text("def jit(fn): return fn\n", encoding="utf-8")
    (stub_dir / "triton" / "language.py").write_text("constexpr = int\n", encoding="utf-8")

    gen3_obj = json.loads(build_offline_demo_responses("swiglu_quant")[3].split("</think>\n", 1)[1])
    cand = tmp_path / "gen3.py"
    cand.write_text(gen3_obj["kernel_code"], encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir)
    proc = subprocess.run(
        [sys.executable, str(harness_path), "--candidate", str(cand), "--contract-check-only"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CONTRACT_CHECK PASS" in proc.stdout


def test_docker_npu_runner_hardening(tmp_path: pathlib.Path):
    harness = get_harness_path("swiglu_quant", "triton-ascend")
    cand = tmp_path / "cand.py"
    cand.write_text("x = 1\n", encoding="utf-8")
    res_json = tmp_path / "out" / "res.json"
    runner = DockerNPURunner(image="ascend-cann:9.2.1", device_id=3)
    cmd = runner.build_harness_command(harness, cand, res_json, "Ascend910B4")
    assert "--network=none" in cmd
    assert "--device=/dev/davinci3" in cmd
    assert any(":/akf_harness:ro" in part for part in cmd)
    assert any(":/akf_cand:ro" in part for part in cmd)
    assert any(":/akf_out:rw" in part for part in cmd)
    assert any("/usr/local/Ascend/driver" in part for part in cmd)


def test_ascend_c_closed_loop_and_legacy_tile_grid_search(tmp_path: pathlib.Path):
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
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="ascend-c"), llm_client=llm).run(tmp_path)
    assert res.history[0].static_sram_ok is False
    assert any("L0_BANK_CONFLICT_507015" in d for d in res.history[1].diagnostics)
    assert res.history[2].anti_cheat_passed is True and res.best_generation == 2

    # Legacy tile_grid_search preserved
    kb = load_kb("dav-c220")
    cands = generate_valid_tile_candidates(kb, 64, 4096, 8192)
    assert cands and all(not c.resident_l1a for c in cands)


def test_cli_evolve_and_demo_script_offline_smoke(tmp_path: pathlib.Path):
    out_dir = tmp_path / "cli_evo"
    rc = cli_main(
        ["evolve", "--operator", "swiglu_quant", "--offline-demo", "--runner", "mock", "--max-gens", "4", "--output-dir", str(out_dir)]
    )
    assert rc == 0 and (out_dir / "trajectory.jsonl").exists()

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    demo_out = tmp_path / "demo_out"
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "demo_closed_loop.py"), "--offline-demo", "--output-dir", str(demo_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BLOCKED" in proc.stdout and "TRITON_UB_OVERFLOW" in proc.stdout
    assert (demo_out / "trajectory.jsonl").exists()
