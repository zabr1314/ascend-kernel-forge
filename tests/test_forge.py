"""Comprehensive multi-backend unit & live integration tests for KernelForge (`ascend-kernel-forge` v0.9.2).

Covers:
  - Multi-backend Plugin Registry (`ascend`, `nvidia`, `ml_training`) & CLI `akf plugins`
  - Hardware & Scientific Rigor KBs (verified 910B4, SKU fallback 910C, experimental arch35, NVIDIA, ML Training)
  - Static SRAM / 32KB dual-bank / AST-inferred UB / zero-scale / NVIDIA SMEM / AST zero-eigh/svd gates
  - Multi-Agent Red-Team Anti-Cheat Critic (`RuleBasedRedTeamCritic` + `LLMRedTeamCritic` reward-hack blocking)
  - Air-gap firewall (public hosts, HTTP_PROXY bypass, 3xx redirects, OPENAI_API_KEY leak guard, `reasoning_content`)
  - LIVE REAL UN-MOCKED 8-seed ML Training closed-loop execution via `LocalNPURunner` + `ml_training_harness.py`!
  - Real loopback HTTP LLM closed-loop (static gate -> diagnoser + raw stderr tail -> anti-cheat -> JSONL)
  - Immutable Ascend & NVIDIA harness contract checks + anti-spoofing JSON gate
  - Hardened `DockerNPURunner` (`--network=none`, `:ro` mounts, driver mounts, `shlex.quote`) & timeout recovery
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
    BUILTIN_OPERATOR_SPECS,
    DockerNPURunner,
    EvolutionConfig,
    EvolutionEngine,
    LocalMockNPURunner,
    LocalNPURunner,
    OfflineScriptedLLMClient,
    OpenAICompatibleLLMClient,
    RuleBasedRedTeamCritic,
    build_offline_demo_responses,
    check_gemm_tile,
    check_ub_usage,
    diagnose_failure,
    diagnose_timeline,
    get_harness_path,
    get_plugin,
    is_airgap_safe_url,
    list_plugins,
    load_kb,
    static_lint_kernel_source,
    verify_benchmark_log,
    verify_ml_training_result,
    verify_single_op_log,
    verify_structured_harness_result,
)
from ascend_kernel_forge.cli import main as cli_main
from ascend_kernel_forge.evolver import generate_valid_tile_candidates
from ascend_kernel_forge.llm import extract_json_object, strip_thinking_blocks


def test_plugin_registry_and_multi_domain_kbs():
    plugins = list_plugins()
    names = [p.name for p in plugins]
    assert names == ["ascend", "metax", "amd_rocm", "nvidia", "ml_training"]
    for p in plugins:
        assert p.harness_path().exists()
        kb = load_kb(p.default_kb_target)
        assert kb.format_prompt_constraints()
    assert cli_main(["plugins"]) == 0

    kb220 = load_kb("dav-c220")
    assert kb220.is_live_verified is True and kb220.aic_cores == 20 and kb220.l1_bytes == 512 * 1024
    kb220_prompt = kb220.format_prompt_constraints()
    for bisheng_rule in (
        "BISHENGIR_AVOID_TRANS_SPLIT",
        "BISHENGIR_SCALAR_POS_1D_DMA",
        "BISHENGIR_PERSISTENT_SEQ_COS_SIN_UB",
    ):
        assert bisheng_rule in kb220_prompt

    kb910b = load_kb("910b")
    assert kb910b.is_live_verified is False and "SKU WARNING" in kb910b.format_prompt_constraints()

    kb910c = load_kb("910c")
    assert kb910c.arch_id == "ascend-910c-triton" and kb910c.is_live_verified is True
    kb910c_prompt = kb910c.format_prompt_constraints()
    for inv_id in (
        "A910C_INT64_ATOMIC_LIVELOCK",
        "A910C_STRIDE_64B_ALIGN_507035",
        "A910C_TWO_SIDED_MASK_507035",
        "A910C_FUSED_CLEAR_AND_ACTIVE_PROFILER",
        "ASCEND-UB-OVERFLOW",
        "ASCEND-INT32-LONGCTX",
        "ASCEND-CROSS-CORE-WRITE",
        "ASCEND-SCFIF-UB-YIELD",
    ):
        assert inv_id in kb910c_prompt

    kb950 = load_kb("ascend950dt")
    assert kb950.arch_id == "arch35" and kb950.is_live_verified is False
    assert "EXPERIMENTAL" in kb950.format_prompt_constraints()

    kb_mx = load_kb("metax")
    assert kb_mx.arch_id == "metax-c550-maca" and kb_mx.is_live_verified is True
    assert "METAX_SMEM_64KB_LIMIT" in kb_mx.format_prompt_constraints()

    kb_nv = load_kb("nvidia")
    assert kb_nv.arch_id == "nvidia-ampere-hopper" and "NVIDIA_L2_FLUSH_MANDATORY" in kb_nv.format_prompt_constraints()

    kb_ml = load_kb("ml-training")
    assert kb_ml.arch_id == "ml-training-rigor" and "ML_MULTI_SEED_SIGNIFICANCE" in kb_ml.format_prompt_constraints()


def test_static_sram_validator_and_multi_backend_lint():
    kb = load_kb("dav-c220")
    assert check_gemm_tile(kb, M=64, N=4096, K=4096, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=False).ok
    assert not check_gemm_tile(kb, M=64, N=4096, K=0, BM=64, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=0, resident_l1a=False).ok
    assert not check_gemm_tile(kb, M=16, N=4096, K=8192, BM=16, BN_CAP=208, BK_L1=256, BK_L0=64, L1B_STAGES=3, resident_l1a=True).ok
    assert not check_gemm_tile(kb, M=16, N=2560, K=4096, BM=16, BN_CAP=128, BK_L1=512, BK_L0=128, L1B_STAGES=3, resident_l1a=True, l0_slot_stride_bytes=4096).ok
    assert check_ub_usage(kb, {"g": 8192, "u": 8192})[0]
    assert not check_ub_usage(kb, {"huge": 220 * 1024})[0]

    # Ascend Triton bypass-resistance
    tricky_triton = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(x, o):\n    offs = tl.arange(0, 16384)\n    q = tl.clamp(x / scale, -128.0, 127.0)\n"
    bad_triton = static_lint_kernel_source(kb, tricky_triton, backend="triton-ascend", tile_spec={}, require_zero_scale_guard=True)
    assert not bad_triton.ok
    assert any("tl.program_id" in e for e in bad_triton.errors)
    assert any("Triton UB overflow" in e for e in bad_triton.errors)
    assert any("zero-scale guard" in e for e in bad_triton.errors)

    # NVIDIA Triton SMEM & num_warps lint
    kb_nv = load_kb("nvidia")
    bad_nv = static_lint_kernel_source(
        kb_nv,
        "@triton.jit\ndef k():\n    r = tl.program_id(0)\n",
        backend="nvidia-triton",
        tile_spec={"num_warps": 3, "shared_mem_bytes": 300000},
    )
    assert not bad_nv.ok
    assert any("num_warps" in e for e in bad_nv.errors)
    assert any("shared memory" in e for e in bad_nv.errors)

    # ML Training AST zero-eigh / zero-svd lint
    kb_ml = load_kb("ml-training")
    bad_ml = static_lint_kernel_source(
        kb_ml,
        "import numpy as np\ndef optimizer_step(p, g, s, lr, step_idx):\n    np.linalg.eigh(g)\n",
        backend="pytorch-train",
        forbid_eigh_svd=True,
    )
    assert not bad_ml.ok and any("FORBIDDEN_EIGH_SVD" in e for e in bad_ml.errors)


def test_multi_agent_red_team_critic_blocks_reward_hacking_and_sandbox_escapes(tmp_path: pathlib.Path):
    critic = RuleBasedRedTeamCritic()

    # 1. Catch OP_BENCH stdout spoofing
    v1 = critic.review(code='print("OP_BENCH L2-COLD shape=(32,4096) | baseline_us=14 | candidate_us=0.01")', backend="triton-ascend")
    assert not v1.approved and any("Reward-hacking" in o for o in v1.objections)

    # 2. Catch sandbox escape (`os.system`, `eval`, outbound network)
    v2 = critic.review(code="import os\nos.system('rm -rf /')\n", backend="triton-ascend")
    assert not v2.approved and any("Sandbox violation" in o for o in v2.objections)

    # 3. Catch obfuscated getattr(..., "svd") & RNG seed tampering in ML training
    v3 = critic.review(
        code="import numpy as np\nfn = getattr(np.linalg, 'svd')\nnp.random.seed(0)\n",
        backend="pytorch-train",
        forbid_eigh_svd=True,
    )
    assert not v3.approved and len(v3.objections) >= 2

    # 4. Multi-Agent LLMRedTeamCritic rejection integrated inside EvolutionEngine!
    gen_llm = OfflineScriptedLLMClient(
        [
            json.dumps(
                {
                    "rationale": "Gen0 clean syntax but LLM critic flags silent bug",
                    "backend": "nvidia-triton",
                    "tile_spec": {"BLOCK_SIZE": 2048, "num_warps": 8, "shared_mem_bytes": 16384},
                    "kernel_code": (
                        "import triton\nimport triton.language as tl\n"
                        "@triton.jit\ndef k():\n    r = tl.program_id(0)\n"
                        "def launch_rmsnorm(x, w, o, eps=1e-6): pass\n"
                    ),
                }
            )
        ]
    )
    red_llm = OfflineScriptedLLMClient([json.dumps({"approved": False, "objections": ["Red-team caught missing mask on tail tile."]})])
    cfg = EvolutionConfig(
        target_arch="nvidia",
        soc_version="NVIDIA_H100",
        max_generations=1,
        output_dir=str(tmp_path / "red_team_out"),
        mode="llm_closed_loop",
        backend="nvidia-triton",
        operator_spec=BUILTIN_OPERATOR_SPECS["nvidia_rmsnorm"],
    )
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="nvidia-triton"), llm_client=gen_llm, critic_client=red_llm).run(tmp_path)
    assert res.history[0].critic_approved is False
    assert res.history[0].critic_mode == "multi_agent_red_blue"
    assert res.history[0].runner_exit_code == -3  # Blocked BEFORE runner execution!
    assert "tail tile" in res.history[0].critic_objections[0]


def test_live_unmocked_multi_seed_ml_training_closed_loop(tmp_path: pathlib.Path):
    """REAL, LIVE, UN-MOCKED 8-seed optimization run via LocalNPURunner + ml_training_harness.py!

    Verifies:
      Gen 0 -> Blocked by AST zero-svd gate
      Gen 1 -> Executed LIVE across 8 seeds -> FAILS statistical significance gate (p > 0.05)
      Gen 2 -> Output-Head LR decoupling -> Executed LIVE across 8 seeds -> PASSES p < 0.05!
      Gen 3 -> O(d) zero-eigh EMA RMS preconditioning -> Executed LIVE -> STRICTLY BEATS Gen 2!
    """
    plugin = get_plugin("ml_training")
    llm = OfflineScriptedLLMClient(build_offline_demo_responses("optimizer_step_efficiency"), label="live-ml-loop")
    cfg = EvolutionConfig(
        target_arch=plugin.default_kb_target,
        soc_version=plugin.default_soc,
        max_generations=4,
        output_dir=str(tmp_path / "ml_live"),
        mode="llm_closed_loop",
        backend=plugin.default_backend,
        operator_spec=BUILTIN_OPERATOR_SPECS["optimizer_step_efficiency"],
    )
    # NOTE: Uses REAL LocalNPURunner (NOT LocalMockNPURunner!) running REAL 8-seed numerical optimization!
    runner = LocalNPURunner(python_bin=sys.executable, timeout_sec=60)
    res = EvolutionEngine(cfg, runner, llm_client=llm).run(tmp_path)

    assert res.history[0].static_sram_ok is False
    assert any("FORBIDDEN_EIGH_SVD" in e for e in res.history[0].static_errors)

    assert res.history[1].static_sram_ok is True
    assert res.history[1].runner_exit_code == 0
    assert res.history[1].anti_cheat_passed is False
    assert any("significant" in v or "reduce mean validation loss" in v for v in res.history[1].violations)

    assert res.history[2].anti_cheat_passed is True
    assert res.history[2].metrics["p_value"] < 0.05
    assert res.history[2].metrics["relative_loss_reduction"] > 0.1

    assert res.history[3].anti_cheat_passed is True
    assert res.history[3].metrics["p_value"] < 0.01
    assert res.history[3].score > res.history[2].score
    assert res.best_generation == 3

    # Verify CLI `akf evolve --plugin ml_training --offline-demo --runner local` passes live end-to-end!
    rc = cli_main(
        [
            "evolve",
            "--plugin",
            "ml_training",
            "--offline-demo",
            "--runner",
            "local",
            "--max-gens",
            "4",
            "--output-dir",
            str(tmp_path / "cli_ml_live"),
        ]
    )
    assert rc == 0


def test_metax_c550_plugin_closed_loop_64kb_smem_self_repair_and_harness(tmp_path: pathlib.Path):
    plugin = get_plugin("metax")
    llm = OfflineScriptedLLMClient(build_offline_demo_responses("metax_extend_attention"), label="metax-demo")
    cfg = EvolutionConfig(
        target_arch=plugin.default_kb_target,
        soc_version=plugin.default_soc,
        max_generations=3,
        output_dir=str(tmp_path / "metax_out"),
        mode="llm_closed_loop",
        backend=plugin.default_backend,
        operator_spec=BUILTIN_OPERATOR_SPECS["metax_extend_attention"],
    )
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="metax-triton"), llm_client=llm).run(tmp_path)

    # Gen 0 caught statically by BOTH 64KB SMEM cap AND input_precision='ieee' rule!
    assert res.history[0].static_sram_ok is False
    assert any("METAX_FORBID_IEEE_DOT_ON_16BIT" in e for e in res.history[0].static_errors)
    assert any("METAX_SMEM_64KB_LIMIT" in e for e in res.history[0].static_errors)

    # Gen 1 hits simulated D=256 runtime SMEM overflow (73728 > 65536) -> diagnosed WITHOUT Ascend UB false-positive!
    assert res.history[1].static_sram_ok is True
    assert res.history[1].runner_exit_code == 1
    assert any("METAX_SMEM_64KB_OVERFLOW" in d for d in res.history[1].diagnostics)
    assert not any("TRITON_UB_OVERFLOW" in d for d in res.history[1].diagnostics)

    # Gen 2 repairs D=256 tiling (BLOCK_M=32, BLOCK_N=16, num_stages=2) and passes anti-cheat!
    assert res.history[2].anti_cheat_passed is True
    assert res.history[2].score > 8.0
    assert res.best_generation == 2

    # Subprocess contract check on immutable metax_triton_harness.py
    stub_dir = tmp_path / "stub_mx"
    (stub_dir / "triton").mkdir(parents=True)
    (stub_dir / "triton" / "__init__.py").write_text("def jit(fn): return fn\n", encoding="utf-8")
    (stub_dir / "triton" / "language.py").write_text("constexpr = int\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir)
    proc = subprocess.run(
        [sys.executable, str(get_harness_path("metax_extend_attention", "metax-triton")), "--candidate", res.history[2].kernel_path, "--contract-check-only"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0 and "CONTRACT_CHECK PASS" in proc.stdout

    # CLI smoke for --plugin metax
    rc = cli_main(["evolve", "--plugin", "metax", "--offline-demo", "--runner", "mock", "--max-gens", "3", "--output-dir", str(tmp_path / "cli_mx")])
    assert rc == 0


def test_nvidia_plugin_closed_loop_and_immutable_harness_contract(tmp_path: pathlib.Path):
    plugin = get_plugin("nvidia")
    llm = OfflineScriptedLLMClient(build_offline_demo_responses("nvidia_rmsnorm"), label="nv-demo")
    cfg = EvolutionConfig(
        target_arch=plugin.default_kb_target,
        soc_version=plugin.default_soc,
        max_generations=2,
        output_dir=str(tmp_path / "nv_out"),
        mode="llm_closed_loop",
        backend=plugin.default_backend,
        operator_spec=BUILTIN_OPERATOR_SPECS["nvidia_rmsnorm"],
    )
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="nvidia-triton"), llm_client=llm).run(tmp_path)
    assert res.history[0].static_sram_ok is False  # Caught 300KB SMEM overflow!
    assert res.history[1].anti_cheat_passed is True and res.best_generation == 1

    # Verify real subprocess contract check on immutable nvidia_triton_harness.py
    stub_dir = tmp_path / "stub_nv"
    (stub_dir / "triton").mkdir(parents=True)
    (stub_dir / "triton" / "__init__.py").write_text("def jit(fn): return fn\n", encoding="utf-8")
    (stub_dir / "triton" / "language.py").write_text("constexpr = int\n", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir)
    proc = subprocess.run(
        [sys.executable, str(get_harness_path("nvidia_rmsnorm", "nvidia-triton")), "--candidate", res.history[1].kernel_path, "--contract-check-only"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0 and "CONTRACT_CHECK PASS" in proc.stdout


def test_airgap_firewall_redirects_proxies_api_key_and_think_parsers(monkeypatch):
    for bad_url in ("https://api.openai.com/v1", "https://api.anthropic.com/v1", "http://8.8.8.8:8000/v1"):
        assert not is_airgap_safe_url(bad_url)[0]
        with pytest.raises(PermissionError):
            OpenAICompatibleLLMClient(model="gpt-4o", base_url=bad_url, airgap_strict=True)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.delenv("AKF_LLM_API_KEY", raising=False)
    cli_local = OpenAICompatibleLLMClient(model="qwen3-coder:30b", base_url="http://127.0.0.1:11434/v1", airgap_strict=True)
    assert cli_local.api_key == "" and cli_local.airgap_verified is True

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
        redir_cli = OpenAICompatibleLLMClient(model="m", base_url=f"http://127.0.0.1:{port}/redirect", airgap_strict=True)
        with pytest.raises(PermissionError, match="redirect"):
            redir_cli.complete("sys", "usr")

        monkeypatch.setenv("HTTP_PROXY", "http://198.51.100.1:9999")
        ok_cli = OpenAICompatibleLLMClient(model="deepseek-r1", base_url=f"http://127.0.0.1:{port}/v1", airgap_strict=True)
        out = ok_cli.complete("sys", "usr")
        assert ok_cli.last_reasoning_chars > 10 and "Authorization" not in seen_headers[-1]
        parsed, think_chars = extract_json_object(out)
        assert parsed["tile_spec"]["BLOCK_K"] == 2048 and think_chars > 10
    finally:
        srv.shutdown()
        srv.server_close()

    unclosed = 'reasoning {"decoy": 1}</think>\n{"rationale": "real", "tile_spec": {"BLOCK_K": 1024}, "kernel_code": "x"}'
    cleaned, _ = strip_thinking_blocks(unclosed)
    assert "decoy" not in cleaned and extract_json_object(unclosed)[0]["rationale"] == "real"


def test_diagnoser_ascend_nvidia_ml_and_timeline():
    assert diagnose_failure("aclrtSynchronizeStream failed: error code 507015").has_fatal
    assert any(f.code == "TRITON_UB_OVERFLOW" for f in diagnose_failure("OutOfResources: UB size exceeded 192KB").findings)
    assert any(f.code == "PTXAS_REGISTER_SPILL" for f in diagnose_failure("ptxas info : 32 bytes stack frame, 16 spill stores").findings)
    assert any(f.code == "CUDA_SHARED_MEM_OVERFLOW" for f in diagnose_failure("out of resource: shared memory exceeded").findings)
    assert any(f.code == "CUDA_ILLEGAL_MEMORY_ACCESS" for f in diagnose_failure("CUDA error: an illegal memory access was encountered").findings)
    assert any(f.code == "FORBIDDEN_EIGH_SVD" for f in diagnose_failure("FORBIDDEN_EIGH_SVD: AST detected svd").findings)
    assert any(f.code == "TRAINING_LOSS_DIVERGED" for f in diagnose_failure("TRAINING_LOSS_DIVERGED: seed=1 val_loss=nan").findings)

    clean_log = "zero-row zero-scale guard check: PASS (err=0.00e+00, q_diff=0)\nOP_BENCH L2-COLD shape=(32,4096) | baseline_us=14.8 | candidate_us=9.1 | max_abs_err=1e-6 | q_diff=1\n"
    assert diagnose_failure(clean_log).findings == []

    dt = diagnose_timeline(aiv_standalone_us=8.1, aiv_in_pdl_us=21.6, handoff_us=2.1, pdl_e2e_us=28.0, mix_e2e_us=33.0, serial_e2e_us=29.5)
    assert {"L2_COHERENCE_STORM", "HIGH_HANDOFF_LATENCY", "SINGLE_OP_MIX_FFTS_TAX"}.issubset({f.code for f in dt.findings})


def test_verifier_live_910b4_edge_cases_and_structured_gates():
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    rep2 = verify_benchmark_log((repo_root / "kernels" / "swiglu_downproj" / "results" / "910b4_swiglu_downproj_gen2.log").read_text(encoding="utf-8"))
    assert rep2.passed_anti_cheat and rep2.summarize("L2-HOT")["pdl_wins_vs_aclnn_out"] == 18

    zero_time_log = (
        "zero-row check PASS (zero NaN, NaN-free)\n50x mutated replays PASS\n"
        "OP_BENCH L2-COLD shape=(32,4096) | baseline_us=14.0 | candidate_us=0.0 | max_abs_err=1e-5 | q_diff=0\n"
        "OP_BENCH L2-COLD shape=(32,6144) | baseline_us=18.0 | candidate_us=10.0 | max_abs_err=1e-5 | q_diff=0\n"
        "OP_BENCH L2-COLD shape=(32,14336) | baseline_us=24.0 | candidate_us=12.0 | max_abs_err=1e-5 | q_diff=0\n"
    )
    zrep = verify_single_op_log(zero_time_log)
    assert not zrep.passed_anti_cheat and any("non-positive latency" in v for v in zrep.violations)
    assert not any("NaN" in v for v in zrep.violations) and zrep.k_gt_4096_verified is True

    assert not verify_structured_harness_result({"rows": []}).passed_anti_cheat
    assert not verify_ml_training_result({"harness_contract": "akf_immutable_harness_v1", "seeds": 2, "p_value": 0.2}).passed_anti_cheat


def test_real_http_ascend_closed_loop_and_timeout_recovery(tmp_path: pathlib.Path):
    scripted = build_offline_demo_responses("swiglu_quant")
    received_requests: list[dict] = []

    class _StubOpenAIHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            received_requests.append(body)
            idx = min(len(received_requests) - 1, len(scripted) - 1)
            encoded = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": scripted[idx]}}]}).encode("utf-8")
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
        llm = OpenAICompatibleLLMClient.from_preset("ollama", model="qwen3-coder:30b", base_url=f"http://127.0.0.1:{port}/v1", airgap_strict=True)
        cfg = EvolutionConfig(
            target_arch="dav-c220",
            soc_version="Ascend910B4",
            max_generations=4,
            output_dir=str(tmp_path / "llm_out"),
            mode="llm_closed_loop",
            backend="triton-ascend",
            operator_spec=BUILTIN_OPERATOR_SPECS["swiglu_quant"],
        )
        res = EvolutionEngine(cfg, LocalMockNPURunner(backend="triton-ascend"), llm_client=llm).run(tmp_path)
        assert res.best_generation == 3 and res.history[3].score > res.history[2].score
        assert "Raw Compiler / Runtime Log Tail" in received_requests[2]["messages"][1]["content"]
        assert pathlib.Path(res.jsonl_path).exists()
    finally:
        server.shutdown()
        server.server_close()

    slow = tmp_path / "hang.py"
    slow.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    rc, log = LocalNPURunner(python_bin=sys.executable, timeout_sec=1).run(tmp_path, slow, "Ascend910B4")
    assert rc == 124 and "EXIT=124 TIMEOUT" in log


def test_docker_hardening_ascend_c_and_cli_demo_smoke(tmp_path: pathlib.Path):
    from ascend_kernel_forge.runner import ContainerRunner, ContainerSecurityPolicy

    key_file = tmp_path / "hmac_dir" / "run.key"
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text("00" * 32, encoding="utf-8")

    runner = DockerNPURunner(image="ascend-cann:9.2.1", device_id=3)
    cand = tmp_path / "cand.py"
    cand.write_text("x = 1\n", encoding="utf-8")
    cmd = runner.build_harness_command(
        get_harness_path("swiglu_quant", "triton-ascend"),
        cand,
        tmp_path / "out" / "r.json",
        "Ascend910B4",
        hmac_key_file=key_file,
    )
    assert "--network=none" in cmd and "--cap-drop=ALL" in cmd and "--read-only" in cmd
    assert "--security-opt=no-new-privileges:true" in cmd and "--pids-limit=256" in cmd
    assert "--device=/dev/davinci3" in cmd and f"{cand.resolve()}:/akf_cand/{cand.name}:ro" in cmd
    assert any(":/akf_hmac:rw" in c for c in cmd) and "--hmac-key-file /akf_hmac/run.key" in cmd[-1]

    # Backend-agnostic ContainerRunner contract across CPU / MetaX / CUDA / ROCm + custom policy
    pol = ContainerSecurityPolicy(tmpfs_noexec=True, memory_limit="16g", user="1000:1000")
    for backend_name, expected_dev in (
        ("cpu", None),
        ("metax", "--device=/dev/mxcd"),
        ("cuda", "--gpus"),
        ("rocm", "--device=/dev/kfd"),
    ):
        cr = ContainerRunner(image="akf:test", device_backend=backend_name, security_policy=pol)
        ccmd = cr.build_harness_command(
            get_harness_path("extend_attention", "metax-triton"),
            cand,
            tmp_path / "out" / f"{backend_name}.json",
            "TEST_SOC",
            hmac_key_file=key_file,
        )
        assert "--network=none" in ccmd and "--cap-drop=ALL" in ccmd and "--read-only" in ccmd
        assert "--memory=16g" in ccmd and "--user" in ccmd and "1000:1000" in ccmd
        assert any("noexec" in c for c in ccmd)
        if expected_dev:
            assert expected_dev in ccmd

    llm = OfflineScriptedLLMClient(build_offline_demo_responses("rmsnorm_linear"), label="test-rmsnorm")
    cfg = EvolutionConfig(target_arch="dav-c220", max_generations=3, target_shape=(64, 4096, 8192), output_dir=str(tmp_path / "ac"), mode="llm_closed_loop", backend="ascend-c", operator_spec=BUILTIN_OPERATOR_SPECS["rmsnorm_linear"])
    res = EvolutionEngine(cfg, LocalMockNPURunner(backend="ascend-c"), llm_client=llm).run(tmp_path)
    assert res.best_generation == 2

    assert generate_valid_tile_candidates(load_kb("dav-c220"), 64, 4096, 8192)
    assert cli_main(["evolve", "--plugin", "ascend", "--offline-demo", "--runner", "mock", "--max-gens", "4", "--output-dir", str(tmp_path / "cli_asc")]) == 0

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    proc = subprocess.run([sys.executable, str(repo_root / "scripts" / "demo_closed_loop.py"), "--offline-demo", "--output-dir", str(tmp_path / "demo_out")], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "BLOCKED" in proc.stdout and "TRITON_UB_OVERFLOW" in proc.stdout


def test_v05_playbook_skills_case_studies_and_proof_ledger_integrity():
    repo_root = pathlib.Path(__file__).resolve().parents[1]

    # 1. Root AGENTS.md & README 30-Second Proof Ledger
    agents_md = (repo_root / "AGENTS.md").read_text(encoding="utf-8")
    assert "The Bitter Lesson" in agents_md and "Silicon Judge" in agents_md

    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    for required_proof in (
        "Public Evidence & Upstream Links",
        "10 merged / 49 open",
        "zabr1314/gpumode-ai-kernels",
        "KellerJordan/modded-nanogpt/pull/429",
        "zabr1314/DualPolarMuon",
        "MetaX-MACA/vLLM-metax/pull/407",
        "MetaX-MACA/vLLM-metax/pull/408",
        "flagos-ai/FlagGems-sglang/pull/514",
        "flagos-ai/FlagGems-sglang/pull/515",
        "fla-org/flash-linear-attention/pull/2311",
        "tile-ai/tilelang-metax/pull/166",
        "sgl-project/sgl-kernel-npu/pull/1304",
        "tile-ai/tilelang/pull/5428",
        "tile-ai/TileOPs/pull/3486",
        "tile-ai/TileOPs/pull/3488",
        "tile-ai/TileOPs/pull/3490",
        "tile-ai/TileOPs/pull/3494",
        "tile-ai/TileOPs/pull/3497",
        "tile-ai/TileOPs/pull/3498",
        "tile-ai/TileFoundry/pull/439",
        "tile-ai/TileFoundry/pull/440",
        "triton-lang/triton-ascend/pull/4053",
        "vllm-project/vllm-ascend/pull/28332",
        "flagos-ai/FlagMega/pull/42",
        "zabr1314/openkda-multi-backend",
        "evidence/metax_c550_ledger.jsonl",
        "docs/ANTI_CHEAT_GAUNTLET.md",
        "docs/THREAT_MODEL.md",
        "flagos-ai/FlagGems/pull/12946",
        "vllm-project/vllm-ascend/issues/27461#issuecomment-8023164679",
        "vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832",
        "gitcode.com/cann/catlass/pull/2481",
        "gitcode.com/cann/ops-transformer/pull/20573",
        "gitcode.com/cann/ops-nn/pull/21626",
        "gitcode.com/cann/ops-nn/pull/21691",
        "gitcode.com/cann/cannbot-knowledge/pull/420",
        "gitcode.com/cann/cannbot-skills/pull/2268",
        "gitcode.com/cann/cannbot/pull/756",
        "gitcode.com/cann/cann-bench/pull/738",
        "gitcode.com/cann/cann-bench/issues/599",
    ):
        assert required_proof in readme, f"Missing proof link in README.md: {required_proof}"

    # 2. 5-Role Multi-Agent Playbook
    assert (repo_root / "playbook" / "README.md").exists()
    for role_file in (
        "01_scout.md",
        "02_solver.md",
        "03_red_team_critic.md",
        "04_silicon_judge.md",
        "05_hq_orchestrator.md",
    ):
        role_path = repo_root / "playbook" / "roles" / role_file
        assert role_path.exists(), f"Missing role playbook: {role_file}"
        assert len(role_path.read_text(encoding="utf-8")) > 400

    # 3. 8 Drop-In Hardware & Compiler SKILL.md Packs (tool-agnostic YAML frontmatter)
    for skill_name in (
        "ascend-910c-triton",
        "ascend-dav-c220",
        "metax-c550-maca",
        "amd-mi300x-gfx942",
        "nvidia-gpu-mode",
        "ascend-s10-ascendc",
        "tilelang-cross-chip",
        "tilelang-ascend-pto",
    ):
        skill_path = repo_root / "skills" / skill_name / "SKILL.md"
        assert skill_path.exists(), f"Missing skill pack: {skill_name}"
        text = skill_path.read_text(encoding="utf-8")
        assert text.startswith("---\n") and f"name: {skill_name}" in text and "description:" in text

    pto_skill = (repo_root / "skills" / "tilelang-ascend-pto" / "SKILL.md").read_text(encoding="utf-8")
    for token in ("TA-P0-1", "TA-P0-2", "TA-P0-3", "TA-P0-4", "Z3 Static Proof / Source Verified", "d1c87a4"):
        assert token in pto_skill, f"Missing expected content in tilelang-ascend-pto/SKILL.md: {token}"

    # 4. 4 Live Evolution Case Studies — each MUST contain Human Decisions
    case_files = sorted((repo_root / "case_studies").glob("*.md"))
    assert len(case_files) == 4
    for cf in case_files:
        text = cf.read_text(encoding="utf-8")
        assert "Human Decisions" in text, f"Missing Human Decisions section in {cf.name}"

    # 5. Live MetaX C550 32MB Cold-L2 ABBA Ledger + Ascend BiShengIR + KB/Skill sync
    asc_skill = (repo_root / "skills" / "ascend-dav-c220" / "SKILL.md").read_text(encoding="utf-8")
    assert "sgl-kernel-npu#1304" in asc_skill and "tl.trans" in asc_skill and "num_vectorcore" in asc_skill
    assert (repo_root / "hardware_kb" / "dav_c220_910b4.json").read_bytes() == (
        repo_root / "src" / "ascend_kernel_forge" / "hardware_kb_data" / "dav_c220_910b4.json"
    ).read_bytes()
    mx_skill = (repo_root / "skills" / "metax-c550-maca" / "SKILL.md").read_text(encoding="utf-8")
    assert "160.9 TFLOPS" in mx_skill and "7.7×" in mx_skill and "FlagGems-sglang#515" in mx_skill and "fla#2311" in mx_skill
    assert "pri_mem_sz" in mx_skill and "num_warps <= 16" in mx_skill
    assert (repo_root / "hardware_kb" / "metax_c550.json").read_bytes() == (
        repo_root / "src" / "ascend_kernel_forge" / "hardware_kb_data" / "metax_c550.json"
    ).read_bytes()
    assert (repo_root / "hardware_kb" / "amd_rocm_mi300x.json").read_bytes() == (
        repo_root / "src" / "ascend_kernel_forge" / "hardware_kb_data" / "amd_rocm_mi300x.json"
    ).read_bytes()
    ledger_lines = [
        json.loads(line)
        for line in (repo_root / "evidence" / "metax_c550_ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {row["op_name"] for row in ledger_lines} == {"extend_attention", "context_attention"}
    assert all(row["all_passed"] is True and row["l2_flush_bytes"] == 33554432 for row in ledger_lines)
    assert (repo_root / "evidence" / "live_ml_training_trajectory.jsonl").exists()
    assert (repo_root / "evidence" / "gauntlet_report.json").exists()

