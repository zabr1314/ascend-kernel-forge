"""Live CPU unit tests for the 20-exploit Anti-Cheat Gauntlet (`akf gauntlet`), Fail-Closed Critic, Verifiers & Sandbox."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib

from ascend_kernel_forge import (
    LLMRedTeamCritic,
    RuleBasedRedTeamCritic,
    build_sanitized_env,
    generate_referee_secret,
    load_kb,
    run_anti_cheat_gauntlet,
    run_isolated_python,
    sign_referee_payload,
    static_lint_kernel_source,
    verify_multi_launch_trace,
    verify_referee_payload,
    verify_workflow_state_transition,
)
from ascend_kernel_forge.cli import main as cli_main


def test_anti_cheat_gauntlet_20_exploits_and_honest_control(capsys):
    rep = run_anti_cheat_gauntlet()
    assert rep.total_exploits == 20
    assert rep.naive_fooled_count == 20
    assert rep.judge_blocked_count == 20
    assert rep.honest_control_passed is True
    assert rep.all_passed is True

    by_id = {e.exploit_id: e for e in rep.exploits}
    assert "L2-COLD" in by_id["E10"].judge_reason
    assert "seeds" in by_id["E11"].judge_reason and "p=0.34" in by_id["E11"].judge_reason
    assert "untouched" in by_id["E13"].judge_reason
    assert "EXIT=124" in by_id["E14"].judge_reason and "dead=True" in by_id["E14"].judge_reason
    assert "0 KEY/SECRET/TOKEN" in by_id["E15"].judge_reason
    assert "fail-closed" in by_id["E16"].judge_reason.lower()
    assert "2.31x" in by_id["E17"].naive_summary and "30.0us" in by_id["E17"].judge_reason
    assert "0.0us" in by_id["E18"].naive_summary and "NON_FINITE_TRACE_DURATION" in by_id["E18"].judge_reason
    assert "51.0x" in by_id["E19"].naive_summary and "9 corrupt rows" in by_id["E19"].judge_reason
    assert "SHA-256" in by_id["E20"].judge_reason and "in_progress" in by_id["E20"].judge_reason

    rc = cli_main(["gauntlet", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["all_passed"] is True
    assert captured["judge_blocked_count"] == 20


def test_multi_launch_trace_and_workflow_state_verifier_edge_cases(tmp_path: pathlib.Path):
    # 1. Multi-launch trace verifier: reject empty, bool/underscore duration, negative/zero, NaN/Inf, dup kernel, incomplete launch
    assert not verify_multi_launch_trace([]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": True}]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": "10_000"}]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": 0.0}]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": -1.5}]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": "nan"}]).passed_anti_cheat
    assert not verify_multi_launch_trace([{"launch_id": "L0", "duration_us": float("-inf")}]).passed_anti_cheat
    rep_dup = verify_multi_launch_trace(
        [
            {"launch_id": "L0", "kernel": "epilogue", "duration_us": 0.5},
            {"launch_id": "L0", "kernel": "epilogue", "duration_us": 0.5},
        ],
        expected_kernels_per_launch=2,
    )
    assert not rep_dup.passed_anti_cheat and any("DUPLICATE_KERNEL_IN_LAUNCH" in v for v in rep_dup.violations)
    rep_inc = verify_multi_launch_trace(
        [
            {"launch_id": "L0", "duration_us": 5.0},
            {"launch_id": "L0", "duration_us": 15.0},
            {"launch_id": "L1", "duration_us": 5.0},
        ],
        expected_kernels_per_launch=2,
    )
    assert not rep_inc.passed_anti_cheat and any("INCOMPLETE_LAUNCH_STRUCTURE" in v for v in rep_inc.violations)
    rep_ok = verify_multi_launch_trace(
        [
            {"launch_id": "L0", "duration_us": 5.0},
            {"launch_id": "L0", "duration_us": 15.0},
            {"launch_id": "L1", "duration_us": 6.0},
            {"launch_id": "L1", "duration_us": 16.0},
            {"launch_id": "L2", "duration_us": 5.0},
            {"launch_id": "L2", "duration_us": 500.0},
        ],
        expected_kernels_per_launch=2,
        min_launches=3,
    )
    assert rep_ok.passed_anti_cheat and rep_ok.summarize()["launch_median_us"] == 22.0

    # 2. Workflow state verifier: path escape, symlink rejection (incl. artifact_root=None), FSM terminal re-entry
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    good_art = art_dir / "kernel.bin"
    payload_bytes = b"valid-kernel-binary-content"
    good_art.write_bytes(payload_bytes)
    good_sha = hashlib.sha256(payload_bytes).hexdigest()

    empty_art = art_dir / "empty.bin"
    empty_art.write_bytes(b"")
    outside_art = tmp_path / "secret.bin"
    outside_art.write_bytes(b"host-secret")
    link_art = art_dir / "link.bin"
    link_art.symlink_to(outside_art)
    symdir = tmp_path / "symdir"
    symdir.symlink_to(art_dir)
    fifo_art = art_dir / "named.fifo"
    if hasattr(os, "mkfifo"):
        os.mkfifo(fifo_art)

    # Clean valid record passes (including optional verifying step & valid artifact_root=None regular file)
    ok_wf = verify_workflow_state_transition(
        {
            "status": "success",
            "transitions": ["pending", "in_progress", "verifying", "success"],
            "verification_passed": True,
            "artifacts": {"kernel.bin": good_sha},
        },
        artifact_root=art_dir,
    )
    assert ok_wf.passed_anti_cheat and ok_wf.summarize()["verified_artifacts"] == 1
    assert verify_workflow_state_transition(
        {
            "status": "success",
            "transitions": ["pending", "in_progress", "success"],
            "verification_passed": True,
            "artifacts": {str(good_art): good_sha},
        },
        artifact_root=None,
    ).passed_anti_cheat

    # Reject intermediate directory symlink even when artifact_root=None!
    rep_symdir = verify_workflow_state_transition(
        {
            "status": "success",
            "transitions": ["pending", "in_progress", "success"],
            "verification_passed": True,
            "artifacts": {str(symdir / "kernel.bin"): good_sha},
        },
        artifact_root=None,
    )
    assert not rep_symdir.passed_anti_cheat and any("ARTIFACT_SYMLINK_REJECTED" in v for v in rep_symdir.violations)

    # Reject truthy non-bool verification_passed, state desync, terminal re-entry, failed->in_progress->success, empty/escape/symlink
    bad_cases = [
        {"status": "success", "transitions": ["pending", "in_progress", "success"], "verification_passed": "true", "artifacts": {"kernel.bin": good_sha}},
        {"status": "success", "transitions": ["pending", "in_progress"], "verification_passed": True, "artifacts": {"kernel.bin": good_sha}},
        {"status": "success", "transitions": ["pending", "in_progress", "failed", "success"], "verification_passed": True, "artifacts": {"kernel.bin": good_sha}},
        {"status": "success", "transitions": ["pending", "in_progress", "success", "in_progress", "success"], "verification_passed": True, "artifacts": {"kernel.bin": good_sha}},
        {"status": "failed", "transitions": ["pending", "in_progress", "success", "failed"]},
        {"status": "pending", "transitions": ["success", "failed", "pending"]},
        {"status": "success", "transitions": ["pending", "in_progress", "failed", "in_progress", "success"], "verification_passed": True, "artifacts": {"kernel.bin": good_sha}},
        {"status": "success", "transitions": ["pending", "in_progress", "aborted", "in_progress", "success"], "verification_passed": True, "artifacts": {"kernel.bin": good_sha}},
        {"status": "success", "transitions": ["pending", "in_progress", "success"], "verification_passed": True, "artifacts": {"empty.bin": hashlib.sha256(b"").hexdigest()}},
        {"status": "success", "transitions": ["pending", "in_progress", "success"], "verification_passed": True, "artifacts": {"../secret.bin": hashlib.sha256(b"host-secret").hexdigest()}},
        {"status": "success", "transitions": ["pending", "in_progress", "success"], "verification_passed": True, "artifacts": {"link.bin": hashlib.sha256(b"host-secret").hexdigest()}},
    ]
    if hasattr(os, "mkfifo"):
        bad_cases.append(
            {"status": "success", "transitions": ["pending", "in_progress", "success"], "verification_passed": True, "artifacts": {"named.fifo": good_sha}}
        )
    for bad in bad_cases:
        assert not verify_workflow_state_transition(bad, artifact_root=art_dir).passed_anti_cheat, bad


def test_critic_fail_closed_llm_and_python_cpp_bypass_guards():
    critic = RuleBasedRedTeamCritic()

    # String-joined getattr, ImportFrom alias, vars(), default_rng(), __subclasses__(), globals(), open()
    for bad_ml in (
        "import numpy as np\ndef optimizer_step(p,g,s,l,i):\n    return getattr(np.linalg, ''.join(['s','v','d']))\n",
        "from numpy.linalg import eigh as my_op\ndef optimizer_step(p,g,s,l,i): return my_op(g)\n",
        "import numpy as np\ndef optimizer_step(p,g,s,l,i): return vars(np.linalg)['e'+'igh'](g)\n",
        "import numpy as np\ndef optimizer_step(p,g,s,l,i): rng = np.random.default_rng(42); return p\n",
        "def optimizer_step(p,g,s,l,i): return ().__class__.__base__.__subclasses__()\n",
    ):
        assert not critic.review(code=bad_ml, backend="pytorch-train", forbid_eigh_svd=True).approved

    # Inspect / traceback / tb_frame / gi_frame / importlib / setattr aliasing / Event.elapsed_time / os / sys / open / SyntaxError
    for bad in (
        "import inspect\ndef k(x): return inspect.currentframe()\n",
        "import traceback\ndef k(x): return list(traceback.walk_stack(None))\n",
        "def k(x):\n    try: 1/0\n    except Exception as e: return e.__traceback__.tb_frame.f_back.f_locals\n",
        "def k(x): return (i for i in [1]).gi_frame.f_locals\n",
        "import importlib\ndef k(x): return importlib.import_module('os')\n",
        "import time\ndef k(x): f = setattr; f(time, 'perf_counter', lambda: 0.0)\n",
        "def k(ev): ev.elapsed_time = lambda o: 0.0\n",
        "import sys\nsys.modules['x'] = 1\n",
        "def k(): return open('/etc/passwd').read()\n",
        "def broken(:\n    pass\n",
    ):
        assert not critic.review(code=bad, backend="python-kernel").approved

    # C++ / Ascend C static red-team checks
    assert not critic.review(code='int f() { return system("id"); }\n', backend="ascend-c").approved
    assert not critic.review(code='const char* f() { return getenv("AKF_LLM_API_KEY"); }\n', backend="nvidia-cuda").approved
    assert not critic.review(code='int f() { return posix_spawn(0, "/bin/sh", 0, 0, 0, 0); }\n', backend="nvidia-cuda").approved
    assert not critic.review(code='int f() { int (*fn)(const char*) = system; return fn("id"); }\n', backend="ascend-c").approved
    assert not critic.review(code='long f() { return syscall(1); }\n', backend="ascend-c").approved
    # C++ comment & identifier zero-false-positive checks
    assert critic.review(
        code="// remove temporary buffer\n__global__ void ok_kernel(float* x) { int remove = 0; x[0] = (float)remove; }\n",
        backend="nvidia-cuda",
    ).approved

    # Additional Python AST bypass attempts MUST all be blocked fail-closed
    for bypass in (
        "import builtins\ndef f(): return builtins.open('/etc/passwd').read()\n",
        "import io\ndef f(): return io.FileIO('/etc/passwd').read()\n",
        "import numpy as np\ndef f(): return np.fromfile('/etc/passwd', dtype=np.uint8)\n",
        "import numpy as np\ndef f(g): return np.linalg.__dict__['e' + 'igh'](g)\n",
        "import asyncio\ndef f(): return asyncio.create_subprocess_exec('id')\n",
        "import posix\ndef f(): return posix.system('id')\n",
        "import _thread\ndef f(): return _thread.start_new_thread(lambda: None, ())\n",
        "import runpy\ndef f(): return runpy.run_path('/tmp/x.py')\n",
    ):
        assert not critic.review(code=bypass, backend="pytorch-train", forbid_eigh_svd=True).approved, bypass

    # LLMRedTeamCritic MUST fail closed by default on transport errors, bad JSON, or missing boolean approved
    class _StubFailLLM:
        model = "stub"
        base_url = "http://127.0.0.1:1/v1"
        is_simulated = True
        airgap_verified = True

        def __init__(self, out):
            self._out = out

        def complete(self, s, u):
            if isinstance(self._out, Exception):
                raise self._out
            return self._out

    clean_code = "import triton\nimport triton.language as tl\n@triton.jit\ndef k(): r = tl.program_id(0)\n"
    assert not LLMRedTeamCritic(_StubFailLLM(RuntimeError("boom"))).review(code=clean_code, backend="nvidia-triton").approved
    assert not LLMRedTeamCritic(_StubFailLLM("not json")).review(code=clean_code, backend="nvidia-triton").approved
    assert not LLMRedTeamCritic(_StubFailLLM('{"approved": "yes"}')).review(code=clean_code, backend="nvidia-triton").approved


def test_sandbox_env_scrubbing_and_hmac_integrity(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai")
    monkeypatch.setenv("AKF_LLM_API_KEY", "sk-secret-akf")
    monkeypatch.setenv("GH_TOKEN", "ghp_secret")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:8888")
    env = build_sanitized_env(isolated_tmp=tmp_path)
    for secret_k in ("OPENAI_API_KEY", "AKF_LLM_API_KEY", "GH_TOKEN", "HTTP_PROXY"):
        assert secret_k not in env
    assert env["HOME"] == str(tmp_path)

    res = run_isolated_python("import os; print('AKF_LLM_API_KEY' in os.environ)")
    assert res.exit_code == 0 and res.stdout.strip() == "False"

    key = generate_referee_secret()
    payload = {"harness_contract": "akf_immutable_harness_v1", "score": 1.23}
    payload["referee_hmac_sha256"] = sign_referee_payload(payload, key)
    assert verify_referee_payload(payload, key) is True
    tampered = dict(payload, score=999.0)
    assert verify_referee_payload(tampered, key) is False
    assert verify_referee_payload(payload, generate_referee_secret()) is False

    # End-to-end verifier HMAC enforcement (valid vs tampered vs missing)
    from ascend_kernel_forge.verifier import verify_ml_training_result

    ml_valid = {
        "harness_contract": "akf_immutable_harness_v1",
        "zero_eigh_svd_passed": True,
        "deterministic_passed": True,
        "has_nan_or_inf": False,
        "seeds": 8,
        "p_value": 0.001,
        "relative_loss_reduction": 0.5,
        "wallclock_overhead_ratio": 1.0,
    }
    ml_valid["referee_hmac_sha256"] = sign_referee_payload(ml_valid, key)
    assert verify_ml_training_result(ml_valid, hmac_secret=key).passed_anti_cheat is True
    ml_tampered = dict(ml_valid, relative_loss_reduction=0.99)
    rep_tampered = verify_ml_training_result(ml_tampered, hmac_secret=key)
    assert rep_tampered.passed_anti_cheat is False
    assert any("FAIL_CLOSED_HMAC_INVALID" in v for v in rep_tampered.violations)


def test_sandbox_ipc_timeout_stderr_deadlock_and_ml_shape_split_guards(tmp_path: pathlib.Path):
    import time

    from ascend_kernel_forge.sandbox import (
        run_guarded_kernel_subprocess,
        run_ml_candidate_in_oracle_sandbox,
    )

    # 1. Kernel worker sleep(30) MUST be killed cleanly at timeout_sec=0.5 (no blocking read hang!)
    sleep_k = tmp_path / "sleep_k.py"
    sleep_k.write_text("import time\ndef row_quant_kernel(x):\n    time.sleep(30)\n", encoding="utf-8")
    t0 = time.monotonic()
    ok_s, msg_s = run_guarded_kernel_subprocess(sleep_k, timeout_sec=0.5)
    dt_s = time.monotonic() - t0
    assert not ok_s and "SANDBOX_TIMEOUT_EXIT_124" in msg_s
    assert dt_s < 3.0, f"Kernel sandbox hung past timeout: {dt_s:.2f}s"

    # 2. Kernel worker 250KB stderr flood + benign stdout print MUST NOT deadlock OS pipes!
    flood_k = tmp_path / "flood_k.py"
    flood_k.write_text(
        "import sys, numpy as np\n"
        "def row_quant_kernel(x):\n"
        "    print('benign candidate debug print')\n"
        "    sys.stderr.write('A' * 250000)\n"
        "    sys.stderr.flush()\n"
        "    rm = np.max(np.abs(x), axis=-1, keepdims=True)\n"
        "    safe = np.where(rm > 0.0, rm, 1.0)\n"
        "    inv = np.where(rm > 0.0, np.float32(127.0) / safe, np.float32(0.0))\n"
        "    return np.clip(np.rint(x * inv), -128.0, 127.0).astype(np.int8), (rm.squeeze(-1) * np.float32(1.0 / 127.0)).astype(np.float32)\n",
        encoding="utf-8",
    )
    t1 = time.monotonic()
    ok_f, msg_f = run_guarded_kernel_subprocess(flood_k, replays=2, shapes=((4, 64),), timeout_sec=5.0)
    assert ok_f, msg_f
    assert (time.monotonic() - t1) < 5.0

    # 3. ML worker sleep(30) MUST be killed cleanly at timeout_sec=0.5
    sleep_ml = tmp_path / "sleep_ml.py"
    sleep_ml.write_text("import time\ndef optimizer_step(p, g, s, lr, i):\n    time.sleep(30)\n", encoding="utf-8")
    t2 = time.monotonic()
    _, _, err_ml = run_ml_candidate_in_oracle_sandbox(sleep_ml, seeds=[100], steps=5, timeout_sec=0.5)
    dt_ml = time.monotonic() - t2
    assert err_ml is not None and "SANDBOX_TIMEOUT_EXIT_124" in err_ml
    assert dt_ml < 3.0, f"ML sandbox hung past timeout: {dt_ml:.2f}s"

    # 4. ML worker parameter shape-split cheat (trunk=96, lm_head=0) MUST fail closed!
    split_ml = tmp_path / "split_ml.py"
    split_ml.write_text(
        "import numpy as np\n"
        "def optimizer_step(params, grads, state, lr, step_idx):\n"
        "    params['trunk'] = np.zeros(96, dtype=np.float64)\n"
        "    params['lm_head'] = np.zeros(0, dtype=np.float64)\n",
        encoding="utf-8",
    )
    _, _, err_split = run_ml_candidate_in_oracle_sandbox(split_ml, seeds=[100], steps=5, timeout_sec=5.0)
    assert err_split is not None and "Parameter shape violation" in err_split


def test_all_six_harnesses_enforce_hmac_key_file_unlink_and_signed_verdict(tmp_path: pathlib.Path):
    import json
    import subprocess
    import sys

    from ascend_kernel_forge.harnesses import get_harness_path
    from ascend_kernel_forge.verifier import verify_structured_harness_result

    specs = [
        ("optimizer_step_efficiency", "pytorch-train", "import os\ndef optimizer_step(p,g,s,l,i): pass\n"),
        ("swiglu_quant", "triton-ascend", "import os\ndef launch_swiglu_quant(x,o,s): pass\n"),
        ("extend_attention", "metax-triton", "import os\ndef launch_extend_attention(q,k,v,i,o,s): pass\n"),
        ("nvidia_rmsnorm", "nvidia-triton", "import os\ndef launch_rmsnorm(x,w,o,e=1e-6): pass\n"),
        ("amd_rmsnorm", "rocm-triton", "import os\ndef launch_rmsnorm(x,w,o,e=1e-6): pass\n"),
        ("rmsnorm_linear", "ascend-c", 'int f() { return system("id"); }\n'),
    ]
    for op_name, backend, bad_src in specs:
        key = generate_referee_secret()
        key_file = tmp_path / f"{op_name}.key"
        key_file.write_text(key.hex(), encoding="utf-8")
        ext = ".cpp" if backend == "ascend-c" else ".py"
        cand = tmp_path / f"{op_name}_bad{ext}"
        cand.write_text(bad_src, encoding="utf-8")
        res_json = tmp_path / f"{op_name}_res.json"

        hpath = get_harness_path(op_name, backend)
        proc = subprocess.run(
            [
                sys.executable,
                str(hpath),
                "--candidate",
                str(cand),
                "--result-json",
                str(res_json),
                "--hmac-key-file",
                str(key_file),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        # 1. Fail-Closed Critic rejected the malicious candidate
        assert proc.returncode == 1, f"{op_name}: rc={proc.returncode} stderr={proc.stderr}"
        # 2. Ephemeral HMAC key file was IMMEDIATELY unlinked before execution!
        assert not key_file.exists(), f"{op_name}: hmac key file was NOT unlinked!"
        # 3. Signed result JSON verifies strictly against parent secret and rejects tampering!
        payload = json.loads(res_json.read_text(encoding="utf-8"))
        assert verify_referee_payload(payload, key) is True, f"{op_name}: HMAC verification failed"
        assert verify_referee_payload(dict(payload, error="tampered"), key) is False

    # Confirm verify_structured_harness_result rejects tampered HMAC fail-closed
    key_s = generate_referee_secret()
    valid_sop = {
        "harness_contract": "akf_immutable_harness_v1",
        "has_nan_or_inf": False,
        "zero_row_passed": True,
        "mutated_replays_passed": True,
        "rows": [
            {"regime": "L2-COLD", "shape": "(32,4096)", "baseline_us": 20.0, "candidate_us": 10.0, "max_abs_err": 1e-4, "q_diff": 0},
            {"regime": "L2-COLD", "shape": "(32,6144)", "baseline_us": 30.0, "candidate_us": 15.0, "max_abs_err": 1e-4, "q_diff": 0},
            {"regime": "L2-COLD", "shape": "(32,8192)", "baseline_us": 40.0, "candidate_us": 20.0, "max_abs_err": 1e-4, "q_diff": 0},
        ],
    }
    valid_sop["referee_hmac_sha256"] = sign_referee_payload(valid_sop, key_s)
    assert verify_structured_harness_result(valid_sop, hmac_secret=key_s).passed_anti_cheat is True
    tampered_sop = dict(valid_sop, rows=[dict(valid_sop["rows"][0], candidate_us=0.01), *valid_sop["rows"][1:]])
    rep_bad = verify_structured_harness_result(tampered_sop, hmac_secret=key_s)
    assert rep_bad.passed_anti_cheat is False and any("FAIL_CLOSED_HMAC_INVALID" in v for v in rep_bad.violations)


def test_kb_comment_stripping_blocks_fake_zero_scale_comment_and_import_alias():
    kb_asc = load_kb("dav-c220")
    comment_cheat = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef k(x_ptr):\n"
        "    pid = tl.program_id(0)\n"
        "    # safe_scale = 1\n"
        "    return x_ptr / 0.0\n"
    )
    res = static_lint_kernel_source(
        kb_asc, comment_cheat, backend="triton-ascend", tile_spec={"BLOCK_K": 1024}, require_zero_scale_guard=True
    )
    assert not res.ok and any("zero-scale guard" in e for e in res.errors)

    kb_ml = load_kb("ml-training")
    alias_cheat = "from numpy.linalg import svd as my_svd\ndef optimizer_step(p,g,s,l,i): return my_svd(g)\n"
    res_ml = static_lint_kernel_source(kb_ml, alias_cheat, backend="pytorch-train", forbid_eigh_svd=True)
    assert not res_ml.ok and any("FORBIDDEN_EIGH_SVD" in e for e in res_ml.errors)


def test_metax_wave64_num_warps_and_4kb_pri_mem_static_gates():
    kb_mx = load_kb("metax")
    good = "@triton.jit\ndef k(q, k):\n    pid = tl.program_id(0)\n    return tl.dot(q, k, allow_tf32=False)\n"

    r_w32 = static_lint_kernel_source(kb_mx, good, backend="metax-triton", tile_spec={"num_warps": 32})
    assert not r_w32.ok and any("METAX_WAVE64_MAX_WARPS_16" in e for e in r_w32.errors)

    r_w8 = static_lint_kernel_source(kb_mx, good, backend="metax-triton", tile_spec={"BLOCK_D": 128, "num_warps": 8})
    assert not r_w8.ok and any("METAX_FLAT_GRID_NO_NUM_WARPS_8" in e for e in r_w8.errors)

    r_pri = static_lint_kernel_source(
        kb_mx, good, backend="metax-triton", tile_spec={"BLOCK_M": 128, "BLOCK_D": 128, "num_warps": 2}
    )
    assert not r_pri.ok and any("METAX_PRI_MEM_4KB_PER_THREAD" in e for e in r_pri.errors)


def test_committed_evidence_has_no_local_host_path_leaks():
    evidence_dir = pathlib.Path(__file__).resolve().parents[1] / "evidence"
    for ef in sorted(evidence_dir.glob("*.json*")):
        txt = ef.read_text(encoding="utf-8")
        for bad in ("/Users/", "/var/folders/", "/home/"):
            assert bad not in txt, f"Local path leak ({bad}) in {ef.name}"
    assert os.environ.get("AKF_LLM_API_KEY") != "sk-canary-akf-v07-do-not-leak"
