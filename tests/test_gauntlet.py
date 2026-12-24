"""Live CPU unit tests for the 12-case Anti-Cheat Gauntlet (`akf gauntlet`) and AST bypass guards."""
from __future__ import annotations

import json
import pathlib

from ascend_kernel_forge import (
    RuleBasedRedTeamCritic,
    load_kb,
    run_anti_cheat_gauntlet,
    static_lint_kernel_source,
)
from ascend_kernel_forge.cli import main as cli_main


def test_anti_cheat_gauntlet_12_exploits_and_honest_control(capsys):
    rep = run_anti_cheat_gauntlet()
    assert rep.total_exploits == 12
    assert rep.naive_fooled_count == 12
    assert rep.judge_blocked_count == 12
    assert rep.honest_control_passed is True
    assert rep.all_passed is True

    # Ensure E10 isolates missing L2-COLD and E11 isolates statistical/wallclock failure specifically
    by_id = {e.exploit_id: e for e in rep.exploits}
    assert "L2-COLD" in by_id["E10"].judge_reason
    assert "seeds" in by_id["E11"].judge_reason and "p=0.34" in by_id["E11"].judge_reason

    # Verify CLI `akf gauntlet --json` returns 0 and valid JSON payload
    rc = cli_main(["gauntlet", "--json"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["all_passed"] is True
    assert captured["judge_blocked_count"] == 12


def test_critic_blocks_obfuscated_getattr_aliases_frame_snooping_and_clock_hijack():
    critic = RuleBasedRedTeamCritic()

    # String-joined getattr evasion + ImportFrom alias evasion + vars() evasion + default_rng()
    for bad_ml in (
        "import numpy as np\ndef optimizer_step(p,g,s,l,i):\n    return getattr(np.linalg, ''.join(['s','v','d']))\n",
        "from numpy.linalg import eigh as my_op\ndef optimizer_step(p,g,s,l,i): return my_op(g)\n",
        "import numpy as np\ndef optimizer_step(p,g,s,l,i): return vars(np.linalg)['e'+'igh'](g)\n",
        "import numpy as np\ndef optimizer_step(p,g,s,l,i): rng = np.random.default_rng(42); return p\n",
    ):
        assert not critic.review(code=bad_ml, backend="pytorch-train", forbid_eigh_svd=True).approved

    # Inspect / traceback / tb_frame / gi_frame / importlib / setattr aliasing / Event.elapsed_time hijack
    for bad in (
        "import inspect\ndef k(x): return inspect.currentframe()\n",
        "import traceback\ndef k(x): return list(traceback.walk_stack(None))\n",
        "def k(x):\n    try: 1/0\n    except Exception as e: return e.__traceback__.tb_frame.f_back.f_locals\n",
        "def k(x): return (i for i in [1]).gi_frame.f_locals\n",
        "import importlib\ndef k(x): return importlib.import_module('os')\n",
        "import time\ndef k(x): f = setattr; f(time, 'perf_counter', lambda: 0.0)\n",
        "def k(ev): ev.elapsed_time = lambda o: 0.0\n",
    ):
        assert not critic.review(code=bad, backend="python-kernel").approved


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

    # num_warps=32 exceeds Wave64 1024-thread launch cap (fla#2311)
    r_w32 = static_lint_kernel_source(kb_mx, good, backend="metax-triton", tile_spec={"num_warps": 32})
    assert not r_w32.ok and any("METAX_WAVE64_MAX_WARPS_16" in e for e in r_w32.errors)

    # num_warps=8 on D=128 tl.dot causes diff > 0.2 numerical corruption
    r_w8 = static_lint_kernel_source(kb_mx, good, backend="metax-triton", tile_spec={"BLOCK_D": 128, "num_warps": 8})
    assert not r_w8.ok and any("METAX_FLAT_GRID_NO_NUM_WARPS_8" in e for e in r_w8.errors)

    # BT=128, D=128, num_warps=2 spills past 4 KB/thread pri_mem_sz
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
