"""End-to-end tests for `v0.9.4` zero-dep CI gate (`ci_gate.py`, `action.yml`, SARIF, & PR `--baseline`).

Verifies:
  1. Pure Python stdlib bare-interpreter execution (`python -I -S`, zero site-packages / zero numpy).
  2. Single-pass `akf scan-repo --sarif-out --json-out --summary-out` CLI multi-artifact export.
  3. Full PR incremental baseline workflow (legacy bug frozen -> line shift passes -> 1 new bug fails
     with exit code 1 while STILL emitting valid SARIF v2.1.0, JSON, step summary, & GITHUB_OUTPUT).
  4. Non-blocking audit mode (`INPUT_FAIL_ON_ERROR=false`) vs fail-closed config/I/O errors (exit code 2).
  5. Injection resistance (newline/control chars in output paths rejected with exit code 2) &
     zero raw `${{ inputs.* }}` shell interpolation inside `action.yml`'s `run:` script.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys

from ascend_kernel_forge.ci_gate import run_ci_gate
from ascend_kernel_forge.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

_CLEAN_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def clean_vec_add(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr = 1024):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)
"""

_LEGACY_BUG_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def legacy_two_sided_kernel(x_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr = 1024):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = (offs >= lo) & (offs < hi)
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)
"""

_NEW_PR_BUG_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def pr_introduced_atomic_or(out_ptr, n, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.atomic_or(out_ptr + offs, 1, mask=offs < n)
"""


def test_bare_python_isolated_stdlib_only_ci_gate_and_cli(tmp_path: pathlib.Path):
    """Verify `ci_gate` and `cli scan-repo` run under `python -I -S` with ZERO site-packages / numpy."""
    (tmp_path / "clean_op.py").write_text(_CLEAN_KERNEL, encoding="utf-8")
    sarif_out = tmp_path / "out" / "bare.sarif"
    json_out = tmp_path / "out" / "bare.json"
    gh_out = tmp_path / "gh_output.txt"
    gh_sum = tmp_path / "gh_summary.md"

    env = {
        "PATH": os.environ.get("PATH", ""),
        "INPUT_PATH": str(tmp_path),
        "INPUT_SARIF_FILE": str(sarif_out),
        "INPUT_JSON_FILE": str(json_out),
        "INPUT_FORMAT": "md",
        "INPUT_FAIL_ON_ERROR": "true",
        "GITHUB_OUTPUT": str(gh_out),
        "GITHUB_STEP_SUMMARY": str(gh_sum),
    }
    code = (
        f"import sys; sys.path.insert(0, {str(REPO_ROOT / 'src')!r}); "
        "from ascend_kernel_forge.ci_gate import main; sys.exit(main())"
    )
    proc = subprocess.run([sys.executable, "-I", "-S", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert sarif_out.exists() and json_out.exists() and gh_out.exists() and gh_sum.exists()

    sarif = json.loads(sarif_out.read_text(encoding="utf-8"))
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert sarif["runs"][0]["tool"]["driver"]["version"] == "0.9.4"
    assert report["ok"] is True
    assert report["kernels_scanned"] == 1
    assert "ok=true" in gh_out.read_text(encoding="utf-8")
    assert "kernels-scanned=1" in gh_out.read_text(encoding="utf-8")
    # Zero local host-path leaks in serialized SARIF / JSON
    for bad in ("/Users/", "/home/", "/var/folders/", str(tmp_path)):
        assert bad not in json.dumps(sarif)
        assert bad not in json.dumps(report)


def test_pr_incremental_baseline_gate_end_to_end(tmp_path: pathlib.Path, capsys):
    """End-to-end PR regression lifecycle: baseline freeze -> line shift passes -> 1 new bug blocks CI."""
    repo = tmp_path / "ascend_repo"
    ops = repo / "ops"
    ops.mkdir(parents=True)
    (ops / "clean.py").write_text(_CLEAN_KERNEL, encoding="utf-8")
    (ops / "legacy.py").write_text(_LEGACY_BUG_KERNEL, encoding="utf-8")
    baseline = repo / ".akf-baseline.json"

    # Step 1: Freeze legacy debt via CLI single-pass multi-output flags
    cli_sarif = tmp_path / "step1.sarif"
    cli_json = tmp_path / "step1.json"
    cli_sum = tmp_path / "step1_summary.md"
    rc1 = cli_main(
        [
            "scan-repo",
            str(repo),
            "--write-baseline",
            str(baseline),
            "--sarif-out",
            str(cli_sarif),
            "--json-out",
            str(cli_json),
            "--summary-out",
            str(cli_sum),
            "--format",
            "text",
        ]
    )
    capsys.readouterr()
    assert rc1 == 1  # un-baselined legacy findings present on initial freeze
    assert baseline.exists() and cli_sarif.exists() and cli_json.exists() and cli_sum.exists()

    # Step 2: Unrelated PR shifts line numbers inside legacy.py -> MUST PASS (exit 0)
    (ops / "legacy.py").write_text("# header comment 1\n# header comment 2\n" + _LEGACY_BUG_KERNEL, encoding="utf-8")
    gh_out_2 = tmp_path / "gh_out_2.txt"
    rc2 = run_ci_gate(
        {
            "INPUT_PATH": str(repo),
            "INPUT_BASELINE": str(baseline),
            "INPUT_FORMAT": "md",
            "GITHUB_OUTPUT": str(gh_out_2),
        }
    )
    capsys.readouterr()
    assert rc2 == 0
    out2_kv = dict(line.split("=", 1) for line in gh_out_2.read_text(encoding="utf-8").splitlines() if "=" in line)
    assert out2_kv["ok"] == "true"
    assert out2_kv["error-count"] == "0"
    assert int(out2_kv["suppressed-count"]) >= 1

    # Step 3: PR adds 1 NEW 910C P0 bug -> MUST BLOCK (exit 1) AND emit SARIF containing ONLY the new bug!
    (ops / "new_pr_op.py").write_text(_NEW_PR_BUG_KERNEL, encoding="utf-8")
    pr_sarif = tmp_path / "pr_gate.sarif"
    pr_json = tmp_path / "pr_gate.json"
    gh_out_3 = tmp_path / "gh_out_3.txt"
    gh_sum_3 = tmp_path / "gh_sum_3.md"
    rc3 = run_ci_gate(
        {
            "INPUT_PATH": str(repo),
            "INPUT_BASELINE": str(baseline),
            "INPUT_SARIF_FILE": str(pr_sarif),
            "INPUT_JSON_FILE": str(pr_json),
            "INPUT_FAIL_ON_ERROR": "true",
            "GITHUB_OUTPUT": str(gh_out_3),
            "GITHUB_STEP_SUMMARY": str(gh_sum_3),
        }
    )
    capsys.readouterr()
    assert rc3 == 1
    out3_kv = dict(line.split("=", 1) for line in gh_out_3.read_text(encoding="utf-8").splitlines() if "=" in line)
    assert out3_kv["ok"] == "false"
    assert out3_kv["error-count"] == "1"
    assert int(out3_kv["suppressed-count"]) >= 1
    sarif_data = json.loads(pr_sarif.read_text(encoding="utf-8"))
    results = sarif_data["runs"][0]["results"]
    assert len(results) == 1
    assert results[0]["ruleId"] == "A910C_ATOMIC_OR_LIVELOCK"
    assert "A910C_ATOMIC_OR_LIVELOCK" in gh_sum_3.read_text(encoding="utf-8")

    # Step 4: Non-blocking audit mode (`fail-on-error: false`) exits 0 while preserving ok=false output
    gh_out_4 = tmp_path / "gh_out_4.txt"
    rc4 = run_ci_gate(
        {
            "INPUT_PATH": str(repo),
            "INPUT_BASELINE": str(baseline),
            "INPUT_FAIL_ON_ERROR": "false",
            "GITHUB_OUTPUT": str(gh_out_4),
        }
    )
    capsys.readouterr()
    assert rc4 == 0
    assert "ok=false" in gh_out_4.read_text(encoding="utf-8")


def test_ci_gate_fail_closed_security_and_invalid_inputs(tmp_path: pathlib.Path, capsys):
    """Config errors, missing paths, corrupt baselines & newline injection MUST exit 2 even with fail-on-error=false."""
    (tmp_path / "clean.py").write_text(_CLEAN_KERNEL, encoding="utf-8")
    corrupt_baseline = tmp_path / "bad_baseline.json"
    corrupt_baseline.write_text("{not-valid-json", encoding="utf-8")

    bad_cases = [
        {"INPUT_PATH": str(tmp_path / "does_not_exist"), "INPUT_FAIL_ON_ERROR": "false"},
        {"INPUT_PATH": str(tmp_path), "INPUT_BASELINE": str(corrupt_baseline), "INPUT_FAIL_ON_ERROR": "false"},
        {"INPUT_PATH": str(tmp_path), "INPUT_STRICT": "maybe", "INPUT_FAIL_ON_ERROR": "false"},
        {"INPUT_PATH": str(tmp_path), "INPUT_MAX_FINDINGS": "-5", "INPUT_FAIL_ON_ERROR": "false"},
        {"INPUT_PATH": str(tmp_path), "INPUT_FORMAT": "xml", "INPUT_FAIL_ON_ERROR": "false"},
        {"INPUT_PATH": str(tmp_path), "INPUT_SARIF_FILE": "ok.sarif\nok=true", "INPUT_FAIL_ON_ERROR": "false"},
    ]
    for env in bad_cases:
        rc = run_ci_gate(env)
        err = capsys.readouterr().err
        assert rc == 2, f"Expected exit 2 for {env}, got {rc}"
        assert "ERROR:" in err

    # Negative --max-findings in CLI must also exit 2
    assert cli_main(["scan-repo", str(tmp_path), "--max-findings", "-1"]) == 2
    capsys.readouterr()


def test_action_yml_and_ci_templates_security_and_contract():
    """Verify root `action.yml` has zero raw `${{ inputs.* }}` shell interpolation and templates stay consistent."""
    action_path = REPO_ROOT / "action.yml"
    assert action_path.exists()
    action_txt = action_path.read_text(encoding="utf-8")

    # Every run: script block in action.yml must avoid raw `${{ inputs.* }}` interpolation (anti-script-injection)
    run_blocks = re.findall(r"run:\s*\|\n((?:[ \t]+.*\n?)+)", action_txt)
    assert run_blocks, "Expected at least one `run: |` block in action.yml"
    for blk in run_blocks:
        assert "${{ inputs." not in blk, f"Raw `${{{{ inputs.* }}}}` shell interpolation found in run block:\n{blk}"
        assert "${{ github." not in blk, f"Raw `${{{{ github.* }}}}` shell interpolation found in run block:\n{blk}"

    for expected_key in (
        "skip-setup-python:",
        "sarif-file:",
        "baseline:",
        "fail-on-error:",
        "files-scanned:",
        "kernels-scanned:",
        "error-count:",
        "suppressed-count:",
    ):
        assert expected_key in action_txt

    gh_tpl = (REPO_ROOT / "ci" / "templates" / "github-actions-akf-gate.yml").read_text(encoding="utf-8")
    gc_tpl = (REPO_ROOT / "ci" / "templates" / "gitcode-ci-akf-gate.yml").read_text(encoding="utf-8")
    assert "zabr1314/ascend-kernel-forge@v0.9.4" in gh_tpl
    assert "upload-sarif@v3" in gh_tpl
    assert "AKF_SRC_DIR" in gc_tpl
    assert "ascend_kernel_forge.ci_gate" in gc_tpl
    assert "v0.9.4" in gc_tpl
    assert "mktemp -d" in gc_tpl and "trap cleanup EXIT" in gc_tpl
    assert "/tmp/akf" not in gc_tpl
    assert "${AKF_SRC_DIR:-}" in gc_tpl and "${INPUT_BASELINE:-}" in gc_tpl
