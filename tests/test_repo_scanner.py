"""Unit & CLI tests for `akf scan-repo` bulk repository scanner (`v0.9.3`).

Covers:
  - Recursive directory scanning + `--exclude` (comma-separated & repeatable) pruning
  - Git commit SHA / branch / dirty metadata capture & non-git directory fallback
  - Deterministic multiset-fingerprinted `--baseline` / `--write-baseline` (including line-shift immunity
    and duplicate-finding count preservation)
  - Output formats: Markdown (`md`), JSON (`json`), SARIF v2.1.0 (`sarif`), and `text`
  - CLI `--output`, `--strict`, exit codes, and error handling
"""
from __future__ import annotations

import json
import pathlib
import subprocess

from ascend_kernel_forge import load_baseline, scan_repository, write_baseline
from ascend_kernel_forge.cli import main as cli_main

_CLEAN_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def clean_add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr = 1024):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)
"""

_BUGGY_MASK_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def bad_two_sided_kernel(x_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr = 1024):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = (offs >= lo) & (offs < hi)
    val = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, val, mask=mask)
"""

_BUGGY_ATOMIC_KERNEL = """
import triton
import triton.language as tl

@triton.jit
def bad_atomic_or_kernel(mask_ptr, tok_ptr, n, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(tok_ptr + offs, mask=offs < n, other=0).to(tl.int32)
    tl.atomic_or(mask_ptr + (tok >> 5), 1 << (tok & 31), mask=offs < n)
"""


def _init_git_repo(repo_dir: pathlib.Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()


def test_scan_repo_exclude_git_sha_and_formats(tmp_path: pathlib.Path):
    repo = tmp_path / "sample_repo"
    (repo / "ops").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "benchmarks").mkdir(parents=True)

    (repo / "ops" / "clean.py").write_text(_CLEAN_KERNEL, encoding="utf-8")
    (repo / "ops" / "buggy.py").write_text(_BUGGY_MASK_KERNEL, encoding="utf-8")
    # Excluded directories contain buggy kernels that MUST be skipped
    (repo / "tests" / "test_buggy.py").write_text(_BUGGY_ATOMIC_KERNEL, encoding="utf-8")
    (repo / "benchmarks" / "bench_buggy.py").write_text(_BUGGY_ATOMIC_KERNEL, encoding="utf-8")

    sha = _init_git_repo(repo)

    rep = scan_repository(repo, exclude=["tests,benchmarks"])
    assert not rep.ok
    assert rep.git.is_git_repo
    assert rep.git.commit_sha == sha
    assert rep.git.short_sha == sha[:12]
    assert not rep.git.dirty
    assert rep.files_scanned == 2
    assert rep.dirs_excluded == 2  # pruned `tests` and `benchmarks` directories (`.git` silently ignored)
    assert rep.files_excluded == 0
    assert rep.kernels_scanned == 2
    assert len(rep.errors) == 2  # tl.load + tl.store with two-sided mask in ops/buggy.py
    assert all(f.rel_path == "ops/buggy.py" for f in rep.errors)
    assert all(f.rule_id == "A910C_TWO_SIDED_MASK_507035" for f in rep.errors)

    # Markdown format check
    md = rep.format_markdown()
    assert sha[:12] in md
    assert "Summary by Rule" in md
    assert "A910C_TWO_SIDED_MASK_507035" in md
    assert "ops/buggy.py" in md
    assert "test_buggy.py" not in md

    # JSON format check
    d = rep.to_dict()
    assert d["git"]["commit_sha"] == sha
    assert d["error_count"] == 2
    assert d["summary_by_rule"][0]["rule_id"] == "A910C_TWO_SIDED_MASK_507035"
    assert d["summary_by_rule"][0]["files_affected"] == 1

    # SARIF v2.1.0 schema & 1-based column check
    sarif = rep.to_sarif()
    assert sarif["version"] == "2.1.0"
    assert sarif["$schema"].endswith("sarif-2.1.0.json")
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "ascend-kernel-forge"
    assert run["versionControlProvenance"][0]["revisionId"] == sha
    assert len(run["tool"]["driver"]["rules"]) == 1
    assert len(run["results"]) == 2
    for res in run["results"]:
        loc = res["locations"][0]["physicalLocation"]
        assert loc["artifactLocation"]["uri"] == "ops/buggy.py"
        assert loc["region"]["startLine"] >= 1
        assert loc["region"]["startColumn"] >= 1
        assert "ascendKernelForge/v1" in res["partialFingerprints"]


def test_scan_repo_baseline_line_shift_and_multiset_incremental_gate(tmp_path: pathlib.Path):
    # Non-git directory fallback test + incremental baseline diffing
    proj = tmp_path / "plain_dir"
    proj.mkdir()
    buggy_file = proj / "k.py"
    buggy_file.write_text(_BUGGY_MASK_KERNEL, encoding="utf-8")

    rep0 = scan_repository(proj)
    assert not rep0.git.is_git_repo
    assert rep0.git.commit_sha == "unknown"
    assert len(rep0.errors) == 2

    baseline_path = tmp_path / "akf_baseline.json"
    write_baseline(rep0, baseline_path)
    loaded = load_baseline(baseline_path)
    assert sum(loaded.values()) == 2

    # 1. Re-scan with baseline after inserting blank/comment lines -> line numbers shift, 0 NEW findings!
    buggy_file.write_text("# header comment\n\n\n" + _BUGGY_MASK_KERNEL, encoding="utf-8")
    rep1 = scan_repository(proj, baseline_path=baseline_path)
    assert rep1.ok
    assert len(rep1.findings) == 0
    assert len(rep1.suppressed_findings) == 2

    # 2. Introduce a brand-new defect in another file -> fails CI with ONLY the 1 new finding!
    (proj / "new_bad.py").write_text(_BUGGY_ATOMIC_KERNEL, encoding="utf-8")
    rep2 = scan_repository(proj, baseline_path=baseline_path)
    assert not rep2.ok
    assert len(rep2.findings) == 1
    assert rep2.findings[0].rule_id == "A910C_ATOMIC_OR_LIVELOCK"
    assert rep2.findings[0].rel_path == "new_bad.py"
    assert len(rep2.suppressed_findings) == 2


def test_scan_repo_cli_sarif_baseline_and_exit_codes(tmp_path: pathlib.Path):
    proj = tmp_path / "cli_proj"
    (proj / "src").mkdir(parents=True)
    (proj / "tests").mkdir(parents=True)
    (proj / "src" / "a.py").write_text(_BUGGY_ATOMIC_KERNEL, encoding="utf-8")
    (proj / "tests" / "t.py").write_text(_BUGGY_MASK_KERNEL, encoding="utf-8")

    sarif_out = tmp_path / "out" / "report.sarif"
    baseline_out = tmp_path / "out" / "baseline.json"

    # Initial scan fails (exit 1) and writes SARIF + baseline
    rc1 = cli_main(
        [
            "scan-repo",
            str(proj),
            "--exclude",
            "tests",
            "--format",
            "sarif",
            "--output",
            str(sarif_out),
            "--write-baseline",
            str(baseline_out),
        ]
    )
    assert rc1 == 1
    assert sarif_out.exists() and baseline_out.exists()
    sarif_doc = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert len(sarif_doc["runs"][0]["results"]) == 1
    assert sarif_doc["runs"][0]["results"][0]["ruleId"] == "A910C_ATOMIC_OR_LIVELOCK"

    # Incremental re-scan against baseline passes (exit 0)
    md_out = tmp_path / "out" / "report.md"
    rc2 = cli_main(
        [
            "scan-repo",
            str(proj),
            "--exclude",
            "tests",
            "--baseline",
            str(baseline_out),
            "--format",
            "md",
            "--output",
            str(md_out),
        ]
    )
    assert rc2 == 0
    assert "PASS" in md_out.read_text(encoding="utf-8")

    # Missing path or directory passed as --baseline returns exit code 2 (no unhandled traceback)
    assert cli_main(["scan-repo", str(tmp_path / "does_not_exist")]) == 2
    assert cli_main(["scan-repo", str(proj), "--baseline", str(tmp_path)]) == 2


def test_scan_repo_red_team_p1_p2_hardening(tmp_path: pathlib.Path):
    # P1-1 (valid RFC 3986 repositoryUri in SARIF, credential stripping, urn:git:local fallback)
    # P1-2 (broken .py symlinks skipped cleanly without FileNotFoundError)
    # P1-3 (no absolute local host paths leaked in to_dict())
    # P2-1 (`./tests/` normalized, nested `pkg/tests/unit` pruned cleanly)
    # P2-3 (SARIF URI percent-encoding for spaces in filenames)
    repo = tmp_path / "hardened_repo"
    (repo / "ops").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "tests" / "unit").mkdir(parents=True)

    (repo / "ops" / "my kernel.py").write_text(_BUGGY_ATOMIC_KERNEL, encoding="utf-8")
    (repo / "tests" / "t_bad.py").write_text(_BUGGY_MASK_KERNEL, encoding="utf-8")
    (repo / "pkg" / "tests" / "unit" / "u_bad.py").write_text(_BUGGY_MASK_KERNEL, encoding="utf-8")
    (repo / "ops" / "broken_link.py").symlink_to(repo / "nonexistent_target.py")

    _init_git_repo(repo)
    # First check local repo without remote -> `urn:git:local`
    rep_local = scan_repository(repo, exclude=["./tests/", "tests/unit"])
    assert rep_local.files_scanned == 1
    assert rep_local.dirs_excluded == 2  # `tests` + `pkg/tests/unit` both pruned!
    sarif_local = rep_local.to_sarif()
    vcp_local = sarif_local["runs"][0]["versionControlProvenance"][0]
    assert vcp_local["repositoryUri"] == "urn:git:local"
    assert sarif_local["runs"][0]["results"][0]["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "ops/my%20kernel.py"

    # Now add a remote with embedded credentials -> credentials MUST be stripped cleanly
    subprocess.run(
        ["git", "remote", "add", "origin", "https://alice:secret_token@github.com/org/demo.git"],
        cwd=repo,
        check=True,
    )
    baseline_file = tmp_path / "ext_baseline.json"
    write_baseline(rep_local, baseline_file)
    rep_remote = scan_repository(repo, exclude=["./tests/", "tests/unit"], baseline_path=baseline_file)
    assert rep_remote.ok
    assert rep_remote.git.repository_uri == "https://github.com/org/demo.git"
    serialized = json.dumps(rep_remote.to_dict())
    assert "secret_token" not in serialized
    assert str(tmp_path) not in serialized
    assert rep_remote.to_dict()["baseline_path"] == "ext_baseline.json"
