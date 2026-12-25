"""Bulk Repository Static Scanner (`akf scan-repo`) for Ascend Triton Codebases (`v0.9.4`).

Recursively scans large LLM / operator repositories on CPU (zero NPU card-hours) with:
  - Fast `os.walk` directory pruning (`--exclude tests,benchmarks` + default VCS/venv/build ignores)
  - Automatic Git provenance capture (commit SHA, branch, dirty flag, repo-relative POSIX paths)
  - Deterministic multiset-fingerprinted incremental baseline filtering (`--baseline` / `--write-baseline`)
  - Multiple CI-ready output formats: Markdown (`md`), JSON (`json`), SARIF v2.1.0 (`sarif`), and `text`

Zero external dependencies beyond Python's stdlib.
"""
from __future__ import annotations

import collections
import datetime
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

from .triton_ascend_linter import TritonLintFinding, lint_ascend_triton_source

TOOL_NAME = "ascend-kernel-forge"
TOOL_VERSION = "0.9.4"
TOOL_INFO_URI = "https://github.com/zabr1314/ascend-kernel-forge"

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        "dist",
        "build",
    }
)


_SCP_REMOTE_RE = re.compile(r"^[^:/\s]+@([^:/\s]+):(.+)$")


def _sanitize_git_remote_uri(raw: str | None) -> str:
    """Normalize a Git remote URL into a credential-free RFC 3986 URI (never empty, never a host path)."""
    if not raw:
        return "urn:git:local"
    cleaned = raw.strip()
    if not cleaned:
        return "urn:git:local"
    m = _SCP_REMOTE_RE.match(cleaned)
    if m:
        host, path = m.group(1), m.group(2).lstrip("/")
        return f"https://{host}/{path}"
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme in ("http", "https", "ssh", "git"):
        host = parsed.hostname or ""
        if not host:
            return "urn:git:local"
        netloc = f"{host}:{parsed.port}" if parsed.port else host
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    return "urn:git:local"


@dataclass(frozen=True)
class GitRepoInfo:
    is_git_repo: bool
    repo_root: str
    commit_sha: str
    short_sha: str
    branch: str
    dirty: bool
    repository_uri: str = "urn:git:local"

    def to_dict(self) -> dict[str, Any]:
        # Intentionally omit local filesystem `repo_root` so serialized reports never leak host paths.
        return {
            "is_git_repo": self.is_git_repo,
            "repo_name": pathlib.Path(self.repo_root).name if self.repo_root else "",
            "commit_sha": self.commit_sha,
            "short_sha": self.short_sha,
            "branch": self.branch,
            "dirty": self.dirty,
            "repository_uri": self.repository_uri,
        }


@dataclass(frozen=True)
class RepoScanFinding:
    rule_id: str
    severity: str
    rel_path: str
    line: int
    col: int
    function: str
    message: str
    fix_hint: str
    hardware_ref: str
    fingerprint: str

    @classmethod
    def from_lint_finding(cls, f: TritonLintFinding, rel_path: str) -> RepoScanFinding:
        posix_rel = pathlib.PurePosixPath(rel_path).as_posix()
        fp_src = f"{posix_rel}|{f.rule_id}|{f.function}|{f.severity}|{f.message}"
        fp = hashlib.sha256(fp_src.encode("utf-8")).hexdigest()[:16]
        return cls(
            rule_id=f.rule_id,
            severity=f.severity,
            rel_path=posix_rel,
            line=f.line,
            col=f.col,
            function=f.function,
            message=f.message,
            fix_hint=f.fix_hint,
            hardware_ref=f.hardware_ref,
            fingerprint=fp,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "rel_path": self.rel_path,
            "line": self.line,
            "col": self.col,
            "function": self.function,
            "message": self.message,
            "fix_hint": self.fix_hint,
            "hardware_ref": self.hardware_ref,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class RuleSummary:
    rule_id: str
    severity: str
    new_count: int
    suppressed_count: int
    files_affected: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "new_count": self.new_count,
            "suppressed_count": self.suppressed_count,
            "files_affected": self.files_affected,
        }


@dataclass
class RepoScanReport:
    target: str
    tool_version: str
    scan_root: str
    git: GitRepoInfo
    strict: bool
    excluded_patterns: list[str]
    files_scanned: int
    files_excluded: int
    dirs_excluded: int
    kernels_scanned: int
    elapsed_seconds: float
    findings: list[RepoScanFinding] = field(default_factory=list)
    suppressed_findings: list[RepoScanFinding] = field(default_factory=list)
    summary_by_rule: list[RuleSummary] = field(default_factory=list)
    baseline_path: str | None = None

    @property
    def errors(self) -> list[RepoScanFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[RepoScanFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def ok(self) -> bool:
        if self.strict:
            return len(self.findings) == 0
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "strict": self.strict,
            "target": self.target,
            "tool_version": self.tool_version,
            "scan_root": self.scan_root,
            "git": self.git.to_dict(),
            "excluded_patterns": list(self.excluded_patterns),
            "baseline_path": self.baseline_path,
            "files_scanned": self.files_scanned,
            "files_excluded": self.files_excluded,
            "dirs_excluded": self.dirs_excluded,
            "kernels_scanned": self.kernels_scanned,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "suppressed_count": len(self.suppressed_findings),
            "summary_by_rule": [r.to_dict() for r in self.summary_by_rule],
            "findings": [f.to_dict() for f in self.findings],
            "suppressed_findings": [f.to_dict() for f in self.suppressed_findings],
        }

    def to_sarif(self) -> dict[str, Any]:
        """Serialize active (unsuppressed) findings into SARIF v2.1.0 for GitHub Code Scanning / CI."""
        rules_by_id: dict[str, dict[str, Any]] = {}
        results: list[dict[str, Any]] = []

        for f in self.findings:
            sarif_level = "error" if f.severity == "error" else "warning"
            if f.rule_id not in rules_by_id:
                rules_by_id[f.rule_id] = {
                    "id": f.rule_id,
                    "name": f.rule_id,
                    "shortDescription": {"text": f"{f.rule_id} ({f.hardware_ref})"},
                    "help": {"text": f.fix_hint},
                    "defaultConfiguration": {"level": sarif_level},
                    "properties": {"tags": ["ascend", "triton", "silicon-preflight"]},
                }
            results.append(
                {
                    "ruleId": f.rule_id,
                    "level": sarif_level,
                    "message": {"text": f"{f.message} Fix: {f.fix_hint}"},
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": urllib.parse.quote(f.rel_path, safe="/")},
                                "region": {
                                    "startLine": max(1, f.line),
                                    "startColumn": max(1, f.col + 1),
                                },
                            }
                        }
                    ],
                    "partialFingerprints": {"ascendKernelForge/v1": f.fingerprint},
                }
            )

        run_obj: dict[str, Any] = {
            "tool": {
                "driver": {
                    "name": TOOL_NAME,
                    "version": self.tool_version,
                    "informationUri": TOOL_INFO_URI,
                    "rules": list(rules_by_id.values()),
                }
            },
            "results": results,
        }
        if self.git.is_git_repo and self.git.commit_sha != "unknown":
            run_obj["versionControlProvenance"] = [
                {
                    "repositoryUri": self.git.repository_uri or "urn:git:local",
                    "revisionId": self.git.commit_sha,
                    "branch": self.git.branch,
                }
            ]
        return {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [run_obj],
        }

    def format_markdown(self, *, max_findings: int = 200) -> str:
        git_str = (
            f"`{self.git.short_sha}` (`{self.git.branch}`{', dirty' if self.git.dirty else ''})"
            if self.git.is_git_repo
            else "`non-git directory`"
        )
        gate_str = "PASS" if self.ok else "FAIL"
        lines = [
            f"# Ascend Triton Repo Scan Report (`{self.target}`)",
            "",
            f"- **Gate**: `{gate_str}` (`strict={self.strict}`)",
            f"- **Git Commit**: {git_str} (full SHA: `{self.git.commit_sha}`)",
            f"- **Coverage**: `{self.files_scanned}` files scanned (`{self.dirs_excluded}` dirs / `{self.files_excluded}` files excluded), "
            f"`{self.kernels_scanned}` `@triton.jit` kernels in `{self.elapsed_seconds:.2f}s`",
            f"- **Findings**: `{len(self.errors)}` errors, `{len(self.warnings)}` warnings"
            + (
                f", `{len(self.suppressed_findings)}` suppressed by baseline"
                if self.baseline_path or self.suppressed_findings
                else ""
            ),
        ]
        if self.excluded_patterns:
            lines.append(f"- **Excluded Patterns**: `{', '.join(self.excluded_patterns)}`")
        lines.append("")

        lines.append("## Summary by Rule")
        lines.append("")
        if not self.summary_by_rule:
            lines.append("_No findings detected._")
        else:
            lines.append("| Rule ID | Severity | New | Suppressed | Files Affected |")
            lines.append("|---|---|---:|---:|---:|")
            for rs in self.summary_by_rule:
                lines.append(
                    f"| `{rs.rule_id}` | `{rs.severity}` | {rs.new_count} | {rs.suppressed_count} | {rs.files_affected} |"
                )

        if self.findings:
            file_counts: dict[str, list[int]] = {}
            file_rules: dict[str, set[str]] = {}
            for f in self.findings:
                ec = file_counts.setdefault(f.rel_path, [0, 0])
                if f.severity == "error":
                    ec[0] += 1
                else:
                    ec[1] += 1
                file_rules.setdefault(f.rel_path, set()).add(f.rule_id)

            ranked = sorted(file_counts.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[:20]
            lines.extend(["", "## Top Affected Files", "", "| File | Errors | Warnings | Rules |", "|---|---:|---:|---|"])
            for rel, (ec, wc) in ranked:
                rlist = ", ".join(f"`{r}`" for r in sorted(file_rules[rel]))
                lines.append(f"| `{rel}` | {ec} | {wc} | {rlist} |")

            lines.extend(["", "## Detailed Findings", ""])
            shown = self.findings[:max_findings] if max_findings > 0 else self.findings
            for f in shown:
                fn_tag = f" in `{f.function}()`" if f.function else ""
                lines.append(
                    f"- **[{f.severity.upper()}] `{f.rule_id}`** `{f.rel_path}:{f.line}:{f.col}`{fn_tag}: {f.message}"
                )
            if max_findings > 0 and len(self.findings) > max_findings:
                lines.append(
                    f"\n_... truncated `{len(self.findings) - max_findings}` additional findings "
                    "(use `--format json` or `--max-findings 0` for the full list)._"
                )

        return "\n".join(lines) + "\n"

    def format_text(self, *, max_findings: int = 200) -> str:
        git_tag = f"{self.git.short_sha} ({self.git.branch})" if self.git.is_git_repo else "non-git"
        lines = [
            f"Ascend KernelForge Repo Scan ({self.target}) | ok={self.ok} | git={git_tag} | "
            f"files={self.files_scanned} (excluded={self.dirs_excluded}d/{self.files_excluded}f) | kernels={self.kernels_scanned} | "
            f"errors={len(self.errors)} | warnings={len(self.warnings)} | "
            f"suppressed={len(self.suppressed_findings)} | elapsed={self.elapsed_seconds:.2f}s"
        ]
        if self.summary_by_rule:
            lines.append("Rule Summary:")
            for rs in self.summary_by_rule:
                lines.append(
                    f"  - [{rs.severity.upper():7s}] {rs.rule_id:<36s} new={rs.new_count:<4d} "
                    f"suppressed={rs.suppressed_count:<4d} files={rs.files_affected}"
                )
        if not self.findings:
            lines.append("  [PASS] No new Ascend 910C Triton landmines detected.")
        else:
            shown = self.findings[:max_findings] if max_findings > 0 else self.findings
            for f in shown:
                fn_tag = f" in `{f.function}()`" if f.function else ""
                lines.append(f"  [{f.severity.upper()}] {f.rule_id} ({f.rel_path}:{f.line}:{f.col}{fn_tag}): {f.message}")
            if max_findings > 0 and len(self.findings) > max_findings:
                lines.append(
                    f"  ... ({len(self.findings) - max_findings} more findings omitted; pass `--max-findings 0` to print all)"
                )
        return "\n".join(lines)


def detect_git_info(path: pathlib.Path) -> GitRepoInfo:
    """Best-effort Git metadata probe (never raises on non-git directories or missing git binary)."""
    cwd = path if path.is_dir() else path.parent

    def _run_git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(cwd), *args],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            return None
        return None

    top = _run_git("rev-parse", "--show-toplevel")
    sha = _run_git("rev-parse", "HEAD")
    if not top or not sha:
        return GitRepoInfo(
            is_git_repo=False,
            repo_root=str(cwd.resolve()),
            commit_sha="unknown",
            short_sha="unknown",
            branch="unknown",
            dirty=False,
        )
    branch = _run_git("rev-parse", "--abbrev-ref", "HEAD") or "detached"
    porcelain = _run_git("status", "--porcelain")
    remote_raw = _run_git("remote", "get-url", "origin")
    return GitRepoInfo(
        is_git_repo=True,
        repo_root=str(pathlib.Path(top).resolve()),
        commit_sha=sha,
        short_sha=sha[:12],
        branch=branch,
        dirty=bool(porcelain),
        repository_uri=_sanitize_git_remote_uri(remote_raw),
    )


def parse_exclude_patterns(raw_excludes: list[str] | tuple[str, ...] | None) -> list[str]:
    """Flatten comma-separated and repeated `--exclude` arguments into clean normalized POSIX patterns."""
    patterns: list[str] = []
    for item in raw_excludes or ():
        for part in item.split(","):
            cleaned = part.strip().replace("\\", "/")
            while cleaned.startswith("./"):
                cleaned = cleaned[2:]
            cleaned = cleaned.strip("/")
            if cleaned and cleaned not in patterns:
                patterns.append(cleaned)
    return patterns


def _matches_user_exclude(rel_posix: str, name: str, patterns: list[str]) -> bool:
    parts = pathlib.PurePosixPath(rel_posix).parts
    for pat in patterns:
        if pat in parts or name == pat:
            return True
        if fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat):
            return True
        if (
            fnmatch.fnmatch(rel_posix, f"{pat}/*")
            or fnmatch.fnmatch(rel_posix, f"*/{pat}")
            or fnmatch.fnmatch(rel_posix, f"*/{pat}/*")
        ):
            return True
    return False


def _matches_include(rel_posix: str, name: str, include_patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat) for pat in include_patterns)


def load_baseline(path: str | pathlib.Path) -> collections.Counter[str]:
    """Load fingerprint multiset from a previously generated baseline JSON file."""
    p = pathlib.Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid baseline JSON format in {p}: expected object with 'entries' list")
    counts: collections.Counter[str] = collections.Counter()
    for entry in data["entries"]:
        if isinstance(entry, dict) and isinstance(entry.get("fingerprint"), str):
            counts[entry["fingerprint"]] += 1
    return counts


def write_baseline(report: RepoScanReport, path: str | pathlib.Path) -> pathlib.Path:
    """Write all findings (active + suppressed) from `report` to a deterministic baseline JSON."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    all_items = sorted(
        [*report.findings, *report.suppressed_findings],
        key=lambda f: (f.rel_path, f.line, f.col, f.rule_id, f.fingerprint),
    )
    payload = {
        "schema_version": "1.0",
        "tool": TOOL_NAME,
        "tool_version": report.tool_version,
        "target": report.target,
        "git_commit": report.git.commit_sha,
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finding_count": len(all_items),
        "entries": [
            {
                "fingerprint": f.fingerprint,
                "rel_path": f.rel_path,
                "rule_id": f.rule_id,
                "severity": f.severity,
                "function": f.function,
                "line": f.line,
                "message": f.message,
            }
            for f in all_items
        ],
    }
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def scan_repository(
    path: str | pathlib.Path,
    *,
    target: str = "ascend-910c-triton",
    exclude: list[str] | tuple[str, ...] | None = None,
    include: tuple[str, ...] = ("*.py",),
    baseline_path: str | pathlib.Path | None = None,
    strict: bool = False,
) -> RepoScanReport:
    """Recursively scan a repository or directory with fast directory pruning & baseline diffing."""
    t0 = time.perf_counter()
    root = pathlib.Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {root}")

    git_info = detect_git_info(root)
    rel_base = pathlib.Path(git_info.repo_root) if git_info.is_git_repo else (root if root.is_dir() else root.parent)
    excluded_patterns = parse_exclude_patterns(exclude)

    baseline_budget: collections.Counter[str] = collections.Counter()
    baseline_str: str | None = None
    if baseline_path is not None:
        bp = pathlib.Path(baseline_path).resolve()
        baseline_budget = load_baseline(bp)
        try:
            baseline_str = bp.relative_to(rel_base).as_posix()
        except ValueError:
            baseline_str = bp.name

    files_to_scan: list[tuple[pathlib.Path, str]] = []
    files_excluded = 0
    dirs_excluded = 0

    def _to_rel_posix(fp: pathlib.Path) -> str:
        try:
            return fp.relative_to(rel_base).as_posix()
        except ValueError:
            return fp.relative_to(root).as_posix() if fp != root else fp.name

    if root.is_file():
        files_to_scan.append((root, _to_rel_posix(root)))
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dp = pathlib.Path(dirpath)
            kept_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in DEFAULT_SKIP_DIRS:
                    continue
                d_rel = _to_rel_posix(dp / d)
                if _matches_user_exclude(d_rel, d, excluded_patterns):
                    dirs_excluded += 1
                    continue
                kept_dirs.append(d)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                fpath = dp / fname
                if not fpath.is_file():
                    continue
                rel_p = _to_rel_posix(fpath)
                if not _matches_include(rel_p, fname, include):
                    continue
                if _matches_user_exclude(rel_p, fname, excluded_patterns):
                    files_excluded += 1
                    continue
                files_to_scan.append((fpath, rel_p))

    raw_findings: list[RepoScanFinding] = []
    total_kernels = 0
    scanned_count = 0

    for fpath, rel_p in files_to_scan:
        try:
            code = fpath.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned_count += 1
        rep = lint_ascend_triton_source(code, filename=rel_p, target=target, strict=strict)
        total_kernels += rep.kernels_scanned
        for item in rep.findings:
            raw_findings.append(RepoScanFinding.from_lint_finding(item, rel_p))

    raw_findings.sort(key=lambda f: (f.rel_path, f.line, f.col, f.rule_id, f.fingerprint))

    active_findings: list[RepoScanFinding] = []
    suppressed_findings: list[RepoScanFinding] = []
    remaining_budget = collections.Counter(baseline_budget)
    for rf in raw_findings:
        if remaining_budget[rf.fingerprint] > 0:
            remaining_budget[rf.fingerprint] -= 1
            suppressed_findings.append(rf)
        else:
            active_findings.append(rf)

    # Per-rule summary table (sorted by severity error-first, then descending new count)
    rule_new: collections.Counter[tuple[str, str]] = collections.Counter()
    rule_sup: collections.Counter[tuple[str, str]] = collections.Counter()
    rule_files: dict[tuple[str, str], set[str]] = {}
    for rf in active_findings:
        key = (rf.rule_id, rf.severity)
        rule_new[key] += 1
        rule_files.setdefault(key, set()).add(rf.rel_path)
    for rf in suppressed_findings:
        key = (rf.rule_id, rf.severity)
        rule_sup[key] += 1
        rule_files.setdefault(key, set())

    all_rule_keys = set(rule_new) | set(rule_sup)
    summary_by_rule = [
        RuleSummary(
            rule_id=rid,
            severity=sev,
            new_count=rule_new[(rid, sev)],
            suppressed_count=rule_sup[(rid, sev)],
            files_affected=len(rule_files.get((rid, sev), set())),
        )
        for rid, sev in sorted(
            all_rule_keys,
            key=lambda k: (0 if k[1] == "error" else 1, -rule_new[k], -rule_sup[k], k[0]),
        )
    ]

    elapsed = time.perf_counter() - t0
    return RepoScanReport(
        target=target,
        tool_version=TOOL_VERSION,
        scan_root=_to_rel_posix(root) if git_info.is_git_repo and root != rel_base else ".",
        git=git_info,
        strict=strict,
        excluded_patterns=excluded_patterns,
        files_scanned=scanned_count,
        files_excluded=files_excluded,
        dirs_excluded=dirs_excluded,
        kernels_scanned=total_kernels,
        elapsed_seconds=elapsed,
        findings=active_findings,
        suppressed_findings=suppressed_findings,
        summary_by_rule=summary_by_rule,
        baseline_path=baseline_str,
    )
