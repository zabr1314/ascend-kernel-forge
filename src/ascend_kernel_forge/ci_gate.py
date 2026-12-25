"""Zero-dependency CI Gate entrypoint (`python3 -m ascend_kernel_forge.ci_gate`) for `v0.9.4`.

Designed for:
  - GitHub Composite Action (`action.yml` at repo root)
  - GitCode / AtomGit / GitLab CI & air-gapped enterprise runners (pure Python 3.10+ stdlib;
    zero PyPI installs, zero external network calls, zero NPU card-hours)

Security & Fail-Closed Contract:
  - Reads all parameters exclusively from `INPUT_*` environment variables (never shell-interpolated).
  - Runs ONE single AST scan pass to produce stdout report + optional SARIF v2.1.0 + JSON +
    `$GITHUB_STEP_SUMMARY` + `$GITHUB_OUTPUT`.
  - Rejects control characters / newlines in output paths and step-output values (prevents
    GitHub Actions output-command injection).
  - Exit codes:
      0 = pass (or un-baselined findings found with `INPUT_FAIL_ON_ERROR=false`)
      1 = un-baselined blocking errors (or warnings under `INPUT_STRICT=true`)
      2 = invalid configuration, missing target path, corrupt baseline, or I/O error
          (ALWAYS exits 2 even when `INPUT_FAIL_ON_ERROR=false`).
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
from collections.abc import Mapping

from .repo_scanner import RepoScanReport, scan_repository, write_baseline

_VALID_FORMATS = frozenset({"md", "text", "json", "sarif"})
_MAX_STEP_SUMMARY_BYTES = 256 * 1024  # stay well under GitHub Actions 1 MiB step summary cap


def _parse_bool(raw: str | None, *, default: bool, name: str) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r} (expected true/false)")


def _parse_non_negative_int(raw: str | None, *, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def _validate_clean_path(raw: str | None, *, name: str) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if any(ch in cleaned for ch in ("\n", "\r", "\x00")):
        raise ValueError(f"Invalid control character in {name}")
    return cleaned


def _parse_excludes(raw: str | None) -> list[str]:
    if not raw or not raw.strip():
        return []
    out: list[str] = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        for part in line.split(","):
            tok = part.strip()
            if tok:
                out.append(tok)
    return out


def _write_text(path_str: str, content: str) -> None:
    p = pathlib.Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content if content.endswith("\n") else content + "\n", encoding="utf-8")


def _write_github_outputs(output_path: str, pairs: dict[str, str]) -> None:
    p = pathlib.Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for k, v in pairs.items():
        if any(ch in v for ch in ("\n", "\r", "\x00")):
            raise ValueError(f"Refusing to write multiline/control value for GITHUB_OUTPUT key {k!r}")
        lines.append(f"{k}={v}\n")
    with p.open("a", encoding="utf-8") as fh:
        fh.writelines(lines)


def _append_step_summary(summary_path: str, report: RepoScanReport, *, max_findings: int) -> None:
    md = report.format_markdown(max_findings=max_findings)
    encoded = md.encode("utf-8")
    if len(encoded) > _MAX_STEP_SUMMARY_BYTES:
        trunc = encoded[: _MAX_STEP_SUMMARY_BYTES - 256].decode("utf-8", errors="ignore")
        md = trunc.rstrip() + "\n\n> _Summary truncated to stay within CI step-summary byte budget._\n"
    elif not md.endswith("\n"):
        md += "\n"
    p = pathlib.Path(summary_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(md)


def run_ci_gate(env: Mapping[str, str] | None = None) -> int:
    """Execute the `akf` CI gate using environment inputs (`INPUT_*`) and return exit code (0/1/2)."""
    cfg = os.environ if env is None else env
    try:
        target_path = _validate_clean_path(cfg.get("INPUT_PATH"), name="INPUT_PATH") or "."
        target = (cfg.get("INPUT_TARGET") or "ascend-910c-triton").strip() or "ascend-910c-triton"
        excludes = _parse_excludes(cfg.get("INPUT_EXCLUDE"))
        baseline_path = _validate_clean_path(cfg.get("INPUT_BASELINE"), name="INPUT_BASELINE")
        write_baseline_path = _validate_clean_path(cfg.get("INPUT_WRITE_BASELINE"), name="INPUT_WRITE_BASELINE")
        strict = _parse_bool(cfg.get("INPUT_STRICT"), default=False, name="INPUT_STRICT")
        fmt = (cfg.get("INPUT_FORMAT") or "md").strip().lower()
        if fmt not in _VALID_FORMATS:
            raise ValueError(f"Invalid INPUT_FORMAT: {fmt!r} (expected one of {sorted(_VALID_FORMATS)})")
        sarif_file = _validate_clean_path(cfg.get("INPUT_SARIF_FILE"), name="INPUT_SARIF_FILE")
        json_file = _validate_clean_path(cfg.get("INPUT_JSON_FILE"), name="INPUT_JSON_FILE")
        max_findings = _parse_non_negative_int(cfg.get("INPUT_MAX_FINDINGS"), default=100, name="INPUT_MAX_FINDINGS")
        fail_on_error = _parse_bool(cfg.get("INPUT_FAIL_ON_ERROR"), default=True, name="INPUT_FAIL_ON_ERROR")
        emit_summary = _parse_bool(cfg.get("INPUT_STEP_SUMMARY"), default=True, name="INPUT_STEP_SUMMARY")
        gh_output = _validate_clean_path(cfg.get("GITHUB_OUTPUT"), name="GITHUB_OUTPUT")
        gh_summary = _validate_clean_path(cfg.get("GITHUB_STEP_SUMMARY"), name="GITHUB_STEP_SUMMARY")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        rep = scan_repository(
            target_path,
            target=target,
            exclude=excludes,
            baseline_path=baseline_path,
            strict=strict,
        )
        if write_baseline_path:
            write_baseline(rep, write_baseline_path)
        if sarif_file:
            _write_text(sarif_file, json.dumps(rep.to_sarif(), indent=2, ensure_ascii=False))
        if json_file:
            _write_text(json_file, json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
        if emit_summary and gh_summary:
            _append_step_summary(gh_summary, rep, max_findings=max_findings)
        if gh_output:
            _write_github_outputs(
                gh_output,
                {
                    "ok": "true" if rep.ok else "false",
                    "files-scanned": str(rep.files_scanned),
                    "kernels-scanned": str(rep.kernels_scanned),
                    "error-count": str(len(rep.errors)),
                    "warning-count": str(len(rep.warnings)),
                    "suppressed-count": str(len(rep.suppressed_findings)),
                    "sarif-file": sarif_file or "",
                    "json-file": json_file or "",
                },
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if fmt == "json":
        rendered = json.dumps(rep.to_dict(), indent=2, ensure_ascii=False)
    elif fmt == "sarif":
        rendered = json.dumps(rep.to_sarif(), indent=2, ensure_ascii=False)
    elif fmt == "md":
        rendered = rep.format_markdown(max_findings=max_findings)
    else:
        rendered = rep.format_text(max_findings=max_findings)
    print(rendered, end="" if rendered.endswith("\n") else "\n")

    if rep.ok:
        return 0
    return 1 if fail_on_error else 0


def main() -> int:
    return run_ci_gate()


if __name__ == "__main__":
    sys.exit(main())
