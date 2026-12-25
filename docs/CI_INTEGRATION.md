# CI Integration Guide (`akf` Pre-Flight Gate · v0.9.4)

Run Ascend 910B/910C/A3 Triton static pre-flight verification in **GitHub Actions**, **GitCode / AtomGit CI**, **GitLab CI**, or **air-gapped enterprise runners** with:
- **Zero NPU card-hours** (scans `1,574` files / `2,943` `@triton.jit` kernels in ~`14 s` on plain CPU)
- **Zero `pip install` / zero external dependencies** (pure Python 3.10+ stdlib; verified under `python3 -I -S`)
- **Zero host-path leaks** in JSON and SARIF v2.1.0 outputs
- **PR incremental regression gating (`--baseline`)**: freeze legacy debt in a committed baseline JSON and fail CI the moment any PR introduces **even 1 new** 910C P0 defect (livelock, `507035` two-sided mask / unaligned pack stride, 192 KiB UB overflow, `scf.if` UB yield, 32K–1M `int32` overflow, or sub-32B cross-AIV DMA write contention).

---

## 1. GitHub Actions — 5-Line Composite Action

Copy [github-actions-akf-gate.yml](../ci/templates/github-actions-akf-gate.yml) or drop these 5 lines into any existing workflow:

```yaml
- uses: zabr1314/ascend-kernel-forge@v0.9.4
  with:
    path: vllm_ascend/ops/triton
    baseline: .akf-baseline.json
    sarif-file: akf-results.sarif
```

To surface findings directly as inline PR annotations in **GitHub Security / Code Scanning**, add `security-events: write` and upload the emitted SARIF file with `if: always()` (SARIF is written *before* the gate exits `1` on failures):

```yaml
- name: Upload SARIF to GitHub Code Scanning
  if: always() && hashFiles('akf-results.sarif') != ''
  uses: github/codeql-action/upload-sarif@v3
  with:
    sarif_file: akf-results.sarif
    category: ascend-kernel-forge
```

### Air-Gapped / Self-Hosted GitHub Runners
Set `skip-setup-python: "true"` so the action skips `actions/setup-python@v5` and executes directly on the runner's pre-installed `python3` with zero network calls:

```yaml
- uses: zabr1314/ascend-kernel-forge@v0.9.4
  with:
    path: src/kernels
    skip-setup-python: "true"
    sarif-file: akf-results.sarif
```

---

## 2. Two-Command Incremental PR Onboarding (`--baseline`)

Large production repositories rarely start at zero historical warnings. Use multiset-fingerprinted baselines so legacy findings never block unrelated PRs, while **any new defect or duplicate introduction immediately fails CI** (immune to unrelated line-number shifts):

```bash
# 1. Freeze current baseline once (pure stdlib, works from a checkout or installed `akf`)
PYTHONPATH=/path/to/ascend-kernel-forge/src python3 -m ascend_kernel_forge.cli \
  scan-repo vllm_ascend/ops/triton \
  --exclude tests,benchmarks \
  --write-baseline .akf-baseline.json

# 2. Verify incremental gate locally (must exit 0 on unchanged tree; exits 1 on any new P0)
PYTHONPATH=/path/to/ascend-kernel-forge/src python3 -m ascend_kernel_forge.cli \
  scan-repo vllm_ascend/ops/triton \
  --exclude tests,benchmarks \
  --baseline .akf-baseline.json \
  --sarif-out akf-results.sarif \
  --json-out akf-results.json
```

---

## 3. GitCode / AtomGit / GitLab CI & Air-Gapped Intranet Runners

Copy [gitcode-ci-akf-gate.yml](../ci/templates/gitcode-ci-akf-gate.yml) into `.gitcode/workflows/` or `.gitlab-ci.yml`.

- **Connected domestic runner**: shallow-clones `https://gitcode.com/gcw_jEmkCup3/ascend-kernel-forge.git` at pinned tag `v0.9.4` and runs `python3 -m ascend_kernel_forge.ci_gate` (no PyPI access required).
- **Strict air-gapped intranet runner**: vendor/mirror `ascend-kernel-forge` once to `/opt/ascend-kernel-forge` and set `AKF_SRC_DIR=/opt/ascend-kernel-forge/src`. Zero outbound TCP connections, zero `pip`, zero `numpy`.

---

## 4. Inputs, Outputs & Exit-Code Contract

| Mechanism | Key | Default | Notes |
|---|---|---|---|
| Input (`action.yml` / `INPUT_*`) | `path` / `INPUT_PATH` | `.` | File or directory to scan |
| Input | `exclude` / `INPUT_EXCLUDE` | `""` | Comma- or newline-separated patterns (`tests,benchmarks`) |
| Input | `baseline` / `INPUT_BASELINE` | `""` | Baseline JSON path for PR diff suppression |
| Input | `strict` / `INPUT_STRICT` | `false` | Promote new warnings to exit code `1` |
| Input | `sarif-file` / `INPUT_SARIF_FILE` | `""` | Single-pass SARIF v2.1.0 output path (0 host-path leaks) |
| Input | `json-file` / `INPUT_JSON_FILE` | `""` | Single-pass JSON output path (0 host-path leaks) |
| Input | `fail-on-error` / `INPUT_FAIL_ON_ERROR` | `true` | Set `false` for non-blocking audit runs (still sets `ok=false`) |
| Output (`$GITHUB_OUTPUT`) | `ok`, `files-scanned`, `kernels-scanned`, `error-count`, `warning-count`, `suppressed-count`, `sarif-file`, `json-file` | — | Always written before exit code `1` |

### Fail-Closed Exit Codes
- **`0`**: Scan clean (zero un-baselined blocking findings), or findings present with `fail-on-error: false`.
- **`1`**: One or more new un-baselined error findings (or warnings under `strict: true`).
- **`2`**: Invalid configuration (bad boolean/integer/format, control chars in paths), missing target path, corrupt baseline JSON, or I/O failure — **always fails with exit `2` even if `fail-on-error: false`**.
