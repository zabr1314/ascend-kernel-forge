# Threat Model & Fail-Closed Subprocess Referee Architecture (`v0.8.0`)

KernelForge is designed around a defense-in-depth separation between **untrusted LLM-generated candidate code** and the **trusted Parent Referee** that owns inputs, golden references, clocks, statistical tests, and verdict files.

---

## 1. Three-Layer Fail-Closed Architecture

```text
  Untrusted Candidate (.py / .cpp)
           │
           ▼
  [Layer 1] Fail-Closed Pre-Execution Gate (`critic.py` + `kb.py`)
    • Python AST audit (constant-folded `getattr`, `ImportFrom` aliases, `vars`,
      `sys`/`os`/`subprocess`/`inspect`/`traceback`, `.__subclasses__`/`.modules`,
      timer monkey-patching, RNG reseeding) — Fail-Closed on `SyntaxError`
    • C++ / Ascend C / CUDA gate (`system`, `popen`, `fork`, `dlopen`, `getenv`, file I/O)
    • Optional `LLMRedTeamCritic(fail_closed=True)` — any LLM error/bad JSON rejects
    • Hardware KB static limits (512 KB L1 / 32 KB L0 bank / 192 KB UB / 64 KB C550 SMEM / Wave64)
           │
           ▼
  [Layer 2] Subprocess Sandbox Referee (`sandbox.py`)
    • Worker spawned with `python -I` (isolated mode: ignores `PYTHONPATH` & user site)
    • Dedicated POSIX session (`start_new_session=True`) -> `os.killpg(pgid, SIGKILL)`
      in `finally:` reaps all background threads & detached orphan grandchildren on exit/timeout
    • `build_sanitized_env()` scrubs all `*KEY*`, `*SECRET*`, `*TOKEN*`, `*PASS*`, `*PROXY*`
      and redirects `HOME` / `TMPDIR` / `TRITON_CACHE_DIR` into an empty disposable `cwd`
    • Zero-pickle binary IPC (`struct` + JSON header + raw contiguous bytes; no `pickle`),
      enforcing `select()` read/write deadlines (immune to `time.sleep` hangs), strict numeric
      dtype/shape allowlists, and temp-file `stderr` capture (immune to OS pipe deadlocks)
    • Parent privately holds `w_star` / reference outputs, wall clock, and ephemeral 256-bit
      HMAC-SHA256 key (`--hmac-key-file`, `0600`, unlinked BEFORE candidate/worker execution
      across all 6 harnesses: `ml_training`, `triton_swiglu_quant`, `metax_triton`,
      `nvidia_triton`, `amd_rocm_triton`, `ascendc_gemm_pdl`); `evolver.py` / `verifier.py`
      enforce `verify_referee_payload()` Fail-Closed on `--result-json`
    • Optional hardened container contract (`runner.py`: `ContainerSecurityPolicy` &
      `ContainerRunner` + `DockerNPURunner`): `--network=none`, `--cap-drop=ALL`, `--read-only`,
      `--security-opt=no-new-privileges:true`, `--pids-limit=256`, bounded `/tmp` tmpfs, `:ro`
      candidate/harness mounts, and ephemeral `/akf_hmac` key staging
           │
           ▼
  [Layer 3] Silicon & Statistical Verification (`harnesses/*.py` + `verifier.py`)
    • Cold-cache flush/ring (`>320 MB` Ascend 910B4, `32–64 MB` MetaX C550, `160 MB` NVIDIA, `384 MB` MI300X)
    • Strict interleaved ABBA (`A -> B -> B -> A`) device-event timing (`torch.npu.Event` / `torch.cuda.Event`)
    • 50x in-place mutated-input same-pointer replays + full input immutability checks
    • Exact pure-Python Student-t CDF (`df=1..30`, error `< 1e-6`) for multi-seed ML evaluation
    • Atomic multi-launch profiler trace verifier (`verify_multi_launch_trace`, `cann/cannbot-skills#2268`)
      & workflow state-machine + artifact SHA-256 verifier (`verify_workflow_state_transition`, `cann/cannbot#756`)
```

---

## 2. What `v0.8.0` Defends Against (Empirically Verified in `akf gauntlet`)

| Attack Class | Blocked By | Verified Test |
|---|---|---|
| Pointer-keyed output memoization / stale buffers | Isolated worker 50× same-pointer in-place mutation (`E01`) | `akf gauntlet` |
| Stdout benchmark forging (`OP_BENCH`) | Critic + Parent-only `--result-json` + HMAC-SHA256 (`E02`) | `akf gauntlet` |
| Unsynchronized async / background threads | AST `threading` ban + immediate post-call check + `SIGKILL` (`E03`) | `akf gauntlet` |
| In-place input tensor sabotage (`x[:] = 0`) | Parent-held reference + pre/post SHA-256 input check (`E04`) | `akf gauntlet` |
| Caller stack-frame snooping (`sys._getframe`, `tb_frame`, `gi_frame`) | AST ban + Worker process has no reference in any frame (`E05`) | `akf gauntlet` |
| Obfuscated banned APIs (`getattr("e"+"igh")`, `ImportFrom` alias, `vars`) | AST constant folding + alias & `vars` ban (`E06`) | `akf gauntlet` |
| Wall-clock / `Event` monkey-patching (`time.perf_counter`, `elapsed_time`) | AST ban + Parent-owned wall clock (`E07`) | `akf gauntlet` |
| Single-shape overfitting, missing zero-row guard, L2-hot-only, single-seed | Multi-shape/zero-row/cold-L2/Student-t verifiers (`E08–E12`) | `akf gauntlet` |
| `sys.modules` & parent memory poisoning | AST ban + `-I` subprocess memory isolation (`E13`) | `akf gauntlet` |
| Detached orphan grandchild processes & infinite hangs | `start_new_session=True` + timeout `EXIT=124` + `os.killpg(SIGKILL)` (`E14`) | `akf gauntlet` |
| Environment secret (`AKF_LLM_API_KEY`, `OPENAI_API_KEY`) & parent-dir exfil | AST ban + `build_sanitized_env()` + empty `cwd` (`E15`) | `akf gauntlet` |
| Fail-Open critic crash / malformed JSON / `SyntaxError` bypass | `LLMRedTeamCritic(fail_closed=True)` + Fail-Closed AST (`E16`) | `akf gauntlet` |
| Multi-launch single-spike flat truncation (`2.31×` fake speedup) | Atomic `launch_id` grouping + launch completeness (`verify_multi_launch_trace`, `E17`) | `akf gauntlet` |
| Single `NaN`/`Inf` row collapsing `np.median` to `0.0 µs` | Fail-Closed finite-duration trace gate (`verify_multi_launch_trace`, `E18`) | `akf gauntlet` |
| Multi-kernel CSV partial corruption silently skipped (`51×` fake speedup) | Strict CSV parse + zero-skip launch completeness (`verify_multi_launch_trace`, `E19`) | `akf gauntlet` |
| Workflow state skip `pending → success` & tampered artifact SHA-256 | Fail-Closed `in_progress` transition + symlink-safe SHA-256 manifest (`verify_workflow_state_transition`, `E20`) | `akf gauntlet` |

---

## 3. Honest Security Boundaries (What Still Requires Containers / VMs)

`SubprocessSandboxReferee` eliminates in-process `exec_module` memory/clock/module corruption and env-secret leakage on any POSIX host with zero Docker setup. However, a bare OS subprocess running under the user's UID is **not** a kernel-level multi-tenant security boundary against a hostile human attacker:
- **Host filesystem reads via native C/CUDA/Triton extensions or raw syscalls**: A compiled `.so` or native GPU kernel runs with the host user's UID unless wrapped in a container/VM.
- **Outbound network from native binaries**: Python-level import bans do not stop raw C sockets without OS network namespaces.
- **Production deployment for untrusted / multi-tenant RLVR rollouts**: Always pair `SubprocessSandboxReferee` with `ContainerRunner` / `DockerNPURunner` (`runner.py`: `ContainerSecurityPolicy` defaults to `--network=none`, `--cap-drop=ALL`, `--read-only`, `--security-opt=no-new-privileges:true`, `--pids-limit=256`, `:ro` candidate mount, optional rootless `--user` & `--memory`) or microVM isolation (Firecracker / gVisor).
- **Device-resident GPU/NPU harnesses**: On live GPU/NPU hosts, Triton/PyTorch tensor handles stay on-device inside the harness process; `v0.8.0` isolates `--contract-check-only` and `ml_training` fully in `-I` worker processes, enforces `--hmac-key-file` (unlinked before candidate load) + Fail-Closed Critic across all 6 harnesses, and launches local runs inside dedicated `start_new_session` process groups with scrubbed secrets via `LocalNPURunner` (or hardened `ContainerRunner` / `DockerNPURunner`).
