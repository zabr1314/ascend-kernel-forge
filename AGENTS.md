# AGENTS.md — KernelForge Verification & Multi-Agent Protocol

> Copy this file, `playbook/`, and your target chip pack from `skills/` into **Claude Code, Cursor, Codex, or Antigravity** to run the multi-agent protocol used across our NVIDIA GPU MODE, Huawei Ascend 910B4, MetaX C550, and `modded-nanogpt` runs — without needing the optional `akf` Python CLI.

---

## Core Principle: *The Bitter Lesson* + Separate Verifier

1. **Keep orchestration thin — let coding models explore freely**:
   - Do not trap models inside rigid code-generation macros or fixed search templates.
   - Give the model the real source code, the target chip's 1-page `skills/*/SKILL.md` notes, and raw compiler/runtime stderr — then let it propose algorithmic rewrites, packing layouts, and tiling schedules.
2. **Keep the evaluation harness outside the candidate's write scope**:
   - Every candidate is evaluated by a separate framework-owned harness (`src/ascend_kernel_forge/harnesses/`) enforcing:
     - **Cold cache**: Ascend 910B4 `>320 MB` distinct input ring (`> 192 MB` L2); MetaX C550 `32–64 MB` (`4–8× 8 MB` L2); NVIDIA `160 MB` (`>= 3.2× H100 50 MB` L2); AMD MI300X best-effort `384 MB` (`> 256 MB` L3);
     - **Interleaved ABBA timing (`A -> B -> B -> A`)** with hardware device events (`NPUGraph` P50 / `torch.npu.Event` / `torch.cuda.Event`) to cancel thermal/TDP clock drift;
     - **50× in-place mutated-input replays** at the exact same device pointer address + full input immutability checks;
     - **Boundary edge checks** (all-zero rows, non-zero negative `kv_indices`, odd/unbalanced core tails, `D=256`, `K > 8192`, `N < 320`);
     - **Exact Student-t multi-seed statistics** (`n >= 4` independent seeds, one-sided `p < 0.05`, wall-clock parity) for ML training recipes.
   - **Fail-Closed Subprocess Referee (`v0.7.0`, see [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md))**: Candidate evaluation runs inside `-I` isolated worker subprocesses (`start_new_session=True`, scrubbed secrets, `os.killpg` SIGKILL process-group cleanup, zero-pickle binary IPC, parent-held reference/oracle & HMAC-SHA256 verdict tags, `LLMRedTeamCritic(fail_closed=True)`). For multi-tenant untrusted code, pair with `DockerNPURunner` (`--network=none`, `:ro` mounts).
   - Return only pass/fail, measured timings, structured JSON (`harness_contract: "akf_immutable_harness_v1"`), and raw stderr.

---

## Five-Role Multi-Agent Division

| Role | Responsibility | Spec |
|---|---|---|
| **1. Scout** | Mine upstream repos, RFCs, and issues; whenever 1 bug is confirmed, sweep sibling files for the same pattern (`vllm-ascend#28215`: 1 → 4 kernels). | [`playbook/roles/01_scout.md`](playbook/roles/01_scout.md) |
| **2. Solver** | Explore parallel algorithmic/tiling hypotheses using the target chip's 1-page `skills/*/SKILL.md` pack. | [`playbook/roles/02_solver.md`](playbook/roles/02_solver.md) |
| **3. Red-Team Critic** | Fresh-context reviewer with **VETO power** before hardware run or PR open: checks reward hacking, missing masks, zero-scale NaN, SMEM/UB spills, and overstated claims. | [`playbook/roles/03_red_team_critic.md`](playbook/roles/03_red_team_critic.md) |
| **4. Silicon Judge** | Runs the framework-owned harness on target hardware (or `--network=none` container) and feeds structured JSON + raw stderr back to Solver. | [`playbook/roles/04_silicon_judge.md`](playbook/roles/04_silicon_judge.md) |
| **5. HQ Orchestrator** | Enforces per-repo PR rate limits, routes work across non-overlapping repos, cuts low-ROI branches early, and escalates key trade-offs to the human lead. | [`playbook/roles/05_hq_orchestrator.md`](playbook/roles/05_hq_orchestrator.md) |

---

## Ground Rules

- **Never edit or cherry-pick benchmark numbers**: Link verbatim logs or public PR evidence, and disclose losing shapes alongside wins.
- **Never mislabel unverified silicon or open PRs**: Mark forward-looking/pending profiles (`arch35`, `amd_rocm`) `EXPERIMENTAL / live_silicon_verified=false`, and clearly label open PRs as open.
- **Air-gap readiness**: In intranet R&D environments, set `airgap_strict=True` (local Ollama / vLLM / SGLang endpoints only; blocks public hosts, `HTTP_PROXY`, and 3xx redirects).
- **Milestone-driven cadence**: Advance on concrete verified milestones (CI green, live ABBA pass, maintainer review), not arbitrary waiting schedules.
