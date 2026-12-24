# AGENTS.md — KernelForge Thin-Verifier & Multi-Agent Protocol

> Drop this file (and any pack from `skills/`) into **Claude Code, Cursor, Codex, or Antigravity** to run the exact multi-agent hardware-in-the-loop workflow that delivered live breakthroughs across **NVIDIA GPUs (GPU MODE Peak 16/32 `#1`)**, **Huawei Ascend 910B4**, **MetaX C550 64GB (`20.22×`)**, and **LLM Pretraining (`modded-nanogpt#429` / `DualPolarMuon`)** — **with zero custom CLI lock-in**.

---

## The Core Philosophy: *The Bitter Lesson* + Thin Unhackable Verifier

1. **Keep orchestration razor-thin — let AI be AI**:
   - Do **NOT** cage frontier or open-source coding models inside rigid search templates or brittle code-generation macros.
   - Give the model the real source code, the 1-page hardware `SKILL.md` memory pack, and the raw compiler/runtime failure stack — then let it freely invent algorithms, packing layouts, and tiling schedules.
2. **Lock down ONLY the few-hundred-line Silicon Judge**:
   - The **only** hard engineering cage is an **immutable, agent-uneditable evaluation harness** (`src/ascend_kernel_forge/harnesses/`) that enforces:
     - **Cold L2 cache** (`>320 MB` distinct buffer ring on Ascend 910B4, `>128 MB` L2 flush on NVIDIA / MetaX);
     - **Interleaved ABBA timing** (cancels thermal/TDP clock throttling and cache warm-up bias);
     - **50× in-place mutated-input replays** (reuses exact device pointer addresses to destroy static output caching / memoization);
     - **Adversarial boundary suite** (all-zero rows, negative `kv_indices`, odd/unbalanced core tails, `D=256`, `K > 8192`, `N < 320`, `dtype` fallbacks);
     - **Multi-seed statistical significance** (`n >= 4` independent seeds, one-sided `p < 0.05`, wall-clock parity) for ML training recipes.
   - The Judge never negotiates: it returns **cold Pass/Fail + measured speedup + raw compiler/runtime stderr**.

---

## 5-Role Multi-Agent Division & Adversarial Loop

| Role | Responsibility | Detailed Spec |
|---|---|---|
| **1. Scout** | Mine upstream repos, RFCs, and issues; whenever 1 bug is confirmed, sweep the entire codebase for sibling files sharing the same anti-pattern (e.g. `1 → 4` sweep in `vllm-ascend#28215`). | [`playbook/roles/01_scout.md`](playbook/roles/01_scout.md) |
| **2. Solver** | Explore multiple bold algorithmic/tiling hypotheses in parallel using the target chip's 1-page `skills/*/SKILL.md` memory pack. | [`playbook/roles/02_solver.md`](playbook/roles/02_solver.md) |
| **3. Red-Team Critic** | Adversarial auditor with **VETO power** before hardware run or PR open: hunts reward hacking, missing masks, zero-scale NaN, stride-2 bugs, CI breaks, and overstated claims. | [`playbook/roles/03_red_team_critic.md`](playbook/roles/03_red_team_critic.md) |
| **4. Silicon Judge** | Executes the immutable harness on live hardware (or air-gapped Docker `--network=none`) and emits signed JSON + raw stderr tracebacks back to Solver. | [`playbook/roles/04_silicon_judge.md`](playbook/roles/04_silicon_judge.md) |
| **5. HQ Orchestrator** | Enforces per-repo PR rate limits (never spam maintainers), routes work across non-overlapping repos in parallel, kills low-ROI branches fast, and escalates key trade-offs to the human lead. | [`playbook/roles/05_hq_orchestrator.md`](playbook/roles/05_hq_orchestrator.md) |

---

## Non-Negotiable Ground Rules

- **Never fake or edit benchmark numbers**: Every published claim must link to verbatim live-silicon logs or third-party CI/PR evidence; always disclose losing shapes alongside winning shapes.
- **Never claim unverified silicon**: Forward-looking profiles (e.g. `arch35` / Ascend 950) derived from public source MUST remain explicitly tagged `EXPERIMENTAL / live_silicon_verified=false`.
- **Air-gap readiness**: For intranet R&D environments, enforce `airgap_strict=True` (Ollama / vLLM / SGLang domestic open-source endpoints only; blocks public hosts, `HTTP_PROXY`, and 3xx redirects).
- **Milestone-driven cadence**: Advance on concrete verified milestones (CI green, live-card ABBA pass, maintainer review), never arbitrary waiting calendars.
