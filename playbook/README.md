# Multi-Agent Adversarial Playbook (`playbook/`)

**KernelForge's core is a 5-role workflow usable directly in Claude Code, Cursor, Codex, Antigravity, or local open-source models — with no Python CLI required (the optional `akf` package is ~6.7k LOC across harnesses, CLI, KB, verifier, and evolver).**

---

## Why Thin Orchestration + Strict Verifiers Work (*The Bitter Lesson*)

Rigid search trees and hard-coded AST rewriters go stale as base models improve, yet kernel-optimization loops still fail in production whenever the **benchmark harness leaks** (L2-hot numbers, pointer-cached outputs, unguarded `D=256` crashes, single-seed training noise).

**Our split:**
- **Lightweight orchestration**: Give the model the real source code, a 1-page hardware `SKILL.md`, and raw compiler/runtime stderr so it can propose algorithmic rewrites (GQA packing, dual-stream PDL, zero-copy strided loads, `exp2` online softmax, zero-`eigh` preconditioning).
- **Strict review & evaluation boundary**: Place a fresh-context **Red-Team Critic** ahead of a framework-owned **Silicon Judge** (`src/ascend_kernel_forge/harnesses/`, ~1.5k LOC across 6 files). Any optimization is allowed if it survives cold-cache timing, ABBA interleaving, 50× mutated-pointer replays, edge checks, and real hardware execution.

---

## The 5-Role Closed Loop

```text
                       ┌────────────────────────────┐
                       │    5. HQ Orchestrator      │
                       │ (Rate limits, ROI stop-loss│
                       │  & Human Decision Gates)   │
                       └─────────────┬──────────────┘
                                     │ assigns milestone
                                     ▼
                       ┌────────────────────────────┐
                       │         1. Scout           │
                       │ (Repo/RFC/Issue sweep &    │
                       │  1 -> N sibling bug scan)  │
                       └─────────────┬──────────────┘
                                     │ verified target + spec
                                     ▼
                       ┌────────────────────────────┐
                ┌─────▶│         2. Solver          │
                │      │ (Bitter Lesson: free multi-│
                │      │  branch algo/tiling design │
                │      │  + 1-page skills/SKILL.md) │
                │      └─────────────┬──────────────┘
                │                    │ candidate patch
                │ VETO +             ▼
                │ reasons    ┌────────────────────────────┐
                ├────────────│    3. Red-Team Critic      │
                │            │ (Checks reward-hacking,NaN,│
                │            │  SMEM/UB spills & CI traps)│
                │            └─────────────┬──────────────┘
                │                          │ approved
                │ raw stderr +             ▼
                │ cold metrics ┌────────────────────────────┐
                └──────────────│     4. Silicon Judge       │
                               │ (Separate harness: L2-Cold │
                               │  ABBA, 50x replay, edges)  │
                               └─────────────┬──────────────┘
                                             │ VERIFIED PASS
                                             ▼
                                Upstream PR / Live Log / Case Study
```

---

## Role Specifications & Copy-Paste Prompts

1. **[`01_scout.md`](roles/01_scout.md)** — **Scout**: Mine upstream repos, RFC trackers, and issues; turn 1 reported bug into a full-repo sibling sweep (`vllm-ascend#28215`: 1 bug → 4 kernels).
2. **[`02_solver.md`](roles/02_solver.md)** — **Solver**: Unconstrained algorithmic & tiling synthesis guided by 1-page `skills/*/SKILL.md` notes.
3. **[`03_red_team_critic.md`](roles/03_red_team_critic.md)** — **Red-Team Critic**: Fresh-context pre-run & pre-PR veto gate against reward hacking, silent accuracy drift, and overstated claims.
4. **[`04_silicon_judge.md`](roles/04_silicon_judge.md)** — **Silicon Judge**: Framework-owned hardware evaluation contract returning cold-cache timings, pass/fail, and raw tracebacks.
5. **[`05_hq_orchestrator.md`](roles/05_hq_orchestrator.md)** — **HQ Orchestrator**: Multi-repo rate-limiting, cross-chip parallelism, milestone-driven flow, and human decision gates.

---

## Quick Usage in Your Own Repo

See the copy-paste commands for Claude Code, Cursor, and Codex in the root [`README.md`](../README.md#copy-paste-quickstart-for-claude-code--cursor--codex). Always run the **Red-Team Critic** in a separate context from the **Solver** (never let the Solver grade its own patch).
