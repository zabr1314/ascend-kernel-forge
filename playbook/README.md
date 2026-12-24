# Multi-Agent Adversarial Playbook (`playbook/`)

**This is the real secret behind KernelForge — not a giant Python framework, but a disciplined 5-role adversarial protocol you can run today in Claude Code, Cursor, Codex, Antigravity, or any air-gapped local open-source model.**

---

## Why Heavy Frameworks Fail & Why Thin Verifiers Win (*The Bitter Lesson*)

Most "AI-for-Kernels" repos over-engineer 10,000 lines of rigid AST rewriters, search trees, and prompt wrappers. Six months later, stronger models outgrow every heuristic in that wrapper — yet the wrapper still fails in production because its **benchmark harness leaks** (L2-hot numbers, cached outputs, unguarded `D=256` crashes, single-seed training noise).

**Our design flips the weight ratio 10:1:**
- **10% Thin Orchestration**: Give the AI full creative freedom to read source code, consult a 1-page hardware `SKILL.md` memory pack, and propose radical algorithmic rewrites (GQA packing, dual-stream PDL, zero-copy strided loads, `exp2` online softmax, zero-`eigh` preconditioning).
- **90% Discipline in the Protocol + Immutable Verifier**: Put an adversarial **Red-Team Critic** in front of an **unhackable few-hundred-line Silicon Judge**. The AI can invent any optimization it wants, *as long as it survives cold L2, ABBA interleaving, 50× mutated replays, edge-case torture tests, and raw hardware reality*.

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
                │            │ (Hunts reward-hacking, NaN,│
                │            │  SMEM/UB spills & CI traps)│
                │            └─────────────┬──────────────┘
                │                          │ approved
                │ raw stderr +             ▼
                │ cold metrics ┌────────────────────────────┐
                └──────────────│     4. Silicon Judge       │
                               │ (Immutable harness: L2-Cold│
                               │  ABBA, 50x replay, edges)  │
                               └─────────────┬──────────────┘
                                             │ VERIFIED PASS
                                             ▼
                                Upstream PR / Live Log / Case Study
```

---

## Role Specifications & Copy-Paste Prompts

1. **[`01_scout.md`](roles/01_scout.md)** — **Scout（侦察兵）**: Mine upstream repos, RFC trackers, and issues; turn 1 reported bug into a full-repo sibling sweep (`vllm-ascend#28215`: 1 bug → 4 kernels).
2. **[`02_solver.md`](roles/02_solver.md)** — **Solver（多路攻坚手）**: Unconstrained algorithmic & tiling synthesis guided by 1-page `skills/*/SKILL.md` memory packs.
3. **[`03_red_team_critic.md`](roles/03_red_team_critic.md)** — **Red-Team Critic（红队审计官）**: Ruthless pre-run & pre-PR veto gate against reward hacking, silent accuracy drift, and overstated claims.
4. **[`04_silicon_judge.md`](roles/04_silicon_judge.md)** — **Silicon Judge（铁面真机裁判）**: Immutable on-hardware verification contract returning cold Pass/Fail, real speedups, and raw tracebacks.
5. **[`05_hq_orchestrator.md`](roles/05_hq_orchestrator.md)** — **HQ Orchestrator（总控调度）**: Multi-repo rate-limiting, cross-chip parallelism, milestone-driven flow, and human decision gates.

---

## How to Use This Playbook in 2 Minutes (Zero CLI Required)

1. Copy the target chip's 1-page `skills/<chip>/SKILL.md` into your agent's context (or `.claude/skills/`, `.cursor/rules/`, `.agents/skills/`).
2. Copy [`AGENTS.md`](../AGENTS.md) into your workspace root.
3. Run a **Scout** pass on your target operator/RFC, spawn 2–3 parallel **Solver** hypotheses, force a fresh-context **Red-Team Critic** review (never let the Solver grade its own homework!), and execute **only** against an immutable **Silicon Judge** script.
