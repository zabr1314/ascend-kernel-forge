# Case Study 03: `vllm-ascend#28215` & RFC `#27461` — How Our Scout Protocol Turned 1 Reported Bug into a 4-Kernel Sweep (Maintainer Endorsed Twice)

- **Upstream Proof (Direct Maintainer Endorsements by `@Hao-Yuan-He`)**:
  - Tracker RFC: [`vllm-project/vllm-ascend#27461`](https://github.com/vllm-project/vllm-ascend/issues/27461)
  - Maintainer Reply #1 (praising `#27900` + extra `_kda_gate` sibling catch): [`#27461#issuecomment-8023164679`](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8023164679)
  - Maintainer Reply #2 (adding `#28168`, `#28215`, `#28226` to official tracker — 4 PRs by `@zabr1314`): [`#27461#issuecomment-8028798832`](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832)
- **Key PRs**: [`#28215`](https://github.com/vllm-project/vllm-ascend/pull/28215) · [`#27900`](https://github.com/vllm-project/vllm-ascend/pull/27900) · [`#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168) · [`#28226`](https://github.com/vllm-project/vllm-ascend/pull/28226)
- **Playbook Rule Distilled**: [`playbook/roles/01_scout.md`](../playbook/roles/01_scout.md) (`1 → N` Sibling-Pattern Sweep) & [`playbook/roles/05_hq_orchestrator.md`](../playbook/roles/05_hq_orchestrator.md) (Per-Repo PR Rate Limit)

---

## 1. The Bug Pattern Hidden in Plain Sight (`RFC #27461 §3`)

RFC [`vllm-project/vllm-ascend#27461`](https://github.com/vllm-project/vllm-ascend/issues/27461) flagged a subtle multi-batch indexing bug in one Flash Linear Attention (FLA) Triton kernel (`chunk_delta_h.py`):
- When iterating over batch index `i_n` and head index `i_h` for a `[B, H, T]` tensor, the kernel computed:
  ```python
  # BUG: overwrites/aliases (i_n=1, i_h=0) with (i_n=0, i_h=1)!
  offset = (i_n + i_h) * T
  ```
  instead of:
  ```python
  # FIX: proper row-major [B, H, T] stride
  offset = (i_n * H + i_h) * T
  ```
- Single-batch unit tests (`B = 1`) completely hid the bug because `(0 + i_h) * T == (0 * H + i_h) * T`! It silently corrupted outputs whenever `B >= 2`.

---

## 2. Multi-Agent Workflow (`1 → 4` Sibling Sweep + Live 910B4 Proof)

| Phase | Role Action | Concrete Discovery & Verification |
|---|---|---|
| **Step 1** | **Scout (`1 → N` Rule)** | Refused to stop at `chunk_delta_h.py`. Swept the entire `vllm_ascend/ops/fla/` directory for every `[B, H, T]` pointer calculation and `i_n + i_h` pattern — uncovering **3 additional sibling kernels with the exact same silent multi-batch corruption**: `chunk_delta_hupdate.py`, `chunk_o.py`, and `wy_fast.py`! *(Same Scout rule earlier caught an unmentioned `_kda_gate` bug alongside `#27900`.)* |
| **Step 2** | **Red-Team Critic** | Audited optional flag paths across all 4 files and caught missing guards for `g=None`, `save_new_value=False`, and `cu_seqlens=None`, plus verified that `B=1` tests would never detect regressions unless multi-batch (`B >= 2, H >= 2`) assertions were explicitly added. |
| **Step 3** | **Silicon Judge** | Executed live before/after reproduction on **Huawei Ascend 910B4** (`CANN 9.2.1`) proving that `B >= 2` produced massive numerical corruption before the patch and exact match (`atol=1e-3`) across all 4 FLA kernels after the patch. |
| **Step 4** | **HQ Orchestrator** | Opened clean, tightly scoped PR [`#28215`](https://github.com/vllm-project/vllm-ascend/pull/28215) with verbatim 910B4 before/after repro logs, cross-linked cleanly to RFC `#27461`, and **immediately halted opening extra PRs in `vllm-ascend`** to respect maintainer review bandwidth — pivoting parallel agents to `sglang`, `FlagGems`, `FlagGems-sglang`, and `cann/catlass`. |

---

## 3. Objective Third-Party Outcome

- **Maintainer `@Hao-Yuan-He` explicitly praised the sibling-sweep habit** on `#27461` ([reply 1](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8023164679)) and **added 4 of `@zabr1314`'s PRs (`#27900`, `#28168`, `#28215`, `#28226`) directly into the official RFC `#27461` tracking checklist** ([reply 2](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832)).
- Alongside `#28215`, PR [`#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168) fixed `swiglu_quant` `K=12288` UB overflow + stride-2 indexing (**22/22 pass, `1.07×–1.88×`**), and [`#28226`](https://github.com/vllm-project/vllm-ascend/pull/28226) resolved RFC `#27461 §2` KV/indexer stride bugs.

---

## 4. Human Decisions（人类决策笔记）

> Why upstream open-source engineering is as much about *taste and restraint* as raw code speed:

1. **Enforcing the "Per-Repo PR Rate Limit"**: With multi-agent coding, it is dangerously easy to flood one upstream repository with 15 PRs in 48 hours and get ignored (or resented) as "AI PR spam." The human lead instituted a hard cap per repository and ordered HQ to pivot horizontally across non-overlapping upstream ecosystems (`vllm-ascend` → `sglang` → `FlagGems` → `FlagGems-sglang` → Huawei `cann/catlass` & `cann/ops-transformer`) once a repo's review queue filled.
2. **Requiring live 910B4 before/after reproduction before pinging maintainers**: Zero "looks right by inspection" PRs. Every fix had to fail demonstrably on live 910B4 before the patch and pass cleanly after it, so maintainers could verify the value in 30 seconds.
3. **Codifying `1 → N` sibling sweeps as a permanent Scout invariant**: Fixing only the 1 file mentioned in an issue is junior behavior; sweeping the whole directory and fixing all 4 sibling kernels in one clean PR is what earned direct maintainer recognition twice in a row.
