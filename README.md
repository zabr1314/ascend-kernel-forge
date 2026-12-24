# KernelForge (`ascend-kernel-forge` v0.5.1)

**The Bitter-Lesson Multi-Agent Playbook, Drop-In Hardware `SKILL.md` Packs, Live Evolution Case Studies & Thin Unhackable Verifier across NVIDIA GPUs, Huawei Ascend NPUs, MetaX GPUs, and LLM Pretraining.**

> **Core Belief (*The Bitter Lesson*):** Don't cage frontier or open-source coding models inside 10,000 lines of brittle search heuristics. Keep orchestration razor-thin so **AI can freely unleash AI** — and lock down **ONLY** two things:
> 1. **1-page, bare-metal-verified hardware `SKILL.md` memory packs** + a **5-role adversarial multi-agent protocol** (`AGENTS.md` + `playbook/`) that works out-of-the-box in **Claude Code, Cursor, Codex, Antigravity**, or local **Ollama/vLLM/SGLang** with zero CLI lock-in;
> 2. **A few-hundred-line immutable, agent-uneditable Silicon Judge** (`src/ascend_kernel_forge/harnesses/`) that ruthlessly kills reward hacking (L2-Cold `>320 MB` / `>128 MB`, interleaved ABBA timing, 50× mutated reused-pointer replays, edge torture suites, and multi-seed `p < 0.05` statistics).

---

## 30-Second Independent Verification Ledger（30 秒可独立核验战绩表）

Every claim below links directly to third-party public repositories, upstream PRs, maintainer comments, or verbatim live-silicon logs in this repository (status clearly separated — open PRs are never mislabeled as merged):

| Domain / Silicon | Verified Objective Milestone | Direct Third-Party Proof Links |
|---|---|---|
| **NVIDIA GPUs** (`H100 / A100 / L4 / B200`) | **GPU MODE Peak 16/32 Global `#1` (50.0%)** (verified 2026-12-20): H100 `conv2d_v3` `#1` (`4,374.155 µs`, `-31.3%`), A100 `histogram_v3` `#1` (`15.811 µs`), L4 `6/8 #1` & `8/8` Top-2, non-B200 `22/24` Top-3 | [`zabr1314/gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) |
| **LLM Pretraining** (`H100 / A100`) | **Modded-NanoGPT Track 3 `2,275` steps** (`n=16` H100 seeds, `val_ema=3.2789 < 3.28`, `p=0.00374`, `-15.43%` vs `#46`); **DualPolarMuon** (128 A100 runs, 56/56 zero-`eigh`/`svd` tests, `1.334B MoE -5.15 PPL`) | [`modded-nanogpt#429`](https://github.com/KellerJordan/modded-nanogpt/pull/429) · [`zabr1314/DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) |
| **MetaX C550 64GB** (`MXMACA` Triton 3.6) | **51 min, ¥5.22 voucher, ¥0 cash — Twin Flagship Attention PRs beating MTT S5000**: `#514` `extend_attention` (21/21 pass, **`20.22×`** official vs `19.58×` / `10.27×` ABBA, 27 min ¥2.79) + `#515` `context_attention` (**37/37 green**, core **`5.37×`** vs `3.28×` / full **`9.45×`**, 24 min ¥2.43) + Apache-2.0 C550 skill & 32 MB cold-L2 ABBA ledger | [`FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) · [`FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) · [`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) · [Cold-L2 Ledger](evidence/metax_c550_ledger.jsonl) · [Case Study 01](case_studies/01_metax_c550_extend_attention_20x.md) |
| **Huawei Ascend 910B4** (`vllm-ascend` RFC `#27461`) | **2 direct maintainer acknowledgments by `@Hao-Yuan-He`**; **4 PRs added to official RFC `#27461` tracker** (`#27900`, `#28168` `22/22 1.07×–1.88×`, `#28215` 1→4 FLA bug sweep, `#28226`), plus `#27982` (`3.39×`) & `#27983` (`1.77×–3.40×`) | [Maintainer Reply 1](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8023164679) · [Maintainer Reply 2](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832) · [`#28215`](https://github.com/vllm-project/vllm-ascend/pull/28215) · [`#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168) · [Case Study 03](case_studies/03_vllm_ascend_28215_one_to_four_bug_sweep.md) |
| **Huawei Ascend 910B4** (`FlagGems` & `SGLang`) | `FlagGems` `vector_norm`: **150/150 zero regression, up to `4.12×`**, beats native `torch_npu` **`1.57×`** (CLA green); `SGLang` `l2norm_fwd`: **7/7 up to `2.00×`** | [`FlagGems#12946`](https://github.com/flagos-ai/FlagGems/pull/12946) · [`sglang#61170`](https://github.com/sgl-project/sglang/pull/61170) · [Case Study 02](case_studies/02_ascend_flaggems_vector_norm_4x.md) |
| **Huawei CANN Official Repos** (GitCode) | `cann/catlass` Fixes `#1610` (**18/18 CI green**); `cann/ops-transformer` (**47/47 CI green**) | [`cann/catlass#2481`](https://gitcode.com/cann/catlass/pull/2481) · [`cann/ops-transformer#20573`](https://gitcode.com/cann/ops-transformer/pull/20573) |
| **Huawei Ascend 910B4 Bare-Metal + S10** | 4 live Ascend C Transformer chains (Dual-Stream PDL sweeps native `MIX` `75/75`; W8A8 beats official fused op `15/17`) + **S10 Contest (`cannjudge.cn`) rapid climb from 0 to `#106`** (Team `放弃幻想，突破封锁`) | [`kernels/`](kernels/) · [`ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) · [`RFC#27200`](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987) · [Case Study 04](case_studies/04_ascend_910b4_dual_stream_pdl_and_s10.md) |

---

## Use It in 2 Minutes — Zero CLI Lock-In (Works in Claude Code / Cursor / Codex / Antigravity)

You do **NOT** need to install a heavy framework to adopt this workflow. Start directly with the three core assets in this repo:

### 1. Drop-In 1-Page Hardware Memory Packs (`skills/`)
Copy any `SKILL.md` into your agent's skills/rules directory (`.claude/skills/`, `.cursor/rules/`, `.agents/skills/`, or system prompt):

- **[`skills/ascend-dav-c220/SKILL.md`](skills/ascend-dav-c220/SKILL.md)** — Huawei Ascend 910B4 (`dav-c220`): 512 KB L1, 32 KB L0 dual-bank (`error 507015`), 192 KB UB, `50 MHz` micro-probe `MIX` vs Dual-Stream PDL law, Zero-DCCI coherence rule, `FRACTAL_NZ` anti-cheat.
- **[`skills/metax-c550-maca/SKILL.md`](skills/metax-c550-maca/SKILL.md)** — MetaX C550 64GB (`104 APs`, `Wave64`, `8 MB L2` / `32 MB` cold flush, measured GEMM rooflines `FP32 33.9 / TF32 52.5 / BF16 155.6 / FP16 160.9 TFLOPS` + **9 Triton 3.6 compiler iron laws**: `7.7×` loop-carried 2-D pointer spill, `<=32 KB` 2-block occupancy, `acc * alpha + tl.dot` `+10–56%`, Flat-Grid `-42–58%`, `num_warps=8` corruption ban; synced with [`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend)).
- **[`skills/nvidia-gpu-mode/SKILL.md`](skills/nvidia-gpu-mode/SKILL.md)** — NVIDIA `A100 / H100 / L4 / B200`: register spill & SMEM ceilings, `>128 MB` L2 flush, interleaved TDP-drift cancellation, 50× pointer-reuse anti-cheat.
- **[`skills/ascend-s10-ascendc/SKILL.md`](skills/ascend-s10-ascendc/SKILL.md)** — Ascend C S10 Contest & bare-metal UB/Tile/Queue vectorization checklist that powered our 0 → `#106` climb.

### 2. Battle-Tested 5-Role Adversarial Protocol (`AGENTS.md` + `playbook/`)
Read **[`AGENTS.md`](AGENTS.md)** and **[`playbook/README.md`](playbook/README.md)** for the full copy-paste role prompts and handoff contracts:

| Role | What It Does | Spec & Prompt |
|---|---|---|
| **1. Scout** | Mines upstream RFCs/issues; turns 1 confirmed bug into a full-repo `1 → N` sibling sweep | [`playbook/roles/01_scout.md`](playbook/roles/01_scout.md) |
| **2. Solver** | Runs parallel algorithmic & tiling branches freely (*Bitter Lesson*) with `skills/*/SKILL.md` | [`playbook/roles/02_solver.md`](playbook/roles/02_solver.md) |
| **3. Red-Team Critic** | Separate-context auditor with **VETO power** against reward hacking, NaN, SMEM spills & CI breaks | [`playbook/roles/03_red_team_critic.md`](playbook/roles/03_red_team_critic.md) |
| **4. Silicon Judge** | Immutable harness returning only cold Pass/Fail, real speedups, and raw compiler/runtime stderr | [`playbook/roles/04_silicon_judge.md`](playbook/roles/04_silicon_judge.md) |
| **5. HQ Orchestrator** | Enforces per-repo PR rate limits, cross-chip parallelism, ROI stop-loss & human decision gates | [`playbook/roles/05_hq_orchestrator.md`](playbook/roles/05_hq_orchestrator.md) |

### 3. Live Evolution Case Studies with Human Decisions (`case_studies/`)
Every case study documents the real **"Crash → Red-Team Catch → Live Silicon Breakthrough"** trajectory plus a dedicated **《Human Decisions / 人类决策笔记》** section:

1. **[Case Study 01 — MetaX C550 Twin Flagship Attention (`#514` + `#515`)](case_studies/01_metax_c550_extend_attention_20x.md)**: **51 minutes, ¥5.22 voucher, ¥0 cash** on an unfamiliar 64 GB domestic GPU — `D=256` 64 KB SMEM crash + `7.7×` loop-carried pointer spill (`19.6 ms → 150.3 ms`) + `num_warps=8` corruption → **`20.22×`** (`#514`) & **`5.37×` core / `9.45×` full** (`#515`, `37/37` green) + signed [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl).
2. **[Case Study 02 — Ascend 910B4 `FlagGems` `vector_norm`](case_studies/02_ascend_flaggems_vector_norm_4x.md)**: Eliminating host FP32 copies, `BLOCK_MID_SUB=1`, and `coreDim > 65535` → catching small-shape split-`N` regressions → **150/150 zero regression, up to `4.12×`** (beating native `torch_npu` `1.57×`).
3. **[Case Study 03 — `vllm-ascend#28215` `1 → 4` Sibling Bug Sweep](case_studies/03_vllm_ascend_28215_one_to_four_bug_sweep.md)**: Turning RFC `#27461 §3` single-file bug into a 4-kernel fix with live 910B4 repro & PR rate-limiting discipline (twice endorsed by `@Hao-Yuan-He`).
4. **[Case Study 04 — Ascend 910B4 Dual-Stream PDL & S10 `#106`](case_studies/04_ascend_910b4_dual_stream_pdl_and_s10.md)**: Solving `error 507015`, L2 DCCI coherence storms, and `50 MHz` micro-probes exposing native `MIX` `+4.6–7.5 µs` launch tax — plus fair `FRACTAL_NZ` / L2-Cold benchmarking & honest disclosure of losing shapes.

---

## Thin Unhackable Verifier & Optional Air-Gapped CLI (`akf` v0.5.1)

For enterprise / domestic chip teams needing automated **intranet air-gapped** closed-loop runs (zero overseas cloud APIs — connects directly to **Ollama / vLLM / SGLang** serving **DeepSeek-R1 / Qwen3-Coder** with `airgap_strict=True`), this repo also ships the lightweight Python package `akf`:

```text
  skills/*/SKILL.md + hardware_kb/*.json  ──▶  Local Open-Source LLM (Ollama / vLLM / SGLang)
                                                      │   (airgap_strict=True: blocks public hosts,
                                                      ▼    HTTP_PROXY & 3xx redirects; strips <think>)
                                           AST Static Gate + Red-Team Critic (VETO)
                                                      │
                                                      ▼
                                       Immutable Silicon Judge (`harnesses/*.py`)
                                    [ascend · metax · nvidia · ml_training (LIVE!)]
                                                      │
                                                      ▼
                                  Raw Stderr + Diagnoser + `trajectory.jsonl` Loop
```

### Honest Provenance & Verification Scope

| Component / Plugin | Verification Status | Exact Provenance |
|---|---|---|
| **Ascend 910B4 Production Kernels (`kernels/`)** | **Live Ascend 910B4 Verified** | 4 Transformer chains benchmarked on live **Huawei Ascend 910B4** (`CANN 9.2.1`, `torch_npu 2.9.0`, `NPUGraph` P50) against `aclnnOut`, `FRACTAL_NZ`, and `npu_add_rms_norm_dynamic_quant`. |
| **`metax` Skill, Ledger & Plugin (`metax_c550.json`)** | **Live MetaX C550 64GB Verified** | Distilled from twin live **MetaX C550 64GB** PRs [`FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`20.22×` / `10.27×` ABBA) & [`#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) (`37/37` green, `5.37×` core / `9.45×` full) + [`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) (`commit f93ae5d`, [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl)). |
| **`nvidia` Skill & Plugin (`nvidia_hopper_ampere.json`)** | **Live GPU MODE Verified** | Distilled from [`zabr1314/gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) (Peak 16/32 Global `#1`). |
| **`ml_training` Plugin (`ml_training_harness.py`)** | **Live Multi-Seed Executable Today** | Distilled from [`DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) & [`modded-nanogpt#429`](https://github.com/KellerJordan/modded-nanogpt/pull/429). Runs **real, un-mocked 8-seed optimization** on any machine today (`-96.82%` val loss, `p < 0.00001`, `1.06×` wall-clock). |
| **Autonomous CLI (`akf evolve`)** | **Immutable Harnesses + Local HTTP Loop CI-Verified** | Full closed loop (`airgap_strict` HTTP + Red-Team Critic + AST lint + immutable harnesses + `trajectory.jsonl`) verified in `pytest` (`12/12` passing). Live 910B4 + local Ollama/vLLM one-take capture queued for next idle 910B4 slot. |
| **`hardware_kb/arch35_ascend950.json`** | **Experimental (Public Source Only)** | **NOT verified on live Ascend 950 silicon** and NOT derived from NDA docs. Provisional estimates from public upstream `vllm-ascend` source (`Dockerfile.a5` / `op_kernel/arch35/`). |

### Live Ascend 910B4 Production Operator Summary (`kernels/`)

1. **Full W8A8 Transformer MLP Block ([`kernels/w8a8_transformer_mlp/`](kernels/w8a8_transformer_mlp/))**: Standalone `Add+RMSNorm+DynamicQuant` beats official fused `npu_add_rms_norm_dynamic_quant` **15/17 (`1.05×–1.17×`)**; full W8A8 MLP beats `StockFusMLP` **13/15 L2-Hot (up to `1.15×`)** and **11/15 L2-Cold >320 MB (up to `1.11×`; disclosed small losses at large-`M` `5120`)**.
2. **W8A8 `SwiGLU + Dynamic INT8 Quant + FRACTAL_NZ QuantMatmul` ([`kernels/w8a8_swiglu_quant/`](kernels/w8a8_swiglu_quant/))**: Standalone Ascend C **15/16 (`1.29×–2.01×`)**; E2E **20/20 clean sweep** (L2-Hot `1.07×–1.31×`, L2-Cold `1.05×–1.22×`); Triton `swiglu_quant` ([`vllm-ascend#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168)) **22/22 (`1.07×–1.88×`)**.
3. **FP16 `SwiGLU + DownProj` ([`kernels/swiglu_downproj/`](kernels/swiglu_downproj/))**: 3-generation live 910B4 iteration — L2-Hot **18/18** (`1.255×` geomean, peak `1.44×`), L2-Cold **16/18** vs `aclnnOut`, **36/36** vs native `MIX`.
4. **FP16 `RMSNorm + Linear` ([`kernels/rmsnorm_linear/`](kernels/rmsnorm_linear/) & [`ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear))**: **18/18 L2-Cold** vs both `aclnnOut` (`1.060×`) & `FRACTAL_NZ aclnnNZ` (`1.038×`); **39/39** vs native `MIX`.

### Quick Start (`akf` CLI)

```bash
pip install -e ".[dev]"
pytest -v

# 1. Inspect all 4 registered backend plugins & Silicon/Rigor KBs
akf plugins
akf kb --target dav-c220
akf kb --target metax
akf kb --target nvidia
akf kb --target ml-training
akf kb --target arch35

# 2. Run LIVE multi-seed ML training evolution RIGHT NOW on any laptop (real 8-seed math, zero mocks!)
akf evolve --plugin ml_training --offline-demo --runner local --max-gens 4

# 3. Run air-gapped domestic open-source LLM closed-loop on real Ascend / MetaX / NVIDIA hardware:
akf evolve --plugin ascend --preset ollama --model qwen3-coder:30b --runner local --max-gens 4
akf evolve --plugin metax  --preset vllm --base-url http://10.0.0.8:8000/v1 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --runner local
akf evolve --plugin nvidia --preset ollama --model qwen3-coder:30b --runner local

# 4. Offline CI smoke demos (explicitly labeled simulated):
python3 scripts/demo_closed_loop.py --offline-demo
akf evolve --plugin metax --offline-demo --runner mock --max-gens 3
```

## License

Apache-2.0
