# KernelForge (`ascend-kernel-forge` v0.9.4)

[![CI](https://github.com/zabr1314/ascend-kernel-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/zabr1314/ascend-kernel-forge/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](pyproject.toml)

**Framework-owned evaluation harnesses, 9 hardware/compiler `SKILL.md` notes (live-verified Ascend 910C Triton 3.2.0 rules, Z3-proven `tilelang-ascend` PTO & `triton-ascend` / `FlagTree` compiler invariants, zero-NPU-hour `akf lint-triton`, bulk `akf scan-repo`, and a 5-line zero-dep GitHub/GitCode CI gate), a 5-role multi-agent workflow, and a CPU anti-cheat test suite covering NVIDIA GPUs, Huawei Ascend 910B4/910C NPUs, MetaX GPUs, AMD ROCm, and LLM pretraining.**

> **Design Principle (*The Bitter Lesson*):** Keep agent orchestration lightweight and let coding models invent algorithms and tiling schedules freely. Put engineering discipline into two artifacts:
> 1. **1-page hardware `SKILL.md` notes** + a **5-role review protocol** (`AGENTS.md` + `playbook/`) that copy into **Claude Code, Cursor, Codex, or Antigravity** without requiring the Python CLI;
> 2. **Fail-Closed Subprocess Sandbox Referee & Hardened Container Contract** (`sandbox.py` + `runner.py` + `harnesses/`, ~2.7k LOC; optional CLI/KB/verifier/evolver is ~8.9k LOC total) that isolates untrusted candidates in `-I` worker processes (`start_new_session=True`, scrubbed env, `os.killpg` SIGKILL cleanup, zero-pickle deadline `select()` IPC, unified parent-verified `--hmac-key-file` signing across all 6 harnesses, `--network=none --cap-drop=ALL --read-only` container contract, Fail-Closed Critic, plus atomic multi-launch trace & workflow SHA-256 verifiers) and blocks **`20/20` real exploits in [`akf gauntlet`](docs/ANTI_CHEAT_GAUNTLET.md)** (`0` false positives on the control checks) — see **[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md)**.

---

## Public Evidence & Upstream Links

> **Upstream PR Status (live API verified `2026-12-25`): `10 merged / 49 open` across 26 repositories & 4+ chip ecosystems** (`8` GitHub merged + `2` GitCode Huawei CANN merged; `43` GitHub open across 19 external repos + `6` GitCode CANN open across 6 repos; excludes personal repos, superseded `modded-nanogpt#425`, and closed `tilelang-musa#40/#41`).
> - **10 Officially `MERGED`**: **`tile-ai/TileOPs` 6 merged** (`#3486`, `#3488`, `#3490`, `#3494`, `#3497`, `#3498`), **`tile-ai/TileFoundry` 2 merged** (`#439`, `#440`), and **Huawei CANN 2 merged** (**`cann/ops-nn#21691`** + **`cann/cannbot-knowledge#420`**).
> - **CI & Silicon Signals on Open PRs**: `triton-lang/triton-ascend` (`#4053/#4057/#4059/#4066`) passed Ascend hardware CI checks, Huawei CANN PRs hold official CI gates green (`ops-nn#21626` `/approve + /lgtm` by `@liujie12345678`, `cannbot-skills#2268` `18/18` green with `@xutianze`), and every open PR below is tracked separately from merged work.

| Silicon / Domain | Measured / Observable Result | Direct Proof Links |
|---|---|---|
| **NVIDIA GPUs** (`H100/A100/L4/B200`) | **GPU MODE Peak 16/32 `#1` (50.0%)** (snapshot 2026-12-20): H100 `conv2d_v3` `#1` (`4,374.155 µs`, `-31.3%`), A100 `histogram_v3` `#1` (`15.811 µs`), L4 `6/8 #1`, non-B200 `22/24` Top-3 | [`zabr1314/gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) (leaderboard snapshots & dates in README) |
| **LLM Pretraining** (`H100 / A100`) | **Modded-NanoGPT Track 3 `2,275` steps** (`n=16` H100 seeds, `val_ema=3.2789`, `p=0.00374`, `-15.43%` vs `#46`; 1 open PR); **DualPolarMuon** (`128` A100 runs, 56/56 zero-`eigh` tests, `1.334B MoE -5.15 PPL`) | [`modded-nanogpt#429`](https://github.com/KellerJordan/modded-nanogpt/pull/429) · [`zabr1314/DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) |
| **MetaX C550 64GB** (`MXMACA` Triton 3.6 + TileLang 0.1.15) | **7 open PRs across 4 repos**: `vLLM-metax#407` (Wave64 decode attn) & `#408` (GLM-5-Next KDA Wave64/int32/64 KiB SRAM); `FlagGems-sglang#514` (`extend_attention`, 21/21 pass, 32 MB cold-L2 ABBA ledger **`6.48×`** vs generic Triton / **`13.27×`** vs Torch ref) & `#515` (`context_attention`, 37/37 pass, TF32 on FP32 `max_abs_err <= 4.83e-3`, ledger **`2.37×`** / **`5.64×`**); `fla#2311` (MetaX backend + 21 Wave64 `num_warps=32` fixes); `tilelang-metax#166/#167`. **TileLang 0.1.15 C550 (64 MiB cold-L2 ABBA)**: `FusedRMSNormInt8Quant` **`29.02×`** vs Eager / **`3.98×`** vs `torch.compile` (`max_lsb=1`), `FusedAddRMSNorm` **`1351.7 GB/s`** (disclosing Dense FFN `0.90×/0.93×` vs `torch.compile` & FA2 `4.1–5.7 TFLOPS` Wave64 trap) | [`vLLM-metax#407`](https://github.com/MetaX-MACA/vLLM-metax/pull/407) · [`#408`](https://github.com/MetaX-MACA/vLLM-metax/pull/408) · [`FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) · [`#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) · [`fla#2311`](https://github.com/fla-org/flash-linear-attention/pull/2311) · [`tilelang-metax#166`](https://github.com/tile-ai/tilelang-metax/pull/166) · [`#167`](https://github.com/tile-ai/tilelang-metax/pull/167) · [`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) · [32 MB ABBA Ledger](evidence/metax_c550_ledger.jsonl) |
| **Huawei Ascend 910B4/910C** (`vllm-ascend`) | **2 direct maintainer replies by `@Hao-Yuan-He`**; **4 of 7 open PRs tracked in official RFC `#27461`** (`#27900`, `#28168` `22/22 1.07×–1.88×`, `#28215` 1→4 FLA fix, `#28226`), plus `#27982` (`3.39×`), `#27983` (`1.77×–3.40×`), and **`#28332`** (Lightning Attention cross-block decay, feature split & causal NaN fix) | [Reply 1](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8023164679) · [Reply 2](https://github.com/vllm-project/vllm-ascend/issues/27461#issuecomment-8028798832) · [`#28215`](https://github.com/vllm-project/vllm-ascend/pull/28215) · [`#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168) · [`#28332`](https://github.com/vllm-project/vllm-ascend/pull/28332) |
| **Huawei Ascend 910B4/910C** (`sgl-kernel-npu` / `FlagGems` / `SGLang` / `FlagMega` / `triton-ascend` / `tilelang-ascend`) | **17 open PRs across 6 repos**: `sgl-kernel-npu#1304` (`qsa_rmsnorm_mrope` 910B4 **`3.76×`** pure-device / **`35.16×`** vs native) + `#1308/#1320`; `FlagGems#12946` (`vector_norm` 150/150 zero regression, up to `4.12×`) + `#12968/#12991`; `sglang#61170` (`l2norm_fwd` up to `2.00×`) + `#61529`; `FlagMega#42/#43`; **`triton-ascend#4053/#4057/#4059/#4066`** (Ascend A3/A5 hardware CI green); `tilelang-ascend#2111/#2112/#2114` | [`sgl-kernel-npu#1304`](https://github.com/sgl-project/sgl-kernel-npu/pull/1304) · [`FlagGems#12946`](https://github.com/flagos-ai/FlagGems/pull/12946) · [`sglang#61170`](https://github.com/sgl-project/sglang/pull/61170) · [`FlagMega#42`](https://github.com/flagos-ai/FlagMega/pull/42) · [`triton-ascend#4053`](https://github.com/triton-lang/triton-ascend/pull/4053) · [`tilelang-ascend#2111`](https://github.com/tile-ai/tilelang-ascend/pull/2111) |
| **Cross-Chip Compiler & Kernel Infra** (`TileOPs` / `TileFoundry` / `TileLang` / `vLLM` / `Mooncake` / `ROCm/aiter` / `triton`) | **`8 merged` + `11 open`**: **`TileOPs` 6 merged** (`#3486`, `#3488`, `#3490`, `#3494`, `#3497`, `#3498`) + `#3505` open; **`TileFoundry` 2 merged** (`#439`, `#440`) + `#445` open; `tilelang#5428/#5429`, `vllm#77685/#77686`, `Mooncake#6909/#6912`, `ROCm/aiter#10264/#10266`, `triton#13418` | [`TileOPs#3486`](https://github.com/tile-ai/TileOPs/pull/3486) · [`#3488`](https://github.com/tile-ai/TileOPs/pull/3488) · [`#3490`](https://github.com/tile-ai/TileOPs/pull/3490) · [`#3494`](https://github.com/tile-ai/TileOPs/pull/3494) · [`#3497`](https://github.com/tile-ai/TileOPs/pull/3497) · [`#3498`](https://github.com/tile-ai/TileOPs/pull/3498) · [`TileFoundry#439`](https://github.com/tile-ai/TileFoundry/pull/439) · [`#440`](https://github.com/tile-ai/TileFoundry/pull/440) · [`tilelang#5428`](https://github.com/tile-ai/tilelang/pull/5428) · [`#5429`](https://github.com/tile-ai/tilelang/pull/5429) |
| **Huawei CANN Repos** (GitCode) | **`2 merged` + `6 open` across 7 repos**: **`ops-nn#21691` (`MERGED`)** & **`cannbot-knowledge#420` (`MERGED`)**; open: `ops-nn#21626` (`@liujie12345678 /approve + /lgtm`), `catlass#2481` (18/18 green), `ops-transformer#20573` (47/47 green), `cannbot-skills#2268` (18/18 green; → **`E17–E19`**), `cannbot#756` (→ **`E20`**), and `cann-bench#738` (refs Issue `#599`) | [`ops-nn#21691` (MERGED)](https://gitcode.com/cann/ops-nn/pull/21691) · [`cannbot-knowledge#420` (MERGED)](https://gitcode.com/cann/cannbot-knowledge/pull/420) · [`ops-nn#21626`](https://gitcode.com/cann/ops-nn/pull/21626) · [`catlass#2481`](https://gitcode.com/cann/catlass/pull/2481) · [`ops-transformer#20573`](https://gitcode.com/cann/ops-transformer/pull/20573) · [`cannbot-skills#2268`](https://gitcode.com/cann/cannbot-skills/pull/2268) · [`cannbot#756`](https://gitcode.com/cann/cannbot/pull/756) · [`cann-bench#738`](https://gitcode.com/cann/cann-bench/pull/738) · [Issue `#599`](https://gitcode.com/cann/cann-bench/issues/599) |
| **Ascend 910B4 Bare-Metal + S10** | 4 live Ascend C chains (`kernels/` raw logs: Dual-Stream PDL beats single-op `MIX` 75/75; W8A8 beats fused op 15/17, 2/17 slower + disclosed large-M MLP losses) + S10 Contest (`cannjudge.cn`) **`#95`** | [`kernels/`](kernels/) · [`ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) · [`RFC#27200`](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987) · [Case Study 04](case_studies/04_ascend_910b4_dual_stream_pdl_and_s10.md) |

---

## Run the 20-Exploit CPU Anti-Cheat Gauntlet (~2s, Zero GPU Required)

`akf gauntlet` executes **20 real reward-hacking, sandbox-escape & upstream evaluator exploits** — including **`E17–E20` distilled directly from real Huawei CANN evaluator vulnerabilities** (`cann/cannbot-skills#2268` & `cann/cannbot#756`: `2.31×` single-spike flat truncation, `NaN → 0.0 µs` median collapse, `51×` partial CSV skip, and `pending → success` state/SHA-256 forgery), plus live `-I` subprocess `sys.modules` isolation, `os.killpg` orphan grandchild reaping, env-secret scrubbing, Fail-Closed Critic rejection, 50× mutated-pointer replays, and SHA-256 input guards — alongside **honest control checks (`C00`, 0 false positives)**:

```bash
git clone https://github.com/zabr1314/ascend-kernel-forge.git
cd ascend-kernel-forge
pip install -e ".[dev]"        # `pip install -e .` also installs numpy core dep
akf gauntlet
# Optional: re-capture synthetic CPU artifacts to `forge_runs/captured/` (won't dirty tracked `evidence/`):
python3 scripts/capture_live_trajectory.py
```

See **[`docs/ANTI_CHEAT_GAUNTLET.md`](docs/ANTI_CHEAT_GAUNTLET.md)** and **[`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md)** (committed JSON snapshot: [`evidence/gauntlet_report.json`](evidence/gauntlet_report.json)).

---

## Copy-Paste Quickstart for Claude Code / Cursor / Codex

Copy the protocol, role prompts, and target hardware skill directly into **your own kernel repository** (no CLI required):

```bash
git clone https://github.com/zabr1314/ascend-kernel-forge.git
AKF="$PWD/ascend-kernel-forge"
cd /path/to/your-kernel-repo

# 1. Claude Code
cp "$AKF/AGENTS.md" ./CLAUDE.md
mkdir -p .claude/skills && cp -r "$AKF/skills/metax-c550-maca" "$AKF/skills/ascend-dav-c220" .claude/skills/
cp -r "$AKF/playbook" ./playbook

# 2. Cursor (adds required .mdc YAML frontmatter)
mkdir -p .cursor/rules
printf -- "---\ndescription: KernelForge multi-agent verification protocol\nalwaysApply: true\n---\n\n" \
  | cat - "$AKF/AGENTS.md" > .cursor/rules/kernelforge.mdc
cp -r "$AKF/skills" ./skills && cp -r "$AKF/playbook" ./playbook

# 3. OpenAI Codex / Antigravity
cp "$AKF/AGENTS.md" ./AGENTS.md
mkdir -p .agents/skills && cp -r "$AKF/skills/"* .agents/skills/
cp -r "$AKF/playbook" ./playbook
```

Starter prompt:
> *"Read `AGENTS.md` and the target chip's `SKILL.md`. Act as Scout (`playbook/roles/01_scout.md`) on `<target_op>`, propose 2 Solver hypotheses (`playbook/roles/02_solver.md`), run a fresh Red-Team Critic pass (`playbook/roles/03_red_team_critic.md`), and benchmark only through a cold-cache ABBA harness (`playbook/roles/04_silicon_judge.md`)."*

---

## Repository Contents

### 1. Nine Drop-In 1-Page Hardware & Compiler Memory Packs (`skills/`)
- **[`skills/ascend-910c-triton/SKILL.md`](skills/ascend-910c-triton/SKILL.md)** *(Live Ascend 910C `Ascend910_9362` Verified · v0.9.4)* — 8 silicon & LLM-verified CANN 9.0.0 / Triton 3.2.0 laws from `vllm-ascend#14158` (`164/164` tests, `28/28` L2-Hot up to `29.09×`, `27/27` L2-Cold, 16-step E2E `1.612×`), `Ascend/sglang#1238` (Qwen3.6), FlagMega `dsa_paged_attention`, Qwen4 `prepare_qli_query`, and 910C `S1_fused_8k`: `int64` `tl.atomic_add` & `tl.atomic_or` livelock avoidance, 64B packed stride (`507035`), rebased 1-sided prefix masks (`507035`), fused inline-clear kernels (`7 kernels 2025 µs → 1 kernel 95 µs`), plus **`ASCEND-UB-OVERFLOW`**, **`ASCEND-INT32-LONGCTX`**, **`ASCEND-CROSS-CORE-WRITE`**, and **`ASCEND-SCFIF-UB-YIELD`** — automated on CPU by **`akf lint-triton`**, **`akf scan-repo`**, and the 5-line CI Action ([`action.yml`](action.yml)).
- **[`skills/triton-ascend-compiler/SKILL.md`](skills/triton-ascend-compiler/SKILL.md)** *(Z3 Static Proof / Source Verified · 0 NPU runs · v0.9.4)* — 9 Z3 `5.5.0`-proven compiler & driver invariants (`TM-P0-1..5` on `triton-lang/triton-ascend @ 204e11f` `TritonToStructured` + `FT-P0-1..2` / `FT-P1-3..4` on `flagos-ai/FlagTree @ b5bb830` Ascend backend): `remsi`/`divsi` affine carry loss, erased scalar masks, `ult`/`uge`→`slt`/`sge` & `i64`→`i32` truncation, zero-stride mask drops, non-commutative loop `iter_arg` operand swap, 32-bit grid overflow, and host-to-device ABI corruption.
- **[`skills/tilelang-ascend-pto/SKILL.md`](skills/tilelang-ascend-pto/SKILL.md)** *(Z3 Static Proof / Source Verified · 0 NPU runs · v0.9.2)* — 4 Z3 `5.5.0`-proven P0 compiler/codegen invariants (`TA-P0-1..4`) extracted from unmodified upstream `tile-ai/tilelang-ascend` (`origin/ascendc_pto @ d1c87a4`): COUNTER-mode vector mask elision hazard in `EmitSelectedRawClamp`, 32B-padded physical UB address tracking in `CodeGenTileLangAscendPto`, dual-AIV (`threads=2`) `AscendVidReduction` + `InjectTmpBuffer` 2× UB overrun & CANN floor breach, and `T.tile.init_sort_buf` ABI/loop-offset defects.
- **[`skills/ascend-dav-c220/SKILL.md`](skills/ascend-dav-c220/SKILL.md)** *(Live 910B4 Verified)* — 512 KB L1, 64 KB L0A/L0B (`2 × 32 KB` ping-pong banks, `error 507015`), 192 KB UB, `50 MHz` `MIX` vs Dual-Stream PDL probes, Zero-DCCI coherence, `FRACTAL_NZ`, plus 3 BiShengIR Triton 3.6 vectorization laws (`sgl-kernel-npu#1304`).
- **[`skills/metax-c550-maca/SKILL.md`](skills/metax-c550-maca/SKILL.md)** *(Live C550 64GB Verified)* — `104 APs`, `Wave64`, `8 MB L2` (`32–64 MB` flush), GEMM rooflines (`33.9 / 52.5 / 155.6 / 160.9 TFLOPS`), and **12 Triton 3.6.0 / MACA 3.9 compiler gotchas** (`7.7×` loop-carried 2-D pointer spill, `<= 32 KB` 2-block occupancy, `Wave64 num_warps <= 16`, `4 KB/thread pri_mem_sz`, `num_warps=8` `D=128` corruption).
- **[`skills/nvidia-gpu-mode/SKILL.md`](skills/nvidia-gpu-mode/SKILL.md)** *(Live GPU MODE Verified)* — `A100/H100/L4/B200` SMEM/register ceilings, `160 MB` L2 flush, ABBA CUDA Events, 50× pointer-reuse checks.
- **[`skills/ascend-s10-ascendc/SKILL.md`](skills/ascend-s10-ascendc/SKILL.md)** *(Live 910B4 / S10 `#95`)* — Ascend C UB/Tile/Queue vectorization notes.
- **[`skills/tilelang-cross-chip/SKILL.md`](skills/tilelang-cross-chip/SKILL.md)** *(Cross-Chip IR)* — Explicit `T.alloc_shared` budgeting across H100 (228 KB), C550/MI300X (64 KB), and Ascend SRAM (`tile-ai/tilelang#5428/#5429`).
- **[`skills/amd-mi300x-gfx942/SKILL.md`](skills/amd-mi300x-gfx942/SKILL.md)** *(Experimental · Pending Live ROCm)* — CDNA 3 `gfx942` Wave64 `num_warps <= 16`, 64 KB LDS/CU, best-effort `384 MB` Infinity Cache flush, MFMA alignment.

### 2. Five-Role Adversarial Workflow (`AGENTS.md` + `playbook/`)
| Role | Responsibility | Spec |
|---|---|---|
| **1. Scout** | Mine RFCs/issues; run `1 → N` sibling sweeps whenever 1 bug is confirmed | [`01_scout.md`](playbook/roles/01_scout.md) |
| **2. Solver** | Explore parallel algorithmic & tiling branches with `skills/*/SKILL.md` | [`02_solver.md`](playbook/roles/02_solver.md) |
| **3. Red-Team Critic** | Fresh-context review gate against reward hacking, NaN, SMEM spills & CI breaks | [`03_red_team_critic.md`](playbook/roles/03_red_team_critic.md) |
| **4. Silicon Judge** | Separate harness returning cold-cache pass/fail, ABBA timings & raw stderr | [`04_silicon_judge.md`](playbook/roles/04_silicon_judge.md) |
| **5. HQ Orchestrator** | Per-repo PR rate limits, cross-chip routing, stop-loss & human trade-off gates | [`05_hq_orchestrator.md`](playbook/roles/05_hq_orchestrator.md) |

### 3. Four Live Evolution Case Studies (`case_studies/`)
1. **[Case Study 01 — MetaX C550 (`#514` + `#515` + `fla#2311`)](case_studies/01_metax_c550_extend_attention_20x.md)**: 75 min C550 runtime / ¥7.67 cloud voucher — `D=256` 64 KB SMEM crash, `7.7×` pointer spill, `Wave64 num_warps=32`, and `4 KB/thread pri_mem_sz`, reconciled directly against [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl).
2. **[Case Study 02 — Ascend 910B4 `FlagGems#12946` `vector_norm`](case_studies/02_ascend_flaggems_vector_norm_4x.md)**: Eliminating FP32 host copies, `BLOCK_MID_SUB=1`, and `coreDim > 65535` → 150/150 zero regression, up to `4.12×` (up to `1.57×` over native `torch_npu`).
3. **[Case Study 03 — `vllm-ascend#28215` `1 → 4` Sibling Sweep](case_studies/03_vllm_ascend_28215_one_to_four_bug_sweep.md)**: Expanding RFC `#27461 §3` into a 4-kernel fix with live 910B4 repro & PR rate limits (acknowledged twice by `@Hao-Yuan-He`).
4. **[Case Study 04 — Ascend 910B4 Dual-Stream PDL & S10 (`#106` -> `#95`)](case_studies/04_ascend_910b4_dual_stream_pdl_and_s10.md)**: `507015` dual-bank, L2 DCCI coherence storm, `50 MHz` micro-probes exposing `MIX` `+4.6–7.5 µs` launch tax, `FRACTAL_NZ` baselines, and disclosed large-M losses.

---

## 5-Line Zero-GPU CI Pre-Flight Gate (GitHub Actions + GitCode / Air-Gapped CI)

Drop [`action.yml`](action.yml) into any Ascend Triton repository to block **new** 910C P0 bugs on every PR with **zero NPU card-hours, zero `pip install` (100% pure Python 3.10+ stdlib), SARIF v2.1.0 Code Scanning annotations, and `--baseline` legacy-debt suppression**:

```yaml
- uses: zabr1314/ascend-kernel-forge@v0.9.4
  with:
    path: vllm_ascend/ops/triton
    baseline: .akf-baseline.json
    sarif-file: akf-results.sarif
```

See **[`docs/CI_INTEGRATION.md`](docs/CI_INTEGRATION.md)**, **[`ci/templates/github-actions-akf-gate.yml`](ci/templates/github-actions-akf-gate.yml)**, and **[`ci/templates/gitcode-ci-akf-gate.yml`](ci/templates/gitcode-ci-akf-gate.yml)** (including air-gapped intranet GitCode / AtomGit runner setup).

---

## Optional Air-Gapped Verifier & CLI (`akf` v0.9.4)

For intranet environments that forbid external cloud APIs, `akf` connects to local **Ollama / vLLM / SGLang** endpoints (`airgap_strict=True`: blocks public hosts, `HTTP_PROXY`, and 3xx redirects; strips `<think>` / `reasoning_content`):

```bash
pytest -v                      # Full suite (Fail-Closed sandbox, exact Student-t CDF, harness tests, 20-exploit gauntlet, 910C AST linter, repo scanner)
akf plugins                    # List all 5 backend plugins (ascend, metax, amd_rocm, nvidia, ml_training)
akf gauntlet                   # Run live CPU 20-exploit Anti-Cheat Gauntlet (~2s)
akf lint-triton kernel.py      # Catch 910C int64 atomic livelocks, 507035 ADDR_MISALIGN & UB/scf.if bugs on CPU in <0.1s (0 NPU hours)
akf scan-repo /path/to/repo --exclude tests,benchmarks --format md      # Bulk scan 700+ files in <15s on CPU with Git SHA & rule summary
akf scan-repo /path/to/repo --write-baseline akf_baseline.json          # Snapshot current findings for incremental CI gating
akf scan-repo /path/to/repo --baseline akf_baseline.json --format sarif --output scan.sarif  # CI-ready SARIF v2.1.0 (fails only on NEW bugs)
akf kb --target 910c           # Print live-verified Ascend 910C Triton 3.2.0 / CANN 9.0.0 silicon invariants

# Synthetic CPU harness smoke test (scripted candidates `llm_simulated=true`, real 8-seed Student-t math):
akf evolve --plugin ml_training --offline-demo --runner local --max-gens 4

# Dry-run offline prompt/repair flow on a CPU laptop (explicitly labeled simulated):
akf evolve --plugin metax --offline-demo --runner mock --max-gens 3

# Live hardware closed-loop (requires local GPU/NPU + PyTorch + Triton + local Ollama/vLLM server):
akf evolve --plugin ascend   --preset ollama --model qwen3-coder:30b --runner local --max-gens 4
akf evolve --plugin metax    --preset vllm   --base-url http://10.0.0.8:8000/v1 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --runner local
akf evolve --plugin amd_rocm --preset ollama --model qwen3-coder:30b --runner local
```

### Cold-Cache Flush & Provenance Matrix

| Component / Plugin | L2 / L3 Size → Cold Flush | Verification Status | Exact Provenance & Caveats |
|---|---|---|---|
| **Ascend 910C Triton (`ascend-910c-triton`, `akf lint-triton`, `akf scan-repo`)** | `256 MB` L2-Cold flush | **Live Ascend 910C (`Ascend910_9362`) Verified** | Verified on CANN 9.0.0 / Triton 3.2.0 (`164/164` tests, `28/28` L2-Hot up to `29.09×`, `27/27` L2-Cold, 16-step E2E `1.612×`, Active-Window `torch_npu.profiler` `2025.11 → 95.00 µs` on `short_r64_p32_o32`); SRAM Cube limits remain conservative `dav-c220` defaults until re-probed. |
| **TileLang-Ascend PTO (`skills/tilelang-ascend-pto/SKILL.md`)** | `192 KiB` UB (static model) | **Z3 Static Proof / Source Verified (0 NPU runs)** | Extracted directly from unmodified `tile-ai/tilelang-ascend` (`origin/ascendc_pto @ d1c87a4`) and proven via Z3 `5.5.0` counterexample synthesis on CPU; **zero Ascend NPU runtime runs executed**. |
| **Triton-Ascend MLIR & FlagTree (`skills/triton-ascend-compiler/SKILL.md`)** | Compiler IR / Driver ABI | **Z3 Static Proof / Source Verified (0 NPU runs)** | Extracted directly from unmodified `triton-lang/triton-ascend` (`origin/main @ 204e11f`) and `flagos-ai/FlagTree` (`origin/main @ b5bb830`) and proven via Z3 `5.5.0` counterexample synthesis on CPU; **zero Ascend NPU runtime runs executed**. |
| **Ascend 910B4 (`kernels/` & `ascend`)** | `192 MB` L2 → `>320 MB` ring | **Live Ascend 910B4 Verified** | 4 Transformer chains on live 910B4 (`CANN 9.2.1`, `NPUGraph` P50) vs `aclnnOut`, `FRACTAL_NZ`, `npu_add_rms_norm_dynamic_quant` (2/17 standalone & large-M MLP losses disclosed). |
| **`metax` Skill, Ledger & Plugin** | `8 MB` L2 → `32–64 MB` (`4–8×`) | **Live MetaX C550 64GB Verified** | `#514`, `#515`, `fla#2311` + SHA-256-fingerprinted [`evidence/metax_c550_ledger.jsonl`](evidence/metax_c550_ledger.jsonl) (`openkda-multi-backend`). |
| **`nvidia` Skill & Plugin** | `40–128 MB` L2 → `160 MB` flush | **Live GPU MODE Verified** | Distilled from [`zabr1314/gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels); note 160 MB is 3.2× H100 L2 (raise for 128 MB B200 L2). |
| **`ml_training` & `akf gauntlet`** | CPU / GPU | **Live CPU Executable in CI** | Subprocess-isolated oracle (`w_star` held privately in parent) + exact Student-t (`df=1..30`, `<1e-6` error) synthetic 8-seed smoke test ([`evidence/live_ml_training_trajectory.jsonl`](evidence/live_ml_training_trajectory.jsonl), `llm_simulated=true`) + 20-exploit gauntlet ([`evidence/gauntlet_report.json`](evidence/gauntlet_report.json)). |
| **`amd_rocm` Plugin (`gfx942`)** | `256 MB` L3 → `384 MB` flush | **CPU-Verified · Pending Live ROCm** | Public CDNA 3 specs + Wave64 invariants; harness contract-checked in CI, **not yet run on live MI300X silicon**. |
| **`hardware_kb/arch35_ascend950.json`** | Unknown (public estimate) | **Experimental (Public Source Only)** | **NOT verified on live Ascend 950 silicon** and NOT derived from NDA docs. Provisional estimates from public `vllm-ascend` source (`Dockerfile.a5` / `op_kernel/arch35/`). |

## License

Apache-2.0
