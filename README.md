# KernelForge (`ascend-kernel-forge` v0.4)

**Air-Gapped, Anti-Cheat Multi-Backend AI-for-Systems Evolution Engine across Huawei Ascend NPUs, MetaX GPUs, NVIDIA GPUs, and PyTorch ML Training Recipes.**

Generic LLM coding agents fail on bare-metal kernels and ML research optimization for three reasons:
1. **Reward Hacking** — when agents write their own timing/eval scripts, they cache outputs across reused pointers, time L2-hot buffers, cherry-pick single lucky random seeds, or hide 2× wall-clock regressions behind fewer steps.
2. **Missing Bare-Metal & Statistical Invariants** — they violate Ascend 910B4's 512 KB L1 / 32 KB dual-bank L0 (`error 507015`) / 192 KB UB caps, MetaX C550's strict **64 KB per-AP shared-memory limit** (`D=256`: `73,728 > 65,536`) & `input_precision="ieee"` MMA traps, NVIDIA SMEM/register-spill/TDP-drift rules, or zero-`eigh` / multi-seed `p < 0.05` training standards.
3. **Intranet Air-Gap Requirements** — domestic chip vendors and enterprise AI R&D labs prohibit sending kernel source code to overseas closed cloud APIs.

**KernelForge (`akf`)** distills the exact multi-agent red/blue review + immutable anti-cheat verification harness validated across **four objective-benchmark battlefields** — **NVIDIA GPU MODE (Peak 16/32 `#1`)**, **Huawei Ascend 910B4 (4 production Transformer chains + 8 Ascend PRs)**, **MetaX C550 64GB (`FlagGems-sglang#514`: `20.22×` / `10.27×` ABBA)**, and **LLM Pretraining (`modded-nanogpt#429` 2,275 steps & `DualPolarMuon` 128 A100 runs)** — into one unified, air-gapped plugin architecture.

---

## Unified 4-Plugin Architecture (`akf plugins`)

```text
                       KernelForge Core (Hardware-Agnostic)
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 1. Silicon / Rigor KB Injection (dav-c220 · metax · nvidia · ml-train) │
  │ 2. Air-Gapped LLM Client (Ollama / vLLM / SGLang -> DeepSeek / Qwen3)  │
  │    - airgap_strict=True: blocks public hosts, HTTP_PROXY & 3xx redirs  │
  │    - Native `reasoning_content` & `<think>` stripping                  │
  │ 3. AST Static Gate + Multi-Agent Red-Team Anti-Cheat Critic            │
  │ 4. Immutable Framework-Owned Harness (`akf_immutable_harness_v1` JSON) │
  │ 5. Diagnoser + Raw Log Tail + Best-Code Lineage -> `trajectory.jsonl`  │
  └───────────────────────────────┬────────────────────────────────────────┘
                                  │ BackendPlugin Registry
       ┌──────────────────┬───────┴──────────┬──────────────────┐
       ▼                  ▼                  ▼                  ▼
 [Plugin: ascend]   [Plugin: metax]    [Plugin: nvidia]   [Plugin: ml_training]
 Huawei Ascend NPU  MetaX C500/C550    NVIDIA A100/H100/  PyTorch/NumPy
 Triton & Ascend C  MXMACA Triton      L4/B200 CUDA/Trit  Optimizers
 512KB L1 / 32KB L0 64KB SMEM cap,     >128MB L2 flush,   8-seed paired t-test
 192KB UB / NZ      GQA pack, ABBA     interleaved TDP    zero-eigh AST (LIVE!)
```

---

## Honest Provenance & Verification Scope

| Component / Plugin | Verification Status | Exact Provenance |
|---|---|---|
| **Ascend 910B4 Production Kernels (`kernels/`)** | **Live Ascend 910B4 Verified** | 4 hand-engineered + multi-AI-assisted Transformer chains benchmarked on live **Huawei Ascend 910B4** (`CANN 9.2.1`, `torch_npu 2.9.0`, `NPUGraph` P50) + upstream PRs (`vllm-ascend`, `sglang`, `FlagGems#12946`, `cann/catlass#2481`). |
| **`metax` Plugin (`hardware_kb/metax_c550.json`)** | **Live MetaX C550 64GB Verified** | Distilled from live **MetaX C550 64GB** PR [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (21/21 tests passing, fixes `D=256` 64 KB SMEM crash, `20.22×` official 7-case geomean, `10.27×` independent ABBA geomean). |
| **`nvidia` Plugin (`hardware_kb/nvidia_hopper_ampere.json`)** | **Live GPU MODE Verified** | Distilled from [`zabr1314/gpumode-ai-kernels`](https://github.com/zabr1314/gpumode-ai-kernels) (Peak 16/32 Global `#1`, H100 `conv2d_v3` `#1`, A100 `histogram_v3` `#1`, L4 `6/8` `#1`). |
| **`ml_training` Plugin (`ml_training_harness.py`)** | **Live Multi-Seed Executable Today** | Distilled from [`zabr1314/DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon) (128 A100 runs) & [`modded-nanogpt#429`](https://github.com/KellerJordan/modded-nanogpt/pull/429) (`2,275` steps, `n=16` H100 seeds). Runs **real, un-mocked 8-seed optimization** on any machine today (`-96.82%` val loss, `p < 0.00001`, `1.06×` wall-clock). |
| **Autonomous Engine (`akf evolve`)** | **Immutable Harnesses + Local HTTP Loop CI-Verified** | Full closed loop (`airgap_strict` HTTP + Red-Team Critic + AST lint + immutable harnesses + `trajectory.jsonl`) verified in `pytest` (`11/11` passing). First live 910B4 + local Ollama/vLLM one-take capture queued for next idle 910B4 slot. |
| **`hardware_kb/arch35_ascend950.json`** | **Experimental (Public Source Only)** | **NOT verified on live Ascend 950 silicon** and NOT derived from NDA docs. Provisional estimates from public upstream `vllm-ascend` source (`Dockerfile.a5` / `op_kernel/arch35/`). |

---

## Live Ascend 910B4 Production Operator Results (`kernels/`)

All benchmarks below were measured on live **Ascend 910B4** (`CANN 9.2.1`, PyTorch `2.9.0` / `torch_npu 2.9.0`, `NPUGraph` P50) against fair stock baselines (`aclnnOut`, production **`FRACTAL_NZ` `aclnnNZ`**, and Huawei's official fused **`torch_npu.npu_add_rms_norm_dynamic_quant`**):

1. **Full W8A8 Transformer MLP Block (`kernels/w8a8_transformer_mlp/`)**: Standalone `Add+RMSNorm+DynamicQuant` beats official fused `npu_add_rms_norm_dynamic_quant` **15/17 (`1.05×–1.17×`)**; full W8A8 MLP beats `StockFusMLP` **13/15 L2-Hot (up to `1.15×`)** and **11/15 L2-Cold >320 MB (up to `1.11×`; disclosed small losses at large-M `5120`)**.
2. **W8A8 `SwiGLU + Dynamic INT8 Quant + FRACTAL_NZ QuantMatmul` (`kernels/w8a8_swiglu_quant/`)**: Standalone Ascend C **15/16 (`1.29×–2.01×`)**; E2E **20/20 clean sweep** (L2-Hot `1.07×–1.31×`, L2-Cold `1.05×–1.22×`); Triton `swiglu_quant` ([PR `#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168)) **22/22 (`1.07×–1.88×`)**.
3. **FP16 `SwiGLU + DownProj` (`kernels/swiglu_downproj/`)**: 3-generation live 910B4 iteration — L2-Hot **18/18** (`1.255×` geomean, peak `1.44×`), L2-Cold **16/18** vs `aclnnOut`, **36/36** vs native `MIX`.
4. **FP16 `RMSNorm + Linear` (`kernels/rmsnorm_linear/` & [ascend-pdl-rmsnorm-linear](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear))**: **18/18 L2-Cold** vs both `aclnnOut` (`1.060×`) & `FRACTAL_NZ aclnnNZ` (`1.038×`); **39/39** vs native `MIX`.

---

## Quick Start (`akf` CLI)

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
