# AscendKernelForge

**Air-Gapped Hardware-in-the-Loop Ascend C / Triton-Ascend Kernel Synthesis Engine, Silicon Knowledge Base, Immutable Verification Harnesses, and Live Ascend 910B4 Production Operator Benchmarks.**

Generic LLM coding agents fail on domestic NPUs for three reasons:
1. **Missing bare-metal silicon invariants** — they violate Ascend 910B4's physical 512 KB L1 cap, 32 KB dual-bank L0A/L0B alignment (`error 507015`), Cube `<10` erratum, 192 KB UB limit, L2 coherence-directory storms, and FFTS+ MIX launch tax.
2. **Benchmark reward hacking** — untrusted agents cache outputs across reused addresses, test only L2-hot tensors, skip `FRACTAL_NZ` baselines, or print spoofed benchmark metrics when allowed to author their own timing script.
3. **Intranet air-gap security requirements** — domestic chip vendors and enterprise R&D labs prohibit sending kernel code to overseas closed cloud APIs.

**AscendKernelForge (`akf`)** distills the silicon invariants and debugging workflows discovered while building four production Ascend 910B4 operator chains into a reusable **air-gapped domestic open-source LLM closed-loop engine** (`DeepSeek-R1/V3` or `Qwen3-Coder` via local/intranet **Ollama / vLLM / SGLang**) backed by **immutable framework-owned NPU evaluation harnesses** (`src/ascend_kernel_forge/harnesses/`).

---

## Honest Scope & Provenance (No Blurred Boundaries)

| Component | Status | Exact Provenance |
|---|---|---|
| **4 Production Operator Chains (`kernels/`)** | **Live Ascend 910B4 Verified** | Hand-engineered + multi-AI-assisted Ascend C / Triton kernels benchmarked on real **Huawei Ascend 910B4** (`CANN 9.2.1`, `torch_npu 2.9.0`, `NPUGraph` P50). Verbatim logs checked into `kernels/*/results/`. *(Note: `kernels/*/evolution_trace.json` records our human+AI engineering iteration logs on 910B4, not automated `akf evolve` runs.)* |
| **`akf evolve` Autonomous Air-Gapped Engine (`src/ascend_kernel_forge/`)** | **Engine + Immutable Harnesses CI-Verified; First Live 910B4 Capture Queued** | Full closed loop (`LLMClient` + proxy/redirect-blocked `airgap_strict` firewall + AST static lint + immutable Triton/Ascend C harnesses + raw stderr/diagnoser self-repair + `trajectory.jsonl`) verified via automated local HTTP + subprocess tests. First live **910B4 + local Ollama/vLLM** one-take capture will be committed under `forge_runs/` on the next idle 910B4 slot. |
| **`hardware_kb/dav_c220_910b4.json`** | **Live 910B4 Verified** | Exact 20 AIC / 40 AIV / 32 GB HBM / 512 KB L1 / 192 KB UB invariants measured on Ascend 910B4. (`910b`/`910c` emit an explicit recalibration warning rather than silently assuming 20 AIC.) |
| **`hardware_kb/arch35_ascend950.json`** | **Experimental (Public Source Only)** | **NOT verified on live Ascend 950 silicon** and NOT derived from NDA docs. Provisional estimates from public upstream `vllm-ascend` source (`Dockerfile.a5` / `op_kernel/arch35/`); `akf` injects an `[EXPERIMENTAL — NOT LIVE-SILICON VERIFIED]` banner into every prompt. |
| **`LocalMockNPURunner` / `--offline-demo`** | **Offline Simulation Only** | Strictly for laptop/CI testing without NPU hardware. Every log and JSONL line explicitly stamps `runner_mode: "offline_mock_simulation"` and `llm_simulated: true`. |

---

## Air-Gapped Closed-Loop Architecture

```text
PyTorch OperatorSpec (swiglu_quant / rmsnorm_linear / custom)
   │
   ▼
[Hardware KB Injection]  dav_c220_910b4.json (verified) | arch35 (experimental)
   │
   ▼
[Air-Gapped Domestic Open-Source LLM]  DeepSeek-R1/V3 · Qwen3-Coder via Ollama / vLLM / SGLang
   │   ▲  (airgap_strict=True blocks public hosts, disables HTTP_PROXY, blocks 3xx redirects,
   │   │   never auto-forwards OPENAI_API_KEY; parses `reasoning_content` & `<think>` blocks)
   ▼   │
[Pre-Compile Static Gate]  AST syntax + tl.program_id + code-inferred UB/L1/32KB-bank + zero-scale guard
   │   │
   ▼   │
[Immutable Framework Harness]  Untrusted LLM code is NEVER executed as the benchmark driver!
   │   │  - triton_swiglu_quant_harness.py: imports `launch_swiglu_quant`, runs zero-row, 50x mutated
   │   │    replays, >320MB L2-Cold ring vs torch_npu, writes signed `akf_immutable_harness_v1` JSON
   │   │  - ascendc_gemm_pdl_harness.py: compiles candidate `.cpp` via CMake/bisheng + runs NPU bench
   │   │  - Runners: LocalNPURunner | DockerNPURunner(--network=none, :ro mounts) | SSHNPURunner | Mock
   ▼   │
[Diagnoser + Raw Log Tail]  diagnoser.py + last 3.5KB raw compiler/runtime stderr/stdout + best_code
   │   │  lineage fed straight back to LLM (including EXIT=124 timeout recovery)
   ▼   │
[Anti-Cheat Verifier]  Reads immutable `--result-json` (unspoofable via candidate stdout prints)
   ▼
[Audit Trail]  trajectory.jsonl + candidates/gen*.{py,cpp} + prompts/gen*_prompt.txt + raw logs
```

---

## Live Ascend 910B4 Production Operator Results (`kernels/`)

All benchmarks below were measured on live **Ascend 910B4** (`CANN 9.2.1`, PyTorch `2.9.0` / `torch_npu 2.9.0`, `NPUGraph` P50) against fair stock baselines (`aclnnPair`, pre-allocated `aclnnOut`, production **`FRACTAL_NZ` `aclnnNZ`**, and Huawei's official fused **`torch_npu.npu_add_rms_norm_dynamic_quant`**).

### 1. Full W8A8 Transformer MLP Block (`kernels/w8a8_transformer_mlp/`)
- **Standalone `Add + RMSNorm + Dynamic INT8 Quant`** vs Huawei official fused `npu_add_rms_norm_dynamic_quant`:
  - **17 / 17** clean sweep vs 2-op `aclnn` (`1.20×–1.76×`);
  - **15 / 17 wins + 1 tie** vs official fused `npu_add_rms_norm_dynamic_quant` (`1.05×–1.17×`), e.g. `K=7168` (`12.28 → 10.99 µs`, `1.12×`), `K=8192` (`12.77 → 11.47 µs`, `1.11×`), `(32, 4096)` (`9.39 → 8.06 µs`, `1.17×`). *(1 loss at `(41, 4096)` `0.91×` due to `41 % 40 = 1` tail row.)*
- **Full W8A8 MLP Block** (`4096×4096`, `4096×5120`, `5120×5120`, `M ∈ {1..128}`):
  - **L2-Hot**: **13 / 15 wins vs `StockFusMLP`** (up to `1.15×` / `+12.7%`);
  - **L2-Cold (>320 MB INT8 weight ring)**: **11 / 15 wins vs `StockFusMLP`** (5/5 sweep on `4096×4096` up to `1.11×` / `+10.2%`; disclosed `-0.4%` to `-3.0%` losses at large-M `5120` shapes).
- Verbatim log: [`kernels/w8a8_transformer_mlp/results/910b4_w8a8_mlp_block.log`](kernels/w8a8_transformer_mlp/results/910b4_w8a8_mlp_block.log).

### 2. W8A8 `SwiGLU + Dynamic Per-Token INT8 Quant + FRACTAL_NZ QuantMatmul` (`kernels/w8a8_swiglu_quant/`)
- **Standalone Ascend C (`q_diff = 0`, `s_err <= 9.31e-10`)**: **15 / 16 wins (`1.29×–2.01×`)** vs 2-op `aclnn`. *(1 loss at `(128, 8192)` `0.96×`.)*
- **End-to-End W8A8 DownProj (`AscendC + FRACTAL_NZ npu_quant_matmul`)**: **20 / 20 clean sweep** — L2-Hot `1.07×–1.31×`, L2-Cold (>320 MB) `1.05×–1.22×`.
- **Triton-Ascend `swiglu_quant` ([vllm-project/vllm-ascend#28168](https://github.com/vllm-project/vllm-ascend/pull/28168), open upstream)**: **22 / 22 clean sweep (`1.07×–1.88×`)**, fixes `K=12288` UB overflow crash, adds zero-scale guard (`q_diff <= 1` under FP32 `inv_scale`).

### 3. FP16 `SwiGLU + DownProj` (`kernels/swiglu_downproj/`)
- **3-generation live 910B4 iteration (`Gen 0 → Gen 2`)**: L2-Hot **18/18** (`1.255×` geomean, peak `1.44×` vs `aclnnOut` / `1.37×` vs `aclnnNZ`), L2-Cold **16/18** vs `aclnnOut` (`13/18` vs `aclnnNZ`; 2 L2-Cold losses at `(64/128, 4096, 8192)` due to 512 KB L1 cap), **36/36** wins vs native FFTS+ `MIX`.

### 4. FP16 `RMSNorm + Linear` (`kernels/rmsnorm_linear/` & [ascend-pdl-rmsnorm-linear](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear))
- **18 / 18 L2-Cold (>320 MB) clean sweep** vs BOTH `aclnnOut` (`1.060×` geomean) AND `FRACTAL_NZ aclnnNZ` (`1.038×` geomean); **39 / 39** wins over single-op native `MIX`.

---

## Quick Start (`akf` CLI)

```bash
pip install -e ".[dev]"
pytest -v

# 1. Inspect Silicon KB (verified 910B4 vs experimental arch35 vs SKU fallback warning)
akf kb --target dav-c220
akf kb --target arch35

# 2. Run Air-Gapped Domestic Open-Source LLM Closed-Loop Evolution
#    a) Local Ollama (Qwen3-Coder / DeepSeek-R1) + real Ascend 910B4 via immutable harness:
akf evolve --operator swiglu_quant --preset ollama --model qwen3-coder:30b --runner local --max-gens 4

#    b) Intranet vLLM/SGLang + air-gapped Docker NPU container (--network=none, :ro mounts):
akf evolve --operator swiglu_quant --preset vllm --base-url http://10.0.0.8:8000/v1 \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B --runner docker --docker-image ascend-cann:9.2.1

#    c) Offline CI simulation smoke demo (explicitly labeled simulated; no NPU or live LLM needed):
python3 scripts/demo_closed_loop.py --offline-demo

# 3. Standalone Static Check, Failure Diagnosis & Verbatim Log Verification
akf check-sram --target dav-c220 --M 64 --N 4096 --K 8192 --BM 64 --BN 208 --BK-L1 256 --BK-L0 64 --stages 4
akf suggest-tiles --target dav-c220 --M 64 --N 4096 --K 8192 --top 5
akf diagnose path/to/build_or_run.log
akf verify kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen2.log
```

## License

Apache-2.0
