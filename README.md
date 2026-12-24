# AscendKernelForge

**Autonomous Hardware-in-the-Loop Ascend C / Triton Kernel Synthesis, Silicon Knowledge Base, Diagnostic Engine, and Anti-Cheat Verifier for Huawei Ascend NPUs (`dav-c220` 910B/910C & `arch35` Ascend 950PR/950DT).**

Generic LLM coding agents fail badly on domestic NPUs for two reasons: (1) they lack bare-metal silicon invariants (L1 512 KB cap, 32 KB physical L0A/L0B banks, Cube `<10` erratum, L2 coherence-directory storms, FFTS+ MIX launch tax), and (2) naive benchmark loops reward-hack (caching outputs, skipping L2-cold rings, ignoring `FRACTAL_NZ` weights).

**AscendKernelForge** solves both by pairing an **evolutionary hardware-in-the-loop engine** (`akf`) with **strict anti-cheat verification** — and proves itself across **three real Transformer production operator chains (FP16 & W8A8 INT8)** on live **Huawei Ascend 910B4 (CANN 9.2.1)** silicon.

---

## Verified Live Ascend 910B4 Results (4 Production Warheads)

All benchmarks below were measured on live **Ascend 910B4** (`CANN 9.2.1`, PyTorch `2.9.0` / `torch_npu 2.9.0`, `NPUGraph` P50) against fair stock baselines (`aclnnPair`, pre-allocated `aclnnOut`, production **`FRACTAL_NZ` `aclnnNZ`**, and Huawei's official fused **`torch_npu.npu_add_rms_norm_dynamic_quant`**).

### Warhead #4: Full W8A8 Transformer MLP Block (`Add+RMSNorm+Quant -> GateUp FRACTAL_NZ QMM -> SwiGLU+Quant -> DownProj FRACTAL_NZ QMM`)
*1-Pass UB-`gamma`-preloaded Ping-Pong Ascend C `aiv_add_rmsnorm_dynamic_quant` (`r_err = 0.00e+00`, `s_err <= 1.49e-08`, `q_diff = 0` on 7/8 shapes, zero-row safe, 50x mutated ACLGraph replay PASS) + Warhead #3 `aiv_swiglu_dynamic_quant` chained with Huawei's **`FRACTAL_NZ` INT8 `torch_npu.npu_quant_matmul`** — benchmarked head-to-head against BOTH 2-op `aclnn` AND Huawei's **official fused `torch_npu.npu_add_rms_norm_dynamic_quant`**.*

- **Standalone `Add + RMSNorm + Dynamic INT8 Quant` (`AscendC` vs Huawei official fused `npu_add_rms_norm_dynamic_quant`)**:
  - **17 / 17 clean sweep vs 2-op `aclnn` (`1.20×–1.76×`)**;
  - **15 / 17 wins + 1 tie vs Huawei's OFFICIAL FUSED `npu_add_rms_norm_dynamic_quant` (`1.05×–1.17×`)**, including DeepSeek-V3 `K = 7168` (`12.28 → 10.99 µs`, **`1.12×`**), Llama-3 70B `K = 8192` (`12.77 → 11.47 µs`, **`1.11×`**), `(32, 4096)` (`9.39 → 8.06 µs`, **`1.17×`**), and `(32, 5120)` (`9.46 → 8.32 µs`, **`1.14×`**). *(1 loss at `(41, 4096)` `0.91×` due to `41 % 40 = 1` tail row.)*
- **Full End-to-End W8A8 Transformer MLP Block (`4096×4096`, `4096×5120`, `5120×5120`, `M ∈ {1..128}`)**:
  - **L2-Hot**: **14 / 15 wins vs `Stock2opMLP`** (up to **`1.17×` / `+14.8%`**) and **13 / 15 wins vs `StockFusMLP`** (up to **`1.15×` / `+12.7%`** at `(32, 4096, 4096)`: `101.43 → 88.51 µs`, **`1.14×` / `+12.5%`** at `(32, 4096, 5120)`).
  - **L2-Cold (>320 MB distinct INT8 weight rings)**: **13 / 15 wins vs `Stock2opMLP`** and **11 / 15 wins vs `StockFusMLP`** — **5/5 clean sweep on `(4096, 4096)`** up to **`1.11×` / `+10.2%`** vs `StockFusMLP` (`121.54 → 109.11 µs`) and **`+9.7%`** at `M = 128` (`146.23 → 132.07 µs`). *(Disclosed caveat: slight `-0.4%` to `-3.0%` loss at `(64/128, 5120, 5120)` and `(64/128, 4096, 5120)` vs `StockFusMLP`.)*
- Full source & verbatim log: [`kernels/w8a8_transformer_mlp/`](kernels/w8a8_transformer_mlp/) · [`results/910b4_w8a8_mlp_block.log`](kernels/w8a8_transformer_mlp/results/910b4_w8a8_mlp_block.log).

### Warhead #3: Production W8A8 `SwiGLU + Dynamic Per-Token INT8 Quant + FRACTAL_NZ QuantMatmul`
*1-Pass Ping-Pong Ascend C `aiv_swiglu_dynamic_quant` (`FP16 -> INT8 + FP32 scale`, bit-exact `q_diff = 0`, `s_err <= 9.31e-10`, explicit zero-scale guard) + Optimized Triton-Ascend `swiglu_quant` ([vllm-project/vllm-ascend#28168](https://github.com/vllm-project/vllm-ascend/pull/28168)) chained directly into Huawei's production **`FRACTAL_NZ` INT8 `torch_npu.npu_quant_matmul`**.*

- **Standalone W8A8 Activation+Quant (`AscendC` vs `aclnn` 2-op `npu_swiglu + npu_dynamic_quant`)**: **15 / 16 wins (`1.29×–2.01×`)**, e.g. `(41, 4096)`: `15.59 → 7.74 µs` (**`2.01×`**); `(64, 5120)`: `17.24 → 8.72 µs` (**`1.98×`**); `(8, 2048)`: `8.20 → 4.21 µs` (**`1.94×`**). *(1 loss at `(128, 8192)` `0.96×` on the 2-pass `K > 6144` fallback.)*
- **End-to-End W8A8 MLP DownProj (`AscendC + FRACTAL_NZ npu_quant_matmul`) — 20 / 20 CLEAN SWEEP**:
  - **L2-Hot (10 / 10 wins)**: **`1.07×–1.31×` (`+6.5%` to `+24.0%`)** end-to-end (e.g., `(32, 4096, 4096)`: `36.44 → 27.71 µs`, `(128, 4096, 4096)`: `47.19 → 36.96 µs`).
  - **L2-Cold >320 MB INT8 Weight Ring (10 / 10 wins)**: **`1.05×–1.22×` (`+4.6%` to `+17.8%`)** end-to-end (e.g., `(128, 4096, 4096)`: `56.02 → 46.03 µs`, `(32, 4096, 4096)`: `48.65 → 40.53 µs`, `(64, 4096, 4096)`: `51.80 → 44.31 µs`).
- **Triton-Ascend `swiglu_quant` Optimization ([PR `#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168), open upstream)**: **22 / 22 clean sweep (`1.07×–1.88×`, zero regressions)** across all decode, unbalanced-core, nightly MoE, `need_quant=False`, and wide `K = 5120 / 7168 / 8192` shapes, PLUS fixes `K > 8192` (e.g. `12288`) UB overflow crash (`25.76 µs`) and adds an explicit zero-scale guard.
- Full source & verbatim logs: [`kernels/w8a8_swiglu_quant/`](kernels/w8a8_swiglu_quant/) · [`910b4_w8a8_full_4way.log`](kernels/w8a8_swiglu_quant/results/910b4_w8a8_full_4way.log) · [`910b4_pr4_largek_and_nightly.log`](kernels/w8a8_swiglu_quant/results/910b4_pr4_largek_and_nightly.log).

### Warhead #2: FP16 `SwiGLU + DownProj` (`y = (SiLU(gate) * up) @ W_down^T`) — Live 3-Generation Evolution (`Gen 0 → Gen 2`)

Guided by `dav_c220_910b4.json` + `akf suggest-tiles`, **Gen 0 compiled & passed all 13 correctness + edge-case shapes + 50x mutated ACLGraph replays on the very first attempt** (`max_abs = 2.44e-4`). Two hardware-feedback mutations (`Gen 0 → Gen 1 → Gen 2`) then discovered and applied the wide-`K` HBM burst + double-buffered `L1A` invariant:

| Generation | Key Mutation | L2-Hot vs `aclnnOut` | L2-Hot vs `aclnnNZ` | L2-Cold (>320 MB) vs `aclnnOut` | L2-Cold vs `aclnnNZ` | PDL vs Native `MIX` |
|---|---|---:|---:|---:|---:|---:|
| **Gen 0** | First-shot KB-guided (`4-stage 416KB L1B`, 2D `M×K` Ping-Pong `SwiGLU`) | `17/18` (`1.198×`) | `16/18` (`1.159×`) | `13/18` (`1.038×`) | `9/18` (`1.011×`) | `36/36` |
| **Gen 1** | `BK_L1=512` (1024B HBM bursts for `K≥5120`); tested `L1A_STAGES=1` at `M≥64` | `15/18` (`1.165×`) | `15/18` (`1.141×`) | `16/18` (`1.046×`) | `11/18` (`1.023×`) | `36/36` |
| **Gen 2 (Pareto)** | **Crossover**: `BK_L1=512` double-buf (`M≤32`) + `BK_L1=256` double-buf (`M≥64`) | **`18/18` (`1.255×`)** | **`18/18` (`1.231×`)** | **`16/18` (`1.057×`)** | **`13/18` (`1.034×`)** | **`36/36`** |

- **Standalone `OurAIV SwiGLU` vs Huawei `torch_npu.npu_swiglu`**: **10 / 10 clean sweep**, **`+12.9%` to `+34.0%` (`1.51×`)** faster.
- **Peak wins**: L2-Hot up to **`1.44×` (`+30.8%`)** vs `aclnnOut` / **`1.37×` (`+26.9%`)** vs `aclnnNZ`; L2-Cold `12/12` sweep on `K ∈ {4096, 5120}` up to **`1.13×` (`+11.7%`)** vs `aclnnOut` / **`+12.4%`** vs `aclnnNZ`. *(Only 2 L2-Cold losses at `(64/128, 4096, 8192)` due to 910B4's 512 KB L1 cap.)*
- Verbatim logs: [`kernels/swiglu_downproj/results/`](kernels/swiglu_downproj/results/) · Trace: [`kernels/swiglu_downproj/evolution_trace.json`](kernels/swiglu_downproj/evolution_trace.json).

### Warhead #1: FP16 `RMSNorm + Linear` (`y = RMSNorm(x, gamma) @ W^T`) — V1 → V6 Complete Sweep

- **18 / 18 L2-Cold (>320 MB) clean sweep** vs BOTH `aclnnOut` (`1.04×–1.10×`, geomean `1.060×`) AND `FRACTAL_NZ aclnnNZ` (`1.02×–1.09×`, geomean `1.038×`), with **`+1.7%` to `+10.3%`** pure PDL overlap gain over `Serial`.
- **19 / 21 L2-Hot wins vs `aclnnOut`** (`18 / 21` vs `aclnnNZ`), up to **`1.19×` (`+16.2%`)**.
- **39 / 39 wins** of Zero-Epoch Dual-Stream PDL over single-op native-FFTS+ `MIX_AIC_1_2` (**75 / 75 combined across both `RMSNorm+Linear` and `SwiGLU+DownProj`**!).
- Full standalone repo: [zabr1314/ascend-pdl-rmsnorm-linear](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) · Trace: [`kernels/rmsnorm_linear/evolution_trace.json`](kernels/rmsnorm_linear/evolution_trace.json).

---

## Architecture of `AscendKernelForge`

```text
hardware_kb/
├── dav_c220_910b4.json          # Live-verified 910B4/910C invariants, micro-probes & errata
└── arch35_ascend950.json        # Ascend 950PR/950DT (Atlas A5) target profile (CANN 9.3 / arch35:
                                 #   CrossCoreSetFlag<0x4>, useDirectFp32Ub, SIMD+SIMT, 128B, FP8/FP4)
src/ascend_kernel_forge/
├── kb.py                        # Hardware KB loader + pre-compile Static SRAM & 20-AIC wave validator
├── diagnoser.py                 # Ascend C / bisheng / CANN runtime & 50 MHz timeline error diagnoser
├── verifier.py                  # Strict Anti-Cheat log parser & gatekeeper (50x replay, L2-cold, NZ, NaN)
├── evolver.py                   # Autonomous Generate -> Static Gate -> NPU Run -> Diagnose -> Verify loop
└── cli.py                       # `akf` CLI
kernels/
├── rmsnorm_linear/              # Warhead #1 verified V1->V6 trace
├── swiglu_downproj/             # Warhead #2 full Ascend C sources, bench & Gen0->Gen2 910B4 logs
├── w8a8_swiglu_quant/           # Warhead #3 full W8A8 Ascend C + Triton sources & 4-way 910B4 logs
└── w8a8_transformer_mlp/        # Warhead #4 full W8A8 Transformer MLP Block (vs official fused CANN ops)
```

---

## Quick Start (`akf` CLI)

```bash
pip install -e .
pytest -v

akf kb --target dav-c220
akf kb --target ascend950dt
akf check-sram --target dav-c220 --M 64 --N 4096 --K 8192 --BM 64 --BN 208 --BK-L1 256 --BK-L0 64 --stages 4
akf suggest-tiles --target dav-c220 --M 64 --N 4096 --K 8192 --top 5
akf diagnose path/to/build_or_run.log
akf verify kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen2.log
```

## License

Apache-2.0
