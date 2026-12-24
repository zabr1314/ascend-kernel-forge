# AscendKernelForge

**Autonomous Hardware-in-the-Loop Ascend C / Triton Kernel Synthesis, Silicon Knowledge Base, Diagnostic Engine, and Anti-Cheat Verifier for Huawei Ascend NPUs (`dav-c220` 910B/910C & `arch35` Ascend 950PR/950DT).**

Generic LLM coding agents fail badly on domestic NPUs for two reasons: (1) they lack bare-metal silicon invariants (L1 512 KB cap, 32 KB physical L0A/L0B banks, Cube `<10` erratum, L2 coherence-directory storms, FFTS+ MIX launch tax), and (2) naive benchmark loops reward-hack (caching outputs, skipping L2-cold rings, ignoring `FRACTAL_NZ` weights).

**AscendKernelForge** solves both by pairing an **evolutionary hardware-in-the-loop engine** (`akf`) with **strict anti-cheat verification** — and proves itself on **two real Transformer production operator chains** on live **Huawei Ascend 910B4 (CANN 9.2.1)** silicon.

---

## Verified Live Ascend 910B4 Results (100% Anti-Cheat Passed via `akf verify`)

Both operator chains below were verified on live **Ascend 910B4** (`CANN 9.2.1`, PyTorch `2.9.0` / `torch_npu 2.9.0`, `NPUGraph` P50) using plain contiguous row-major FP16 weights (zero NZ pre-repacking) against **three fair stock baselines**:
- `aclnnPair` (`torch_npu` op + `F.linear`)
- `aclnnOut` (pre-allocated `torch.matmul(..., out=y)`)
- **`aclnnNZ`** (production `FRACTAL_NZ` weights via `torch_npu.npu_format_cast(w, 29)`)
- Plus identical `Serial` (isolating pure overlap gain) and **native-FFTS+ `MIX_AIC_1_2`** (`SyncAll<true>() + CrossCoreSetFlag<0x2, PIPE_MTE3>`).

### Warhead #2: `SwiGLU + DownProj` (`y = (SiLU(gate) * up) @ W_down^T`) — Live 3-Generation Evolution (`Gen 0 → Gen 2`)

Guided by `dav_c220_910b4.json` + `akf suggest-tiles`, **Gen 0 compiled & passed all 13 correctness + edge-case shapes + 50x mutated ACLGraph replays on the very first attempt** (`max_abs = 2.44e-4`). Two hardware-feedback mutations (`Gen 0 → Gen 1 → Gen 2`) then discovered and applied the wide-`K` HBM burst + double-buffered `L1A` invariant:

| Generation | Key Mutation | L2-Hot vs `aclnnOut` | L2-Hot vs `aclnnNZ` | L2-Cold (>320 MB) vs `aclnnOut` | L2-Cold vs `aclnnNZ` | PDL vs Native `MIX` |
|---|---|---:|---:|---:|---:|---:|
| **Gen 0** | First-shot KB-guided (`4-stage 416KB L1B`, 2D `M×K` Ping-Pong `SwiGLU`) | `17/18` (`1.198×`) | `16/18` (`1.159×`) | `13/18` (`1.038×`) | `9/18` (`1.011×`) | `36/36` |
| **Gen 1** | `BK_L1=512` (1024B HBM bursts for `K≥5120`); tested `L1A_STAGES=1` at `M≥64` | `15/18` (`1.165×`) | `15/18` (`1.141×`) | `16/18` (`1.046×`) | `11/18` (`1.023×`) | `36/36` |
| **Gen 2 (Pareto)** | **Crossover**: `BK_L1=512` double-buf (`M≤32`) + `BK_L1=256` double-buf (`M≥64`) | **`18/18` (`1.255×`)** | **`18/18` (`1.231×`)** | **`16/18` (`1.057×`)** | **`13/18` (`1.034×`)** | **`36/36`** |

- **Standalone `OurAIV SwiGLU` vs Huawei `torch_npu.npu_swiglu`**: **10 / 10 clean sweep**, **`+12.9%` to `+34.0%` (`1.51×`)** faster across `K ∈ {4096, 8192}`, `M ∈ {1..128}` (e.g., `(32, 8192)`: `11.24 → 7.42 µs`; `(64, 4096)`: `11.11 → 7.65 µs`).
- **Peak L2-Hot `SwiGLU + DownProj` wins**:
  - `(32, 4096, 8192)`: `aclnnOut 50.26` / `aclnnNZ 47.56` → **`PDL 34.79 µs`** (**`1.44×` / `+30.8%`** vs Out, **`1.37×` / `+26.9%`** vs NZ)
  - `(32, 4096, 5120)`: `aclnnOut 34.62` / `aclnnNZ 34.28` → **`PDL 24.86 µs`** (**`1.39×` / `+28.2%`** vs Out)
  - `(64, 4096, 4096)`: `aclnnOut 34.65` / `aclnnNZ 34.82` → **`PDL 25.37 µs`** (**`1.37×` / `+26.8%`** vs Out)
- **Peak L2-Cold (>320 MB) `SwiGLU + DownProj` wins**:
  - `12 / 12` clean sweep on `K ∈ {4096, 5120}` vs `aclnnOut` (up to **`+11.7%`** at `(64, 4096, 4096)`: `62.11 → 54.81 µs`, beating `aclnnNZ 62.55` by **`+12.4%`**), plus `4 / 6` wins on `K = 8192` (up to **`+9.4%`** at `(16, 4096, 8192)`).
  - *Honest boundary*: The only 2 L2-Cold losses vs `aclnnOut` are `(64, 4096, 8192)` (`-2.7%`) and `(128, 4096, 8192)` (`-11.3%`), where 910B4's 512 KB L1 physically cannot fit both double-buffered `L1A` and 2-stage `BK_L1=512` `L1B` — a physical limit removed by Ascend 950's (`arch35`) larger L1.
- Verbatim Gen 0 / Gen 1 / Gen 2 logs: [`kernels/swiglu_downproj/results/`](kernels/swiglu_downproj/results/) · Full trace: [`kernels/swiglu_downproj/evolution_trace.json`](kernels/swiglu_downproj/evolution_trace.json).

### Warhead #1: `RMSNorm + Linear` (`y = RMSNorm(x, gamma) @ W^T`) — V1 → V6 Complete Sweep

- **18 / 18 L2-Cold (>320 MB) clean sweep** vs BOTH `aclnnOut` (`1.04×–1.10×`, geomean `1.060×`) AND `FRACTAL_NZ aclnnNZ` (`1.02×–1.09×`, geomean `1.038×`), with **`+1.7%` to `+10.3%`** pure PDL overlap gain over `Serial`.
- **19 / 21 L2-Hot wins vs `aclnnOut`** (`18 / 21` vs `aclnnNZ`), up to **`1.19×` (`+16.2%`)**.
- **39 / 39 wins** of Zero-Epoch Dual-Stream PDL over single-op native-FFTS+ `MIX_AIC_1_2` (**75 / 75 combined across both `RMSNorm+Linear` and `SwiGLU+DownProj`**!).
- Full source & standalone repo: [zabr1314/ascend-pdl-rmsnorm-linear](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) · Trace: [`kernels/rmsnorm_linear/evolution_trace.json`](kernels/rmsnorm_linear/evolution_trace.json).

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
│                                #   Pluggable runners: LocalNPURunner, SSHNPURunner + OpenAI-compat LLM client
└── cli.py                       # `akf` CLI
kernels/
├── rmsnorm_linear/              # Warhead #1 verified V1->V6 trace
└── swiglu_downproj/             # Warhead #2 full Ascend C sources, bench & Gen0->Gen2 910B4 logs
```

---

## Quick Start (`akf` CLI)

```bash
pip install -e .
pytest -v

# 1. Inspect verified silicon invariants for dav-c220 (910B/910C) or arch35 (Ascend 950)
akf kb --target dav-c220
akf kb --target ascend950dt

# 2. Pre-compile static SRAM & wave-balance check (catches 512KB L1 / 32KB L0 bank bugs before touching NPU!)
akf check-sram --target dav-c220 --M 64 --N 4096 --K 8192 --BM 64 --BN 208 --BK-L1 256 --BK-L0 64 --stages 4

# 3. Rank SRAM-legal Cube tile candidates for any shape
akf suggest-tiles --target dav-c220 --M 64 --N 4096 --K 8192 --top 5

# 4. Diagnose bisheng / CANN runtime errors (507015, MTE OOB, UB overflow, SyncAll hang, stale flags)
akf diagnose path/to/build_or_run.log

# 5. Enforce anti-cheat verification gates on any benchmark log
akf verify kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen2.log
```

### Reproduce Warhead #2 (`SwiGLU + DownProj`) on Ascend 910B4
```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python3 kernels/swiglu_downproj/scripts/run_bench.py --soc Ascend910B4
```

---

## Roadmap
- **Ascend 950PR / 950DT (`arch35` / Atlas A5) Live Calibration**: Populate `arch35_ascend950.json` micro-probes and synthesize direct Cube→UB (`CrossCoreSetFlag<0x4>`) + FP8/FP4 fused kernels on first A5 silicon access.
- **W8A8 / BF16 Quantized Production Operators**: Extend Warheads to `RMSNorm + Dynamic INT8/FP8 Quant + QuantMatmul` and MoE GroupedMatmul + UnifiedBus/HCCL overlap.
- **Upstream `vllm-ascend` Integration**: Wire verified evolved kernels directly into `vllm-ascend` custom ops & multi-stream ACLGraph scheduler (see open Triton PRs [`#27983`](https://github.com/vllm-project/vllm-ascend/pull/27983), [`#27982`](https://github.com/vllm-project/vllm-ascend/pull/27982), [`#27900`](https://github.com/vllm-project/vllm-ascend/pull/27900), and RFC [`#27200`](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987)).

## License

Apache-2.0
