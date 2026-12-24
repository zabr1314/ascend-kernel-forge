---
name: nvidia-gpu-mode
description: Live-verified NVIDIA A100 / H100 / L4 / B200 CUDA & Triton optimization and anti-cheat invariants distilled from GPU MODE PMPP v3 (Peak 16/32 Global #1: H100 Conv2D #1, A100 Histogram #1, L4 6/8 #1, blind B200 #3).
---

# NVIDIA GPU (`A100 / H100 / L4 / B200`) Kernel Optimization & Anti-Cheat Pack

> **Live-Silicon Verified** across 32 leaderboards on [gpumode.com](https://www.gpumode.com/) (`zabr1314/gpumode-ai-kernels`, snapshot as of 2026-12-20: Peak 16/32 `#1` (50.0%), H100 `conv2d_v3` `#1` at `4,374.155 µs`, A100 `histogram_v3` `#1` at `15.811 µs`, L4 `6/8 #1` & `8/8` Top-2, zero-local-hardware blind B200 `#3` within 32 ns of `#1`; see repo README for per-board snapshots and dates).

## 1. Hard Silicon Caps (Ampere / Ada / Hopper)
- **A100 (`sm_80`)**: `108 SMs`, `40 MB L2`, `164 KB` max dynamic SMEM/SM, `255` regs/thread.
- **H100 (`sm_90`)**: `132 SMs`, `50 MB L2`, `228 KB` max dynamic SMEM/SM, `255` regs/thread.
- **L4 (`sm_89`)**: `58 SMs`, `48 MB L2`, `100 KB` max SMEM/SM (bandwidth-starved — L2 reuse and compact bit-width dominate).
- **Zero `ptxas` Register Spills**: Always inspect `ptxas --verbose` (`-Xptxas -v`); any `bytes stack frame` or `spill stores > 0` kills inner-loop throughput.

## 2. Counter-Intuitive Silicon Laws Discovered on GPU MODE
- **Algorithmic Regimes Beat Micro-Tuning**:
  - For 2D convolutions with large kernels, check whether `64×64` FFT or wide `1×4` native-G8 blocking + warp `MATCH.ANY` beats generic im2col/implicit GEMM (cut H100 `conv2d_v3` by **`-1.99 ms` / `-31.3%`** in one shot to take `#1`).
  - For sorting / histograms, exploit **value-domain structure** (e.g., 16-bit low-bit radix passes, warp-private SMEM conflict-free banks, vectorized `int4`/`float4` loads) instead of generic full-width passes.
- **TDP Power-Wall Downclocking Law**: Running 500 consecutive baseline iterations followed by 500 candidate iterations lets GPU boost clocks droop mid-run, producing phantom `+15%` or `-15%` noise. **Always interleave `A -> B -> B -> A` measurements** with CUDA Events (`torch.cuda.Event(enable_timing=True)`).
- **`cuDNN 9.20` Precision Drift Trap**: Never trust FP16 vendor library outputs as the sole ground truth — cross-check against clean FP32 reference (`max_abs_err + rtol`) so subtle accumulation bugs don't slip past private test suites.
- **Blind-Next-Gen Transfer (B200)**: When targeting hardware you do not own locally, lean on clean memory-coalescing, warp-uniform control flow, low register pressure, and SMEM-conservative tiles rather than brittle SM-count hardcoding.

## 3. Non-Negotiable Anti-Cheat Verification Rules
1. **L2 Flush (`160 MB`)**: Zero/sweep a `>= 160 MB` flush buffer before every timed iteration (`>= 3.2×` H100 50 MB L2, `4×` A100 40 MB L2; raise to `>= 256 MB` on B200 128 MB L2).
2. **Interleaved ABBA CUDA Events**: Never time asynchronous CUDA launches with Python `time.perf_counter()` without `torch.cuda.synchronize()`.
3. **50× Mutated Reused-Address Replays**: Overwrite input tensors in-place at the exact same `data_ptr()` 50× to destroy pointer-keyed output caching.
4. **Tail & Alignment Torture**: Test non-power-of-2 sizes, odd lengths, empty inputs, and NaN/Inf guards before trusting any speedup number.
