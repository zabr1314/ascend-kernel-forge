---
name: ascend-s10-ascendc
description: Practical Ascend C vector/reduction kernel engineering & CANNJudge fast-iteration playbook for Huawei Ascend S10 competition and CANN production operators (UB ping-pong, safe 184KB budget, numeric stability, zero-regression dispatch).
---

# Huawei Ascend C Vector / Reduction & S10 Competition Playbook

> Distilled from live Ascend 910B4 (`CANN 9.2.1`) W8A8 / FP16 Ascend C production kernels (`1.29×–2.01×` standalone; `15/17` shapes faster than `npu_add_rms_norm_dynamic_quant`, `2/17` slower — see `kernels/w8a8_transformer_mlp/results/`) and Ascend AI Innovation Contest S10 (`cannjudge.cn`).

## 1. Safe UB Memory Budget & 1-Pass Ping-Pong Pattern
- Physical UB on 910B4 is **`192 KB`**; keep active working buffers **`<= 184 KB`** (leave `>= 8 KB` compiler/stack reserve).
- **1-Pass UB Preload + Double-Buffered Ping-Pong**:
  - When `K <= 4096..6144`, preload row-invariant weights (like `gamma`) once into UB, then ping-pong two `LocalTensor` tiles (`BUFFER_NUM = 2`) with `DataCopy` (MTE2) overlapped against `Vector` compute and `DataCopy` (MTE3).
  - For wide `K > 6144` (e.g. `7168 / 8192 / 12288`), cleanly dispatch a **2-pass chunked UB loop (`CHUNK = 1024` or `2048`)** instead of overflowing UB or failing compile.
- **32-Byte Alignment Everywhere**: Align every UB `AllocTensor` and `DataCopy` block length to 32 bytes (16 FP16 elements / 8 FP32 elements); handle unaligned tail elements with `DataCopyPad` or explicit scalar/masked cleanup.

## 2. Numeric Stability & Fast-Path Traps on Ascend Vector Units
- **FP32 Accumulation Mandatory for Reductions & Nonlinearities**: Cast FP16/BF16 inputs to FP32 in UB before `Sum`, `ReduceMax`, `Exp`, `Log`, `Softplus`, `Mish`, `LogSumExp`, or `RMSNorm`, then cast back only at store time.
- **Overflow / Underflow Guards**:
  - `Softplus(x)`: use `x` for `x > 20.0` (avoid `exp` overflow) and exact `log1p(exp(x))` for negative tails (avoid negative-tail underflow to `0` where reference expects small positive values).
  - `LogSumExp`: always subtract row `m = ReduceMax(x)` BEFORE `Exp(x - m)` (`m + log(sum(exp(x - m)))`); guard all-`-inf` rows cleanly.
  - `Dynamic Quant`: guard `row_max == 0.0` explicitly (`scale = 0.0`, `inv_scale = 0.0`, output `0` — zero NaN/Inf) and precompute scalar `1.0 / scale` for `Muls` instead of slow vector division.
- **Beware `Rsqrt` Micro-Regression**: On `dav-c220`, benchmark `Sqrt + scalar 1/x` vs vector `Rsqrt` on your exact shape — on small `M` RMSNorm, `Rsqrt` measured `5.04 → 11.16 µs` slower than `Sqrt + scalar reciprocal`.

## 3. Core Balancing & Compilation Hygiene
- **Avoid `41 % 40 = 1` Tail-Core Cliff**: Distribute total rows/elements across all 40 AIV cores (`base = total / cores`, `rem = total % cores`, first `rem` cores take `base + 1`), and verify odd/prime shapes (`M = 1, 7, 41, 127`) alongside multiples of 40.
- **One `KERNEL_TASK_TYPE` Per `.cpp`**: Never mix `AIV_ONLY`, `AIC_ONLY`, and `MIX_AIC_1_2` in one translation unit; guard MIX-only intrinsics behind `if constexpr`.
- **Fast Verification Loop**: Before every judge upload, test (1) exact FP32 reference parity across random + zero + extreme `±1e4` inputs, (2) odd/unaligned shapes, (3) 50× mutated reused-address replay, and (4) L2-cold timing vs stock `torch_npu` / `aclnn`.
