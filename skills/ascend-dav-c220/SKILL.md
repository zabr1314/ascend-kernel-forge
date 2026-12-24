---
name: ascend-dav-c220
description: Live-verified bare-metal silicon invariants, UB/L1/L0 dual-bank rules, Triton-Ascend & Ascend C debugging playbook for Huawei Ascend 910B4 (dav-c220, CANN 9.2.1). Drop into Claude Code, Cursor, Codex, or Antigravity with zero CLI lock-in.
---

# Huawei Ascend 910B4 (`dav-c220` · CANN 9.2.1) Hardware Memory Pack

> **Live-Silicon Verified** on Huawei Ascend 910B4 (`20 AIC + 40 AIV`, `32 GB HBM`, `192 MB L2`, `CANN 9.2.1`, `torch_npu 2.9.0`, `triton_ascend 3.6.0`).  
> *(Note: 910B1/B2 has 24 AIC/64 GB; dual-die 910C/Atlas A3 has 40–48 AIC/128 GB; recalibrate AIC core counts before deploying on non-910B4 SKUs.)*

## 1. Hard Physical Limits (Never Violate)
- **L1 SRAM = `512 KB` (`0x80000`)**, **NOT 1 MB**: Always enforce `static_assert(L1A_bytes + L1B_bytes <= 512 * 1024)`. Never use `RESIDENT_L1A` at `K > 4096`.
- **L0A / L0B = `64 KB` each (`2 × 32 KB` ping-pong banks at `0x0` and `0x8000`)**: Overlapped `LoadData + Mmad` ping-pong slots MUST be spaced by `32768` bytes (`16384` halfs), and the inner sub-loop MUST be **statically unrolled by 2** with compile-time `EVENT_ID3 / EVENT_ID4`. Otherwise hardware throws **`error 507015` (L0A/L0B read/write conflict)**.
- **Unified Buffer (UB) = `192 KB` (safe usable `<= 184 KB`)**: For wide `K >= 8192` (e.g. `12288`) in Triton-Ascend or Ascend C, tile along `K` (`BLOCK_K / CHUNK = 1024..2048`), avoid unnecessary `extract_slice` copies, and eliminate host-side `x.to(torch.float32)` pre-copies (load FP16/BF16 directly into UB and accumulate in FP32).
- **Cube Small-Tile Erratum**: Whenever `(BM / 16) * (BN / 16) < 10`, insert `AscendC::PipeBarrier<PIPE_M>()` right after `Mmad` before `SetFlag<HardEvent::M_MTE1>()`.
- **Grid Limit (`coreDim <= 65535`) & `int64` Offsets**: Never launch unbounded `grid = (cdiv(M, BLOCK_M),)` on large tensors — use persistent `min(num_aiv_cores, num_tiles)` loops and promote pointer offsets to `tl.int64`.

## 2. Cross-Core Sync & Launch-Tax Laws (Measured via 50 MHz Micro-Probes)
- **Zero-arg `SyncAll<true>()` hangs indefinitely in `KERNEL_TYPE_AIV_ONLY`**: Only valid inside FFTS+ `KERNEL_TYPE_MIX_AIC_1_2`. Keep strictly **one `KERNEL_TASK_TYPE` per `.cpp` translation unit**.
- **In `MIX_AIC_1_2`**, always issue `SetFlag/WaitFlag<MTE3_S>` before `SyncAll<true>() + CrossCoreSetFlag<0x2, PIPE_MTE3>` (AIV→AIC uses mode `<0x2>`, NOT `<0x0>`).
- **Dual-Stream PDL vs Single-Op `MIX` Crossover**: Single-op `MIX_AIC_1_2` pays **`+4.60 to +7.53 µs`** FFTS+ launch/sync overhead over true dual-stream `AIV || AIC` (even though in-kernel `CrossCoreSetFlag<0x2>` handoff is `0.29 µs`). Use **Zero-Epoch Dual-Stream PDL** for single producer-consumer pairs; reserve `MIX` for multi-stage persistent super-kernels.
- **Zero-DCCI L2 Coherence Rule**: In Dual-Stream PDL, never spin-poll `gm_dcci` tightly on 20 AIC cores (causes 3× AIV slowdown from L2 directory saturation). Use 1-shot MTE2/MTE3 flag bursts on AIV + ~64-iter scalar backoff (`~0.15 µs`) on AIC, and make ALL 20 AIC cores consume/clear flags before `my_n_total == 0` early return (`N < 320`).

## 3. High-ROI Performance & Correctness Patterns
- **20-AIC Fractal N-Split**: Split `N` across all 20 AIC cores in 16-col fractals (e.g. `N=4096 → 16×208 + 4×192`), never fixed `BN=128` (2-wave tail).
- **Wide-`K` HBM Bursts (`K >= 5120`)**: `BK_L1=512` (1024B bursts) cuts L2-cold latency `7–9 µs` **ONLY** when both `L1A_STAGES=2` and `L1B_STAGES>=2` fit in 512 KB (`M <= 32`); never drop `L1A` to single-buffered at `M >= 64`.
- **Dynamic INT8 Quantization**: Always add an explicit zero-row guard (`inv_scale = tl.where(row_max > 0.0, 127.0 / row_max, 0.0)`, `scale = row_max / 127.0`) and replace vector `vdiv` with scalar reciprocal `vmul`.
- **Anti-Cheat Verification Checklist**: Always benchmark against pre-allocated `aclnnOut`, production **`FRACTAL_NZ` (format=29)** weights, and official fused ops (`npu_add_rms_norm_dynamic_quant`) under **L2-Cold (`>320 MB` distinct buffer ring)** + **50× mutated reused-address ACLGraph replays** + `N < 320` + `K > 4096` + zero-row checks.

## 4. BiShengIR / Triton-Ascend 3.6 Vectorization Laws (Live-Verified on 910B4 via `sgl-kernel-npu#1304`)
- **Ban `tl.trans + tl.split` on Multi-Component Blocks**: In BiShengIR (`triton_ascend 3.6.0`), `tl.trans` followed by `tl.split` is **10×–30× slower** than direct 3-slice loads and triggers UB overflow; load each slice directly with separate `tl.load` calls.
- **Avoid Indirect 2D `lookup` Gathers**: Indirect 2D index lookup gathers in BiShengIR degenerate into row-by-row scalar DMA. Rewrite to a **scalar position index lookup + contiguous 1D vector DMA** load (`3.76×` pure-device / `35.16×` vs native on 910B4 `qsa_rmsnorm_mrope`).
- **Contiguous Prefill Persistent Tiling + Sequential `cos`-then-`sin` Rotation**: Launch persistent grids with `ceil(T / num_vectorcore)` work partitioning and apply rotary `cos` before `sin` sequentially in UB to **halve peak UB footprint** and prevent spills on wide head dimensions.
