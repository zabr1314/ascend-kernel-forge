---
name: metax-c550-maca
description: Live-verified MetaX C550 64GB (MACA 3.9, Triton 3.6.0, 104 APs, Wave64, 64KB SRAM/AP, 4KB/thread pri_mem_sz) hardware notes: measured GEMM rooflines (FP16 160.9 / BF16 155.6 / TF32 52.5 / FP32 33.9 TFLOPS) + 12 Triton 3.6.0 compiler gotchas from FlagGems-sglang#514, #515 & fla-org/flash-linear-attention#2311.
---

# MetaX C550 64GB (`maca` arch 80, Wave64) Hardware Memory Pack

> **Live-Silicon Verified** on **MetaX C550 64GB** (`sGPU-M: Disabled`, Driver `3.100.1`, MACA `3.9.0.31`, PyTorch `2.10.0+metax3.9.0.8`, Triton `3.6.0`) across **3 open upstream PRs (75 min C550 runtime, ¥7.67 cloud voucher)**:
> - [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`extend_attention`, 21/21 pass; committed 32 MB ABBA ledger: `6.48×` vs generic Triton / `13.27×` vs Torch ref; PR table: `20.22×` official 7-case / `10.27×` 14-case ABBA; 27 min / `¥2.79`)
> - [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) (`context_attention`, 37/37 pass, TF32 on FP32 `max_abs_err <= 4.83e-3`; committed ledger: `2.37×` vs generic Triton / `5.64×` vs Torch ref; PR table: `5.37×` core 6 / `9.45×` all 10; 24 min / `¥2.43`)
> - [`fla-org/flash-linear-attention#2311`](https://github.com/fla-org/flash-linear-attention/pull/2311) (first full MetaX backend in `fla`, 21 Wave64 `num_warps=32` fixes + 64 KB `check_shared_mem` fix, `chunk_kda` `55.10×`; 24 min / `¥2.45`)
> - Co-maintained with Apache-2.0 companion repo [`zabr1314/openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend); SHA-256-fingerprinted 32 MB cold-L2 ABBA ledger in [`evidence/metax_c550_ledger.jsonl`](../../evidence/metax_c550_ledger.jsonl).

## 1. Empirically Verified Hardware Constants & GEMM Rooflines
- **APs / SMs**: `104` (`multi_processor_count = 104`), **`warp_size = 64` (Wave64)**, max `1,024` threads/block → **`num_warps <= 16`**.
- **Per-AP Shared Memory Hard Cap**: **`65,536 bytes` (64 KB)** — verified directly via Triton 3.6.0 `OutOfResources` (`Required: 73728, Hardware limit: 65536`).
- **Per-Thread Private Memory Hard Cap**: **`4 KB/thread` (`pri_mem_sz`)** (`mc_platform.cpp: The system is set to :4 KB/Thread`).
- **L2 Cache**: **`8 MB`** (`L2_cache_size = 8 MB`); flush **`32 MB` (`4× L2`)** for cold-cache ABBA timing.
- **Measured Batched GEMM Roofline (`256 × 2048 × 2048 × 128`)**:
  - `FP32 (IEEE)`: **`33.9 TFLOPS`** · `FP32 (TF32 MMA)`: **`52.5 TFLOPS`** · `BF16 MMA`: **`155.6 TFLOPS`** · `FP16 MMA`: **`160.9 TFLOPS`**.

## 2. Live-Verified MetaX C550 Attention Tiling Table
| Operator / Regime | `BLOCK_M` | `BLOCK_N` | `num_stages` | `num_warps` | Key Insight |
|---|---:|---:|---:|---:|---|
| BF16/FP16 `extend_attention` (`D <= 64`) | `64` | `32` | `2` | `4` | Fits comfortably under 64 KB |
| BF16/FP16 `extend_attention` (`64 < D <= 128`) | `64` | `16` | `2` | `4` | `13.35×–13.84×` vs generic (`#514`) |
| BF16/FP16 `extend_attention` (high-batch short `B*H_KV>=512`) | `32` | `16` | `2` | `2` | Higher AP occupancy |
| BF16/FP16 `extend_attention` (`128 < D <= 256`) | `32` | `16` | `2` | `4` | Fixes generic `73728 > 65536` SMEM crash |
| FP32/TF32 `context_attention` (`D = 128`) | `32` | `16` | `1` | `2` | Decoupled K/V stays `<= 32 KB` → **2 concurrent blocks/AP**, **`4.41×`** vs generic / **`5.37×`** core (`#515`) |

## 3. Twelve Triton 3.6.0 / MACA 3.9 Compiler Gotchas (C550)
1. **Never pass `input_precision="ieee"` on BF16/FP16 `tl.dot`**: Bypasses native 16-bit MMA (`155.6–160.9 TFLOPS`); use `tl.dot(a, b, allow_tf32=False)`. For FP32 inputs needing full FP32 exponent range, use `input_precision="tf32"` (`~1.4×–1.55×` faster than IEEE FP32 with `max_diff <= 4.8e-3`).
2. **Respect 64 KB SMEM & 2-Block Occupancy (`<= 32 KB`)**:
   - On BF16 `extend_attention`, dropping `num_stages=2 → 1` degrades latency **~3.8×**; shrink `BLOCK_N` to `16` (and `BLOCK_M=32` at `D=256`) instead.
   - On FP32/TF32 `context_attention`, keeping SRAM `<= 32 KB` (`BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1` with decoupled K/V) unlocks **2 blocks/AP** (`#515`).
3. **Never carry 2-D pointer tensors (`k_ptrs += step`) across inner loops**: Holding `[BLOCK_N, BLOCK_D]` 64-bit pointer tiles live across iterations caused a **`7.7×` register-spill collapse** on `context_attention` (`19.6 ms → 150.3 ms`). Recompute pointers from scalar `n0` inside the loop.
4. **Decouple K and V live ranges**: Load K → `QK^T` → online softmax → load V → `PV` (`+10–12%` on TF32, **`+3.7×`** on FP16 `BLOCK_M=64, BLOCK_N=32`).
5. **Prefer `acc = acc * alpha[:, None] + tl.dot(p, v)` over in-place `tl.dot(p, v, acc)`**: Separate accumulation overlaps vector rescaling with tensor-core MMA (**`+10–56%`** across shapes).
6. **Use a flat grid — avoid redundant outer `for m_block` persistent loops**: Dynamic outer `for` loops added **`+42–58%`** overhead on short sequences (`1×128`, `8×128`). Use a flat `(cdiv(max_input_len, BLOCK_M), H, B)` grid and drop per-call `b_seq_len.max().item()` host sync.
7. **Avoid `num_warps=8` on `D >= 128` `tl.dot` in Triton 3.6.0 MACA**: Empirically observed silent numerical corruption (`diff > 0.2`) on `D=128` `extend_attention` under Triton 3.6.0; stick to `num_warps=2` or `4` (re-check on future Triton releases).
8. **Coalesced `[BLOCK_N, BLOCK_D]` K loads + `tl.trans(k)`**: **`1.25×–1.85×`** faster than strided loads; pair with GQA group packing (`TOKENS = BLOCK_M // group_size`), direct `kv_indices` loads, and `tl.math.exp2` online softmax.
9. **Keep masks inside pipelined loops & guard `int32` addressing**: Stripping masks inside `num_stages >= 2` loops over-prefetches ragged sequences; guarded `int32` addressing (`max_offset < 2^31 - 1`) saves 2–3%.
10. **Wave64 `num_warps <= 16` hard launch bound (`fla#2311`)**: `warpSize=64` with 1,024 max threads/block means `num_warps=32` launches 2,048 threads and crashes (`Triton Error [MACA]: invalid configuration argument`). Always cap `num_warps <= 16` on `backend == 'maca'`.
11. **`4 KB/thread` private-memory hard cap (`pri_mem_sz`, `fla#2311`)**: Large 2-D tiles with low warp counts (e.g. `l2norm` `BT=128, D=512, num_warps=1` or `kda_gate` `BT=128, D=128, num_warps=2`) spill to 5 KB/thread and crash at launch; cap `BT <= 64` with `num_warps >= 4` or route `D > 256` reductions to per-row kernels (`1.92×` faster cold JIT).
12. **Triton MACA backend identity & precision support**: `triton.runtime.driver.active.get_current_target()` returns `backend='maca', arch=80, warp_size=64` (map `'maca' -> 'cuda'` for PyTorch); `tl.dot` supports `'ieee'`, `'tf32'`, `'tf32x3'`, and `'bf16x3'` on Triton 3.6.0, and `maxnreg=255` is accepted.

## 4. Anti-Cheat Verification Checklist
- Run **both** official upstream benchmark suites AND **independent interleaved ABBA (`A -> B -> B -> A`)** timing with **`32–64 MB` (`4–8×` 8 MB L2) cold-L2 flush** and MACA Event timers (see SHA-256-fingerprinted ledger [`evidence/metax_c550_ledger.jsonl`](../../evidence/metax_c550_ledger.jsonl)).
- Verify full edge suites: `fp16/bf16/fp32`, `D ∈ {13, 64, 80, 96, 128, 256}`, `group_size ∈ {1, 3, 4, 8, 16}`, zero prefix, **negative `kv_indices`**, ragged/empty sequences, strided Q, and empty batch.
