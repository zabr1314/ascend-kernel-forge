---
name: metax-c550-maca
description: Live-verified MetaX C550 64GB (MACA 3.9, Triton 3.6.0, 104 APs, Wave64, 64KB SRAM/AP) hardware skill: measured GEMM rooflines (FP16 160.9 / BF16 155.6 / TF32 52.5 / FP32 33.9 TFLOPS) + 9 Triton 3.6 compiler iron laws validated on FlagGems-sglang#514 & #515 (51 min, ¥5.22 voucher, ¥0 cash).
---

# MetaX C550 64GB (`maca` arch 80, Wave64) Hardware Memory Pack

> **Live-Silicon Verified** on **MetaX 曦云 C550 64GB** (`sGPU-M: Disabled`, Driver `3.100.1`, MACA `3.9.0.31`, PyTorch `2.10.0+metax3.9.0.8`, Triton `3.6.0`) via twin flagship PRs — **51 minutes total, ¥5.22 compute voucher, ¥0 cash**:
> - [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`extend_attention`, 21/21 pass, **`20.22×`** official 7-case geomean beating MTT S5000 `19.58×`, `10.27×` independent ABBA, 27 min / `¥2.79`)
> - [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) (`context_attention`, **37/37 all green**, core 6-shape **`5.37×`** beating MTT S5000 `3.28×`, full 10-shape **`9.45×`**, 24 min / `¥2.43`)
> - Co-maintained with Apache-2.0 companion repo [`zabr1314/openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) (commit `f93ae5d`); verbatim 32 MB cold-L2 ABBA ledger in [`evidence/metax_c550_ledger.jsonl`](../../evidence/metax_c550_ledger.jsonl).

## 1. Empirically Verified Hardware Constants & GEMM Rooflines
- **APs / SMs**: `104` (`multi_processor_count = 104`), **`warp_size = 64` (Wave64)**.
- **Per-AP Shared Memory Hard Cap**: **`65,536 bytes` (64 KB)** — verified directly via Triton 3.6.0 `OutOfResources` (`Required: 73728, Hardware limit: 65536`).
- **L2 Cache**: **`8 MB`** (`L2_cache_size = 8 MB`); flush **`32 MB` (`4× L2`)** for cold-cache ABBA timing.
- **Measured Batched GEMM Roofline (`256 × 2048 × 2048 × 128`)**:
  - `FP32 (IEEE)`: **`33.9 TFLOPS`**
  - `FP32 (TF32 MMA)`: **`52.5 TFLOPS`**
  - `BF16 MMA`: **`155.6 TFLOPS`**
  - `FP16 MMA`: **`160.9 TFLOPS`**

## 2. Live-Verified MetaX C550 Attention Tiling Table
| Operator / Regime | `BLOCK_M` | `BLOCK_N` | `num_stages` | `num_warps` | Key Insight |
|---|---:|---:|---:|---:|---|
| BF16/FP16 `extend_attention` (`D <= 64`) | `64` | `32` | `2` | `4` | Fits comfortably under 64 KB |
| BF16/FP16 `extend_attention` (`64 < D <= 128`) | `64` | `16` | `2` | `4` | `13.35×–13.84×` vs generic (`#514`) |
| BF16/FP16 `extend_attention` (high-batch short `B*H_KV>=512`) | `32` | `16` | `2` | `2` | Higher AP occupancy |
| BF16/FP16 `extend_attention` (`128 < D <= 256`) | `32` | `16` | `2` | `4` | Fixes generic `73728 > 65536` SMEM crash |
| FP32/TF32 `context_attention` (`D = 128`) | `32` | `16` | `1` | `2` | Decoupled K/V stays `<= 32 KB` → **2 concurrent blocks/AP**, **`4.41×`** vs generic / **`5.37×`** core (`#515`) |

## 3. Nine Triton 3.6.0 MACA Compiler Iron Laws (Hard-Won on Live C550)
1. **Never pass `input_precision="ieee"` on BF16/FP16 `tl.dot`**: Bypasses native 16-bit MMA (`155.6–160.9 TFLOPS`); use `tl.dot(a, b, allow_tf32=False)`. For FP32 inputs needing full FP32 exponent range, use `input_precision="tf32"` (`~1.4×–1.55×` faster than IEEE FP32 with `max_diff <= 4.8e-3`).
2. **Respect 64 KB SMEM & 2-Block Occupancy (`<= 32 KB`)**:
   - On BF16 `extend_attention`, dropping `num_stages=2 → 1` degrades latency **~3.8×**; shrink `BLOCK_N` to `16` (and `BLOCK_M=32` at `D=256`) instead.
   - On FP32/TF32 `context_attention`, keeping SRAM `<= 32 KB` (`BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1` with decoupled K/V) unlocks **2 blocks/AP** and wins cleanly (`#515`).
3. **Never carry 2-D pointer tensors (`k_ptrs += step`) across inner loops**: Holding `[BLOCK_N, BLOCK_D]` 64-bit pointer tiles live across iterations caused a **`7.7×` register-spill collapse** on `context_attention` (`19.6 ms → 150.3 ms`). Recompute pointers from scalar `n0` inside the loop.
4. **Decouple K and V live ranges**: Load K → `QK^T` → online softmax → load V → `PV` instead of pre-loading K and V together (`+10–12%` on TF32, **`+3.7×`** on FP16 `BLOCK_M=64, BLOCK_N=32`).
5. **Prefer `acc = acc * alpha[:, None] + tl.dot(p, v)` over in-place `tl.dot(p, v, acc)`**: In MetaX Triton 3.6, separate accumulation overlaps vector rescaling with tensor-core MMA (**`+10–56%`** across shapes).
6. **Use a flat grid — avoid redundant outer `for m_block` persistent loops**: Wrapping a kernel in a dynamic outer `for` loop added **`+42–58%`** overhead on short sequences (`1×128`, `8×128`). Launch a flat `(cdiv(max_input_len, BLOCK_M), H, B)` grid and eliminate per-call `b_seq_len.max().item()` host sync.
7. **NEVER use `num_warps=8` on `D=128` `tl.dot` in Triton 3.6.0 MACA**: Empirically causes silent numerical corruption (`diff > 0.2`) on `extend_attention`; stick strictly to `num_warps=2` or `4`.
8. **Coalesced `[BLOCK_N, BLOCK_D]` K loads + `tl.trans(k)`**: Consistently **`1.25×–1.85×`** faster than strided `[BLOCK_D, BLOCK_N]` loads; pair with GQA group packing (`TOKENS = BLOCK_M // group_size`), direct `kv_indices` loads (no intermediate gather copy), and `tl.math.exp2` online softmax.
9. **Keep masks inside pipelined loops & guard `int32` addressing**: Stripping masks inside `num_stages >= 2` loops can over-prefetch on ragged sequences; `int32` index arithmetic guarded by `max_offset < 2^31 - 1` saves 2–3%.

## 4. Anti-Cheat Verification Checklist
- Run **both** official upstream benchmark suites AND **independent interleaved ABBA (`A -> B -> B -> A`)** timing with **`32 MB` (`4× L2`) cold-L2 flush** and MACA/CUDA Event timers (see signed SHA-256 ledger [`evidence/metax_c550_ledger.jsonl`](../../evidence/metax_c550_ledger.jsonl)).
- Verify full edge suites: `fp16/bf16/fp32`, `D ∈ {13, 64, 80, 96, 128, 256}`, `group_size ∈ {1, 3, 4, 8, 16}`, zero prefix, **negative `kv_indices`**, ragged/empty sequences, strided Q, and empty batch.
