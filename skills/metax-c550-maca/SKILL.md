---
name: metax-c550-maca
description: Live-verified MetaX C500/C550 64GB (MXMACA Triton) hardware invariants: 64 KB per-AP shared-memory limit, D=256 crash fix, native 16-bit MMA, GQA packing, and ABBA anti-cheat timing (distilled from FlagGems-sglang#514: 20.22x / 10.27x ABBA).
---

# MetaX C500 / C550 64GB (`MXMACA` Triton) Hardware Memory Pack

> **Live-Silicon Verified** on **MetaX C550 64GB** (`flagos-ai/FlagGems-sglang#514`: GQA-packed `extend_attention`, **21/21 accuracy tests passed**, **`20.22×`** official comprehensive 7-case geomean, **`10.27×`** independent ABBA geomean).

## 1. Hard Physical Wall: Strict `64 KB` (`65,536 B`) Per-AP Shared Memory
- On MetaX C550, per-AP shared memory is strictly **65,536 bytes (64 KB)** — much tighter than NVIDIA A100 (164 KB) or H100 (228 KB).
- **Classic Generic-Triton Crashes on C550**:
  - `head_dim = 128` with `BLOCK_N = 64, num_stages = 2` → exceeds 65,536 B (`OutOfResources`).
  - `head_dim = 256` with generic attention tiling → crashes with **`Required: 73728 > 65536`**.
- **NEVER drop to `num_stages = 1` just to dodge the 64 KB wall!** Losing software pipelining costs **~3.8×** throughput. Instead, shrink `BLOCK_N` to `16` (and `BLOCK_M` to `32` at `D = 256`) so `num_stages = 2` fits cleanly `<= 64 KB`.

## 2. Live-Verified MetaX C550 Attention Tiling Table (`num_stages = 2`)
| Regime | `BLOCK_M` | `BLOCK_N` | `num_stages` | `num_warps` | Notes |
|---|---:|---:|---:|---:|---|
| `head_dim <= 64` | `64` | `32` | `2` | `4` | Fits comfortably under 64 KB |
| `64 < head_dim <= 128` (default) | `64` | `16` | `2` | `4` | Split non-causal & diagonal causal loops |
| `64 < head_dim <= 128` (high-batch short extend: `B*H_KV >= 512, max_len <= 512, group <= 8`) | `32` | `16` | `2` | `2` | Higher occupancy across APs |
| `128 < head_dim <= 256` (`group <= 8`) | `32` | `16` | `2` | `4` | Fixes generic `73728 > 65536` SMEM crash |

## 3. High-ROI MXMACA Triton Optimizations
- **FORBID `input_precision="ieee"` on FP16/BF16 `tl.dot`**: Generic Triton kernels often force `input_precision="ieee"`, which **disables native 16-bit matrix-unit MMA** on MetaX MACA Triton. Use `tl.dot(..., allow_tf32=False)` with FP32 accumulation instead.
- **Eliminate Intermediate Prefix Gather Copies**: Load prefix `k_buffer` / `v_buffer` directly through `kv_indices` (handling negative wrap-around indices cleanly) instead of launching a separate gather copy + `torch.zeros_like`.
- **GQA Group Packing**: Pack all query heads sharing a KV head into each `BLOCK_M` tile (`TOKENS = BLOCK_M // group_size`) so each K/V tile is loaded once per KV group instead of once per query head.
- **Coalesced K Load + `exp2` Online Softmax**: Load K as contiguous `[BLOCK_N, BLOCK_D]` followed by `tl.trans(k)`, scale QK by `sm_scale * 1.4426950408889634`, and use `tl.math.exp2`; schedule longer causal blocks first.
- **Clean Fallbacks**: Route `float32`, `head_dim > 256`, `group_size > 16`, non-unit last-dim strides, or `int32` offset overflow cleanly to the fallback kernel.

## 4. Anti-Cheat Verification Checklist
- Run **both** official benchmark suite AND **independent interleaved ABBA (`A -> B -> B -> A`)** timing with `>128 MB` L2 flush and CUDA/MACA Event timers.
- Test the full 14-case edge suite: `fp16`, `bf16`, `fp32` fallback, `D ∈ {64, 80, 96, 128, 256}`, `group_size ∈ {1, 3, 4, 8, 16}`, zero prefix, **negative `kv_indices`**, mixed empty sequences, strided Q, and empty batch (`atol=1e-2, rtol=1e-2` BF16/FP16; `1e-4` FP32).
