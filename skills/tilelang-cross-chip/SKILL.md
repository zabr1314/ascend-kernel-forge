---
name: tilelang-cross-chip
description: Cross-chip TileLang kernel design & debugging skill (NVIDIA Hopper/Ampere, AMD CDNA 3/RDNA, MetaX MACA, Huawei Ascend): explicit SRAM budgeting, layout swizzling, Wave32 vs Wave64 thread mapping, and upstream contribution rules (distilled from tile-ai/tilelang#5428 & #5429).
---

# TileLang Cross-Chip Kernel Design Memory Pack

> **Grounded in Upstream Contributions**: [`tile-ai/tilelang#5428`](https://github.com/tile-ai/tilelang/pull/5428) & [`tile-ai/tilelang#5429`](https://github.com/tile-ai/tilelang/pull/5429) + multi-chip invariants across NVIDIA, Huawei Ascend 910B4, MetaX C550, and AMD CDNA 3.

## 1. One Tile IR, Four Physical SRAM Walls
Never copy-paste an NVIDIA H100 TileLang schedule (`228 KB` SMEM, Wave32) onto non-NVIDIA silicon without re-budgeting explicit `T.alloc_shared` / `T.alloc_fragment`:

| Target Silicon | Warp / Wave | Shared / On-Chip SRAM Cap | Cold-Cache Flush | Key TileLang Watch-Out |
|---|---:|---:|---:|---|
| **NVIDIA H100 (`sm_90`)** | Wave32 | `228 KB` SMEM/SM | `>= 160 MB` | WGMMA `64×N×16` alignment + TMA async barriers |
| **MetaX C550 (`maca_80`)** | **Wave64** | **`64 KB` SRAM/AP** | `32–64 MB` (`4–8× 8 MB`) | `threads <= 1024`, avoid `> 64 KB` staged buffers & `4 KB/thread` private spill |
| **AMD MI300X (`gfx942`)** | **Wave64** | **`64 KB` LDS/CU** | `>= 384 MB` (`> 256 MB` L3) | MFMA `16×16`/`32×32`, XCD-aware grid swizzle |
| **Huawei Ascend (`dav-c220`)** | Cube + Vector | **`512 KB` L1 / `32 KB` L0 / `192 KB` UB** | `> 320 MB` (`> 192 MB` L2) | Separate AIC/AIV pipelines; respect 32 KB L0 dual-bank spacing |

## 2. High-ROI TileLang Engineering Checklist
1. **Explicitly budget `T.alloc_shared` bytes before compiling**: Compute `num_stages * (tile_a + tile_b) * elem_bytes` up front; when porting from 228 KB H100 to 64 KB C550/MI300X, shrink `block_N` / `block_K` before sacrificing multi-stage pipelining.
2. **Guard Wave64 thread-block dimensions**: On Wave64 targets, `threads = num_warps * 64`; validate `threads <= 1024` and keep fragment register footprints under per-thread private-memory limits.
3. **Eliminate bank conflicts cleanly**: Verify shared-memory swizzle layouts (`make_swizzled_layout` / XOR swizzle) match the target's bank count and element width (FP16/BF16 vs FP32).
4. **Separate correctness from schedule**: Always keep a tiny, readable reference kernel (PyTorch FP32) outside the candidate module and verify **tail shapes, non-divisible `M/N/K`, all-zero rows, and 50× mutated reused-pointer replays** before benchmarking.
5. **Fair ABBA + Cold-Cache Timing**: Never report L2-hot numbers or single-pass `perf_counter` timings; interleave `A -> B -> B -> A` with hardware `Event` timers and target-appropriate cold-cache flush sizes.
