---
name: amd-mi300x-gfx942
description: AMD Instinct MI300X (CDNA 3, gfx942, ROCm Triton/HIP) hardware memory pack: Wave64 num_warps<=16, 64KB LDS/CU cap, 256MB Infinity Cache (384MB cold flush), MFMA alignment, and rocprofv3 workflow. (Public CDNA 3 spec — CPU-verified harness, pending live MI300X validation.)
---

# AMD Instinct MI300X (`gfx942`, CDNA 3 · Wave64) Hardware Memory Pack

> **Verification Status**: **`EXPERIMENTAL_PUBLIC_SPEC_PENDING_LIVE_ROCM`** (`live_silicon_verified = false`). Compiled from public AMD CDNA 3 ISA specs, shared Wave64 invariants proven on MetaX C550, and our companion repo [`zabr1314/openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend). Re-calibrate measured rooflines on live MI300X silicon via `rocprofv3` before publishing latency claims.

## 1. Hard Physical Limits (`gfx942`)
- **Compute Units**: `304` CUs across 8 XCDs, **`wavefront_size = 64` (Wave64)**, `192 GB` HBM3 (`~5.3 TB/s` peak).
- **Max Threads/Workgroup = `1,024` → `num_warps <= 16`**: Never launch `num_warps = 32` (2,048 threads crashes at launch on Wave64).
- **Local Data Share (LDS) = `64 KB` (`65,536 B`) per CU**: Keep staged Triton/HIP shared tiles `<= 64 KB` (or `<= 32 KB` to maintain `>= 2` concurrent workgroups/CU).
- **Infinity Cache (L3) = `256 MB`**: Any cold-cache benchmark MUST flush **`>= 384 MB`** (`1.5×` Infinity Cache) between timed iterations — a 64 MB or 128 MB NVIDIA flush leaves tensors completely L3-hot on MI300X!

## 2. High-ROI CDNA 3 Kernel Guidelines
- **MFMA Tile Alignment**: Target `16×16` or `32×32` MFMA layouts (`matrix_instr_nonkdim = 16` in Triton ROCm) and swizzle/pad LDS rows to avoid 32-bank (128B) bank conflicts.
- **XCD-Aware Grid Swizzling**: MI300X spans 8 XCDs; swizzle persistent GEMM/Attention CTA order along XCD groups so neighboring workgroups share L2 slices instead of thrashing cross-XCD fabric.
- **Avoid Pointer-Tile Register Spills**: Just like other Wave64 LLVM/Triton backends, avoid carrying 2-D `[BLOCK_N, BLOCK_D]` pointer tensors across inner loops; recompute offsets from scalar loop counters.
- **Zero `pynvml` / `nvidia-smi` Assumptions**: Use `amd-smi` / `rocm-smi` and `rocprofv3` for telemetry and hardware counter profiling.

## 3. Anti-Cheat Verification Checklist
- Enforce **`>= 384 MB` Infinity-Cache flush** + **interleaved ABBA timing (`A -> B -> B -> A`)** using HIP `torch.cuda.Event(enable_timing=True)`.
- Run 50× in-place mutated-input same-pointer replays, input immutability checks, all-zero-row checks, and wide-`K` / odd-tail sweeps (`src/ascend_kernel_forge/harnesses/amd_rocm_triton_harness.py`).
