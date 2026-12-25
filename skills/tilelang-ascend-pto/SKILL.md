---
name: tilelang-ascend-pto
description: Z3-proven AscendC / PTO compiler & codegen invariants for tile-ai/tilelang-ascend (origin/ascendc_pto @ d1c87a4): COUNTER-mode vector mask elision hazards, 32B-padded physical UB address tracking, dual-AIV (threads=2) UB halving & CANN scratch floors, and T.tile.init_sort_buf ABI/loop-offset correctness. Strictly labeled Z3 Static Proof / Source Verified (0 Ascend NPU runtime runs).
---

# TileLang-Ascend & PTO Compiler Invariants (`tile-ai/tilelang-ascend`)

> **Provenance — `Z3 Static Proof / Source Verified` (CPU Only, 0 NPU Runtime Runs)**:
> All 4 P0 invariants (`TA-P0-1..4`) below were extracted directly from unmodified upstream C++/Python compiler sources of **`tile-ai/tilelang-ascend` (`origin/ascendc_pto @ d1c87a4`)** and formally proven via **Z3 `5.5.0`** counterexample synthesis on CPU (plus `git apply --check` and post-patch static re-scan verification). **Zero Ascend NPU runtime runs were executed** for these 4 findings; treat them as statically proven compiler-IR/codegen bugs requiring silicon verification upon upstream landing.

---

## 1. Four Z3-Proven Compiler & Codegen Laws (`TA-P0-1..4`)

### `TA-P0-1` — COUNTER-Mode Vector Mask Elision Hazard (`AscendVectorMaskLegalize` vs. `EmitSelectedRawClamp`)
- **Upstream Source (`d1c87a4`)**:
  - `src/op/ascend_vector_mask_ops.inc:48-51, 197-199` (`TL_ASCEND_CLAMP_OP`: `SelectorRecipe::kAlways`, `PayloadLayout::kCount`)
  - `src/transform/ascend_vector_mask_legalize.cc:211-214, 570-599, 699-700` (elides `SetMaskCount()` + `SetVectorMask(0, count)` on immediately following `kCount` ops when `reuse_mask = true`)
  - `src/target/codegen_ascend.cc:3466-3519` (`EmitSelectedRawClamp`) & `2975-3015` (fallback `ClampCodegen`)
- **Defect Mechanism**:
  - `EmitSelectedRawClamp` detects tensor bounds via unguarded `args[3].as<CallNode>() != nullptr` / `args[4].as<CallNode>() != nullptr` (before checking `kRawClampMaxMin` and without checking `builtin::tvm_access_ptr()`) and emits **Level-0 count-form** `AscendC::Max<T>(dst, src, min_tile, count)` / `AscendC::Min<T>(dst, dst, max_tile, count)` without `, false>`, `AscendC::MASK_PLACEHOLDER`, or an intervening `AscendC::PipeBarrier<PIPE_V>()`.
  - AscendC Level-0 count-form APIs reset the hardware vector mask register to **`NORMAL` mode (full 256 B mask)** upon exit. Any subsequent `kCount` op whose mask setup was elided (e.g., `Duplicate<float, false>(..., MASK_PLACEHOLDER, /*repeat=*/1, 1, 8)`) executes **256 bytes** (`64 fp32` / `128 fp16` elements) regardless of `count`.
  - Secondary codegen hazards: scalar `CallNode` bounds (e.g., `T.if_then_else(...)`) trigger a `nullptr` dereference in `PrintBufferOffset`, a `CallNode` `count` in 5-arg `clamp_max`/`clamp_min` mis-routes into the tensor branch, and `OperandRecipe::kSame12` omits tensor-bound dtype checks.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Silent UB OOB write**: `fp32`, `N = 8` (`32 B` buffer) → elided follower writes `64` elems (`256 B`) → **`+224 B` UB OOB corruption** into adjacent live UB buffers.
  - **Silent truncation**: `fp32`, `N = 72` (`288 B` buffer) → elided follower writes `64` elems (`256 B`) → **`8` tail elements silently unwritten**.
- **Mandatory Compiler / Kernel Rule**:
  - Any terminal op tagged `PayloadLayout::kCount` MUST emit mask-managed COUNTER-mode APIs (`AscendC::Max<T, false>(..., AscendC::MASK_PLACEHOLDER, 1, AscendC::BinaryRepeatParams())`) with `AscendC::PipeBarrier<PIPE_V>()` between dependent `Max`/`Min` on A2/A3 (`PIPE_ALL` on A5 in fallback codegen). Guard tensor-bound checks strictly with `call->op.same_as(builtin::tvm_access_ptr())`, inspect `kRawClampMaxMin` before `args[4]`, and validate tensor-bound dtypes against `dst`/`src`.

---

### `TA-P0-2` — PTO `max_ub_addr_` Tracks Unpadded Logical Size Instead of 32B-Padded Physical `M * N_aligned`
- **Upstream Source (`d1c87a4`)**:
  - `src/transform/ascend_collect_buffer_shape.cc:98-118, 226-232` (`Flatten2DBuffer` aligns inner dim to 32 bytes after transposing `(M, 1) -> (1, M)`)
  - `src/transform/ascend_memory_planning.cc:1504-1528` (allocates `M * N_aligned * elem_bytes` into `size_map`)
  - `src/target/codegen_ascend_pto.cc:1809-1812` (`PreScanPipes`), `4322-4397` (`VisitStmt_(AllocateNode)`), `2607-2615` (`TransposeCodegen`), `3548-3554` (`BinaryVecClampOpsCodegen`), `3705-3711` (`MulAddDstCodegen`)
- **Defect Mechanism**:
  - `CodeGenTileLangAscendPto` emits `TileUbDataND<T, M, N_aligned, valid_M, valid_N>` (physically occupying `M * N_aligned * elem_bytes` in UB), but updates `max_ub_addr_` using unpadded logical `op->ConstantAllocationSize() * op->dtype.bytes()` (`M * valid_N * elem_bytes`).
  - Downstream PTO ops allocating internal scratch at `max_ub_addr_` (`SigmoidCodegen`, in-place `SiluCodegen`, `TransposeCodegen`, `BinaryVecClampOpsCodegen`, `MulAddDstCodegen`) overlap the **live physical UB footprint** of any trailing buffer where `M >= 2`, `valid_N >= 2`, and `(valid_N * elem_bytes) % 32 != 0`.
  - Additionally, `TransposeCodegen`, `BinaryVecClampOpsCodegen`, and `MulAddDstCodegen` bump `max_ub_addr_` monotonically with zero slot reuse and zero `kUbCapacityBytes` (`196,608 B` / 192 KiB) bounds check.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Minimal live-UB overlap** (after modeling `(M, 1) -> (1, M)` transpose): `fp32`, `M = 2, valid_N = 2` (`N_aligned = 8`, physical `64 B`, logical `16 B`) at `base_x = 0` → `tracked_max_ub_addr = 32 < actual_phys_end = 64` → **`32 B` live-UB overlap** on row 1 (and `(32, 3)` `fp32` → **`640 B` overlap**).
  - **Unchecked 192 KiB UB overflow**: monotonic scratch increments exceed `kUbCapacityBytes = 196,608 B` without failing compilation.
- **Mandatory Compiler / Kernel Rule**:
  - Pre-seed `max_ub_addr_` from `address_map_` + `size_map_`, compute physical bytes from `shape[0] * shape[1] * elem_bytes` (taking `max` with `size_map_`) in both `VisitStmt_(AllocateNode)` and `PreScanPipes`, route all PTO internal scratch through a unified `AllocActivationScratch(...)` enforcing `ICHECK(end <= kUbCapacityBytes)`, invalidate cached scratch on any interval overlap, and emit `TL_PIPE_V_BARRIER()` on scratch reuse/exit to prevent `PIPE_V` WAR hazards.

---

### `TA-P0-3` — Dual-AIV (`threads=2`) `AscendVidReduction` + `InjectTmpBuffer` 2× UB Overrun & CANN Floor Breach
- **Upstream Source (`d1c87a4`)**:
  - `src/transform/ascend_vid_reduction.cc:648-675, 889-902`
  - `tilelang/engine/phase.py:53-55` (`InjectTmpBuffer` runs before `AscendVidReduction`)
  - `src/transform/allocate_tmp_buffer.cc:668-690, 720-757`
- **Defect Mechanism**:
  1. `AscendVidReduction` omits `tl.ascend_gather`, `tl.ascend_sort32`, `tl.ascend_sort`, `tl.ascend_topk`, and `tl.ascend_merge_sort`: it halves their UB buffer allocations and `tvm_access_ptr` extents across dual AIV cores, while leaving scalar element-count / `repeatTimes` / `blockLen` arguments **unhalved (2× too large)**.
  2. Because `InjectTmpBuffer` executes *before* `AscendVidReduction`, ops with fixed CANN minimum scratch floors (`pow`: `1152/768 B`, `sin`/`cos`: `512/384 B`, `round` fp16: `256 B`, `bitwise_xor`: `64 B`) have their `tmp_ub` subsequently halved by `AscendVidReduction` **strictly below the CANN hardware minimum**.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **`gather` 2× UB overrun**: `M = 2, N = 8, fp32, threads = 2` → halved UB = `8` elems (`32 B`), unhalved `Gather` count = `16` elems (`64 B`) → **`32 B` UB overrun**.
  - **`pow` fp32 floor breach**: `src_bytes = 64 B` → pre-split `tmp_ub = 768 B`, post-split `tmp_ub = 384 B < 768 B` CANN floor → **`384 B` UB scratch shortfall**.
- **Mandatory Compiler / Kernel Rule**:
  - Under `threads = 2` (dual-AIV split), every UB-consuming builtin (`gather`, `sort32`, `sort`, `topk`, `merge_sort`) must either scale its element-count/`repeatTimes`/`blockLen` operands consistently with the halved buffer extent or be explicitly registered in the reduction rewrite table. `AscendVidReduction` must never halve `tmp_ub` allocations below per-op CANN constant scratch floors (or `InjectTmpBuffer` must compute floors after VID halving / respect `vid.workspace_divisor`).

---

### `TA-P0-4` — Cross-Layer ABI Swapped Args & Missing Loop Offset in `T.tile.init_sort_buf`
- **Upstream Source (`d1c87a4`)**:
  - `tilelang/language/ascend_tile.py:951-974` (emits trailing args in swapped order `(rsv, num)` at indices `(2, 3)`)
  - `src/target/codegen_ascend.cc:1743-1747` (`InitSortBufCodegen` calls `PrintOpCall(op, op_name, {1, 2}, {2, 3})`, emitting only `args[2]` (`rsv`) and dropping `args[3]` (`num`))
  - `src/tl_templates/ascend/common.h:1953-1968` (`InitSortBuf(src, int64_t eleNum, int64_t rsv = 0)` — default `rsv = 0` lets the 2-arg call compile cleanly with `eleNum = rsv`; inner `for (int i = 0; i < forLoop; i++)` ignores `i` and repeatedly overwrites `[0, 16320)`)
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Silent no-op**: `buf_elems = 64, num = 64, rsv = 0` → `written_elems = 0` (100% uninitialized sort index buffer).
  - **Silent UB OOB**: `buf_elems = 64, num = 64, rsv = 128` → `written_elems = 128` (`+256 B` UB OOB write).
  - **Missing loop offset**: `eleNum = 32,640` (`130,560 B <= 196,352 B` UB, `forLoop = 2`) → `[16320, 32640)` completely uninitialized.
- **Mandatory Compiler / Kernel Rule**:
  - Align argument ordering `(src, num, rsv)` end-to-end across Python IR (`ascend_tile.py`), C++ codegen (`InitSortBufCodegen` printing both `num` and `rsv`), and template header (`common.h`), and advance the destination slice offset by `i * 16320` on every iteration of `forLoop`.

---

## 2. Quick Audit Matrix (`tile-ai/tilelang-ascend @ d1c87a4`)

| ID | Verification Scope | Affected Layer | Failure Mode | Minimal Z3 Witness |
|---|---|---|---|---|
| `TA-P0-1` | `Z3 Static Proof / Source Verified` (0 NPU runs) | `ascend_vector_mask_legalize.cc` + `codegen_ascend.cc` | Level-0 `Max`/`Min` resets `COUNTER`→`NORMAL` mask after elided `SetVectorMask` | `fp32 N=8` → `+224 B` UB OOB; `N=72` → `8` elems unwritten |
| `TA-P0-2` | `Z3 Static Proof / Source Verified` (0 NPU runs) | `codegen_ascend_pto.cc` (`VisitStmt_(AllocateNode)`, `PreScanPipes`) | Logical size `M * valid_N` under-tracks 32B-padded `M * N_aligned` UB footprint | `fp32 (2, 2)` → `32 B` live UB overlap; `(32, 3)` → `640 B` overlap |
| `TA-P0-3` | `Z3 Static Proof / Source Verified` (0 NPU runs) | `ascend_vid_reduction.cc` + `allocate_tmp_buffer.cc` | Unhalved `gather`/`sort`/`topk` counts + `tmp_ub` halved below CANN floor | `gather (2, 8)` → `+32 B` UB overrun; `pow fp32` → `384 B < 768 B` floor |
| `TA-P0-4` | `Z3 Static Proof / Source Verified` (0 NPU runs) | `ascend_tile.py` + `codegen_ascend.cc` + `common.h` | Swapped `(rsv, num)` drops `num` (`eleNum = rsv`) + loop ignores `i` | `rsv=0` → `0` written; `rsv=128` → `+256 B` OOB; `32640` → tail uninit |
