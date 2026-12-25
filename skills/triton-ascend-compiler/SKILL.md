---
name: triton-ascend-compiler
description: Z3-proven MLIR lowering & Ascend driver/backend invariants for triton-lang/triton-ascend (TritonToStructured @ 204e11f: TM-P0-1..5) and flagos-ai/FlagTree (third_party/ascend/backend @ b5bb830: FT-P0-1..2, FT-P1-3..4). Strictly labeled Z3 Static Proof / Source Verified (CPU Only, 0 Ascend NPU runtime runs).
---

# Triton-Ascend MLIR & FlagTree Ascend Backend Invariants

> **Provenance — `Z3 Static Proof / Source Verified` (CPU Only, 0 NPU Runtime Runs)**:
> All 9 invariants below (`TM-P0-1..5` and `FT-P0-1..2` / `FT-P1-3..4`) were extracted directly from unmodified upstream C++/Python compiler sources of **`triton-lang/triton-ascend` (`origin/main @ 204e11f`)** and **`flagos-ai/FlagTree` (`origin/main @ b5bb830`)** and formally proven via **Z3 `5.5.0`** minimal counterexample synthesis on CPU (plus `git apply --check` and post-patch 0-finding verification; zero overlap with open PRs `#4053/#4057/#4059/#4066` and `#2097/#2105` as of `2026-12-25`). **Zero Ascend NPU runtime runs were executed**; treat them as statically proven compiler/driver defects requiring silicon verification upon upstream landing.

---

## 1. Five Z3-Proven `triton-lang/triton-ascend` MLIR Lowering Laws (`TM-P0-1..5`, `@ 204e11f`)

### `TM-P0-1` — Unsound `remsi`/`divsi` Affine Decomposition (`PtrAnalysis.cpp` & `MaskAnalysis.cpp`)
- **Upstream Source**:
  - `third_party/ascend/lib/TritonToStructured/PtrAnalysis.cpp` (`PtrAnalysis::visitOperandRem`, `PtrAnalysis::visitOperandDiv`)
  - `third_party/ascend/lib/TritonToStructured/MaskAnalysis.cpp` (`MaskState::parseRem`, `MaskState::parseDiv`)
- **Defect Mechanism**:
  1. Multi-term affine carry loss: decomposing `(i + j) % d` or `(i + j) // d` per axis drops cross-axis carry when sums wrap across `d`.
  2. Missing `return failure();` when input shape is not divisible by `d`, silently truncating element counts.
  3. Negative/non-multiple offsets violate C/MLIR truncating signed `divsi`/`remsi` semantics when split into Euclidean remainder/quotient.
  4. `MaskState::parseRem` typo assigns `nonContiguousSize` incorrectly, emitting wrong split mask shapes.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Multi-term carry OOB**: `shape=[4, 4]`, `strides=[1, 1]`, `d=4` at `(i=2, j=2)` → `original_remsi = 0`, `compiled_remsi = 4` (**OOB past modulo buffer**).
  - **Shape truncation**: `input_shape=4, d=3` → `compiled_element_count = 3 < 4` (dropped element).
  - **Negative truncating div/rem**: `offset=-4, d=4, k=1` → `original_divsi = 0, remsi = -3` vs `compiled_divsi = -1, remsi = 1`.
  - **`parseRem` typo**: `input_mask_shape=2, d=2` → expected `[1, 2]` (`2` elems), emitted `[1, 1]` (`1` elem).
- **Mandatory Compiler / Kernel Rule**:
  - Reject structured `remsi`/`divsi` lowering (`return failure()`) whenever multiple non-zero stride axes feed the dividend, shape is not evenly divisible by `d`, or signed offsets can be negative/non-multiples; audit `MaskState::parseRem` contiguous vs non-contiguous dimension assignment.

---

### `TM-P0-2` — Silent Erasure of Scalar & Size-1 Comparison Masks (`MaskAnalysis.cpp`)
- **Upstream Source**: `third_party/ascend/lib/TritonToStructured/MaskAnalysis.cpp` (`parseSplat`, `parseBroadcast`, `parseCmp`)
- **Defect Mechanism**:
  - `parseSplat`/`parseBroadcast`/`parseCmp` conflate `hasBroadCast` with a tautological all-`true` mask. When a scalar or size-1 guard like `(pid < M)` is ANDed with any vector range mask `(col < N)`, `MaskAnalysis` silently drops the scalar guard completely.
- **Z3 `5.5.0` Counterexample Witness (`Z3 Static Proof`)**:
  - `shape=[4, 4], pid=0, M=0, N=4` → `original_mask_active_lanes = 0`, `compiled_mask_active_lanes = 16` (**16 unmasked OOB writes**).
- **Mandatory Compiler / Kernel Rule**:
  - Preserve scalar/size-1 predicate values explicitly across `parseSplat`/`parseBroadcast`/`parseCmp` and `andi` intersections; never equate broadcast status with constant `true`. In kernel code, guard scalar preconditions with control flow (`if pid < M:`) until fixed upstream.

---

### `TM-P0-3` — Unsigned `ult`/`uge` Downgraded to Signed `slt`/`sge` & Silent `i64` → `i32` Truncation (`MaskAnalysis.{h,cpp}` & `MemOpConverter.cpp`)
- **Upstream Source**:
  - `third_party/ascend/include/TritonToStructured/MaskAnalysis.h`
  - `third_party/ascend/lib/TritonToStructured/MaskAnalysis.cpp` (`MaskState::createNewMask`)
  - `third_party/ascend/lib/TritonToStructured/MemOpConverter.cpp`
- **Defect Mechanism**:
  1. `MaskState::createNewMask` lowers unsigned `arith.cmpi ult`/`uge` using signed `slt`/`sge` comparisons.
  2. `MaskAnalysis` & `MemOpConverter` truncate/drop `i64` mask offsets and bounds to `i32`.
  3. Unwrapping `arith.extsi` across wrapping `i32` `addi` changes overflow semantics.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **`ult` → `slt`**: `lane=0, offset=-1, rhs=1` (`0xffffffff <u 1` is `False`) → compiled signed `slt` returns `True` (**OOB**).
  - **`uge` → `sge`**: `lane=0, rhs=0xffffffff` (`0 >=u 0xffffffff` is `False`) → compiled signed `sge` (`0 >=s -1`) returns `True`.
  - **`i64` → `i32` truncation**: `offset_i64=2147483648, rhs_i64=1` (`2^31 <s 1` is `False`) → truncated `i32` `-2147483648 <s 1` returns `True`.
  - **`extsi` over wrapping `i32` `addi`**: `lane=1, offset_i32=2147483647, rhs_i64=1` → `extsi(i32_wrap) < 1` is `True`, widened `i64` sum `< 1` is `False`.
- **Mandatory Compiler / Kernel Rule**:
  - Track signedness and bitwidth (`i32` vs `i64`) explicitly in `MaskState`, refuse to lower unsigned predicates via signed ops, and never commute `extsi` across potentially wrapping `i32` arithmetic without proven `nsw`.

---

### `TM-P0-4` — Zero-Stride Pointer Axis Drops Non-Broadcast Mask Predicates (`MemOpConverter.cpp`)
- **Upstream Source**: `third_party/ascend/lib/TritonToStructured/MemOpConverter.cpp` (`MemOpTransformer::createNewMask`, `createNewOther`, `LoadConverter`)
- **Defect Mechanism**:
  - During load linearization, `MemOpTransformer::createNewMask` drops non-broadcast mask predicates along zero-stride pointer axes (omitting the guard present in `canApplyPermuteOnMask`). Separately, `createNewOther` emits an illegal `tensor.reshape` whose element count disagrees with the target slice, and `LoadConverter` drops `nullptr` `other` handling.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Dropped row mask OOB read**: `shape=[4, 8], ptr_strides=[0, 1], M=0, N=8` → `0` expected memory reads vs `8` OOB reads and `32` corrupted lanes.
  - **Illegal reshape mismatch**: `old_other_shape=[4, 8]` (`32` elems) reshaped into `[8]` (`8` elems).
- **Mandatory Compiler / Kernel Rule**:
  - Reject zero-stride pointer collapse when the associated mask axis is non-broadcast, validate element-count preservation in `createNewOther`, and guard `newOther` null checks in `LoadConverter`.

---

### `TM-P0-5` — Non-Commutative Operand Swap on LHS Constants in Loop `iter_arg` Simplification (`CannonicalizerConverter.cpp`)
- **Upstream Source**: `third_party/ascend/lib/TritonToStructured/CannonicalizerConverter.cpp` (`SimplifyTensorIterArgsPattern::rewriteForWithLocalCandidates`, line 2148)
- **Defect Mechanism**:
  - Unconditionally passes `(baseCur, baseConst)` even when `lhsIsCst == true`, swapping operands of non-commutative `subi`/`divsi`/`subf`/`divf` (`C - x` becomes `x - C`, `C / x` becomes `x / C`).
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **`subi`**: `C=0, x=1` → `0 - 1 = -1` silently compiled as `1 - 0 = +1`.
  - **`divsi` zero-LHS**: `C=0, x=1` → `0 / 1 = 0` silently compiled as `1 / 0` (**division-by-zero UB**).
  - **`divsi` nonzero**: `C=2, x=1` → `2 / 1 = 2` silently compiled as `1 / 2 = 0`.
- **Mandatory Compiler / Kernel Rule**:
  - Respect `lhsIsCst` operand order when rewriting non-commutative binary ops (`subi`/`divsi`/`subf`/`divf`), or restrict the pattern to commutative ops (`addi`/`muli`/`addf`/`mulf`).

---

## 2. Four Z3-Proven `flagos-ai/FlagTree` Ascend Backend Laws (`FT-P0-1..2`, `FT-P1-3..4`, `@ b5bb830`)

### `FT-P0-1` — 32-Bit `int` Grid-Product & RowCoalescing Overflows + Silent 64→32 `PyLong_AsLong` Truncation (`driver.py`)
- **Upstream Source**: `third_party/ascend/backend/driver.py`
- **Defect Mechanism**:
  - Generated Ascend C launcher multiplies `gridX * gridY * gridZ` in 32-bit `int` (`blockNum4Workspace`/`blockNum`), computes RowCoalescing ceil-div in signed 32-bit `int`, and truncates Python `int` grid dims via `(int)PyLong_AsLong`.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Zero-byte workspace wrap**: `grid=(65536, 65536, 1)` (`true_blocks = 2^32`) → `wrapped_uint32_blocks = 0` (`0 B` workspace allocated).
  - **1-block workspace OOB**: `grid=(641, 6700417, 1)` (`true_blocks = 2^32 + 1`) → `1`-block workspace allocated (`4,294,967,296` underallocated blocks).
  - **RowCoalescing negative ceil-div**: `grid_dim=2147483645, F=4` → `true=536870912`, signed 32-bit wrap = `-536870912`.
  - **Silent `PyLong` truncation**: `gridX = 4294967297` → truncated to `1` (`2^32` blocks dropped).
- **Mandatory Driver Rule**:
  - Validate grid bounds before narrow casts, use `uint64_t` / `int64_t` with overflow checks for workspace block products and ceil-div, and reject out-of-range grid dimensions cleanly with `OverflowError`.

---

### `FT-P0-2` — Host-to-Device Kernel ABI Corruption (`driver.py`)
- **Upstream Source**: `third_party/ascend/backend/driver.py` (`make_launcher`, `ty_to_cpp`, C AOT launcher struct packing)
- **Defect Mechanism**:
  1. `make_launcher` ignores folded `constants` in signature layout, shifting trailing arguments/grid offsets by `+4 B`.
  2. `ty_to_cpp` packs scalar `fp16`/`bf16` arguments as 4B `float` instead of 2B half/bfloat16 bit patterns.
  3. C AOT launcher aligns `<4B` scalars (`i8`/`i16`) to `1B`, diverging from `_launch` / device `4B` alignment.
- **Z3 `5.5.0` Counterexample Witnesses (`Z3 Static Proof`)**:
  - **Folded constant shift**: `(*i64, const_i32, i32)` → device reads trailing arg at offset `32` vs host packed at `36`.
  - **`bf16 1.0` reads as `0.0`**: host packs FP32 `0x3f800000`, device reads low 16 bits `0x0000 = 0.0` (true `bf16` is `0x3f80`).
  - **Alignment divergence**: `(*i64, i8, i8)` → C AOT places `arg2` at offset `33` vs device/Python offset `36` (`3 B` mismatch).
- **Mandatory Driver Rule**:
  - Exclude folded `constants` identically on host & device, convert scalar `fp16`/`bf16` to exact IEEE-754 16-bit payloads (`uint16_t`), and enforce identical scalar alignment rules across C AOT and Python `_launch`.

---

### `FT-P1-3` & `FT-P1-4` — Const-Pointer / FP8 Crash, Tuple Flattening, `dtype_guard`, `op_dtype_config`, & Hardcoded Arch (`driver.py`, `utils.py`, `compiler.py`, `dtype_guard.py`, `op_dtype_config.py`)
- **`FT-P1-3`**: Unconditional `ValueError` on `const` pointers (`*kfp32` → `Unsupported data type: kfp32`) and 3/5 `supported_fp8_dtypes` (`fp8e4b8`, `fp8e4b15`, `fp8e5b16`); `wrap_handle_tensordesc` omits tuple flattening (arity `11 != 12`).
- **`FT-P1-4`**: `dtype_guard._extract_scalar_name` omits `was_bool_to_int8`/`_bool_mask` (falsely rejecting `assume(loaded_bool)` while letting `arange(loaded_bool)` bypass blacklists); `op_dtype_config.py` lists `uint8` in both `unsupported["a2"]` and `supported["a2"]` for `rshift`; `compiler.py` hardcodes `--target={NPUUtils().get_arch()}` ignoring `opt.target_arch` (breaking cross-compilation).

---

## 3. Quick Audit Matrix (`Z3 Static Proof / Source Verified · 0 NPU runs`)

| ID | Repo (`HEAD`) | Severity | Files | Minimal Z3 Witness |
|---|---|---|---|---|
| `TM-P0-1` | `triton-lang/triton-ascend` (`204e11f`) | P0 | `PtrAnalysis.cpp`, `MaskAnalysis.cpp` | `(i+j)%4 @ (2,2)` → `base+4` OOB; `shape=4,d=3` → `3!=4`; `offset=-4,d=4,k=1` → `sdiv=-1` vs `0` |
| `TM-P0-2` | `triton-lang/triton-ascend` (`204e11f`) | P0 | `MaskAnalysis.cpp` | `shape=[4,4], pid=0, M=0, N=4` → `0` expected vs `16` unmasked OOB writes |
| `TM-P0-3` | `triton-lang/triton-ascend` (`204e11f`) | P0 | `MaskAnalysis.{h,cpp}`, `MemOpConverter.cpp` | `(0-1) <u 1`: `False→True`; `0 >=u 0xffffffff`: `False→True`; `2^31 <s 1`: `False→True` |
| `TM-P0-4` | `triton-lang/triton-ascend` (`204e11f`) | P0 | `MemOpConverter.cpp` | `shape=[4,8], stride=[0,1], M=0` → `0` expected vs `8` OOB reads; reshape `32→8` |
| `TM-P0-5` | `triton-lang/triton-ascend` (`204e11f`) | P0 | `CannonicalizerConverter.cpp` | `subi(0,1)=-1→+1`; `divsi(0,1)=0→1/0` (**div-by-zero UB**) |
| `FT-P0-1` | `flagos-ai/FlagTree` (`b5bb830`) | P0 | `driver.py` | `grid=(65536,65536,1)` → `0 B` ws; `(641,6700417,1)` → `1`-block ws OOB; `g=2147483645,F=4` → `-536870912` |
| `FT-P0-2` | `flagos-ai/FlagTree` (`b5bb830`) | P0 | `driver.py` | `bf16 1.0f` (`0x3f800000`) → device reads `0x0000 = 0.0`; `(*i64,i8,i8)` → offset `33` vs `36` |
| `FT-P1-3` | `flagos-ai/FlagTree` (`b5bb830`) | P1 | `driver.py`, `utils.py`, `compiler.py` | `*kfp32` / `*fp8e4b15` `ValueError` crash; tensordesc tuple arity `11 != 12` |
| `FT-P1-4` | `flagos-ai/FlagTree` (`b5bb830`) | P1 | `dtype_guard.py`, `op_dtype_config.py`, `compiler.py` | `assume(loaded_bool)` false reject; `rshift(u8,1)` `a2` contradiction; ignores `opt.target_arch` |
