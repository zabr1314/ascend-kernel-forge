---
name: ascend-910c-triton
description: Live-verified silicon invariants, 507035 ADDR_MISALIGN & int64 atomic_add livelock avoidance rules, fused-clear kernel patterns, and Active-Window profiler rigor for Huawei Ascend 910C (Ascend910_9362, CANN 9.0.0, Triton 3.2.0). Drop into Claude Code, Cursor, Codex, or Antigravity with zero CLI lock-in.
---

# Huawei Ascend 910C (`Ascend910_9362` · CANN 9.0.0 · Triton 3.2.0) Hardware Memory Pack

> **Live-Silicon Verified** on GitCode CANNLab `1*NPU 910C` (**`Ascend910_9362`**, `npu-smi 25.5.5`, `20 AIC / 40 AIV`, `65,536 MB` HBM per visible die, `cann_9.0.0_py3.11_A3_v1.4`, `torch 2.7.1+cpu`, `torch_npu 2.7.1.post4`, `triton 3.2.0`).  
> *(SKU note: dual-die Atlas A3 / 910C packages expose 2 dies × 64 GB HBM in `npu-smi`, with single-device `get_vectorcore_num() == 40` AIV on this slice; always query `get_vectorcore_num()` dynamically rather than hardcoding core counts.)*
>
> **Immutable Silicon Provenance (`results_910c_gate2`)**: Verified across all **5 / 5 stages PASS (`rc=0`, 390s)** on production `penalties.py` (`SHA-256: b104a889...`, raw archive `910c_gate2_lite.tar.gz` `SHA-256: 4f714fd9...`) for `vllm-project/vllm-ascend#14158` (`bincount`):
> - **Stage A Correctness**: **`164 / 164` PASSED** (`61 / 61` live 910C NPU tests across 27 adversarial edge cases + upstream e2e parity + 1M boundary `#19958`, plus `23 / 23` upstream UT, 0 failures).
> - **Stage B L2-Hot**: **`28 / 28` wins**, `0` regressions (**`1.02×–29.09×`**, flagship `r64_p32_o32`: `2021.42 → 98.86 µs` / **`20.45×`**; `r64_p1_o0`: `2002.84 → 68.84 µs` / **`29.09×`**).
> - **Stage B2 L2-Cold (`256 MB` flush)**: **`27 / 27` wins**, `0` regressions (**`1.02×–26.63×`**, `r64_p32_o32`: `2070.40 → 106.70 µs` / **`19.40×`**).
> - **Stage C Active-Window `torch_npu.profiler`**: `short_r64_p32_o32` collapsed from **7 kernels (`2025.11 µs`) → 1 kernel (`95.00 µs`, `21.32×`)**.
> - **Stage D E2E (`bincount` + 16 decode `apply_penalties` steps, alternating A/B)**: `5136.46 → 3186.21 µs` (**`1.612×`** on `short_admit_r64_p32_d16`, exact logits verified).

---

## 1. Four Live-Verified Silicon Laws (CANN 9.0.0 / Triton 3.2.0 on `Ascend910_9362`)

### Law 1 — Ban `int64` `tl.atomic_add` and `tl.atomic_or` on AIV Cores (Hardware Livelock)
- **Observed on Live Silicon (`gen1_diag_i64.txt`)**:
  - Under CANN 9.0.0 + Triton 3.2.0 on `Ascend910_9362`, upstream `vllm-ascend` `_c0_main_bincount_kernel` (`C0`) and `C1_plain_out` **hung indefinitely at `100%` AICore (`rc=124` timeout)** on `r64_p32_o32_i64` (`all_token_ids` / index tensors in `torch.int64`) because un-narrowed `int64` loaded token indices flowed directly into vectorized `tl.atomic_add(..., 1, mask=mask)`.
  - `tl.atomic_or` (`C5`) also livelocked at `100%` AICore (no native hardware `atomic_or` on AIV).
- **Mandatory Rules**:
  1. **Never emit `tl.atomic_or` inside Ascend Triton kernels.** Build per-word bitmasks inside UB (e.g., unique-owner 2D equality matrix in `K_CHUNK` tiles or nibble-packed flag rows) and commit via `tl.store`.
  2. **Never pass `tl.int64` values or `tl.int64` / un-narrowed indirect vector `tl.load(...)` offsets to `tl.atomic_add`.** Keep scalar row bases in `tl.int64` (`req_state_idx * stride_i64` to prevent large-tensor offset overflow), explicitly narrow indirect scatter indices with `.to(tl.int32)`, pass `tl.int32` update values (`ones_i32` / `cnt`), and coalesce duplicate indices inside UB (`K_OUT=64`) when `int64` inputs or tiny vocabularies (`vocab_size < 64`) can concentrate atomic contention (`USE_DEDUP_OUT=True` passed `98.60 µs` Hot / `110.59 µs` Cold vs upstream hang).

### Law 2 — Enforce 64-Byte (`16 × int32`) Row-Stride Alignment on Packed Flag Buffers (`507035 ADDR_MISALIGN`)
- **Observed on Live Silicon (`gen1_diag_i64.txt`, Session 1 Stage A)**:
  - Both verbatim upstream `_c0_main_pack_kernel` (on `vocab_size_1`, `R=2, num_words=1, prompt_flag_words_stride=8, pad_slices=True`, zero duplicate rows) AND scan-free pack kernels (on `dup_mapping_4x_same_row`, `R=4, num_words=33, stride=264`) crashed with:
    `EZ9999 / errcode:(0, 0x10000, 0) instruction address misalign(ADDR_MISALIGN), vec error info: 0xd000000fb, retCode=0x31 [vector core exception]`.
  - Every failing pack kernel shared the exact structural signature: **`prompt_flag_words_stride % 16 == 8`** (odd `num_words` -> 32-byte row stride instead of **64-byte / `16 × int32`** row stride) under `R > 1` with 2D strided nibble-pack loads.
- **Mandatory Rule**:
  - When allocating 2D `int8`/`uint8` scratch buffers viewed as `torch.int32` for 2D vector packing, **pad the word count to an even number (`padded_words = (num_words + 1) & ~1`)** so `stride_bytes % 64 == 0` (`stride_i32 % 16 == 0`). Zero extra memory when `num_words` is already even (e.g., `V=151936`); eliminates `507035 ADDR_MISALIGN` completely (`+32 B/row` worst-case on odd-word tail vocabularies).

### Law 3 — Replace Two-Sided Range Masks `(offs >= lo) & (offs < hi)` with Rebased 1-Sided Prefix Masks (`507035 ADDR_MISALIGN`)
- **Observed on Live Silicon (Session 2 Stage A Forensics)**:
  - A two-sided lower-and-upper bound vector mask such as `mask = (block < prefill_len) & (block >= prompt_len)` on a contiguous block load/store/atomic triggered **`507035 ADDR_MISALIGN` (`vec error info: 0xad000000cc`)** whenever `lo` (`prompt_len`) landed mid-block (`dup_mapping_4x_same_row` `prompt_len=70, prefill_len=140`, isolated on `blk:3` even without duplicate rows).
- **Mandatory Rule**:
  - Never pass `(offs >= lo) & (offs < hi)` to `tl.load`, `tl.store`, or `tl.atomic_*`.
  - Rebase the vector start pointer to the active prefix and use a **single-sided upper-bound mask**:
    ```python
    out_lo = tl.maximum(start, prompt_len)
    out_hi = tl.minimum(start + BLOCK_SIZE, prefill_len)
    if out_lo < out_hi:
        o_mask = block_lane < (out_hi - out_lo)
        vals = tl.load(ptr + (row_off + out_lo) + block_lane, mask=o_mask, other=0)
    ```
  - Verified **`164 / 164` (`61 / 61` live 910C NPU tests) PASS with 0 errors**.

### Law 4 — Eliminate Host `index_put_` / `torch.zeros` / Unconditional Pack Launch Tax & Enforce Active-Window Profiling
- **Observed on Live Silicon (`stage_c_profiler_summary.json`, `short_r64_p32_o32`)**:
  - Upstream `bincount` launched **7 device kernels totaling `2025.11 µs/call`**:
    - `output_bin_counts[idx] = 0` (`aclnnIndexPutImpl_IndexPutV2` `121.15 µs` + `BroadcastTo` `16.24 µs` + `Fill` `1.01 µs` + `Cast` `0.92 µs`),
    - `torch.zeros(...)` (`aclnnInplaceZero` `8.64 µs`),
    - `_c0_main_bincount_kernel` (`26.17 µs`),
    - unconditional `_c0_main_pack_kernel` (`1850.98 µs` — 91% of total runtime!).
  - Fusing inline row clearing + direct UB bitmask/output counting into a single unique-owner kernel (`_bincount_direct_owner_kernel`) collapsed **7 kernels → 1 kernel (`95.00 µs/call`, `21.32×` device speedup)**; on long/skewed workloads, replacing host `index_put_` + `torch.zeros` with a fused all-core `_clear_penalty_rows_kernel` cut clearing latency **`5.06×–9.39×`** (`146.4 → 28.9 µs` on `skewed_r64_16k`, `126.5 → 13.5 µs` on `repeat_r8_p4096_o4096`).
- **Mandatory Measurement Discipline (Anti-Artifact)**:
  1. **Eliminate the `+900 µs` L2-Hot Event Bubble**: Pre-allocate all `torch.npu.Event(enable_timing=True)` pairs *outside* the timing loop and enqueue L2-Hot iterations back-to-back before a single `torch.npu.synchronize()` (calling `synchronize()` inside each iteration produced a `+907 µs` bimodal artifact in Session 1 that vanished under L2-Cold and hardware profiling).
  2. **Always Pair L2-Cold (`256 MB` Flush) + Active-Window `torch_npu.profiler`**: Use explicit `wait / warmup / active` windows so JIT/setup/warmup tasks never contaminate device CSVs, and verify exact `count == active_iters` per kernel fail-closed (cf. `E17–E19` in `akf gauntlet`).
  3. **Verify Crossover Guard Shapes**: Whenever introducing a Tier-A / Tier-B dispatch boundary, explicitly benchmark intermediate crossover shapes (e.g., `r8_p1024_o128`, `r16_p1536_o64`) so routing heuristics never create a silent mid-length regression band.

---

## 2. Four Large-Model Compiler & Long-Context Silicon Laws (v0.9.1)

### Law 5 — Enforce the 192 KiB (`1,572,864`-bit) AIV Unified Buffer Budget (`ASCEND-UB-OVERFLOW`)
- **Real LLM Failure (`Ascend/sglang#1238`, Qwen3.6-35B-A3B `mamba_state_update`)**:
  - Launching a 3D broadcast tile `(H_BLOCK_SIZE=2, BLOCK_V=128, BLOCK_K=128)` in FP32 inside a `for h_start` loop occupies `2 * 128 * 128 * 32 = 1,048,576 bits` (`128 KiB`); BiShengHIR automatic double-buffering doubles it to **`2,097,152 bits` (`256 KiB`) > `1,572,864 bits` (`192 KiB`)**, failing compilation with `ub overflow, requires 2097152 bits while 1572864 bits available!`.
- **Mandatory Rule**:
  - Eliminate untiled 3D broadcast `tl.load`/`tl.store` tiles inside loops. Flatten physically contiguous 3D slices into UB-bounded 1D chunks (`<= 16 KiB` single-buffer payload, e.g., `BLOCK_SIZE <= 4096` FP32 -> `<= 52 KiB` total UB), or loop over the outer head axis with UB-bounded 2D `(BLOCK_V, BLOCK_K)` tiles (`<= 16 KiB` payload, e.g., `(64, 64)` for FP32 KDA states).

### Law 6 — Promote Outer Pointer Offset Multiplications to `tl.int64` (`ASCEND-INT32-LONGCTX`)
- **Real LLM Failures (FlagMega `dsa_paged_attention`, Qwen3.6 `mamba_state_update`, Qwen4 `prepare_qli_query`)**:
  - On 32K–1M long-context KV caches (>4 GiB) or large batches (`tokens >= 262,144` at `PADDED_HEADS=64, DIM=128`), `page.to(tl.int32) * cache_strides[0]` (`128 * 16,777,216 = 2^31` wraps negative!) or `tl.program_id(0) * stride` silently overflows signed `int32` into OOB global memory accesses.
- **Mandatory Rule**:
  - Promote scalar outer indices and strides to `tl.int64` (`tl.cast(token, tl.int64) * tl.cast(stride, tl.int64)` or `tl.load(...).to(tl.int64) * stride_i64`) while keeping inner contiguous vector lanes (`tl.arange(0, BLOCK)`) in `tl.int32` to avoid UB bloat.

### Law 7 — Partition Cross-AIV Vector Writes on 32-Byte DMA Boundaries (`ASCEND-CROSS-CORE-WRITE`)
- **Real LLM Failure (`vllm-ascend` Qwen4 `prepare_qli_query.py`)**:
  - Using strided per-token core assignment (`token = tl.program_id(0) + offset * tl.num_programs(0)`) to issue sub-32-byte vector `tl.store` bursts (e.g. `PADDED_HEADS in {4, 8}` FP16 = `8B`/`16B < 32B` Ascend MTE3 DMA block) causes adjacent cores to write into the **same 32-byte DMA block / 64B cache line**, creating cross-core cache-line contention and partial-block overwrite hazards; issuing an unmasked zero/one fill followed by a masked overwrite also doubles HBM write traffic.
- **Mandatory Rule**:
  - Partition cores by **contiguous 32-byte-aligned output groups** (`TASKS_PER_GROUP = (32 // elem_bytes) // HEAD_BLOCK`, `start_group = pid * base_groups + tl.where(pid < extra_groups, pid, extra_groups)`), merge active/padding lanes in registers with `tl.where`, and emit a single unmasked 32B-aligned `tl.store`.

### Law 8 — Eliminate Runtime `scf.if` Yield Copies on Large (`>= 32 KiB`) Vector Tiles (`ASCEND-SCFIF-UB-YIELD`)
- **Observed on Live Silicon (`Ascend910_9362`, CANN 9.0.0 / Triton 3.2.0, `S1_fused_8k` `categorical_sample`)**:
  - Writing a runtime Python branch `if is_random: logits = logits / temp` on an 8K FP32 vector (`8192 × 4B = 32 KiB`) causes BiShengHIR to emit an `scf.if` with an extra **32 KiB UB yield buffer**, pushing the kernel over the `192 KiB` (`1,572,864`-bit) UB cap to **`1,645,056 bits`** (`+8.8 KiB` overflow) and failing compilation.
- **Mandatory Rule**:
  - Replace runtime conditional vector reassignments with branchless `tl.where` (`safe_temp = tl.where(is_random, temp, 1.0); logits = logits / safe_temp`), immediately eliminating the `scf.if` yield copy and reclaiming **32 KiB UB** (compile-time `tl.constexpr` guards like `if APPLY_TEMPERATURE:` are specialized away and emit zero `scf.if`).

---

## 3. Machine-Readable Anti-Pattern Checklist (Automated by `akf lint-triton`)

Run pre-flight static AST checks on CPU in **<0.1s (0 NPU card-hours)** before launching any 910C job:

```bash
akf lint-triton path/to/your_triton_kernel.py
akf lint-triton path/to/kernels_dir/ --strict --json
```

| Rule ID | Severity | Static AST Pattern Caught | Hardware Symptom on 910C | Verified Fix |
|---|---|---|---|---|
| `A910C_ATOMIC_OR_LIVELOCK` | `error` | `tl.atomic_or(...)` inside `@triton.jit` | 100% AICore infinite hang (`rc=124`) | Coalesce bitmasks in UB via unique owner / 2D equality + `tl.store` |
| `A910C_INT64_ATOMIC_ADD_LIVELOCK` | `error` | `tl.atomic_add` with `int64` val, `int64` vector offset, or un-narrowed indirect vector `tl.load(...)` index | 100% AICore infinite hang (`rc=124`, CANN 9.0.0 / Triton 3.2.0) | Keep scalar row base `int64`, cast vector scatter idx `.to(tl.int32)`, pass `int32` val, dedup in UB for `int64`/tiny-vocab |
| `A910C_TWO_SIDED_MASK_507035` | `error` | `(offs >= lo) & (offs < hi)` passed as `mask=` to `tl.load`/`tl.store`/`tl.atomic_*` | `507035 ADDR_MISALIGN` (`vec error info: 0xad000000cc`) | Rebase to `out_lo = tl.maximum(start, lo)` + 1-sided mask `lane < (out_hi - out_lo)` |
| `A910C_UNALIGNED_PACK_STRIDE_507035` | `error` | 2D `int8`/`uint8` buffer viewed as `int32` with row width not provably `64B`-aligned (`% 64 != 0`, e.g., `num_words * 32`), or hardcoded non-`16*int32` pack stride | `507035 ADDR_MISALIGN` (`vec error info: 0xd000000fb`, `stride % 16 == 8`) | Pad row word width `padded_words = (num_words + 1) & ~1` (`64B` / `16 × int32` stride) |
| `A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX` | `warning` | Host `tensor[idx] = 0` (`index_put_`) or `torch.zeros(...)` immediately preceding a Triton kernel launch | 7-kernel launch overhead (`~147 µs` clear + `1851 µs` pack) | Replace with `torch.empty(...)` + fused inline clear / all-core clear kernel |
| `ASCEND-UB-OVERFLOW` | `error`/`warning` | Static constexpr/literal tiles `> 192 KiB` (`160 KiB` warn) or unbounded 3D broadcast `tl.load`/`tl.store` inside loops | BiShengHIR compile crash (`ub overflow, requires 2097152 bits while 1572864 bits available`, `Ascend/sglang#1238`) | Flatten contiguous copies to UB-bounded 1D chunks (`<= 16 KiB`) or loop outer axis with bounded 2D `(BLOCK_V, BLOCK_K)` tiles |
| `ASCEND-INT32-LONGCTX` | `error`/`warning` | `tl.program_id(...)` or `int32` page/state index multiplied by large/outer stride (or chained 2-axis product) in pointer math without `tl.int64` | Silent `INT32_MAX` wrap-around OOB on 32K–1M ctx / >4 GiB KV cache (FlagMega `dsa_paged_attention`, Qwen3.6, Qwen4) | Promote scalar outer index & stride via `tl.cast(..., tl.int64)` while keeping inner vector lanes `tl.int32` |
| `ASCEND-CROSS-CORE-WRITE` | `error`/`warning` | Strided cross-AIV vector `tl.store` `< 32B` (e.g., FP16 `PADDED_HEADS in {4, 8}`) or redundant unmasked + masked double-write to same output pointer | Cross-core 32B DMA block contention / partial-line overwrite & 2× HBM write traffic (Qwen4 `prepare_qli_query`) | Partition cores by contiguous 32B output groups (`TASKS_PER_GROUP`), register-merge padding via `tl.where`, single unmasked `tl.store` |
| `ASCEND-SCFIF-UB-YIELD` | `error`/`warning` | Runtime (non-`constexpr`) `if cond: vec = op(vec)` reassigning a large `>= 32 KiB` vector tile | BiShengHIR `scf.if` allocates extra 32 KiB UB yield buffer (live 910C `S1_fused_8k`: `1,645,056 > 1,572,864 bits`) | Use branchless `tl.where` (`safe_temp = tl.where(is_random, temp, 1.0); logits = logits / safe_temp`) |
