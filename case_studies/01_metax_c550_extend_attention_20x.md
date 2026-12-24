# Case Study 01: 75 Minutes, ¥7.67 Cloud Voucher — Three Open MetaX C550 PRs (`#514`, `#515`, `fla#2311`)

> **Summary**: Starting cold on a domestic Wave64 GPU (**MetaX C550 64GB**, `104 APs`, `64 KB SRAM/AP`, `4 KB/thread pri_mem_sz`, `8 MB L2`), our workflow produced **three open cross-repo PRs** in **75 minutes of C550 silicon time (¥7.67 cloud voucher)** while distilling 12 Triton 3.6.0 / MACA 3.9 compiler gotchas into [`skills/metax-c550-maca/SKILL.md`](../skills/metax-c550-maca/SKILL.md).

- **PR #1 (Open)**: [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`extend_attention`, commit `11ca4aa` — 21/21 pass, **27 min / ¥2.79**)
- **PR #2 (Open)**: [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) (`context_attention` — 37/37 pass, **24 min / ¥2.43**)
- **PR #3 (Open)**: [`fla-org/flash-linear-attention#2311`](https://github.com/fla-org/flash-linear-attention/pull/2311) (first full MetaX backend in `fla`, 21 Wave64 `num_warps=32` fixes + 64 KB `check_shared_mem` missing-parentheses bug fix, `chunk_kda` `55.10×`, **24 min / ¥2.45**)
- **SHA-256-Fingerprinted 32 MB Cold-L2 ABBA Ledger**: [`evidence/metax_c550_ledger.jsonl`](../evidence/metax_c550_ledger.jsonl) · [`zabr1314/openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) (Apache-2.0)

---

## 1. Benchmark Provenance & Metric Reconciliation

Because upstream PR tables and our committed cold-L2 ABBA ledger use different baselines and shape sets, we report both side-by-side:

| Operator (PR) | Committed 32 MB Cold-L2 ABBA Ledger (`evidence/metax_c550_ledger.jsonl`) | Upstream PR Benchmark Table | Important Precision / Baseline Notes |
|---|---|---|---|
| `extend_attention` (`#514`, `bf16`) | **`6.48×`** geomean vs generic Triton (`13.35×` max at `B=8, N=2048`); **`13.27×`** geomean vs PyTorch eager ref (7 shapes) | **`20.22×`** FlagGems official 7-case comprehensive geomean (MTT S5000 table: `19.58×`); **`10.27×`** independent 14-case ABBA | All 7 ledger shapes `max_abs_err <= 3.87e-3` (BF16). |
| `context_attention` (`#515`, `fp32`) | **`2.37×`** geomean vs generic Triton (`4.41×` max at `B=64, S=2048`); **`5.64×`** geomean vs PyTorch eager ref (10 shapes) | **`5.37×`** core 6-shape official geomean (MTT S5000 table: `3.28×`); **`9.45×`** all 10 shapes | Uses `input_precision="tf32"` on FP32 inputs (`max_abs_err <= 4.83e-3`); on `S=2048` shapes, the unoptimized generic Triton baseline was ~1.4× slower than PyTorch eager (`baseline_us > reference_us`). |
| `chunk_kda` (`fla#2311`) | Measured directly inside `fla` benchmark suite on live C550 | **`55.10×`** vs PyTorch reference | First full MetaX backend in `fla`; fixes 21 Wave64 `num_warps=32` crashes. |

---

## 2. Silicon Characterization (First 3 Minutes on C550)

Before touching kernel code, we measured the actual MetaX C550 64GB hardware profile (`Driver 3.100.1`, `MACA 3.9.0.31`, `Triton 3.6.0`, `sGPU-M: Disabled`):
- **Topology**: `104 APs`, **`Wave64`** (`max 1,024 threads/block → num_warps <= 16`), **`65,536 B` (64 KB) per-AP SRAM cap**, **`4 KB/thread` private memory (`pri_mem_sz`)**, **`8 MB` L2** (`32 MB = 4× L2` cold flush).
- **Batched GEMM Roofline (`256 × 2048 × 2048 × 128`)**: `FP32 IEEE = 33.9 TFLOPS`, **`TF32 MMA = 52.5 TFLOPS`**, **`BF16 MMA = 155.6 TFLOPS`**, **`FP16 MMA = 160.9 TFLOPS`**.

---

## 3. Sprint 1 — `extend_attention` (`#514`, 27 Min, ¥2.79)

| Issue Hit on Live C550 | Root Cause & Fix | Measured Impact |
|---|---|---|
| **`D=256` `OutOfResources` (`73,728 > 65,536`)** | Generic tiling assumed NVIDIA SMEM sizes. Instead of dropping `num_stages=2 → 1` (~3.8× slower), shrunk `BLOCK_N=16` (`D=128: 64×16×2`; `D=256: 32×16×2`). | Fits `<= 64 KB` while keeping 2-stage pipelining |
| **`input_precision="ieee"` + prefix gather copy** | Bypassed native 16-bit MMA (`155.6–160.9 TFLOPS`) and paid extra HBM gather traffic. Switched to `allow_tf32=False`, GQA head packing in `BLOCK_M`, direct `kv_indices` loads, coalesced `[BLOCK_N, BLOCK_D]` K + `tl.trans(k)`, and `exp2` softmax. | `6.48×` geomean (`13.35×` max) vs generic Triton in 32 MB ABBA ledger |
| **`num_warps=8` silent corruption on `D=128`** | Triton 3.6.0 MACA produced `diff > 0.2` with `num_warps=8` on `D=128` `tl.dot`. Locked `num_warps=2/4` and added 14-case edge tests (incl. negative `kv_indices`, odd `group_size=3`). | 21/21 accuracy tests pass |

---

## 4. Sprint 2 — `context_attention` (`#515`, 24 Min, ¥2.43)

Four Triton 3.6.0 MACA compiler quirks surfaced on live C550:
1. **Loop-carried 2-D pointer tensors (`k_ptrs += step`)**: holding `[BLOCK_N, BLOCK_D]` 64-bit pointer tiles across inner iterations caused a **`7.7×` register-spill collapse** (`19.6 ms → 150.3 ms`). Recomputing pointers from scalar `n0` inside the loop fixed it.
2. **2-block occupancy (`<= 32 KB` SRAM) + K/V live-range decoupling**: loading K → `QK^T` → softmax → V → `PV` with `BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1` kept SRAM `<= 32 KB` (2 concurrent blocks/AP; `+10–12%` TF32, `+3.7×` FP16).
3. **Separate accumulation**: `acc = acc * alpha[:, None] + tl.dot(p, v)` beat in-place `tl.dot(p, v, acc)` by **`+10–56%`** across shapes.
4. **Flat grid vs outer `for m_block` loop**: dynamic outer persistent loops added **`+42–58%`** overhead on short sequences (`1×128`, `8×128`); switching to a flat grid and removing `b_seq_len.max().item()` host syncs eliminated it.

---

## 5. Sprint 3 — `fla-org/flash-linear-attention#2311` (24 Min, ¥2.45)

Applying the C550 skill pack to `fla` surfaced two additional Wave64 / driver caps plus an upstream precedence bug:
1. **Wave64 `num_warps <= 16`**: `warpSize=64` with 1,024 max threads/block causes `num_warps=32` (2,048 threads) to fail at launch (`invalid configuration argument`); fixed across **21 sites**.
2. **`4 KB/thread` private-memory cap (`pri_mem_sz`)**: `l2norm` (`BT=128, D=512, num_warps=1`) and `kda_gate` (`BT=128, D=128, num_warps=2`) spilled to ~5 KB/thread and crashed; capping `BT <= 64` with `num_warps >= 4` (and per-row reductions for `D > 256`) fixed the crashes and cut cold JIT time `1.92×`.
3. **Upstream `check_shared_mem` missing-parentheses bug**: fixed a precedence bug affecting all 64 KB accelerators; `chunk_kda` reached **`55.10×`** vs PyTorch reference on live C550.

---

## 6. Human Decisions

1. **Profile the roofline before guessing tiles**: Three minutes of GEMM micro-benchmarking (`33.9 → 52.5 → 155.6 → 160.9 TFLOPS`) immediately exposed why `input_precision="ieee"` left ~4.7× on the table and why `<= 32 KB` unlocked 2-block occupancy on `#515`.
2. **Reject lazy "CI-green" shortcuts**: Refusing `num_stages=1` on BF16 `#514` preserved ~3.8× throughput; investigating the `150.3 ms` anomaly on `#515` isolated the `7.7×` loop-carried pointer spill; running full edge checks caught `num_warps=8` silent corruption before review.
3. **Distill each sprint into `SKILL.md` immediately**: Reusing the C550 notes cut setup time on `#515` and `fla#2311` to ~24 minutes each instead of rediscovering 64 KB SRAM and MACA compiler quirks from scratch.
