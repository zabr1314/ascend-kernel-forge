# Case Study 01: 51 Minutes, ¥5.22 Compute Voucher, ¥0 Cash — Twin Flagship MetaX C550 Attention PRs (`#514` `20.22×` + `#515` `5.37× / 9.45×`)

> **Why this is the cleanest ROI proof of our Thin-Verifier Multi-Agent paradigm**: Starting cold on an unfamiliar domestic GPU (**MetaX 曦云 C550 64GB**, `104 APs`, `Wave64`, `64 KB SRAM/AP`, `8 MB L2`), our protocol produced **two flagship Attention PRs that both beat the official competitor comparison table (MTT S5000)** — in **51 minutes total**, spending **¥5.22** of cloud compute voucher and **¥0 cash**.

- **Upstream Proof #1**: [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`extend_attention`, commit `11ca4aa` — **21/21 pass**, **`20.22×`** official 7-case geomean vs MTT S5000 `19.58×`, `10.27×` independent ABBA, **27 min / ¥2.79 voucher**)
- **Upstream Proof #2**: [`flagos-ai/FlagGems-sglang#515`](https://github.com/flagos-ai/FlagGems-sglang/pull/515) (`context_attention` — **37/37 all green**, core 6-shape **`5.37×`** vs MTT S5000 `3.28×`, full 10-shape **`9.45×`**, **24 min / ¥2.43 voucher**)
- **Signed 32 MB Cold-L2 ABBA Ledger & Companion Repo**: [`evidence/metax_c550_ledger.jsonl`](../evidence/metax_c550_ledger.jsonl) · [`zabr1314/openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend) (Apache-2.0, `commit f93ae5d`)
- **Hardware Memory Pack Distilled**: [`skills/metax-c550-maca/SKILL.md`](../skills/metax-c550-maca/SKILL.md) · [`hardware_kb/metax_c550.json`](../hardware_kb/metax_c550.json)

---

## 1. Live Silicon Characterization (First 3 Minutes on C550)

Instead of guessing NVIDIA hyperparameters on a domestic Wave64 chip, the **Silicon Judge** immediately measured the real hardware roofline on MetaX C550 64GB (`Driver 3.100.1`, `MACA 3.9.0.31`, `Triton 3.6.0`, `sGPU-M: Disabled`):
- **Topology**: `104 APs`, `Wave64`, **`65,536 B` (64 KB) hard per-AP SRAM cap**, **`8 MB` L2** (`32 MB = 4× L2` cold-cache flush).
- **Batched GEMM Roofline (`256 × 2048 × 2048 × 128`)**: `FP32 IEEE = 33.9 TFLOPS`, **`TF32 MMA = 52.5 TFLOPS`**, **`BF16 MMA = 155.6 TFLOPS`**, **`FP16 MMA = 160.9 TFLOPS`**.

---

## 2. Part A — `extend_attention` (`#514`, 27 Min, ¥2.79): `D=256` 64 KB Crash → `20.22×`

| Stage | What Broke / Was Caught on Live C550 | Architectural Fix | Result |
|---|---|---|---|
| **Crash 1** | Generic attention requested **`73,728 B > 65,536 B`** at `D=256` (`OutOfResources`) and overflowed 64 KB at `D=128, BLOCK_N=64, num_stages=2`. | Shrunk `BLOCK_N=16` (`D=128: 64×16×2`; **`D=256: 32×16×2`**) instead of dropping to `num_stages=1` (which lost **~3.8×** throughput!). | Fits `<= 64 KB` with full 2-stage pipelining |
| **Trap 2** | Generic Triton forced `input_precision="ieee"` on FP16/BF16 `tl.dot`, bypassing 160.9 TFLOPS 16-bit MMA; also launched a redundant prefix gather copy. | Switched to `tl.dot(..., allow_tf32=False)`, packed GQA query heads into `BLOCK_M`, read prefix K/V directly via `kv_indices`, coalesced `[BLOCK_N, BLOCK_D]` K + `tl.trans(k)`, `exp2` softmax. | **`13.35×–13.84×`** on `D=128` vs generic |
| **Red-Team Catch 3** | **`num_warps=8` on `D=128` `tl.dot` in Triton 3.6.0 MACA caused silent numerical corruption (`diff > 0.2`)!** Plus 14-case edge suite probed **negative `kv_indices`**, odd `group_size=3`, strided Q, empty batch. | Hard-banned `num_warps=8` (locked `num_warps=2/4`) and added negative-index wrap-around + clean fallbacks. | **21/21 pass**, **`20.22×`** official (vs MTT S5000 `19.58×`), **`10.27×`** independent ABBA (`13.27×` vs ref in 32 MB cold-L2 ledger) |

---

## 3. Part B — `context_attention` (`#515`, 24 Min, ¥2.43): `7.7×` Register-Spill Collapse → `37/37` Green & `5.37× / 9.45×`

Armed with the Part A `SKILL.md`, Part B went even faster — and uncovered **four compiler traps unique to Triton 3.6.0 MACA**:

| Trap Exposed on Live C550 | Measured Impact | Compiler-Aware Fix |
|---|---|---|
| **Loop-carried 2-D pointer tensors (`k_ptrs += step`)** | **`7.7×` register-spill collapse** (`19.6 ms → 150.3 ms`!) | Recompute `[BLOCK_N, BLOCK_D]` pointers from scalar `n0` inside the inner loop |
| **Pre-loading K & V together + `>32 KB` SRAM** | Starved occupancy to 1 block/AP & spilled registers | Decouple K → `QK^T` → softmax → load V → `PV` (**`+10–12%`** TF32, **`+3.7×`** FP16) with `BLOCK_M=32, BLOCK_N=16, num_warps=2, num_stages=1` (`<= 32 KB` → **2 concurrent blocks/AP**) |
| **In-place `tl.dot(p, v, acc)`** | Serialized vector rescaling with MMA | Use separate `acc = acc * alpha[:, None] + tl.dot(p, v)` (**`+10–56%`** across shapes!) |
| **Redundant outer persistent `for m_block` loop + `.max().item()`** | Added **`+42–58%`** overhead on short sequences (`1×128`, `8×128`) | Switch to flat `(cdiv(max_input_len, BLOCK_M), H, B)` grid & drop host sync |

- **Verified Live MetaX C550 Result (`#515`)**: **37/37 upstream tests all green**, core 6-shape **`5.37×`** beating official MTT S5000 (`3.28×`), full 10-shape **`9.45×`**, up to **`4.41×`** vs generic Triton (`B=64, S=2048`) in the signed 32 MB cold-L2 ABBA ledger (`5.64×` geomean vs Torch Ref, `max_abs_err <= 4.83e-3`).

---

## 4. Human Decisions（人类决策笔记）

> Why 51 minutes and ¥5.22 produced two flagship PRs + 9 reusable compiler laws instead of one-off brittle patches:

1. **Measuring the real roofline before optimizing (`33.9 → 52.5 → 155.6 → 160.9 TFLOPS`)**: Spending 3 minutes characterizing `104 APs / Wave64 / 64 KB SRAM / 8 MB L2` gave the Solver ground-truth physics instead of NVIDIA assumptions — immediately exposing why `input_precision="ieee"` left 4.7× on the table and why `<= 32 KB` unlocked 2-block occupancy on `#515`.
2. **Never accepting "green CI via lazy shortcuts"**: Refusing `num_stages=1` on BF16 `#514` saved **~3.8×**; refusing to shrug off the `150.3 ms` spike on `#515` isolated the **`7.7×` loop-carried 2-D pointer spill**; and running full edge sweeps caught the silent **`num_warps=8` (`diff > 0.2`)** MACA compiler bug before it ever reached upstream.
3. **Compounding hardware memory across operators (`#514 → SKILL.md → #515`)**: Immediately distilling `#514` into a 1-page `SKILL.md` + signed 32 MB cold-L2 ABBA ledger (`evidence/metax_c550_ledger.jsonl` & `openkda-multi-backend`) let `#515` finish in **24 minutes for ¥2.43** — proving that **1-page hardware memory packs + an immutable ABBA judge compound exponentially across every new operator on a chip**.
