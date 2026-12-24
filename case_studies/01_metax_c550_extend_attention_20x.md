# Case Study 01: MetaX C550 64GB `extend_attention` — From `D=256` 64 KB SMEM Crash to `20.22×` Official / `10.27×` Independent ABBA in 27 Minutes

- **Upstream Proof**: [`flagos-ai/FlagGems-sglang#514`](https://github.com/flagos-ai/FlagGems-sglang/pull/514) (`perf(metax): add GQA-packed extend_attention kernel for MetaX GPUs`, commit `11ca4aa`)
- **Live Silicon**: MetaX C550 64GB (`MXMACA` Triton, cloud rental cost **¥2.7** / **27 minutes** wall-clock end-to-end)
- **Hardware Memory Pack Distilled**: [`skills/metax-c550-maca/SKILL.md`](../skills/metax-c550-maca/SKILL.md) · [`hardware_kb/metax_c550.json`](../hardware_kb/metax_c550.json)

---

## 1. The Starting Point & Why Generic Triton Failed on MetaX C550

The upstream generic `extend_attention` path in `FlagGems-sglang` had three stacked problems on MetaX C550:
1. **Hard crash at `head_dim = 256`**: Generic FlashAttention tiling assumed NVIDIA-sized shared memory (164–228 KB). On MetaX C550, per-AP shared memory is strictly **`65,536 B` (64 KB)** — causing an immediate compilation/launch failure:
   ```text
   OutOfResources: shared memory (Required: 73728 > 65536)
   ```
2. **Hidden matrix-unit killer (`input_precision="ieee"`)**: The generic Triton kernel passed `input_precision="ieee"` on FP16/BF16 `tl.dot(...)`, which silently **disabled MetaX C550's native 16-bit matrix-unit MMA** and pushed inner products onto slow fallback paths.
3. **Redundant memory traffic**: Prefix `k_buffer` / `v_buffer` were first gathered into an intermediate contiguous tensor via a separate kernel launch (+ `torch.zeros_like`), and every query head reloaded the same KV tile independently instead of sharing loads across GQA groups.

---

## 2. Multi-Agent Evolution Trajectory (Crash → Red-Team Catch → Live Breakthrough)

| Iteration | Role Action | What Happened on Live MetaX C550 | Verdict |
|---|---|---|---|
| **Gen 0** | **Scout + Solver** | Audited generic `extend_attention`, confirmed `input_precision="ieee"` and separate prefix gather copy. Proposed first GQA-packed direct-load kernel with NVIDIA-like `BLOCK_M=64, BLOCK_N=32, num_stages=2`. | **CRASH** (`D=256` & `D=128` tripped 64 KB per-AP SMEM wall) |
| **Gen 1** | **Solver (Naive Fix)** | Proposed dropping `num_stages=2 → 1` to fit under 65,536 B quickly. | **VETOED / REJECTED** — profiling showed losing software pipelining (`num_stages=1`) throws away **~3.8×** throughput! |
| **Gen 2** | **Solver + Red-Team** | Kept **`num_stages=2`** across all regimes and reshaped tiles under 64 KB (`D<=64: 64×32`, `64<D<=128: 64×16` + high-batch `32×16`, **`128<D<=256: BLOCK_M=32, BLOCK_N=16, num_stages=2`**). Switched `tl.dot(..., allow_tf32=False)`, coalesced `[BLOCK_N, BLOCK_D]` K load + `tl.trans(k)`, `exp2` online softmax (`sm_scale * 1.44269504`), and direct `kv_indices` loading. | **PASS** — `D=256` fits cleanly `<= 64 KB` with full 2-stage pipelining |
| **Gen 3** | **Red-Team Critic** | Forced a **14-case adversarial edge suite** before allowing PR open: caught potential wrap-around behavior on **negative `kv_indices`**, odd `group_size ∈ {1, 3, 4, 8, 16}`, non-unit last-dim strides, `fp32` / `D > 256` / `int32` overflow fallbacks, and empty batches. | **21/21 PASS** (7/7 pytest + 7/7 CPU ref + 14/14 edge cases) |
| **Gen 4** | **Silicon Judge** | Ran **both** the official 7-case FlagGems benchmark AND an **independent interleaved ABBA (`A -> B -> B -> A`)** benchmark with `>128 MB` L2 flush and hardware Event timers. | **VERIFIED BREAKTHROUGH** |

---

## 3. Verified Live MetaX C550 Results

- **Correctness**: **21/21 pass** (`7/7` upstream pytest + `7/7` CPU reference + `14`-case edge torture suite including `D=256`, `fp16/bf16/fp32`, `group_size=3`, zero prefix, negative `kv_indices`, mixed empty sequences, strided Q, and empty batch).
- **Official 7-case comprehensive geomean**: **`20.22×`** (surpassing the official comparison table's MTT S5000 `19.58×` baseline).
- **Independent anti-cheat ABBA geomean (`>128 MB` L2 flush)**: **`10.27×`** (both numbers explicitly reported in PR `#514` so reviewers can verify cold, de-biased hardware reality).
- **Total cloud silicon spend**: **27 minutes / ¥2.7**.

---

## 4. Human Decisions（人类决策笔记）

> Why this breakthrough happened — and what would have gone wrong on "autopilot":

1. **Refusing the "lazy `num_stages=1` hack"**: When `D=256` hit `73728 > 65536`, the fastest way to make tests turn green was dropping `num_stages` from `2` to `1`. The human lead explicitly blocked that shortcut and forced the Solver to preserve `num_stages=2` by restructuring `BLOCK_M`/`BLOCK_N` + GQA packing — recovering **~3.8×** real throughput that a "make CI pass" agent would have silently left on the table.
2. **Insisting on dual reporting (`20.22×` official + `10.27×` independent ABBA)**: Reporting only the higher official suite number (`20.22×`) looks flashier on a slide, but breaks trust with seasoned kernel maintainers who know cold-cache ABBA timing is stricter. Publishing *both* tables side-by-side made the PR immediately credible under technical review.
3. **Turning a 27-minute single-card sprint into permanent cross-chip memory**: Instead of moving on after opening `#514`, the exact physical invariants (`64 KB SMEM`, `input_precision="ieee"` ban, `D=256` `32×16×2` tiling, negative `kv_indices` edge test) were immediately distilled into [`skills/metax-c550-maca/SKILL.md`](../skills/metax-c550-maca/SKILL.md) and the `metax` plugin in `akf`, so every future MetaX operator starts from Gen 2 instead of Gen 0.
