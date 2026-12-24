# Case Study 02: Huawei Ascend 910B4 `FlagGems` `vector_norm` — Zero-Regression `4.12×` Speedup Across 150 Shapes (Beating Native `torch_npu` `1.57×`)

- **Upstream Proof**: [`flagos-ai/FlagGems#12946`](https://github.com/flagos-ai/FlagGems/pull/12946) (`[Performance][Ascend] Optimize vector_norm with persistent vector-core tiling and zero-copy FP16 loads`, Part of `#11337`, CLA green)
- **Live Silicon**: Huawei Ascend 910B4 (`dav-c220`, `20 AIC / 40 AIV`, `CANN 9.2.1`, `triton_ascend 3.6.0`)
- **Hardware Memory Pack Distilled**: [`skills/ascend-dav-c220/SKILL.md`](../skills/ascend-dav-c220/SKILL.md) · [`hardware_kb/dav_c220_910b4.json`](../hardware_kb/dav_c220_910b4.json)

---

## 1. The Hidden Bottlenecks in Generic Ascend `vector_norm`

A naive benchmark on one large FP32 tensor misses why production `vector_norm` underperformed native `torch_npu` on Ascend 910B4. Profiling and source inspection exposed **five stacked hardware anti-patterns**:
1. **Unnecessary host-side FP32 pre-copy**: The wrapper called `x.to(torch.float32)` before launching the Triton kernel, doubling HBM bandwidth traffic on every FP16/BF16 tensor.
2. **Scalar inner reduction (`BLOCK_MID_SUB = 1`)**: A degenerate sub-block loop serialized reduction inside UB instead of vectorizing wide contiguous chunks.
3. **Unbounded grid launch (`coreDim > 65535` crash)**: Launching one Triton program per row (`grid = (M,)`) exceeded Ascend's hardware `coreDim <= 65535` limit on large batch/token tensors, AND suffered `int32` pointer offset overflow (`#11337`).
4. **Tiny autotune tiles**: Small `BLOCK_N` tiles under-utilized Ascend 910B4's 192 KB UB and 40 AIV cores on long reduction dimensions.
5. **Missed algebraic fast paths**: Common norms `ord ∈ {1, -1, -2}` paid generic `pow`/`log` transcendental math instead of pure `abs` / reciprocal / inverse-square reductions.

---

## 2. Multi-Agent Evolution Trajectory (Bottleneck → Regression Trap → 150/150 Clean Sweep)

| Iteration | Role Action | What Happened on Live Ascend 910B4 | Verdict |
|---|---|---|---|
| **Gen 0** | **Scout** | Mapped `FlagGems` Ascend `vector_norm` wrapper + Triton kernel + open `#11337` (`int64` offset & large-grid crash) into a single scoped target. | Scope locked |
| **Gen 1** | **Solver** | Removed host `x.to(torch.float32)` copy (direct FP16/BF16 UB loads with FP32 accumulation), replaced `BLOCK_MID_SUB = 1` with persistent UB-resident multi-row tiles (`BLOCK_N` up to `4096`), capped grid to `min(num_aiv_cores, num_tiles)`, promoted offsets to `tl.int64`, and added algebraic fast paths for `ord ∈ {1, -1, -2}`. | Big wins on medium/large shapes (`2×–4×`), **BUT** slow on very narrow `M < num_cores, N >= 262144` (too few rows to saturate 40 AIVs) |
| **Gen 2** | **Solver** | Added a 2-stage **split-`N`** kernel path so `M < num_cores, N >= 262144` spreads reduction work across all 40 AIV cores. | **RED-TEAM CATCH** — sweeping all 150 shapes revealed small-`N` shapes regressed if split-`N` triggered too early (2-kernel launch tax > compute gain)! |
| **Gen 3** | **Red-Team + Silicon Judge** | Tightened exact dispatch threshold (`M < num_cores and N >= 262144`) and verified the **full 150-shape matrix** (dtypes × `ord` values × small/medium/huge/non-contiguous shapes) against both upstream FlagGems AND native `torch_npu.linalg.vector_norm`. | **150/150 ZERO REGRESSION, up to `4.12×`** |

---

## 3. Verified Live Ascend 910B4 Results

- **Full-matrix correctness & regression sweep**: **150/150 pass, zero regressions** across FP16, BF16, FP32, multiple `ord` values (`0, 1, 2, -1, -2, inf, -inf, p`), tiny tensors, wide-`N` tensors (`N >= 262144`), and huge `M > 65535` tensors (`#11337` fixed cleanly).
- **Peak speedup vs upstream FlagGems**: **up to `4.12×`**.
- **Head-to-head vs Huawei native `torch_npu`**: beats native `torch_npu` by up to **`1.57×`**.
- **Upstream compliance**: CLA signed & green on [`flagos-ai/FlagGems#12946`](https://github.com/flagos-ai/FlagGems/pull/12946).

---

## 4. Human Decisions（人类决策笔记）

> The judgment calls that turned a "demo speedup" into an upstream-mergeable PR:

1. **Zero-regression policy across all 150 shapes (banning cherry-picking)**: Many kernel PRs show a 4× chart on 5 hand-picked huge shapes while silently regressing 30% on tiny shapes that real models call every step. The human lead enforced a hard **150/150 zero-regression gate**, which directly exposed and fixed the split-`N` dispatch crossover threshold.
2. **Bundling the `#11337` `int64` / `coreDim > 65535` correctness fix with the performance PR**: Instead of treating performance and correctness as separate hacks, persistent AIV tiling solved *both* the 65,535 grid-limit crash and kernel launch overhead in one clean architectural change.
3. **Comparing honestly against native `torch_npu` (not only against the slow old Triton baseline)**: Beating an unoptimized Python wrapper by 4× is table stakes; proving `1.57×` over Huawei's own native `torch_npu` C++ implementation is what validates that Triton-Ascend can be first-class on 910B4 when UB tiling and zero-copy loads are engineered properly.
