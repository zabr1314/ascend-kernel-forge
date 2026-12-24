# Case Study 04: Ascend 910B4 Bare-Metal Ascend C (`507015` → L2 Coherence Storm → Dual-Stream PDL) & Rapid S10 Ascend C Climb (`#106`)

- **Live Silicon & Verbatim Logs in This Repo**:
  - `kernels/rmsnorm_linear/` & [`zabr1314/ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear) (also discussed in [`vllm-ascend#27200`](https://github.com/vllm-project/vllm-ascend/issues/27200#issuecomment-8018385987))
  - `kernels/swiglu_downproj/results/` ([`gen0.log`](../kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen0.log) → [`gen1.log`](../kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen1.log) → [`gen2.log`](../kernels/swiglu_downproj/results/910b4_swiglu_downproj_gen2.log))
  - `kernels/w8a8_swiglu_quant/results/` ([`910b4_w8a8_full_4way.log`](../kernels/w8a8_swiglu_quant/results/910b4_w8a8_full_4way.log))
  - `kernels/w8a8_transformer_mlp/results/` ([`910b4_w8a8_mlp_block.log`](../kernels/w8a8_transformer_mlp/results/910b4_w8a8_mlp_block.log))
  - Ascend S10 Contest (`cannjudge.cn`): Team **「放弃幻想，突破封锁」** (Captain: Yulin Hong), climbing from **zero prior Ascend C experience** to **Rank `#106`** using these distilled UB/AIC/AIV playbooks.
- **Hardware Memory Packs Distilled**: [`skills/ascend-dav-c220/SKILL.md`](../skills/ascend-dav-c220/SKILL.md) · [`skills/ascend-s10-ascendc/SKILL.md`](../skills/ascend-s10-ascendc/SKILL.md)

---

## 1. Three Bare-Metal Failures That Broke Naive AI-Generated Ascend C

Starting with zero years of legacy Ascend C experience, letting an LLM write Ascend C straight from CANN documentation immediately hit **three hardware walls that barely exist in public tutorials**:

1. **Hardware Fault `error 507015` (L0A/L0B Dual-Bank Read/Write Conflict)**:
   - Overlapped `LoadData` + `Mmad` ping-pong buffers collided inside L0A/L0B because slot spacing was not aligned to **32 KB (`0x8000` / 16,384 FP16 elements)** and the inner `K` loop used a dynamic `slot = iter & 1` variable instead of a **compile-time unroll-by-2 with literal `EVENT_ID3 / EVENT_ID4`**.
2. **3× Mysterious AIV Slowdown (L2 Directory Coherence Storm)**:
   - Under true dual-stream `AIV || AIC` Programmatic Dependent Launch (PDL), AIV standalone time was `8.1 µs`, yet inside PDL AIV ballooned to **`21.6 µs`**.
   - **Root Cause**: 20 AIC cores tight-polling `gm_dcci` on the sync flag saturated the 192 MB L2 coherence directory and starved AIV's HBM/L2 writes. Replacing tight polling with **1-shot MTE2/MTE3 flag bursts + ~64-iter scalar backoff (~0.15 µs)** eliminated the storm completely.
3. **The Native `MIX_AIC_1_2` `+4.6–7.5 µs` FFTS+ Launch Tax (Exposed by 50 MHz Micro-Probes)**:
   - Conventional wisdom says "fuse AIV + AIC into a single `KERNEL_TYPE_MIX_AIC_1_2` op."
   - Writing raw `50 MHz` hardware cycle micro-probes proved the truth: although in-kernel `CrossCoreSetFlag<0x2>` handoff takes only **`0.29 µs`**, a single-op `MIX_AIC_1_2` pays **`+4.60 to +7.53 µs` FFTS+ launch/sync overhead** over Zero-Epoch Dual-Stream PDL — which is why Dual-Stream PDL swept native `MIX` **`39/39`** on `RMSNorm+Linear` and **`36/36`** on `SwiGLU+DownProj`!

---

## 2. Live 910B4 3-Generation Evolution (`SwiGLU + DownProj` & Full W8A8 MLP)

All measurements below were collected on live **Ascend 910B4 (`CANN 9.2.1`, `torch_npu 2.9.0`, `NPUGraph` P50)** against fair stock baselines (`aclnnOut`, production **`FRACTAL_NZ` `aclnnNZ`**, and Huawei's official fused **`torch_npu.npu_add_rms_norm_dynamic_quant`**):

| Production Chain | Key Architectural Breakthrough | Verified Live 910B4 Result (Verbatim Logs in `kernels/`) | Disclosed Limitations |
|---|---|---|---|
| **FP16 `RMSNorm + Linear`** | Zero-Epoch Dual-Stream PDL + 20-AIC fractal N-split (`16×208 + 4×192`) + 32 KB L0 ping-pong | **18/18 L2-Cold** vs `aclnnOut` (`1.060×`) & **`FRACTAL_NZ aclnnNZ` (`1.038×`)**; **39/39** vs native `MIX` | Single-op `MIX` only beats PDL if amortizing multiple fused stages |
| **FP16 `SwiGLU + DownProj`** | Gen 0 (`BN=128` 2-wave tail) → Gen 1 (20-AIC fractal N-split) → Gen 2 (wide-K `BK_L1=512` 1024B bursts when `M<=32` fits 512 KB L1!) | L2-Hot **18/18** (`1.255×` geomean, peak **`1.44×`**); L2-Cold **16/18** vs `aclnnOut`; **36/36** vs `MIX` | 2/18 L2-Cold large-M shapes near parity (`0.98×–1.00×`) |
| **W8A8 `SwiGLU + DynQuant + NZ QuantMatmul`** | Direct UB FP16→INT8 fused quant + zero-row guard + `FRACTAL_NZ` | Standalone Ascend C **15/16 (`1.29×–2.01×`)**; E2E **20/20 clean sweep** (L2-Hot `1.07×–1.31×`, L2-Cold `1.05×–1.22×`) | Triton counterpart [`vllm-ascend#28168`](https://github.com/vllm-project/vllm-ascend/pull/28168): 22/22 (`1.07×–1.88×`) |
| **Full W8A8 Transformer MLP Block** | Fused `Add+RMSNorm+DynQuant` + `GateUp` + `SwiGLU+DynQuant` + `DownProj` | Standalone beats official fused `npu_add_rms_norm_dynamic_quant` **15/17 (`1.05×–1.17×`)**; Full MLP beats `StockFusMLP` **13/15 L2-Hot (up to `1.15×`)** & **11/15 L2-Cold >320 MB (up to `1.11×`)** | Explicitly disclosed small losses at large-`M` (`M=5120`) where GEMM saturates Cube compute |

### Transfer to Ascend S10 Contest (`#106`)
Distilling those exact 910B4 UB/L1/L0/vectorization laws into [`skills/ascend-s10-ascendc/SKILL.md`](../skills/ascend-s10-ascendc/SKILL.md) enabled our team (**「放弃幻想，突破封锁」**) to climb from zero Ascend C background to **Rank `#106`** on the live `cannjudge.cn` Ascend S10 leaderboard — validating that a compact, hardware-grounded `SKILL.md` + strict verifier transfers cleanly to brand-new Ascend C operators.

---

## 3. Human Decisions（人类决策笔记）

> The hardest engineering discipline in this entire case study was **making our own benchmarks brutally hard to beat**:

1. **Insisting on `FRACTAL_NZ` + Official Fused Baselines + `>320 MB` L2-Cold Rings**: Early prototypes easily showed "1.6×–2.0×" against naive ND weights and L2-hot buffers. The human lead rejected those inflated numbers, rebuilt the harness around Huawei's production **`FRACTAL_NZ` (format=29)** weights, pre-allocated `aclnnOut`, Huawei's own fused `npu_add_rms_norm_dynamic_quant`, **`>320 MB` distinct buffer rings** (exceeding 910B4's 192 MB L2), and **50× mutated reused-pointer ACLGraph replays**. Every speedup left standing after that purge is real.
2. **Disclosing losing shapes and downgrading `arch35` honestly**: When `M=5120` slightly lagged `StockFusMLP` in L2-Cold, we published the exact losing rows in the repo instead of deleting `M=5120` from the sweep. Likewise, `hardware_kb/arch35_ascend950.json` is explicitly labeled `EXPERIMENTAL / live_silicon_verified=false` (derived only from public `vllm-ascend` source) — never misrepresented as live Ascend 950 silicon verification.
3. **Measuring hardware physics instead of trusting folklore**: Rather than accepting "single-op `MIX` is always faster" on faith, ordering a `50 MHz` micro-probe revealed the exact `+4.6–7.5 µs` FFTS+ tax vs `0.29 µs` handoff — unlocking an optimization axis that standard CANN templates completely missed.
