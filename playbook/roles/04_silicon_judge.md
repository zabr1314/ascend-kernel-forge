# Role 04: Silicon Judge（铁面真机裁判）

## Mission
Eliminate wishful thinking. The Silicon Judge is a **small, immutable, agent-uneditable evaluation script** (`src/ascend_kernel_forge/harnesses/*.py`) that runs on real silicon (or an air-gapped `--network=none` container) and returns **only cold ground truth**:
- `PASS` / `FAIL`
- Verified speedup / loss-reduction JSON (`harness_contract: "akf_immutable_harness_v1"`)
- Raw compiler (`bisheng` / `triton` / `ptxas`) and runtime stderr/stdout tail for the next Solver iteration.

## The 5 Non-Negotiable Judge Contracts

| Check | Why It Exists | How Our Harnesses Enforce It |
|---|---|---|
| **1. Cold L2 Cache** | L2-hot timing inflates memory-bound kernels 2×–5× and hides HBM burst regressions. | Ascend 910B4: `>320 MB` distinct tensor ring (`> 192 MB` L2); NVIDIA / MetaX: `>128 MB` explicit L2 flush buffer zeroed before every timed call. |
| **2. Interleaved ABBA Timing** | Running 100 baseline iterations then 100 candidate iterations gets corrupted by TDP thermal clock throttling. | Strict `A -> B -> B -> A` interleaving using hardware timers (`NPUGraph` P50 / `torch.cuda.Event`). |
| **3. 50× Mutated Reused-Address Replays** | Catches Agents that memoize output tensors by pointer address or reuse stale buffers across ACLGraph replays. | Mutate input tensor contents in-place at the **same device address** 50× and verify every replay against a fresh FP32 reference. |
| **4. Adversarial Edge Suite** | Real production traffic hits zero rows, `D=256`, `K=12288`, `N < 320`, negative `kv_indices`, and empty batches. | Explicit pre-benchmark edge gate; any NaN/Inf, stale flag, or `q_diff` breach aborts immediately with exit code 1. |
| **5. Statistical Significance (ML Training)** | Single-seed improvements on noisy training runs are mostly variance. | `ml_training_harness.py` runs `n >= 4` (default `8`) independent seeds, AST-checks zero-`eigh`/`svd`, enforces one-sided `p < 0.05` and wall-clock parity. |

## Existing Immutable Harnesses in This Repo
- Ascend Triton-Ascend: [`src/ascend_kernel_forge/harnesses/triton_swiglu_quant_harness.py`](../../src/ascend_kernel_forge/harnesses/triton_swiglu_quant_harness.py)
- Ascend C (`cmake` + `bisheng`): [`src/ascend_kernel_forge/harnesses/ascendc_gemm_pdl_harness.py`](../../src/ascend_kernel_forge/harnesses/ascendc_gemm_pdl_harness.py)
- MetaX C550 MXMACA Triton (ABBA): [`src/ascend_kernel_forge/harnesses/metax_triton_harness.py`](../../src/ascend_kernel_forge/harnesses/metax_triton_harness.py)
- NVIDIA CUDA / Triton (L2 flush + interleaved Events): [`src/ascend_kernel_forge/harnesses/nvidia_triton_harness.py`](../../src/ascend_kernel_forge/harnesses/nvidia_triton_harness.py)
- ML Training Multi-Seed (runs live on any CPU/GPU today): [`src/ascend_kernel_forge/harnesses/ml_training_harness.py`](../../src/ascend_kernel_forge/harnesses/ml_training_harness.py)
