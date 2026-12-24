# Role 04: Silicon Judge

## Mission
Eliminate guesswork. The Silicon Judge pairs a **Fail-Closed Subprocess Sandbox Referee** (`src/ascend_kernel_forge/sandbox.py` + `docs/THREAT_MODEL.md`: `python -I`, `start_new_session=True`, scrubbed env, `os.killpg` SIGKILL cleanup, zero-pickle binary IPC, parent-only `--result-json` + HMAC-SHA256) with **framework-owned evaluation harnesses** (`src/ascend_kernel_forge/harnesses/*.py`) that return:
- `PASS` / `FAIL`
- Structured JSON (`harness_contract: "akf_immutable_harness_v1"`) with measured latencies and accuracy errors
- Raw compiler (`bisheng` / `triton` / `ptxas`) and runtime stderr/stdout tail for the next Solver iteration.

## The 5 Non-Negotiable Judge Contracts

| Check | Why It Exists | How Our Harnesses Enforce It |
|---|---|---|
| **1. Cold Cache** | Cache-hot timing inflates memory-bound kernels 2×–5× and hides HBM regressions. | **Ascend 910B4**: `>320 MB` distinct input ring (`> 192 MB` L2); **MetaX C550**: `32–64 MB` flush (`4–8× 8 MB` L2); **NVIDIA**: `160 MB` flush (`>= 3.2× H100 50 MB` L2); **AMD MI300X**: best-effort `384 MB` flush (`> 256 MB` L3). |
| **2. Interleaved ABBA Timing** | Running all baseline iterations before all candidate iterations is biased by TDP thermal clock throttling. | Strict `A -> B -> B -> A` interleaving using hardware timers (`NPUGraph` P50 / `torch.npu.Event` / `torch.cuda.Event`). |
| **3. 50× Mutated Reused-Address Replays + Input Immutability** | Catches output memoization by pointer address and in-place input sabotage (`x.zero_()`). | Clone and `torch.equal`-verify all inputs; overwrite inputs in-place at the **same device address** 50× and verify against a fresh FP32 reference. |
| **4. Boundary Edge Suite** | Production inputs hit zero rows, `D=256`, `K=12288`, `N < 320`, and non-zero negative `kv_indices`. | Explicit pre-benchmark edge gate; any NaN/Inf, accuracy failure, or input mutation aborts with exit code 1 and writes failure JSON. |
| **5. Statistical Significance (ML Training)** | Single-seed training improvements are mostly seed variance. | `ml_training_harness.py` runs `n >= 4` (default `8`) independent seeds, checks AST zero-`eigh`/`svd`/`pinv`, enforces exact Student-t one-sided `p < 0.05` and wall-clock parity. |

## Harnesses in This Repository
- Ascend Triton-Ascend: [`src/ascend_kernel_forge/harnesses/triton_swiglu_quant_harness.py`](../../src/ascend_kernel_forge/harnesses/triton_swiglu_quant_harness.py)
- Ascend C (`cmake` + `bisheng`): [`src/ascend_kernel_forge/harnesses/ascendc_gemm_pdl_harness.py`](../../src/ascend_kernel_forge/harnesses/ascendc_gemm_pdl_harness.py)
- MetaX C550 MXMACA Triton (ABBA): [`src/ascend_kernel_forge/harnesses/metax_triton_harness.py`](../../src/ascend_kernel_forge/harnesses/metax_triton_harness.py)
- AMD ROCm MI300X Triton (experimental, pending live silicon): [`src/ascend_kernel_forge/harnesses/amd_rocm_triton_harness.py`](../../src/ascend_kernel_forge/harnesses/amd_rocm_triton_harness.py)
- NVIDIA CUDA / Triton (160 MB flush + ABBA Events): [`src/ascend_kernel_forge/harnesses/nvidia_triton_harness.py`](../../src/ascend_kernel_forge/harnesses/nvidia_triton_harness.py)
- ML Training Multi-Seed (runs live on any CPU/GPU): [`src/ascend_kernel_forge/harnesses/ml_training_harness.py`](../../src/ascend_kernel_forge/harnesses/ml_training_harness.py)
