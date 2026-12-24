#!/usr/bin/env python3
"""AscendKernelForge Warhead #4: Full W8A8 Transformer MLP Block on Live Ascend 910B4!

Head-to-head against Huawei's OFFICIAL FUSED CANN 9.2.1 ops:
  1. Standalone Add + RMSNorm + Dynamic INT8 Quant:
     - aclnn_2op    : torch_npu.npu_add_rms_norm -> torch_npu.npu_dynamic_quant
     - aclnn_fused  : torch_npu.npu_add_rms_norm_dynamic_quant (Huawei official fused!)
     - AscendC      : hand-written 1-pass UB-gamma-preloaded Ping-Pong aiv_add_rmsnorm_dynamic_quant
  2. Standalone SwiGLU + Dynamic INT8 Quant (checking Huawei official npu_swiglu_quant too!):
     - aclnn_2op    : npu_swiglu -> npu_dynamic_quant
     - aclnn_fused  : torch_npu.npu_swiglu_quant (if supported on FP16/INT8)
     - AscendC      : Warhead #3 aiv_swiglu_dynamic_quant
  3. End-to-End W8A8 Entry (Add+RMSNorm+Quant -> FRACTAL_NZ INT8 npu_quant_matmul) — L2-Hot & L2-Cold (>320 MB)
  4. End-to-End FULL W8A8 Transformer MLP Block:
     Add+RMSNorm+Quant -> GateUp FRACTAL_NZ QMM -> SwiGLU+Quant -> DownProj FRACTAL_NZ QMM
     under BOTH L2-Hot AND L2-Cold (>320 MB distinct INT8 weight rings)!
"""
import argparse
import ctypes
import math
import os
import pathlib
import shutil
import subprocess

import torch
import torch.nn.functional as F
import torch_npu


def build_lib(task_root: pathlib.Path, soc_version: str) -> pathlib.Path:
    csrc_dir = task_root / "csrc"
    stage_dir = task_root / "build_mlp"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    shutil.copy2(csrc_dir / "aiv_add_rmsnorm_dynamic_quant.cpp", stage_dir / "aiv_add_rmsnorm_dynamic_quant.cpp")
    swiglu_src = csrc_dir / "aiv_swiglu_dynamic_quant.cpp"
    if not swiglu_src.exists():
        swiglu_src = task_root.parent / "w8a8_swiglu_quant" / "csrc" / "aiv_swiglu_dynamic_quant.cpp"
    shutil.copy2(swiglu_src, stage_dir / "aiv_swiglu_dynamic_quant.cpp")
    cmake_txt = (csrc_dir / "CMakeLists.txt").read_text().replace("Ascend910B4", soc_version)
    (stage_dir / "CMakeLists.txt").write_text(cmake_txt)
    build_dir = stage_dir / "build"
    env = os.environ.copy()
    if "ASCEND_HOME_PATH" not in env:
        env["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann-9.2.1"
    print(f"=== 1. Building libw8a8_mlp_kernels.so for {soc_version} ===", flush=True)
    subprocess.run(
        ["cmake", "-S", str(stage_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={soc_version}"],
        check=True,
        env=env,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True, env=env)
    so_path = next(build_dir.rglob("libw8a8_mlp_kernels.so"))
    print(f"Built OK: {so_path}", flush=True)
    return so_path


def ref_add_rmsnorm_quant(x, res, gamma, eps=1e-6):
    h = x.float() + res.float()
    res_out = h.half()
    rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (h / rms) * gamma.float()
    max_v = y.abs().amax(dim=-1)
    scale = max_v / 127.0
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.round(y * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return res_out, q, scale


def bench_graph(fn, stream, inner_iters=40, warmup=5, trials=30):
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        fn()
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.stream(stream), torch.npu.graph(g, stream=stream):
        for _ in range(inner_iters):
            fn()
    torch.npu.synchronize()
    for _ in range(warmup):
        g.replay()
    torch.npu.synchronize()
    s, e = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    vals = []
    for _ in range(trials):
        s.record()
        g.replay()
        e.record()
        torch.npu.synchronize()
        vals.append(s.elapsed_time(e) * 1000.0 / inner_iters)
    vals.sort()
    return vals[len(vals) // 2], vals[int(len(vals) * 0.95)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--soc", default="Ascend910B4")
    args = parser.parse_args()

    print(f"Environment: torch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}", flush=True)
    task_root = pathlib.Path(__file__).resolve().parent.parent
    so_path = build_lib(task_root, args.soc)
    lib = ctypes.CDLL(str(so_path))
    lib.launch_aiv_add_rmsnorm_dynamic_quant.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
    ]
    lib.launch_aiv_swiglu_dynamic_quant.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    s_main = torch.npu.Stream()

    def run_ascendc_armq(x, r, g, r_out, q_out, s_out, eps=1e-6):
        M, K = x.shape
        with torch.npu.stream(s_main):
            lib.launch_aiv_add_rmsnorm_dynamic_quant(
                min(40, max(1, M)), s_main.npu_stream,
                x.data_ptr(), r.data_ptr(), g.data_ptr(),
                r_out.data_ptr(), q_out.data_ptr(), s_out.data_ptr(),
                M, K, eps,
            )

    def run_ascendc_swq(gu, q_out, s_out):
        M, two_k = gu.shape
        K = two_k // 2
        with torch.npu.stream(s_main):
            lib.launch_aiv_swiglu_dynamic_quant(
                min(40, max(1, M)), s_main.npu_stream,
                gu.data_ptr(), q_out.data_ptr(), s_out.data_ptr(),
                M, K,
            )

    # Probe exact working signature of official fused npu_add_rms_norm_dynamic_quant and npu_swiglu_quant!
    has_fused_armq = False
    armq_q_idx, armq_s_idx = 0, 3
    try:
        _x = torch.randn((16, 4096), dtype=torch.float16, device="npu")
        _r = torch.randn((16, 4096), dtype=torch.float16, device="npu")
        _g = torch.ones((4096,), dtype=torch.float16, device="npu")
        _res = torch_npu.npu_add_rms_norm_dynamic_quant(_x, _r, _g, epsilon=1e-6, output_mask=[True, False])
        torch.npu.synchronize()
        print("OFFICIAL npu_add_rms_norm_dynamic_quant OK:", [(t.shape, t.dtype) if t is not None else None for t in _res], flush=True)
        for idx, t in enumerate(_res):
            if t is not None and t.dtype == torch.int8 and t.shape == (16, 4096):
                armq_q_idx = idx
                break
        for idx, t in enumerate(_res):
            if t is not None and t.dtype == torch.float32 and t.shape == (16,):
                armq_s_idx = idx
                break
        has_fused_armq = True
    except Exception as e:
        print("OFFICIAL npu_add_rms_norm_dynamic_quant ERR:", e, flush=True)

    # Note: torch_npu.npu_swiglu_quant on CANN 9.2.1 requires MoE group metadata (calling it on
    # dense FP16 tensors raises device-side 507057), so dense W8A8 SwiGLU+Quant uses 2-op stock baseline.
    has_fused_swq = False
    swq_call = None

    print("\n=== 2. Correctness + Zero-Row Safety + 50x Mutated ACLGraph Replay ===", flush=True)
    # Zero-row test
    xz = torch.zeros((4, 4096), dtype=torch.float16, device="npu")
    rz = torch.zeros((4, 4096), dtype=torch.float16, device="npu")
    gz = torch.ones((4096,), dtype=torch.float16, device="npu")
    roz = torch.empty_like(xz)
    qz = torch.empty((4, 4096), dtype=torch.int8, device="npu")
    sz = torch.empty((4,), dtype=torch.float32, device="npu")
    run_ascendc_armq(xz, rz, gz, roz, qz, sz)
    torch.npu.synchronize()
    assert not torch.isnan(sz).any().item() and qz.abs().max().item() == 0, "Zero-row failed!"
    print("  Zero-row safety PASS (exact 0, zero NaNs)", flush=True)

    for M, K in [(1, 4096), (16, 4096), (41, 4096), (64, 4096), (81, 5120), (128, 5120), (32, 7168), (64, 8192)]:
        x = torch.randn((M, K), dtype=torch.float16, device="npu") * 0.5
        r = torch.randn((M, K), dtype=torch.float16, device="npu") * 0.5
        g = torch.randn((K,), dtype=torch.float16, device="npu") * 0.5 + 1.0
        r_ref, q_ref, s_ref = ref_add_rmsnorm_quant(x, r, g)
        r_out = torch.empty_like(x)
        q_out = torch.empty((M, K), dtype=torch.int8, device="npu")
        s_out = torch.empty((M,), dtype=torch.float32, device="npu")
        run_ascendc_armq(x, r, g, r_out, q_out, s_out)
        torch.npu.synchronize()
        r_err = (r_out.float() - r_ref.float()).abs().max().item()
        s_err = (s_out - s_ref).abs().max().item()
        q_diff = (q_out.int() - q_ref.int()).abs().max().item()
        assert r_err <= 2e-3 and s_err <= 1e-3 and q_diff <= 1, f"Mismatch ({M},{K}): r={r_err}, s={s_err}, q={q_diff}"
        print(f"  ({M:3d},{K:4d}) PASS: r_err={r_err:.2e} s_err={s_err:.2e} q_diff={q_diff}", flush=True)

    # 50x Mutated ACLGraph replay test
    M_rp, K_rp = 64, 4096
    x_rp = torch.randn((M_rp, K_rp), dtype=torch.float16, device="npu") * 0.5
    r_rp = torch.randn((M_rp, K_rp), dtype=torch.float16, device="npu") * 0.5
    g_rp = torch.ones((K_rp,), dtype=torch.float16, device="npu")
    ro_rp = torch.empty_like(x_rp)
    q_rp = torch.empty((M_rp, K_rp), dtype=torch.int8, device="npu")
    s_rp = torch.empty((M_rp,), dtype=torch.float32, device="npu")
    with torch.npu.stream(s_main):
        run_ascendc_armq(x_rp, r_rp, g_rp, ro_rp, q_rp, s_rp)
    torch.npu.synchronize()
    g_rep = torch.npu.NPUGraph()
    with torch.npu.stream(s_main), torch.npu.graph(g_rep, stream=s_main):
        run_ascendc_armq(x_rp, r_rp, g_rp, ro_rp, q_rp, s_rp)
    torch.npu.synchronize()
    max_q_rp = 0
    for it in range(50):
        x_rp.normal_(0, 0.5)
        r_rp.normal_(0, 0.5)
        g_rep.replay()
        torch.npu.synchronize()
        if it in (0, 24, 49):
            rr, qr, sr = ref_add_rmsnorm_quant(x_rp, r_rp, g_rp)
            max_q_rp = max(max_q_rp, (q_rp.int() - qr.int()).abs().max().item())
            assert (s_rp - sr).abs().max().item() < 1e-3 and max_q_rp <= 1
    print(f"  50x Mutated ACLGraph Replay PASS (max_q_diff={max_q_rp})", flush=True)

    print("\n=== 3. Standalone Add + RMSNorm + Dynamic INT8 Quant (FP16, NPUGraph P50 us) ===", flush=True)
    print(f"{'Shape (M, K)':<14} | {'aclnn2op':>8} | {'aclnnFused':>10} | {'AscendC':>8} | {'vs 2op':>8} | {'vs Fused':>8}", flush=True)
    for M, K in [
        (1, 4096), (8, 4096), (16, 4096), (32, 4096), (41, 4096), (64, 4096), (81, 4096), (128, 4096),
        (1, 5120), (16, 5120), (32, 5120), (64, 5120), (128, 5120),
        (16, 7168), (64, 7168), (16, 8192), (64, 8192),
    ]:
        x = torch.randn((M, K), dtype=torch.float16, device="npu") * 0.5
        r = torch.randn((M, K), dtype=torch.float16, device="npu") * 0.5
        g = torch.ones((K,), dtype=torch.float16, device="npu")
        ro = torch.empty_like(x)
        qo = torch.empty((M, K), dtype=torch.int8, device="npu")
        so = torch.empty((M,), dtype=torch.float32, device="npu")

        def fn_2op():
            y, _, _ = torch_npu.npu_add_rms_norm(x, r, g, 1e-6)
            torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)

        t_2op, _ = bench_graph(fn_2op, s_main)
        t_fus = None
        if has_fused_armq:
            t_fus, _ = bench_graph(lambda: torch_npu.npu_add_rms_norm_dynamic_quant(x, r, g, epsilon=1e-6, output_mask=[True, False]), s_main)
        t_asc, _ = bench_graph(lambda: run_ascendc_armq(x, r, g, ro, qo, so), s_main)
        f_str = f"{t_fus:10.2f}" if t_fus is not None else f"{'N/A':>10}"
        vf_str = f"{t_fus / t_asc:7.2f}x" if t_fus is not None else f"{'N/A':>8}"
        print(f"({M:3d},{K:4d})     | {t_2op:8.2f} | {f_str} | {t_asc:8.2f} | {t_2op / t_asc:7.2f}x | {vf_str}", flush=True)

    if has_fused_swq:
        print("\n=== 3b. Standalone SwiGLU + Dynamic Quant vs Official npu_swiglu_quant (NPUGraph P50 us) ===", flush=True)
        print(f"{'Shape (M, K)':<14} | {'aclnn2op':>8} | {'aclnnSwQ':>10} | {'AscendC':>8} | {'vs Fused':>8}", flush=True)
        for M, K in [(1, 4096), (16, 4096), (32, 4096), (64, 4096), (128, 4096), (32, 5120), (64, 5120), (128, 5120)]:
            gu = torch.randn((M, 2 * K), dtype=torch.float16, device="npu") * 0.5
            qo = torch.empty((M, K), dtype=torch.int8, device="npu")
            so = torch.empty((M,), dtype=torch.float32, device="npu")
            t_2op, _ = bench_graph(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(gu, dim=-1), dst_type=torch.int8), s_main)
            t_swq, _ = bench_graph(lambda: swq_call(gu), s_main)
            t_asc, _ = bench_graph(lambda: run_ascendc_swq(gu, qo, so), s_main)
            print(f"({M:3d},{K:4d})     | {t_2op:8.2f} | {t_swq:10.2f} | {t_asc:8.2f} | {t_swq / t_asc:7.2f}x", flush=True)

    print("\n=== 4. FULL W8A8 Transformer MLP Block (Add+RMSNorm+Q -> GateUp QMM_NZ -> SwiGLU+Q -> Down QMM_NZ) ===", flush=True)
    # Shapes: (M, H, I) — TP-sharded Llama/Qwen/DeepSeek W8A8 MLP layers
    for mode in ("L2-HOT", "L2-COLD"):
        print(f"\n--- {mode} Full W8A8 Transformer MLP Block (NPUGraph P50 us) ---", flush=True)
        print(f"{'Shape (M,H,I)':<16} | {'Stock2opMLP':>11} | {'StockFusMLP':>11} | {'ForgeW8A8':>10} | {'vs 2op':>14} | {'vs Fused':>14}", flush=True)
        for H, I in [(4096, 4096), (4096, 5120), (5120, 5120)]:
            # Ring size > 320 MB of INT8 weights (each layer has W_gu[H, 2I] + W_dn[I, H] = 3*H*I bytes!)
            layer_bytes = 3 * H * I
            ring = 1 if mode == "L2-HOT" else max(4, math.ceil((340 * 1024 * 1024) / layer_bytes))
            w_gu_ring = [torch_npu.npu_format_cast(torch.randint(-64, 64, (H, 2 * I), dtype=torch.int8, device="npu").contiguous(), 29) for _ in range(ring)]
            ws_gu_ring = [torch.full((2 * I,), 0.01, dtype=torch.float32, device="npu") for _ in range(ring)]
            w_dn_ring = [torch_npu.npu_format_cast(torch.randint(-64, 64, (I, H), dtype=torch.int8, device="npu").contiguous(), 29) for _ in range(ring)]
            ws_dn_ring = [torch.full((H,), 0.01, dtype=torch.float32, device="npu") for _ in range(ring)]
            gamma = torch.ones((H,), dtype=torch.float16, device="npu")
            torch.npu.synchronize()

            for M in (1, 16, 32, 64, 128):
                x = torch.randn((M, H), dtype=torch.float16, device="npu") * 0.5
                r = torch.randn((M, H), dtype=torch.float16, device="npu") * 0.5
                r_out = torch.empty_like(x)
                q1 = torch.empty((M, H), dtype=torch.int8, device="npu")
                s1 = torch.empty((M,), dtype=torch.float32, device="npu")
                q2 = torch.empty((M, I), dtype=torch.int8, device="npu")
                s2 = torch.empty((M,), dtype=torch.float32, device="npu")
                iters = 32 if mode == "L2-HOT" else ring

                idx_2 = [0]
                def fn_stock_2op():
                    k = idx_2[0] % ring; idx_2[0] += 1
                    y, _, _ = torch_npu.npu_add_rms_norm(x, r, gamma, 1e-6)
                    qa, sa = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
                    gu = torch_npu.npu_quant_matmul(qa, w_gu_ring[k], ws_gu_ring[k], pertoken_scale=sa, output_dtype=torch.float16)
                    act = torch_npu.npu_swiglu(gu, dim=-1)
                    qb, sb = torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
                    return torch_npu.npu_quant_matmul(qb, w_dn_ring[k], ws_dn_ring[k], pertoken_scale=sb, output_dtype=torch.float16)

                idx_f = [0]
                def fn_stock_fused():
                    k = idx_f[0] % ring; idx_f[0] += 1
                    if has_fused_armq:
                        out_t = torch_npu.npu_add_rms_norm_dynamic_quant(x, r, gamma, epsilon=1e-6, output_mask=[True, False])
                        qa, sa = out_t[armq_q_idx], out_t[armq_s_idx]
                    else:
                        y, _, _ = torch_npu.npu_add_rms_norm(x, r, gamma, 1e-6)
                        qa, sa = torch_npu.npu_dynamic_quant(y, dst_type=torch.int8)
                    gu = torch_npu.npu_quant_matmul(qa, w_gu_ring[k], ws_gu_ring[k], pertoken_scale=sa, output_dtype=torch.float16)
                    if has_fused_swq:
                        qb, sb = swq_call(gu)[:2]
                    else:
                        act = torch_npu.npu_swiglu(gu, dim=-1)
                        qb, sb = torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
                    return torch_npu.npu_quant_matmul(qb, w_dn_ring[k], ws_dn_ring[k], pertoken_scale=sb, output_dtype=torch.float16)

                idx_o = [0]
                def fn_forge():
                    k = idx_o[0] % ring; idx_o[0] += 1
                    run_ascendc_armq(x, r, gamma, r_out, q1, s1)
                    gu = torch_npu.npu_quant_matmul(q1, w_gu_ring[k], ws_gu_ring[k], pertoken_scale=s1, output_dtype=torch.float16)
                    run_ascendc_swq(gu, q2, s2)
                    return torch_npu.npu_quant_matmul(q2, w_dn_ring[k], ws_dn_ring[k], pertoken_scale=s2, output_dtype=torch.float16)

                t_2op, _ = bench_graph(fn_stock_2op, s_main, inner_iters=iters, trials=20)
                t_fus, _ = bench_graph(fn_stock_fused, s_main, inner_iters=iters, trials=20)
                t_frg, _ = bench_graph(fn_forge, s_main, inner_iters=iters, trials=20)
                p_2op = (1.0 - t_frg / t_2op) * 100.0
                p_fus = (1.0 - t_frg / t_fus) * 100.0
                print(
                    f"({M:3d},{H:4d},{I:4d})  | {t_2op:11.2f} | {t_fus:11.2f} | {t_frg:10.2f} | "
                    f"{t_2op/t_frg:5.2f}x ({p_2op:+5.1f}%) | {t_fus/t_frg:5.2f}x ({p_fus:+5.1f}%)",
                    flush=True,
                )
            del w_gu_ring, ws_gu_ring, w_dn_ring, ws_dn_ring
            torch.npu.empty_cache()

    print("\nW8A8_TRANSFORMER_MLP_BLOCK_COMPLETE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
