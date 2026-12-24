#!/usr/bin/env python3
"""AscendKernelForge Warhead #2: SwiGLU + DownProj (Zero-Epoch Dual-Stream PDL vs Native-FFTS+ MIX vs aclnn)

Strict Anti-Cheat Verifier & Fair Showdown on Ascend 910B4 (CANN 9.2.1):
  - aclnnPair : F.linear(torch_npu.npu_swiglu(gate_up, dim=-1), w_down)
  - aclnnOut  : torch.matmul(torch_npu.npu_swiglu(gate_up, dim=-1), w_down.T, out=y_ref)
  - aclnnNZ   : F.linear(torch_npu.npu_swiglu(gate_up, dim=-1), w_down_nz)  [FRACTAL_NZ format=29]
  - aclnnLin  : F.linear(act, w_down)
  - OurAIC    : Pure AIC_ONLY DownProj
  - Serial    : OurAIV SwiGLU -> OurAIC DownProj (single stream)
  - PDL       : Zero-Epoch Dual-Stream PDL (AIV SwiGLU || AIC DownProj W prefetch)
  - MIX       : Single-Kernel MIX_AIC_1_2 (native SyncAll<true>() + CrossCoreSetFlag<0x2>)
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


SWIGLU_CHUNK = 2048


def build_library(task_root: pathlib.Path, soc_version: str) -> pathlib.Path:
    csrc_dir = task_root / "csrc"
    stage_dir = task_root / "build_swiglu"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    common_dst = stage_dir / "common_swiglu_pdl.h"
    shutil.copy2(csrc_dir / "common_swiglu_pdl.h", common_dst)

    cmake_txt = (csrc_dir / "CMakeLists.txt").read_text().replace("Ascend910B4", soc_version)
    (stage_dir / "CMakeLists.txt").write_text(cmake_txt)

    for cpp in ("aiv_swiglu.cpp", "aic_downproj.cpp", "mix_swiglu_downproj.cpp"):
        txt = (csrc_dir / cpp).read_text().replace('#include "common_swiglu_pdl.h"', f'#include "{common_dst}"')
        (stage_dir / cpp).write_text(txt)

    build_dir = stage_dir / "build"
    env = os.environ.copy()
    if "ASCEND_HOME_PATH" not in env:
        env["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann-9.2.1"

    print(f"=== 1. Building libswiglu_downproj_kernels.so for {soc_version} ===", flush=True)
    subprocess.run(
        ["cmake", "-S", str(stage_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={soc_version}"],
        check=True,
        env=env,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True, env=env)
    so_path = next(build_dir.rglob("libswiglu_downproj_kernels.so"))
    print(f"Built OK: {so_path}", flush=True)
    return so_path


def ref_swiglu_downproj(gate_up, w_down):
    k = gate_up.shape[-1] // 2
    g = gate_up[..., :k].float()
    u = gate_up[..., k:].float()
    act = (F.silu(g) * u).to(torch.float16)
    return F.linear(act, w_down)


def try_cast_nz(w):
    try:
        return torch_npu.npu_format_cast(w.contiguous(), 29)
    except Exception:
        return None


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


def fmt_opt(val, width=7):
    return f"{'N/A':>{width}}" if val is None else f"{val:{width}.2f}"


def main():
    parser = argparse.ArgumentParser(description="AscendKernelForge Warhead #2: SwiGLU + DownProj Benchmark")
    parser.add_argument("--soc", default="Ascend910B4")
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args()

    print(f"Environment: torch={torch.__version__}, torch_npu={torch_npu.__version__}, device={torch.npu.get_device_name(0)}", flush=True)
    task_root = pathlib.Path(__file__).resolve().parent.parent
    so_path = build_library(task_root, args.soc)

    lib = ctypes.CDLL(str(so_path))
    lib.launch_aiv_swiglu.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_aic_downproj.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.launch_mix_swiglu_downproj.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]

    s_main = torch.npu.Stream()
    s_aux = torch.npu.Stream()
    e_fork = torch.npu.Event()
    e_join = torch.npu.Event()

    def aiv_blocks(M, K):
        k_tiles = (K + SWIGLU_CHUNK - 1) // SWIGLU_CHUNK
        return min(40, M * k_tiles)

    def run_serial(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        with torch.npu.stream(s_main):
            lib.launch_aiv_swiglu(aiv_blocks(M, K), s_main.npu_stream, gu.data_ptr(), act.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 0, rec)
            lib.launch_aic_downproj(20, s_main.npu_stream, act.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, rec)

    def run_pdl(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        with torch.npu.stream(s_main):
            e_fork.record(s_main)
            lib.launch_aiv_swiglu(aiv_blocks(M, K), s_main.npu_stream, gu.data_ptr(), act.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 1, rec)
        with torch.npu.stream(s_aux):
            s_aux.wait_event(e_fork)
            lib.launch_aic_downproj(20, s_aux.npu_stream, act.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 1, rec)
            e_join.record(s_aux)
        with torch.npu.stream(s_main):
            s_main.wait_event(e_join)

    def run_mix(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, rec=0):
        with torch.npu.stream(s_main):
            lib.launch_mix_swiglu_downproj(20, s_main.npu_stream, gu.data_ptr(), w.data_ptr(), act.data_ptr(), y.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, rec)

    print("\n=== 2. Correctness + Edge Cases (N<320, K>4096) + 50x Mutated ACLGraph Replays ===", flush=True)
    test_shapes = [
        (1, 4096, 4096), (7, 4096, 4096), (16, 4096, 4096), (32, 4096, 4096), (64, 4096, 4096), (128, 4096, 4096),
        (16, 4096, 5120), (64, 4096, 5120), (128, 4096, 5120),
        (16, 4096, 8192), (64, 4096, 8192), (128, 4096, 8192),
        (16, 128, 4096),   # N < 320 edge case (12 idle AIC cores)
    ]
    nz_supported = False
    for M, N, K in test_shapes:
        gu = torch.randn(M, 2 * K, dtype=torch.float16, device="npu") * 0.5
        w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
        act = torch.empty(M, K, dtype=torch.float16, device="npu")
        y = torch.empty(M, N, dtype=torch.float16, device="npu")
        flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
        aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
        err = torch.zeros(16, dtype=torch.int32, device="npu")
        ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
        torch.npu.synchronize()

        y_ref = ref_swiglu_downproj(gu, w)
        if M == 64 and N == 4096 and K == 4096:
            w_nz_chk = try_cast_nz(w)
            if w_nz_chk is not None:
                try:
                    y_nz_chk = F.linear(torch_npu.npu_swiglu(gu, dim=-1), w_nz_chk)
                    torch.npu.synchronize()
                    if (y_ref.float() - y_nz_chk.float()).abs().max().item() < 2e-2:
                        nz_supported = True
                except Exception as ex:
                    print(f"  [Note] FRACTAL_NZ check failed: {ex}", flush=True)

        errs = {}
        for name, fn in [("Serial", run_serial), ("PDL", run_pdl), ("MIX", run_mix)]:
            flags.zero_(); aiv_done.zero_(); err.zero_(); torch.npu.synchronize()
            fn(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 0)
            torch.npu.synchronize()
            assert err[0].item() == 0, f"{name} TIMEOUT M={M} N={N} K={K} err={err[0].item()}"
            assert flags[::16].sum().item() == 0 and aiv_done[::16].sum().item() == 0, f"{name} stale flags!"
            d = (y_ref.float() - y.float()).abs().max().item()
            assert d < 2e-2, f"{name} MISMATCH M={M} N={N} K={K}: {d}"
            errs[name] = d

        extra = ""
        if M == 64 and N == 4096 and K == 4096:
            for name, fn in [("PDL", run_pdl), ("MIX", run_mix)]:
                flags.zero_(); aiv_done.zero_(); err.zero_(); torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.stream(s_main), torch.npu.graph(g, stream=s_main):
                    fn(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 0)
                torch.npu.synchronize()
                max_re = 0.0
                for rep in range(50):
                    gu.normal_(0.0, 0.5)
                    torch.npu.synchronize()
                    g.replay()
                    torch.npu.synchronize()
                    assert err[0].item() == 0, f"{name} replay {rep} timeout!"
                    assert flags[::16].sum().item() == 0 and aiv_done[::16].sum().item() == 0, f"{name} stale flags!"
                    if rep in (0, 24, 49):
                        max_re = max(max_re, (ref_swiglu_downproj(gu, w).float() - y.float()).abs().max().item())
                assert max_re < 2e-2, f"{name} replay mismatch: {max_re}"
            extra = " + 50x mutated ACLGraph replays (PDL & MIX) PASS!"
        print(f"  ({M:3d},{N:4d},{K}) PASS: Serial={errs['Serial']:.2e} PDL={errs['PDL']:.2e} MIX={errs['MIX']:.2e}{extra}", flush=True)
    print(f"  FRACTAL_NZ (format=29) F.linear baseline enabled: {nz_supported}", flush=True)

    print("\n=== 3. Cycle-Accurate Overlap Timeline (PDL vs MIX, 50 MHz) ===", flush=True)
    for M, N, K in [(16, 4096, 4096), (64, 4096, 4096), (64, 4096, 8192), (128, 4096, 8192)]:
        gu = torch.randn(M, 2 * K, dtype=torch.float16, device="npu") * 0.5
        w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
        act = torch.empty(M, K, dtype=torch.float16, device="npu")
        y = torch.empty(M, N, dtype=torch.float16, device="npu")
        flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
        aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
        err = torch.zeros(16, dtype=torch.int32, device="npu")
        ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
        for name, fn in [("PDL", run_pdl), ("MIX", run_mix)]:
            flags.zero_(); aiv_done.zero_(); ts.zero_(); torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.stream(s_main), torch.npu.graph(g, stream=s_main):
                fn(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 1)
            torch.npu.synchronize()
            g.replay()
            torch.npu.synchronize()
            v = [ts[i * 8].item() for i in range(6)]
            t0 = min(v[0], v[2])
            r = [(x_ - t0) / 50.0 for x_ in v]
            print(f"  ({M:3d},{N:4d},{K}) {name}: aiv=[{r[0]:5.2f}..{r[1]:5.2f}] | aic_start={r[2]:5.2f} pref_iss={r[3]:5.2f} sync_done={r[4]:5.2f} aic_done={r[5]:5.2f} us (handoff={r[4]-r[1]:+.2f} us)", flush=True)

    print("\n=== 4. Standalone AIV SwiGLU Micro-Benchmark (NPUGraph P50 us) ===", flush=True)
    print(f"  {'(M, K)':<12} | {'aclnnSwiGLU':>11} | {'OurAIV':>8} | {'Delta':>9}", flush=True)
    for K in (4096, 8192):
        for M in (1, 16, 32, 64, 128):
            gu = torch.randn(M, 2 * K, dtype=torch.float16, device="npu") * 0.5
            act = torch.empty(M, K, dtype=torch.float16, device="npu")
            flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
            aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
            err = torch.zeros(16, dtype=torch.int32, device="npu")
            ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
            torch.npu.synchronize()
            t_ref, _ = bench_graph(lambda: torch_npu.npu_swiglu(gu, dim=-1), s_main)
            t_aiv, _ = bench_graph(lambda: lib.launch_aiv_swiglu(aiv_blocks(M, K), s_main.npu_stream, gu.data_ptr(), act.data_ptr(), flags.data_ptr(), aiv_done.data_ptr(), err.data_ptr(), ts.data_ptr(), M, K, 0, 0), s_main)
            print(f"  ({M:3d},{K:4d})   | {t_ref:11.2f} | {t_aiv:8.2f} | {(t_ref - t_aiv)/t_ref*100:+7.1f}%", flush=True)

    hdr = (
        f"{'Shape (M,N,K)':<15} | {'aclnnPr':>7} | {'aclnnOut':>8} | {'aclnnNZ':>7} | "
        f"{'aclnnLn':>7} | {'OurAIC':>7} | {'Serial':>7} | {'PDL':>7} | {'MIX':>7} | "
        f"{'PDL/Ser':>7} | {'MIX/Ser':>7} | {'Best/Out':>13}"
    )

    print("\n=== 5. L2-HOT FAIR SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
    print(hdr, flush=True)
    for N, K in ((4096, 4096), (4096, 5120), (4096, 8192)):
        for M in (1, 8, 16, 32, 64, 128):
            gu = torch.randn(M, 2 * K, dtype=torch.float16, device="npu") * 0.5
            w = torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K))
            w_t = w.t()
            w_nz = try_cast_nz(w) if nz_supported else None
            act_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
            act = torch.empty(M, K, dtype=torch.float16, device="npu")
            y = torch.empty(M, N, dtype=torch.float16, device="npu")
            y_ref = torch.empty(M, N, dtype=torch.float16, device="npu")
            flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
            aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
            err = torch.zeros(16, dtype=torch.int32, device="npu")
            ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
            torch.npu.synchronize()

            t_pair, _ = bench_graph(lambda: F.linear(torch_npu.npu_swiglu(gu, dim=-1), w), s_main)
            t_out, _ = bench_graph(lambda: torch.matmul(torch_npu.npu_swiglu(gu, dim=-1), w_t, out=y_ref), s_main)
            t_nz = bench_graph(lambda: F.linear(torch_npu.npu_swiglu(gu, dim=-1), w_nz), s_main)[0] if w_nz is not None else None
            t_lin, _ = bench_graph(lambda: F.linear(act_pre, w), s_main)
            t_aic, _ = bench_graph(lambda: lib.launch_aic_downproj(20, s_main.npu_stream, act_pre.data_ptr(), w.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0), s_main)
            t_ser, _ = bench_graph(lambda: run_serial(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_pdl, _ = bench_graph(lambda: run_pdl(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)
            flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
            t_mix, _ = bench_graph(lambda: run_mix(gu, w, act, y, flags, aiv_done, err, ts, M, N, K, 0), s_main)

            best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
            print(
                f"({M:3d},{N:4d},{K}) | {t_pair:7.2f} | {t_out:8.2f} | {fmt_opt(t_nz, 7)} | "
                f"{t_lin:7.2f} | {t_aic:7.2f} | {t_ser:7.2f} | {t_pdl:7.2f} | {t_mix:7.2f} | "
                f"{(t_ser-t_pdl)/t_ser*100:+6.1f}% | {(t_ser-t_mix)/t_ser*100:+6.1f}% | {best_tag} {(t_out-best_val)/t_out*100:+6.1f}%",
                flush=True,
            )

    if not args.skip_cold:
        print("\n=== 6. L2-COLD (>320 MB Multi-Layer MLP Decode) FAIR SHOWDOWN under NPUGraph (P50 us) ===", flush=True)
        print(hdr, flush=True)
        for N, K in ((4096, 4096), (4096, 5120), (4096, 8192)):
            n_layers = max(6, int(320 * 1024 * 1024 // (N * K * 2)) + 1)
            ws = [torch.randn(N, K, dtype=torch.float16, device="npu") * (1.0 / math.sqrt(K)) for _ in range(n_layers)]
            ws_t = [wi.t() for wi in ws]
            ws_nz = [try_cast_nz(wi) for wi in ws] if nz_supported else None
            if ws_nz is not None and any(x is None for x in ws_nz):
                ws_nz = None
            for M in (1, 8, 16, 32, 64, 128):
                gu = torch.randn(M, 2 * K, dtype=torch.float16, device="npu") * 0.5
                act_pre = torch.randn(M, K, dtype=torch.float16, device="npu") * 0.5
                act = torch.empty(M, K, dtype=torch.float16, device="npu")
                y = torch.empty(M, N, dtype=torch.float16, device="npu")
                y_ref = torch.empty(M, N, dtype=torch.float16, device="npu")
                flags = torch.zeros(20 * 16, dtype=torch.int32, device="npu")
                aiv_done = torch.zeros(40 * 16, dtype=torch.int32, device="npu")
                err = torch.zeros(16, dtype=torch.int32, device="npu")
                ts = torch.zeros(16 * 8, dtype=torch.int64, device="npu")
                torch.npu.synchronize()

                def c_pair():
                    for wi in ws: F.linear(torch_npu.npu_swiglu(gu, dim=-1), wi)
                def c_out():
                    for wit in ws_t: torch.matmul(torch_npu.npu_swiglu(gu, dim=-1), wit, out=y_ref)
                def c_nz():
                    for wnz in ws_nz: F.linear(torch_npu.npu_swiglu(gu, dim=-1), wnz)
                def c_lin():
                    for wi in ws: F.linear(act_pre, wi)
                def c_aic():
                    for wi in ws: lib.launch_aic_downproj(20, s_main.npu_stream, act_pre.data_ptr(), wi.data_ptr(), y.data_ptr(), flags.data_ptr(), err.data_ptr(), ts.data_ptr(), M, N, K, 0, 0)
                def c_ser():
                    for wi in ws: run_serial(gu, wi, act, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_pdl():
                    for wi in ws: run_pdl(gu, wi, act, y, flags, aiv_done, err, ts, M, N, K, 0)
                def c_mix():
                    for wi in ws: run_mix(gu, wi, act, y, flags, aiv_done, err, ts, M, N, K, 0)

                t_pair, _ = bench_graph(c_pair, s_main, inner_iters=2, warmup=3, trials=20)
                t_out, _ = bench_graph(c_out, s_main, inner_iters=2, warmup=3, trials=20)
                t_nz = bench_graph(c_nz, s_main, inner_iters=2, warmup=3, trials=20)[0] if ws_nz is not None else None
                t_lin, _ = bench_graph(c_lin, s_main, inner_iters=2, warmup=3, trials=20)
                t_aic, _ = bench_graph(c_aic, s_main, inner_iters=2, warmup=3, trials=20)
                t_ser, _ = bench_graph(c_ser, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_pdl, _ = bench_graph(c_pdl, s_main, inner_iters=2, warmup=3, trials=20)
                flags.zero_(); aiv_done.zero_(); torch.npu.synchronize()
                t_mix, _ = bench_graph(c_mix, s_main, inner_iters=2, warmup=3, trials=20)

                t_pair /= n_layers; t_out /= n_layers
                if t_nz is not None: t_nz /= n_layers
                t_lin /= n_layers; t_aic /= n_layers
                t_ser /= n_layers; t_pdl /= n_layers; t_mix /= n_layers

                best_val, best_tag = min((t_ser, "Ser"), (t_pdl, "PDL"), (t_mix, "MIX"))
                print(
                    f"({M:3d},{N:4d},{K}) | {t_pair:7.2f} | {t_out:8.2f} | {fmt_opt(t_nz, 7)} | "
                    f"{t_lin:7.2f} | {t_aic:7.2f} | {t_ser:7.2f} | {t_pdl:7.2f} | {t_mix:7.2f} | "
                    f"{(t_ser-t_pdl)/t_ser*100:+6.1f}% | {(t_ser-t_mix)/t_ser*100:+6.1f}% | {best_tag} {(t_out-best_val)/t_out*100:+6.1f}%",
                    flush=True,
                )
            del ws, ws_t, ws_nz
            torch.npu.empty_cache()

    print("\nSWIGLU_DOWNPROJ_COMPLETE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
