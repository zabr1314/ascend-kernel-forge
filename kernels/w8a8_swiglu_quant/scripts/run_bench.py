#!/usr/bin/env python3
"""AscendKernelForge Warhead #3 + vllm-ascend PR #4 Live Ascend 910B4 Benchmark:

Benchmarks ALL FOUR W8A8 SwiGLU + Dynamic Per-Token INT8 Quantization paths side-by-side under NPUGraph (P50 us):
  1. aclnn_2op     : torch_npu.npu_swiglu(gu) -> torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
  2. Triton_Stock  : upstream vllm-ascend swiglu_quant.py (baseline before PR #4)
  3. Triton_Opt    : optimized swiglu_quant.py (PR #4 candidate: zero-row NaN fix, exact core balance,
                     direct x1/x2 load, vmul inv_scale, no extract_slice loop, UB-safe large-K tiling!)
  4. AscendC_W8A8  : hand-written 1-pass Ping-Pong Ascend C aiv_swiglu_dynamic_quant_kernel

AND End-to-End W8A8 MLP DownProj (chaining into production FRACTAL_NZ INT8 torch_npu.npu_quant_matmul)
under BOTH L2-HOT and L2-COLD (>320 MB distinct INT8 weight ring)!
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
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
    try:
        import triton.language.extra.cann.extension as _cann_ext
        extract_slice = getattr(_cann_ext, "extract_slice", getattr(tl, "extract_slice", None))
    except Exception:
        extract_slice = getattr(tl, "extract_slice", None)
except ImportError:
    HAS_TRITON = False
    triton = None
    tl = None
    extract_slice = None


def build_ascendc_lib(task_root: pathlib.Path, soc_version: str) -> pathlib.Path:
    csrc_dir = task_root / "csrc"
    stage_dir = task_root / "build_w8a8"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    shutil.copy2(csrc_dir / "aiv_swiglu_dynamic_quant.cpp", stage_dir / "aiv_swiglu_dynamic_quant.cpp")
    cmake_txt = (csrc_dir / "CMakeLists.txt").read_text().replace("Ascend910B4", soc_version)
    (stage_dir / "CMakeLists.txt").write_text(cmake_txt)
    build_dir = stage_dir / "build"
    env = os.environ.copy()
    if "ASCEND_HOME_PATH" not in env:
        env["ASCEND_HOME_PATH"] = "/usr/local/Ascend/cann-9.2.1"
    print(f"=== 1. Building libw8a8_swiglu_quant_kernels.so for {soc_version} ===", flush=True)
    subprocess.run(
        ["cmake", "-S", str(stage_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={soc_version}"],
        check=True,
        env=env,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "-j4"], check=True, env=env)
    so_path = next(build_dir.rglob("libw8a8_swiglu_quant_kernels.so"))
    print(f"Built OK: {so_path}", flush=True)
    return so_path


if HAS_TRITON:
    # --- Stock vllm-ascend swiglu_quant.py (verbatim baseline) ---
    @triton.jit
    def _stock_swiglu_quant_kernel(
        x_ptr,
        group_list_ptr,
        out_ptr,
        scale_ptr,
        TOTAL_COLS: tl.constexpr,
        HALF_COLS: tl.constexpr,
        COL_BLOCK_SIZE: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_EXPERTS_ALGIN: tl.constexpr,
        GROUP_LIST_TYPE: tl.constexpr,
        NUM_CORES: tl.constexpr,
        DTYPE_MAX: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        if GROUP_LIST_TYPE == 0:
            total_rows = tl.load(group_list_ptr + NUM_EXPERTS - 1).to(tl.int32)
        else:
            gl_offsets = tl.arange(0, NUM_EXPERTS_ALGIN)
            gl_mask = gl_offsets < NUM_EXPERTS
            group_list = tl.load(group_list_ptr + gl_offsets, gl_mask, other=0).to(tl.int32)
            total_rows = tl.sum(group_list)

        block_size = (total_rows - 1) // NUM_CORES + 1
        pid = tl.program_id(0)
        row_begin = pid * block_size
        if row_begin >= total_rows:
            return
        row_end = tl.minimum((pid + 1) * block_size, total_rows)

        for row_idx in range(row_begin, row_end):
            x_offsets = row_idx * TOTAL_COLS + tl.arange(0, TOTAL_COLS)
            cur_x = tl.load(x_ptr + x_offsets)
            x1 = extract_slice(cur_x, offsets=(0,), sizes=(HALF_COLS,), strides=(1,))
            x2 = extract_slice(cur_x, offsets=(HALF_COLS,), sizes=(HALF_COLS,), strides=(1,))
            out = x1 * tl.sigmoid(x1.to(tl.float32)) * x2

            if SCALE:
                scale = tl.max(tl.abs(out)).to(tl.float32) / DTYPE_MAX
                tl.store(scale_ptr + row_idx, scale.to(scale_ptr.dtype.element_ty))
                for col_blk_idx in range(0, HALF_COLS, COL_BLOCK_SIZE):
                    tmp_out = extract_slice(out, offsets=(col_blk_idx,), sizes=(COL_BLOCK_SIZE,), strides=(1,))
                    tmp_out = (tmp_out.to(tl.float32) / scale).to(x_ptr.dtype.element_ty)
                    tmp_out = tmp_out.cast(tl.int8, overflow_mode="saturate")

                    o_offsets = row_idx * HALF_COLS + col_blk_idx + tl.arange(0, COL_BLOCK_SIZE)
                    mask = (col_blk_idx + tl.arange(0, COL_BLOCK_SIZE)) < HALF_COLS
                    tl.store(out_ptr + o_offsets, tmp_out.to(out_ptr.dtype.element_ty), mask=mask)
            else:
                o_offsets = row_idx * HALF_COLS + tl.arange(0, HALF_COLS)
                tl.store(out_ptr + o_offsets, out.to(out_ptr.dtype.element_ty))


    # --- Optimized vllm-ascend PR #4 candidate ---
    @triton.jit
    def _opt_swiglu_quant_1pass_kernel(
        x_ptr,
        group_list_ptr,
        out_ptr,
        scale_ptr,
        TOTAL_COLS: tl.constexpr,
        HALF_COLS: tl.constexpr,
        COL_PADDED: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_EXPERTS_ALIGN: tl.constexpr,
        GROUP_LIST_TYPE: tl.constexpr,
        NUM_CORES: tl.constexpr,
        DTYPE_MAX: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        if GROUP_LIST_TYPE == 0:
            total_rows = tl.load(group_list_ptr + NUM_EXPERTS - 1).to(tl.int32)
        else:
            gl_offsets = tl.arange(0, NUM_EXPERTS_ALIGN)
            gl_mask = gl_offsets < NUM_EXPERTS
            group_list = tl.load(group_list_ptr + gl_offsets, gl_mask, other=0).to(tl.int32)
            total_rows = tl.sum(group_list)

        if total_rows <= 0:
            return

        pid = tl.program_id(0)
        base_rows = total_rows // NUM_CORES
        rem_rows = total_rows % NUM_CORES
        row_begin = pid * base_rows + tl.minimum(pid, rem_rows)
        row_count = base_rows + tl.where(pid < rem_rows, 1, 0)
        if row_count == 0:
            return
        row_end = row_begin + row_count

        col_off = tl.arange(0, COL_PADDED)
        col_mask = col_off < HALF_COLS

        for row_idx in range(row_begin, row_end):
            row_base = row_idx.to(tl.int64) * TOTAL_COLS
            x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
            out = x1 * tl.sigmoid(x1) * x2

            o_offsets = row_idx.to(tl.int64) * HALF_COLS + col_off
            if SCALE:
                row_max = tl.max(tl.abs(out), axis=0)
                scale = row_max / DTYPE_MAX
                inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
                tl.store(scale_ptr + row_idx, scale.to(scale_ptr.dtype.element_ty))
                q_out = (out * inv_scale).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
                tl.store(out_ptr + o_offsets, q_out, mask=col_mask)
            else:
                tl.store(out_ptr + o_offsets, out.to(out_ptr.dtype.element_ty), mask=col_mask)


    @triton.jit
    def _opt_swiglu_quant_2pass_kernel(
        x_ptr,
        group_list_ptr,
        out_ptr,
        scale_ptr,
        TOTAL_COLS: tl.constexpr,
        HALF_COLS: tl.constexpr,
        COL_BLOCK_SIZE: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_EXPERTS_ALIGN: tl.constexpr,
        GROUP_LIST_TYPE: tl.constexpr,
        NUM_CORES: tl.constexpr,
        DTYPE_MAX: tl.constexpr,
        SCALE: tl.constexpr,
    ):
        if GROUP_LIST_TYPE == 0:
            total_rows = tl.load(group_list_ptr + NUM_EXPERTS - 1).to(tl.int32)
        else:
            gl_offsets = tl.arange(0, NUM_EXPERTS_ALIGN)
            gl_mask = gl_offsets < NUM_EXPERTS
            group_list = tl.load(group_list_ptr + gl_offsets, gl_mask, other=0).to(tl.int32)
            total_rows = tl.sum(group_list)

        if total_rows <= 0:
            return

        pid = tl.program_id(0)
        base_rows = total_rows // NUM_CORES
        rem_rows = total_rows % NUM_CORES
        row_begin = pid * base_rows + tl.minimum(pid, rem_rows)
        row_count = base_rows + tl.where(pid < rem_rows, 1, 0)
        if row_count == 0:
            return
        row_end = row_begin + row_count

        blk_arange = tl.arange(0, COL_BLOCK_SIZE)
        for row_idx in range(row_begin, row_end):
            row_base = row_idx.to(tl.int64) * TOTAL_COLS
            out_base = row_idx.to(tl.int64) * HALF_COLS
            if SCALE:
                row_max = 0.0
                for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                    col_off = col_start + blk_arange
                    col_mask = col_off < HALF_COLS
                    x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    out = x1 * tl.sigmoid(x1) * x2
                    row_max = tl.maximum(row_max, tl.max(tl.abs(out), axis=0))
                scale = row_max / DTYPE_MAX
                inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
                tl.store(scale_ptr + row_idx, scale.to(scale_ptr.dtype.element_ty))
                for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                    col_off = col_start + blk_arange
                    col_mask = col_off < HALF_COLS
                    x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    out = x1 * tl.sigmoid(x1) * x2
                    q_out = (out * inv_scale).to(x_ptr.dtype.element_ty).cast(tl.int8, overflow_mode="saturate")
                    tl.store(out_ptr + out_base + col_off, q_out, mask=col_mask)
            else:
                for col_start in range(0, HALF_COLS, COL_BLOCK_SIZE):
                    col_off = col_start + blk_arange
                    col_mask = col_off < HALF_COLS
                    x1 = tl.load(x_ptr + row_base + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    x2 = tl.load(x_ptr + row_base + HALF_COLS + col_off, mask=col_mask, other=0.0).to(tl.float32)
                    out = x1 * tl.sigmoid(x1) * x2
                    tl.store(out_ptr + out_base + col_off, out.to(out_ptr.dtype.element_ty), mask=col_mask)


def run_stock_triton(x, group_list, group_list_type, out, scale, num_cores=40, need_quant=True):
    s, h = x.shape
    num_experts = group_list.shape[0]
    align = ((num_experts + 7) // 8 * 8) if group_list.dtype == torch.int64 else ((num_experts + 15) // 16 * 16)
    _stock_swiglu_quant_kernel[(num_cores,)](
        x, group_list, out, scale,
        TOTAL_COLS=h, HALF_COLS=h // 2, COL_BLOCK_SIZE=1536,
        NUM_EXPERTS=num_experts, NUM_EXPERTS_ALGIN=align,
        GROUP_LIST_TYPE=group_list_type, NUM_CORES=num_cores,
        DTYPE_MAX=127, SCALE=need_quant, multibuffer=True,
    )
    return out, scale


def run_opt_triton(x, group_list, group_list_type, out, scale, num_cores=40, need_quant=True):
    s, h = x.shape
    half_cols = h // 2
    num_experts = group_list.shape[0]
    align = triton.next_power_of_2(max(16, num_experts))
    grid = (min(num_cores, max(1, s)),)
    if half_cols <= 8192:
        col_padded = ((half_cols + 15) // 16) * 16
        _opt_swiglu_quant_1pass_kernel[grid](
            x, group_list, out, scale,
            TOTAL_COLS=h, HALF_COLS=half_cols, COL_PADDED=col_padded,
            NUM_EXPERTS=num_experts, NUM_EXPERTS_ALIGN=align,
            GROUP_LIST_TYPE=group_list_type, NUM_CORES=grid[0],
            DTYPE_MAX=127, SCALE=need_quant, multibuffer=(half_cols <= 4096),
        )
    else:
        _opt_swiglu_quant_2pass_kernel[grid](
            x, group_list, out, scale,
            TOTAL_COLS=h, HALF_COLS=half_cols, COL_BLOCK_SIZE=2048,
            NUM_EXPERTS=num_experts, NUM_EXPERTS_ALIGN=align,
            GROUP_LIST_TYPE=group_list_type, NUM_CORES=grid[0],
            DTYPE_MAX=127, SCALE=need_quant, multibuffer=True,
        )
    return out, scale


def ref_swiglu_quant(x):
    k = x.shape[-1] // 2
    g = x[..., :k].float()
    u = x[..., k:].float()
    act = F.silu(g) * u
    max_v = act.abs().amax(dim=-1)
    scale = max_v / 127.0
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.round(act * inv.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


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

    print(f"Environment: torch={torch.__version__}, torch_npu={torch_npu.__version__}, triton={getattr(triton, '__version__', 'N/A')}, device={torch.npu.get_device_name(0)}", flush=True)
    task_root = pathlib.Path(__file__).resolve().parent.parent
    so_path = build_ascendc_lib(task_root, args.soc)
    lib = ctypes.CDLL(str(so_path))
    lib.launch_aiv_swiglu_dynamic_quant.argtypes = [
        ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    s_main = torch.npu.Stream()

    def run_ascendc(gu, out_i8, scale_f32):
        M, two_k = gu.shape
        K = two_k // 2
        with torch.npu.stream(s_main):
            lib.launch_aiv_swiglu_dynamic_quant(min(40, max(1, M)), s_main.npu_stream, gu.data_ptr(), out_i8.data_ptr(), scale_f32.data_ptr(), M, K)

    print("\n=== 2. Correctness + Zero-Row NaN Bug Reproduction + Large-K UB Safety ===", flush=True)
    # 2a. Zero-row NaN test!
    x_zero = torch.zeros((4, 4096), dtype=torch.float16, device="npu")
    gl_z = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device="npu")
    oz = torch.empty((4, 2048), dtype=torch.int8, device="npu")
    sz = torch.empty((4,), dtype=torch.float32, device="npu")
    torch.npu.synchronize()
    if HAS_TRITON:
        run_opt_triton(x_zero, gl_z, 0, oz, sz)
        torch.npu.synchronize()
        assert not torch.isnan(sz).any().item() and oz.abs().max().item() == 0, "Triton_Opt zero-row failed!"
    run_ascendc(x_zero, oz, sz)
    torch.npu.synchronize()
    assert not torch.isnan(sz).any().item() and oz.abs().max().item() == 0, "AscendC zero-row failed!"
    print(f"  Zero-row (scale==0) safety PASS: AscendC (and Triton_Opt={HAS_TRITON}) produce exact 0 (zero NaNs)!", flush=True)

    # 2b. Full shape correctness (incl. unbalanced M=41,81, large K=5120,8192, both group_list_type=0/1, BF16 & FP16)
    for M, K, dtype, gl_type in [
        (1, 2048, torch.float16, 0),
        (16, 1536, torch.bfloat16, 1),
        (41, 2048, torch.bfloat16, 0),
        (81, 3072, torch.float16, 1),
        (64, 4096, torch.float16, 0),
        (128, 4096, torch.bfloat16, 0),
        (64, 5120, torch.float16, 0),
        (64, 8192, torch.float16, 0),
    ]:
        gu = torch.randn((M, 2 * K), dtype=dtype, device="npu") * 0.5
        gl = torch.tensor([M], dtype=torch.int32, device="npu")
        q_ref, s_ref = ref_swiglu_quant(gu)
        tri_msg = ""
        if HAS_TRITON:
            o_opt = torch.empty((M, K), dtype=torch.int8, device="npu")
            s_opt = torch.empty((M,), dtype=torch.float32, device="npu")
            torch.npu.synchronize()
            run_opt_triton(gu, gl, gl_type, o_opt, s_opt)
            torch.npu.synchronize()
            s_err_t = (s_opt - s_ref).abs().max().item()
            q_err_t = (o_opt.int() - q_ref.int()).abs().max().item()
            assert s_err_t < 1e-3 and q_err_t <= 1, f"Triton_Opt mismatch ({M},{K}): s={s_err_t}, q={q_err_t}"
            tri_msg = f"Triton_Opt s_err={s_err_t:.2e} q_diff={q_err_t}"

        asc_msg = ""
        if dtype == torch.float16:
            o_asc = torch.empty((M, K), dtype=torch.int8, device="npu")
            s_asc = torch.empty((M,), dtype=torch.float32, device="npu")
            torch.npu.synchronize()
            run_ascendc(gu, o_asc, s_asc)
            torch.npu.synchronize()
            s_err_a = (s_asc - s_ref).abs().max().item()
            q_err_a = (o_asc.int() - q_ref.int()).abs().max().item()
            assert s_err_a < 1e-3 and q_err_a <= 1, f"AscendC mismatch ({M},{K}): s={s_err_a}, q={q_err_a}"
            asc_msg = f" | AscendC s_err={s_err_a:.2e} q_diff={q_err_a}"
        if tri_msg or asc_msg:
            print(f"  ({M:3d},{K:4d},{str(dtype).split('.')[-1]:>8s},gl={gl_type}) PASS: {tri_msg}{asc_msg}", flush=True)

    print("\n=== 3. Standalone SwiGLU + Dynamic INT8 Quant Showdown (FP16, NPUGraph P50 us) ===", flush=True)
    print(f"{'Shape (M, K)':<14} | {'aclnn2op':>8} | {'TriStock':>8} | {'TriOpt':>8} | {'AscendC':>8} | {'TriOpt/Stk':>10} | {'AscC/aclnn':>10}", flush=True)
    for M, K in [
        (1, 2048), (8, 2048), (16, 2048), (41, 2048), (64, 2048), (81, 2048), (128, 2048), (512, 2048),
        (16, 4096), (41, 4096), (64, 4096), (128, 4096), (256, 4096),
        (64, 5120), (64, 8192), (128, 8192),
    ]:
        gu = torch.randn((M, 2 * K), dtype=torch.float16, device="npu") * 0.5
        gl = torch.tensor([M], dtype=torch.int32, device="npu")
        o_buf = torch.empty((M, K), dtype=torch.int8, device="npu")
        s_buf = torch.empty((M,), dtype=torch.float32, device="npu")
        torch.npu.synchronize()

        t_2op, _ = bench_graph(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(gu, dim=-1), dst_type=torch.int8), s_main)
        t_stk = None
        t_opt = None
        if HAS_TRITON:
            try:
                t_stk, _ = bench_graph(lambda: run_stock_triton(gu, gl, 0, o_buf, s_buf), s_main)
            except Exception:
                t_stk = None
            t_opt, _ = bench_graph(lambda: run_opt_triton(gu, gl, 0, o_buf, s_buf), s_main)
        t_asc, _ = bench_graph(lambda: run_ascendc(gu, o_buf, s_buf), s_main)

        stk_str = f"{t_stk:8.2f}" if t_stk is not None else f"{'N/A' if not HAS_TRITON else 'OOB':>8}"
        opt_str = f"{t_opt:8.2f}" if t_opt is not None else f"{'N/A':>8}"
        if not HAS_TRITON:
            sp_tri = f"{'N/A':>10}"
        elif t_stk is not None:
            sp_tri = f"{t_stk / t_opt:9.2f}x"
        else:
            sp_tri = f"{'FIXED!':>10}"
        print(f"({M:3d},{K:4d})     | {t_2op:8.2f} | {stk_str} | {opt_str} | {t_asc:8.2f} | {sp_tri} | {t_2op / t_asc:9.2f}x", flush=True)

    print("\n=== 4. End-to-End W8A8 MLP DownProj (+ FRACTAL_NZ INT8 npu_quant_matmul, NPUGraph P50 us) ===", flush=True)
    # Auto-detect weight_scale dtype accepted by torch_npu.npu_quant_matmul with output_dtype=float16 + pertoken_scale
    qmm_scale_dtype = None
    for cand_dt in (torch.float32, torch.float16, torch.bfloat16):
        try:
            _q = torch.randint(-64, 64, (16, 4096), dtype=torch.int8, device="npu")
            _w = torch_npu.npu_format_cast(torch.randint(-64, 64, (4096, 4096), dtype=torch.int8, device="npu").contiguous(), 29)
            _ws = torch.ones((4096,), dtype=cand_dt, device="npu") * 0.01
            _ps = torch.ones((16,), dtype=torch.float32, device="npu") * 0.01
            _y = torch_npu.npu_quant_matmul(_q, _w, _ws, pertoken_scale=_ps, output_dtype=torch.float16)
            torch.npu.synchronize()
            qmm_scale_dtype = cand_dt
            print(f"  npu_quant_matmul (FRACTAL_NZ INT8, out=fp16) scale_dtype={cand_dt} OK!", flush=True)
            break
        except Exception as ex:
            print(f"  [Probe] npu_quant_matmul scale_dtype={cand_dt} failed: {ex}", flush=True)

    if qmm_scale_dtype is not None:
        for regime in ("L2-HOT", "L2-COLD"):
            print(f"\n--- {regime} W8A8 End-to-End DownProj (y = quant_matmul(swiglu_quant(gu), w_i8_nz)) ---", flush=True)
            print(f"{'Shape (M,N,K)':<15} | {'aclnn2op+QMM':>12} | {'TriStock+QMM':>12} | {'TriOpt+QMM':>10} | {'AscC+QMM':>10} | {'AscC vs aclnn':>13}", flush=True)
            for N, K in ((4096, 4096), (4096, 5120)):
                n_layers = 1 if regime == "L2-HOT" else max(10, int(320 * 1024 * 1024 // (N * K)) + 1)
                ws_i8 = [torch_npu.npu_format_cast(torch.randint(-64, 64, (K, N), dtype=torch.int8, device="npu").contiguous(), 29) for _ in range(n_layers)]
                w_scales = [(torch.randn((N,), dtype=torch.float32, device="npu").abs() * 0.01 + 1e-4).to(qmm_scale_dtype) for _ in range(n_layers)]
                for M in (1, 16, 32, 64, 128):
                    gu = torch.randn((M, 2 * K), dtype=torch.float16, device="npu") * 0.5
                    gl = torch.tensor([M], dtype=torch.int32, device="npu")
                    q_buf = torch.empty((M, K), dtype=torch.int8, device="npu")
                    s_buf = torch.empty((M,), dtype=torch.float32, device="npu")
                    torch.npu.synchronize()

                    if regime == "L2-HOT" and M == 64:
                        q0, s0 = torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(gu, dim=-1), dst_type=torch.int8)
                        y_ref_q = torch_npu.npu_quant_matmul(q0, ws_i8[0], w_scales[0], pertoken_scale=s0, output_dtype=torch.float16)
                        run_ascendc(gu, q_buf, s_buf)
                        y_asc_q = torch_npu.npu_quant_matmul(q_buf, ws_i8[0], w_scales[0], pertoken_scale=s_buf, output_dtype=torch.float16)
                        torch.npu.synchronize()
                        rel = (y_ref_q.float() - y_asc_q.float()).abs().max().item()
                        print(f"  [E2E Parity Check ({M},{N},{K})]: max_abs_vs_aclnn_w8a8 = {rel:.3e}", flush=True)

                    ii = 40 if regime == "L2-HOT" else 2
                    tr = 30 if regime == "L2-HOT" else 20

                    def e_2op():
                        for wi, wsi in zip(ws_i8, w_scales):
                            q, s = torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(gu, dim=-1), dst_type=torch.int8)
                            torch_npu.npu_quant_matmul(q, wi, wsi, pertoken_scale=s, output_dtype=torch.float16)
                    def e_stk():
                        for wi, wsi in zip(ws_i8, w_scales):
                            run_stock_triton(gu, gl, 0, q_buf, s_buf)
                            torch_npu.npu_quant_matmul(q_buf, wi, wsi, pertoken_scale=s_buf, output_dtype=torch.float16)
                    def e_opt():
                        for wi, wsi in zip(ws_i8, w_scales):
                            run_opt_triton(gu, gl, 0, q_buf, s_buf)
                            torch_npu.npu_quant_matmul(q_buf, wi, wsi, pertoken_scale=s_buf, output_dtype=torch.float16)
                    def e_asc():
                        for wi, wsi in zip(ws_i8, w_scales):
                            run_ascendc(gu, q_buf, s_buf)
                            torch_npu.npu_quant_matmul(q_buf, wi, wsi, pertoken_scale=s_buf, output_dtype=torch.float16)

                    t_2op = bench_graph(e_2op, s_main, inner_iters=ii, warmup=3, trials=tr)[0] / n_layers
                    t_stk = (bench_graph(e_stk, s_main, inner_iters=ii, warmup=3, trials=tr)[0] / n_layers) if (HAS_TRITON and K <= 4096) else None
                    t_opt = (bench_graph(e_opt, s_main, inner_iters=ii, warmup=3, trials=tr)[0] / n_layers) if HAS_TRITON else None
                    t_asc = bench_graph(e_asc, s_main, inner_iters=ii, warmup=3, trials=tr)[0] / n_layers
                    stk_s = f"{t_stk:12.2f}" if t_stk is not None else f"{'N/A' if not HAS_TRITON else 'OOB':>12}"
                    opt_s = f"{t_opt:10.2f}" if t_opt is not None else f"{'N/A':>10}"
                    pct = (t_2op - t_asc) / t_2op * 100.0
                    print(f"({M:3d},{N:4d},{K}) | {t_2op:12.2f} | {stk_s} | {opt_s} | {t_asc:10.2f} | {t_2op/t_asc:5.2f}x ({pct:+5.1f}%)", flush=True)
                del ws_i8, w_scales
                torch.npu.empty_cache()

    print("\nW8A8_SWIGLU_QUANT_COMPLETE_SUCCESS", flush=True)


if __name__ == "__main__":
    main()
