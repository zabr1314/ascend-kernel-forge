"""Unit & regression tests for Ascend 910C Triton AST Pre-Flight Linter (`v0.9.4`).

Covers positive (must catch) and negative (must not false-positive) cases for all 9 static rules
covering 8 live-verified Ascend 910C/910B (`Ascend910_9362`, CANN 9.0.0, Triton 3.2.0) silicon laws:
  1. `A910C_ATOMIC_OR_LIVELOCK` & `A910C_INT64_ATOMIC_ADD_LIVELOCK`
  2. `A910C_UNALIGNED_PACK_STRIDE_507035` (64B / 16*int32 row-stride alignment)
  3. `A910C_TWO_SIDED_MASK_507035` (two-sided range mask vs rebased 1-sided prefix mask)
  4. `A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX` (host `tensor[idx] = 0` / `torch.zeros` launch tax)
  5. `ASCEND-UB-OVERFLOW` (192 KiB / 1,572,864-bit AIV UB static budget)
  6. `ASCEND-INT32-LONGCTX` (32K-1M long-context int32 pointer-offset overflow)
  7. `ASCEND-CROSS-CORE-WRITE` (sub-32B strided cross-AIV write & redundant double-write)
  8. `ASCEND-SCFIF-UB-YIELD` (runtime `scf.if` extra >= 32 KiB UB yield buffer)
Plus CLI (`akf lint-triton`), `static_lint_kernel_source`, `diagnoser.py`, and KB/SKILL parity.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from ascend_kernel_forge import (
    diagnose_failure,
    lint_ascend_triton_path,
    lint_ascend_triton_source,
    load_kb,
    static_lint_kernel_source,
)
from ascend_kernel_forge.cli import main as cli_main

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Rule 1 & 2: tl.atomic_or & int64 / un-narrowed indirect tl.atomic_add
# ---------------------------------------------------------------------------


def test_atomic_or_livelock_detected():
    bad = """
import triton
import triton.language as tl

@triton.jit
def bitmask_kernel(mask_ptr, tok_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tok = tl.load(tok_ptr + offs, mask=offs < N, other=0).to(tl.int32)
    tl.atomic_or(mask_ptr + (tok >> 5), 1 << (tok & 31), mask=offs < N)
"""
    rep = lint_ascend_triton_source(bad)
    assert not rep.ok
    assert any(f.rule_id == "A910C_ATOMIC_OR_LIVELOCK" and f.severity == "error" for f in rep.findings)


def test_int64_atomic_add_variants_detected():
    # (a) Un-narrowed indirect vector tl.load passed straight to atomic_add pointer (exact vllm-ascend C0 bug)
    bad_unnarrowed = """
import triton
import triton.language as tl

@triton.jit
def k_c0(tok_ptr, out_ptr, row_stride, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    toks = tl.load(tok_ptr + pid * row_stride + offs, mask=m)
    tl.atomic_add(out_ptr + pid * row_stride + toks, 1, mask=m)
"""
    r1 = lint_ascend_triton_source(bad_unnarrowed)
    assert not r1.ok
    assert any(f.rule_id == "A910C_INT64_ATOMIC_ADD_LIVELOCK" for f in r1.errors)

    # (b) Explicit int64 value in tl.atomic_add
    bad_val_i64 = """
import triton
import triton.language as tl

@triton.jit
def k_val64(out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    ones = tl.full([BLOCK], 1, dtype=tl.int64)
    tl.atomic_add(out_ptr + offs, ones, mask=offs < N)
"""
    r2 = lint_ascend_triton_source(bad_val_i64)
    assert not r2.ok
    assert any(f.rule_id == "A910C_INT64_ATOMIC_ADD_LIVELOCK" and "value" in f.message for f in r2.errors)

    # (c) Explicit int64 vector offset in tl.atomic_add
    bad_vec_i64 = """
import triton
import triton.language as tl

@triton.jit
def k_vec64(out_ptr, N, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK).to(tl.int64)
    ones = tl.full([BLOCK], 1, dtype=tl.int32)
    tl.atomic_add(out_ptr + offs, ones, mask=offs < N)
"""
    r3 = lint_ascend_triton_source(bad_vec_i64)
    assert not r3.ok
    assert any(f.rule_id == "A910C_INT64_ATOMIC_ADD_LIVELOCK" and "vector scatter offset" in f.message for f in r3.errors)


def test_safe_scalar_i64_base_plus_narrowed_i32_atomic_add_passes():
    # Exact production pattern from live-verified 910C penalties.py + normal fp32 reduction
    safe = """
import triton
import triton.language as tl

@triton.jit
def k_safe(map_ptr, tok_ptr, out_ptr, stride, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    stride_i64 = tl.full((), 0, dtype=tl.int64) + stride
    req_idx = tl.load(map_ptr + pid).to(tl.int64)
    row_off = req_idx * stride_i64
    m = lane < N
    toks = tl.load(tok_ptr + row_off + lane, mask=m, other=0).to(tl.int32)
    ones_i32 = tl.full([BLOCK], 1, dtype=tl.int32)
    tl.atomic_add(out_ptr + row_off + toks, ones_i32, mask=m)

@triton.jit
def k_safe_fp32_reduce(src_ptr, dst_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    val = tl.load(src_ptr + offs, mask=m, other=0.0)
    tl.atomic_add(dst_ptr + offs, val, mask=m)

@triton.jit
def k_safe_reassigned_narrow(tok_ptr, out_ptr, N, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    m = lane < N
    toks = tl.load(tok_ptr + lane, mask=m, other=0)
    toks = toks.to(tl.int32)
    tl.atomic_add(out_ptr + toks, tl.full([BLOCK], 1, dtype=tl.int32), mask=m)
"""
    rep = lint_ascend_triton_source(safe)
    assert rep.ok, rep.format_text()
    assert len(rep.findings) == 0


# ---------------------------------------------------------------------------
# Rule 3: Two-sided range masks `(offs >= lo) & (offs < hi)` -> 507035
# ---------------------------------------------------------------------------


def test_two_sided_mask_variants_detected():
    bad = """
import triton
import triton.language as tl

@triton.jit
def k_two_sided(x_ptr, y_ptr, lo, hi, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    block = start + tl.arange(0, BLOCK)
    # Variant 1: assigned variable with swapped order
    mask1 = (block < hi) & (block >= lo)
    v1 = tl.load(x_ptr + block, mask=mask1, other=0)
    # Variant 2: inline reversed operand order (lo <= block) & (block < hi)
    tl.store(y_ptr + block, v1, mask=(lo <= block) & (block < hi))
    # Variant 3: multi-step mask composition
    m_lo = block > lo
    m_hi = block <= hi
    m_both = m_lo & m_hi
    tl.store(y_ptr + block, v1, mask=m_both)
"""
    rep = lint_ascend_triton_source(bad)
    assert not rep.ok
    two_sided = [f for f in rep.errors if f.rule_id == "A910C_TWO_SIDED_MASK_507035"]
    assert len(two_sided) == 3


def test_rebased_one_sided_prefix_mask_and_2d_dedup_matrix_pass():
    safe = """
import triton
import triton.language as tl

@triton.jit
def k_prefix_safe(x_ptr, y_ptr, prompt_len, prefill_len, BLOCK: tl.constexpr):
    start = tl.program_id(0) * BLOCK
    lane = tl.arange(0, BLOCK)
    out_lo = tl.maximum(start, prompt_len)
    out_hi = tl.minimum(start + BLOCK, prefill_len)
    if out_lo < out_hi:
        o_mask = lane < (out_hi - out_lo)
        toks = tl.load(x_ptr + out_lo + lane, mask=o_mask, other=0).to(tl.int32)
        # 2D equality + triangular comparison inside UB (NOT a two-sided range mask!)
        tok_eq = o_mask[:, None] & o_mask[None, :] & (toks[:, None] == toks[None, :])
        is_first = o_mask & (tl.sum((tok_eq & (lane[None, :] < lane[:, None])).to(tl.int32), axis=1) == 0)
        tl.store(y_ptr + toks, toks, mask=is_first)
"""
    rep = lint_ascend_triton_source(safe)
    assert rep.ok, rep.format_text()
    assert len(rep.findings) == 0


# ---------------------------------------------------------------------------
# Rule 4: 64-byte (16 * int32) packed row-stride alignment -> 507035
# ---------------------------------------------------------------------------


def test_unaligned_pack_stride_detected_host_and_kernel():
    bad = """
import torch
import triton
import triton.language as tl

BITS_PER_WORD = tl.constexpr(32)

@triton.jit
def pack_hardcoded(flag_ptr, out_ptr, num_words, W: tl.constexpr):
    token_idx = tl.program_id(0)
    words = tl.arange(0, W)
    groups = tl.arange(0, 8)
    # Hardcoded odd-multiple-of-8 stride (8 int32 = 32B, not 64B!)
    flags = tl.load(flag_ptr + token_idx * 8 + words[:, None] * 8 + groups[None, :], mask=(words < num_words)[:, None])
    tl.store(out_ptr + words, tl.sum(flags, axis=1), mask=words < num_words)

def launch_unaligned(num_requests: int, num_words: int, device):
    prompt_flag = torch.empty(num_requests, num_words * BITS_PER_WORD.value, dtype=torch.int8, device=device)
    prompt_flag_words = prompt_flag.view(torch.int32)
    return prompt_flag_words

def launch_const_32b(num_requests: int, device):
    return torch.empty((num_requests, 32), dtype=torch.int8, device=device).view(torch.int32)
"""
    rep = lint_ascend_triton_source(bad)
    assert not rep.ok
    stride_errs = [f for f in rep.errors if f.rule_id == "A910C_UNALIGNED_PACK_STRIDE_507035"]
    assert len(stride_errs) == 3


def test_aligned_64b_pack_stride_idioms_pass():
    safe = """
import torch
import triton
import triton.language as tl

BITS_PER_WORD = tl.constexpr(32)

@triton.jit
def dummy_pack_kernel(x_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, 0, mask=offs < N)

def launch_padded_bitmask(num_requests: int, num_words: int, device):
    padded_words = (num_words + 1) & ~1
    buf1 = torch.empty(num_requests, padded_words * BITS_PER_WORD.value, dtype=torch.int8, device=device)
    w1 = buf1.view(torch.int32)

    even_words = triton.cdiv(num_words, 2) * 2
    buf2 = torch.empty((num_requests, even_words * 32), dtype=torch.uint8, device=device)
    w2 = buf2.view(torch.int32)

    cols_64 = (num_words * 32 + 63) & ~63
    w3 = torch.empty(num_requests, cols_64, dtype=torch.int8, device=device).view(torch.int32)

    w4 = torch.empty(num_requests, 128, dtype=torch.int8, device=device).view(torch.int32)

    # Ternary even-pad idiom (P1-4)
    tern_words = num_words if num_words % 2 == 0 else num_words + 1
    w5 = torch.empty(num_requests, tern_words * 32, dtype=torch.int8, device=device).view(torch.int32)

    # Single-branch `if p % 2 == 1: p += 1` idiom (P1-4)
    adj_words = num_words
    if adj_words % 2 == 1:
        adj_words += 1
    w6 = torch.empty(num_requests, adj_words * 32, dtype=torch.int8, device=device).view(torch.int32)

    return w1, w2, w3, w4, w5, w6
"""
    rep = lint_ascend_triton_source(safe)
    assert rep.ok, rep.format_text()
    assert len(rep.findings) == 0


def test_red_team_p1_false_positives_fixed():
    """Verify all 4 Red-Team P1 false-positive scenarios pass cleanly."""
    # P1-1: Masked SCALAR tl.load used as row index in tl.atomic_add
    scalar_masked_load = """
import triton
import triton.language as tl

@triton.jit
def k_scalar_masked(map_ptr, out_ptr, stride, num_reqs, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    req_idx = tl.load(map_ptr + pid, mask=pid < num_reqs, other=0)
    offs = tl.arange(0, BLOCK)
    tl.atomic_add(out_ptr + req_idx * stride + offs, 1, mask=offs < N)
"""
    r1 = lint_ascend_triton_source(scalar_masked_load)
    assert r1.ok and len(r1.findings) == 0, r1.format_text()

    # P1-2: Normal FP16/FP32 2D load with HEAD_DIM=8 (NOT a bit-pack kernel)
    normal_2d_head8 = """
import triton
import triton.language as tl

@triton.jit
def k_head8(q_ptr, o_ptr, M, BLOCK_M: tl.constexpr):
    batch = tl.program_id(0)
    rows = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, 8)
    q = tl.load(q_ptr + batch * 8 + rows[:, None] * 8 + dims[None, :], mask=(rows < M)[:, None])
    tl.store(o_ptr + batch * 8 + rows[:, None] * 8 + dims[None, :], q, mask=(rows < M)[:, None])
"""
    r2 = lint_ascend_triton_source(normal_2d_head8)
    assert r2.ok and len(r2.findings) == 0, r2.format_text()

    # P1-3: Pure-PyTorch non-Triton helper file using .view(torch.int32)
    pure_pytorch = """
import torch

def pure_torch_helper(n: int):
    x = torch.empty(n, 32, dtype=torch.int8)
    return x.view(torch.int32)
"""
    r3 = lint_ascend_triton_source(pure_pytorch)
    assert r3.ok and len(r3.findings) == 0, r3.format_text()

    # P2-1: Pure multidimensional slice zeroing `out[:, :N] = 0` inside Triton launcher (NOT index_put_)
    pure_slice_zero = """
import torch
import triton
import triton.language as tl

@triton.jit
def k_slice(x_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, 1, mask=offs < N)

def launch_slice(out, N):
    out[:, :N] = 0
    k_slice[(1,)](out, N, BLOCK=64)
"""
    r4 = lint_ascend_triton_source(pure_slice_zero, strict=True)
    assert r4.ok and len(r4.findings) == 0, r4.format_text()


def test_red_team_p1_and_p2_bypasses_blocked():
    """Verify all 4 Red-Team P1 bypasses + P2 bypasses are caught fail-closed."""
    # P1-5: Intermediate variable assignment (`ptrs = out_ptr + row + toks`) retains unnarrowed load taint
    bypass_inter = """
import triton
import triton.language as tl

@triton.jit
def k_inter(tok_ptr, out_ptr, stride, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    m = offs < N
    toks = tl.load(tok_ptr + pid * stride + offs, mask=m)
    ptrs = out_ptr + pid * stride + toks
    tl.atomic_add(ptrs, 1, mask=m)
"""
    r1 = lint_ascend_triton_source(bypass_inter)
    assert not r1.ok and any(f.rule_id == "A910C_INT64_ATOMIC_ADD_LIVELOCK" for f in r1.errors)

    # P1-6 & P2-2: `mask &= (offs >= lo)` and `(offs >= lo) * (offs < hi)` caught
    bypass_aug_mul = """
import triton
import triton.language as tl

@triton.jit
def k_mask_bypass(x_ptr, lo, hi, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < hi
    m &= (offs >= lo)
    a = tl.load(x_ptr + offs, mask=m)
    b = tl.load(x_ptr + offs, mask=(offs >= lo) * (offs < hi))
    tl.store(x_ptr + offs, a + b, mask=offs < hi)
"""
    r2 = lint_ascend_triton_source(bypass_aug_mul)
    assert len([f for f in r2.errors if f.rule_id == "A910C_TWO_SIDED_MASK_507035"]) == 2

    # P1-7 & P2-3: Host `if/else` unaligned branch (`cols = 32` vs `128`) + `.contiguous().view()` + alias
    bypass_branch = """
import torch
import triton
import triton.language as tl

@triton.jit
def k_dummy(x_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, 0, mask=offs < N)

def launch_branch(cond: bool, r: int):
    if cond:
        cols = 32
    else:
        cols = 128
    buf = torch.empty(r, cols, dtype=torch.int8)
    alias = buf.contiguous()
    return alias.view(torch.int32)
"""
    r3 = lint_ascend_triton_source(bypass_branch)
    assert not r3.ok and any(f.rule_id == "A910C_UNALIGNED_PACK_STRIDE_507035" for f in r3.errors)

    # P1-8 & P2-4: Positional `dtype` in `tl.full([B], 1, tl.int64)` & `tl.zeros([B], tl.int64)` + try/except import
    bypass_pos_dtype = """
try:
    import triton
    from triton.language import atomic_add, atomic_or, arange, full, zeros, int64
except ImportError:
    pass

@triton.jit
def k_pos(out_ptr, N, BLOCK: tl.constexpr):
    offs = arange(0, BLOCK)
    v1 = full([BLOCK], 1, int64)
    v2 = zeros([BLOCK], int64)
    atomic_add(out_ptr + offs, v1, mask=offs < N)
    atomic_add(out_ptr + offs, v2, mask=offs < N)
    atomic_or(out_ptr + offs, 1, mask=offs < N)
"""
    r4 = lint_ascend_triton_source(bypass_pos_dtype)
    assert not r4.ok
    assert len([f for f in r4.errors if f.rule_id == "A910C_INT64_ATOMIC_ADD_LIVELOCK"]) == 2
    assert len([f for f in r4.errors if f.rule_id == "A910C_ATOMIC_OR_LIVELOCK"]) == 1


# ---------------------------------------------------------------------------
# Rule 5: Host `tensor[idx] = 0` / `torch.zeros` launch tax (warning / --strict)
# ---------------------------------------------------------------------------


def test_host_launch_tax_warning_and_strict_mode():
    code = """
import torch
import triton
import triton.language as tl

@triton.jit
def my_op_kernel(x_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(x_ptr + offs, 0, mask=offs < N)

def launch_op(out, idx, N):
    out[idx] = 0
    scratch = torch.zeros(N, dtype=torch.int32, device=out.device)
    my_op_kernel[(1,)](scratch, N, BLOCK=64)
"""
    rep = lint_ascend_triton_source(code, strict=False)
    assert rep.ok is True  # warnings only in default mode
    assert len(rep.errors) == 0
    assert len(rep.warnings) == 2
    assert all(w.rule_id == "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX" for w in rep.warnings)

    rep_strict = lint_ascend_triton_source(code, strict=True)
    assert rep_strict.ok is False


# ---------------------------------------------------------------------------
# End-to-End Regression: Upstream C0 Mirror (All 4 Laws) + CLI + Integration
# ---------------------------------------------------------------------------


def test_upstream_c0_mirror_catches_all_four_laws_and_cli(tmp_path: pathlib.Path, capsys):
    c0_file = tmp_path / "upstream_c0_bincount.py"
    c0_file.write_text(
        """
import torch
import triton
import triton.language as tl

BITS_PER_WORD = tl.constexpr(32)

@triton.jit
def _c0_bincount_kernel(tok_ptr, tok_stride, out_ptr, out_stride, prompt_len, prefill_len, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = (block < prefill_len) & (block >= prompt_len)
    output_tokens = tl.load(tok_ptr + pid * tok_stride + block, mask=mask)
    tl.atomic_add(out_ptr + pid * out_stride + output_tokens, 1, mask=mask)

def run_c0(mapping, all_tokens, out_counts, num_words):
    out_counts[mapping] = 0
    prompt_flag = torch.zeros(mapping.shape[0], num_words * BITS_PER_WORD.value, dtype=torch.int8)
    _c0_bincount_kernel[(1,)](all_tokens, 1024, out_counts, 1024, 32, 64, BLOCK_SIZE=64)
    return prompt_flag.view(torch.int32)
""",
        encoding="utf-8",
    )

    rep = lint_ascend_triton_path(c0_file)
    rule_ids = {f.rule_id for f in rep.findings}
    assert not rep.ok
    assert {
        "A910C_INT64_ATOMIC_ADD_LIVELOCK",
        "A910C_TWO_SIDED_MASK_507035",
        "A910C_UNALIGNED_PACK_STRIDE_507035",
        "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
    }.issubset(rule_ids)

    # CLI JSON & text modes
    rc = cli_main(["lint-triton", str(c0_file), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False and payload["error_count"] >= 3 and payload["warning_count"] >= 2

    # Directory scan + clean file
    clean_dir = tmp_path / "clean_pkg"
    clean_dir.mkdir()
    (clean_dir / "clean_kernel.py").write_text(
        """
import torch
import triton
import triton.language as tl

@triton.jit
def clean_add(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m, other=0), mask=m)

def run_clean(x, y, N):
    clean_add[(1,)](x, y, N, BLOCK=64)
""",
        encoding="utf-8",
    )
    assert cli_main(["lint-triton", str(clean_dir), "--strict"]) == 0
    assert "No Ascend 910C Triton landmines detected" in capsys.readouterr().out

    # Missing file returns exit code 2
    assert cli_main(["lint-triton", str(tmp_path / "nonexistent.py")]) == 2

    # Fail-closed on SyntaxError
    broken = tmp_path / "broken.py"
    broken.write_text("@triton.jit\ndef bad(:\n", encoding="utf-8")
    r_syn = lint_ascend_triton_path(broken)
    assert not r_syn.ok and r_syn.errors[0].rule_id == "TRITON_SYNTAX_ERROR"


def test_kb_static_lint_diagnoser_and_skill_parity():
    kb910c = load_kb("910c")
    assert kb910c.arch_id == "ascend-910c-triton" and kb910c.is_live_verified is True

    # static_lint_kernel_source wires the 910C AST rules automatically for triton-ascend
    bad_kernel = """
import triton
import triton.language as tl

@triton.jit
def k(x_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = (offs >= lo) & (offs < hi)
    tl.atomic_or(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)
"""
    lint_res = static_lint_kernel_source(kb910c, bad_kernel, backend="triton-ascend")
    assert not lint_res.ok
    assert any("A910C_ATOMIC_OR_LIVELOCK" in e for e in lint_res.errors)
    assert any("A910C_TWO_SIDED_MASK_507035" in e for e in lint_res.errors)

    # diagnoser catches real 910C 507035 ADDR_MISALIGN traceback & int64 atomic livelock
    diag_507035 = diagnose_failure(
        "EZ9999: vec error info: 0xd000000fb ... errcode:(0, 0x10000, 0) errorStr: instruction address misalign(ADDR_MISALIGN)."
    )
    assert diag_507035.has_fatal
    assert any(f.code == "A910C_ADDR_MISALIGN_507035" for f in diag_507035.findings)

    diag_hang = diagnose_failure("C0 int64 atomic_add livelock FAILED_OR_TIMEOUT rc=124")
    assert diag_hang.has_fatal
    assert any(f.code == "A910C_ATOMIC_LIVELOCK" for f in diag_hang.findings)

    # Bundled hardware_kb_data JSON matches top-level hardware_kb JSON byte-for-byte
    top_kb = (REPO_ROOT / "hardware_kb" / "ascend_910c_triton.json").read_text(encoding="utf-8")
    pkg_kb = (
        REPO_ROOT / "src" / "ascend_kernel_forge" / "hardware_kb_data" / "ascend_910c_triton.json"
    ).read_text(encoding="utf-8")
    assert top_kb == pkg_kb

    # SKILL.md exists and documents all 9 rule IDs (v0.9.0 + v0.9.1)
    skill_md = (REPO_ROOT / "skills" / "ascend-910c-triton" / "SKILL.md").read_text(encoding="utf-8")
    for rule_id in (
        "A910C_ATOMIC_OR_LIVELOCK",
        "A910C_INT64_ATOMIC_ADD_LIVELOCK",
        "A910C_TWO_SIDED_MASK_507035",
        "A910C_UNALIGNED_PACK_STRIDE_507035",
        "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
        "ASCEND-UB-OVERFLOW",
        "ASCEND-INT32-LONGCTX",
        "ASCEND-CROSS-CORE-WRITE",
        "ASCEND-SCFIF-UB-YIELD",
    ):
        assert rule_id in skill_md

    # Diagnoser matches BiShengHIR exact bit-level UB overflow error (Ascend/sglang#1238)
    diag_ub = diagnose_failure("ub overflow, requires 2097152 bits while 1572864 bits available!")
    assert diag_ub.has_fatal
    assert any(f.code == "TRITON_UB_OVERFLOW" for f in diag_ub.findings)


# ---------------------------------------------------------------------------
# v0.9.1 Rules: ASCEND-UB-OVERFLOW, ASCEND-INT32-LONGCTX,
#               ASCEND-CROSS-CORE-WRITE, ASCEND-SCFIF-UB-YIELD
# ---------------------------------------------------------------------------


def test_ascend_ub_overflow_qwen36_and_static_tiles():
    # Positive 1: Pre-fix Qwen3.6 `move_cache_dynamic_last_kernel_h_block` (Ascend/sglang#1238)
    qwen36_old = """
import triton
import triton.language as tl

@triton.jit
def move_cache_dynamic_last_kernel_h_block(
    dst_ptr, src_ptr, h_dim, dim_v, dim_k,
    H_BLOCK_SIZE: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr,
):
    h_offsets = tl.arange(0, H_BLOCK_SIZE)
    v_offsets = tl.arange(0, BLOCK_V)
    k_offsets = tl.arange(0, BLOCK_K)
    for h_start in range(0, h_dim, H_BLOCK_SIZE):
        h_real = h_start + h_offsets
        mask = (h_real < h_dim)[:, None, None] & (v_offsets < dim_v)[None, :, None] & (k_offsets < dim_k)[None, None, :]
        linear_offset = h_real[:, None, None] * dim_v * dim_k + v_offsets[None, :, None] * dim_k + k_offsets[None, None, :]
        blk = tl.load(src_ptr + linear_offset, mask=mask, other=0)
        tl.store(dst_ptr + linear_offset, blk, mask=mask)

def launch(dst, src, H, V, K):
    move_cache_dynamic_last_kernel_h_block[(1,)](
        dst, src, H, V, K,
        H_BLOCK_SIZE=2,
        BLOCK_V=triton.next_power_of_2(V),
        BLOCK_K=triton.next_power_of_2(K),
    )
"""
    r_qwen = lint_ascend_triton_source(qwen36_old)
    assert not r_qwen.ok
    assert any(f.rule_id == "ASCEND-UB-OVERFLOW" and "next_power_of_2" in f.message for f in r_qwen.errors)

    # Positive 2: Static known (2, 128, 128) FP32 double-buffered tile in loop (256 KiB > 192 KiB)
    static_3d = """
import triton
import triton.language as tl

@triton.jit
def k_static_3d(src_ptr, dst_ptr, n_iters):
    h = tl.arange(0, 2)
    v = tl.arange(0, 128)
    k = tl.arange(0, 128)
    off = h[:, None, None] * 16384 + v[None, :, None] * 128 + k[None, None, :]
    for _ in range(n_iters):
        x = tl.load(src_ptr + off)
        tl.store(dst_ptr + off, x)
"""
    r_static = lint_ascend_triton_source(static_3d)
    assert not r_static.ok
    assert any(f.rule_id == "ASCEND-UB-OVERFLOW" and "192 KiB" in f.message for f in r_static.errors)

    # Positive 3: Static tl.zeros((4, 128, 128), dtype=tl.float32) = 256 KiB > 192 KiB
    big_zeros = """
import triton
import triton.language as tl

@triton.jit
def k_big_zeros(out_ptr):
    buf = tl.zeros((4, 128, 128), dtype=tl.float32)
    tl.store(out_ptr, tl.sum(buf))
"""
    r_zeros = lint_ascend_triton_source(big_zeros)
    assert not r_zeros.ok and any(f.rule_id == "ASCEND-UB-OVERFLOW" for f in r_zeros.errors)

    # Negative: Fixed Qwen3.6 1D chunked copy + bounded 2D KDA + dynamic unknown 2D shape -> 0 false positives
    safe_ub = """
import triton
import triton.language as tl

@triton.jit
def move_cache_fixed(src_ptr, dst_ptr, total_elems, BLOCK_SIZE: tl.constexpr):
    offs = tl.arange(0, BLOCK_SIZE)
    for off0 in range(0, total_elems, BLOCK_SIZE):
        idx = off0 + offs
        m = idx < total_elems
        x = tl.load(src_ptr + idx, mask=m)
        tl.store(dst_ptr + idx, x, mask=m)

@triton.jit
def kda_2d_fixed(src_ptr, dst_ptr, dim_v, dim_k, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    vr = tl.arange(0, BLOCK_V)
    kr = tl.arange(0, BLOCK_K)
    for vs in range(0, dim_v, BLOCK_V):
        vo = vs + vr
        for ks in range(0, dim_k, BLOCK_K):
            ko = ks + kr
            off = vo[:, None] * dim_k + ko[None, :]
            m = (vo < dim_v)[:, None] & (ko < dim_k)[None, :]
            tl.store(dst_ptr + off, tl.load(src_ptr + off, mask=m), mask=m)

def launch_safe(src, dst, n, v, k):
    move_cache_fixed[(1,)](src, dst, n, BLOCK_SIZE=4096)
    kda_2d_fixed[(1,)](src, dst, v, k, BLOCK_V=64, BLOCK_K=64)
"""
    r_safe = lint_ascend_triton_source(safe_ub, strict=True)
    assert r_safe.ok and len(r_safe.findings) == 0, r_safe.format_text()


def test_ascend_int32_longctx_flagmega_qwen4_and_safe_i64():
    # Positive 1: FlagMega `dsa_paged_attention` `page.to(tl.int32) * 16777216` & `page * cache_stride_0`
    flagmega_old = """
import triton
import triton.language as tl

@triton.jit
def dsa_decode_old(kv_ptr, block_table_ptr, out_ptr, cache_stride_0, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    page = tl.load(block_table_ptr + pid).to(tl.int32)
    base_const = page * 16777216
    base_sym = page * cache_stride_0
    offs = tl.arange(0, BLOCK)
    v1 = tl.load(kv_ptr + base_const + offs)
    v2 = tl.load(kv_ptr + base_sym + offs)
    tl.store(out_ptr + tl.cast(pid, tl.int64) * BLOCK + offs, v1 + v2)
"""
    r_fm = lint_ascend_triton_source(flagmega_old)
    assert not r_fm.ok
    assert len([f for f in r_fm.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]) == 2

    # Positive 2: Pre-fix Qwen4 `prepare_qli_query` chained int32 `(token * PADDED_HEADS + heads) * DIM`
    qwen4_int32 = """
import triton
import triton.language as tl

@triton.jit
def qli_old_i32(q_ptr, out_ptr, num_tokens, rows_per_core, PADDED_HEADS: tl.constexpr, DIM: tl.constexpr):
    ch = tl.arange(0, DIM)
    hs = tl.arange(0, PADDED_HEADS)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            dest_base = token * PADDED_HEADS
            tl.store(out_ptr + (dest_base + hs)[:, None] * DIM + ch[None, :], tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8))
"""
    r_q4 = lint_ascend_triton_source(qwen4_int32)
    assert not r_q4.ok
    assert any(f.rule_id == "ASCEND-INT32-LONGCTX" for f in r_q4.errors)

    # Positive 3: Un-widened `pid * layer_stride` in pointer math
    pid_stride = """
import triton
import triton.language as tl

@triton.jit
def k_pid_stride(x_ptr, out_ptr, layer_stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + pid * layer_stride + offs)
    tl.store(out_ptr + pid * layer_stride + offs, v)
"""
    r_ps = lint_ascend_triton_source(pid_stride)
    assert not r_ps.ok and any(f.rule_id == "ASCEND-INT32-LONGCTX" for f in r_ps.errors)

    # Negative: Promoted `tl.int64` outer index/stride passes cleanly under --strict
    safe_i64 = """
import triton
import triton.language as tl

@triton.jit
def dsa_decode_fixed(kv_ptr, block_table_ptr, out_ptr, cache_stride_0, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    page = tl.load(block_table_ptr + pid).to(tl.int64)
    base = page * tl.cast(cache_stride_0, tl.int64)
    offs = tl.arange(0, BLOCK)
    v = tl.load(kv_ptr + base + offs)
    tl.store(out_ptr + pid * BLOCK + offs, v)
"""
    r_ok = lint_ascend_triton_source(safe_i64, strict=True)
    assert r_ok.ok and len(r_ok.findings) == 0, r_ok.format_text()


def test_ascend_cross_core_write_qwen4_and_contiguous_32b_fix():
    # Positive 1: Strided cross-AIV sub-32B FP16 vector write (8 * 2B = 16B < 32B)
    sub32_strided = """
import triton
import triton.language as tl

@triton.jit
def bad_sub32_store(scales_ptr, num_tokens, rows_per_core):
    hs = tl.arange(0, 8)
    ones = tl.full((8,), 1.0, dtype=tl.float16)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            base = tl.cast(token, tl.int64) * 8
            tl.store(scales_ptr + base + hs, ones)
"""
    r_sub = lint_ascend_triton_source(sub32_strided)
    assert not r_sub.ok
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and "16 bytes" in f.message for f in r_sub.errors)

    # Positive 2: Pre-fix Qwen4 `HEAD_TILES = (4, 8, ...)` + redundant unmasked/masked double write
    qwen4_double = """
import triton
import triton.language as tl

QLI_V2_HEAD_TILES = (4, 8, 16, 32, 64)

@triton.jit
def bad_qwen4_store(out_ptr, scales_ptr, num_tokens, rows_per_core, HEADS: tl.constexpr, PADDED_HEADS: tl.constexpr, DIM: tl.constexpr):
    hs = tl.arange(0, PADDED_HEADS)
    ch = tl.arange(0, DIM)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            base = tl.cast(token, tl.int64) * PADDED_HEADS
            if HEADS < PADDED_HEADS:
                tl.store(out_ptr + base * DIM + hs[:, None] * DIM + ch[None, :], tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8))
            tl.store(scales_ptr + base + hs, tl.full((PADDED_HEADS,), 1.0, dtype=tl.float16))
            active = hs < HEADS
            tl.store(out_ptr + base * DIM + hs[:, None] * DIM + ch[None, :], tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8), mask=active[:, None])
"""
    r_q4 = lint_ascend_triton_source(qwen4_double)
    assert not r_q4.ok
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and f.severity == "error" for f in r_q4.findings)
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and f.severity == "warning" for f in r_q4.findings)

    # Negative: Contiguous 32B-aligned group partitioning + single unmasked store + scalar scale store pass
    safe_group = """
import triton
import triton.language as tl

QLI_V2_HEAD_TILES = (4, 8, 16, 32, 64)

@triton.jit
def good_qwen4_store(scales_ptr, num_tasks, num_groups, HEAD_BLOCK: tl.constexpr, TASKS_PER_GROUP: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    base_groups = num_groups // num_progs
    extra_groups = num_groups % num_progs
    start_group = pid * base_groups + tl.where(pid < extra_groups, pid, extra_groups)
    group_count = base_groups + tl.where(pid < extra_groups, 1, 0)
    start_task = start_group * TASKS_PER_GROUP
    end_task = tl.minimum((start_group + group_count) * TASKS_PER_GROUP, num_tasks)
    hs = tl.arange(0, HEAD_BLOCK)
    ones = tl.full((HEAD_BLOCK,), 1.0, dtype=tl.float16)
    for task in range(start_task, end_task):
        base = tl.cast(task, tl.int64) * HEAD_BLOCK
        tl.store(scales_ptr + base + hs, ones)

@triton.jit
def good_scalar_scale_store(x_ptr, out_ptr, scale_ptr, num_rows, stride_r, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    stride_i64 = tl.cast(stride_r, tl.int64)
    for row_id in range(pid, num_rows, num_progs):
        row_i64 = tl.cast(row_id, tl.int64)
        offs = tl.arange(0, BLOCK_K)
        vals = tl.load(x_ptr + row_i64 * stride_i64 + offs).to(tl.float32)
        tl.store(out_ptr + row_i64 * stride_i64 + offs, vals.to(tl.int8))
        tl.store(scale_ptr + row_i64, tl.max(tl.abs(vals), axis=0))
"""
    r_ok = lint_ascend_triton_source(safe_group, strict=True)
    assert r_ok.ok and len(r_ok.findings) == 0, r_ok.format_text()


def test_ascend_scfif_ub_yield_s1_fused_8k_and_branchless_fix():
    # Positive: Live 910C `S1_fused_8k` bug — runtime `if is_random: logits = logits / temp` inside nested loop (error!)
    s1_buggy = """
import triton
import triton.language as tl

_COARSE_BLOCK_SIZE = 8192

@triton.jit
def s1_fused_8k_buggy(logits_ptr, temp_ptr, num_tokens, num_blocks, COARSE_BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    for tok in tl.range(pid, num_tokens, n_progs):
        temp = tl.load(temp_ptr + tok).to(tl.float32)
        is_random = temp != 0.0
        for b in tl.range(0, num_blocks):
            offs = tl.arange(0, COARSE_BLOCK_SIZE)
            logits = tl.load(logits_ptr + tok * 65536 + b * COARSE_BLOCK_SIZE + offs).to(tl.float32)
            if is_random:
                logits = logits / temp
            tl.max(logits, axis=0)

def launch(l, t):
    s1_fused_8k_buggy[(1,)](l, t, 4, 8, COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE)
"""
    r_bug = lint_ascend_triton_source(s1_buggy)
    assert not r_bug.ok
    assert any(f.rule_id == "ASCEND-SCFIF-UB-YIELD" and f.severity == "error" for f in r_bug.findings)

    # Negative: Fixed branchless `safe_temp = tl.where(is_random, temp, 1.0)` under compile-time `APPLY_TEMPERATURE`
    s1_fixed = """
import triton
import triton.language as tl

_COARSE_BLOCK_SIZE = 8192

@triton.jit
def s1_fused_8k_fixed(
    logits_ptr, temp_ptr, num_tokens, num_blocks,
    APPLY_TEMPERATURE: tl.constexpr, COARSE_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    for tok in tl.range(pid, num_tokens, n_progs):
        temp = tl.load(temp_ptr + tok).to(tl.float32)
        is_random = temp != 0.0
        for b in tl.range(0, num_blocks):
            offs = tl.arange(0, COARSE_BLOCK_SIZE)
            logits = tl.load(logits_ptr + tok * 65536 + b * COARSE_BLOCK_SIZE + offs).to(tl.float32)
            if APPLY_TEMPERATURE:
                safe_temp = tl.where(is_random, temp, 1.0)
                logits = logits / safe_temp
            tl.max(logits, axis=0)

def launch(l, t):
    s1_fixed = s1_fused_8k_fixed[(1,)](l, t, 4, 8, APPLY_TEMPERATURE=True, COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE)
    return s1_fixed
"""
    r_fix = lint_ascend_triton_source(s1_fixed, strict=True)
    assert r_fix.ok and len(r_fix.findings) == 0, r_fix.format_text()


def test_v091_red_team_p0_p1_p2_regressions():
    # P0-1: Canonical 2D row-wise Softmax kernel MUST pass cleanly under --strict (0 errors, 0 warnings)
    softmax_2d = """
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
    tl.store(output_ptr + row_idx * output_row_stride + col_offsets, row, mask=mask)
"""
    r_sm = lint_ascend_triton_source(softmax_2d, strict=True)
    assert r_sm.ok and len(r_sm.findings) == 0, r_sm.format_text()

    # P0-2: Inline `tl.load(block_table_ptr + pid).to(tl.int32) * cache_stride_0` MUST be caught
    dsa_inline = """
import triton
import triton.language as tl

@triton.jit
def dsa_inline(kv_ptr, block_table_ptr, out_ptr, cache_stride_0, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = tl.load(block_table_ptr + pid).to(tl.int32) * cache_stride_0
    offs = tl.arange(0, BLOCK)
    v = tl.load(kv_ptr + base + offs)
    tl.store(out_ptr + tl.cast(pid, tl.int64) * BLOCK + offs, v)
"""
    r_di = lint_ascend_triton_source(dsa_inline)
    assert not r_di.ok and any(f.rule_id == "ASCEND-INT32-LONGCTX" for f in r_di.errors), r_di.format_text()

    # P0-3 + P1-6: `ASCEND-SCFIF-UB-YIELD` across `tl.exp`, `-x`, `tl.clamp`, `AugAssign`, tuple-unpack, `AnnAssign`,
    # plus NO false positive on module-level bool constants or `.value` constexpr attributes!
    scfif_evasions = """
import triton
import triton.language as tl

USE_SCALE = True

@triton.jit
def k_scfif_cases(x_ptr, is_rand, N, APPLY_TEMP: tl.constexpr, BLOCK: tl.constexpr = 8192):
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs, mask=offs < N).to(tl.float32)
    w = tl.exp(-tl.clamp(x, -10.0, 10.0))
    if USE_SCALE:
        x = x * 2.0
    if APPLY_TEMP.value:
        x = x + 1.0
    if is_rand:
        w /= 2.0
    if is_rand:
        w, x = w * 0.5, x + 0.5
    tl.store(x_ptr + offs, w + x, mask=offs < N)
"""
    r_sc = lint_ascend_triton_source(scfif_evasions)
    scfif_lines = [f.line for f in r_sc.findings if f.rule_id == "ASCEND-SCFIF-UB-YIELD"]
    # Must NOT fire on `USE_SCALE` or `APPLY_TEMP.value`, MUST fire on `w /= 2.0` and `w, x = ...`
    assert len(scfif_lines) == 3, r_sc.format_text()  # w /= 2.0 + w and x in tuple unpack

    # P1-1 (a, b, c): Inline chained Qwen4 product, arbitrary offset var name, and AugAssign
    int32_bypasses = """
import triton
import triton.language as tl

@triton.jit
def k_bypasses(x_ptr, out_ptr, num_tokens, rows_per_core, layer_stride, PADDED_HEADS: tl.constexpr, DIM: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * layer_stride
    offs = tl.arange(0, DIM)
    hs = tl.arange(0, PADDED_HEADS)
    v = tl.load(x_ptr + row_start + offs)
    acc_off = 0
    acc_off += pid * layer_stride
    v2 = tl.load(x_ptr + acc_off + offs)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            tl.store(out_ptr + (token * PADDED_HEADS + hs)[:, None] * DIM + offs[None, :], tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8))
    tl.store(out_ptr + tl.cast(pid, tl.int64) * DIM + offs, v + v2)
"""
    r_bp = lint_ascend_triton_source(int32_bypasses)
    i32_errs = [f for f in r_bp.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]
    assert len(i32_errs) >= 3, r_bp.format_text()

    # P1-2: Sound `if/else` branch narrowing (`page` narrowed to int32 on one branch MUST be caught!)
    branch_narrow = """
import triton
import triton.language as tl

@triton.jit
def k_branch_narrow(kv_ptr, block_table_ptr, cond, cache_stride_0, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    page = tl.load(block_table_ptr + pid).to(tl.int64)
    if cond:
        page = page.to(tl.int32)
    base = page * cache_stride_0
    offs = tl.arange(0, BLOCK)
    tl.store(kv_ptr + base + offs, tl.zeros((BLOCK,), dtype=tl.float32))
"""
    r_bn = lint_ascend_triton_source(branch_narrow)
    assert not r_bn.ok and any(f.rule_id == "ASCEND-INT32-LONGCTX" for f in r_bn.errors), r_bn.format_text()

    # P1-3: Disjoint shifted stores + mutually exclusive if/else stores pass; pointer-alias double-write caught
    disjoint_stores = """
import triton
import triton.language as tl

@triton.jit
def k_split_write(out_ptr, x_ptr, N, has_full, rem, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    if has_full:
        tl.store(out_ptr + pid * 2 * BLOCK + offs, tl.load(x_ptr + offs))
    if rem > 0:
        tl.store(out_ptr + pid * 2 * BLOCK + BLOCK + offs, tl.load(x_ptr + BLOCK + offs), mask=offs < rem)

@triton.jit
def k_if_else_store(out_ptr, x_ptr, cond, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    if cond:
        tl.store(out_ptr + pid * BLOCK + offs, tl.load(x_ptr + offs))
    else:
        tl.store(out_ptr + pid * BLOCK + offs, tl.load(x_ptr + offs), mask=offs < N)
"""
    r_dj = lint_ascend_triton_source(disjoint_stores, strict=True)
    assert r_dj.ok and len(r_dj.findings) == 0, r_dj.format_text()

    alias_double = """
import triton
import triton.language as tl

@triton.jit
def k_alias_double(out_ptr, num_tokens, rows_per_core, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for offset in range(rows_per_core):
        tok = tl.program_id(0) + offset * tl.num_programs(0)
        if tok < num_tokens:
            base = tl.cast(tok, tl.int64) * BLOCK
            p0 = out_ptr + base
            tl.store(p0 + offs, tl.zeros((BLOCK,), dtype=tl.float32))
            tl.store(out_ptr + base + offs, tl.full((BLOCK,), 1.0, dtype=tl.float32), mask=offs < 32)
"""
    r_ad = lint_ascend_triton_source(alias_double)
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and f.severity == "warning" for f in r_ad.findings), r_ad.format_text()

    # P1-4: Sub-32B `int8` store inferred from host `torch.empty(..., dtype=torch.int8)` (16B < 32B)
    host_i8_sub32 = """
import torch
import triton
import triton.language as tl

@triton.jit
def copy_sub32_i8(src_ptr, dst_ptr, num_tokens, rows_per_core):
    offs = tl.arange(0, 16)
    for offset in range(rows_per_core):
        tok = tl.program_id(0) + offset * tl.num_programs(0)
        if tok < num_tokens:
            base = tl.cast(tok, tl.int64) * 16
            x = tl.load(src_ptr + base + offs)
            tl.store(dst_ptr + base + offs, x)

def launch(src, n):
    dst = torch.empty((n, 16), dtype=torch.int8, device=src.device)
    copy_sub32_i8[(4,)](src, dst, n, 1)
    return dst
"""
    r_i8 = lint_ascend_triton_source(host_i8_sub32)
    assert not r_i8.ok and any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and "16 bytes" in f.message for f in r_i8.errors), r_i8.format_text()

    # P1-5: `@triton.autotune`, cross-call pair non-mixing, `tl.expand_dims`, and 2D `[:, :, None]`
    autotune_and_cross_call = """
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"H_BLOCK": 2, "BLOCK_V": 32, "BLOCK_K": 32}, num_warps=4),
    ],
    key=["N"],
)
@triton.jit
def safe_autotuned_3d(src_ptr, dst_ptr, N, H_BLOCK: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_K: tl.constexpr):
    h = tl.arange(0, H_BLOCK)
    v = tl.arange(0, BLOCK_V)
    k = tl.arange(0, BLOCK_K)
    for i in range(N):
        off = h[:, None, None] * (BLOCK_V * BLOCK_K) + v[None, :, None] * BLOCK_K + k[None, None, :]
        x = tl.load(src_ptr + off)
        tl.store(dst_ptr + off, x)

@triton.jit
def safe_two_call_2d(src_ptr, dst_ptr, BM: tl.constexpr, BN: tl.constexpr):
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    x = tl.load(src_ptr + r[:, None] * BN + c[None, :])
    tl.store(dst_ptr + r[:, None] * BN + c[None, :], x)

def launch_safe(s, d):
    safe_two_call_2d[(1,)](s, d, BM=256, BN=64)
    safe_two_call_2d[(1,)](s, d, BM=64, BN=256)
"""
    r_at = lint_ascend_triton_source(autotune_and_cross_call, strict=True)
    assert r_at.ok and len(r_at.findings) == 0, r_at.format_text()

    expand_dims_3d_overflow = """
import triton
import triton.language as tl

@triton.jit
def bad_expand_dims(src_ptr, dst_ptr, N, H: tl.constexpr = 2, V: tl.constexpr = 128, K: tl.constexpr = 128):
    h = tl.expand_dims(tl.expand_dims(tl.arange(0, H), 1), 2)
    vk = tl.arange(0, V)[:, None] * K + tl.arange(0, K)[None, :]
    vk3 = vk[None, :, :]
    for i in range(N):
        x = tl.load(src_ptr + h * (V * K) + vk3)
        tl.store(dst_ptr + h * (V * K) + vk3, x)
"""
    r_ed = lint_ascend_triton_source(expand_dims_3d_overflow)
    assert not r_ed.ok and any(f.rule_id == "ASCEND-UB-OVERFLOW" for f in r_ed.errors), r_ed.format_text()

    # P2-1: `diagnoser.py` deduplicates subsumed generic codes & handles non-1572864 UB limits
    d_ub = diagnose_failure("ub overflow, requires 2097152 bits while 1572864 bits available!")
    assert [f.code for f in d_ub.findings] == ["TRITON_UB_OVERFLOW"], [f.code for f in d_ub.findings]
    d_ub2 = diagnose_failure("ub overflow, requires 3000000 bits while 2097152 bits available!")
    assert [f.code for f in d_ub2.findings] == ["TRITON_UB_OVERFLOW"], [f.code for f in d_ub2.findings]
    d_507 = diagnose_failure("EZ9999: vec error info: 0xd000000fb errcode:(0, 0x10000, 0) 507035 ADDR_MISALIGN")
    assert [f.code for f in d_507.findings] == ["A910C_ADDR_MISALIGN_507035"], [f.code for f in d_507.findings]


def test_v092_autotune_false_positives_and_upstream_true_positives():
    # FP-1 + FP-2 (sgl-kernel-npu `rmsnorm_split.py:67,75,154`):
    # Multi-config `@triton.autotune` sweeps containing valid UB-safe (<= 192 KiB) configs AND
    # valid >= 32B contiguous column write configs MUST pass `--strict` with 0 errors and 0 warnings!
    rmsnorm_split_mirror = """
import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"block_l": 256, "block_c": 256}),
        triton.Config({"block_l": 128, "block_c": 256}),
        triton.Config({"block_l": 128, "block_c": 128}),
        triton.Config({"block_l": 64, "block_c": 128}),
        triton.Config({"block_l": 64, "block_c": 64}),
        triton.Config({"block_l": 32, "block_c": 32}),
    ],
    key=["num_tokens", "hidden_size"],
)
@triton.jit
def fused_rsqrt_mul_kernel(
    x_ptr, variance_ptr, weight_ptr, eps, output_ptr,
    num_tokens, hidden_size,
    block_l: tl.constexpr, block_c: tl.constexpr, kernel_num: tl.constexpr,
):
    pid = tl.program_id(0)
    row_tasks = tl.cdiv(num_tokens, block_l)
    col_tasks = tl.cdiv(hidden_size, block_c)
    total_tasks = row_tasks * col_tasks
    for task_id in range(pid, total_tasks, kernel_num):
        row_pid = task_id // col_tasks
        col_pid = task_id % col_tasks
        token_offsets = row_pid * block_l + tl.arange(0, block_l)
        dim_offsets = col_pid * block_c + tl.arange(0, block_c)
        offset = token_offsets[:, None] * hidden_size + dim_offsets[None, :]
        mask = (token_offsets < num_tokens)[:, None] & (dim_offsets < hidden_size)[None, :]
        x = tl.load(x_ptr + offset, mask=mask, other=0.0)
        variance = tl.load(variance_ptr + token_offsets[:, None], mask=(token_offsets < num_tokens)[:, None], other=0.0)
        weight = tl.load(weight_ptr + dim_offsets, mask=dim_offsets < hidden_size, other=0.0)
        output = x * tl.math.rsqrt(variance + eps) * weight
        tl.store(output_ptr + offset, output, mask=mask)

@triton.autotune(
    configs=[
        triton.Config({"block_l": 96}),
        triton.Config({"block_l": 64}),
        triton.Config({"block_l": 32}),
        triton.Config({"block_l": 16}),
        triton.Config({"block_l": 8}),
        triton.Config({"block_l": 4}),
        triton.Config({"block_l": 2}),
        triton.Config({"block_l": 1}),
    ],
    key=["num_tokens"],
)
@triton.jit
def fused_variance_kernel(
    x_ptr, output_ptr, num_tokens,
    hidden_size: tl.constexpr, block_l: tl.constexpr, kernel_num: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tasks = tl.cdiv(num_tokens, block_l)
    for task_id in range(pid, total_tasks, kernel_num):
        token_offsets = task_id * block_l + tl.arange(0, block_l)
        dim_offsets = tl.arange(0, hidden_size)
        offset = token_offsets[:, None] * hidden_size + dim_offsets[None, :]
        mask_out = token_offsets[:, None] < num_tokens
        mask = mask_out & (dim_offsets[None, :] < hidden_size)
        x = tl.load(x_ptr + offset, mask=mask, other=0.0)
        variance = tl.sum(x * x, axis=1) / hidden_size
        tl.store(output_ptr + token_offsets[:, None], variance[:, None], mask=mask_out)
"""
    r_rms = lint_ascend_triton_source(rmsnorm_split_mirror, strict=True)
    assert r_rms.ok and len(r_rms.findings) == 0, r_rms.format_text()

    # Negative-check on broken autotune: when EVERY autotune config overflows UB OR EVERY autotune config
    # writes < 32B across strided cores, BOTH MUST still be caught as errors!
    broken_autotune = """
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BM": 256, "BN": 256}),
        triton.Config({"BM": 256, "BN": 512}),
    ],
    key=["N"],
)
@triton.jit
def all_overflow_autotune(x_ptr, out_ptr, N, BM: tl.constexpr, BN: tl.constexpr):
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    for i in range(N):
        x = tl.load(x_ptr + r[:, None] * BN + c[None, :]).to(tl.float32)
        tl.store(out_ptr + r[:, None] * BN + c[None, :], x)

@triton.autotune(
    configs=[
        triton.Config({"H": 4}),
        triton.Config({"H": 8}),
    ],
    key=["N"],
)
@triton.jit
def all_sub32_autotune(out_ptr, N, rows_per_core, H: tl.constexpr):
    hs = tl.arange(0, H)
    vals = tl.full((H,), 1.0, dtype=tl.float16)
    for offset in range(rows_per_core):
        tok = tl.program_id(0) + offset * tl.num_programs(0)
        if tok < N:
            tl.store(out_ptr + tl.cast(tok, tl.int64) * H + hs, vals)
"""
    r_ba = lint_ascend_triton_source(broken_autotune)
    assert any(f.rule_id == "ASCEND-UB-OVERFLOW" and f.severity == "error" for f in r_ba.findings), r_ba.format_text()
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and f.severity == "error" for f in r_ba.findings), r_ba.format_text()

    # Upstream real true-positive preservation mirrors:
    # (1) FlagGems `_ascend/ops/scatter_add.py`: int64 vector scatter offset in `tl.atomic_add`
    # (2) sgl-kernel-npu `sinks_attention.py` / `causal_conv1d_update.py`: two-sided range mask `507035`
    # (3) FlagGems `_ascend/ops/groupnorm.py`: autotuned `BLOCK_SUB_HW_SIZE=16384` runtime `scf.if` 64 KiB yield
    upstream_tps = """
import triton
import triton.language as tl

@triton.jit
def scatter_add_i64_tp(out_ptr, idx_ptr, src_ptr, n, BLOCK: tl.constexpr = 256):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    dst_off = tl.zeros([BLOCK], dtype=tl.int64) + tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    val = tl.load(src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.atomic_add(out_ptr + dst_off, val, mask=mask)

@triton.jit
def two_sided_conv_tp(x_ptr, out_ptr, lo, hi, BLOCK: tl.constexpr = 128):
    idx = tl.arange(0, BLOCK)
    m = (idx >= lo) & (idx < hi)
    v = tl.load(x_ptr + idx, mask=m, other=0.0)
    tl.store(out_ptr + idx, v, mask=m)

@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SUB_HW_SIZE": 32}),
        triton.Config({"BLOCK_SUB_HW_SIZE": 8192}),
        triton.Config({"BLOCK_SUB_HW_SIZE": 16384}),
    ],
    key=["HW"],
)
@triton.jit
def groupnorm_scfif_tp(X, Y, HW, group_size, C, BLOCK_GROUP: tl.constexpr, BLOCK_SUB_HW_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    for hw_start in range(0, HW, BLOCK_SUB_HW_SIZE):
        hw_offsets = hw_start + tl.arange(0, BLOCK_SUB_HW_SIZE)
        hw_mask = hw_offsets < HW
        for c_idx in range(BLOCK_GROUP):
            if c_idx < group_size:
                base_offset = pid * HW + hw_offsets
                X_vals = tl.load(X + base_offset, mask=hw_mask, other=0.0).to(tl.float32)
                tl.store(Y + base_offset, X_vals, mask=hw_mask)
            if c_idx < C:
                base_offset = pid * HW + hw_offsets
                X_vals = tl.load(X + base_offset, mask=hw_mask, other=0.0).to(tl.float32)
                tl.store(Y + base_offset, X_vals, mask=hw_mask)
"""
    r_tp = lint_ascend_triton_source(upstream_tps)
    tp_rules = {f.rule_id for f in r_tp.errors}
    assert "A910C_INT64_ATOMIC_ADD_LIVELOCK" in tp_rules, r_tp.format_text()
    assert "A910C_TWO_SIDED_MASK_507035" in tp_rules, r_tp.format_text()
    assert "ASCEND-SCFIF-UB-YIELD" in tp_rules, r_tp.format_text()

    # P2-2: Default-only call site using unsafe default `BLOCK=4` (8B < 32B) MUST NOT be masked by another
    # call site passing `BLOCK=64`, and positional constant launch args MUST be resolved!
    default_and_pos = """
import triton
import triton.language as tl

@triton.jit
def k_def4(out_ptr, N, rows_per_core, BLOCK: tl.constexpr = 4):
    hs = tl.arange(0, BLOCK)
    vals = tl.full((BLOCK,), 1.0, dtype=tl.float16)
    for offset in range(rows_per_core):
        tok = tl.program_id(0) + offset * tl.num_programs(0)
        if tok < N:
            tl.store(out_ptr + tl.cast(tok, tl.int64) * BLOCK + hs, vals)

@triton.jit
def k_pos_ub(x_ptr, out_ptr, N, BM: tl.constexpr, BN: tl.constexpr):
    r = tl.arange(0, BM)
    c = tl.arange(0, BN)
    for i in range(N):
        x = tl.load(x_ptr + r[:, None] * BN + c[None, :]).to(tl.float32)
        tl.store(out_ptr + r[:, None] * BN + c[None, :], x)

def launch_both(x, out, n):
    k_def4[(4,)](out, n, 1)
    k_def4[(4,)](out, n, 1, BLOCK=64)
    k_pos_ub[(4,)](x, out, n, 256, 256)
"""
    r_dp = lint_ascend_triton_source(default_and_pos)
    dp_rules = {f.rule_id for f in r_dp.errors}
    assert "ASCEND-CROSS-CORE-WRITE" in dp_rules, r_dp.format_text()
    assert "ASCEND-UB-OVERFLOW" in dp_rules, r_dp.format_text()


def test_v093_industrial_precision_cube_dot_heuristics_and_longctx():
    # 1. Cube `tl.dot` operands/accumulators live on AIC 512 KiB L1 / 256 KiB L0C (NOT 192 KiB AIV UB);
    #    degenerate size-1 3D tiles `(1, H, D)` and RoPE `(H, D // 2, 2)` `tl.split`/`tl.join` pairs must NOT FP.
    clean_cube_and_rope = """
import triton
import triton.language as tl

@triton.jit
def cube_gemm_kernel(a_ptr, b_ptr, c_ptr, N, K, BM: tl.constexpr = 256, BN: tl.constexpr = 256, BK: tl.constexpr = 64):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)

@triton.jit
def rope_pair_and_unit3d_kernel(q_ptr, out_ptr, cos_ptr, sin_ptr, N, H: tl.constexpr, pad_rope_dim: tl.constexpr):
    heads = tl.arange(0, H)
    t = tl.arange(0, 1)
    d = tl.arange(0, pad_rope_dim)
    for i in range(N):
        off_unit = t[:, None, None] * (H * pad_rope_dim) + heads[None, :, None] * pad_rope_dim + d[None, None, :]
        q0 = tl.load(q_ptr + off_unit)
        tl.store(out_ptr + off_unit, q0)
        pair_off = heads[:, None, None] * pad_rope_dim + (2 * tl.arange(0, pad_rope_dim // 2)[None, :, None]) + tl.arange(0, 2)[None, None, :]
        qt = tl.load(q_ptr + pair_off)
        q1, q2 = tl.split(qt)
        tl.store(out_ptr + pair_off, tl.join(q1, q2))
"""
    r_cr = lint_ascend_triton_source(clean_cube_and_rope, strict=True)
    assert r_cr.ok and len(r_cr.findings) == 0, r_cr.format_text()

    # 2. `tl.arange(0, 1)` 1-element scalar store idiom & `@triton.heuristics` default `ROWS = 1` must NOT FP
    clean_scalar_and_heuristics = """
import triton
import triton.language as tl

@triton.jit
def scalar_arange1_store(x_ptr, out_ptr, M, N, BK: tl.constexpr = 64):
    pid = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BK)
    x = tl.load(x_ptr + pid * N + cols, mask=cols < N, other=0.0).to(tl.float32)
    s1 = tl.sum(tl.expand_dims(x, 0), axis=1)
    tl.store(out_ptr + pid + tl.arange(0, 1), s1)

@triton.heuristics({"ROWS": lambda args: 32})
@triton.jit
def heuristics_prod_kernel(x_ptr, out_ptr, M, N, TILE_N: tl.constexpr = 64, ROWS: tl.constexpr = 1):
    pid = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64) * ROWS
    row_base = pid * ROWS
    rids = tl.arange(0, ROWS)
    while row_base < M:
        r1 = row_base + rids
        tl.store(out_ptr + r1, tl.zeros((ROWS,), dtype=tl.float32), mask=r1 < M)
        row_base += step
"""
    r_sh = lint_ascend_triton_source(clean_scalar_and_heuristics, strict=True)
    assert r_sh.ok and len(r_sh.findings) == 0, r_sh.format_text()

    # 3. Small metadata strides (`stride_sl`, `stride_state_indices`, `stride_l_b`, `stride_v_head`),
    #    1D tile-step products (`pid * BLOCK * UNROLL`, `ih0 = pid_h * TILE_H; ih0 * Wi`), and
    #    `tl.make_block_ptr(..., offsets=(0, pos * step), ...)` must NOT FP `ASCEND-INT32-LONGCTX`,
    #    while real cast-after-overflow `((boh * H + i_h) * K * V).to(tl.int64)` & `page_loc * stride_buf_knbs` MUST fire!
    clean_int32_metadata = """
import triton
import triton.language as tl

@triton.jit
def clean_meta_and_tile_step(
    seq_lens_ptr, lse_ptr, state_indices_ptr, x_ptr, out_ptr,
    stride_sl, stride_l_b, stride_state_indices, stride_v_head,
    Wi, per_core, BLOCK: tl.constexpr = 128, TILE_H: tl.constexpr = 16, UNROLL: tl.constexpr = 4,
):
    pid = tl.program_id(0)
    pid_h = tl.program_id(1)
    sl = tl.load(seq_lens_ptr + pid * stride_sl)
    lse = tl.load(lse_ptr + pid * stride_l_b)
    si = tl.load(state_indices_ptr + pid * stride_state_indices)
    vh = tl.load(x_ptr + pid_h * stride_v_head)
    ih0 = pid_h * TILE_H
    first = pid * per_core
    offs = tl.arange(0, BLOCK)
    v1 = tl.load(x_ptr + (pid * BLOCK) * UNROLL + offs)
    v2 = tl.load(x_ptr + ih0 * Wi + offs)
    v3 = tl.load(x_ptr + first * BLOCK + offs)
    bp = tl.make_block_ptr(out_ptr, (Wi, BLOCK), (BLOCK, 1), (0, first * BLOCK), (16, BLOCK), (1, 0))
    tl.store(bp, tl.zeros((16, BLOCK), dtype=tl.float32))
    tl.store(out_ptr + tl.cast(pid, tl.int64) * BLOCK + offs, v1 + v2 + v3 + sl + lse + si + vh)
"""
    r_cm = lint_ascend_triton_source(clean_int32_metadata, strict=True)
    assert r_cm.ok and len(r_cm.findings) == 0, r_cm.format_text()

    real_cast_after_overflow = """
import triton
import triton.language as tl

@triton.jit
def kda_cast_after_overflow(h_ptr, block_table, kv_ptr, stride_buf_knbs, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr):
    boh = tl.program_id(0)
    i_h = tl.program_id(1)
    # Bug 1: `.to(tl.int64)` applied AFTER inner int32 multiplication already overflowed!
    h_ptr += ((boh * H + i_h) * K * V).to(tl.int64)
    # Bug 2: scalar block_table load multiplied by KV pool stride without int64 cast!
    page_loc = tl.load(block_table + boh)
    offs = tl.arange(0, 64)
    v = tl.load(kv_ptr + page_loc * stride_buf_knbs + offs)
    tl.store(h_ptr + offs, v)
"""
    r_co = lint_ascend_triton_source(real_cast_after_overflow)
    i32_errs = [f for f in r_co.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]
    assert len(i32_errs) >= 2, r_co.format_text()


def test_v093_redteam_adversarial_bypasses():
    # P0-1a: `NUM_BLOCK` (`lightning_attn.py` pattern), `HEAD_BLOCK`, `BLOCK_SIZE`, `BLOCK_DIM` MUST fire `ASCEND-INT32-LONGCTX`
    block_axis_overflows = """
import triton
import triton.language as tl

@triton.jit
def lightning_num_block(kv_ptr, off_bh, NUM_BLOCK, d: tl.constexpr = 64, e: tl.constexpr = 64):
    bh = tl.program_id(0)
    kv_offset = bh * NUM_BLOCK * d * e
    tl.store(kv_ptr + kv_offset + tl.arange(0, 64), tl.zeros((64,), dtype=tl.float32))

@triton.jit
def qwen4_head_block(out_ptr, DIM: tl.constexpr = 128, HEAD_BLOCK: tl.constexpr = 16):
    token = tl.program_id(0)
    hs = tl.arange(0, HEAD_BLOCK)
    ds = tl.arange(0, DIM)
    dest_base = token * HEAD_BLOCK
    tl.store(out_ptr + (dest_base + hs)[:, None] * DIM + ds[None, :], tl.zeros((HEAD_BLOCK, DIM), dtype=tl.float16))

@triton.jit
def paged_block_size(k_ptr, k_head_num, BLOCK_SIZE: tl.constexpr = 16, D: tl.constexpr = 128):
    block_idx = tl.program_id(0)
    offset_k = block_idx * BLOCK_SIZE * k_head_num * D
    tl.store(k_ptr + offset_k + tl.arange(0, D), tl.zeros((D,), dtype=tl.float16))

@triton.jit
def tail_block_dim(out_ptr, PADDED_HEADS: tl.constexpr = 16, BLOCK_DIM: tl.constexpr = 128):
    token = tl.program_id(0)
    off = (token * PADDED_HEADS) * BLOCK_DIM
    tl.store(out_ptr + off + tl.arange(0, BLOCK_DIM), tl.zeros((BLOCK_DIM,), dtype=tl.float16))
"""
    r_blk = lint_ascend_triton_source(block_axis_overflows)
    blk_hits = [f for f in r_blk.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]
    assert len(blk_hits) >= 4, r_blk.format_text()

    # P0-2: `stride_slot` and `stride_l_cache` MUST NOT be shadowed by `stride_sl` / `stride_l_`
    slot_stride_src = """
import triton
import triton.language as tl

@triton.jit
def k_slot_stride(block_table, cache_ptr, out_ptr, stride_slot, stride_l_cache):
    token = tl.program_id(0)
    page_loc = tl.load(block_table + token)
    offs = tl.arange(0, 128)
    v1 = tl.load(cache_ptr + page_loc * stride_slot + offs)
    v2 = tl.load(cache_ptr + token * stride_l_cache + offs)
    tl.store(out_ptr + tl.cast(token, tl.int64) * 128 + offs, v1 + v2)
"""
    r_slot = lint_ascend_triton_source(slot_stride_src)
    slot_hits = [f for f in r_slot.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]
    assert len(slot_hits) >= 2, r_slot.format_text()

    # P1-1a: Variable reassignment before `tl.dot` MUST NOT silence earlier unrelated vector UB load!
    # P1-1b: Post-dot vector epilogue (`acc = acc * scale` and `acc *= scale`) MUST invalidate Fixpipe L0C->GM exemption!
    dot_bypasses = """
import triton
import triton.language as tl

@triton.jit
def mix_reassign_bypass(x_ptr, a_ptr, b_ptr, out_ptr, N, K):
    h = tl.arange(0, 2)
    v = tl.arange(0, 128)
    k = tl.arange(0, 128)
    for i in range(N):
        x = tl.load(x_ptr + h[:, None, None] * 16384 + v[None, :, None] * 128 + k[None, None, :])
        s = tl.sum(x)
        tl.store(out_ptr + tl.cast(i, tl.int64), s)
    rm = tl.arange(0, 64)
    rk = tl.arange(0, 64)
    x = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * 64 + rm[None, :])
    acc = tl.dot(x, b)
    tl.store(out_ptr + rm[:, None] * 64 + rm[None, :], acc)

@triton.jit
def post_dot_epilogue_bypass(a_ptr, b_ptr, c_ptr, N, K, scale):
    rm = tl.arange(0, 256)
    rn = tl.arange(0, 256)
    rk = tl.arange(0, 64)
    acc = tl.zeros((256, 256), dtype=tl.float32)
    for k in range(0, K, 64):
        a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    acc = acc * scale
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)

@triton.jit
def post_dot_augassign_bypass(a_ptr, b_ptr, c_ptr, N, K, scale):
    rm = tl.arange(0, 256)
    rn = tl.arange(0, 256)
    rk = tl.arange(0, 64)
    acc = tl.zeros((256, 256), dtype=tl.float32)
    for k in range(0, K, 64):
        a = tl.load(a_ptr + rm[:, None] * K + (k + rk)[None, :])
        b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :])
        acc += tl.dot(a, b)
    acc *= scale
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc)
"""
    r_dot = lint_ascend_triton_source(dot_bypasses)
    ub_errs = [f for f in r_dot.errors if f.rule_id == "ASCEND-UB-OVERFLOW"]
    assert len(ub_errs) >= 3, r_dot.format_text()

    # P1-2: `@triton.heuristics({"ROWS": ...})` skips ONLY `ROWS` default; unrelated `HEADS = 4` MUST still fire!
    heur_partial = """
import triton
import triton.language as tl

@triton.heuristics({"ROWS": lambda args: 32})
@triton.jit
def heur_sub32_other_default(out_ptr, N, ROWS: tl.constexpr = 1, HEADS: tl.constexpr = 4):
    pid = tl.program_id(0).to(tl.int64)
    hs = tl.arange(0, HEADS)
    tl.store(out_ptr + pid * HEADS + hs, tl.zeros((HEADS,), dtype=tl.float16))
"""
    r_hp = lint_ascend_triton_source(heur_partial)
    assert any(f.rule_id == "ASCEND-CROSS-CORE-WRITE" and "8 bytes" in f.message for f in r_hp.errors), r_hp.format_text()

    # P2-1 + P2-2: Unassigned-ptr-name `tl.make_block_ptr` skips `offsets`, AND `ast.AnnAssign` Cube load is exempted!
    clean_p2 = """
import triton
import triton.language as tl

@triton.jit
def clean_block_ptr_and_annassign(k_cache, b_cache, c_cache, M, N, K, HEADS: tl.constexpr = 16, DIM: tl.constexpr = 128):
    batch = tl.program_id(0)
    p_k = tl.make_block_ptr(k_cache, (M, N), (N, 1), (0, (batch * HEADS) * DIM), (16, 16), (1, 0))
    tl.store(p_k, tl.zeros((16, 16), dtype=tl.float32))
    rm = tl.arange(0, 256)
    rn = tl.arange(0, 256)
    rk = tl.arange(0, 64)
    acc: tl.tensor = tl.zeros((256, 256), dtype=tl.float32)
    for k in range(0, K, 64):
        a: tl.tensor = tl.load(k_cache + rm[:, None] * K + (k + rk)[None, :])
        b: tl.tensor = tl.load(b_cache + (k + rk)[:, None] * N + rn[None, :])
        acc = tl.dot(a, b, acc)
    tl.store(c_cache + rm[:, None] * N + rn[None, :], acc.to(tl.float16))
"""
    r_p2 = lint_ascend_triton_source(clean_p2, strict=True)
    assert r_p2.ok and len(r_p2.findings) == 0, r_p2.format_text()


def test_v094_gathered_index_bounds_not_arange_fp_and_true_masks():
    # Real-world Ascend/sglang FP fix (`a3_moe_prep_fused.py:93`, `a3_verify_fusion.py:50`):
    # Data-dependent indices loaded from memory (`tl.load(...).to(tl.int32)`) or selected via
    # `tl.where(off < j, loaded_a, loaded_b)` are NOT contiguous `tl.arange` lane ranges, so mandatory
    # range guards `(mapped_id >= 0) & (mapped_id < num_experts)` / `(tok >= 0) & (tok < vocab)` MUST NOT FP!
    clean_gathered_bounds = """
import triton
import triton.language as tl

@triton.jit
def gathered_bounds_guard_kernel(
    all_phy_ptr, count_buf_ptr, ids_ptr, hist_ptr, mapping_ptr, out_ptr,
    num_phy_experts, vocab, all_phy_stride, WIDTH: tl.constexpr = 8, TILE: tl.constexpr = 16,
):
    row = tl.program_id(0).to(tl.int64)
    off = tl.arange(0, TILE)
    mask = off < WIDTH
    raw_id = tl.load(ids_ptr + row * WIDTH + off, mask=mask, other=0).to(tl.int32)
    mapped_id = tl.load(all_phy_ptr + raw_id * all_phy_stride + off, mask=mask, other=0).to(tl.int32)
    cnt_mask = mask & (mapped_id >= 0) & (mapped_id < num_phy_experts)
    tl.atomic_add(count_buf_ptr + mapped_id, 1, mask=cnt_mask)

    prior = tl.load(hist_ptr + off, mask=off < 3, other=0).to(tl.int32)
    tok = tl.where(off < 2, prior, raw_id.to(tl.int32))
    tok = tl.where(tok < 0, tok + vocab, tok)
    comp = tl.load(mapping_ptr + tok, mask=(tok >= 0) & (tok < vocab), other=0)
    tl.store(out_ptr + row * TILE + off, comp, mask=mask)
"""
    r_clean = lint_ascend_triton_source(clean_gathered_bounds, strict=True)
    assert r_clean.ok and len(r_clean.findings) == 0, r_clean.format_text()

    # Adversarial check: real contiguous `tl.arange` masks (including `.to(tl.int64)` & `tl.where(cond, offs, 0)`)
    # plus `row * 32768` (`ascend_dsv4_backend.py:420`) MUST STILL FIRE!
    real_bugs = """
import triton
import triton.language as tl

@triton.jit
def real_arange_and_32k_bugs(src_ptr, dst_ptr, lo, hi, WIDTH: tl.constexpr = 64):
    row = tl.program_id(0)
    offs = tl.arange(0, WIDTH)
    # Bug 1: direct mid-block contiguous range mask (`a3_verify_fusion.py:38` / `dspark_attn_metadata.py:376`)
    x = tl.load(src_ptr + tl.cast(row, tl.int64) * WIDTH + offs, mask=(offs >= lo) & (offs < hi), other=0)
    # Bug 2: `.to(tl.int64)` cast of contiguous `offs` still carries arange
    offs64 = offs.to(tl.int64)
    y = tl.load(src_ptr + tl.cast(row, tl.int64) * WIDTH + offs64, mask=(offs64 >= lo) & (offs64 < hi), other=0)
    # Bug 3: `tl.where(cond, offs, 0)` value branch carries arange
    sel = tl.where(offs < WIDTH, offs, 0)
    z = tl.load(src_ptr + tl.cast(row, tl.int64) * WIDTH + sel, mask=(sel >= lo) & (sel < hi), other=0)
    # Bug 4: `row * 32768` int32 overflow at rows >= 65536 (`ascend_dsv4_backend.py:420`)
    tl.store(dst_ptr + row * 32768 + offs, x + y + z)
"""
    r_bad = lint_ascend_triton_source(real_bugs)
    mask_errs = [f for f in r_bad.errors if f.rule_id == "A910C_TWO_SIDED_MASK_507035"]
    i32_errs = [f for f in r_bad.errors if f.rule_id == "ASCEND-INT32-LONGCTX"]
    assert len(mask_errs) == 3, r_bad.format_text()
    assert len(i32_errs) >= 1, r_bad.format_text()


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
