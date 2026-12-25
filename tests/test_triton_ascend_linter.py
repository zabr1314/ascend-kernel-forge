"""Unit & regression tests for Ascend 910C Triton AST Pre-Flight Linter (`v0.9.0`).

Covers positive (must catch) and negative (must not false-positive) cases for all 4 live-verified
Ascend 910C (`Ascend910_9362`, CANN 9.0.0, Triton 3.2.0) silicon laws:
  1. `A910C_ATOMIC_OR_LIVELOCK` & `A910C_INT64_ATOMIC_ADD_LIVELOCK`
  2. `A910C_UNALIGNED_PACK_STRIDE_507035` (64B / 16*int32 row-stride alignment)
  3. `A910C_TWO_SIDED_MASK_507035` (two-sided range mask vs rebased 1-sided prefix mask)
  4. `A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX` (host `tensor[idx] = 0` / `torch.zeros` launch tax)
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

    # SKILL.md exists and documents all 4 rule IDs
    skill_md = (REPO_ROOT / "skills" / "ascend-910c-triton" / "SKILL.md").read_text(encoding="utf-8")
    for rule_id in (
        "A910C_ATOMIC_OR_LIVELOCK",
        "A910C_INT64_ATOMIC_ADD_LIVELOCK",
        "A910C_TWO_SIDED_MASK_507035",
        "A910C_UNALIGNED_PACK_STRIDE_507035",
        "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
    ):
        assert rule_id in skill_md


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
