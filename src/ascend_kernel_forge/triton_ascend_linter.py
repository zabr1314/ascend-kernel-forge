"""Static AST Pre-Flight Linter for Huawei Ascend 910C Triton Kernels (`v0.9.4`).

Catches 9 static patterns covering 8 live-silicon / LLM-verified failure & performance laws
discovered on Huawei Ascend 910C (`Ascend910_9362`, CANN 9.0.0, Triton 3.2.0) & Ascend 910B
in milliseconds on CPU with 0 NPU card-hours:

  1. `A910C_ATOMIC_OR_LIVELOCK` (error)
     - `tl.atomic_or(...)` inside `@triton.jit` livelocks at 100% AICore (`rc=124`).
  2. `A910C_INT64_ATOMIC_ADD_LIVELOCK` (error)
     - `tl.atomic_add(...)` with explicit `int64`/`uint64` value, `int64` vector scatter
       offset, or un-narrowed indirect vector `tl.load(...)` index (including through
       intermediate variables) livelocks under CANN 9.0.0 / Triton 3.2.0 (`rc=124`).
       Scalar `int64` row bases combined with `.to(tl.int32)` vector scatter indices and
       `int32`/FP32 values are explicitly allowed.
  3. `A910C_TWO_SIDED_MASK_507035` (error)
     - Two-sided range masks `(offs >= lo) & (offs < hi)` (including `&=`, `*`, chained
       compares, or `tl.logical_and`) passed to `tl.load`/`tl.store`/`tl.atomic_*` trigger
       `507035 ADDR_MISALIGN` (`vec error info: 0xad000000cc`) when `lo` lands mid-block.
       Rebase to `out_lo = tl.maximum(start, lo)` + single-sided prefix mask.
  4. `A910C_UNALIGNED_PACK_STRIDE_507035` (error)
     - 2D `int8`/`uint8` flag buffers viewed as `torch.int32`/`uint32` in Triton kernel
       modules whose row byte width is not provably divisible by 64 bytes (`16 * int32`,
       e.g., `num_words * 32` without even-word padding `(num_words + 1) & ~1`) produce
       `stride_i32 % 16 == 8` on odd word widths and crash with `507035 ADDR_MISALIGN`
       (`vec error info: 0xd000000fb`).
  5. `A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX` (warning)
     - Host-side indexed scatter zeroing (`tensor[idx] = 0`, `index_put_`, `index_fill_`)
       and `torch.zeros(...)` inside a Triton launcher expand one op into 7 device kernels
       (`2025 us -> 95 us`, `21.32x` on `short_r64_p32_o32` when fused into inline clear +
       direct owner write). Pure slice zeroing (`out[:, :N] = 0`) is excluded.
  6. `ASCEND-UB-OVERFLOW` (error / warning)
     - Static 192 KiB (`1,572,864`-bit) AIV Unified Buffer budget check distilled from
       `Ascend/sglang#1238` (Qwen3.6-35B-A3B `mamba_state_update` FP32 `(2, 128, 128)`
       double-buffered = `256 KiB > 192 KiB` BiShengHIR compile crash). Catches known
       constexpr/literal tiles exceeding 192 KiB (or 160 KiB warning) and unbounded 3D
       broadcast `tl.load`/`tl.store` tiles inside loops, with zero false positives on
       dynamic 1D/2D unknown shapes.
  7. `ASCEND-INT32-LONGCTX` (error / warning)
     - 32K–1M long-context signed `int32` pointer-offset overflow check distilled from
       FlagMega `dsa_paged_attention` (`page.to(tl.int32) * cache_stride`), Qwen3.6
       `mamba_state_update`, and Qwen4 `prepare_qli_query` (`token * PADDED_HEADS * DIM`
       overflows `INT32_MAX` at `tokens >= 262,144`).
  8. `ASCEND-CROSS-CORE-WRITE` (error / warning)
     - Cross-AIV non-32B-aligned vector write / cache-line contention check distilled
       from Qwen4 `prepare_qli_query.py` (strided `pid + offset * num_progs` writing
       sub-32B FP16/BF16/INT8 vector slices into shared 32-byte Ascend MTE3 DMA blocks,
       or unmasked + masked double-writes to the same output tensor).
  9. `ASCEND-SCFIF-UB-YIELD` (error / warning)
     - Live-silicon 910C (`S1_fused_8k`, `1,645,056 bits > 1,572,864 bits`): runtime
       `if cond: vec = op(vec)` reassigning a large (`>= 32 KiB`) vector tile lowers
       to an MLIR `scf.if` with an extra 32 KiB UB yield buffer. Replace with branchless
       `tl.where` (e.g., `safe_temp = tl.where(is_random, temp, 1.0)`).

Zero external dependencies beyond Python's stdlib `ast` module.
"""
from __future__ import annotations

import ast
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any

_ATOMIC_OPS = {
    "atomic_add",
    "atomic_and",
    "atomic_cas",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "atomic_xchg",
    "atomic_xor",
}
_MEM_OPS = {"load", "store", *_ATOMIC_OPS}
_I64_DTYPE_NAMES = {"int64", "uint64"}
_NARROW_INT_DTYPE_NAMES = {"int32", "uint32", "int16", "uint16", "int8", "uint8", "bool"}
_BYTE_TORCH_DTYPES = {"int8", "uint8", "bool"}
_I32_TORCH_DTYPES = {"int32", "uint32", "int"}
_TORCH_ALLOC_FNS = {"empty", "zeros", "ones", "full"}
_PACK_CONTEXT_KEYWORDS = ("flag", "pack", "nibble", "bitmask", "bin_mask")
_PACK_CONST_NAMES = {"FLAG_PACK_MULTIPLIER", "BITS_PER_WORD", "FLAGS_PER_LOAD"}

_DTYPE_BYTES: dict[str, int] = {
    "float64": 8,
    "int64": 8,
    "uint64": 8,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "int8": 1,
    "uint8": 1,
    "float8e5": 1,
    "float8e4nv": 1,
    "float8e4b8": 1,
    "bool": 1,
    "int1": 1,
}

_UB_HARD_LIMIT_BYTES = 196_608  # 192 KiB = 1,572,864 bits on Ascend 910B/910C AIV
_UB_WARN_LIMIT_BYTES = 163_840  # 160 KiB (~83% of 192 KiB UB)
_SCFIF_YIELD_MIN_BYTES = 32_768  # 32 KiB extra scf.if yield buffer on 8K FP32 tile
_SCFIF_YIELD_ERR_BYTES = 65_536  # >= 64 KiB single yield or >= 32 KiB inside nested loop -> error

_LONGCTX_POOL_STRIDE_TOKENS = (
    "cache_stride",
    "layer_stride",
    "out_layer_stride",
    "kv_stride",
    "page_stride",
    "pool_stride",
    "size_stride",
    "slot_stride",
    "draft_stride",
    "state_stride",
    "stride_buf_",
    "stride_cache",
    "stride_kv",
    "stride_page",
    "stride_layer",
    "stride_pool",
    "stride_slot",
    "stride_k_cache",
    "stride_v_cache",
    "stride_h_cache",
)
_SMALL_METADATA_STRIDE_EXACT = {
    "stride_sl",
    "stride_lse",
}
_SMALL_METADATA_STRIDE_PREFIXES = (
    "stride_sl_",
    "stride_state_indices",
    "stride_block_table",
    "stride_query_start",
    "stride_seq_len",
    "stride_lse_",
    "stride_ti_",
    "stride_sn_",
    "stride_sel_",
    "stride_l_",
    "stride_b_head",
    "stride_a_head",
)
_NON_TILE_STEP_AXIS_TOKENS = (
    "head",
    "dim",
    "page",
    "channel",
    "hidden",
    "vocab",
    "expert",
    "layer",
    "batch",
    "seq",
    "stride",
)
_PURE_1D_TILE_STEP_EXACT = {
    "block",
    "tile",
    "chunk",
    "unroll",
    "step",
    "steps",
    "per_core",
    "quotient",
    "tiles_per_core",
    "tiles_per_worker",
    "base_group",
    "base_groups",
    "block_size",
    "tile_size",
    "chunk_size",
    "block_m",
    "block_n",
    "block_k",
    "block_x",
    "block_y",
    "block_z",
    "block_t",
    "block_s",
    "block_l",
    "block_h",
    "block_w",
    "block_c",
    "block_r",
    "tile_m",
    "tile_n",
    "tile_k",
    "tile_h",
    "tile_w",
    "tile_d",
    "tile_t",
    "tile_c",
    "tile_s",
    "tile_l",
    "tile_r",
    "tile_x",
    "tile_y",
    "bm",
    "bn",
    "bk",
    "bt",
    "bs",
    "bc",
    "bh",
    "bw",
    "s_h",
    "s_d",
    "s_w",
    "r_h",
    "r_d",
    "r_w",
    "rt",
    "rh",
    "rw",
    "rd",
    "ngram",
    "kwp",
}
_PURE_1D_TILE_STEP_PREFIXES = (
    "block_",
    "tile_",
    "chunk_",
    "sub_block",
    "sub_tile",
    "tiles_per_",
    "rows_per_",
    "elems_per_",
    "tasks_per_",
    "items_per_",
    "unroll",
    "per_core",
    "base_group",
)
_PURE_1D_TILE_STEP_SUFFIXES = (
    "_block_size",
    "_tile_size",
    "_chunk_size",
    "_per_core",
    "_per_cta",
    "_per_program",
    "_per_pid",
    "_unroll",
    "_step",
)
_SMALL_UNROLL_FACTOR_TOKENS = (
    "unroll",
    "step",
    "steps",
    "sub_step",
    "ngram",
    "kwp",
)
_CHAINED_OUTER_MIN_CONST = 9  # ignore tiny constant multipliers <= 8 (e.g. `* 2`, `* 4`) in chained int32 offsets
_ELEMENTWISE_TL_OPS = {
    "exp",
    "exp2",
    "log",
    "log2",
    "abs",
    "sqrt",
    "rsqrt",
    "sigmoid",
    "sin",
    "cos",
    "tan",
    "erf",
    "floor",
    "ceil",
    "umulhi",
    "cdiv",
    "maximum",
    "minimum",
    "clamp",
    "fdiv",
    "div_rn",
    "fma",
    "zeros_like",
    "full_like",
    "ones_like",
}
_FLOAT32_RESULT_TL_OPS = {"exp", "exp2", "log", "log2", "sqrt", "rsqrt", "sigmoid", "sin", "cos", "tan", "erf"}
_NARROW_1B_NAME_TOKENS = ("int8", "uint8", "i8", "u8", "fp8", "codes", "quant_out", "q_out")
_NARROW_2B_NAME_TOKENS = ("float16", "bfloat16", "fp16", "bf16", "f16", "half", "int16", "uint16", "i16", "u16", "scales")
_INDEX_TABLE_PTR_TOKENS = (
    "block_table",
    "page_table",
    "page_idx",
    "slot_mapping",
    "state_idx",
    "src_indices",
    "dst_indices",
    "cache_idx",
    "req_to_token",
)
_LARGE_STRIDE_CONST_THRESHOLD = 16_384


@dataclass(frozen=True)
class TritonLintFinding:
    rule_id: str
    severity: str  # "error" | "warning"
    filename: str
    line: int
    col: int
    function: str
    message: str
    fix_hint: str
    hardware_ref: str = "Ascend910_9362 / CANN 9.0.0 / Triton 3.2.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "filename": self.filename,
            "line": self.line,
            "col": self.col,
            "function": self.function,
            "message": self.message,
            "fix_hint": self.fix_hint,
            "hardware_ref": self.hardware_ref,
        }


@dataclass
class TritonLintReport:
    target: str
    files_scanned: int
    kernels_scanned: int
    findings: list[TritonLintFinding] = field(default_factory=list)
    strict: bool = False

    @property
    def errors(self) -> list[TritonLintFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[TritonLintFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def ok(self) -> bool:
        if self.strict:
            return len(self.findings) == 0
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "strict": self.strict,
            "files_scanned": self.files_scanned,
            "kernels_scanned": self.kernels_scanned,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
        }

    def format_text(self) -> str:
        header = (
            f"Ascend Triton Pre-Flight Linter ({self.target}) | "
            f"ok={self.ok} | files={self.files_scanned} | kernels={self.kernels_scanned} | "
            f"errors={len(self.errors)} | warnings={len(self.warnings)}"
        )
        if not self.findings:
            return f"{header}\n  [PASS] No Ascend 910C Triton landmines detected."
        lines = [header]
        for f in self.findings:
            loc = f"{f.filename}:{f.line}:{f.col}"
            fn_tag = f" in `{f.function}()`" if f.function else ""
            lines.append(f"  [{f.severity.upper()}] {f.rule_id} ({loc}{fn_tag}): {f.message}")
            lines.append(f"          Fix: {f.fix_hint}")
        return "\n".join(lines)


def _attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def _is_triton_jit_decorator(dec: ast.AST, triton_aliases: set[str], jit_aliases: set[str]) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if isinstance(target, ast.Name):
        return target.id in jit_aliases
    if isinstance(target, ast.Attribute) and target.attr == "jit":
        if isinstance(target.value, ast.Name):
            return target.value.id in triton_aliases or target.value.id == "triton"
        return True
    return False


def _resolve_tl_call(
    call: ast.Call,
    tl_aliases: set[str],
    direct_tl_funcs: dict[str, str],
) -> str | None:
    fn = call.func
    if isinstance(fn, ast.Name):
        return direct_tl_funcs.get(fn.id)
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name) and fn.value.id in tl_aliases:
            return fn.attr
        if (
            isinstance(fn.value, ast.Attribute)
            and fn.value.attr == "language"
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id == "triton"
        ):
            return fn.attr
    return None


def _is_dtype_in(node: ast.AST | None, names: set[str]) -> bool:
    if node is None:
        return False
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        return node.attr in names
    return False


def _dtype_bytes_of_node(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    name = _attr_name(node)
    if name is None:
        return None
    return _DTYPE_BYTES.get(name)


def _dtype_arg_of_call(call: ast.Call, positional_idx: int | None = None) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == "dtype":
            return kw.value
    if positional_idx is not None and len(call.args) > positional_idx:
        return call.args[positional_idx]
    return None


def _kw_or_pos(call: ast.Call, name: str, pos: int) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    if len(call.args) > pos:
        return call.args[pos]
    return None


def _is_constant_zero(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value == 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_constant_zero(node.operand)
    return False


def _is_constant_one(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and not isinstance(node.value, bool) and node.value == 1


def _is_pure_slice_subscript(sl: ast.AST) -> bool:
    """Return True for pure slice/scalar-constant indexing (e.g. `out[:]`, `out[:, :N]`, `out[0, :]`)."""
    if isinstance(sl, ast.Slice):
        return True
    if isinstance(sl, ast.Constant) and (sl.value is Ellipsis or isinstance(sl.value, int)):
        return True
    if isinstance(sl, ast.Tuple):
        return all(_is_pure_slice_subscript(el) for el in sl.elts)
    return False


def _extract_const_int(node: ast.AST, consts: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _extract_const_int(node.operand, consts)
        if v is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.Invert):
            return ~v
    if isinstance(node, ast.Name) and node.id in consts:
        return consts[node.id]
    if isinstance(node, ast.Attribute) and node.attr == "value" and isinstance(node.value, ast.Name):
        return consts.get(node.value.id)
    if isinstance(node, ast.Call):
        if _attr_name(node.func) == "constexpr" and len(node.args) == 1:
            return _extract_const_int(node.args[0], consts)
    if isinstance(node, ast.BinOp):
        lv = _extract_const_int(node.left, consts)
        rv = _extract_const_int(node.right, consts)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.FloorDiv) and rv != 0:
            return lv // rv
        if isinstance(node.op, ast.BitAnd):
            return lv & rv
        if isinstance(node.op, ast.LShift) and 0 <= rv <= 30:
            return lv << rv
    return None


def _is_parity_check(test: ast.AST) -> tuple[str, bool] | None:
    """Match parity predicates on a variable `x`, returning `(var_name, is_odd_branch)`."""
    if isinstance(test, ast.BinOp) and isinstance(test.left, ast.Name):
        if isinstance(test.op, ast.BitAnd) and _is_constant_one(test.right):
            return test.left.id, True
        if isinstance(test.op, ast.Mod) and isinstance(test.right, ast.Constant) and test.right.value == 2:
            return test.left.id, True

    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        lhs, op, rhs = test.left, test.ops[0], test.comparators[0]
        if isinstance(lhs, ast.BinOp) and isinstance(lhs.left, ast.Name):
            is_mod2 = isinstance(lhs.op, ast.Mod) and isinstance(lhs.right, ast.Constant) and lhs.right.value == 2
            is_bit1 = isinstance(lhs.op, ast.BitAnd) and _is_constant_one(lhs.right)
            if is_mod2 or is_bit1:
                if isinstance(op, ast.Eq) and _is_constant_zero(rhs):
                    return lhs.left.id, False
                if (isinstance(op, ast.Eq) and _is_constant_one(rhs)) or (
                    isinstance(op, ast.NotEq) and _is_constant_zero(rhs)
                ):
                    return lhs.left.id, True
    return None


def _is_var_plus_one(node: ast.AST, var_name: str) -> bool:
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return False
    return (isinstance(node.left, ast.Name) and node.left.id == var_name and _is_constant_one(node.right)) or (
        isinstance(node.right, ast.Name) and node.right.id == var_name and _is_constant_one(node.left)
    )


def _is_even_padding_add(base: ast.AST, pad: ast.AST) -> bool:
    if not isinstance(base, ast.Name) or not isinstance(pad, ast.BinOp):
        return False
    if isinstance(pad.left, ast.Name) and pad.left.id == base.id:
        if isinstance(pad.op, ast.BitAnd) and _is_constant_one(pad.right):
            return True
        if isinstance(pad.op, ast.Mod) and isinstance(pad.right, ast.Constant) and pad.right.value == 2:
            return True
    return False


def _expr_const_and_divisor(
    node: ast.AST,
    consts: dict[str, int],
    divs: dict[str, int],
) -> tuple[int | None, int]:
    """Return `(exact_const_or_None, guaranteed_positive_divisor)` for an integer AST expression."""
    exact = _extract_const_int(node, consts)
    if exact is not None:
        return exact, (64 if exact == 0 else abs(exact))

    if isinstance(node, ast.Name):
        return None, max(1, divs.get(node.id, 1))

    if isinstance(node, ast.Attribute) and node.attr == "value" and isinstance(node.value, ast.Name):
        c = consts.get(node.value.id)
        if c is not None:
            return c, (64 if c == 0 else abs(c))
        return None, max(1, divs.get(node.value.id, 1))

    if isinstance(node, ast.IfExp):
        parity = _is_parity_check(node.test)
        if parity is not None:
            var_name, is_odd = parity
            if is_odd and _is_var_plus_one(node.body, var_name) and isinstance(node.orelse, ast.Name) and node.orelse.id == var_name:
                return None, max(2, divs.get(var_name, 1))
            if (not is_odd) and isinstance(node.body, ast.Name) and node.body.id == var_name and _is_var_plus_one(node.orelse, var_name):
                return None, max(2, divs.get(var_name, 1))
        bc, bd = _expr_const_and_divisor(node.body, consts, divs)
        oc, od = _expr_const_and_divisor(node.orelse, consts, divs)
        exact_if = bc if (bc is not None and bc == oc) else None
        return exact_if, max(1, math.gcd(bd, od))

    if isinstance(node, ast.BinOp):
        _, ld = _expr_const_and_divisor(node.left, consts, divs)
        _, rd = _expr_const_and_divisor(node.right, consts, divs)
        if isinstance(node.op, ast.Mult):
            return None, max(1, ld * rd)
        if isinstance(node.op, ast.LShift):
            rv = _extract_const_int(node.right, consts)
            if rv is not None and 0 <= rv <= 30:
                return None, max(1, ld * (1 << rv))
            return None, ld
        if isinstance(node.op, ast.BitAnd):
            for operand in (node.right, node.left):
                mv = _extract_const_int(operand, consts)
                if mv is not None and mv < 0:
                    step = -mv
                    if step > 0 and (step & (step - 1)) == 0:
                        return None, step
            return None, 1
        if isinstance(node.op, ast.Add):
            if _is_even_padding_add(node.left, node.right) or _is_even_padding_add(node.right, node.left):
                return None, max(2, math.gcd(ld, rd))
            return None, max(1, math.gcd(ld, rd))
        if isinstance(node.op, ast.Sub):
            return None, max(1, math.gcd(ld, rd))

    if isinstance(node, ast.Call):
        fn_name = _attr_name(node.func)
        if fn_name in ("max", "min") and node.args:
            arg_divs = [_expr_const_and_divisor(a, consts, divs)[1] for a in node.args]
            g = arg_divs[0]
            for d in arg_divs[1:]:
                g = math.gcd(g, d)
            return None, max(1, g)
    return None, 1


def _strip_broadcast_subscripts(node: ast.AST) -> ast.AST:
    """Strip Triton `[:, None]` / `[None, :]` broadcast views so `(x >= lo)[:, None]` normalizes to `x`."""
    cur = node
    while isinstance(cur, ast.Subscript):
        sl = cur.slice
        if isinstance(sl, ast.Tuple) and any(
            isinstance(el, ast.Constant) and el.value is None for el in sl.elts
        ):
            cur = cur.value
            continue
        break
    return cur


def _broadcast_merge_dims(
    ld: tuple[int | None, ...],
    ln: tuple[str, ...],
    rd: tuple[int | None, ...],
    rn: tuple[str, ...],
) -> tuple[tuple[int | None, ...], tuple[str, ...]]:
    if not ld:
        return rd, rn
    if not rd:
        return ld, ln
    max_r = max(len(ld), len(rd))
    ld_pad = (1,) * (max_r - len(ld)) + ld
    rd_pad = (1,) * (max_r - len(rd)) + rd
    ln_pad = ("1",) * (max_r - len(ln)) + ln
    rn_pad = ("1",) * (max_r - len(rn)) + rn
    merged_d: list[int | None] = []
    merged_n: list[str] = []
    for a_d, b_d, a_n, b_n in zip(ld_pad, rd_pad, ln_pad, rn_pad):
        if a_d == 1 and a_n == "1":
            merged_d.append(b_d)
            merged_n.append(b_n)
        elif b_d == 1 and b_n == "1":
            merged_d.append(a_d)
            merged_n.append(a_n)
        elif a_d is not None and b_d is not None:
            merged_d.append(max(a_d, b_d))
            merged_n.append(a_n if a_d >= b_d else b_n)
        else:
            merged_d.append(a_d if a_d is not None else b_d)
            merged_n.append(a_n if a_n != "1" else b_n)
    return tuple(merged_d), tuple(merged_n)


def _iter_assigned_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for el in target.elts:
            out.extend(_iter_assigned_names(el))
        return out
    if isinstance(target, ast.Starred):
        return _iter_assigned_names(target.value)
    return []


def _split_additive_terms(expr: ast.AST) -> list[str]:
    """Flatten `a + b + c` into normalized string terms for disjoint-tile offset comparison."""
    terms: list[str] = []

    def _rec(node: ast.AST) -> None:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            _rec(node.left)
            _rec(node.right)
            return
        try:
            terms.append(ast.unparse(node).strip())
        except Exception:
            terms.append(type(node).__name__)

    _rec(expr)
    return terms


def _extract_base_ptr_name(expr: ast.AST) -> str | None:
    """Extract the leftmost root pointer identifier from `base_ptr + offset1 + offset2`."""
    cur = expr
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, (ast.Add, ast.Sub)):
        cur = cur.left
    if isinstance(cur, ast.Name):
        return cur.id
    return None


def _name_hint_dtype_bytes(name: str) -> int | None:
    low = name.lower()
    if any(tok in low for tok in _NARROW_1B_NAME_TOKENS):
        return 1
    if any(tok in low for tok in _NARROW_2B_NAME_TOKENS):
        return 2
    return None


def _extract_ident_names(expr_str: str) -> set[str]:
    """Return all identifier names referenced in a symbolic dimension string like `BLOCK_K // 2`."""
    if not expr_str or expr_str == "?":
        return set()
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _collect_autotune_configs(fn: ast.FunctionDef, module_consts: dict[str, int]) -> list[dict[str, int]]:
    """Extract static integer config dicts from `@triton.autotune(configs=[triton.Config({...}), ...])`."""
    out: list[dict[str, int]] = []
    for dec in fn.decorator_list:
        if not isinstance(dec, ast.Call):
            continue
        if _attr_name(dec.func) != "autotune":
            continue
        configs_arg = _kw_or_pos(dec, "configs", 0)
        if not isinstance(configs_arg, (ast.List, ast.Tuple)):
            continue
        for item in configs_arg.elts:
            if not isinstance(item, ast.Call) or _attr_name(item.func) != "Config":
                continue
            kw_dict = _kw_or_pos(item, "kwargs", 0)
            if not isinstance(kw_dict, ast.Dict):
                continue
            cfg: dict[str, int] = {}
            for k_node, v_node in zip(kw_dict.keys, kw_dict.values):
                if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str):
                    cv = _extract_const_int(v_node, module_consts)
                    if cv is not None and cv > 0:
                        cfg[k_node.value] = cv
            if cfg:
                out.append(cfg)
    return out


@dataclass
class _KernelState:
    arange_vars: set[str] = field(default_factory=set)
    unshifted_arange_vars: set[str] = field(default_factory=set)
    arange_lens: dict[str, int | None] = field(default_factory=dict)
    arange_dim_names: dict[str, str] = field(default_factory=dict)
    vec_dims: dict[str, tuple[int | None, ...]] = field(default_factory=dict)
    vec_dim_names: dict[str, tuple[str, ...]] = field(default_factory=dict)
    var_dtype_bytes: dict[str, int] = field(default_factory=dict)
    i64_scalar_vars: set[str] = field(default_factory=set)
    i64_vec_vars: set[str] = field(default_factory=set)
    i32_narrowed_vars: set[str] = field(default_factory=set)
    unnarrowed_vec_loads: dict[str, int] = field(default_factory=dict)
    mask_bounds: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    pid_i32_vars: set[str] = field(default_factory=set)
    explicit_i32_idx_vars: set[str] = field(default_factory=set)
    i32_outer_prod_vars: set[str] = field(default_factory=set)
    tainted_i32_offset_vars: dict[str, ast.BinOp] = field(default_factory=dict)
    ptr_aliases: dict[str, tuple[str, ast.AST]] = field(default_factory=dict)
    unmasked_vec_store_sites: dict[str, list[tuple[str, list[str]]]] = field(default_factory=dict)
    cube_l0c_vars: set[str] = field(default_factory=set)

    def copy(self) -> _KernelState:
        return _KernelState(
            arange_vars=set(self.arange_vars),
            unshifted_arange_vars=set(self.unshifted_arange_vars),
            arange_lens=dict(self.arange_lens),
            arange_dim_names=dict(self.arange_dim_names),
            vec_dims=dict(self.vec_dims),
            vec_dim_names=dict(self.vec_dim_names),
            var_dtype_bytes=dict(self.var_dtype_bytes),
            i64_scalar_vars=set(self.i64_scalar_vars),
            i64_vec_vars=set(self.i64_vec_vars),
            i32_narrowed_vars=set(self.i32_narrowed_vars),
            unnarrowed_vec_loads=dict(self.unnarrowed_vec_loads),
            mask_bounds={k: {ok: set(ov) for ok, ov in v.items()} for k, v in self.mask_bounds.items()},
            pid_i32_vars=set(self.pid_i32_vars),
            explicit_i32_idx_vars=set(self.explicit_i32_idx_vars),
            i32_outer_prod_vars=set(self.i32_outer_prod_vars),
            tainted_i32_offset_vars=dict(self.tainted_i32_offset_vars),
            ptr_aliases=dict(self.ptr_aliases),
            unmasked_vec_store_sites={k: [(s, list(t)) for s, t in v] for k, v in self.unmasked_vec_store_sites.items()},
            cube_l0c_vars=set(self.cube_l0c_vars),
        )

    @classmethod
    def merge_branches(
        cls,
        then_st: _KernelState,
        else_st: _KernelState,
        *,
        propagate_single_branch_stores: bool = False,
    ) -> _KernelState:
        """Sound join across two control-flow paths: intersect safety sets, union taint/risk sets."""
        merged = cls()
        merged.arange_vars = then_st.arange_vars | else_st.arange_vars
        merged.unshifted_arange_vars = then_st.unshifted_arange_vars & else_st.unshifted_arange_vars

        merged.arange_lens = dict(then_st.arange_lens)
        for k, v in else_st.arange_lens.items():
            if k not in merged.arange_lens:
                merged.arange_lens[k] = v
            elif v is not None and (merged.arange_lens[k] is None or v > merged.arange_lens[k]):  # type: ignore[operator]
                merged.arange_lens[k] = v
        merged.arange_dim_names = dict(then_st.arange_dim_names)
        for k, v in else_st.arange_dim_names.items():
            merged.arange_dim_names.setdefault(k, v)

        merged.vec_dims = dict(then_st.vec_dims)
        for k, v in else_st.vec_dims.items():
            if k not in merged.vec_dims or len(v) > len(merged.vec_dims[k]):
                merged.vec_dims[k] = v
        merged.vec_dim_names = dict(then_st.vec_dim_names)
        for k, v in else_st.vec_dim_names.items():
            if k not in merged.vec_dim_names or len(v) > len(merged.vec_dim_names[k]):
                merged.vec_dim_names[k] = v

        merged.var_dtype_bytes = dict(then_st.var_dtype_bytes)
        for k, v in else_st.var_dtype_bytes.items():
            merged.var_dtype_bytes.setdefault(k, v)

        # Union risk/taint sets
        merged.pid_i32_vars = then_st.pid_i32_vars | else_st.pid_i32_vars
        merged.explicit_i32_idx_vars = then_st.explicit_i32_idx_vars | else_st.explicit_i32_idx_vars
        merged.i32_outer_prod_vars = then_st.i32_outer_prod_vars | else_st.i32_outer_prod_vars
        merged.tainted_i32_offset_vars = dict(then_st.tainted_i32_offset_vars)
        merged.tainted_i32_offset_vars.update(else_st.tainted_i32_offset_vars)
        merged.unnarrowed_vec_loads = dict(then_st.unnarrowed_vec_loads)
        for k, v in else_st.unnarrowed_vec_loads.items():
            merged.unnarrowed_vec_loads.setdefault(k, v)
        for src in (then_st.mask_bounds, else_st.mask_bounds):
            for k, m in src.items():
                dst = merged.mask_bounds.setdefault(k, {})
                for ok, ov in m.items():
                    dst.setdefault(ok, set()).update(ov)

        # Intersect safety sets (a variable must remain safe on BOTH paths to stay safe!)
        merged.i64_scalar_vars = (then_st.i64_scalar_vars & else_st.i64_scalar_vars) - (
            merged.explicit_i32_idx_vars | merged.pid_i32_vars
        )
        merged.i64_vec_vars = then_st.i64_vec_vars & else_st.i64_vec_vars
        merged.i32_narrowed_vars = (then_st.i32_narrowed_vars & else_st.i32_narrowed_vars) - set(
            merged.unnarrowed_vec_loads
        )
        merged.cube_l0c_vars = then_st.cube_l0c_vars & else_st.cube_l0c_vars

        # Pointer aliases: keep aliases consistent or introduced on one branch
        merged.ptr_aliases = dict(then_st.ptr_aliases)
        for k, v in else_st.ptr_aliases.items():
            merged.ptr_aliases.setdefault(k, v)

        # Unmasked store sites: propagate across single-branch `if` (e.g. `if HEADS < PADDED_HEADS: store(out)`),
        # or only when BOTH branches unconditionally wrote the pointer in `if/else`.
        if propagate_single_branch_stores:
            merged.unmasked_vec_store_sites = {
                k: [(s, list(t)) for s, t in v] for k, v in then_st.unmasked_vec_store_sites.items()
            }
            for k, v in else_st.unmasked_vec_store_sites.items():
                dst = merged.unmasked_vec_store_sites.setdefault(k, [])
                for item in v:
                    if item not in dst:
                        dst.append((item[0], list(item[1])))
        else:
            common_ptrs = set(then_st.unmasked_vec_store_sites) & set(else_st.unmasked_vec_store_sites)
            for k in common_ptrs:
                dst = merged.unmasked_vec_store_sites.setdefault(k, [])
                for item in then_st.unmasked_vec_store_sites[k]:
                    if item not in dst:
                        dst.append((item[0], list(item[1])))
                for item in else_st.unmasked_vec_store_sites[k]:
                    if item not in dst:
                        dst.append((item[0], list(item[1])))
        return merged


class _TritonKernelAnalyzer:
    """Statement-ordered AST analyzer for one `@triton.jit` kernel."""

    def __init__(
        self,
        fn: ast.FunctionDef,
        *,
        filename: str,
        tl_aliases: set[str],
        direct_tl_funcs: dict[str, str],
        module_consts: dict[str, int],
        module_bools: set[str],
        module_int_tuples: dict[str, tuple[int, ...]],
        referenced_tuples: set[str],
        total_kernels_in_module: int,
        call_configs: list[dict[str, int]],
        call_param_dtype_bytes: dict[str, int],
        untiled_pow2_args: set[str],
    ) -> None:
        self.fn = fn
        self.filename = filename
        self.tl_aliases = tl_aliases
        self.direct_tl_funcs = direct_tl_funcs
        self.module_consts = dict(module_consts)
        self.module_bools = set(module_bools)
        self.module_int_tuples = module_int_tuples
        self.referenced_tuples = referenced_tuples
        self.total_kernels_in_module = total_kernels_in_module
        self.autotune_configs = _collect_autotune_configs(fn, module_consts)
        self.call_configs = list(call_configs)
        self.autotune_keys: set[str] = {k for cfg in self.autotune_configs for k in cfg}
        self.param_configs: list[dict[str, int]] = [*self.autotune_configs, *self.call_configs]
        self.call_param_dtype_bytes = dict(call_param_dtype_bytes)
        self.untiled_pow2_args = untiled_pow2_args
        self.heuristics_keys, self._has_opaque_heuristics = self._collect_heuristics_keys(fn)
        self.known_consts: dict[str, int] = dict(module_consts)
        self._init_param_consts()
        self.findings: list[TritonLintFinding] = []
        self._seen: set[tuple[str, int, str]] = set()
        self._kernel_has_bitpack_context = self._detect_bitpack_context()
        self._cube_dot_call_ids, self._cube_dot_acc_init_ids, self._kernel_has_split_join = (
            self._collect_cube_dot_and_split_context()
        )
        self._is_explicit_strided_interleave, self._is_strided_core_kernel = self._detect_strided_core_kernel()
        self._loop_depth = 0
        self._ptr_param_names = self._collect_ptr_params()
        self._constexpr_params = self._collect_constexpr_params()

    def _collect_constexpr_params(self) -> set[str]:
        names: set[str] = set()
        for arg in self.fn.args.args:
            if arg.annotation is not None:
                try:
                    if "constexpr" in ast.unparse(arg.annotation):
                        names.add(arg.arg)
                except Exception:
                    pass
        return names

    def _is_compile_time_if_test(self, test: ast.AST) -> bool:
        """True if `if <test>:` is specialized away at Triton compile time (emits zero `scf.if`)."""
        if isinstance(test, ast.Constant):
            return True
        if isinstance(test, ast.Name):
            return (
                test.id in self._constexpr_params
                or test.id in self.known_consts
                or test.id in self.module_bools
            )
        if isinstance(test, ast.Attribute) and test.attr == "value" and isinstance(test.value, ast.Name):
            return (
                test.value.id in self._constexpr_params
                or test.value.id in self.known_consts
                or test.value.id in self.module_bools
            )
        if isinstance(test, ast.UnaryOp):
            return self._is_compile_time_if_test(test.operand)
        if isinstance(test, ast.BinOp):
            return self._is_compile_time_if_test(test.left) and self._is_compile_time_if_test(test.right)
        if isinstance(test, ast.BoolOp):
            return all(self._is_compile_time_if_test(v) for v in test.values)
        if isinstance(test, ast.Compare):
            # `ptr is None` / `ptr is not None` is always resolved at Triton JIT specialization time
            if len(test.ops) == 1 and isinstance(test.ops[0], (ast.Is, ast.IsNot)):
                if isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value is None:
                    return True
            return self._is_compile_time_if_test(test.left) and all(
                self._is_compile_time_if_test(c) for c in test.comparators
            )
        return False

    def _resolve_shape_in_env(
        self,
        dims: tuple[int | None, ...],
        names: tuple[str, ...],
        env: dict[str, int],
    ) -> tuple[int, ...] | None:
        cur: list[int] = []
        for d, nm in zip(dims, names):
            val: int | None = None
            if nm and nm != "?":
                if nm in env:
                    val = env[nm]
                else:
                    try:
                        val = _extract_const_int(ast.parse(nm, mode="eval").body, env)
                    except Exception:
                        val = None
            if val is None:
                val = d
            if val is None or val <= 0:
                return None
            cur.append(int(val))
        return tuple(cur)

    def _resolve_shape_config_groups(
        self,
        dims: tuple[int | None, ...],
        names: tuple[str, ...],
    ) -> tuple[list[list[tuple[int, ...]]], bool]:
        """Resolve shapes grouped by explicit launch site (`forall call_site, exists autotune_cfg`).

        Returns `(groups, dim_uses_autotune)`.
        - When `dim_uses_autotune` is True, each group contains the autotune search-space shapes
          for one explicit launch site (so UB feasibility checks `exists` a fitting config, and
          cross-core DMA alignment checks `exists` a >= 32B config).
        - When `dim_uses_autotune` is False, each group is a singleton `[shape]` for one explicit
          launch site or default configuration (so EVERY launch site must independently pass).
        """
        if not dims:
            return [], False
        dim_idents: set[str] = set()
        for nm in names:
            dim_idents |= _extract_ident_names(nm)
        dim_uses_autotune = bool(self.autotune_configs) and bool(dim_idents & self.autotune_keys)
        call_sites: list[dict[str, int]] = self.call_configs if self.call_configs else [{}]

        groups: list[list[tuple[int, ...]]] = []
        if dim_uses_autotune:
            for call_cfg in call_sites:
                grp: list[tuple[int, ...]] = []
                for auto_cfg in self.autotune_configs:
                    env = {**self.known_consts, **call_cfg, **auto_cfg}
                    sh = self._resolve_shape_in_env(dims, names, env)
                    if sh is not None and sh not in grp:
                        grp.append(sh)
                if grp:
                    groups.append(grp)
        else:
            for call_cfg in call_sites:
                env = {**self.known_consts, **call_cfg}
                sh = self._resolve_shape_in_env(dims, names, env)
                if sh is not None:
                    groups.append([sh])
        return groups, dim_uses_autotune

    def _resolve_shape_configs(
        self,
        dims: tuple[int | None, ...],
        names: tuple[str, ...],
    ) -> list[tuple[int, ...]]:
        """Flat list of all concrete shape tuples across every autotune/launch config without mixing distinct calls."""
        groups, _ = self._resolve_shape_config_groups(dims, names)
        resolved: list[tuple[int, ...]] = []
        for grp in groups:
            for sh in grp:
                if sh not in resolved:
                    resolved.append(sh)
        return resolved

    def _check_scfif_ub_yield(self, if_stmt: ast.If, pre_st: _KernelState) -> None:
        """Rule 9: Detect runtime `scf.if` yielding a large (>= 32 KiB) vector tile across branches."""
        if self._is_compile_time_if_test(if_stmt.test):
            return
        reassigned: list[tuple[str, ast.AST]] = []
        for branch in (if_stmt.body, if_stmt.orelse):
            for s in branch:
                for sub in ast.walk(s):
                    if isinstance(sub, ast.Assign):
                        for tgt in sub.targets:
                            for nm in _iter_assigned_names(tgt):
                                reassigned.append((nm, sub))
                    elif isinstance(sub, ast.AugAssign):
                        for nm in _iter_assigned_names(sub.target):
                            reassigned.append((nm, sub))
                    elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                        for nm in _iter_assigned_names(sub.target):
                            reassigned.append((nm, sub))
        checked_vars: set[str] = set()
        for vname, assign_node in reassigned:
            if vname in checked_vars:
                continue
            dims = pre_st.vec_dims.get(vname)
            if not dims:
                continue
            dim_names = pre_st.vec_dim_names.get(vname, ("?",) * len(dims))
            shapes = self._resolve_shape_configs(dims, dim_names)
            if not shapes:
                continue
            best_shape = max(shapes, key=lambda sh: math.prod(sh))
            elems = math.prod(best_shape)
            elem_b = pre_st.var_dtype_bytes.get(vname, 4)
            vec_bytes = elems * elem_b
            if vec_bytes < _SCFIF_YIELD_MIN_BYTES:
                continue
            checked_vars.add(vname)
            severity = "error" if (vec_bytes >= _SCFIF_YIELD_ERR_BYTES or self._loop_depth >= 2) else "warning"
            shape_s = "x".join(str(d) for d in best_shape)
            self._emit(
                "ASCEND-SCFIF-UB-YIELD",
                severity,
                assign_node,
                f"Runtime `if` branch reassigns large vector `{vname}` ({shape_s} x {elem_b}B = {vec_bytes // 1024} KiB); "
                f"BiShengHIR lowers this to `scf.if` with an extra ~{vec_bytes // 1024} KiB UB yield buffer "
                "(live 910C `S1_fused_8k` overflowed 192 KiB UB at `1,645,056 > 1,572,864 bits`).",
                "Replace conditional vector reassignment with branchless `tl.where` "
                "(e.g., `safe_temp = tl.where(cond, temp, 1.0); logits = logits / safe_temp`) to eliminate the `scf.if` yield buffer.",
            )

    @staticmethod
    def _collect_heuristics_keys(fn: ast.FunctionDef) -> tuple[set[str], bool]:
        """Return `(overridden_keys, has_opaque_heuristics)` from `@triton.heuristics(...)` decorators."""
        keys: set[str] = set()
        opaque = False
        for dec in fn.decorator_list:
            dec_name = _attr_name(dec.func if isinstance(dec, ast.Call) else dec)
            if dec_name != "heuristics":
                continue
            if not isinstance(dec, ast.Call):
                opaque = True
                continue
            val_arg: ast.AST | None = dec.args[0] if dec.args else None
            if val_arg is None:
                for kw in dec.keywords:
                    if kw.arg == "values":
                        val_arg = kw.value
                        break
            if isinstance(val_arg, ast.Dict):
                dict_ok = True
                for k in val_arg.keys:
                    if isinstance(k, ast.Constant) and isinstance(k.value, str):
                        keys.add(k.value)
                    else:
                        dict_ok = False
                if not dict_ok:
                    opaque = True
            else:
                opaque = True
        return keys, opaque

    def _init_param_consts(self) -> None:
        if not self._has_opaque_heuristics:
            args = self.fn.args.args
            defaults = self.fn.args.defaults
            pad = len(args) - len(defaults)
            for idx, d in enumerate(defaults):
                p_name = args[pad + idx].arg
                if p_name in self.heuristics_keys:
                    continue
                c = _extract_const_int(d, self.known_consts)
                if c is not None:
                    self.known_consts[p_name] = c
        # Populate `known_consts` with keys that have one unambiguous positive value across ALL explicit
        # launch sites (never from `@triton.autotune` search spaces, and never overwriting parameter defaults).
        if self.call_configs:
            key_vals: dict[str, set[int]] = {}
            key_counts: dict[str, int] = {}
            for cfg in self.call_configs:
                for k, v in cfg.items():
                    if k in self.autotune_keys:
                        continue
                    key_vals.setdefault(k, set()).add(v)
                    key_counts[k] = key_counts.get(k, 0) + 1
            for k, vals in key_vals.items():
                if len(vals) == 1 and key_counts[k] == len(self.call_configs) and k not in self.known_consts:
                    self.known_consts[k] = next(iter(vals))

    def _collect_ptr_params(self) -> set[str]:
        names: set[str] = set()
        for arg in self.fn.args.args:
            low = arg.arg.lower()
            if (
                low.endswith("_ptr")
                or low == "ptr"
                or low in ("query", "padded_codes", "padded_scales", "weights", "out", "dst", "src")
            ):
                names.add(arg.arg)
        return names

    def _detect_bitpack_context(self) -> bool:
        """Return True if kernel contains nibble/bit-pack signals (shift ops or pack constants)."""
        for node in ast.walk(self.fn):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.RShift, ast.LShift)):
                return True
            if isinstance(node, ast.Name) and node.id in _PACK_CONST_NAMES:
                return True
        return False

    def _extract_cube_passthrough_ids(self, expr: ast.AST, defs: dict[str, set[int]]) -> set[int]:
        """Return `id(call)` of `tl.load`/`zeros`/`full` reaching `expr` via pure views/casts (no vector math)."""
        if isinstance(expr, ast.Name):
            return set(defs.get(expr.id, ()))
        if isinstance(expr, ast.Call):
            op = _resolve_tl_call(expr, self.tl_aliases, self.direct_tl_funcs)
            if op in ("load", "zeros", "full"):
                return {id(expr)}
            if op in ("reshape", "trans", "permute", "cast") and expr.args:
                return self._extract_cube_passthrough_ids(expr.args[0], defs)
        cast_info = self._is_to_cast(expr)
        if cast_info is not None:
            return self._extract_cube_passthrough_ids(cast_info[0], defs)
        return set()

    def _collect_cube_dot_and_split_context(self) -> tuple[set[int], set[int], bool]:
        """Flow-sensitive reaching-definitions pass collecting `tl.load`/`zeros`/`full` calls feeding AIC `tl.dot`.

        Returns `(cube_call_ids, cube_acc_init_ids, has_split_join)`.
        Handles sequential variable reassignments, `if/else`, loops (2-pass fixpoint), and `ast.AnnAssign`
        so an earlier unrelated vector `tl.load` sharing a variable name with a later Cube operand is never silenced.
        """
        cube_call_ids: set[int] = set()
        cube_acc_init_ids: set[int] = set()
        has_split_join = False

        for node in ast.walk(self.fn):
            if isinstance(node, ast.Call):
                if _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs) in ("split", "join"):
                    has_split_join = True
                    break

        def _copy_defs(d: dict[str, set[int]]) -> dict[str, set[int]]:
            return {k: set(v) for k, v in d.items()}

        def _union_defs(a: dict[str, set[int]], b: dict[str, set[int]]) -> dict[str, set[int]]:
            out = _copy_defs(a)
            for k, v in b.items():
                out.setdefault(k, set()).update(v)
            return out

        def _scan_expr_dots(expr: ast.AST, defs: dict[str, set[int]]) -> None:
            for sub in ast.walk(expr):
                if not isinstance(sub, ast.Call):
                    continue
                if _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs) != "dot":
                    continue
                for idx, a in enumerate(sub.args[:3]):
                    ids = self._extract_cube_passthrough_ids(a, defs)
                    cube_call_ids.update(ids)
                    if idx == 2:
                        cube_acc_init_ids.update(ids)
                for kw in sub.keywords:
                    if kw.arg in ("input", "other", "acc"):
                        ids = self._extract_cube_passthrough_ids(kw.value, defs)
                        cube_call_ids.update(ids)
                        if kw.arg == "acc":
                            cube_acc_init_ids.update(ids)

        def _walk_defs(stmts: list[ast.stmt], defs: dict[str, set[int]]) -> dict[str, set[int]]:
            for stmt in stmts:
                if isinstance(stmt, ast.Assign):
                    _scan_expr_dots(stmt.value, defs)
                    src_ids = self._extract_cube_passthrough_ids(stmt.value, defs)
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            if src_ids:
                                defs[t.id] = set(src_ids)
                            else:
                                defs.pop(t.id, None)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.value is not None:
                        _scan_expr_dots(stmt.value, defs)
                        src_ids = self._extract_cube_passthrough_ids(stmt.value, defs)
                        if isinstance(stmt.target, ast.Name):
                            if src_ids:
                                defs[stmt.target.id] = set(src_ids)
                            else:
                                defs.pop(stmt.target.id, None)
                elif isinstance(stmt, ast.AugAssign):
                    _scan_expr_dots(stmt.value, defs)
                    if isinstance(stmt.target, ast.Name):
                        if (
                            isinstance(stmt.op, ast.Add)
                            and isinstance(stmt.value, ast.Call)
                            and _resolve_tl_call(stmt.value, self.tl_aliases, self.direct_tl_funcs) == "dot"
                        ):
                            acc_ids = set(defs.get(stmt.target.id, ()))
                            cube_call_ids.update(acc_ids)
                            cube_acc_init_ids.update(acc_ids)
                        defs.pop(stmt.target.id, None)
                elif isinstance(stmt, ast.Expr):
                    _scan_expr_dots(stmt.value, defs)
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    _scan_expr_dots(stmt.value, defs)
                elif isinstance(stmt, ast.If):
                    _scan_expr_dots(stmt.test, defs)
                    then_d = _walk_defs(stmt.body, _copy_defs(defs))
                    else_d = _walk_defs(stmt.orelse, _copy_defs(defs))
                    defs = _union_defs(then_d, else_d)
                elif isinstance(stmt, (ast.For, ast.While)):
                    _scan_expr_dots(stmt.iter if isinstance(stmt, ast.For) else stmt.test, defs)
                    # 2-pass fixpoint captures loop-carried operands without leaking earlier overwritten defs
                    d1 = _walk_defs(stmt.body, _copy_defs(defs))
                    d1 = _walk_defs(stmt.orelse, d1)
                    d_mid = _union_defs(defs, d1)
                    d2 = _walk_defs(stmt.body, _copy_defs(d_mid))
                    d2 = _walk_defs(stmt.orelse, d2)
                    defs = _union_defs(d_mid, d2)
                elif isinstance(stmt, ast.With):
                    for item in stmt.items:
                        _scan_expr_dots(item.context_expr, defs)
                    defs = _walk_defs(stmt.body, defs)
                elif isinstance(stmt, ast.Try):
                    merged = _walk_defs(stmt.body, _copy_defs(defs))
                    for h in stmt.handlers:
                        merged = _union_defs(merged, _walk_defs(h.body, _copy_defs(defs)))
                    if stmt.orelse:
                        merged = _walk_defs(stmt.orelse, merged)
                    if stmt.finalbody:
                        merged = _walk_defs(stmt.finalbody, merged)
                    defs = merged
            return defs

        _walk_defs(self.fn.body, {})
        return cube_call_ids, cube_acc_init_ids, has_split_join

    def _detect_strided_core_kernel(self) -> tuple[bool, bool]:
        """Return `(is_explicit_strided_interleave, is_strided_core_kernel)`."""
        has_contiguous_partition = False
        has_strided_interleave = False
        has_raw_pid = False
        pid_var_names: set[str] = set()
        num_progs_names: set[str] = set()

        for node in ast.walk(self.fn):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id
                low = tname.lower()
                if any(tok in low for tok in ("start_group", "start_task", "task_start", "group_count", "quotient", "tiles_per_worker")):
                    has_contiguous_partition = True
                if isinstance(node.value, ast.Call):
                    op = _resolve_tl_call(node.value, self.tl_aliases, self.direct_tl_funcs)
                    if op == "program_id":
                        pid_var_names.add(tname)
                        has_raw_pid = True
                    elif op == "num_programs":
                        num_progs_names.add(tname)

        if has_contiguous_partition:
            return False, False

        for node in ast.walk(self.fn):
            if isinstance(node, ast.Call) and _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs) == "program_id":
                has_raw_pid = True
            # Pattern 1: `for row in range(pid, N, num_progs)`
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                fn_name = _attr_name(node.iter.func)
                if fn_name in ("range", "tl.range") and len(node.iter.args) == 3:
                    a0, a2 = node.iter.args[0], node.iter.args[2]
                    a0_is_pid = (isinstance(a0, ast.Name) and a0.id in pid_var_names) or self._is_tl_call(a0, "program_id")
                    a2_is_np = (isinstance(a2, ast.Name) and a2.id in num_progs_names) or self._is_tl_call(a2, "num_programs")
                    if a0_is_pid and a2_is_np:
                        has_strided_interleave = True
            # Pattern 2: `tl.program_id(0) + offset * tl.num_programs(0)`
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                for s1, s2 in ((node.left, node.right), (node.right, node.left)):
                    s1_is_pid = (isinstance(s1, ast.Name) and s1.id in pid_var_names) or self._is_tl_call(s1, "program_id")
                    if s1_is_pid and isinstance(s2, ast.BinOp) and isinstance(s2.op, ast.Mult):
                        for m_op in (s2.left, s2.right):
                            if (isinstance(m_op, ast.Name) and m_op.id in num_progs_names) or self._is_tl_call(m_op, "num_programs"):
                                has_strided_interleave = True

        # Bare single-row-per-program (`tl.program_id(0)` without contiguous group partition) can still
        # clobber shared 32B DMA blocks if each core writes <32B, so `is_strided_core_kernel` is True,
        # while `is_explicit_strided_interleave` tracks explicit persistent strided-interleaving loops.
        return has_strided_interleave, (has_strided_interleave or has_raw_pid)

    def _emit(
        self,
        rule_id: str,
        severity: str,
        node: ast.AST,
        message: str,
        fix_hint: str,
    ) -> None:
        line = getattr(node, "lineno", self.fn.lineno)
        col = getattr(node, "col_offset", 0)
        key = (rule_id, line, message)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            TritonLintFinding(
                rule_id=rule_id,
                severity=severity,
                filename=self.filename,
                line=line,
                col=col,
                function=self.fn.name,
                message=message,
                fix_hint=fix_hint,
            )
        )

    def analyze(self) -> list[TritonLintFinding]:
        state = _KernelState()
        self._walk_stmts(self.fn.body, state)
        return self.findings

    def _is_tl_call(self, node: ast.AST, expected: str | set[str]) -> bool:
        if not isinstance(node, ast.Call):
            return False
        op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
        if op is None:
            return False
        if isinstance(expected, str):
            return op == expected
        return op in expected

    def _arange_len_and_name(self, call: ast.Call) -> tuple[int | None, str]:
        """Extract static length and symbolic name for `tl.arange(start, end)`."""
        if len(call.args) < 2:
            return None, "?"
        start_v = _extract_const_int(call.args[0], self.known_consts)
        end_v = _extract_const_int(call.args[1], self.known_consts)
        try:
            end_name = ast.unparse(call.args[1])
        except Exception:
            end_name = "?"
        if start_v is not None and end_v is not None and end_v > start_v:
            return end_v - start_v, end_name
        return None, end_name

    def _expr_has_vector(self, node: ast.AST, st: _KernelState) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and (
                sub.id in st.arange_vars
                or sub.id in st.i64_vec_vars
                or sub.id in st.unnarrowed_vec_loads
                or sub.id in st.i32_narrowed_vars
                or sub.id in st.vec_dims
            ):
                return True
            if isinstance(sub, ast.Call):
                op = _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs)
                if op == "arange":
                    return True
                if op in ("full", "zeros") and sub.args and isinstance(sub.args[0], (ast.List, ast.Tuple)):
                    if len(sub.args[0].elts) > 0:
                        return True
        return False

    def _expr_has_arange(self, node: ast.AST, st: _KernelState) -> bool:
        """True if `node` carries a contiguous `tl.arange(...)` lane coordinate.

        Does NOT descend into memory loads (`tl.load`), reductions (`tl.sum`/`max`/`min`/`argmax`/`argmin`/`dot`),
        atomics, or the boolean condition of `tl.where(cond, x, y)` so data-dependent gathered indices like
        `mapped_id = tl.load(...).to(tl.int32)` or `tok = tl.where(off < j, prior, current)` are never
        misclassified as contiguous `tl.arange` lane ranges (preventing false `A910C_TWO_SIDED_MASK_507035`
        fires on mandatory bounds guards such as `(mapped_id >= 0) & (mapped_id < num_phy_experts)`).
        """
        if isinstance(node, ast.Name):
            return node.id in st.arange_vars
        if isinstance(node, ast.Call):
            op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
            if op == "arange":
                return True
            if op in ("load", "sum", "max", "min", "argmax", "argmin", "dot", *_ATOMIC_OPS):
                return False
            if op == "where":
                x_arg = _kw_or_pos(node, "x", 1)
                y_arg = _kw_or_pos(node, "y", 2)
                return (x_arg is not None and self._expr_has_arange(x_arg, st)) or (
                    y_arg is not None and self._expr_has_arange(y_arg, st)
                )
            if isinstance(node.func, ast.Attribute) and self._expr_has_arange(node.func.value, st):
                return True
            return any(self._expr_has_arange(a, st) for a in node.args) or any(
                self._expr_has_arange(kw.value, st) for kw in node.keywords
            )
        if isinstance(node, ast.Compare):
            return False
        return any(self._expr_has_arange(child, st) for child in ast.iter_child_nodes(node))

    def _is_to_cast(self, node: ast.AST) -> tuple[ast.AST, ast.AST] | None:
        """If `node` is `expr.to(dtype)` or `tl.cast(expr, dtype)`, return `(expr, dtype_node)`."""
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
            dt = _dtype_arg_of_call(node, positional_idx=0)
            if dt is not None:
                return node.func.value, dt
        if _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs) == "cast":
            if node.args:
                dt = _dtype_arg_of_call(node, positional_idx=1)
                if dt is not None:
                    return node.args[0], dt
        return None

    def _is_vector_load_call(self, node: ast.AST, st: _KernelState) -> bool:
        """True only when `tl.load(...)` operates on a vector pointer or vector mask (not scalar masked loads)."""
        if not self._is_tl_call(node, "load"):
            return False
        assert isinstance(node, ast.Call)
        ptr = _kw_or_pos(node, "pointer", 0)
        if ptr is not None and self._expr_has_vector(ptr, st):
            return True
        mask = _kw_or_pos(node, "mask", 1)
        return mask is not None and self._expr_has_vector(mask, st)

    def _dtype_of_full_or_zeros(self, call: ast.Call, op: str) -> ast.AST | None:
        pos_idx = 2 if op == "full" else 1
        return _dtype_arg_of_call(call, positional_idx=pos_idx)

    def _infer_expr_dtype_bytes(self, node: ast.AST, st: _KernelState) -> int | None:
        cast_info = self._is_to_cast(node)
        if cast_info is not None:
            return _dtype_bytes_of_node(cast_info[1])
        if isinstance(node, ast.Name):
            if node.id in st.var_dtype_bytes:
                return st.var_dtype_bytes[node.id]
            return self.call_param_dtype_bytes.get(node.id)
        if isinstance(node, ast.UnaryOp):
            return self._infer_expr_dtype_bytes(node.operand, st)
        if isinstance(node, ast.BinOp):
            lb = self._infer_expr_dtype_bytes(node.left, st)
            rb = self._infer_expr_dtype_bytes(node.right, st)
            if lb is not None and rb is not None:
                return max(lb, rb)
            return lb or rb
        if isinstance(node, ast.Subscript):
            return self._infer_expr_dtype_bytes(node.value, st)
        if isinstance(node, ast.Call):
            op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
            if op in ("full", "zeros"):
                return _dtype_bytes_of_node(self._dtype_of_full_or_zeros(node, op))
            if op == "load":
                ptr_arg = _kw_or_pos(node, "pointer", 0)
                if ptr_arg is not None:
                    root_ptr = self._resolve_root_ptr_name(ptr_arg, st)
                    if root_ptr is not None:
                        if root_ptr in self.call_param_dtype_bytes:
                            return self.call_param_dtype_bytes[root_ptr]
                        hint = _name_hint_dtype_bytes(root_ptr)
                        if hint is not None:
                            return hint
                return None
            if op == "where" and len(node.args) >= 3:
                return self._infer_expr_dtype_bytes(node.args[1], st) or self._infer_expr_dtype_bytes(node.args[2], st)
            if op in ("reshape", "expand_dims") and node.args:
                return self._infer_expr_dtype_bytes(node.args[0], st)
            if op in _ELEMENTWISE_TL_OPS and node.args:
                for a in node.args:
                    ab = self._infer_expr_dtype_bytes(a, st)
                    if ab is not None:
                        return ab
                if op in _FLOAT32_RESULT_TL_OPS:
                    return 4
        return None

    def _infer_expr_dims(self, node: ast.AST, st: _KernelState) -> tuple[tuple[int | None, ...], tuple[str, ...]]:
        """Infer `(shape_tuple, dim_name_tuple)` for 1D/2D/3D Triton vector/tile expressions."""
        if isinstance(node, ast.Name):
            if node.id in st.vec_dims:
                return st.vec_dims[node.id], st.vec_dim_names.get(node.id, ("?",) * len(st.vec_dims[node.id]))
            if node.id in st.arange_vars:
                return (st.arange_lens.get(node.id),), (st.arange_dim_names.get(node.id, node.id),)
            return (), ()

        if isinstance(node, ast.UnaryOp):
            return self._infer_expr_dims(node.operand, st)

        if isinstance(node, ast.Call):
            op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
            if op == "arange":
                ln, nm = self._arange_len_and_name(node)
                return (ln,), (nm,)
            if op == "load":
                ptr = _kw_or_pos(node, "pointer", 0)
                if ptr is not None:
                    return self._infer_expr_dims(ptr, st)
            if op in ("full", "zeros") and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
                dims: list[int | None] = []
                names: list[str] = []
                for el in node.args[0].elts:
                    dims.append(_extract_const_int(el, self.known_consts))
                    try:
                        names.append(ast.unparse(el))
                    except Exception:
                        names.append("?")
                return tuple(dims), tuple(names)
            if op == "expand_dims" and len(node.args) >= 1:
                base_d, base_n = self._infer_expr_dims(node.args[0], st)
                axis_arg = _kw_or_pos(node, "axis", 1)
                ax = _extract_const_int(axis_arg, self.known_consts) if axis_arg is not None else None
                if base_d and ax is not None:
                    out_d = list(base_d)
                    out_n = list(base_n)
                    pos = ax if ax >= 0 else len(out_d) + 1 + ax
                    pos = max(0, min(len(out_d), pos))
                    out_d.insert(pos, 1)
                    out_n.insert(pos, "1")
                    return tuple(out_d), tuple(out_n)
                return base_d, base_n
            if op == "reshape" and len(node.args) >= 2:
                shape_arg = node.args[1]
                elts = shape_arg.elts if isinstance(shape_arg, (ast.List, ast.Tuple)) else node.args[1:]
                r_dims: list[int | None] = []
                r_names: list[str] = []
                for el in elts:
                    r_dims.append(_extract_const_int(el, self.known_consts))
                    try:
                        r_names.append(ast.unparse(el))
                    except Exception:
                        r_names.append("?")
                if r_dims:
                    return tuple(r_dims), tuple(r_names)
                return self._infer_expr_dims(node.args[0], st)
            cast_info = self._is_to_cast(node)
            if cast_info is not None:
                return self._infer_expr_dims(cast_info[0], st)
            if op == "where" or op in _ELEMENTWISE_TL_OPS:
                cur_d: tuple[int | None, ...] = ()
                cur_n: tuple[str, ...] = ()
                for a in node.args:
                    ad, an = self._infer_expr_dims(a, st)
                    if ad:
                        cur_d, cur_n = _broadcast_merge_dims(cur_d, cur_n, ad, an)
                return cur_d, cur_n
            return (), ()

        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Tuple):
            elts = node.slice.elts
            if any(isinstance(el, ast.Constant) and el.value is None for el in elts):
                base_dims, base_names = self._infer_expr_dims(node.value, st)
                out_dims: list[int | None] = []
                out_names: list[str] = []
                b_idx = 0
                for el in elts:
                    if isinstance(el, ast.Constant) and el.value is None:
                        out_dims.append(1)
                        out_names.append("1")
                    else:
                        if b_idx < len(base_dims):
                            out_dims.append(base_dims[b_idx])
                            out_names.append(base_names[b_idx])
                        else:
                            out_dims.append(None)
                            out_names.append("?")
                        b_idx += 1
                return tuple(out_dims), tuple(out_names)

        if isinstance(node, ast.BinOp):
            ld, ln = self._infer_expr_dims(node.left, st)
            rd, rn = self._infer_expr_dims(node.right, st)
            return _broadcast_merge_dims(ld, ln, rd, rn)

        return (), ()

    def _expr_is_explicit_i64(self, node: ast.AST, st: _KernelState) -> bool:
        cast_info = self._is_to_cast(node)
        if cast_info is not None:
            _, dt = cast_info
            if _is_dtype_in(dt, _I64_DTYPE_NAMES):
                return True
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                return False

        if isinstance(node, ast.Name):
            return node.id in st.i64_vec_vars or node.id in st.i64_scalar_vars

        if isinstance(node, ast.Call):
            op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
            if op in ("full", "zeros"):
                return _is_dtype_in(self._dtype_of_full_or_zeros(node, op), _I64_DTYPE_NAMES)
            if op in ("minimum", "maximum") and node.args:
                return any(self._expr_is_explicit_i64(a, st) for a in node.args)
            if op == "where" and len(node.args) >= 3:
                return self._expr_is_explicit_i64(node.args[1], st) or self._expr_is_explicit_i64(node.args[2], st)
            if op == "arange":
                return False

        if isinstance(node, ast.BinOp):
            return self._expr_is_explicit_i64(node.left, st) or self._expr_is_explicit_i64(node.right, st)
        if isinstance(node, ast.UnaryOp):
            return self._expr_is_explicit_i64(node.operand, st)
        return False

    def _expr_has_i64_vector(self, node: ast.AST, st: _KernelState) -> bool:
        cast_info = self._is_to_cast(node)
        if cast_info is not None:
            inner, dt = cast_info
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                return False
            if _is_dtype_in(dt, _I64_DTYPE_NAMES):
                return self._expr_has_vector(inner, st)

        if isinstance(node, ast.Name):
            return node.id in st.i64_vec_vars

        if isinstance(node, ast.Call):
            op = _resolve_tl_call(node, self.tl_aliases, self.direct_tl_funcs)
            if op in ("full", "zeros"):
                dt = self._dtype_of_full_or_zeros(node, op)
                if _is_dtype_in(dt, _I64_DTYPE_NAMES) and node.args:
                    if isinstance(node.args[0], (ast.List, ast.Tuple)) and len(node.args[0].elts) > 0:
                        return True
            return False

        if isinstance(node, ast.BinOp):
            if self._expr_has_i64_vector(node.left, st) or self._expr_has_i64_vector(node.right, st):
                return True
            if isinstance(node.op, ast.Mult):
                if (self._expr_has_vector(node.left, st) and self._expr_is_explicit_i64(node.right, st)) or (
                    self._expr_has_vector(node.right, st) and self._expr_is_explicit_i64(node.left, st)
                ):
                    return True
            return False

        if isinstance(node, ast.Subscript):
            return self._expr_has_i64_vector(node.value, st)
        return False

    def _find_unnarrowed_vec_load_in_ptr(self, node: ast.AST, st: _KernelState) -> str | None:
        cast_info = self._is_to_cast(node)
        if cast_info is not None:
            inner, dt = cast_info
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                return None
            return self._find_unnarrowed_vec_load_in_ptr(inner, st)
        if isinstance(node, ast.Name):
            if node.id in st.unnarrowed_vec_loads:
                return node.id
            return None
        if self._is_vector_load_call(node, st):
            return "tl.load(...)"
        for child in ast.iter_child_nodes(node):
            hit = self._find_unnarrowed_vec_load_in_ptr(child, st)
            if hit is not None:
                return hit
        return None

    def _has_i64_pointer_cast(self, node: ast.AST) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                op = _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs)
                if op == "pointer_type" and sub.args and _is_dtype_in(sub.args[0], _I64_DTYPE_NAMES):
                    return True
        return False

    def _offset_key(self, node: ast.AST) -> str:
        clean = _strip_broadcast_subscripts(node)
        try:
            return ast.unparse(clean)
        except Exception:
            return type(clean).__name__

    def _extract_mask_bounds(self, node: ast.AST, st: _KernelState) -> dict[str, set[str]]:
        clean = _strip_broadcast_subscripts(node)
        if isinstance(clean, ast.Name):
            src = st.mask_bounds.get(clean.id)
            return {k: set(v) for k, v in src.items()} if src else {}

        if isinstance(clean, ast.BinOp) and isinstance(clean.op, ast.BitAnd):
            merged = self._extract_mask_bounds(clean.left, st)
            for k, v in self._extract_mask_bounds(clean.right, st).items():
                merged.setdefault(k, set()).update(v)
            return merged

        if isinstance(clean, ast.BinOp) and isinstance(clean.op, ast.Mult):
            lb = self._extract_mask_bounds(clean.left, st)
            rb = self._extract_mask_bounds(clean.right, st)
            if lb and rb:
                merged = {k: set(v) for k, v in lb.items()}
                for k, v in rb.items():
                    merged.setdefault(k, set()).update(v)
                return merged
            return {}

        if isinstance(clean, ast.BoolOp) and isinstance(clean.op, ast.And):
            merged = {}
            for val in clean.values:
                for k, v in self._extract_mask_bounds(val, st).items():
                    merged.setdefault(k, set()).update(v)
            return merged

        if isinstance(clean, ast.Call) and _resolve_tl_call(clean, self.tl_aliases, self.direct_tl_funcs) == "logical_and":
            merged = {}
            for arg in clean.args:
                for k, v in self._extract_mask_bounds(arg, st).items():
                    merged.setdefault(k, set()).update(v)
            return merged

        if isinstance(clean, ast.Compare):
            bounds: dict[str, set[str]] = {}
            operands = [clean.left, *clean.comparators]
            for left_op, cmp_op, right_op in zip(operands, clean.ops, operands[1:]):
                l_has = self._expr_has_arange(left_op, st)
                r_has = self._expr_has_arange(right_op, st)
                if l_has == r_has:
                    continue
                if l_has:
                    vec_node, scalar_node = _strip_broadcast_subscripts(left_op), right_op
                    k = self._offset_key(vec_node)
                    if isinstance(cmp_op, (ast.Gt, ast.GtE)):
                        if (
                            isinstance(cmp_op, ast.GtE)
                            and _is_constant_zero(scalar_node)
                            and isinstance(vec_node, ast.Name)
                            and vec_node.id in st.unshifted_arange_vars
                        ):
                            continue
                        bounds.setdefault(k, set()).add("lo")
                    elif isinstance(cmp_op, (ast.Lt, ast.LtE)):
                        bounds.setdefault(k, set()).add("hi")
                else:
                    scalar_node, vec_node = left_op, _strip_broadcast_subscripts(right_op)
                    k = self._offset_key(vec_node)
                    if isinstance(cmp_op, (ast.Lt, ast.LtE)):
                        if (
                            isinstance(cmp_op, ast.LtE)
                            and _is_constant_zero(scalar_node)
                            and isinstance(vec_node, ast.Name)
                            and vec_node.id in st.unshifted_arange_vars
                        ):
                            continue
                        bounds.setdefault(k, set()).add("lo")
                    elif isinstance(cmp_op, (ast.Gt, ast.GtE)):
                        bounds.setdefault(k, set()).add("hi")
            return bounds

        return {}

    def _resolve_root_ptr_name(self, expr: ast.AST, st: _KernelState) -> str | None:
        base = _extract_base_ptr_name(expr)
        seen: set[str] = set()
        while base is not None and base in st.ptr_aliases and base not in seen:
            seen.add(base)
            base = st.ptr_aliases[base][0]
        return base

    def _expand_ptr_offset_terms(self, expr: ast.AST, st: _KernelState) -> tuple[str | None, str, list[str]]:
        """Resolve `p0 + offs` where `p0 = out_ptr + base` into `(root_ptr, normalized_str, additive_terms)`."""
        root = self._resolve_root_ptr_name(expr, st)
        if root is None:
            return None, "", []
        raw_terms = _split_additive_terms(expr)
        expanded: list[str] = []
        for t in raw_terms:
            if t == root:
                continue
            if t in st.ptr_aliases and st.ptr_aliases[t][0] == root:
                for sub_t in _split_additive_terms(st.ptr_aliases[t][1]):
                    if sub_t != root:
                        expanded.append(sub_t)
            else:
                expanded.append(t)
        return root, " + ".join(expanded), expanded

    # ------------------------------------------------------------------
    # Rule 6: ASCEND-UB-OVERFLOW (192 KiB Unified Buffer Static Budget)
    # ------------------------------------------------------------------

    def _check_ub_budget_on_call(self, call_node: ast.Call, op: str, st: _KernelState) -> None:
        # Operands/accumulators feeding `tl.dot(...)` live on Ascend AIC Cube (512 KiB L1 / 256 KiB L0C),
        # NOT 192 KiB AIV Vector UB. For `tl.store`, check live flow-sensitive `st.cube_l0c_vars` so a
        # post-dot vector epilogue (`acc = acc * scale`) invalidates Fixpipe L0C->GM exemption.
        if id(call_node) in self._cube_dot_call_ids:
            return
        if op == "store":
            val_arg = _kw_or_pos(call_node, "value", 1)
            if val_arg is not None and self._is_pure_cube_l0c_expr(val_arg, st):
                return
        if op in ("zeros", "full"):
            dims, names = self._infer_expr_dims(call_node, st)
            groups, _is_auto = self._resolve_shape_config_groups(dims, names)
            if groups:
                elem_b = _dtype_bytes_of_node(self._dtype_of_full_or_zeros(call_node, op)) or 4
                # For each launch site, check whether at least one autotune config fits (min within group);
                # take worst across distinct launch sites (max across groups).
                best_shape = max((min(g, key=math.prod) for g in groups), key=math.prod)
                buf_bytes = math.prod(best_shape) * elem_b
                if buf_bytes > _UB_HARD_LIMIT_BYTES:
                    self._emit(
                        "ASCEND-UB-OVERFLOW",
                        "error",
                        call_node,
                        f"Static `tl.{op}({', '.join(names)})` requires {buf_bytes // 1024} KiB "
                        f"({buf_bytes * 8:,} bits) > 192 KiB ({_UB_HARD_LIMIT_BYTES * 8:,} bits) Ascend AIV UB limit.",
                        "Tile along inner dimensions so active UB buffers stay <= 96 KiB (single-buffer payload <= 16-32 KiB).",
                    )
                elif buf_bytes > _UB_WARN_LIMIT_BYTES:
                    self._emit(
                        "ASCEND-UB-OVERFLOW",
                        "warning",
                        call_node,
                        f"Static `tl.{op}({', '.join(names)})` uses {buf_bytes // 1024} KiB (> 160 KiB safe margin of 192 KiB UB).",
                        "Reduce tile dimensions to preserve headroom for BiShengHIR double-buffering and offset tensors.",
                    )
            return

        if op not in ("load", "store"):
            return
        ptr_arg = _kw_or_pos(call_node, "pointer", 0)
        if ptr_arg is None:
            return
        dims, names = self._infer_expr_dims(ptr_arg, st)
        if not dims:
            return

        # Infer element bytes from store value / pointer dtype; track whether 4B FP32 was assumed
        inferred_b: int | None = None
        if op == "store":
            val_arg = _kw_or_pos(call_node, "value", 1)
            if val_arg is not None:
                inferred_b = self._infer_expr_dtype_bytes(val_arg, st)
        if inferred_b is None:
            root_ptr = self._resolve_root_ptr_name(ptr_arg, st)
            if root_ptr is not None:
                inferred_b = self.call_param_dtype_bytes.get(root_ptr) or _name_hint_dtype_bytes(root_ptr)
        elem_b = inferred_b if inferred_b is not None else 4
        dtype_assumed = inferred_b is None

        # Case A: Per-launch / per-autotune-group resolved tile shapes -> exact byte/bit UB budget check.
        # Under `@triton.autotune`, Triton skips oversized configs that trigger OutOfResources and picks
        # a legal smaller config, so we only flag UB overflow when NO legal config exists for a launch site.
        groups, is_autotuned = self._resolve_shape_config_groups(dims, names)
        if groups:
            best_shape = max((min(g, key=math.prod) for g in groups), key=math.prod)
            elems = math.prod(best_shape)
            db_factor = 2 if self._loop_depth > 0 else 1
            payload_bytes = elems * elem_b * db_factor
            offset_bytes = (elems * 4) if len(best_shape) >= 3 else 0
            est_bytes = payload_bytes + offset_bytes
            shape_str = "x".join(str(d) for d in best_shape)
            auto_note = " (even smallest `@triton.autotune` config overflows)" if is_autotuned else ""
            if est_bytes > _UB_HARD_LIMIT_BYTES:
                # For 2D loads/stores whose element dtype wasn't explicitly known, downgrade to warning
                # if the tile fits comfortably under FP16/BF16 (2B), keeping error if even FP16 overflows.
                if dtype_assumed and len(best_shape) == 2 and (elems * 2 * db_factor) <= _UB_HARD_LIMIT_BYTES:
                    self._emit(
                        "ASCEND-UB-OVERFLOW",
                        "warning",
                        call_node,
                        f"2D `tl.{op}` tile ({shape_str}) reaches ~{est_bytes // 1024} KiB assuming FP32 4B "
                        f"({'2x double-buffered in loop' if db_factor == 2 else 'single-buffered'}) > 192 KiB UB{auto_note} "
                        "(fits at <= 192 KiB if FP16/BF16 2B).",
                        "Confirm input/output tensor dtype is FP16/BF16 or shrink tile dimensions so FP32 UB stays <= 160 KiB.",
                    )
                else:
                    self._emit(
                        "ASCEND-UB-OVERFLOW",
                        "error",
                        call_node,
                        f"Tile `tl.{op}` shape ({shape_str}) requires ~{est_bytes // 1024} KiB "
                        f"({est_bytes * 8:,} bits, {'2x double-buffered in loop' if db_factor == 2 else 'single-buffered'}) "
                        f"> 192 KiB (1,572,864 bits) Ascend AIV UB limit{auto_note} (cf. Ascend/sglang#1238).",
                        "Flatten contiguous 3D copies into UB-bounded 1D chunks (<= 16 KiB single-buffer, BLOCK_SIZE <= 4096 FP32) "
                        "or tile inner 2D axes (e.g., BLOCK_V <= 64, BLOCK_K <= 64) with scalar outer head loops.",
                    )
            elif est_bytes > _UB_WARN_LIMIT_BYTES:
                self._emit(
                    "ASCEND-UB-OVERFLOW",
                    "warning",
                    call_node,
                    f"Tile `tl.{op}` shape ({shape_str}) estimated at ~{est_bytes // 1024} KiB "
                    f"(> 160 KiB safe margin of 192 KiB Ascend AIV UB){auto_note}.",
                    "Shrink tile dimensions or split inner axis into loops to leave headroom for offsets and masks.",
                )
            return

        # Case B: Unbounded 3D broadcast tile inside a loop (exact `Ascend/sglang#1238` Qwen3.6 pattern!)
        # Require >= 3 non-unit dimensions (exclude degenerate `(1, H, D)` tiles) and exclude standard
        # RoPE `(H, D // 2, 2)` `tl.split`/`tl.join` even/odd pair reshapes.
        non_unit_dims = sum(1 for d in dims if d is None or d > 1)
        is_rope_pair_split = (
            len(dims) == 3
            and dims[-1] == 2
            and self._kernel_has_split_join
            and len(names) >= 2
            and ("// 2" in names[-2] or "//2" in names[-2])
        )
        if non_unit_dims >= 3 and not is_rope_pair_split and self._loop_depth > 0:
            dim_desc = ", ".join(names)
            pow2_note = ""
            if any(nm in self.untiled_pow2_args for nm in names):
                pow2_note = " with untiled `triton.next_power_of_2(...)` host dimensions"
            self._emit(
                "ASCEND-UB-OVERFLOW",
                "error",
                call_node,
                f"Unbounded {len(dims)}D broadcast `tl.{op}` tile ({dim_desc}) inside a loop{pow2_note} "
                "risks BiShengHIR 192 KiB (1,572,864-bit) UB overflow under double-buffering "
                "(e.g., FP32 `(2, 128, 128)` -> 256 KiB = 2,097,152 bits in Ascend/sglang#1238).",
                "Eliminate 3D broadcast tiles inside loops: flatten contiguous copies to UB-bounded 1D chunks "
                "(`<= 16 KiB` payload) or loop over the outer axis with bounded 2D `(BLOCK_V, BLOCK_K)` tiles.",
            )

    def _is_pure_cube_l0c_expr(self, expr: ast.AST, st: _KernelState) -> bool:
        """True if `expr` is directly an unmodified AIC L0C `tl.dot` accumulator (or pure Fixpipe cast)."""
        if isinstance(expr, ast.Name):
            return expr.id in st.cube_l0c_vars
        if isinstance(expr, ast.Call):
            op = _resolve_tl_call(expr, self.tl_aliases, self.direct_tl_funcs)
            if op == "dot":
                return True
            if op == "cast" and expr.args:
                return self._is_pure_cube_l0c_expr(expr.args[0], st)
        cast_info = self._is_to_cast(expr)
        if cast_info is not None:
            return self._is_pure_cube_l0c_expr(cast_info[0], st)
        return False

    # ------------------------------------------------------------------
    # Rule 7: ASCEND-INT32-LONGCTX (32K-1M Long-Context int32 Overflow)
    # ------------------------------------------------------------------

    def _is_small_unroll_or_step_factor(self, node: ast.AST) -> bool:
        """True only for tiny constants (`<= 8`) or explicit unroll/step tokens (NEVER `BLOCK_DIM`/`NUM_BLOCK`)."""
        c = _extract_const_int(node, self.known_consts)
        if c is not None:
            return abs(c) < _CHAINED_OUTER_MIN_CONST
        if isinstance(node, ast.Name):
            low = node.id.lower()
            return low in _SMALL_UNROLL_FACTOR_TOKENS or low.endswith(("_unroll", "_step"))
        return False

    def _is_pure_1d_tile_step_factor(self, node: ast.AST) -> bool:
        """True if `node` is a 1D tile/partition/unroll step (`BLOCK`, `TILE_H`, `per_core`) rather than a tensor axis."""
        c = _extract_const_int(node, self.known_consts)
        if c is not None and abs(c) < _CHAINED_OUTER_MIN_CONST:
            return True
        names = [sub.id.lower() for sub in ast.walk(node) if isinstance(sub, ast.Name)]
        if not names:
            return False
        for low in names:
            if low.startswith(("num_", "n_")) or low.endswith(("_num", "_count", "_cnt")):
                return False
            if any(bad in low for bad in _NON_TILE_STEP_AXIS_TOKENS):
                return False
        return all(
            low in _PURE_1D_TILE_STEP_EXACT
            or low.startswith(_PURE_1D_TILE_STEP_PREFIXES)
            or low.endswith(_PURE_1D_TILE_STEP_SUFFIXES)
            for low in names
        )

    def _is_i32_risky_index(self, node: ast.AST, st: _KernelState) -> tuple[bool, bool, bool, str]:
        """Return `(is_risky, is_explicit_or_table_idx, has_outer_prod, label)` for an operand of `*`."""
        if self._expr_is_explicit_i64(node, st):
            return False, False, False, ""
        cast_info = self._is_to_cast(node)
        if cast_info is not None:
            _, dt = cast_info
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                try:
                    lbl = ast.unparse(node)
                except Exception:
                    lbl = "<int32_cast>"
                return True, True, False, lbl
            return False, False, False, ""
        if self._is_scalar_index_table_load(node, st):
            try:
                lbl = ast.unparse(node)
            except Exception:
                lbl = "tl.load(...)"
            return True, True, False, lbl
        if self._is_tl_call(node, "program_id"):
            return True, False, False, "tl.program_id(...)"
        if isinstance(node, ast.Name):
            if node.id in st.explicit_i32_idx_vars:
                return True, True, False, node.id
            if node.id in st.i32_outer_prod_vars:
                return True, False, True, node.id
            if node.id in st.pid_i32_vars:
                return True, False, False, node.id
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            lr, le, lp, llbl = self._is_i32_risky_index(node.left, st)
            rr, re_, rp, rlbl = self._is_i32_risky_index(node.right, st)
            if lr or rr:
                return True, (le or re_), (lp or rp), (llbl if lr else rlbl)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            lr, le, lp, llbl = self._is_i32_risky_index(node.left, st)
            rr, re_, rp, rlbl = self._is_i32_risky_index(node.right, st)
            if lr or rr:
                other = node.right if lr else node.left
                is_exp = le or re_
                already_outer = lp or rp
                try:
                    lbl = ast.unparse(node)
                except Exception:
                    lbl = llbl if lr else rlbl
                if already_outer or is_exp:
                    return True, is_exp, True, lbl
                # A 1D tile coordinate (`pid * BLOCK`, `block_idx * BLOCK_SIZE`, `pid * per_core`) stays
                # 1-axis (`has_outer_prod=False`) while PRESERVING `is_risky=True` so any subsequent
                # multi-axis product (`* k_head_num * D`) or pool stride still fires!
                if self._is_pure_1d_tile_step_factor(other):
                    return True, False, False, lbl
                return True, False, True, lbl
        if isinstance(node, ast.Subscript):
            return self._is_i32_risky_index(node.value, st)
        return False, False, False, ""

    @staticmethod
    def _is_small_metadata_stride_name(low: str) -> bool:
        return low in _SMALL_METADATA_STRIDE_EXACT or any(low.startswith(p) for p in _SMALL_METADATA_STRIDE_PREFIXES)

    @staticmethod
    def _is_pool_stride_name(low: str) -> bool:
        return any(tok in low for tok in _LONGCTX_POOL_STRIDE_TOKENS) or (
            "stride" in low and any(k in low for k in ("cache", "pool", "slot", "kv_"))
        )

    def _is_pool_or_any_stride(self, node: ast.AST) -> tuple[bool, bool, str]:
        """Return `(is_pool_or_large_stride, is_any_stride, label)` for the multiplier side of an offset `*`."""
        c = _extract_const_int(node, self.known_consts)
        if c is not None and abs(c) >= _LARGE_STRIDE_CONST_THRESHOLD:
            return True, True, str(c)
        if isinstance(node, ast.Name):
            low = node.id.lower()
            if self._is_pool_stride_name(low):
                return True, True, node.id
            if self._is_small_metadata_stride_name(low):
                return False, False, ""
            if "stride" in low:
                return False, True, node.id
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            low = node.value.id.lower()
            if self._is_pool_stride_name(low):
                try:
                    return True, True, ast.unparse(node)
                except Exception:
                    return True, True, node.value.id
            if self._is_small_metadata_stride_name(low):
                return False, False, ""
            if "stride" in low:
                try:
                    return False, True, ast.unparse(node)
                except Exception:
                    return False, True, node.value.id
        return False, False, ""

    def _classify_longctx_int32_mul(self, mul_node: ast.BinOp, st: _KernelState) -> tuple[str, str, str] | None:
        """Return `(severity, message, fix_hint)` if `mul_node` is a long-context `int32` overflow risk, else `None`."""
        if self._expr_is_explicit_i64(mul_node.left, st) or self._expr_is_explicit_i64(mul_node.right, st):
            return None

        for idx_side, stride_side in ((mul_node.left, mul_node.right), (mul_node.right, mul_node.left)):
            is_risky, is_explicit_idx, has_outer_prod, idx_lbl = self._is_i32_risky_index(idx_side, st)
            if not is_risky:
                continue
            is_pool_stride, is_any_stride, stride_lbl = self._is_pool_or_any_stride(stride_side)

            # Case 1 (error): pool/cache/layer/slot/large-const stride, OR explicit int32 table/cast * any non-metadata stride
            if is_pool_stride or (is_explicit_idx and is_any_stride):
                return (
                    "error",
                    f"Signed `int32` multiplication `{idx_lbl} * {stride_lbl}` in pointer arithmetic risks "
                    "silent wrap-around OOB on 32K–1M long context or >4 GiB KV/state pools "
                    "(cf. FlagMega `dsa_paged_attention` & Qwen3.6 `mamba_state_update`).",
                    f"Promote at least one factor to `tl.int64` before multiplying: "
                    f"`tl.cast({idx_lbl}, tl.int64) * tl.cast({stride_lbl}, tl.int64)`.",
                )

            # Case 2 (error): chained 2-axis int32 product like `(token * PADDED_HEADS + heads) * DIM`
            if has_outer_prod:
                if self._is_small_unroll_or_step_factor(stride_side):
                    continue
                try:
                    rhs_s = ast.unparse(stride_side)
                except Exception:
                    rhs_s = "<dim>"
                return (
                    "error",
                    f"Chained `int32` multi-axis pointer offset `({idx_lbl}) * {rhs_s}` overflows `INT32_MAX` "
                    "at long sequences / large batches (cf. Qwen4 `prepare_qli_query` at tokens >= 262,144).",
                    "Promote the outer row/token index to `tl.int64` (`tl.cast(token, tl.int64) * PADDED_HEADS`) "
                    "before multiplying by inner dimensions.",
                )
        return None

    def _check_longctx_int32_mul(self, mul_node: ast.BinOp, st: _KernelState, *, in_pointer_context: bool) -> None:
        if not in_pointer_context:
            return
        hit = self._classify_longctx_int32_mul(mul_node, st)
        if hit is not None:
            sev, msg, fix = hit
            self._emit("ASCEND-INT32-LONGCTX", sev, mul_node, msg, fix)

    def _iter_pointer_expr_nodes(self, expr: ast.AST) -> list[ast.AST]:
        """Yield AST nodes in pointer-address position, skipping non-`base` args of `tl.make_block_ptr`."""
        nodes: list[ast.AST] = []
        stack: list[ast.AST] = [expr]
        while stack:
            sub = stack.pop()
            if isinstance(sub, ast.Call) and _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs) == "make_block_ptr":
                base_arg = _kw_or_pos(sub, "base", 0)
                if base_arg is not None:
                    stack.append(base_arg)
                continue
            nodes.append(sub)
            stack.extend(ast.iter_child_nodes(sub))
        return nodes

    def _scan_pointer_expr_for_int32_overflow(self, ptr_expr: ast.AST, st: _KernelState) -> None:
        for sub in self._iter_pointer_expr_nodes(ptr_expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                self._check_longctx_int32_mul(sub, st, in_pointer_context=True)
            elif isinstance(sub, ast.Name) and sub.id in st.tainted_i32_offset_vars:
                tainted_mul = st.tainted_i32_offset_vars[sub.id]
                self._check_longctx_int32_mul(tainted_mul, st, in_pointer_context=True)

    # ------------------------------------------------------------------
    # Rule 8: ASCEND-CROSS-CORE-WRITE (Sub-32B Strided Cross-AIV Writes)
    # ------------------------------------------------------------------

    def _check_cross_core_write(self, call_node: ast.Call, st: _KernelState) -> None:
        if not self._is_strided_core_kernel:
            return
        ptr_arg = _kw_or_pos(call_node, "pointer", 0)
        val_arg = _kw_or_pos(call_node, "value", 1)
        mask_arg = _kw_or_pos(call_node, "mask", 2)
        if ptr_arg is None or val_arg is None:
            return

        # Scalar stores (0D, e.g. `tl.store(scale_pos, row_scale)`) are NOT partial-block vector MTE3 writes
        is_vec_store = self._expr_has_vector(ptr_arg, st) or self._expr_has_vector(val_arg, st)
        if not is_vec_store:
            return

        dims, names = self._infer_expr_dims(ptr_arg, st)
        if not dims:
            dims, names = self._infer_expr_dims(val_arg, st)
        inferred_b = self._infer_expr_dtype_bytes(val_arg, st)
        root_ptr, offset_str, offset_terms = self._expand_ptr_offset_terms(ptr_arg, st)
        if inferred_b is None and root_ptr is not None:
            inferred_b = self.call_param_dtype_bytes.get(root_ptr) or _name_hint_dtype_bytes(root_ptr)
        elem_b = inferred_b if inferred_b is not None else 4

        # Sub-case 8A (error / warning): Statically known vector write width < 32 bytes across strided cores.
        # Under `@triton.autotune`, tiny-batch fallback configs (e.g. `block_l=1` alongside `block_l=8..96`
        # for contiguous `token_offsets[:, None]` writes) are only selected for tiny batches, so only flag
        # when NO `>= 32B` autotune config exists for a launch site (`min` over launch sites of `max` in group).
        groups, _is_auto_cc = self._resolve_shape_config_groups(dims, names)
        if groups:
            smallest_shape = min((max(g, key=math.prod) for g in groups), key=math.prod)
            elems = math.prod(smallest_shape)
            # `elems == 1` (`tl.arange(0, 1)` scalar store idiom for reduced 1-element tensors) is not a
            # multi-element sub-32B MTE3 vector burst.
            if elems == 1:
                return
            write_bytes = elems * elem_b
            if 0 < write_bytes < 32:
                self._emit(
                    "ASCEND-CROSS-CORE-WRITE",
                    "error",
                    call_node,
                    f"Strided cross-AIV vector `tl.store` writes only {write_bytes} bytes "
                    f"({'x'.join(str(d) for d in smallest_shape)} x {elem_b}B < 32B Ascend DMA block), allowing adjacent cores "
                    "to contend/clobber inside the same 32-byte DMA block / 64B cache line (cf. Qwen4 `prepare_qli_query`).",
                    "Switch from strided `pid + offset * num_progs` to contiguous 32B-aligned core groups "
                    "(`TASKS_PER_GROUP = 32 // row_bytes`, `start_group = pid * base_groups + ...`) so no two cores share a 32B block.",
                )
                return
            if inferred_b is None and self._is_explicit_strided_interleave and 0 < elems <= 16:
                self._emit(
                    "ASCEND-CROSS-CORE-WRITE",
                    "warning",
                    call_node,
                    f"Strided cross-AIV vector `tl.store` of {elems} elements with unannotated dtype writes < 32B "
                    f"if target is int8 ({elems}B) or fp16 ({elems * 2}B), risking cross-core 32B DMA block contention.",
                    "If storing int8/fp16/bf16, switch to contiguous 32B-aligned core groups (`TASKS_PER_GROUP`) "
                    "or explicitly document/cast to 4B FP32.",
                )
                return

        # Sub-case 8B (error): Host module defines a tile tuple (e.g. `HEAD_TILES = (4, 8, 16, ...)`)
        # bound to this kernel's caller (or single-kernel module) whose 1D vector write is < 32 bytes!
        if len(dims) == 1 and names and not groups:
            dim_nm = names[0]
            dim_low = dim_nm.lower()
            min_known: int | None = None
            if any(tok in dim_low for tok in ("padded_head", "head_block", "head_tile", "group_block", "padded")):
                for tup_name, vals in self.module_int_tuples.items():
                    tup_bound = (tup_name in self.referenced_tuples) or (self.total_kernels_in_module == 1)
                    if tup_bound and any(tok in tup_name.lower() for tok in ("head", "tile", "group")) and vals:
                        cand_min = min(v for v in vals if v > 0)
                        if cand_min * elem_b < 32:
                            min_known = cand_min
                            break
            if min_known is not None and 0 < min_known * elem_b < 32:
                self._emit(
                    "ASCEND-CROSS-CORE-WRITE",
                    "error",
                    call_node,
                    f"Strided cross-AIV vector `tl.store` on `{dim_nm}` can write {min_known * elem_b} bytes "
                    f"({min_known} x {elem_b}B < 32B Ascend DMA block), causing cross-core 32B DMA block contention "
                    "(cf. Qwen4 `prepare_qli_query` at `PADDED_HEADS in {4, 8}`).",
                    "Partition cores by contiguous 32-byte output groups (`TASKS_PER_GROUP = (32 // elem_bytes) // BLOCK`, "
                    "`start_group = pid * base_groups + ...`) instead of strided per-token interleaving.",
                )
                return

        # Sub-case 8C (warning): Redundant unmasked + masked double-write to the SAME output slice
        # (requires explicit strided-interleave OR identical normalized offset; skips provably disjoint shifted tiles)
        if root_ptr is not None:
            if mask_arg is None:
                sites = st.unmasked_vec_store_sites.setdefault(root_ptr, [])
                site_entry = (offset_str, offset_terms)
                if site_entry not in sites:
                    sites.append(site_entry)
            elif root_ptr in st.unmasked_vec_store_sites:
                prev_sites = st.unmasked_vec_store_sites[root_ptr]
                overlaps = False
                for prev_str, prev_terms in prev_sites:
                    if prev_str == offset_str:
                        overlaps = True
                        break
                    # Check if current store is just a disjoint shifted tile (`prev_terms` strictly subset of `offset_terms`
                    # with an extra constant/block offset like `+ BLOCK`)
                    prev_set = set(prev_terms)
                    cur_set = set(offset_terms)
                    if prev_set and prev_set < cur_set:
                        continue
                    if self._is_explicit_strided_interleave:
                        overlaps = True
                        break
                if overlaps:
                    self._emit(
                        "ASCEND-CROSS-CORE-WRITE",
                        "warning",
                        call_node,
                        f"Masked vector `tl.store` overwrites `{root_ptr}` after an earlier unmasked `tl.store` "
                        "in a strided-core kernel (2x redundant HBM write traffic + partial-32B masked boundary risk; "
                        "cf. Qwen4 `prepare_qli_query`).",
                        "Merge active and padding values in registers via `tl.where(active, val, pad)` and issue a single "
                        "unmasked contiguous 32B-aligned `tl.store` per output tile.",
                    )

    def _inspect_expr_calls(self, node: ast.AST, st: _KernelState) -> None:
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            op = _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs)
            if op is None:
                continue

            # Rule 1: Ban tl.atomic_or on AIV
            if op == "atomic_or":
                self._emit(
                    "A910C_ATOMIC_OR_LIVELOCK",
                    "error",
                    sub,
                    "`tl.atomic_or` livelocks at 100% AICore on Ascend 910C (CANN 9.0.0 / Triton 3.2.0).",
                    "Eliminate `tl.atomic_or` on AIV cores; coalesce word bitmasks in UB via unique-owner arbitration "
                    "or 2D equality matrices and commit with `tl.store`.",
                )

            # Rule 2: Ban int64 / un-narrowed indirect vector tl.atomic_add
            if op == "atomic_add":
                ptr_arg = _kw_or_pos(sub, "pointer", 0)
                val_arg = _kw_or_pos(sub, "val", 1)
                reasons: list[str] = []
                if val_arg is not None and self._expr_is_explicit_i64(val_arg, st):
                    reasons.append("atomic value expression is `int64`/`uint64`")
                if ptr_arg is not None:
                    if self._has_i64_pointer_cast(ptr_arg):
                        reasons.append("pointer is cast to `int64`/`uint64`")
                    if self._expr_has_i64_vector(ptr_arg, st):
                        reasons.append("vector scatter offset is `int64`/`uint64`")
                    unnarrowed = self._find_unnarrowed_vec_load_in_ptr(ptr_arg, st)
                    if unnarrowed is not None:
                        reasons.append(
                            f"indirect vector scatter index `{unnarrowed}` from `tl.load(...)` is not explicitly "
                            "narrowed with `.to(tl.int32)` (livelocks when input tensor dtype is `torch.int64`)"
                        )
                if reasons:
                    self._emit(
                        "A910C_INT64_ATOMIC_ADD_LIVELOCK",
                        "error",
                        sub,
                        "High-risk `tl.atomic_add` livelock on Ascend 910C (CANN 9.0.0 / Triton 3.2.0): "
                        + "; ".join(reasons)
                        + ".",
                        "Keep scalar row bases in `tl.int64`, explicitly cast indirect vector scatter indices with "
                        "`.to(tl.int32)`, pass `tl.int32` values (e.g. `tl.full([B], 1, dtype=tl.int32)`), and coalesce "
                        "duplicate indices inside UB for `int64`/tiny-vocab workloads.",
                    )

            # Rule 3: Ban two-sided masks `(offs >= lo) & (offs < hi)` on tl.load / tl.store / tl.atomic_*
            if op in _MEM_OPS:
                mask_arg = _kw_or_pos(sub, "mask", 2 if op in ("store", *_ATOMIC_OPS) else 1)
                if mask_arg is not None:
                    bounds = self._extract_mask_bounds(mask_arg, st)
                    two_sided = sorted(k for k, sides in bounds.items() if "lo" in sides and "hi" in sides)
                    if two_sided:
                        self._emit(
                            "A910C_TWO_SIDED_MASK_507035",
                            "error",
                            sub,
                            f"Two-sided range mask on `{', '.join(two_sided)}` passed to `tl.{op}` triggers "
                            "`507035 ADDR_MISALIGN` (`vec error info: 0xad000000cc`) on Ascend 910C Triton 3.2.0 "
                            "when the lower bound lands mid-block.",
                            "Rebase the vector load/store start to `out_lo = tl.maximum(start, lo)` and "
                            "`out_hi = tl.minimum(start + BLOCK_SIZE, hi)`, guard `if out_lo < out_hi:`, and use "
                            "a single-sided prefix mask `lane < (out_hi - out_lo)`.",
                        )

                # Rule 7: Long-context int32 overflow inside memory pointer arithmetic
                ptr_arg = _kw_or_pos(sub, "pointer", 0)
                if ptr_arg is not None:
                    self._scan_pointer_expr_for_int32_overflow(ptr_arg, st)

            # Rule 4 (kernel-side hardcoded non-64B stride in 2D nibble/bit-pack load)
            if op == "load":
                ptr_arg = _kw_or_pos(sub, "pointer", 0)
                if ptr_arg is not None:
                    self._check_kernel_hardcoded_pack_stride(sub, ptr_arg)

            # Rule 6: Ascend 192 KiB UB static capacity budget check
            if op in ("zeros", "full", "load", "store"):
                self._check_ub_budget_on_call(sub, op, st)

            # Rule 8: Cross-AIV non-32B-aligned vector write check
            if op == "store":
                self._check_cross_core_write(sub, st)

    def _check_kernel_hardcoded_pack_stride(self, call_node: ast.Call, ptr_arg: ast.AST) -> None:
        """Catch hardcoded non-16-int32 row stride inside a 2D bit/nibble-pack `tl.load`."""
        has_2d_pack = False
        has_pack_ptr_name = False
        hardcoded_odd_row_stride: int | None = None
        for sub in ast.walk(ptr_arg):
            if isinstance(sub, ast.Name):
                low = sub.id.lower()
                if any(kw in low for kw in _PACK_CONTEXT_KEYWORDS):
                    has_pack_ptr_name = True
            if isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Tuple):
                if any(isinstance(el, ast.Constant) and el.value is None for el in sub.slice.elts):
                    has_2d_pack = True
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                for var_side, const_side in ((sub.left, sub.right), (sub.right, sub.left)):
                    if isinstance(var_side, ast.Name) and any(
                        tok in var_side.id.lower() for tok in ("row", "token_idx", "req", "batch")
                    ):
                        c = _extract_const_int(const_side, self.module_consts)
                        if c is not None and c > 0 and c % 16 != 0 and c % 8 == 0:
                            hardcoded_odd_row_stride = c
        if has_2d_pack and hardcoded_odd_row_stride is not None and (
            has_pack_ptr_name or self._kernel_has_bitpack_context
        ):
            self._emit(
                "A910C_UNALIGNED_PACK_STRIDE_507035",
                "error",
                call_node,
                f"Hardcoded 2D pack row stride `{hardcoded_odd_row_stride}` (not a multiple of 16 int32 / 64 bytes) "
                "triggers `507035 ADDR_MISALIGN` (`vec error info: 0xd000000fb`) on Ascend 910C.",
                "Pad packed `int32` row strides to a multiple of 16 int32s (64 bytes), e.g., `padded_words = (num_words + 1) & ~1`.",
            )

    def _expr_is_direct_pid_i32(self, node: ast.AST, st: _KernelState) -> bool:
        """True if `node` derives directly from `tl.program_id(...)` in `int32` (without `//` tile division)."""
        if self._expr_is_explicit_i64(node, st):
            return False
        if self._is_tl_call(node, "program_id"):
            return True
        if isinstance(node, ast.Name):
            return node.id in st.pid_i32_vars
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return self._expr_is_direct_pid_i32(node.left, st) or self._expr_is_direct_pid_i32(node.right, st)
        return False

    def _is_scalar_index_table_load(self, node: ast.AST, st: _KernelState) -> bool:
        """True if `node` is a scalar `tl.load(...)` from a block/page/slot/state index table."""
        if not self._is_tl_call(node, "load") or self._is_vector_load_call(node, st):
            return False
        assert isinstance(node, ast.Call)
        ptr = _kw_or_pos(node, "pointer", 0)
        if ptr is None:
            return False
        base = _extract_base_ptr_name(ptr)
        if base is None:
            return False
        low = base.lower()
        return any(tok in low for tok in _INDEX_TABLE_PTR_TOKENS)

    def _find_tainted_i32_mul(self, expr: ast.AST, st: _KernelState) -> ast.BinOp | None:
        for sub in self._iter_pointer_expr_nodes(expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Mult):
                if self._classify_longctx_int32_mul(sub, st) is not None:
                    return sub
            elif isinstance(sub, ast.Name) and sub.id in st.tainted_i32_offset_vars:
                return st.tainted_i32_offset_vars[sub.id]
        return None

    def _check_assignment_pointer_offset_overflow(self, target_name: str, value: ast.AST, st: _KernelState) -> bool:
        """Check `base = page * 16777216 + ...` or `ptr = x_ptr + pid * stride` assignments.

        Returns True if the assignment was evaluated directly in pointer/offset context.
        """
        low = target_name.lower()
        looks_like_offset_or_ptr = (
            any(tok in low for tok in ("ptr", "addr", "base", "off", "offset"))
            or any(
                isinstance(n, ast.Name) and n.id in self._ptr_param_names
                for n in ast.walk(value)
            )
        )
        if looks_like_offset_or_ptr:
            self._scan_pointer_expr_for_int32_overflow(value, st)
            return True
        return False

    def _update_assignment(self, target_name: str, value: ast.AST, st: _KernelState) -> None:
        # Check offset/pointer int32 overflow immediately if target/RHS is pointer-context,
        # otherwise track tainted int32 multiplication for deferred emission when added to a pointer.
        checked_as_ptr = self._check_assignment_pointer_offset_overflow(target_name, value, st)
        tainted_mul = None if checked_as_ptr else self._find_tainted_i32_mul(value, st)

        # Track pointer alias `p0 = out_ptr + base` so Sub-case 8C resolves aliases cleanly
        alias_root = self._resolve_root_ptr_name(value, st)
        is_ptr_alias = (
            alias_root is not None
            and (alias_root in self._ptr_param_names or alias_root in st.ptr_aliases)
            and isinstance(value, (ast.Name, ast.BinOp))
        )

        # Compute derived facts from RHS BEFORE clearing stale tags
        bounds = self._extract_mask_bounds(value, st)
        is_arange_call = self._is_tl_call(value, "arange")
        arange_ln, arange_nm = self._arange_len_and_name(value) if is_arange_call else (None, "")  # type: ignore[arg-type]
        has_arange_expr = self._expr_has_arange(value, st)
        expr_dims, expr_dim_names = self._infer_expr_dims(value, st)
        expr_dtype_b = self._infer_expr_dtype_bytes(value, st)
        cast_info = self._is_to_cast(value)
        is_vec_load = self._is_vector_load_call(value, st)
        is_scalar_idx_load = self._is_scalar_index_table_load(value, st)
        inherited_unnarrowed = self._find_unnarrowed_vec_load_in_ptr(value, st)
        has_i64_vec = self._expr_has_i64_vector(value, st)
        is_explicit_i64 = self._expr_is_explicit_i64(value, st)
        has_vec = self._expr_has_vector(value, st)
        is_direct_pid_i32 = self._expr_is_direct_pid_i32(value, st)
        is_cast_inner_vec = (
            cast_info is not None
            and (self._expr_has_vector(cast_info[0], st) or self._is_vector_load_call(cast_info[0], st))
        )
        is_cube_l0c_rhs = self._is_pure_cube_l0c_expr(value, st) or (
            isinstance(value, ast.Call) and id(value) in self._cube_dot_acc_init_ids
        )
        # Track chained outer int32 product like `dest_base = token * PADDED_HEADS` vs 1D tile-step
        # coordinates like `ih0 = pid_h * TILE_H`, `first = pid * per_core` (which preserve `pid_i32_vars`).
        is_1d_tile_coord_i32 = False
        is_outer_prod_i32 = False
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult) and not is_explicit_i64:
            lr, le, lp, _ = self._is_i32_risky_index(value.left, st)
            rr, re_, rp, _ = self._is_i32_risky_index(value.right, st)
            if lr or rr:
                other = value.right if lr else value.left
                if (le or re_ or lp or rp) or not self._is_pure_1d_tile_step_factor(other):
                    is_outer_prod_i32 = True
                else:
                    is_1d_tile_coord_i32 = True

        # Update local constexpr integer constants if value is a compile-time constant
        c_val = _extract_const_int(value, self.known_consts)
        if c_val is not None:
            self.known_consts[target_name] = c_val

        # Clear previous tags for target_name
        st.arange_vars.discard(target_name)
        st.unshifted_arange_vars.discard(target_name)
        st.arange_lens.pop(target_name, None)
        st.arange_dim_names.pop(target_name, None)
        st.vec_dims.pop(target_name, None)
        st.vec_dim_names.pop(target_name, None)
        st.var_dtype_bytes.pop(target_name, None)
        st.i64_scalar_vars.discard(target_name)
        st.i64_vec_vars.discard(target_name)
        st.i32_narrowed_vars.discard(target_name)
        st.unnarrowed_vec_loads.pop(target_name, None)
        st.mask_bounds.pop(target_name, None)
        st.pid_i32_vars.discard(target_name)
        st.explicit_i32_idx_vars.discard(target_name)
        st.i32_outer_prod_vars.discard(target_name)
        st.tainted_i32_offset_vars.pop(target_name, None)
        st.ptr_aliases.pop(target_name, None)
        st.cube_l0c_vars.discard(target_name)

        if is_cube_l0c_rhs:
            st.cube_l0c_vars.add(target_name)

        if is_ptr_alias and alias_root is not None:
            st.ptr_aliases[target_name] = (alias_root, value)
        if tainted_mul is not None:
            st.tainted_i32_offset_vars[target_name] = tainted_mul

        if expr_dtype_b is not None:
            st.var_dtype_bytes[target_name] = expr_dtype_b

        if expr_dims:
            st.vec_dims[target_name] = expr_dims
            st.vec_dim_names[target_name] = expr_dim_names

        # 1. Mask bounds provenance
        if bounds:
            st.mask_bounds[target_name] = bounds

        # 2. Vector arange provenance
        if is_arange_call:
            st.arange_vars.add(target_name)
            st.unshifted_arange_vars.add(target_name)
            st.arange_lens[target_name] = arange_ln
            st.arange_dim_names[target_name] = arange_nm
        elif has_arange_expr and not isinstance(value, ast.Compare) and not bounds:
            if not self._is_tl_call(value, {"load", "sum", "max", "min"}):
                st.arange_vars.add(target_name)
                if len(expr_dims) == 1:
                    st.arange_lens[target_name] = expr_dims[0]
                    st.arange_dim_names[target_name] = expr_dim_names[0]

        # 3. Direct int32 pid / 1D tile-step / outer-product provenance
        if (is_direct_pid_i32 or is_1d_tile_coord_i32) and not has_vec:
            st.pid_i32_vars.add(target_name)
        if is_outer_prod_i32 and not has_vec:
            st.i32_outer_prod_vars.add(target_name)
        if is_scalar_idx_load:
            st.explicit_i32_idx_vars.add(target_name)

        # 4. Dtype & indirect vector load provenance
        if cast_info is not None:
            _, dt = cast_info
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                if is_cast_inner_vec:
                    st.i32_narrowed_vars.add(target_name)
                else:
                    # Explicit scalar `.to(tl.int32)` (e.g. FlagMega `page = tl.load(...).to(tl.int32)`)
                    st.explicit_i32_idx_vars.add(target_name)
                return
            if _is_dtype_in(dt, _I64_DTYPE_NAMES):
                if is_cast_inner_vec:
                    st.i64_vec_vars.add(target_name)
                else:
                    st.i64_scalar_vars.add(target_name)
                return

        if is_vec_load or inherited_unnarrowed is not None:
            st.unnarrowed_vec_loads[target_name] = getattr(value, "lineno", self.fn.lineno)
            if has_i64_vec:
                st.i64_vec_vars.add(target_name)
            return

        if has_i64_vec:
            st.i64_vec_vars.add(target_name)
        elif is_explicit_i64 and not has_vec:
            st.i64_scalar_vars.add(target_name)

    def _walk_stmts(self, stmts: list[ast.stmt], st: _KernelState) -> _KernelState:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                self._inspect_expr_calls(stmt.value, st)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        self._update_assignment(tgt.id, stmt.value, st)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.annotation is not None and isinstance(stmt.target, ast.Name):
                    try:
                        if "constexpr" in ast.unparse(stmt.annotation):
                            self._constexpr_params.add(stmt.target.id)
                    except Exception:
                        pass
                if stmt.value is not None:
                    self._inspect_expr_calls(stmt.value, st)
                    if isinstance(stmt.target, ast.Name):
                        self._update_assignment(stmt.target.id, stmt.value, st)
            elif isinstance(stmt, ast.AugAssign):
                self._inspect_expr_calls(stmt.value, st)
                if isinstance(stmt.target, ast.Name):
                    tname = stmt.target.id
                    checked_ptr = self._check_assignment_pointer_offset_overflow(tname, stmt.value, st)
                    if not checked_ptr:
                        tmul = self._find_tainted_i32_mul(stmt.value, st)
                        if tmul is not None:
                            st.tainted_i32_offset_vars[tname] = tmul
                    if isinstance(stmt.op, (ast.BitAnd, ast.Mult)):
                        extra_bounds = self._extract_mask_bounds(stmt.value, st)
                        if extra_bounds:
                            dst = st.mask_bounds.setdefault(tname, {})
                            for k, v in extra_bounds.items():
                                dst.setdefault(k, set()).update(v)
                    if self._expr_has_i64_vector(stmt.value, st):
                        st.i64_vec_vars.add(tname)
                    if self._find_unnarrowed_vec_load_in_ptr(stmt.value, st) is not None:
                        st.unnarrowed_vec_loads.setdefault(tname, getattr(stmt, "lineno", self.fn.lineno))
                    if (
                        isinstance(stmt.op, ast.Add)
                        and isinstance(stmt.value, ast.Call)
                        and _resolve_tl_call(stmt.value, self.tl_aliases, self.direct_tl_funcs) == "dot"
                    ):
                        st.cube_l0c_vars.add(tname)
                    else:
                        st.cube_l0c_vars.discard(tname)
            elif isinstance(stmt, ast.Expr):
                self._inspect_expr_calls(stmt.value, st)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self._inspect_expr_calls(stmt.value, st)
            elif isinstance(stmt, ast.If):
                self._inspect_expr_calls(stmt.test, st)
                self._check_scfif_ub_yield(stmt, st)
                then_st = self._walk_stmts(stmt.body, st.copy())
                else_st = self._walk_stmts(stmt.orelse, st.copy())
                st = _KernelState.merge_branches(
                    then_st,
                    else_st,
                    propagate_single_branch_stores=(not stmt.orelse),
                )
            elif isinstance(stmt, (ast.For, ast.While)):
                if isinstance(stmt, ast.For):
                    self._inspect_expr_calls(stmt.iter, st)
                else:
                    self._inspect_expr_calls(stmt.test, st)
                loop_st = st.copy()
                # Propagate int64 / strided-pid loop induction variable dtype from `range(...)` / `tl.range(...)`
                if isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Call):
                    iter_fn = _attr_name(stmt.iter.func)
                    if iter_fn in ("range", "tl.range") and stmt.iter.args:
                        loop_var = stmt.target.id
                        if any(self._expr_is_explicit_i64(a, st) for a in stmt.iter.args):
                            loop_st.i64_scalar_vars.add(loop_var)
                            loop_st.pid_i32_vars.discard(loop_var)
                        elif len(stmt.iter.args) == 3 and self._expr_is_direct_pid_i32(stmt.iter.args[0], st):
                            loop_st.pid_i32_vars.add(loop_var)
                self._loop_depth += 1
                try:
                    loop_st = self._walk_stmts(stmt.body, loop_st)
                    loop_st = self._walk_stmts(stmt.orelse, loop_st)
                finally:
                    self._loop_depth -= 1
                st = _KernelState.merge_branches(st, loop_st, propagate_single_branch_stores=True)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    self._inspect_expr_calls(item.context_expr, st)
                st = self._walk_stmts(stmt.body, st)
            elif isinstance(stmt, ast.Try):
                try_st = self._walk_stmts(stmt.body, st.copy())
                merged = try_st
                for h in stmt.handlers:
                    h_st = self._walk_stmts(h.body, st.copy())
                    merged = _KernelState.merge_branches(merged, h_st)
                if stmt.orelse:
                    merged = self._walk_stmts(stmt.orelse, merged)
                if stmt.finalbody:
                    merged = self._walk_stmts(stmt.finalbody, merged)
                st = merged
        return st


def _is_triton_launch_call(node: ast.AST, jit_kernel_names: set[str]) -> bool:
    """Detect `my_kernel[grid](...)` Triton launch syntax in a host function."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Subscript):
        return False
    target = node.func.value
    if isinstance(target, ast.Name):
        return target.id in jit_kernel_names or target.id.endswith("_kernel")
    if isinstance(target, ast.Attribute):
        return target.attr in jit_kernel_names or target.attr.endswith("_kernel")
    return False


def _extract_2d_cols_expr(call: ast.Call) -> ast.AST | None:
    """Extract the column-count AST expression from a 2D `torch.empty/zeros/ones/full` call."""
    size_kw = None
    for kw in call.keywords:
        if kw.arg == "size":
            size_kw = kw.value
            break
    if size_kw is not None and isinstance(size_kw, (ast.Tuple, ast.List)) and len(size_kw.elts) == 2:
        return size_kw.elts[1]
    if len(call.args) >= 1 and isinstance(call.args[0], (ast.Tuple, ast.List)) and len(call.args[0].elts) == 2:
        return call.args[0].elts[1]
    if len(call.args) >= 2 and not isinstance(call.args[0], (ast.Tuple, ast.List)):
        if _attr_name(call.func) != "full":
            return call.args[1]
    return None


def _unwrap_tensor_passthrough(node: ast.AST) -> ast.AST:
    """Unwrap `.contiguous()` / `.detach()` calls to recover underlying tensor base."""
    cur = node
    while (
        isinstance(cur, ast.Call)
        and isinstance(cur.func, ast.Attribute)
        and cur.func.attr in ("contiguous", "detach")
        and len(cur.args) == 0
    ):
        cur = cur.func.value
    return cur


@dataclass
class _HostState:
    consts: dict[str, int] = field(default_factory=dict)
    divs: dict[str, int] = field(default_factory=dict)
    byte_2d_buffers: dict[str, tuple[int, str, int | None, int]] = field(default_factory=dict)

    def copy(self) -> _HostState:
        return _HostState(
            consts=dict(self.consts),
            divs=dict(self.divs),
            byte_2d_buffers=dict(self.byte_2d_buffers),
        )

    @staticmethod
    def _is_buf_aligned(info: tuple[int, str, int | None, int]) -> bool:
        _, _, exact_b, div_b = info
        return (exact_b % 64 == 0) if exact_b is not None else (div_b % 64 == 0)

    @classmethod
    def merge_branches(cls, then_st: _HostState, else_st: _HostState) -> _HostState:
        merged = cls()
        for k, v in then_st.consts.items():
            if else_st.consts.get(k) == v:
                merged.consts[k] = v
        all_div_keys = set(then_st.divs) | set(else_st.divs)
        for k in all_div_keys:
            td = then_st.divs.get(k, 1)
            ed = else_st.divs.get(k, 1)
            merged.divs[k] = max(1, math.gcd(td, ed))
        all_buf_keys = set(then_st.byte_2d_buffers) | set(else_st.byte_2d_buffers)
        for k in all_buf_keys:
            tb = then_st.byte_2d_buffers.get(k)
            eb = else_st.byte_2d_buffers.get(k)
            if tb is not None and not cls._is_buf_aligned(tb):
                merged.byte_2d_buffers[k] = tb
            elif eb is not None and not cls._is_buf_aligned(eb):
                merged.byte_2d_buffers[k] = eb
            elif tb is not None:
                merged.byte_2d_buffers[k] = tb
            elif eb is not None:
                merged.byte_2d_buffers[k] = eb
        return merged


def _match_single_branch_even_pad(stmt: ast.If) -> str | None:
    """Match `if x % 2 == 1: x += 1` (or `if x & 1: x = x + 1`) with no else branch."""
    if stmt.orelse or len(stmt.body) != 1:
        return None
    parity = _is_parity_check(stmt.test)
    if parity is None:
        return None
    var_name, is_odd = parity
    if not is_odd:
        return None
    body_stmt = stmt.body[0]
    if (
        isinstance(body_stmt, ast.AugAssign)
        and isinstance(body_stmt.target, ast.Name)
        and body_stmt.target.id == var_name
        and isinstance(body_stmt.op, ast.Add)
        and _is_constant_one(body_stmt.value)
    ):
        return var_name
    if (
        isinstance(body_stmt, ast.Assign)
        and len(body_stmt.targets) == 1
        and isinstance(body_stmt.targets[0], ast.Name)
        and body_stmt.targets[0].id == var_name
        and _is_var_plus_one(body_stmt.value, var_name)
    ):
        return var_name
    return None


def _analyze_host_function(
    fn: ast.FunctionDef,
    *,
    filename: str,
    jit_kernel_names: set[str],
    module_has_triton_kernels: bool,
    module_consts: dict[str, int],
) -> list[TritonLintFinding]:
    """Analyze Triton host launcher / helper for 64B packed row-stride alignment and launch-tax."""
    launches_triton = any(_is_triton_launch_call(n, jit_kernel_names) for n in ast.walk(fn))
    if not launches_triton and not module_has_triton_kernels:
        return []

    findings: list[TritonLintFinding] = []
    seen: set[tuple[str, int]] = set()

    def _emit(rule_id: str, severity: str, node: ast.AST, message: str, fix_hint: str) -> None:
        line = getattr(node, "lineno", fn.lineno)
        col = getattr(node, "col_offset", 0)
        if (rule_id, line) in seen:
            return
        seen.add((rule_id, line))
        findings.append(
            TritonLintFinding(
                rule_id=rule_id,
                severity=severity,
                filename=filename,
                line=line,
                col=col,
                function=fn.name,
                message=message,
                fix_hint=fix_hint,
            )
        )

    def _check_byte_alloc(call: ast.Call, st: _HostState) -> tuple[int, str, int | None, int] | None:
        if not (isinstance(call.func, ast.Attribute) and call.func.attr in _TORCH_ALLOC_FNS):
            return None
        dt = _dtype_arg_of_call(call, positional_idx=None)
        if not _is_dtype_in(dt, _BYTE_TORCH_DTYPES):
            return None
        col_expr = _extract_2d_cols_expr(call)
        if col_expr is None:
            return None
        exact_b, div_b = _expr_const_and_divisor(col_expr, st.consts, st.divs)
        try:
            col_s = ast.unparse(col_expr)
        except Exception:
            col_s = "<expr>"
        return (getattr(call, "lineno", fn.lineno), col_s, exact_b, div_b)

    def _resolve_byte_buf(expr: ast.AST, st: _HostState) -> tuple[int, str, int | None, int] | None:
        base = _unwrap_tensor_passthrough(expr)
        if isinstance(base, ast.Name) and base.id in st.byte_2d_buffers:
            return st.byte_2d_buffers[base.id]
        if isinstance(base, ast.Call):
            return _check_byte_alloc(base, st)
        return None

    def _check_view_i32(call: ast.Call, st: _HostState) -> None:
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "view"):
            return
        dt = _dtype_arg_of_call(call, positional_idx=0)
        if not _is_dtype_in(dt, _I32_TORCH_DTYPES):
            return
        info = _resolve_byte_buf(call.func.value, st)
        if info is None:
            return
        _alloc_line, col_s, exact_b, div_b = info
        aligned = (exact_b % 64 == 0) if exact_b is not None else (div_b % 64 == 0)
        if not aligned:
            detail = (
                f"constant width `{exact_b}` bytes (`% 64 = {exact_b % 64}`)"
                if exact_b is not None
                else f"width `{col_s}` (only provably divisible by `{div_b}` bytes, not `64` bytes / `16 * int32`)"
            )
            _emit(
                "A910C_UNALIGNED_PACK_STRIDE_507035",
                "error",
                call,
                f"2D `int8`/`uint8` scratch buffer viewed as `torch.int32` has non-64B-aligned row stride: {detail}. "
                "Odd 32-bit word counts produce `stride_i32 % 16 == 8` and trigger `507035 ADDR_MISALIGN` "
                "(`vec error info: 0xd000000fb`) on Ascend 910C.",
                "Pad the word width to an even count (`padded_words = (num_words + 1) & ~1`) or 64-byte multiple "
                "(`(cols + 63) & ~63`) before `.view(torch.int32)`.",
            )

    def _inspect_host_expr(expr: ast.AST, st: _HostState) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call):
                _check_view_i32(sub, st)
                if launches_triton and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("zeros", "zeros_like"):
                        _emit(
                            "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
                            "warning",
                            sub,
                            f"Host `torch.{sub.func.attr}(...)` inside Triton launcher adds extra device clear "
                            "kernel launch overhead on Ascend 910C.",
                            "Prefer `torch.empty(...)` + fused inline clearing inside the Triton kernel (or an "
                            "all-core fused clear kernel); collapses 7 kernels (`2025 us`) -> 1 kernel (`95 us`).",
                        )
                    elif sub.func.attr in ("index_put_", "index_fill_"):
                        _emit(
                            "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
                            "warning",
                            sub,
                            f"Host `.{sub.func.attr}(...)` inside Triton launcher expands into multi-kernel "
                            "`aclnnIndexPutImpl_IndexPutV2` + `BroadcastTo` overhead (~137 us on 910C).",
                            "Replace indexed host zeroing with fused in-kernel row clearing on active request IDs.",
                        )

    def _bind_host_var(name: str, val: ast.AST, st: _HostState) -> None:
        exact_v, div_v = _expr_const_and_divisor(val, st.consts, st.divs)
        if exact_v is not None:
            st.consts[name] = exact_v
        else:
            st.consts.pop(name, None)
        st.divs[name] = div_v
        binfo = _resolve_byte_buf(val, st)
        if binfo is not None:
            st.byte_2d_buffers[name] = binfo
        else:
            st.byte_2d_buffers.pop(name, None)

    def _walk_host_stmts(stmts: list[ast.stmt], st: _HostState) -> _HostState:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                val = stmt.value
                _inspect_host_expr(val, st)

                if launches_triton and _is_constant_zero(val):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Subscript) and not _is_pure_slice_subscript(tgt.slice):
                            _emit(
                                "A910C_HOST_ZERO_INDEXPUT_LAUNCH_TAX",
                                "warning",
                                stmt,
                                "Host indexed zero assignment (`tensor[idx] = 0`) inside Triton launcher triggers "
                                "`aclnnIndexPutImpl_IndexPutV2` + `BroadcastTo` (~137 us launch tax on Ascend 910C).",
                                "Eliminate host `tensor[idx] = 0` by fusing row clearing into the Triton kernel "
                                "(or a single all-core clear kernel); verified `5.06x-9.39x` faster clearing on 910C.",
                            )

                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        _bind_host_var(tgt.id, val, st)

            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    _inspect_host_expr(stmt.value, st)
                    if isinstance(stmt.target, ast.Name):
                        _bind_host_var(stmt.target.id, stmt.value, st)

            elif isinstance(stmt, ast.AugAssign):
                _inspect_host_expr(stmt.value, st)
                if isinstance(stmt.target, ast.Name):
                    tname = stmt.target.id
                    cur_c = st.consts.get(tname)
                    cur_d = st.divs.get(tname, 1)
                    rc, rd = _expr_const_and_divisor(stmt.value, st.consts, st.divs)
                    st.byte_2d_buffers.pop(tname, None)
                    if isinstance(stmt.op, ast.Add):
                        if cur_c is not None and rc is not None:
                            nv = cur_c + rc
                            st.consts[tname] = nv
                            st.divs[tname] = 64 if nv == 0 else abs(nv)
                        else:
                            st.consts.pop(tname, None)
                            st.divs[tname] = max(1, math.gcd(cur_d, rd))
                    elif isinstance(stmt.op, ast.Sub):
                        if cur_c is not None and rc is not None:
                            nv = cur_c - rc
                            st.consts[tname] = nv
                            st.divs[tname] = 64 if nv == 0 else abs(nv)
                        else:
                            st.consts.pop(tname, None)
                            st.divs[tname] = max(1, math.gcd(cur_d, rd))
                    elif isinstance(stmt.op, ast.Mult):
                        if cur_c is not None and rc is not None:
                            nv = cur_c * rc
                            st.consts[tname] = nv
                            st.divs[tname] = 64 if nv == 0 else abs(nv)
                        else:
                            st.consts.pop(tname, None)
                            st.divs[tname] = max(1, cur_d * rd)
                    else:
                        st.consts.pop(tname, None)
                        st.divs[tname] = 1

            elif isinstance(stmt, ast.Expr):
                _inspect_host_expr(stmt.value, st)

            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    _inspect_host_expr(stmt.value, st)

            elif isinstance(stmt, ast.If):
                _inspect_host_expr(stmt.test, st)
                even_var = _match_single_branch_even_pad(stmt)
                if even_var is not None:
                    st.consts.pop(even_var, None)
                    st.divs[even_var] = max(2, st.divs.get(even_var, 1))
                else:
                    then_st = _walk_host_stmts(stmt.body, st.copy())
                    else_st = _walk_host_stmts(stmt.orelse, st.copy())
                    st = _HostState.merge_branches(then_st, else_st)

            elif isinstance(stmt, (ast.For, ast.While)):
                _inspect_host_expr(stmt.iter if isinstance(stmt, ast.For) else stmt.test, st)
                loop_st = _walk_host_stmts(stmt.body, st.copy())
                else_st = _walk_host_stmts(stmt.orelse, st.copy())
                st = _HostState.merge_branches(loop_st, else_st)

            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    _inspect_host_expr(item.context_expr, st)
                st = _walk_host_stmts(stmt.body, st)

            elif isinstance(stmt, ast.Try):
                try_st = _walk_host_stmts(stmt.body, st.copy())
                merged = try_st
                for h in stmt.handlers:
                    h_st = _walk_host_stmts(h.body, st.copy())
                    merged = _HostState.merge_branches(merged, h_st)
                if stmt.orelse:
                    merged = _walk_host_stmts(stmt.orelse, merged)
                if stmt.finalbody:
                    merged = _walk_host_stmts(stmt.finalbody, merged)
                st = merged
        return st

    init_state = _HostState(consts=dict(module_consts))
    _walk_host_stmts(fn.body, init_state)
    return findings


def _collect_module_context(
    tree: ast.Module,
) -> tuple[
    set[str],
    set[str],
    set[str],
    dict[str, str],
    dict[str, int],
    set[str],
    dict[str, tuple[int, ...]],
]:
    tl_aliases = {"tl"}
    triton_aliases = {"triton"}
    jit_aliases: set[str] = set()
    direct_tl_funcs: dict[str, str] = {}
    module_consts: dict[str, int] = {}
    module_bools: set[str] = set()
    module_int_tuples: dict[str, tuple[int, ...]] = {}

    def _scan_stmts(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name == "triton":
                        triton_aliases.add(alias.asname or "triton")
                    elif alias.name == "triton.language":
                        tl_aliases.add(alias.asname or "tl")
            elif isinstance(stmt, ast.ImportFrom):
                mod = stmt.module or ""
                for alias in stmt.names:
                    local_name = alias.asname or alias.name
                    if mod.endswith("triton_utils") or mod == "triton":
                        if alias.name == "tl" or alias.name == "language":
                            tl_aliases.add(local_name)
                        elif alias.name == "triton":
                            triton_aliases.add(local_name)
                        elif alias.name == "jit":
                            jit_aliases.add(local_name)
                    elif mod == "triton.language":
                        direct_tl_funcs[local_name] = alias.name
            elif isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, bool):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            module_bools.add(tgt.id)
                    continue
                val = _extract_const_int(stmt.value, module_consts)
                if val is not None:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            module_consts[tgt.id] = val
                elif isinstance(stmt.value, (ast.Tuple, ast.List)) and stmt.value.elts:
                    ints = [_extract_const_int(el, module_consts) for el in stmt.value.elts]
                    if all(v is not None for v in ints):
                        tup = tuple(int(v) for v in ints if v is not None)
                        for tgt in stmt.targets:
                            if isinstance(tgt, ast.Name):
                                module_int_tuples[tgt.id] = tup
            elif isinstance(stmt, ast.If):
                _scan_stmts(stmt.body)
                _scan_stmts(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                _scan_stmts(stmt.body)
                for h in stmt.handlers:
                    _scan_stmts(h.body)
                _scan_stmts(stmt.orelse)
                _scan_stmts(stmt.finalbody)

    _scan_stmts(tree.body)
    return tl_aliases, triton_aliases, jit_aliases, direct_tl_funcs, module_consts, module_bools, module_int_tuples


def _collect_kernel_call_hints(
    tree: ast.Module,
    jit_fns: list[ast.FunctionDef],
    host_fns: list[ast.FunctionDef],
    module_consts: dict[str, int],
    module_int_tuples: dict[str, tuple[int, ...]],
) -> tuple[
    dict[str, list[dict[str, int]]],
    dict[str, dict[str, int]],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    """Collect per-launch integer kwarg dicts, host tensor dtypes, tuple refs, and `next_power_of_2` args."""
    jit_params: dict[str, list[str]] = {fn.name: [a.arg for a in fn.args.args] for fn in jit_fns}
    jit_names = set(jit_params)
    call_configs: dict[str, list[dict[str, int]]] = {}
    param_dtypes: dict[str, dict[str, int]] = {}
    pow2_args: dict[str, set[str]] = {}
    ref_tuples: dict[str, set[str]] = {}

    # Map each host function to module tuples referenced directly or via 1-hop helper calls
    host_direct_tuples: dict[str, set[str]] = {}
    host_callees: dict[str, set[str]] = {}
    for hfn in host_fns:
        tups: set[str] = set()
        callees: set[str] = set()
        for n in ast.walk(hfn):
            if isinstance(n, ast.Name) and n.id in module_int_tuples:
                tups.add(n.id)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                callees.add(n.func.id)
        host_direct_tuples[hfn.name] = tups
        host_callees[hfn.name] = callees

    def _scan_fn_launches(scope_node: ast.AST, scope_tuples: set[str]) -> None:
        # Track local host tensor allocations (`out = torch.empty(..., dtype=torch.int8)`)
        local_dtypes: dict[str, int] = {}
        for sub in ast.walk(scope_node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                if isinstance(sub.value.func, ast.Attribute) and sub.value.func.attr in _TORCH_ALLOC_FNS:
                    dt = _dtype_arg_of_call(sub.value, positional_idx=None)
                    db = _dtype_bytes_of_node(dt)
                    if db is not None:
                        for tgt in sub.targets:
                            if isinstance(tgt, ast.Name):
                                local_dtypes[tgt.id] = db

        for node in ast.walk(scope_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Subscript):
                k_name = _attr_name(node.func.value)
                if k_name is None or k_name not in jit_names:
                    continue
                if scope_tuples:
                    ref_tuples.setdefault(k_name, set()).update(scope_tuples)
                cfg: dict[str, int] = {}
                p_names = jit_params[k_name]
                for idx, arg in enumerate(node.args):
                    if idx < len(p_names):
                        pname = p_names[idx]
                        if isinstance(arg, ast.Name) and arg.id in local_dtypes:
                            param_dtypes.setdefault(k_name, {}).setdefault(pname, local_dtypes[arg.id])
                        c_pos = _extract_const_int(arg, module_consts)
                        if c_pos is not None and c_pos > 0:
                            cfg[pname] = c_pos
                        elif isinstance(arg, ast.Call) and _attr_name(arg.func) == "next_power_of_2":
                            pow2_args.setdefault(k_name, set()).add(pname)
                for kw in node.keywords:
                    if kw.arg is None:
                        continue
                    if isinstance(kw.value, ast.Name) and kw.value.id in local_dtypes:
                        param_dtypes.setdefault(k_name, {}).setdefault(kw.arg, local_dtypes[kw.value.id])
                    c = _extract_const_int(kw.value, module_consts)
                    if c is not None and c > 0:
                        cfg[kw.arg] = c
                    elif isinstance(kw.value, ast.Call) and _attr_name(kw.value.func) == "next_power_of_2":
                        pow2_args.setdefault(k_name, set()).add(kw.arg)
                cfgs_list = call_configs.setdefault(k_name, [])
                if cfg not in cfgs_list:
                    cfgs_list.append(cfg)

    for hfn in host_fns:
        combined_tups = set(host_direct_tuples.get(hfn.name, set()))
        for callee in host_callees.get(hfn.name, set()):
            combined_tups |= host_direct_tuples.get(callee, set())
        _scan_fn_launches(hfn, combined_tups)

    # Also scan top-level module statements (scripts launching kernels outside functions)
    top_stmts = [s for s in tree.body if not isinstance(s, ast.FunctionDef)]
    if top_stmts:
        mod_slice = ast.Module(body=top_stmts, type_ignores=[])
        _scan_fn_launches(mod_slice, set(module_int_tuples))

    return call_configs, param_dtypes, pow2_args, ref_tuples


def lint_ascend_triton_source(
    code: str,
    *,
    filename: str = "<string>",
    target: str = "ascend-910c-triton",
    strict: bool = False,
) -> TritonLintReport:
    """Statically lint Python/Triton source for Ascend 910C live-verified landmines."""
    try:
        tree = ast.parse(code, filename=filename)
    except SyntaxError as exc:
        return TritonLintReport(
            target=target,
            files_scanned=1,
            kernels_scanned=0,
            strict=strict,
            findings=[
                TritonLintFinding(
                    rule_id="TRITON_SYNTAX_ERROR",
                    severity="error",
                    filename=filename,
                    line=exc.lineno or 1,
                    col=exc.offset or 0,
                    function="",
                    message=f"Fail-closed syntax error: {exc.msg}",
                    fix_hint="Fix the Python syntax error before running pre-flight static checks.",
                )
            ],
        )

    (
        tl_aliases,
        triton_aliases,
        jit_aliases,
        direct_tl_funcs,
        module_consts,
        module_bools,
        module_int_tuples,
    ) = _collect_module_context(tree)

    jit_fns: list[ast.FunctionDef] = []
    host_fns: list[ast.FunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if any(_is_triton_jit_decorator(d, triton_aliases, jit_aliases) for d in node.decorator_list):
                jit_fns.append(node)
            else:
                host_fns.append(node)

    jit_names = {fn.name for fn in jit_fns}
    module_has_triton_kernels = len(jit_fns) > 0
    call_configs, call_param_dtypes, call_pow2, ref_tuples = _collect_kernel_call_hints(
        tree, jit_fns, host_fns, module_consts, module_int_tuples
    )
    findings: list[TritonLintFinding] = []

    for fn in jit_fns:
        analyzer = _TritonKernelAnalyzer(
            fn,
            filename=filename,
            tl_aliases=tl_aliases,
            direct_tl_funcs=direct_tl_funcs,
            module_consts=module_consts,
            module_bools=module_bools,
            module_int_tuples=module_int_tuples,
            referenced_tuples=ref_tuples.get(fn.name, set()),
            total_kernels_in_module=len(jit_fns),
            call_configs=call_configs.get(fn.name, []),
            call_param_dtype_bytes=call_param_dtypes.get(fn.name, {}),
            untiled_pow2_args=call_pow2.get(fn.name, set()),
        )
        findings.extend(analyzer.analyze())

    for fn in host_fns:
        findings.extend(
            _analyze_host_function(
                fn,
                filename=filename,
                jit_kernel_names=jit_names,
                module_has_triton_kernels=module_has_triton_kernels,
                module_consts=module_consts,
            )
        )

    findings.sort(key=lambda f: (f.filename, f.line, f.col, f.rule_id))
    return TritonLintReport(
        target=target,
        files_scanned=1,
        kernels_scanned=len(jit_fns),
        findings=findings,
        strict=strict,
    )


def lint_ascend_triton_path(
    path: str | pathlib.Path,
    *,
    target: str = "ascend-910c-triton",
    strict: bool = False,
) -> TritonLintReport:
    """Lint a single `.py` file or recursively lint all `.py` files under a directory."""
    p = pathlib.Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path not found: {p}")
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*.py") if f.is_file())

    all_findings: list[TritonLintFinding] = []
    total_kernels = 0
    for f in files:
        code = f.read_text(encoding="utf-8", errors="replace")
        rep = lint_ascend_triton_source(code, filename=str(f), target=target, strict=strict)
        total_kernels += rep.kernels_scanned
        all_findings.extend(rep.findings)

    all_findings.sort(key=lambda item: (item.filename, item.line, item.col, item.rule_id))
    return TritonLintReport(
        target=target,
        files_scanned=len(files),
        kernels_scanned=total_kernels,
        findings=all_findings,
        strict=strict,
    )
