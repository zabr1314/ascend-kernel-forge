"""Static AST Pre-Flight Linter for Huawei Ascend 910C Triton Kernels (`v0.9.0`).

Catches 5 static patterns covering 4 live-silicon failure & launch-tax laws discovered on
Huawei Ascend 910C (`Ascend910_9362`, CANN 9.0.0, Triton 3.2.0) in milliseconds on CPU
with 0 NPU card-hours:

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
    """Match parity predicates on a variable `x`, returning `(var_name, is_odd_branch)`.

    Examples:
      - `x % 2 == 1` / `x % 2 != 0` / `x & 1` / `(x & 1) == 1` -> `(x, True)`
      - `x % 2 == 0` / `(x & 1) == 0` -> `(x, False)`
    """
    # Bare `x & 1` or `x % 2`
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
        # Recognize `p if p % 2 == 0 else p + 1` or `p + 1 if p % 2 == 1 else p`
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


@dataclass
class _KernelState:
    arange_vars: set[str] = field(default_factory=set)
    unshifted_arange_vars: set[str] = field(default_factory=set)
    i64_scalar_vars: set[str] = field(default_factory=set)
    i64_vec_vars: set[str] = field(default_factory=set)
    i32_narrowed_vars: set[str] = field(default_factory=set)
    unnarrowed_vec_loads: dict[str, int] = field(default_factory=dict)
    mask_bounds: dict[str, dict[str, set[str]]] = field(default_factory=dict)

    def copy(self) -> _KernelState:
        return _KernelState(
            arange_vars=set(self.arange_vars),
            unshifted_arange_vars=set(self.unshifted_arange_vars),
            i64_scalar_vars=set(self.i64_scalar_vars),
            i64_vec_vars=set(self.i64_vec_vars),
            i32_narrowed_vars=set(self.i32_narrowed_vars),
            unnarrowed_vec_loads=dict(self.unnarrowed_vec_loads),
            mask_bounds={k: {ok: set(ov) for ok, ov in v.items()} for k, v in self.mask_bounds.items()},
        )

    def merge_from(self, other: _KernelState) -> None:
        self.arange_vars |= other.arange_vars
        self.unshifted_arange_vars &= other.unshifted_arange_vars
        self.i64_scalar_vars |= other.i64_scalar_vars
        self.i64_vec_vars |= other.i64_vec_vars
        self.i32_narrowed_vars |= other.i32_narrowed_vars
        for k, v in other.unnarrowed_vec_loads.items():
            self.unnarrowed_vec_loads.setdefault(k, v)
        for k, m in other.mask_bounds.items():
            dst = self.mask_bounds.setdefault(k, {})
            for ok, ov in m.items():
                dst.setdefault(ok, set()).update(ov)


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
    ) -> None:
        self.fn = fn
        self.filename = filename
        self.tl_aliases = tl_aliases
        self.direct_tl_funcs = direct_tl_funcs
        self.module_consts = module_consts
        self.findings: list[TritonLintFinding] = []
        self._seen: set[tuple[str, int, str]] = set()
        self._kernel_has_bitpack_context = self._detect_bitpack_context()

    def _detect_bitpack_context(self) -> bool:
        """Return True if kernel contains nibble/bit-pack signals (shift ops or pack constants)."""
        for node in ast.walk(self.fn):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.RShift, ast.LShift)):
                return True
            if isinstance(node, ast.Name) and node.id in _PACK_CONST_NAMES:
                return True
        return False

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

    def _expr_has_vector(self, node: ast.AST, st: _KernelState) -> bool:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and (
                sub.id in st.arange_vars
                or sub.id in st.i64_vec_vars
                or sub.id in st.unnarrowed_vec_loads
                or sub.id in st.i32_narrowed_vars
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
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in st.arange_vars:
                return True
            if isinstance(sub, ast.Call) and _resolve_tl_call(sub, self.tl_aliases, self.direct_tl_funcs) == "arange":
                return True
        return False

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
        # tl.full(shape, value, dtype) -> positional index 2; tl.zeros(shape, dtype) -> positional index 1
        pos_idx = 2 if op == "full" else 1
        return _dtype_arg_of_call(call, positional_idx=pos_idx)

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
            # Multiplicative boolean mask composition: `(offs >= lo) * (offs < hi)`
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

            # Rule 4 (kernel-side hardcoded non-64B stride in 2D nibble/bit-pack load)
            if op == "load":
                ptr_arg = _kw_or_pos(sub, "pointer", 0)
                if ptr_arg is not None:
                    self._check_kernel_hardcoded_pack_stride(sub, ptr_arg)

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

    def _update_assignment(self, target_name: str, value: ast.AST, st: _KernelState) -> None:
        # Compute derived facts from RHS BEFORE clearing stale tags (handles `x = x.to(tl.int32)` cleanly)
        bounds = self._extract_mask_bounds(value, st)
        is_arange_call = self._is_tl_call(value, "arange")
        has_arange_expr = self._expr_has_arange(value, st)
        cast_info = self._is_to_cast(value)
        is_vec_load = self._is_vector_load_call(value, st)
        inherited_unnarrowed = self._find_unnarrowed_vec_load_in_ptr(value, st)
        has_i64_vec = self._expr_has_i64_vector(value, st)
        is_explicit_i64 = self._expr_is_explicit_i64(value, st)
        has_vec = self._expr_has_vector(value, st)
        is_cast_inner_vec = (
            cast_info is not None
            and (self._expr_has_vector(cast_info[0], st) or self._is_vector_load_call(cast_info[0], st))
        )

        # Clear previous tags for target_name
        st.arange_vars.discard(target_name)
        st.unshifted_arange_vars.discard(target_name)
        st.i64_scalar_vars.discard(target_name)
        st.i64_vec_vars.discard(target_name)
        st.i32_narrowed_vars.discard(target_name)
        st.unnarrowed_vec_loads.pop(target_name, None)
        st.mask_bounds.pop(target_name, None)

        # 1. Mask bounds provenance
        if bounds:
            st.mask_bounds[target_name] = bounds

        # 2. Vector arange provenance
        if is_arange_call:
            st.arange_vars.add(target_name)
            st.unshifted_arange_vars.add(target_name)
        elif has_arange_expr and not isinstance(value, ast.Compare) and not bounds:
            if not self._is_tl_call(value, {"load", "sum", "max", "min"}):
                st.arange_vars.add(target_name)

        # 3. Dtype & indirect vector load provenance (including intermediate-variable propagation)
        if cast_info is not None:
            _, dt = cast_info
            if _is_dtype_in(dt, _NARROW_INT_DTYPE_NAMES):
                st.i32_narrowed_vars.add(target_name)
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

    def _walk_stmts(self, stmts: list[ast.stmt], st: _KernelState) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                self._inspect_expr_calls(stmt.value, st)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        self._update_assignment(tgt.id, stmt.value, st)
            elif isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    self._inspect_expr_calls(stmt.value, st)
                    if isinstance(stmt.target, ast.Name):
                        self._update_assignment(stmt.target.id, stmt.value, st)
            elif isinstance(stmt, ast.AugAssign):
                self._inspect_expr_calls(stmt.value, st)
                if isinstance(stmt.target, ast.Name):
                    tname = stmt.target.id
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
            elif isinstance(stmt, ast.Expr):
                self._inspect_expr_calls(stmt.value, st)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    self._inspect_expr_calls(stmt.value, st)
            elif isinstance(stmt, ast.If):
                self._inspect_expr_calls(stmt.test, st)
                then_st = st.copy()
                else_st = st.copy()
                self._walk_stmts(stmt.body, then_st)
                self._walk_stmts(stmt.orelse, else_st)
                st.merge_from(then_st)
                st.merge_from(else_st)
            elif isinstance(stmt, (ast.For, ast.While)):
                if isinstance(stmt, ast.For):
                    self._inspect_expr_calls(stmt.iter, st)
                else:
                    self._inspect_expr_calls(stmt.test, st)
                loop_st = st.copy()
                self._walk_stmts(stmt.body, loop_st)
                self._walk_stmts(stmt.orelse, loop_st)
                st.merge_from(loop_st)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    self._inspect_expr_calls(item.context_expr, st)
                self._walk_stmts(stmt.body, st)
            elif isinstance(stmt, ast.Try):
                self._walk_stmts(stmt.body, st)
                for h in stmt.handlers:
                    self._walk_stmts(h.body, st)
                self._walk_stmts(stmt.orelse, st)
                self._walk_stmts(stmt.finalbody, st)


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
    # var_name -> (alloc_line, col_expr_str, exact_bytes_or_None, guaranteed_div_bytes)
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
        # Consts: only keep exact constants agreed by BOTH branches
        for k, v in then_st.consts.items():
            if else_st.consts.get(k) == v:
                merged.consts[k] = v
        # Divisors: gcd across both branches (conservatively fails closed if one branch is unaligned)
        all_div_keys = set(then_st.divs) | set(else_st.divs)
        for k in all_div_keys:
            td = then_st.divs.get(k, 1)
            ed = else_st.divs.get(k, 1)
            merged.divs[k] = max(1, math.gcd(td, ed))
        # Byte buffers: fail closed — if EITHER branch produces an unaligned buffer, retain it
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
    # Skip pure-PyTorch helper files that have neither Triton launches nor any @triton.jit kernels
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
) -> tuple[set[str], set[str], set[str], dict[str, str], dict[str, int]]:
    tl_aliases = {"tl"}
    triton_aliases = {"triton"}
    jit_aliases: set[str] = set()
    direct_tl_funcs: dict[str, str] = {}
    module_consts: dict[str, int] = {}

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
                val = _extract_const_int(stmt.value, module_consts)
                if val is not None:
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            module_consts[tgt.id] = val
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
    return tl_aliases, triton_aliases, jit_aliases, direct_tl_funcs, module_consts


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

    tl_aliases, triton_aliases, jit_aliases, direct_tl_funcs, module_consts = _collect_module_context(tree)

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
    findings: list[TritonLintFinding] = []

    for fn in jit_fns:
        analyzer = _TritonKernelAnalyzer(
            fn,
            filename=filename,
            tl_aliases=tl_aliases,
            direct_tl_funcs=direct_tl_funcs,
            module_consts=module_consts,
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
