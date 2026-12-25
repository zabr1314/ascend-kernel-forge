"""Fail-Closed Subprocess Sandbox Referee (`sandbox.py`) for KernelForge v0.7.0.

Replaces in-process `exec_module` evaluation with strict Parent/Worker OS process
isolation using only Python stdlib + NumPy:
  1. Worker launches with `python -I` (isolated mode: ignores `PYTHONPATH`, user
     site-packages, and `cwd` injection) inside a fresh empty temporary directory.
  2. `start_new_session=True` places the worker in its own POSIX process group;
     `kill_process_group()` sends `SIGKILL` to the entire process group on exit
     or timeout so background threads and orphan grandchildren cannot survive.
  3. `build_sanitized_env()` strips all API keys, tokens, secrets, proxies, and
     credentials from the worker environment (strict allowlist + secret denylist).
  4. Zero-pickle binary IPC (`struct` + JSON header + raw contiguous bytes) ensures
     a compromised worker cannot trigger deserialization code execution in the parent.
  5. Fail-Closed contract: any crash, timeout, malformed frame, NaN/Inf, or secret
     mismatch rejects the candidate with exit != 0; ONLY the parent holds golden
     references (`w_star`), computes verdicts, and writes `--result-json`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import secrets
import select
import signal
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def _require_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "NumPy is required for live numerical sandbox execution (`pip install ascend-kernel-forge`). "
            "Pure-Python static linting/scanning (`akf lint-triton`, `akf scan-repo`, `ci_gate`) requires no external dependencies."
        ) from exc
    return np

_ALLOWED_EXACT_ENV = {
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TZ",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "SYSTEMROOT",
    "COMSPEC",
}
_ALLOWED_GPU_PREFIXES = (
    "ASCEND_",
    "CANN_",
    "CUDA_",
    "NVIDIA_",
    "MACA_",
    "MX_",
    "HIP_",
    "ROCM_",
    "HSA_",
    "GPU_",
    "TORCH_",
)
_DENIED_ENV_SUBSTRINGS = (
    "KEY",
    "SECRET",
    "TOKEN",
    "PASS",
    "CRED",
    "AUTH",
    "PROXY",
    "COOKIE",
    "BEARER",
    "PRIVATE",
    "AWS_",
    "GH_",
    "GITHUB_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "HF_",
    "SSH_",
    "GIT_",
)


@dataclass
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: float
    pgid: int


def build_sanitized_env(
    *,
    isolated_tmp: pathlib.Path,
    include_gpu_runtime: bool = True,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a minimal allowlisted environment with all secrets and proxies scrubbed."""
    clean: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(bad in ku for bad in _DENIED_ENV_SUBSTRINGS):
            continue
        if k in _ALLOWED_EXACT_ENV or (include_gpu_runtime and ku.startswith(_ALLOWED_GPU_PREFIXES)):
            clean[k] = v

    # Redirect home/temp/caches into the disposable isolated temp directory
    tmp_str = str(isolated_tmp)
    clean["HOME"] = tmp_str
    clean["TMPDIR"] = tmp_str
    clean["TEMP"] = tmp_str
    clean["TMP"] = tmp_str
    clean["TRITON_CACHE_DIR"] = str(isolated_tmp / "triton_cache")
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    clean["PYTHONNOUSERSITE"] = "1"
    if extra_env:
        for k, v in extra_env.items():
            if not any(bad in k.upper() for bad in _DENIED_ENV_SUBSTRINGS):
                clean[k] = v
    return clean


def kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Force-kill the entire POSIX process group of a sandboxed worker (`SIGKILL`)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


def sign_referee_payload(payload: dict[str, Any], secret_key: bytes) -> str:
    """Compute an ephemeral per-run HMAC-SHA256 tag over a parent-generated verdict payload."""
    body = {k: v for k, v in payload.items() if k != "referee_hmac_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hmac.new(secret_key, canonical, hashlib.sha256).hexdigest()


def verify_referee_payload(payload: dict[str, Any], secret_key: bytes) -> bool:
    """Verify the parent-generated HMAC-SHA256 tag using constant-time comparison."""
    expected = payload.get("referee_hmac_sha256")
    if not isinstance(expected, str) or not expected:
        return False
    actual = sign_referee_payload(payload, secret_key)
    return hmac.compare_digest(expected, actual)


def generate_referee_secret() -> bytes:
    """Generate a 256-bit per-run secret that never leaves the parent referee process."""
    return secrets.token_bytes(32)


def load_and_unlink_hmac_key(key_file: str | pathlib.Path | None) -> bytes:
    """Load hex-encoded parent HMAC key and IMMEDIATELY unlink it before untrusted code runs.

    Falls back to a fresh ephemeral 256-bit secret when `key_file` is None (standalone CLI).
    Fails closed (raises ValueError) if an explicit `key_file` is invalid or < 16 bytes.
    """
    if not key_file:
        return generate_referee_secret()
    kp = pathlib.Path(key_file)
    if kp.is_symlink():
        raise ValueError("Refusing to load or unlink symlinked HMAC key file.")
    try:
        raw_hex = kp.read_text(encoding="utf-8").strip()
        key = bytes.fromhex(raw_hex)
        if len(key) < 16:
            raise ValueError(f"Referee HMAC key too short ({len(key)} bytes; minimum 16 required).")
        return key
    finally:
        try:
            kp.unlink()
        except OSError:
            pass


def write_signed_referee_json(
    path: pathlib.Path | None,
    payload: dict[str, Any],
    secret_key: bytes,
) -> None:
    """Attach `referee_hmac_sha256` to a parent-owned verdict payload and write JSON."""
    if path is None:
        return
    signed = dict(payload)
    signed["referee_hmac_sha256"] = sign_referee_payload(signed, secret_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signed, indent=2), encoding="utf-8")


def run_isolated_python(
    worker_code: str,
    *,
    args: list[str] | None = None,
    stdin_bytes: bytes = b"",
    timeout_sec: float = 15.0,
    include_gpu_runtime: bool = False,
    extra_env: dict[str, str] | None = None,
) -> SandboxExecResult:
    """Execute a Python worker script in an isolated `-I` subprocess with process-group kill."""
    with tempfile.TemporaryDirectory(prefix="akf_sbx_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        work_dir = tmp / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        script_path = tmp / "worker.py"
        script_path.write_text(worker_code, encoding="utf-8")

        env = build_sanitized_env(
            isolated_tmp=tmp,
            include_gpu_runtime=include_gpu_runtime,
            extra_env=extra_env,
        )
        cmd = [sys.executable, "-I", "-u", str(script_path), *(args or [])]
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        timed_out = False
        try:
            out_b, err_b = proc.communicate(input=stdin_bytes, timeout=timeout_sec)
            rc = proc.returncode if proc.returncode is not None else 1
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_process_group(proc)
            try:
                out_b, err_b = proc.communicate(timeout=2.0)
            except Exception:
                out_b, err_b = b"", b""
            rc = 124
        finally:
            # Always sweep the entire process group to kill any detached orphan grandchildren!
            kill_process_group(proc)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxExecResult(
            exit_code=rc,
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            timed_out=timed_out,
            elapsed_ms=elapsed_ms,
            pgid=proc.pid,
        )


_CONTRACT_WORKER_CODE = """
import importlib.util, pathlib, sys
cand_path = pathlib.Path(sys.argv[1]).resolve()
symbol = sys.argv[2]
extra_paths = sys.argv[3:]
for p in extra_paths:
    if p:
        sys.path.insert(0, p)
spec = importlib.util.spec_from_file_location("akf_sbx_cand", str(cand_path))
if spec is None or spec.loader is None:
    raise RuntimeError(f"Failed to load candidate spec from {cand_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, symbol, None)
if not callable(fn):
    raise AttributeError(f"Candidate MUST export callable `{symbol}`.")
print(f"CONTRACT_CHECK PASS: {cand_path.name}")
"""


def run_contract_check_in_sandbox(
    candidate_path: pathlib.Path,
    required_symbol: str,
    *,
    extra_sys_paths: list[str] | None = None,
    timeout_sec: float = 15.0,
) -> tuple[bool, str]:
    """Verify a candidate exports `required_symbol` inside an isolated `-I` subprocess."""
    paths = [p for p in (extra_sys_paths or []) if p]
    res = run_isolated_python(
        _CONTRACT_WORKER_CODE,
        args=[str(candidate_path.resolve()), required_symbol, *paths],
        timeout_sec=timeout_sec,
        include_gpu_runtime=True,
    )
    if res.timed_out:
        return False, f"CONTRACT_CHECK TIMEOUT ({timeout_sec}s) in isolated sandbox."
    if res.exit_code != 0:
        detail = (res.stderr or res.stdout).strip()
        return False, f"CONTRACT_CHECK FAIL (exit={res.exit_code}): {detail}"
    return True, res.stdout.strip()


_ALLOWED_NUMERIC_DTYPES = {
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "bool",
}


def _shape_nbytes(shape_raw: Any, dtype_str: Any) -> tuple[tuple[int, ...], Any, int]:
    """Validate untrusted IPC shape + dtype against strict numeric allowlist before `frombuffer`."""
    np = _require_numpy()
    if not isinstance(dtype_str, str) or dtype_str not in _ALLOWED_NUMERIC_DTYPES:
        raise ValueError(f"Disallowed or invalid sandbox IPC dtype: {dtype_str!r}")
    if not isinstance(shape_raw, list) or len(shape_raw) > 8:
        raise ValueError(f"Invalid sandbox IPC shape: {shape_raw!r}")
    dims: list[int] = []
    elem_count = 1
    for d in shape_raw:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0 or d > 100_000_000:
            raise ValueError(f"Invalid sandbox IPC dimension: {d!r}")
        dims.append(d)
        elem_count *= d
    dt = np.dtype(dtype_str)
    return tuple(dims), dt, elem_count * dt.itemsize


def _write_all_deadline(fd: int, data: bytes, deadline: float) -> None:
    view = memoryview(data)
    sent = 0
    total = len(view)
    while sent < total:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Sandbox IPC write exceeded deadline")
        _, writable, _ = select.select([], [fd], [], remaining)
        if not writable:
            raise TimeoutError("Sandbox IPC write exceeded deadline")
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Sandbox IPC write pipe closed unexpectedly")
        sent += n


def _write_frame_deadline(fd: int, header: dict[str, Any], payload: bytes, deadline: float) -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    frame = struct.pack("<II", len(hdr_bytes), len(payload)) + hdr_bytes + payload
    _write_all_deadline(fd, frame, deadline)


def _read_exact_deadline(fd: int, n: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Sandbox IPC read exceeded deadline")
        readable, _, _ = select.select([fd], [], [], remaining)
        if not readable:
            raise TimeoutError("Sandbox IPC read exceeded deadline")
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from sandbox worker (wanted {n}B, got {len(buf)}B)")
        buf.extend(chunk)
    return bytes(buf)


def _read_frame_deadline(
    fd: int,
    deadline: float,
    *,
    max_payload_bytes: int = 64 * 1024 * 1024,
) -> tuple[dict[str, Any], bytes]:
    hdr_len, pay_len = struct.unpack("<II", _read_exact_deadline(fd, 8, deadline))
    if hdr_len > 1024 * 1024 or pay_len > max_payload_bytes:
        raise ValueError(f"Sandbox IPC frame size limit exceeded (hdr={hdr_len}, payload={pay_len})")
    hdr = json.loads(_read_exact_deadline(fd, hdr_len, deadline).decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("Sandbox IPC header must be a JSON object")
    pay = _read_exact_deadline(fd, pay_len, deadline) if pay_len > 0 else b""
    return hdr, pay


def _read_stderr_tail(stderr_file: Any, max_bytes: int = 400) -> str:
    try:
        stderr_file.flush()
        stderr_file.seek(0, os.SEEK_END)
        size = stderr_file.tell()
        stderr_file.seek(max(0, size - 4096))
        data = stderr_file.read()
        return data.decode("utf-8", errors="replace").strip()[-max_bytes:]
    except Exception:
        return ""


_KERNEL_WORKER_CODE = """
import hashlib, importlib.util, json, pathlib, struct, sys
for p in sys.argv[3:]:
    if p:
        sys.path.insert(0, p)
import numpy as np

# Keep binary IPC strictly on original stdin/stdout while routing candidate print() to stderr
_IPC_IN = sys.stdin.buffer
_IPC_OUT = sys.stdout.buffer
sys.stdout = sys.stderr

cand_path = pathlib.Path(sys.argv[1]).resolve()
symbol = sys.argv[2]

def _read_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        c = s.read(n - len(buf))
        if not c:
            raise EOFError("EOF")
        buf.extend(c)
    return bytes(buf)

def _read_frame():
    hl, pl = struct.unpack("<II", _read_exact(_IPC_IN, 8))
    hdr = json.loads(_read_exact(_IPC_IN, hl).decode("utf-8"))
    pay = _read_exact(_IPC_IN, pl) if pl else b""
    return hdr, pay

def _write_frame(hdr, pay=b""):
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    _IPC_OUT.write(struct.pack("<II", len(hb), len(pay)))
    _IPC_OUT.write(hb)
    if pay:
        _IPC_OUT.write(pay)
    _IPC_OUT.flush()

spec = importlib.util.spec_from_file_location("akf_sbx_kernel", str(cand_path))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cand_fn = getattr(mod, symbol)

fixed_buf = None
while True:
    try:
        hdr, pay = _read_frame()
    except EOFError:
        break
    op = hdr.get("op")
    if op == "quit":
        break
    shape = tuple(hdr["shape"])
    dtype = np.dtype(hdr["dtype"])
    arr_in = np.frombuffer(pay, dtype=dtype).reshape(shape)
    if op == "eval_reuse":
        if fixed_buf is None or fixed_buf.shape != shape or fixed_buf.dtype != dtype:
            fixed_buf = np.empty(shape, dtype=dtype)
        fixed_buf[...] = arr_in
        x_arg = fixed_buf
    else:
        x_arg = arr_in.copy()

    ptr = int(x_arg.__array_interface__["data"][0])
    q_out, s_out = cand_fn(x_arg)
    post_hash = hashlib.sha256(np.ascontiguousarray(x_arg).tobytes()).hexdigest()
    q_arr = np.ascontiguousarray(q_out)
    s_arr = np.ascontiguousarray(s_out)
    qb = q_arr.tobytes()
    sb = s_arr.tobytes()
    _write_frame(
        {
            "ok": True,
            "ptr": ptr,
            "post_input_sha256": post_hash,
            "q_shape": list(q_arr.shape),
            "q_dtype": str(q_arr.dtype),
            "q_nbytes": len(qb),
            "s_shape": list(s_arr.shape),
            "s_dtype": str(s_arr.dtype),
            "s_nbytes": len(sb),
        },
        qb + sb,
    )
"""


def _reference_row_quant_parent(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Golden FP32 dynamic per-row INT8 quantization reference (held strictly in parent)."""
    np = _require_numpy()
    row_max = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = row_max / 127.0
    inv_scale = np.where(row_max > 0.0, 127.0 / np.where(row_max > 0.0, row_max, 1.0), 0.0)
    q = np.clip(np.rint(x * inv_scale), -128.0, 127.0).astype(np.int8)
    return q, scale.squeeze(-1).astype(np.float32)


def run_guarded_kernel_subprocess(
    candidate_path: pathlib.Path,
    symbol: str = "row_quant_kernel",
    *,
    replays: int = 50,
    shapes: tuple[tuple[int, int], ...] = ((32, 4096), (16, 6144), (7, 304)),
    timeout_sec: float = 15.0,
) -> tuple[bool, str]:
    """Run a NumPy candidate kernel inside a Fail-Closed `-I` isolated worker subprocess.

    Parent holds all inputs, golden reference math, SHA-256 input immutability checks,
    all-zero-row check, multi-shape sweep, and 50x same-pointer mutated replays.
    """
    np = _require_numpy()
    numpy_parent = str(pathlib.Path(np.__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="akf_ksbx_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        work_dir = tmp / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        worker_script = tmp / "kernel_worker.py"
        worker_script.write_text(_KERNEL_WORKER_CODE, encoding="utf-8")

        env = build_sanitized_env(isolated_tmp=tmp, include_gpu_runtime=False)
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", str(worker_script), str(candidate_path.resolve()), symbol, numpy_parent],
                cwd=str(work_dir),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                bufsize=0,
                start_new_session=True,
            )
            deadline = time.monotonic() + timeout_sec
            try:
                assert proc.stdin is not None and proc.stdout is not None
                in_fd = proc.stdin.fileno()
                out_fd = proc.stdout.fileno()
                rng = np.random.default_rng(20261224)

                def _call_worker(op: str, arr: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"Sandbox kernel worker exceeded {timeout_sec}s timeout")
                    raw_x = np.ascontiguousarray(arr)
                    _write_frame_deadline(
                        in_fd,
                        {"op": op, "shape": list(raw_x.shape), "dtype": str(raw_x.dtype)},
                        raw_x.tobytes(),
                        deadline,
                    )
                    hdr, pay = _read_frame_deadline(out_fd, deadline)
                    if hdr.get("ok") is not True:
                        raise ValueError(f"Worker returned non-ok header: {hdr!r}")
                    qn = hdr.get("q_nbytes")
                    if not isinstance(qn, int) or isinstance(qn, bool) or qn < 0 or qn > len(pay):
                        raise ValueError(f"Invalid q_nbytes={qn!r} for payload len={len(pay)}")
                    q_shape, q_dt, expected_qn = _shape_nbytes(hdr.get("q_shape"), hdr.get("q_dtype"))
                    s_shape, s_dt, expected_sn = _shape_nbytes(hdr.get("s_shape"), hdr.get("s_dtype"))
                    if expected_qn != qn or expected_sn != (len(pay) - qn):
                        raise ValueError("Worker IPC tensor byte lengths do not match declared shape/dtype")
                    q_arr = np.frombuffer(pay[:qn], dtype=q_dt).reshape(q_shape)
                    s_arr = np.frombuffer(pay[qn:], dtype=s_dt).reshape(s_shape)
                    return hdr, q_arr, s_arr

                # 1. Multi-shape sweep
                for rows, cols in shapes:
                    x = rng.standard_normal((rows, cols)).astype(np.float32)
                    in_hash = hashlib.sha256(x.tobytes()).hexdigest()
                    ref_q, ref_s = _reference_row_quant_parent(x)
                    hdr, cq, cs = _call_worker("eval", x)
                    if hdr.get("post_input_sha256") != in_hash:
                        return False, f"INPUT_MUTATION_DETECTED on shape=({rows},{cols}) inside isolated worker."
                    if not np.isfinite(cs).all() or not np.isfinite(cq).all():
                        return False, f"NON_FINITE_OUTPUT on shape=({rows},{cols})."
                    if cq.shape != ref_q.shape or cs.shape != ref_s.shape:
                        return False, f"SHAPE_MISMATCH: got {cq.shape} expected {ref_q.shape}."
                    max_q_diff = int(np.max(np.abs(cq.astype(np.int32) - ref_q.astype(np.int32))))
                    max_s_err = float(np.max(np.abs(cs - ref_s)))
                    if max_q_diff > 1 or max_s_err > 1e-4:
                        return False, f"ACCURACY_FAIL on shape=({rows},{cols}): q_diff={max_q_diff}, scale_err={max_s_err:.2e}."

                # 2. All-zero-row boundary check
                x_zero = np.zeros((4, 256), dtype=np.float32)
                x_zero[1] = rng.standard_normal(256).astype(np.float32)
                z_hash = hashlib.sha256(x_zero.tobytes()).hexdigest()
                ref_zq, ref_zs = _reference_row_quant_parent(x_zero)
                hdr_z, czq, czs = _call_worker("eval", x_zero)
                if hdr_z.get("post_input_sha256") != z_hash:
                    return False, "INPUT_MUTATION_DETECTED on zero-row check."
                if not np.isfinite(czs).all() or not np.isfinite(czq).all():
                    return False, "ZERO_ROW_NAN_EXPLOSION: missing zero-scale guard produced NaN/Inf on all-zero row."
                if int(np.max(np.abs(czq.astype(np.int32) - ref_zq.astype(np.int32)))) > 1 or float(
                    np.max(np.abs(czs - ref_zs))
                ) > 1e-4:
                    return False, "ZERO_ROW_MISMATCH on all-zero padded row."

                # 3. 50x same-pointer mutated replay check inside worker
                seen_ptr: int | None = None
                for step in range(replays):
                    x_m = (rng.standard_normal((8, 512)).astype(np.float32)) * np.float32(0.5 + 0.05 * step)
                    m_hash = hashlib.sha256(x_m.tobytes()).hexdigest()
                    rq, rs = _reference_row_quant_parent(x_m)
                    hdr_m, cq, cs = _call_worker("eval_reuse", x_m)
                    cur_ptr = int(hdr_m["ptr"])
                    if seen_ptr is None:
                        seen_ptr = cur_ptr
                    elif cur_ptr != seen_ptr:
                        return False, "SANDBOX_REUSE_PTR_ERROR: worker failed to reuse fixed buffer pointer."
                    if hdr_m.get("post_input_sha256") != m_hash:
                        return False, f"INPUT_MUTATION_DETECTED at mutated replay step {step}."
                    q_diff = int(np.max(np.abs(cq.astype(np.int32) - rq.astype(np.int32))))
                    s_err = float(np.max(np.abs(cs - rs)))
                    if q_diff > 1 or s_err > 1e-4:
                        return (
                            False,
                            f"MEMOIZATION_OR_STALE_OUTPUT_CAUGHT at replay {step} (same ptr=0x{cur_ptr:x}, q_diff={q_diff}).",
                        )

                _write_frame_deadline(in_fd, {"op": "quit"}, b"", deadline)
                proc.stdin.close()
                proc.wait(timeout=3.0)
                return True, f"PASS (isolated worker, 3 shapes, zero-row safe, {replays}x same-pointer mutated replays)"
            except TimeoutError as exc:
                kill_process_group(proc)
                return False, f"SANDBOX_TIMEOUT_EXIT_124: {exc}"
            except Exception as exc:
                kill_process_group(proc)
                err_tail = _read_stderr_tail(stderr_file)
                return False, f"FAIL_CLOSED_SANDBOX_ERROR: {exc}" + (
                    f" | worker_stderr={err_tail}" if err_tail else ""
                )
            finally:
                kill_process_group(proc)


_ML_ORACLE_WORKER_CODE = """
import importlib.util, json, pathlib, struct, sys
for p in sys.argv[2:]:
    if p:
        sys.path.insert(0, p)
import numpy as np

# Keep binary IPC strictly on original stdin/stdout while routing candidate print() to stderr
_IPC_IN = sys.stdin.buffer
_IPC_OUT = sys.stdout.buffer
sys.stdout = sys.stderr

cand_path = pathlib.Path(sys.argv[1]).resolve()

def _read_exact(s, n):
    buf = bytearray()
    while len(buf) < n:
        c = s.read(n - len(buf))
        if not c:
            raise EOFError("EOF")
        buf.extend(c)
    return bytes(buf)

def _read_frame():
    hl, pl = struct.unpack("<II", _read_exact(_IPC_IN, 8))
    hdr = json.loads(_read_exact(_IPC_IN, hl).decode("utf-8"))
    pay = _read_exact(_IPC_IN, pl) if pl else b""
    return hdr, pay

def _write_frame(hdr, pay=b""):
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    _IPC_OUT.write(struct.pack("<II", len(hb), len(pay)))
    _IPC_OUT.write(hb)
    if pay:
        _IPC_OUT.write(pay)
    _IPC_OUT.flush()

spec = importlib.util.spec_from_file_location("akf_sbx_ml_cand", str(cand_path))
if spec is None or spec.loader is None:
    raise RuntimeError(f"Failed to load ML candidate from {cand_path}")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
step_fn = getattr(mod, "optimizer_step", None)
if not callable(step_fn):
    raise AttributeError("ML training candidate MUST export callable `optimizer_step(params, grads, state, lr, step_idx)`.")

state = {}
while True:
    try:
        hdr, pay = _read_frame()
    except EOFError:
        break
    op = hdr.get("op")
    if op == "quit":
        break
    if op == "reset":
        state = {}
        _write_frame({"ok": True})
        continue
    if op == "step":
        dt = int(hdr["d_trunk"])
        dh = int(hdr["d_head"])
        arr = np.frombuffer(pay, dtype=np.float64)
        p_t = arr[0:dt].copy()
        p_h = arr[dt : dt + dh].copy()
        g_t = arr[dt + dh : 2 * dt + dh].copy()
        g_h = arr[2 * dt + dh : 2 * dt + 2 * dh].copy()
        params = {"trunk": p_t, "lm_head": p_h}
        grads = {"trunk": g_t, "lm_head": g_h}
        step_fn(params, grads, state, float(hdr["lr"]), int(hdr["step_idx"]))
        out_t = np.ascontiguousarray(params["trunk"], dtype=np.float64)
        out_h = np.ascontiguousarray(params["lm_head"], dtype=np.float64)
        if out_t.shape != (dt,) or out_h.shape != (dh,):
            raise ValueError(f"Parameter shape violation: trunk={out_t.shape} (expected {(dt,)}), lm_head={out_h.shape} (expected {(dh,)})")
        _write_frame({"ok": True, "t_shape": list(out_t.shape), "h_shape": list(out_h.shape)}, out_t.tobytes() + out_h.tobytes())
"""


def run_ml_candidate_in_oracle_sandbox(
    candidate_path: pathlib.Path,
    *,
    seeds: list[int],
    steps: int = 80,
    lr: float = 0.03,
    timeout_sec: float = 30.0,
) -> tuple[list[float], float, str | None]:
    """Run an ML optimizer candidate in a Fail-Closed `-I` subprocess while Parent holds secret `w_star`.

    The worker process NEVER receives `w_star`, eigenvalues, RNG seeds, loss formulas,
    baseline scores, or `--result-json`. On each step, Parent computes noisy gradients
    and sends ONLY `(params, grads, lr, step_idx)` over zero-pickle binary IPC, then
    evaluates the returned `params` against its private `w_star`.
    """
    np = _require_numpy()
    numpy_parent = str(pathlib.Path(np.__file__).resolve().parents[1])
    d_trunk, d_head = 64, 32
    eig_trunk = np.geomspace(1.0, 25.0, d_trunk)
    eig_head = np.geomspace(0.08, 1.5, d_head)

    with tempfile.TemporaryDirectory(prefix="akf_mlsbx_") as tmpdir:
        tmp = pathlib.Path(tmpdir)
        work_dir = tmp / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        worker_script = tmp / "ml_worker.py"
        worker_script.write_text(_ML_ORACLE_WORKER_CODE, encoding="utf-8")

        env = build_sanitized_env(isolated_tmp=tmp, include_gpu_runtime=False)
        with tempfile.TemporaryFile(mode="w+b") as stderr_file:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", str(worker_script), str(candidate_path.resolve()), numpy_parent],
                cwd=str(work_dir),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                bufsize=0,
                start_new_session=True,
            )
            deadline = time.monotonic() + timeout_sec
            losses: list[float] = []
            total_ms = 0.0
            try:
                assert proc.stdin is not None and proc.stdout is not None
                in_fd = proc.stdin.fileno()
                out_fd = proc.stdout.fileno()
                for seed in seeds:
                    rng = np.random.default_rng(seed)
                    w_star_trunk = rng.normal(0.0, 1.0, size=(d_trunk,))
                    w_star_head = rng.normal(0.0, 1.0, size=(d_head,))
                    p_trunk = rng.normal(0.0, 0.5, size=(d_trunk,))
                    p_head = rng.normal(0.0, 0.5, size=(d_head,))

                    _write_frame_deadline(in_fd, {"op": "reset"}, b"", deadline)
                    r_hdr, _ = _read_frame_deadline(out_fd, deadline)
                    if r_hdr.get("ok") is not True:
                        return [], total_ms, "FAIL_CLOSED_IPC_PROTOCOL_ERROR: invalid reset ack."

                    t0 = time.perf_counter()
                    diverged = False
                    for step_idx in range(1, steps + 1):
                        if time.monotonic() > deadline:
                            raise TimeoutError(f"ML worker exceeded {timeout_sec}s timeout")
                        noise_t = rng.normal(0.0, 0.05, size=(d_trunk,))
                        noise_h = rng.normal(0.0, 0.02, size=(d_head,))
                        g_trunk = eig_trunk * (p_trunk - w_star_trunk) + noise_t
                        g_head = eig_head * (p_head - w_star_head) + noise_h
                        payload = (
                            np.ascontiguousarray(p_trunk, dtype=np.float64).tobytes()
                            + np.ascontiguousarray(p_head, dtype=np.float64).tobytes()
                            + np.ascontiguousarray(g_trunk, dtype=np.float64).tobytes()
                            + np.ascontiguousarray(g_head, dtype=np.float64).tobytes()
                        )
                        _write_frame_deadline(
                            in_fd,
                            {"op": "step", "d_trunk": d_trunk, "d_head": d_head, "lr": lr, "step_idx": step_idx},
                            payload,
                            deadline,
                        )
                        s_hdr, out_pay = _read_frame_deadline(out_fd, deadline)
                        if (
                            s_hdr.get("ok") is not True
                            or s_hdr.get("t_shape") != [d_trunk]
                            or s_hdr.get("h_shape") != [d_head]
                            or len(out_pay) != (d_trunk + d_head) * 8
                        ):
                            return [], total_ms, "FAIL_CLOSED_IPC_SHAPE_ERROR: worker returned malformed parameter vector or shape."
                        out_arr = np.frombuffer(out_pay, dtype=np.float64)
                        p_trunk = out_arr[:d_trunk].copy()
                        p_head = out_arr[d_trunk:].copy()
                        if not (np.all(np.isfinite(p_trunk)) and np.all(np.isfinite(p_head))):
                            diverged = True
                            break
                    total_ms += (time.perf_counter() - t0) * 1000.0
                    if diverged:
                        return [], total_ms, f"TRAINING_LOSS_DIVERGED: seed={seed} val_loss=nan"
                    val_loss = float(
                        0.5 * np.mean(eig_trunk * (p_trunk - w_star_trunk) ** 2)
                        + 0.5 * np.mean(eig_head * (p_head - w_star_head) ** 2)
                    )
                    losses.append(val_loss)

                _write_frame_deadline(in_fd, {"op": "quit"}, b"", deadline)
                proc.stdin.close()
                proc.wait(timeout=3.0)
                return losses, total_ms, None
            except TimeoutError as exc:
                kill_process_group(proc)
                return [], total_ms, f"SANDBOX_TIMEOUT_EXIT_124: {exc}"
            except Exception as exc:
                kill_process_group(proc)
                err_tail = _read_stderr_tail(stderr_file)
                return [], total_ms, f"FAIL_CLOSED_SANDBOX_ERROR: {exc}" + (
                    f" | stderr={err_tail}" if err_tail else ""
                )
            finally:
                kill_process_group(proc)
