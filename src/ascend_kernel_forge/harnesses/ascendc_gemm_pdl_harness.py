#!/usr/bin/env python3
"""Framework-Owned Ascend C CMake/bisheng Build & Benchmark Harness.

Compiles an Ascend C `.cpp` file inside an isolated temporary build directory
using CANN's `cmake` + `bisheng` toolchain, captures exact compiler errors on
failure for `diagnoser.py` + LLM self-repair, and executes the compiled `.so`
on live Ascend NPU silicon when available.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

_SRC_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from ascend_kernel_forge.critic import RuleBasedRedTeamCritic  # noqa: E402
from ascend_kernel_forge.sandbox import (  # noqa: E402
    load_and_unlink_hmac_key,
    write_signed_referee_json,
)

_SOC_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_DEFAULT_CMAKELISTS = """cmake_minimum_required(VERSION 3.16)
project(akf_ascendc_candidate LANGUAGES CXX)
set(SOC_VERSION "__SOC_VERSION__" CACHE STRING "Ascend SoC version")
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.2.1")
endif()
find_package(ASC REQUIRED PATHS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
ascendc_library(akf_candidate SHARED candidate.cpp)
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AscendKernelForge Ascend C Build Harness")
    parser.add_argument("--candidate", required=True, help="Path to candidate .cpp file")
    parser.add_argument("--soc", default="Ascend910B4")
    parser.add_argument("--bench-script", default=None, help="Optional project run_bench.py to execute after build")
    parser.add_argument("--result-json", default=None)
    parser.add_argument("--hmac-key-file", default=None)
    args = parser.parse_args(argv)

    res_path = pathlib.Path(args.result_json).resolve() if args.result_json else None
    secret_key = load_and_unlink_hmac_key(args.hmac_key_file)

    def _write_result(path: pathlib.Path | None, payload: dict[str, Any]) -> None:
        write_signed_referee_json(path, payload, secret_key)
    if not _SOC_RE.fullmatch(args.soc):
        msg = f"ValueError: invalid --soc value {args.soc!r} (allowed: [A-Za-z0-9_.-]+)."
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    cand = pathlib.Path(args.candidate).resolve()
    if not cand.exists():
        msg = f"FileNotFoundError: Ascend C candidate missing: {cand}"
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    verdict = RuleBasedRedTeamCritic().review(code=cand.read_text(encoding="utf-8", errors="replace"), backend="ascend-c")
    if not verdict.approved:
        msg = f"FAIL_CLOSED_CRITIC_REJECT: {'; '.join(verdict.objections)}"
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 1

    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        msg = (
            "CMake Error: `cmake` (and CANN bisheng toolchain) not found on this host. "
            "Run on an Ascend NPU host/container with CANN installed, or use --runner mock for offline simulation."
        )
        print(msg, file=sys.stderr)
        _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "error": msg, "rows": []})
        return 2

    with tempfile.TemporaryDirectory(prefix="akf_ascendc_") as tmp:
        stage = pathlib.Path(tmp)
        build_dir = stage / "build"
        shutil.copy2(cand, stage / "candidate.cpp")
        (stage / "CMakeLists.txt").write_text(
            _DEFAULT_CMAKELISTS.replace("__SOC_VERSION__", args.soc), encoding="utf-8"
        )
        env = os.environ.copy()
        env.setdefault("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.1")

        cfg = subprocess.run(
            [cmake_bin, "-S", str(stage), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release", f"-DSOC_VERSION={args.soc}"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        sys.stdout.write(cfg.stdout)
        sys.stderr.write(cfg.stderr)
        if cfg.returncode != 0:
            _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "ascendc_compiled": False, "error": "cmake configure failed", "rows": []})
            return cfg.returncode

        bld = subprocess.run(
            [cmake_bin, "--build", str(build_dir), "-j4"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        sys.stdout.write(bld.stdout)
        sys.stderr.write(bld.stderr)
        if bld.returncode != 0:
            _write_result(res_path, {"harness_contract": "akf_immutable_harness_v1", "ascendc_compiled": False, "error": "cmake build failed", "rows": []})
            return bld.returncode

        if args.bench_script:
            bench_raw_json = stage / "bench_raw.json"
            bench_cmd = [sys.executable, str(args.bench_script), "--soc", args.soc, "--lib-dir", str(build_dir)]
            if res_path is not None:
                bench_cmd.extend(["--result-json", str(bench_raw_json)])
            bench = subprocess.run(bench_cmd, capture_output=True, text=True, env=env, check=False)
            sys.stdout.write(bench.stdout)
            sys.stderr.write(bench.stderr)
            if res_path is not None and bench_raw_json.exists():
                try:
                    parsed = json.loads(bench_raw_json.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        _write_result(res_path, parsed)
                except (OSError, json.JSONDecodeError):
                    pass
            return bench.returncode

        _write_result(
            res_path,
            {
                "harness_contract": "akf_immutable_harness_v1",
                "ascendc_compiled": True,
                "soc": args.soc,
                "rows": [],
            },
        )
        print("ASCENDC_BUILD_PASS (no --bench-script provided for runtime profiling)", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
