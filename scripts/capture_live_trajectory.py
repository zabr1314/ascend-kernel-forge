#!/usr/bin/env python3
"""Capture reproducible CPU verification artifacts (no GPU/NPU required).

Runs two live CPU workloads:
  1. Synthetic `ml_training` 8-seed closed-loop smoke test (`LocalNPURunner` + exact
     Student-t `ml_training_harness.py`, scripted candidates `llm_simulated=true`)
     -> `<out-dir>/live_ml_training_trajectory.jsonl`
  2. 20-case Anti-Cheat test suite (`akf gauntlet`)
     -> `<out-dir>/gauntlet_report.json`

By default writes into `forge_runs/captured` so running locally does not dirty
git-tracked `evidence/`. Pass `--update-evidence` to refresh `evidence/`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ascend_kernel_forge import (  # noqa: E402
    BUILTIN_OPERATOR_SPECS,
    EvolutionConfig,
    EvolutionEngine,
    LocalNPURunner,
    OfflineScriptedLLMClient,
    build_offline_demo_responses,
    get_plugin,
    run_anti_cheat_gauntlet,
)


def _sanitize_rel_path(path_str: str | None, base_dir: pathlib.Path) -> str | None:
    if not path_str:
        return path_str
    p = pathlib.Path(path_str)
    try:
        return str(pathlib.Path("ml_live") / p.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return p.name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture reproducible KernelForge CPU verification artifacts")
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "forge_runs" / "captured"),
        help="Destination directory (default: forge_runs/captured)",
    )
    parser.add_argument(
        "--update-evidence",
        action="store_true",
        help="Write directly to git-tracked `evidence/` directory",
    )
    args = parser.parse_args(argv)
    out_root = (REPO_ROOT / "evidence") if args.update_evidence else pathlib.Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Capture live un-mocked 8-seed synthetic ml_training smoke trajectory (portable relative paths)
    plugin = get_plugin("ml_training")
    llm = OfflineScriptedLLMClient(
        build_offline_demo_responses("optimizer_step_efficiency"),
        label="offline-scripted-ml-candidates",
    )
    with tempfile.TemporaryDirectory(prefix="akf_capture_") as tmpdir:
        run_dir = pathlib.Path(tmpdir) / "ml_live"
        cfg = EvolutionConfig(
            target_arch=plugin.default_kb_target,
            soc_version=plugin.default_soc,
            max_generations=4,
            output_dir=str(run_dir),
            mode="llm_closed_loop",
            backend=plugin.default_backend,
            operator_spec=BUILTIN_OPERATOR_SPECS["optimizer_step_efficiency"],
        )
        res = EvolutionEngine(
            cfg,
            LocalNPURunner(python_bin=sys.executable, timeout_sec=60),
            llm_client=llm,
        ).run(REPO_ROOT)
        assert res.best_generation == 3, f"Expected best_generation=3, got {res.best_generation}"

        sanitized_lines: list[str] = []
        for raw_line in pathlib.Path(res.jsonl_path).read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            row["kernel_path"] = _sanitize_rel_path(row.get("kernel_path"), run_dir)
            row["prompt_path"] = _sanitize_rel_path(row.get("prompt_path"), run_dir)
            sanitized_lines.append(json.dumps(row, ensure_ascii=False))
        traj_dst = out_root / "live_ml_training_trajectory.jsonl"
        traj_dst.write_text("\n".join(sanitized_lines) + "\n", encoding="utf-8")
        print(f"Captured live 8-seed ML training trajectory -> {traj_dst}")

    # 2. Capture live 20-case Anti-Cheat Gauntlet JSON report
    rep = run_anti_cheat_gauntlet()
    assert rep.all_passed, "Anti-Cheat Gauntlet failed!"
    gauntlet_dst = out_root / "gauntlet_report.json"
    gauntlet_dst.write_text(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Captured live {len(rep.exploits)}-case Anti-Cheat Gauntlet report -> {gauntlet_dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
