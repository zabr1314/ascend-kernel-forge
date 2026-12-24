#!/usr/bin/env bash
# Record a clean 90-second one-take terminal demo of AscendKernelForge.
#
# Examples:
#   # 1. Offline simulation smoke recording (CI / laptop without NPU):
#   bash scripts/record_demo.sh --offline-demo --pace 0.8
#
#   # 2. Live Ascend 910B4 + local Ollama / vLLM / SGLang recording:
#   bash scripts/record_demo.sh --preset ollama --model qwen3-coder:30b --runner local --pace 0.5
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${REPO_ROOT}/forge_runs/recordings"
mkdir -p "${OUT_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"

# Safely shell-quote every argument (prevents injection & preserves spaces)
CMD_STR="python3 $(printf '%q' "${REPO_ROOT}/scripts/demo_closed_loop.py")"
for arg in "$@"; do
  CMD_STR+=" $(printf '%q' "${arg}")"
done

if command -v asciinema >/dev/null 2>&1; then
  CAST_FILE="${OUT_DIR}/akf_demo_${STAMP}.cast"
  echo "[record_demo] Recording with asciinema -> ${CAST_FILE}"
  asciinema rec --overwrite -t "AscendKernelForge Air-Gapped Closed-Loop Demo" \
    -c "${CMD_STR}" \
    "${CAST_FILE}"
  echo "[record_demo] Done: ${CAST_FILE}"
else
  LOG_FILE="${OUT_DIR}/akf_demo_${STAMP}.typescript"
  echo "[record_demo] asciinema not found; capturing clean transcript -> ${LOG_FILE}"
  if [[ "$(uname)" == "Darwin" ]]; then
    script -q "${LOG_FILE}" python3 "${REPO_ROOT}/scripts/demo_closed_loop.py" "$@"
  else
    script -q -c "${CMD_STR}" "${LOG_FILE}"
  fi
  echo "[record_demo] Done: ${LOG_FILE}"
fi
