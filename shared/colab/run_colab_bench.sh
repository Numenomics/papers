#!/usr/bin/env bash
# Run a self-contained Python benchmark script on a fresh Google Colab runtime
# and capture its stdout/JSON output locally.
#
# Usage:
#   ./shared/colab/run_colab_bench.sh <script.py> <output_log_or_json> [extra colab run flags...]
# Example:
#   ./shared/colab/run_colab_bench.sh 01-jet-sheaf-atlas/code/python/bench_colab.py 01-jet-sheaf-atlas/results/colab_out.txt --gpu T4

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <script.py> <output_path> [colab run options...]" >&2
  exit 1
fi

SCRIPT="$1"
OUT_PATH="$2"
shift 2

mkdir -p "$(dirname "$OUT_PATH")"
echo "[colab] Running $SCRIPT on Google Colab..."
colab run "$@" "$SCRIPT" | tee "$OUT_PATH"
echo "[colab] Output saved to $OUT_PATH"
