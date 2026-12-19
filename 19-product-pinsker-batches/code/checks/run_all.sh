#!/usr/bin/env bash
# Run every exact checker for paper 19 and store the transcripts in ../../results/checks/.
# Usage (from the paper directory): bash code/checks/run_all.sh
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$here/../../results/checks"
mkdir -p "$out"
run() {  # name, directory, command...
  local name="$1" dir="$2"; shift 2
  local start=$(date +%s)
  ( cd "$here/$dir" && "$@" ) > "$out/$name.txt" 2>&1
  local status=$?
  echo "$name: exit $status, $(( $(date +%s) - start )) s" | tee -a "$out/summary.txt"
}
: > "$out/summary.txt"
run deletion        deletion        python3 -B check.py
run constants       constants       python3 -B check.py
run protect         protect         python3 -B check.py
run product_review  product_review  python3 -B check.py
run crossing        crossing        python3 -B check.py
run crossing_joint  crossing_joint  python3 -B check.py
run product_cover   product_review  python3 -B check.py --cover
