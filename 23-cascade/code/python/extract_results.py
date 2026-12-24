#!/usr/bin/env python3
"""Extract verified Cascade benchmark summaries and seed records from APIN JSON ledgers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any

DEFAULT_BASELINES = (
    Path(os.environ["APIN_BASELINES_DIR"])
    if "APIN_BASELINES_DIR" in os.environ
    else Path(__file__).resolve().parents[4] / "apin" / "flywheel" / "baselines"
)
OUT_DIR = Path(__file__).resolve().parents[2] / "results"

SUITES = [
    ("textbook", "cpu-4", "sota_bakeoff_friends_v06_v072.json"),
    ("dev", "cpu-1", "sota_bakeoff_cpu1_dev.json"),
    ("val", "cpu-1", "sota_bakeoff_cpu1_val.json"),
    ("holdout", "cpu-1", "sota_bakeoff_cpu1_holdout.json"),
    ("posteriordb", "cpu-1", "sota_bakeoff_cpu1_posteriordb.json"),
    ("posteriordb_holdout", "cpu-1", "sota_bakeoff_cpu1_posteriordb_holdout.json"),
    ("dev", "cpu-4", "sota_bakeoff_cpun_dev.json"),
    ("val", "cpu-4", "sota_bakeoff_cpun_val.json"),
    ("holdout", "cpu-4", "sota_bakeoff_cpun_holdout.json"),
    ("posteriordb", "cpu-4", "sota_bakeoff_cpun_posteriordb.json"),
    ("posteriordb_holdout", "cpu-4", "sota_bakeoff_cpun_posteriordb_holdout.json"),
    ("friends_applied", "cpu-4", "sota_bakeoff_friends_applied.json"),
]


def norm_method(raw: str) -> str:
    if raw.startswith("numenomics_whitebox"):
        return "cascade_whitebox"
    if raw.startswith("numenomics_blackbox"):
        return "cascade_blackbox"
    return raw


def safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=DEFAULT_BASELINES,
        help="Path to apin/flywheel/baselines directory (default: workspace-relative or $APIN_BASELINES_DIR).",
    )
    args = parser.parse_args()
    baselines = args.baselines_dir

    summary_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    print("=== SHARD DRIFT, QUARANTINE & METERING AUDIT ===")
    wb_meter_diffs: list[tuple[str, str, str, float]] = []

    for split, hw, fname in SUITES:
        doc = json.loads((baselines / fname).read_text())
        sha = str(doc.get("numenomics_git_sha", ""))[:10]
        plan_id = str(doc.get("plan_id", ""))
        shards = doc.get("shards", [])
        quarantined = doc.get("quarantined_shards") or []
        n_drift = 0
        max_drift = 0.0
        for s in shards:
            cal = s.get("calibration") or {}
            dr = safe_float(cal.get("drift"))
            lim = safe_float(cal.get("limit")) or 0.05
            if dr is not None:
                max_drift = max(max_drift, dr)
                if dr > lim:
                    n_drift += 1
        print(
            f"{split:20s} {hw:5s} sha={sha} q={len(quarantined)} "
            f"drift>5%: {n_drift}/{len(shards)} (max={max_drift * 100:.2f}%)"
        )

        per_case = doc.get("per_case", {})
        for case_id, methods_dict in per_case.items():
            for raw_method, entry in methods_dict.items():
                method = norm_method(raw_method)
                n_seeds = int(entry.get("n", 0) or 0)
                status = entry.get("status") or {}
                n_ok = int(status.get("ok", 0) or 0)

                be = entry.get("bias_ess") or {}
                bess = safe_float(be.get("bias_ess"))
                if n_ok == 0 and bess is None and not entry.get("open_score"):
                    continue
                bess_med = safe_float(be.get("bias_ess_median"))
                deb_bess = safe_float(be.get("debiased_bias_ess"))
                wall = safe_float(entry.get("median_wall_s"))
                evals = safe_float(entry.get("median_evals"))
                bess_per_s = (
                    (bess / wall) if (bess is not None and wall and wall > 0) else None
                )
                bess_per_1k = (
                    (1000.0 * bess / evals)
                    if (bess is not None and evals and evals > 0)
                    else None
                )
                med_rhat = safe_float(entry.get("median_max_rhat"))
                med_divs = safe_float(entry.get("median_divs"))
                med_ess_bulk = safe_float(entry.get("median_min_ess_bulk"))
                med_ess_tail = safe_float(entry.get("median_min_ess_tail"))

                seed_clean = entry.get("seed_diag_clean") or []
                seed_rhat = entry.get("seed_max_rhat") or []
                seed_divs = entry.get("seed_divs") or []
                seed_bess = entry.get("seed_bias_ess") or []

                n_clean = sum(1 for x in seed_clean if x is True)
                n_clean_nonnull = sum(1 for x in seed_clean if x is not None)
                n_rhat_101 = sum(
                    1
                    for x in seed_rhat
                    if safe_float(x) is not None and float(x) <= 1.01
                )
                sum_divs = (
                    sum(safe_float(x) or 0.0 for x in seed_divs)
                    if len(seed_divs) > 0
                    else None
                )

                routing = entry.get("routing") or {}
                diag = entry.get("diagnostics") or {}
                kmap = routing.get("kernel") if isinstance(routing, dict) else None
                if isinstance(kmap, dict) and kmap:
                    dom_kernel = max(kmap.items(), key=lambda kv: kv[1])[0]
                else:
                    dom_kernel = (
                        routing.get("dominant_kernel")
                        or diag.get("dominant_kernel")
                        or ""
                    )
                wb_lift = diag.get("whitebox_lift_level") or ""
                wb_funnels = (
                    diag.get("median_whitebox_funnel_edges")
                    or diag.get("whitebox_funnel_edges")
                    or 0
                )
                wb_schur = (
                    diag.get("median_whitebox_schur_eliminated")
                    or diag.get("whitebox_schur_eliminated")
                    or 0
                )
                evals_source = entry.get("evals_source") or ""

                ps = entry.get("predictive_summary") or {}
                mean_nll = safe_float(ps.get("mean_nll"))
                ece = safe_float(ps.get("ece"))

                if method == "cascade_whitebox":
                    md = safe_float(entry.get("median_meter_evals_diff"))
                    if md is not None:
                        wb_meter_diffs.append((split, hw, case_id, md))

                summary_rows.append(
                    {
                        "split": split,
                        "hw": hw,
                        "sha": sha,
                        "plan_id": plan_id,
                        "case_id": case_id,
                        "method": method,
                        "n_seeds": n_seeds,
                        "n_ok": n_ok,
                        "bias_ess": "" if bess is None else bess,
                        "bias_ess_median": "" if bess_med is None else bess_med,
                        "debiased_bias_ess": "" if deb_bess is None else deb_bess,
                        "bias_ess_per_s": "" if bess_per_s is None else bess_per_s,
                        "bias_ess_per_1k": "" if bess_per_1k is None else bess_per_1k,
                        "median_wall_s": "" if wall is None else wall,
                        "median_evals": "" if evals is None else evals,
                        "median_max_rhat": "" if med_rhat is None else med_rhat,
                        "median_divs": "" if med_divs is None else med_divs,
                        "sum_seed_divs": "" if sum_divs is None else int(round(sum_divs)),
                        "median_min_ess_bulk": "" if med_ess_bulk is None else med_ess_bulk,
                        "median_min_ess_tail": "" if med_ess_tail is None else med_ess_tail,
                        "n_diag_clean": n_clean if n_clean_nonnull > 0 else "",
                        "n_rhat_101": n_rhat_101,
                        "reliability": entry.get("reliability") or "",
                        "dom_kernel": dom_kernel,
                        "wb_lift": wb_lift,
                        "wb_funnels": wb_funnels,
                        "wb_schur": wb_schur,
                        "evals_source": evals_source,
                        "mean_nll": "" if mean_nll is None else mean_nll,
                        "ece": "" if ece is None else ece,
                    }
                )

                n_iter = max(len(seed_bess), len(seed_rhat), len(seed_clean), n_seeds)
                for idx in range(n_iter):
                    sb = seed_bess[idx] if idx < len(seed_bess) else None
                    sr = seed_rhat[idx] if idx < len(seed_rhat) else None
                    sd = seed_divs[idx] if idx < len(seed_divs) else None
                    sc = seed_clean[idx] if idx < len(seed_clean) else None
                    seed_rows.append(
                        {
                            "split": split,
                            "hw": hw,
                            "case_id": case_id,
                            "method": method,
                            "seed_idx": idx,
                            "seed_bias_ess": "" if sb is None else sb,
                            "seed_rhat": "" if sr is None else sr,
                            "seed_divs": "" if sd is None else sd,
                            "seed_clean": "" if sc is None else sc,
                        }
                    )

    sum_cols = [
        "split", "hw", "sha", "plan_id", "case_id", "method", "n_seeds", "n_ok",
        "bias_ess", "bias_ess_median", "debiased_bias_ess", "bias_ess_per_s", "bias_ess_per_1k",
        "median_wall_s", "median_evals", "median_max_rhat", "median_divs", "sum_seed_divs",
        "median_min_ess_bulk", "median_min_ess_tail",
        "n_diag_clean", "n_rhat_101", "reliability", "dom_kernel", "wb_lift",
        "wb_funnels", "wb_schur", "evals_source", "mean_nll", "ece",
    ]
    with (OUT_DIR / "bakeoff_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_cols)
        w.writeheader()
        w.writerows(summary_rows)

    seed_cols = [
        "split", "hw", "case_id", "method", "seed_idx",
        "seed_bias_ess", "seed_rhat", "seed_divs", "seed_clean",
    ]
    with (OUT_DIR / "bakeoff_seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=seed_cols)
        w.writeheader()
        w.writerows(seed_rows)

    nonzero_md = [x for x in wb_meter_diffs if x[3] != 0.0]
    print(
        f"\nWhite-box meter_evals_diff == 0 on "
        f"{len(wb_meter_diffs) - len(nonzero_md)}/{len(wb_meter_diffs)} comparisons"
    )
    for x in nonzero_md:
        print("  nonzero diff:", x)

    print(f"\nWrote {len(summary_rows)} summary rows and {len(seed_rows)} seed rows.")


if __name__ == "__main__":
    main()
