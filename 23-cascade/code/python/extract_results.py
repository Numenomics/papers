#!/usr/bin/env python3
"""Extract verified Cascade v0.9.0 benchmark summaries and seed records from APIN JSON ledgers."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

DEFAULT_BASELINES = (
    Path(os.environ["APIN_BASELINES_DIR"])
    if "APIN_BASELINES_DIR" in os.environ
    else Path(__file__).resolve().parents[4] / "apin" / "flywheel" / "baselines"
)
OUT_DIR = Path(__file__).resolve().parents[2] / "results"

STAN_BNN_SUITES = [
    ("dev", "cpu-4", "sota_bakeoff_v090_dev.json"),
    ("posteriordb", "cpu-4", "sota_bakeoff_v090_posteriordb.json"),
    ("posteriordb_holdout", "cpu-4", "sota_bakeoff_v090_posteriordb_holdout.json"),
    ("orthogonal", "cpu-4", "sota_bakeoff_v090_orthogonal.json"),
    ("applied", "cpu-4", "sota_bakeoff_v090_applied.json"),
    ("applied_v06", "cpu-4", "sota_bakeoff_v090_applied_v06.json"),
    ("bnn", "cpu-4", "sota_bakeoff_v090_bnn.json"),
]

CROSS_PPL_SUITES = [
    ("pymc_jax", "cpu-4", "sota_bakeoff_v090_pymc_jax.json"),
]


def norm_method(raw: str) -> str:
    if raw.startswith("numenomics_whitebox"):
        return "cascade_whitebox"
    if raw.startswith("numenomics_blackbox"):
        return "cascade_blackbox"
    if raw == "numenomics" or raw.startswith("numenomics:"):
        return "numenomics"
    return raw


def safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def extract_suite_rows(
    baselines: Path,
    suites: list[tuple[str, str, str]],
    *,
    collect_seeds: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, str, float]]]:
    summary_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    wb_meter_diffs: list[tuple[str, str, str, float]] = []

    for split, hw, fname in suites:
        doc = json.loads((baselines / fname).read_text())
        sha = str(doc.get("numenomics_git_sha", ""))[:10]
        plan_id = str(doc.get("plan_id", ""))
        batches = doc.get("shards") or []
        quarantined = doc.get("quarantined_shards") or []
        ta = doc.get("thermal_audit") or {}
        n_drift = 0
        max_drift = 0.0
        for s in batches:
            cal = s.get("calibration") or {}
            dr = safe_float(cal.get("drift"))
            lim = safe_float(cal.get("limit")) or 0.05
            if dr is not None:
                max_drift = max(max_drift, dr)
                if dr > lim:
                    n_drift += 1
        print(
            f"{split:20s} {hw:5s} sha={sha} cells={doc.get('n_cells_collected', 0)}/{doc.get('n_cells_planned', 0)} "
            f"miss={doc.get('n_missing', 0)} q={len(quarantined)} "
            f"drift>5%: {n_drift}/{len(batches)} (max={max_drift * 100:.2f}%) "
            f"freq_spread={ta.get('max_freq_spread_pct')}% temp_spread={ta.get('max_temp_spread_c')}C"
        )

        per_case = doc.get("per_case", {})
        for case_id, methods_dict in sorted(per_case.items()):
            for raw_method, entry in sorted(methods_dict.items()):
                method = norm_method(raw_method)
                n_seeds = int(entry.get("n", 0) or 0)
                status = entry.get("status") or {}
                n_ok = int(status.get("ok", 0) or 0)
                n_unavail = int(status.get("unavailable", 0) or 0)
                n_timeout = int(status.get("timeout", 0) or 0)
                n_error = int(status.get("error", 0) or 0) + int(status.get("crash", 0) or 0)
                accounted = n_ok + n_unavail + n_timeout + n_error
                if accounted != n_seeds:
                    raise ValueError(
                        f"Status count mismatch for {split}/{case_id}/{method}: "
                        f"ok={n_ok}+unavail={n_unavail}+timeout={n_timeout}+error_or_crash={n_error} != n={n_seeds} (raw={status})"
                    )

                # Skip engines unavailable on the host across all seeds (e.g., stanli).
                if n_seeds > 0 and n_unavail == n_seeds:
                    continue

                be = entry.get("bias_ess") or {}
                bess = safe_float(be.get("bias_ess"))
                bess_med = safe_float(be.get("bias_ess_median"))
                deb_bess = safe_float(be.get("debiased_bias_ess"))
                comp = safe_float(entry.get("median_compile_s"))
                wall = safe_float(entry.get("median_wall_s"))
                tot = safe_float(entry.get("median_total_s"))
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
                med_ess_bulk_s = safe_float(entry.get("median_ess_bulk_per_s"))
                min_ess_bulk_per_s = (
                    (med_ess_bulk / wall)
                    if (med_ess_bulk is not None and wall and wall > 0)
                    else None
                )
                cold_ess_bulk_per_s = (
                    (med_ess_bulk / tot)
                    if (med_ess_bulk is not None and tot and tot > 0)
                    else None
                )

                seed_clean = entry.get("seed_diag_clean") or []
                seed_rhat = entry.get("seed_max_rhat") or []
                seed_divs = entry.get("seed_divs") or []
                seed_bess = entry.get("seed_bias_ess") or []
                seed_rung = entry.get("seed_rung") or []
                seed_rel = entry.get("seed_reliability") or []
                seed_ess_s = entry.get("seed_ess_bulk_per_s") or []

                n_clean = sum(1 for x in seed_clean if x is True)
                n_rhat_101 = sum(
                    1
                    for x in seed_rhat
                    if safe_float(x) is not None and float(x) <= 1.01
                )
                n_std_plus = sum(
                    1 for x in seed_rung if x in ("Standard", "Precision")
                )
                n_precision = sum(1 for x in seed_rung if x == "Precision")
                n_rel_ok = sum(1 for x in seed_rel if x == "ok")
                n_flagged = sum(1 for x in seed_rel if x == "flagged")
                n_silent_fail = sum(1 for x in seed_rel if x == "silent_fail")
                sum_divs = (
                    sum(safe_float(x) or 0.0 for x in seed_divs)
                    if any(safe_float(x) is not None for x in seed_divs)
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

                if method in ("cascade_whitebox", "numenomics"):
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
                        "n_timeout": n_timeout,
                        "n_error": n_error,
                        "bias_ess": "" if bess is None else bess,
                        "bias_ess_median": "" if bess_med is None else bess_med,
                        "debiased_bias_ess": "" if deb_bess is None else deb_bess,
                        "bias_ess_per_s": "" if bess_per_s is None else bess_per_s,
                        "bias_ess_per_1k": "" if bess_per_1k is None else bess_per_1k,
                        "median_compile_s": "" if comp is None else comp,
                        "median_wall_s": "" if wall is None else wall,
                        "median_total_s": "" if tot is None else tot,
                        "median_evals": "" if evals is None else evals,
                        "median_max_rhat": "" if med_rhat is None else med_rhat,
                        "median_divs": "" if med_divs is None else med_divs,
                        "sum_seed_divs": "" if sum_divs is None else int(round(sum_divs)),
                        "median_min_ess_bulk": "" if med_ess_bulk is None else med_ess_bulk,
                        "median_min_ess_tail": "" if med_ess_tail is None else med_ess_tail,
                        "min_ess_bulk_per_s": "" if min_ess_bulk_per_s is None else min_ess_bulk_per_s,
                        "cold_ess_bulk_per_s": "" if cold_ess_bulk_per_s is None else cold_ess_bulk_per_s,
                        "median_ess_bulk_per_s": "" if med_ess_bulk_s is None else med_ess_bulk_s,
                        "n_diag_clean": n_clean,
                        "n_rhat_101": n_rhat_101,
                        "n_std_plus": n_std_plus,
                        "n_precision": n_precision,
                        "n_rel_ok": n_rel_ok,
                        "n_flagged": n_flagged,
                        "n_silent_fail": n_silent_fail,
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

                if collect_seeds:
                    n_iter = max(len(seed_bess), len(seed_rhat), len(seed_clean), n_seeds)
                    for idx in range(n_iter):
                        sb = seed_bess[idx] if idx < len(seed_bess) else None
                        sr = seed_rhat[idx] if idx < len(seed_rhat) else None
                        sd = seed_divs[idx] if idx < len(seed_divs) else None
                        sc = seed_clean[idx] if idx < len(seed_clean) else None
                        se = seed_ess_s[idx] if idx < len(seed_ess_s) else None
                        sg = seed_rung[idx] if idx < len(seed_rung) else None
                        sl = seed_rel[idx] if idx < len(seed_rel) else None
                        seed_rows.append(
                            {
                                "split": split,
                                "hw": hw,
                                "case_id": case_id,
                                "method": method,
                                "seed_idx": idx,
                                "seed_bias_ess": "" if sb is None else sb,
                                "seed_ess_bulk_per_s": "" if se is None else se,
                                "seed_rhat": "" if sr is None else sr,
                                "seed_divs": "" if sd is None else sd,
                                "seed_clean": "" if sc is None else sc,
                                "seed_rung": "" if sg is None else sg,
                                "seed_reliability": "" if sl is None else sl,
                            }
                        )

    return summary_rows, seed_rows, wb_meter_diffs


SUM_COLS = [
    "split", "hw", "sha", "plan_id", "case_id", "method",
    "n_seeds", "n_ok", "n_timeout", "n_error",
    "bias_ess", "bias_ess_median", "debiased_bias_ess", "bias_ess_per_s", "bias_ess_per_1k",
    "median_compile_s", "median_wall_s", "median_total_s", "median_evals",
    "median_max_rhat", "median_divs", "sum_seed_divs",
    "median_min_ess_bulk", "median_min_ess_tail",
    "min_ess_bulk_per_s", "cold_ess_bulk_per_s", "median_ess_bulk_per_s",
    "n_diag_clean", "n_rhat_101", "n_std_plus", "n_precision",
    "n_rel_ok", "n_flagged", "n_silent_fail", "reliability",
    "dom_kernel", "wb_lift", "wb_funnels", "wb_schur", "evals_source",
    "mean_nll", "ece",
]

SEED_COLS = [
    "split", "hw", "case_id", "method", "seed_idx",
    "seed_bias_ess", "seed_ess_bulk_per_s", "seed_rhat", "seed_divs",
    "seed_clean", "seed_rung", "seed_reliability",
]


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

    print("=== DRIFT, QUARANTINE, THERMAL & METERING AUDIT (v0.9.0) ===")
    stan_rows, seed_rows, wb_diffs = extract_suite_rows(
        baselines, STAN_BNN_SUITES, collect_seeds=True
    )
    cp_rows, _, cp_diffs = extract_suite_rows(
        baselines, CROSS_PPL_SUITES, collect_seeds=False
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "bakeoff_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUM_COLS)
        w.writeheader()
        w.writerows(stan_rows)

    with (OUT_DIR / "bakeoff_seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SEED_COLS)
        w.writeheader()
        w.writerows(seed_rows)

    with (OUT_DIR / "cross_ppl_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUM_COLS)
        w.writeheader()
        w.writerows(cp_rows)

    all_diffs = wb_diffs + cp_diffs
    nonzero_md = [x for x in all_diffs if x[3] != 0.0]
    print(
        f"\nCascade meter_evals_diff == 0 on "
        f"{len(all_diffs) - len(nonzero_md)}/{len(all_diffs)} comparisons"
    )
    for x in nonzero_md:
        print("  nonzero diff:", x)

    print(
        f"\nWrote {len(stan_rows)} Stan/BNN summary rows, "
        f"{len(seed_rows)} seed rows, and {len(cp_rows)} Cross-PPL summary rows."
    )


if __name__ == "__main__":
    main()
