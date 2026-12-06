#!/usr/bin/env python3
"""Extract structured JSON from results/colab_t4_run.log and emit tidy CSVs for R."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def main() -> None:
    paper_root = Path(__file__).resolve().parents[2]
    log_path = paper_root / "results" / "colab_t4_run.log"
    json_path = paper_root / "results" / "gpu_bench_results.json"

    if not log_path.exists():
        print(f"ERROR: {log_path} not found.", file=sys.stderr)
        sys.exit(1)

    text = log_path.read_text(encoding="utf-8", errors="replace")
    start_marker = "<<<JSON_START>>>"
    end_marker = "<<<JSON_END>>>"
    i0 = text.rfind(start_marker)
    i1 = text.rfind(end_marker)
    if i0 < 0 or i1 < 0 or i1 <= i0:
        print("ERROR: Could not find <<<JSON_START>>> ... <<<JSON_END>>> in log.", file=sys.stderr)
        sys.exit(1)

    raw_json = text[i0 + len(start_marker) : i1].strip()
    data = json.loads(raw_json)
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Wrote {json_path} ({len(raw_json)} bytes)")

    # 1. Tidy main benchmark CSV (scalar summary columns; per-chain lists stay in JSON)
    main_fields = [
        "target",
        "target_label",
        "n_data",
        "dim",
        "is_main_target",
        "phase1_cold_ms",
        "phase1_warm_ms",
        "has_converged_reference",
        "ref_nuts_rhat_max",
        "method",
        "wall_time_s_mean",
        "wall_time_s_sd",
        "total_4chain_warm_s",
        "total_4chain_cold_s",
        "tune_warm_ms",
        "tune_cold_ms",
        "compile_cold_ms",
        "tuned_step_size",
        "n_divergences_total",
        "max_treedepth_frac",
        "mean_leapfrog_steps",
        "accept_rate",
        "exact_grads",
        "exact_batches",
        "steps_per_batch",
        "bulk_ess_min",
        "tail_ess_min",
        "bulk_ess_median",
        "mean_ess_min",
        "bulk_ess_min_per_s",
        "tail_ess_min_per_s",
        "bulk_ess_med_per_s",
        "rhat_max",
        "rhat_median",
        "converged",
        "ztest_max_abs_z",
        "ztest_mean_abs_z",
        "ztest_frac_lt_2_5",
        "median_rel_std_err",
        "ztest_pass",
        "wall_speedup_vs_hmc",
        "wall_speedup_vs_surr",
        "wall_speedup_vs_nuts",
        "gpu_max_diff_vs_serial",
        "gpu_flag_flips_total",
        "gpu_first_diff_step_min",
        "gpu_first_flip_step_min",
    ]
    main_csv = paper_root / "results" / "main_benchmarks.csv"
    with main_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=main_fields)
        writer.writeheader()
        for tname, tinfo in data["targets"].items():
            for mname, minfo in tinfo["methods"].items():
                row = {
                    "target": tname,
                    "target_label": tinfo["label"],
                    "n_data": tinfo["n_data"],
                    "dim": tinfo["dim"],
                    "is_main_target": tinfo["is_main_target"],
                    "phase1_cold_ms": tinfo["phase1_cold_ms"],
                    "phase1_warm_ms": tinfo["phase1_warm_ms"],
                    "has_converged_reference": tinfo.get("has_converged_reference", False),
                    "ref_nuts_rhat_max": "" if tinfo.get("ref_nuts_rhat_max") is None else tinfo["ref_nuts_rhat_max"],
                    "method": mname,
                }
                for col in main_fields:
                    if col not in row:
                        val = minfo.get(col, "")
                        row[col] = "" if val is None else val
                writer.writerow(row)

    # 2. Roofline CSV
    roof_csv = paper_root / "results" / "roofline.csv"
    with roof_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target",
                "target_label",
                "n_data",
                "dim",
                "B",
                "lp_ms",
                "vg_ms",
                "lp_us_per_eval",
                "vg_us_per_eval",
                "lp_efficiency",
                "vg_efficiency",
            ],
        )
        writer.writeheader()
        for tname, tinfo in data["targets"].items():
            for _, rinfo in tinfo["roofline"].items():
                writer.writerow(
                    {
                        "target": tname,
                        "target_label": tinfo["label"],
                        "n_data": tinfo["n_data"],
                        "dim": tinfo["dim"],
                        **rinfo,
                    }
                )

    # 3. Scaling CSV (retaining convergence diagnostics & gate)
    scale_fields = [
        "target",
        "serial_surr_wall_s",
        "serial_step_ms_e2e",
        "family",
        "param",
        "batch_size",
        "wall_time_s",
        "wall_time_sd",
        "batch_ms_e2e",
        "steps_per_batch",
        "steps_per_s",
        "speedup_vs_serial_surr",
        "accept_rate",
        "q_match_post",
        "q_match_full_window",
        "rhat_max",
        "bulk_ess_min",
        "tail_ess_min",
        "converged",
        "bulk_ess_min_per_s",
    ]
    scale_csv = paper_root / "results" / "scaling.csv"
    with scale_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scale_fields)
        writer.writeheader()
        for tname, sinfo in data["scaling"].items():
            for row in sinfo["binary_tree"] + sinfo["linear"]:
                out_row = {
                    "target": tname,
                    "serial_surr_wall_s": sinfo["serial_surr_wall_s"],
                    "serial_step_ms_e2e": sinfo["serial_step_ms_e2e"],
                }
                for col in scale_fields:
                    if col not in out_row:
                        val = row.get(col, "")
                        out_row[col] = "" if val is None else val
                writer.writerow(out_row)

    # 4. Stress test CSV (scalar columns; per-chain arrays stay in JSON and draws/stress_flags.npz)
    stress_fields = [
        "eta",
        "accept_rate",
        "da_accept_rate",
        "q_match_full_window",
        "q_match_post_all",
        "q_match_s1",
        "serial_wall_s",
        "da_wall_s",
        "linear_K16_wall_s",
        "tree_D5_wall_s",
        "tree_D6_wall_s",
        "linear_batch_ms",
        "tree_D5_batch_ms",
        "tree_D6_batch_ms",
        "linear_steps_per_batch_post",
        "exact_surv_identity",
        "linear_steps_per_batch_chain_mean",
        "linear_steps_per_batch_post_sd",
        "geom_pred_steps_per_batch",
        "geom_rel_err_pct",
        "serial_steps_per_s",
        "da_steps_per_s",
        "linear_K16_steps_per_s",
        "tree_D5_steps_per_s",
        "tree_D6_steps_per_s",
        "pred_linear_K16_sps_from_eta0",
        "pred_tree_D5_sps_from_eta0",
    ]
    stress_csv = paper_root / "results" / "surrogate_stress.csv"
    stress_rows = data["surrogate_stress"]
    if stress_rows:
        with stress_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=stress_fields)
            writer.writeheader()
            for r in stress_rows:
                writer.writerow({col: r.get(col, "") for col in stress_fields})

    print("Extracted CSVs successfully.")


if __name__ == "__main__":
    main()
