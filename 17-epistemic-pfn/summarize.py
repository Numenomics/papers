#!/usr/bin/env python3
"""Validate archived 10-family PFN benchmark results and emit Typst table JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "results" / "benchmark_10families.json"
DEFAULT_OUT = HERE / "manuscript" / "tables.json"

FAMILY_LABELS = {
    "pfn_nig_v1": "NIG linear",
    "pfn_bma_v1": "BMA quadratic",
    "pfn_pool_v1": "Grouped pooling",
    "pfn_glmm_v1": "Logistic GLMM",
    "pfn_mmm_grid_v1": "MMM bank (16 warps)",
    "pfn_mmm_v1": "MMM nonlinear",
    "pfn_robust_v1": "Student-t hetero.",
    "pfn_gp_v1": "Gaussian process",
    "pfn_its_v1": "Interrupted series",
    "pfn_synth_v1": "Synthetic control",
}

HEADLINE_METHODS = (
    "ExactBayesOracle",
    "ConjugateRidge",
    "DiagonalPFN",
    "BalancedCoupling",
    "NumenomicsPFN",
    "NumPyHMC",
)


def fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "--"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return f"{val:.{digits}f}"


def fmt_signed(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "--"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return f"{val:+.{digits}f}"


def build_tables(raw: dict) -> dict:
    rows = raw["rows"]
    if not rows:
        raise ValueError("benchmark archive contains no rows")
    index: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row["failures"] != 0:
            raise ValueError(f"unexpected failure in {row['family']} / {row['method']}")
        key = (row["family"], row["method"])
        if key in index:
            raise ValueError(f"duplicate benchmark entry: {key}")
        index[key] = row

    energy_table = []
    for fam, label in FAMILY_LABELS.items():
        sample = next((r for (f, _), r in index.items() if f == fam), None)
        if sample is None:
            raise KeyError(f"missing family {fam}")
        cells = {}
        for m in HEADLINE_METHODS:
            r = index.get((fam, m))
            cells[m] = fmt(r["energy"], 3) if r is not None else "--"
        pfn = index[(fam, "NumenomicsPFN")]
        hmc = index[(fam, "NumPyHMC")]
        energy_table.append(
            {
                "family": fam,
                "label": label,
                "split": sample["split"],
                "grade": sample["grade"],
                "energy": cells,
                "pfn_ms": fmt(pfn["warm_ms"], 2),
                "hmc_ms": fmt(hmc["warm_ms"], 1),
                "speedup": f"{hmc['warm_ms'] / pfn['warm_ms']:.1f}x",
            }
        )

    decisions = []
    for fam in ("pfn_mmm_grid_v1", "pfn_mmm_v1", "pfn_its_v1", "pfn_synth_v1"):
        for m in ("ExactBayesOracle", "ConjugateRidge", "DiagonalPFN", "BalancedCoupling", "NumenomicsPFN", "NumPyHMC"):
            r = index.get((fam, m))
            if r is None:
                continue
            decisions.append(
                {
                    "family": FAMILY_LABELS[fam],
                    "split": r["split"],
                    "method": m,
                    "decision_crps": fmt(r["decision_crps"], 4),
                    "energy": fmt(r["energy"], 4),
                    "cov90": fmt(r["cov90"], 3),
                    "warm_ms": fmt(r["warm_ms"], 2),
                    "open_score": fmt_signed(r["open_score"], 3),
                }
            )

    coupling = []
    for fam in ("pfn_nig_v1", "pfn_bma_v1", "pfn_pool_v1", "pfn_its_v1"):
        for m in ("ExactBayesOracle", "DiagonalPFN", "BalancedCoupling", "NumenomicsPFN"):
            r = index[(fam, m)]
            coupling.append(
                {
                    "family": FAMILY_LABELS[fam],
                    "method": m,
                    "marginal_nll": fmt(r["marginal_nll"], 4),
                    "joint_nll": fmt(r["joint_nll"], 4),
                    "dependence_gain": fmt_signed(r["dependence_gain"], 4),
                    "energy": fmt(r["energy"], 4),
                    "shuffle_energy": fmt(r["shuffle_energy"], 4),
                }
            )

    calibration = []
    for fam in ("pfn_nig_v1", "pfn_pool_v1", "pfn_gp_v1", "pfn_its_v1"):
        r = index[(fam, "NumenomicsPFN")]
        cal = r["calibration"]
        guaranteed = bool(cal.get("conformal_guarantee", False))
        cov_key = "calibrated_trajectory_coverage" if guaranteed else "transfer_trajectory_coverage"
        calibration.append(
            {
                "family": FAMILY_LABELS[fam],
                "split": r["split"],
                "pit_ks": fmt(cal["ks"], 3),
                "pit_w1": fmt(cal["w1"], 3),
                "raw_traj": fmt(cal["raw_trajectory_coverage"], 3),
                "post_traj": fmt(cal[cov_key], 3),
                "regime": "conformal" if guaranteed else "transfer",
            }
        )

    return {
        "seed": raw["seed"],
        "train_tasks": raw["train_tasks"],
        "draws": raw["draws"],
        "energy_table": energy_table,
        "decisions": decisions,
        "coupling": coupling,
        "calibration": calibration,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding="utf-8"))
    tables = build_tables(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
