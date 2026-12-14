#!/usr/bin/env python3
"""Validate archived PFN v2 + external SOTA benchmark results and emit Typst table JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "results" / "benchmark_10families.json"
DEFAULT_OUT = HERE / "manuscript" / "tables.json"

EXPECTED_SPLITS_GRADES = {
    "pfn_nig_v1": ("dev", "A"),
    "pfn_bma_v1": ("dev", "A"),
    "pfn_pool_v1": ("dev", "A"),
    "pfn_glmm_v1": ("dev", "C"),
    "pfn_mmm_grid_v1": ("dev", "A"),
    "pfn_mmm_v1": ("dev", "C"),
    "pfn_robust_v1": ("dev", "C"),
    "pfn_gp_v1": ("val", "A"),
    "pfn_its_v1": ("holdout", "A"),
    "pfn_synth_v1": ("holdout", "C"),
}

FAMILY_LABELS = {
    "pfn_nig_v1": "NIG linear",
    "pfn_bma_v1": "BMA quadratic",
    "pfn_pool_v1": "Grouped pooling",
    "pfn_glmm_v1": "Logistic GLMM",
    "pfn_mmm_grid_v1": "MMM bank (16 warps)",
    "pfn_mmm_v1": "MMM nonlinear",
    "pfn_robust_v1": "Student-t noise",
    "pfn_gp_v1": "Gaussian process",
    "pfn_its_v1": "Interrupted series",
    "pfn_synth_v1": "Synthetic control",
}

BLIND_LABELS = {
    "blind_gp_matern": "Matérn-3/2 GP",
    "blind_duplicate_latent": "Duplicate latent",
    "blind_hetero_heavy": "Hetero. Student-t",
    "blind_ar_shift": "AR(1) + cov. shift",
}

HEADLINE_METHODS = (
    "ExactBayesOracle",
    "ConjugateRidge",
    "DiagonalPFN",
    "BalancedCoupling",
    "NumenomicsPFNDyadic",
    "NumenomicsPFN",
    "NumPyHMC",
)

SOTA_TRACK1_METHODS = (
    "ExactBayesOracle",
    "NumenomicsPFN",
    "NumenomicsPFNDyadic",
    "EpICL",
    "PriorLabsTabPFNV2",
    "PriorLabsTabPFNBalanced",
    "NGBoost",
    "NumPyHMC",
)

DECISION_METHODS = (
    "ExactBayesOracle",
    "NumenomicsPFN",
    "NumenomicsPFNDyadic",
    "EpICL",
    "PriorLabsTabPFNV2",
    "NumPyHMC",
)

BLIND_METHODS = (
    "ConjugateRidge",
    "NumenomicsPFNAuto",
    "PriorLabsTabPFNV2",
    "PriorLabsTabPFNBalanced",
    "EpICL",
    "EpiCopula",
    "NGBoost",
)


def fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "--"
    if math.isinf(val):
        return "∞" if val > 0 else "-∞"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    if abs(val) >= 1000.0:
        return f"{val:.0f}"
    return f"{val:.{digits}f}"


def fmt_jnll(row: dict[str, Any] | None, digits: int = 3) -> str:
    if row is None:
        return "--"
    if row.get("joint_nll_infinite") or row.get("infinite_fields", {}).get("joint_nll") == "positive_infinity":
        return "∞"
    return fmt(row.get("joint_nll"), digits)


def fmt_signed(val: float | None, digits: int = 3, *, neg_inf: bool = False) -> str:
    if neg_inf:
        return "-∞"
    if val is None:
        return "--"
    if math.isinf(val):
        return "+∞" if val > 0 else "-∞"
    if abs(val) < 0.5 * (10 ** (-digits)):
        val = 0.0
    return f"{val:+.{digits}f}"


def _index_rows(
    rows: list[dict[str, Any]],
    label: str,
    expected_k: int | None = None,
    *,
    require_paired_digests: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    if not rows:
        raise ValueError(f"benchmark archive section '{label}' contains no rows")
    index: dict[tuple[str, str], dict[str, Any]] = {}
    family_digests: dict[str, list[str]] = {}
    for row in rows:
        if row["failures"] != 0:
            raise ValueError(f"unexpected failure in {label}: {row['family']} / {row['method']}")
        if expected_k is not None and row["k"] != expected_k:
            raise ValueError(
                f"unpaired task count in {label} ({row['family']} / {row['method']}): "
                f"expected k={expected_k}, got k={row['k']}"
            )
        if require_paired_digests and "task_digests" in row:
            digests = list(row["task_digests"])
            if len(digests) != row["k"]:
                raise ValueError(f"task_digests length mismatch in {label}: {row['family']} / {row['method']}")
            prev = family_digests.setdefault(row["family"], digests)
            if digests != prev:
                raise ValueError(f"unpaired task_digests in {label}: {row['family']} / {row['method']}")
        key = (row["family"], row["method"])
        if key in index:
            raise ValueError(f"duplicate benchmark entry in {label}: {key}")
        index[key] = row
    return index


def build_tables(raw: dict[str, Any]) -> dict[str, Any]:
    k_paired = int(raw.get("k_paired", 10))
    k_blind = int(raw.get("k_blind", raw["blind_rows"][0]["k"] if raw.get("blind_rows") else 15))
    index = _index_rows(raw["rows"], "rows")
    k10_index = _index_rows(
        raw["sota_k10_rows"],
        "sota_k10_rows",
        expected_k=k_paired,
        require_paired_digests=True,
    )
    blind_index = _index_rows(
        raw["blind_rows"],
        "blind_rows",
        expected_k=k_blind,
        require_paired_digests=True,
    )

    energy_table = []
    speedups: list[float] = []
    pfn_warm_ms_all: list[float] = []
    max_grade_a_excess_nll = 0.0

    for fam, label in FAMILY_LABELS.items():
        sample = next((r for (f, _), r in index.items() if f == fam), None)
        if sample is None:
            raise KeyError(f"missing family {fam}")
        exp_split, exp_grade = EXPECTED_SPLITS_GRADES[fam]
        if (sample["split"], sample["grade"]) != (exp_split, exp_grade):
            raise ValueError(
                f"split/grade mismatch for {fam}: got {(sample['split'], sample['grade'])}, "
                f"expected {(exp_split, exp_grade)}"
            )
        cells = {}
        for m in HEADLINE_METHODS:
            r = index.get((fam, m))
            if r is None:
                if m == "ExactBayesOracle" and sample["grade"] != "A":
                    cells[m] = "--"
                    continue
                raise KeyError(f"missing headline row {(fam, m)}")
            suffix = "*" if r["k"] != int(raw.get("k_full", 25)) else ""
            cells[m] = fmt(r["energy"], 3) + suffix
        pfn = index[(fam, "NumenomicsPFN")]
        hmc = index[(fam, "NumPyHMC")]
        ratio_ms = float(hmc["warm_ms"]) / float(pfn["warm_ms"])
        speedups.append(ratio_ms)
        pfn_warm_ms_all.append(float(pfn["warm_ms"]))
        if sample["grade"] == "A" and pfn.get("excess_nll") is not None:
            max_grade_a_excess_nll = max(max_grade_a_excess_nll, abs(float(pfn["excess_nll"])))
        energy_table.append(
            {
                "family": fam,
                "label": label,
                "split": sample["split"],
                "grade": sample["grade"],
                "energy": cells,
                "pfn_jnll": fmt_jnll(pfn, 3),
                "dyadic_jnll": fmt_jnll(index[(fam, "NumenomicsPFNDyadic")], 3),
                "pfn_ms": fmt(pfn["warm_ms"], 2),
                "hmc_ms": fmt(hmc["warm_ms"], 1) + ("*" if hmc["k"] != pfn["k"] else ""),
                "speedup": f"{ratio_ms:.0f}x" if ratio_ms >= 100 else f"{ratio_ms:.1f}x",
            }
        )

    sota_track1 = []
    jnll_wins_vs_tabpfn = 0
    energy_wins_vs_tabpfn = 0
    jnll_wins_vs_epicl = 0
    energy_wins_vs_epicl = 0
    tabpfn_bal_inf_families = 0

    for fam, label in FAMILY_LABELS.items():
        sample = k10_index[(fam, "NumenomicsPFN")]
        tab = k10_index[(fam, "PriorLabsTabPFNV2")]
        bal = k10_index[(fam, "PriorLabsTabPFNBalanced")]
        if float(sample["joint_nll"]) < float(tab["joint_nll"]):
            jnll_wins_vs_tabpfn += 1
        if float(sample["energy"]) < float(tab["energy"]):
            energy_wins_vs_tabpfn += 1
        if bal.get("joint_nll_infinite"):
            tabpfn_bal_inf_families += 1
        epi = k10_index.get((fam, "EpICL"))
        if epi is not None:
            if float(sample["energy"]) < float(epi["energy"]):
                energy_wins_vs_epicl += 1
            if epi.get("joint_nll") is None or float(sample["joint_nll"]) < float(epi["joint_nll"]):
                jnll_wins_vs_epicl += 1

        energy_cells = {}
        jnll_cells = {}
        ms_cells = {}
        for m in SOTA_TRACK1_METHODS:
            r = k10_index.get((fam, m))
            if r is None:
                if (m == "ExactBayesOracle" and sample["grade"] != "A") or (
                    m == "EpICL" and fam == "pfn_glmm_v1"
                ):
                    energy_cells[m] = "--"
                    jnll_cells[m] = "--"
                    ms_cells[m] = "--"
                    continue
                raise KeyError(f"missing paired K={k_paired} SOTA row {(fam, m)}")
            energy_cells[m] = fmt(r["energy"], 3)
            jnll_cells[m] = fmt_jnll(r, 3)
            ms_cells[m] = fmt(r["warm_ms"], 1)
        sota_track1.append(
            {
                "family": fam,
                "label": label,
                "split": sample["split"],
                "grade": sample["grade"],
                "energy": energy_cells,
                "jnll": jnll_cells,
                "pfn_ms": fmt(sample["warm_ms"], 2),
                "tabpfn_ms": ms_cells["PriorLabsTabPFNV2"],
                "epicl_ms": ms_cells["EpICL"],
            }
        )

    decisions = []
    for fam in ("pfn_mmm_grid_v1", "pfn_mmm_v1", "pfn_its_v1", "pfn_synth_v1"):
        for m in DECISION_METHODS:
            r = k10_index.get((fam, m))
            if r is None:
                continue
            decisions.append(
                {
                    "family": FAMILY_LABELS[fam],
                    "split": r["split"],
                    "method": m,
                    "decision_crps": fmt(r["decision_crps"], 4),
                    "energy": fmt(r["energy"], 4),
                    "joint_nll": fmt_jnll(r, 4),
                    "cov90": fmt(r["cov90"], 3),
                    "warm_ms": fmt(r["warm_ms"], 2) if r["warm_ms"] < 100 else fmt(r["warm_ms"], 1),
                    "contrast_mode": r.get("contrast_mode") or "structural_joint",
                }
            )

    blind_table = []
    for fam, label in BLIND_LABELS.items():
        energy_cells = {}
        jnll_cells = {}
        crps_cells = {}
        ms_cells = {}
        for m in BLIND_METHODS:
            r = blind_index[(fam, m)]
            energy_cells[m] = fmt(r["energy"], 3)
            jnll_cells[m] = fmt_jnll(r, 3)
            crps_cells[m] = fmt(r["marginal_crps"], 3)
            ms_cells[m] = fmt(r["warm_ms"], 1)
        blind_table.append(
            {
                "family": fam,
                "label": label,
                "energy": energy_cells,
                "jnll": jnll_cells,
                "crps": crps_cells,
                "auto_ms": fmt(blind_index[(fam, "NumenomicsPFNAuto")]["warm_ms"], 1),
                "tabpfn_ms": ms_cells["PriorLabsTabPFNV2"],
                "epicl_ms": ms_cells["EpICL"],
            }
        )

    coupling = []
    for fam in ("pfn_nig_v1", "pfn_bma_v1", "pfn_gp_v1", "pfn_synth_v1"):
        for m in (
            "ExactBayesOracle",
            "DiagonalPFN",
            "BalancedCoupling",
            "NumenomicsPFNDyadic",
            "NumenomicsPFN",
        ):
            r = index.get((fam, m))
            if r is None:
                continue
            neg_inf = r.get("infinite_fields", {}).get("dependence_gain") == "negative_infinity"
            coupling.append(
                {
                    "family": FAMILY_LABELS[fam],
                    "method": m,
                    "marginal_nll": fmt(r["marginal_nll"], 4),
                    "joint_nll": fmt_jnll(r, 4),
                    "dependence_gain": fmt_signed(r["dependence_gain"], 4, neg_inf=neg_inf),
                    "energy": fmt(r["energy"], 4),
                    "shuffle_energy": fmt(r["shuffle_energy"], 4),
                }
            )

    calibration = []
    for fam in ("pfn_nig_v1", "pfn_bma_v1", "pfn_gp_v1", "pfn_pool_v1", "pfn_its_v1"):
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

    claims = {
        "k_full": int(raw.get("k_full", 25)),
        "k_paired": k_paired,
        "k_blind": k_blind,
        "pfn_ms_min": fmt(min(pfn_warm_ms_all), 2),
        "pfn_ms_max": fmt(max(pfn_warm_ms_all), 2),
        "hmc_speedup_min": f"{min(speedups):.1f}x",
        "hmc_speedup_max": f"{max(speedups):.0f}x",
        "max_grade_a_excess_nll": fmt(max_grade_a_excess_nll, 4),
        "jnll_wins_vs_tabpfn": jnll_wins_vs_tabpfn,
        "jnll_wins_vs_epicl": jnll_wins_vs_epicl,
        "energy_wins_vs_tabpfn": energy_wins_vs_tabpfn,
        "energy_wins_vs_epicl": energy_wins_vs_epicl,
        "tabpfn_bal_inf_families": tabpfn_bal_inf_families,
        "bma_pfn_jnll": fmt_jnll(index[("pfn_bma_v1", "NumenomicsPFN")], 4),
        "bma_oracle_jnll": fmt_jnll(index[("pfn_bma_v1", "ExactBayesOracle")], 4),
        "gp_pfn_jnll": fmt_jnll(index[("pfn_gp_v1", "NumenomicsPFN")], 4),
        "gp_oracle_jnll": fmt_jnll(index[("pfn_gp_v1", "ExactBayesOracle")], 4),
        "synth_cont_jnll": fmt_jnll(index[("pfn_synth_v1", "NumenomicsPFN")], 4),
        "synth_dyadic_jnll": fmt_jnll(index[("pfn_synth_v1", "NumenomicsPFNDyadic")], 4),
        "blind_ar_auto_jnll": fmt_jnll(blind_index[("blind_ar_shift", "NumenomicsPFNAuto")], 3),
        "blind_ar_tabpfn_jnll": fmt_jnll(blind_index[("blind_ar_shift", "PriorLabsTabPFNV2")], 3),
        "blind_hetero_auto_jnll": fmt_jnll(blind_index[("blind_hetero_heavy", "NumenomicsPFNAuto")], 3),
        "blind_hetero_tabpfn_jnll": fmt_jnll(blind_index[("blind_hetero_heavy", "PriorLabsTabPFNV2")], 3),
        "blind_gp_auto_jnll": fmt_jnll(blind_index[("blind_gp_matern", "NumenomicsPFNAuto")], 3),
        "blind_dup_auto_energy": fmt(blind_index[("blind_duplicate_latent", "NumenomicsPFNAuto")]["energy"], 3),
        "blind_dup_epicl_energy": fmt(blind_index[("blind_duplicate_latent", "EpICL")]["energy"], 3),
    }

    return {
        "seed": raw["seed"],
        "paired_seed": raw.get("paired_seed", raw["seed"]),
        "blind_seed": raw["blind_seed"],
        "train_tasks": raw["train_tasks"],
        "blind_train_tasks": raw.get("blind_train_tasks", raw["train_tasks"]),
        "draws": raw["draws"],
        "claims": claims,
        "energy_table": energy_table,
        "sota_track1": sota_track1,
        "decisions": decisions,
        "blind_table": blind_table,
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
    args.out.write_text(
        json.dumps(tables, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
