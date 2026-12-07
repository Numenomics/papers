"""
Complete 2x2x2 Factorial Ablation (Q x split_rule x alpha-CROWN) at 4D, 8D, 16D.

Isolates the individual and interaction effects of:
  - Orthogonal pre-whitening rotation Q in O(d) (False vs True)
  - Split rule ("gradient_gap" vs "variance")
  - alpha-CROWN tangent optimization (alpha_top_m=0 vs alpha_top_m=24, alpha_steps=6, alpha_lr=0.8)

Evaluates on the exact same Bayesian logistic regression targets as Table 1
(dim in {4, 8, 16}, N=24, K=128, plus dim=16 K=512), with an independent
5 x 400,000-draw Prior-IS reference log Z and diagnostic tracking of whether
alpha-CROWN actually changes the partition.

Writes:
  - results/factorial_ablation.csv
  - results/factorial_ablation.json
  - results/tables/table_factorial_ablation.typ
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))

import crown_os_star as cos
import run_bench as rb


def prior_is_reference(
    o_fn_vec: Any,
    mu0: np.ndarray,
    sigma0: np.ndarray,
    n_draws: int = 400_000,
    n_reps: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Independent Monte Carlo Prior-IS estimate of log Z and ESS/n."""
    rng = np.random.default_rng(seed)
    dim = mu0.shape[0]
    log_zs = []
    ess_fracs = []
    for _ in range(n_reps):
        x = rng.normal(mu0, sigma0, size=(n_draws, dim))
        # Chunked evaluation to keep memory modest
        vals = []
        chunk = 50_000
        for i in range(0, n_draws, chunk):
            v = np.asarray(o_fn_vec(jnp.asarray(x[i : i + chunk])), dtype=np.float64)
            vals.append(v)
        lw = np.concatenate(vals, axis=0)
        lse = float(logsumexp(lw))
        lz = lse - math.log(n_draws)
        log_zs.append(lz)
        w_norm = np.exp(lw - lse)
        ess = 1.0 / float(np.sum(w_norm * w_norm))
        ess_fracs.append(ess / n_draws)
    return {
        "log_z_ref": float(np.mean(log_zs)),
        "log_z_ref_sd": float(np.std(log_zs, ddof=1)),
        "prior_is_ess_frac": float(np.mean(ess_fracs)),
    }


def run_factorial_ablation() -> list[dict[str, Any]]:
    configs = [
        (4, 128),
        (8, 128),
        (16, 128),
        (16, 512),
    ]
    seeds = (0, 1, 2)
    n_proposals = 4096
    all_rows: list[dict[str, Any]] = []

    for dim, max_boxes in configs:
        target = rb.make_logreg_target(dim=dim, n_obs=24, rho=0.0, prior_std=1.0, seed=0)
        o_fn = target["o_fn"]
        mu0 = target["mu0"]
        sigma0 = target["sigma0"]
        m_global = float(target["m_global"])
        box_radius = float(target["box_radius_sigma"])

        # Independent Prior-IS reference
        o_fn_vec = jax.jit(jax.vmap(o_fn))
        ref = prior_is_reference(
            o_fn_vec,
            np.asarray(mu0, dtype=np.float64),
            np.asarray(sigma0, dtype=np.float64),
            n_draws=400_000,
            n_reps=5,
            seed=100 + dim,
        )
        print(
            f"\n=== Logistic {dim}D (K={max_boxes}) | Prior-IS log Z = "
            f"{ref['log_z_ref']:.4f} +/- {ref['log_z_ref_sd']:.4f} "
            f"(ESS/n = {100*ref['prior_is_ess_frac']:.1f}%) ==="
        )

        # Precompute rotation Q once per dimension
        t_q0 = time.perf_counter()
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q.block_until_ready()
        t_q = time.perf_counter() - t_q0
        Q_const = jnp.asarray(np.asarray(Q, dtype=np.float64), dtype=jnp.float64)

        def rot_o_fn(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        for use_q in (False, True):
            work_o_fn = rot_o_fn if use_q else o_fn
            work_mu0 = jnp.zeros_like(mu0) if use_q else mu0
            work_sigma0 = jnp.ones_like(sigma0) if use_q else sigma0
            t_pre = t_q if use_q else 0.0

            for split_rule in ("gradient_gap", "variance"):
                for use_alpha in (False, True):
                    alpha_top_m = 24 if use_alpha else 0
                    t0 = time.perf_counter()
                    part = cos.build_refined_crown_partition(
                        work_o_fn,
                        work_mu0,
                        work_sigma0,
                        m_global=m_global,
                        max_boxes=max_boxes,
                        box_radius_sigma=box_radius,
                        split_rule=split_rule,
                        split_point="midpoint",
                        alpha_top_m=alpha_top_m,
                        alpha_steps=6,
                        alpha_lr=0.8,
                    )
                    t_build = time.perf_counter() - t0

                    enc = cos.compute_certified_evidence_bounds(work_o_fn, part)
                    log_l = float(enc["log_z_lower_certified"])
                    log_u = float(enc["log_z_upper_certified"])
                    width = float(enc["enclosure_width"])
                    contains_ref = bool(log_l <= ref["log_z_ref"] <= log_u)
                    assert contains_ref, (
                        f"Reference {ref['log_z_ref']} outside [{log_l}, {log_u}] "
                        f"for d={dim}, K={max_boxes}, Q={use_q}, split={split_rule}, alpha={use_alpha}"
                    )

                    # Sample across 3 seeds
                    n_acc_tot = 0
                    t_samp_tot = 0.0
                    for s in seeds:
                        ts0 = time.perf_counter()
                        key = jax.random.PRNGKey(9000 + 97 * s + max_boxes)
                        draws, stats = cos.sample_exact_os_star(
                            work_o_fn, part, key, n_proposals=n_proposals
                        )
                        draws.block_until_ready()
                        t_samp_tot += time.perf_counter() - ts0
                        assert stats["soundness_violations"] == 0.0
                        assert stats["lower_violations"] == 0.0
                        n_acc_tot += int(stats["n_exact_draws"])

                    acc_rate = n_acc_tot / (len(seeds) * n_proposals)
                    # Check how many leaf boxes have zero tilt (global ceiling / IBP constant)
                    a_norms = np.linalg.norm(np.asarray(part.a_tilts, dtype=np.float64), axis=-1)
                    frac_zero_tilt = float(np.mean(a_norms == 0.0))

                    row = {
                        "dim": dim,
                        "K": max_boxes,
                        "use_Q": use_q,
                        "split_rule": split_rule,
                        "use_alpha": use_alpha,
                        "accept_rate": acc_rate,
                        "n_exact_draws": n_acc_tot,
                        "n_proposals_total": len(seeds) * n_proposals,
                        "log_z_lower": log_l,
                        "log_z_upper": log_u,
                        "width": width,
                        "log_z_ref": ref["log_z_ref"],
                        "log_z_ref_sd": ref["log_z_ref_sd"],
                        "prior_is_ess_frac": ref["prior_is_ess_frac"],
                        "contains_ref": contains_ref,
                        "frac_zero_tilt": frac_zero_tilt,
                        "t_preprocess_s": t_pre,
                        "t_build_s": t_build,
                        "t_sample_total_s": t_samp_tot,
                    }
                    all_rows.append(row)
                    q_s = "Q" if use_q else "I"
                    sp_s = "var" if split_rule == "variance" else "gap"
                    al_s = "a=24" if use_alpha else "a=0 "
                    print(
                        f"  [{q_s} | {sp_s:3s} | {al_s}] acc={100*acc_rate:5.2f}% "
                        f"logL={log_l:8.4f} logU={log_u:8.4f} W={width:6.3f} "
                        f"zero_tilt={100*frac_zero_tilt:4.1f}% t_bld={t_build:.2f}s"
                    )

    # Save CSV and JSON
    csv_path = RESULTS_DIR / "factorial_ablation.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = RESULTS_DIR / "factorial_ablation.json"
    with open(json_path, "w") as f:
        json.dump(all_rows, f, indent=2)

    # Write Typst table
    _write_typst_table(all_rows, TABLES_DIR / "table_factorial_ablation.typ")
    print(f"\nSaved {len(all_rows)} rows to {csv_path}, {json_path}, and table_factorial_ablation.typ")
    return all_rows


def _fmt_outward_lo(x: float, nd: int = 2) -> str:
    factor = 10**nd
    v = math.floor(x * factor) / factor
    return f"{v:.{nd}f}"


def _fmt_outward_hi(x: float, nd: int = 2) -> str:
    factor = 10**nd
    v = math.ceil(x * factor) / factor
    return f"{v:.{nd}f}"


def _write_typst_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "#table(",
        "  columns: (auto, auto, auto, auto, auto, auto, auto, auto),",
        "  align: (left, center, center, center, right, right, right, right),",
        "  stroke: none,",
        "  table.hline(stroke: 1pt),",
        "  table.header(",
        "    [*Target*], [*$Q$*], [*Split*], [*$alpha$*], [*Accept (%)*], [*$log U_" + '"tot"' + "$*], [*Width*], [*$Delta W_alpha$*],",
        "  ),",
        "  table.hline(stroke: 0.5pt),",
    ]

    # Group by (dim, K, use_Q, split_rule) to compute Delta W_alpha = W(alpha=24) - W(alpha=0)
    by_key = {}
    for r in rows:
        by_key[(r["dim"], r["K"], r["use_Q"], r["split_rule"], r["use_alpha"])] = r

    for dim, K in [(4, 128), (8, 128), (16, 128), (16, 512)]:
        ref_val = by_key[(dim, K, False, "gradient_gap", False)]["log_z_ref"]
        label = f"{dim}D ($K={K}$)"
        first = True
        for use_q in (False, True):
            for split_rule in ("gradient_gap", "variance"):
                r0 = by_key[(dim, K, use_q, split_rule, False)]
                r1 = by_key[(dim, K, use_q, split_rule, True)]
                dw = r1["width"] - r0["width"]
                q_str = "Yes" if use_q else "No"
                sp_str = "Var" if split_rule == "variance" else "Gap"
                for use_a, r in ((False, r0), (True, r1)):
                    a_str = "24" if use_a else "0"
                    dw_str = "---" if not use_a else (
                        "0.000" if abs(dw) < 1e-12 else f"{dw:+.3f}"
                    )
                    lbl = label if first else ""
                    first = False
                    lines.append(
                        f"  [{lbl}], [{q_str}], [{sp_str}], [{a_str}], "
                        f"[{100.0 * r['accept_rate']:.2f}], "
                        f"[{_fmt_outward_hi(r['log_z_upper'], 2)}], "
                        f"[{r['width']:.2f}], [{dw_str}],"
                    )
        if (dim, K) != (16, 512):
            lines.append("  table.hline(stroke: 0.3pt),")

    lines.append("  table.hline(stroke: 1pt),")
    lines.append(")")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run_factorial_ablation()
