"""
Concentrated (Non-Prior-Dominated) Logistic Regression Benchmark + Prior-IS Baseline.

Constructs strongly concentrated Bayesian logistic regression posteriors with
N = 10*d observations and UNSCALED design X_{ij} ~ N(0, 1) (prior N(0, I_d),
m_global = 0) at d in {4, 8, 12, 16}, so the posterior concentrates tightly
away from the prior (large Hessian eigenvalues, tiny Prior-IS ESS/n).

Compares:
  1. CROWN-OS* (pre-whitened Q, variance-weighted split, clamped tilted-mean cut,
     adaptive core radius R_sigma so exterior tail mass is negligible) +
     outward-rounded IEEE-754 binary64 evidence certification.
  2. Prior Importance Sampling (5 x 400,000 draws) — showing Prior-IS collapse
     (ESS/n -> 0 and severe downward bias in log Z_hat).
  3. Independent Laplace Student-t(df=10) Importance Sampling reference
     (5 x 400,000 draws) centered at the MAP with Hessian covariance, giving
     high-ESS ground-truth log Z_ref (+/- SD) to verify 100% containment.

Also computes Prior-IS references for the prior-dominated N=24 benchmarks
(4D, 8D, 12D, 16D) for side-by-side comparison.

Writes:
  - results/concentrated_logreg.csv
  - results/concentrated_logreg.json
  - results/tables/table_concentrated_logreg.typ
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
from scipy import optimize as sp_opt
from scipy import special as sp_special
from scipy import stats as sp_stats

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))

import crown_os_star as cos
import certified_ieee754 as cert


def make_concentrated_logreg_target(
    dim: int,
    n_obs: int,
    design_scale: float = 1.0,
    prior_std: float = 1.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Concentrated Bayesian logistic regression with unscaled design (design_scale=1.0)."""
    rng = np.random.default_rng(8000 + 37 * dim + 13 * n_obs + seed)
    X_np = rng.normal(0.0, design_scale, size=(n_obs, dim))
    w_true = rng.normal(0.0, 0.8, size=(dim,))
    logits_true = X_np @ w_true
    probs_true = sp_special.expit(logits_true)
    y_np = rng.binomial(1, probs_true).astype(np.float64)

    X = jnp.asarray(X_np, dtype=jnp.float64)
    y = jnp.asarray(y_np, dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        logits = X @ x
        return jnp.sum(y * logits - jnp.logaddexp(0.0, logits))

    return {
        "name": f"conc_logreg_{dim}d_n{n_obs}",
        "dim": dim,
        "n_obs": n_obs,
        "X_np": X_np,
        "y_np": y_np,
        "o_fn": o_fn,
        "mu0": jnp.zeros((dim,), dtype=jnp.float64),
        "sigma0": jnp.full((dim,), prior_std, dtype=jnp.float64),
        "m_global": 0.0,
    }


def compute_map_and_hessian(X_np: np.ndarray, y_np: np.ndarray, prior_std: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact MAP and negative log-posterior Hessian via Newton/BFGS."""
    dim = X_np.shape[1]
    inv_v = 1.0 / (prior_std * prior_std)

    def neg_log_post(w: np.ndarray) -> float:
        eta = X_np @ w
        ll = float(np.sum(y_np * eta - np.logaddexp(0.0, eta)))
        lp = -0.5 * inv_v * float(np.dot(w, w)) - 0.5 * dim * math.log(2.0 * math.pi * prior_std * prior_std)
        return -(ll + lp)

    def grad_nlp(w: np.ndarray) -> np.ndarray:
        p = sp_special.expit(X_np @ w)
        return -(X_np.T @ (y_np - p) - inv_v * w)

    def hess_nlp(w: np.ndarray) -> np.ndarray:
        p = sp_special.expit(X_np @ w)
        w_diag = p * (1.0 - p)
        return (X_np.T * w_diag[None, :]) @ X_np + inv_v * np.eye(dim)

    res = sp_opt.minimize(neg_log_post, np.zeros(dim), jac=grad_nlp, hess=hess_nlp, method="Newton-CG", tol=1e-12)
    w_map = res.x
    H_map = hess_nlp(w_map)
    log_post_map = -neg_log_post(w_map)
    return w_map, H_map, log_post_map


def prior_is_estimate(
    X_np: np.ndarray,
    y_np: np.ndarray,
    prior_std: float = 1.0,
    n_draws: int = 400_000,
    n_reps: int = 5,
    seed: int = 101,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    dim = X_np.shape[1]
    lzs = []
    ess_fracs = []
    for _ in range(n_reps):
        w = rng.normal(0.0, prior_std, size=(n_draws, dim))
        lws = []
        chunk = 50_000
        for i in range(0, n_draws, chunk):
            eta = w[i : i + chunk] @ X_np.T
            lws.append(np.sum(y_np[None, :] * eta - np.logaddexp(0.0, eta), axis=-1))
        lw = np.concatenate(lws, axis=0)
        lse = float(sp_special.logsumexp(lw))
        lzs.append(lse - math.log(n_draws))
        wn = np.exp(lw - lse)
        ess_fracs.append((1.0 / float(np.sum(wn * wn))) / n_draws)
    return {
        "prior_is_log_z": float(np.mean(lzs)),
        "prior_is_sd": float(np.std(lzs, ddof=1)),
        "prior_is_ess_frac": float(np.mean(ess_fracs)),
    }


def laplace_student_t_is_reference(
    X_np: np.ndarray,
    y_np: np.ndarray,
    w_map: np.ndarray,
    H_map: np.ndarray,
    prior_std: float = 1.0,
    df: float = 10.0,
    n_draws: int = 400_000,
    n_reps: int = 5,
    seed: int = 202,
) -> dict[str, float]:
    """
    Independent high-ESS reference log Z via multivariate Student-t(df) IS
    centered at w_map with scale matrix Sigma = H_map^{-1}.
    """
    rng = np.random.default_rng(seed)
    dim = X_np.shape[1]
    Sigma = np.linalg.inv(H_map)
    L_cov = np.linalg.cholesky(Sigma)
    log_det_L = float(np.sum(np.log(np.diag(L_cov))))
    inv_v = 1.0 / (prior_std * prior_std)
    log_prior_norm = -0.5 * dim * math.log(2.0 * math.pi * prior_std * prior_std)
    # Multivariate Student-t log density constant
    log_t_norm = (
        sp_special.gammaln(0.5 * (df + dim))
        - sp_special.gammaln(0.5 * df)
        - 0.5 * dim * math.log(df * math.pi)
        - log_det_L
    )

    lzs = []
    ess_fracs = []
    for _ in range(n_reps):
        # Sample x = w_map + L_cov @ z / sqrt(chi2 / df)
        z = rng.normal(0.0, 1.0, size=(n_draws, dim))
        chi2 = rng.chisquare(df, size=(n_draws,))
        scale_t = np.sqrt(df / chi2)
        u = z * scale_t[:, None]  # L_cov^{-1} (x - w_map)
        x = w_map[None, :] + u @ L_cov.T

        quad_t = np.sum(u * u, axis=-1)
        log_q = log_t_norm - 0.5 * (df + dim) * np.log1p(quad_t / df)

        lws = []
        chunk = 50_000
        for i in range(0, n_draws, chunk):
            xc = x[i : i + chunk]
            eta = xc @ X_np.T
            ll = np.sum(y_np[None, :] * eta - np.logaddexp(0.0, eta), axis=-1)
            lp = log_prior_norm - 0.5 * inv_v * np.sum(xc * xc, axis=-1)
            lws.append(ll + lp - log_q[i : i + chunk])
        lw = np.concatenate(lws, axis=0)
        lse = float(sp_special.logsumexp(lw))
        lzs.append(lse - math.log(n_draws))
        wn = np.exp(lw - lse)
        ess_fracs.append((1.0 / float(np.sum(wn * wn))) / n_draws)

    return {
        "ref_log_z": float(np.mean(lzs)),
        "ref_sd": float(np.std(lzs, ddof=1)),
        "ref_ess_frac": float(np.mean(ess_fracs)),
    }


def _choose_adaptive_radius(dim: int, log_z_est: float) -> float:
    """Choose R_sigma so log P_0(Omega_tail) <= log_z_est - 14."""
    target_log_tail = log_z_est - 14.0
    # 2 * d * Phi(-R) <= exp(target_log_tail) => log_sf(R) <= target_log_tail - log(2*d)
    target_log_sf = target_log_tail - math.log(2.0 * dim)
    r = 6.0
    while float(sp_stats.norm.logsf(r)) > target_log_sf and r < 30.0:
        r += 0.5
    return r


def main() -> None:
    specs = [
        # (dim, n_obs, design_scale, K, label)
        (4, 40, 1.0, 256, "Conc. LogReg 4D (N=40)"),
        (8, 80, 1.0, 512, "Conc. LogReg 8D (N=80)"),
        (12, 120, 1.0, 512, "Conc. LogReg 12D (N=120)"),
        (16, 160, 1.0, 512, "Conc. LogReg 16D (N=160)"),
    ]

    rows: list[dict[str, Any]] = []
    for dim, n_obs, d_scale, K, label in specs:
        tgt = make_concentrated_logreg_target(dim=dim, n_obs=n_obs, design_scale=d_scale, prior_std=1.0, seed=0)
        X_np, y_np = tgt["X_np"], tgt["y_np"]
        o_fn = tgt["o_fn"]
        mu0, sigma0 = tgt["mu0"], tgt["sigma0"]

        w_map, H_map, log_post_map = compute_map_and_hessian(X_np, y_np, prior_std=1.0)
        eigs = np.linalg.eigvalsh(H_map)
        n_eigs_gt2 = int(np.sum(eigs > 2.0))
        min_eig = float(np.min(eigs))
        max_eig = float(np.max(eigs))

        # Independent references
        ref = laplace_student_t_is_reference(X_np, y_np, w_map, H_map, prior_std=1.0, df=10.0)
        pis = prior_is_estimate(X_np, y_np, prior_std=1.0)

        # Exact MAP-centered + rotated Q working base with proven global ceiling:
        # Let g = grad o(w_map), mu_work = sigma0^2 * g.
        # Under theta = mu_work + sigma0 * (Q @ z), z ~ N(0, I_d):
        #   o_map(z) = o(mu_work + sigma0 * (Q @ z)) - (1/sigma0) * mu_work^T (Q @ z) - ||mu_work||^2 / (2*sigma0^2)
        # By global concavity of o(theta), o(theta) - g^T theta <= o(w_map) - g^T w_map for ALL theta in R^d,
        # so o_map(z) <= M_global := o(w_map) - g^T w_map + 0.5 * sigma0^2 * ||g||^2 unconditionally!
        t_pre0 = time.perf_counter()
        p_map = sp_special.expit(X_np @ w_map)
        g_map = X_np.T @ (y_np - p_map)
        o_map_val = float(np.sum(y_np * (X_np @ w_map) - np.logaddexp(0.0, X_np @ w_map)))
        mu_work_np = g_map.copy()  # sigma0 = 1.0
        m_global_map = o_map_val - float(np.dot(g_map, w_map)) + 0.5 * float(np.dot(g_map, g_map)) + 1e-12

        # Hessian eigenbasis Q at w_map
        _, Q_np = np.linalg.eigh(H_map)
        Q_const = jnp.asarray(Q_np, dtype=jnp.float64)
        mu_work_j = jnp.asarray(mu_work_np, dtype=jnp.float64)
        half_norm_sq = 0.5 * float(np.dot(mu_work_np, mu_work_np))
        t_pre = time.perf_counter() - t_pre0

        def map_rot_o_fn(z: jax.Array) -> jax.Array:
            qz = Q_const @ z
            theta = mu_work_j + qz
            return o_fn(theta) - jnp.dot(mu_work_j, qz) - half_norm_sq

        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)

        # Adaptive radius so m_global_map + log P_0(Omega_tail) <= ref_log_z - 14
        R_sigma = _choose_adaptive_radius(dim, ref["ref_log_z"] - m_global_map)

        # Build partition with MAP-centered Q + variance split + midpoint cut (symmetric around MAP!)
        t_b0 = time.perf_counter()
        part = cos.build_refined_crown_partition(
            map_rot_o_fn,
            work_mu0,
            work_sigma0,
            m_global=m_global_map,
            max_boxes=K,
            box_radius_sigma=R_sigma,
            split_rule="variance",
            split_point="midpoint",
            alpha_top_m=0,
        )
        t_build = time.perf_counter() - t_b0

        # Outward-rounded IEEE-754 evidence certification
        t_c0 = time.perf_counter()
        enc_cert = cert.certify_partition_evidence_ieee754(map_rot_o_fn, part)
        t_cert = time.perf_counter() - t_c0

        log_l = float(enc_cert["log_z_lower_cert"])
        log_u = float(enc_cert["log_z_upper_cert"])
        width = float(enc_cert["enclosure_width_cert"])
        contains_ref = bool(log_l <= ref["ref_log_z"] <= log_u)
        assert contains_ref, f"{label}: ref {ref['ref_log_z']} outside [{log_l}, {log_u}]"

        # Exact OS* sampling (3 seeds x 4,096 = 12,288 proposals)
        n_acc = 0
        n_prop_tot = 3 * 4096
        t_s0 = time.perf_counter()
        for s in (0, 1, 2):
            key = jax.random.PRNGKey(9500 + 97 * s + dim)
            draws, stats = cos.sample_exact_os_star(map_rot_o_fn, part, key, n_proposals=4096)
            draws.block_until_ready()
            assert stats["soundness_violations"] == 0.0
            assert stats["lower_violations"] == 0.0
            n_acc += int(stats["n_exact_draws"])
        t_samp = time.perf_counter() - t_s0
        acc_rate = n_acc / n_prop_tot
        log_z_hat = log_u + math.log(acc_rate) if acc_rate > 0 else float("-inf")
        pis_err = pis["prior_is_log_z"] - ref["ref_log_z"]

        print(
            f"[{label:24s}] eig=[{min_eig:.1f}, {max_eig:.1f}] R={R_sigma:.1f} K={K} | "
            f"CROWN acc={100*acc_rate:5.2f}% ({n_acc}/{n_prop_tot}) "
            f"cert=[{log_l:.2f}, {log_u:.2f}] W={width:.2f} | "
            f"ref={ref['ref_log_z']:.3f}+/-{ref['ref_sd']:.3f} (t-IS ESS={100*ref['ref_ess_frac']:.1f}%) | "
            f"Prior-IS={pis['prior_is_log_z']:.2f}+/-{pis['prior_is_sd']:.2f} "
            f"(err={pis_err:+.2f}, ESS={100*pis['prior_is_ess_frac']:.4f}%)"
        )

        rows.append(
            {
                "name": tgt["name"],
                "label": label,
                "dim": dim,
                "n_obs": n_obs,
                "K": K,
                "R_sigma": R_sigma,
                "min_hess_eig": min_eig,
                "max_hess_eig": max_eig,
                "n_hess_eigs_gt2": n_eigs_gt2,
                "accept_rate": acc_rate,
                "n_exact_draws": n_acc,
                "n_proposals": n_prop_tot,
                "log_z_lower_cert": log_l,
                "log_z_upper_cert": log_u,
                "width_cert": width,
                "log_z_hat": log_z_hat if math.isfinite(log_z_hat) else None,
                "ref_log_z": ref["ref_log_z"],
                "ref_sd": ref["ref_sd"],
                "ref_ess_frac": ref["ref_ess_frac"],
                "contains_ref": contains_ref,
                "prior_is_log_z": pis["prior_is_log_z"],
                "prior_is_sd": pis["prior_is_sd"],
                "prior_is_ess_frac": pis["prior_is_ess_frac"],
                "prior_is_err": pis_err,
                "t_pre_s": t_pre,
                "t_build_s": t_build,
                "t_cert_s": t_cert,
                "t_sample_s": t_samp,
            }
        )

    csv_path = RESULTS_DIR / "concentrated_logreg.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = RESULTS_DIR / "concentrated_logreg.json"
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    _write_typst_table(rows, TABLES_DIR / "table_concentrated_logreg.typ")
    print(f"\nSaved {len(rows)} rows to {csv_path}, {json_path}, and table_concentrated_logreg.typ")


def _fmt_lo(x: float) -> str:
    return f"{math.floor(x * 100.0) / 100.0:.2f}"


def _fmt_hi(x: float) -> str:
    return f"{math.ceil(x * 100.0) / 100.0:.2f}"


def _write_typst_table(rows: list[dict[str, Any]], out_path: Path) -> None:
    lines = [
        "#table(",
        "  columns: (auto, auto, auto, auto, auto, auto, auto, auto),",
        "  align: (left, right, right, right, right, right, right, right),",
        "  stroke: none,",
        "  table.hline(stroke: 1pt),",
        "  table.header(",
        "    [*Target*], [*$lambda(H)$*], [*Prior-IS ESS*], [*Prior-IS err*], [*$log Z_" + '"ref"' + "$*], [*Cert. $[log L, log U]$*], [*Width*], [*Accept (%)*],",
        "  ),",
        "  table.hline(stroke: 0.5pt),",
    ]
    for r in rows:
        eig_s = f"[{r['min_hess_eig']:.1f}, {r['max_hess_eig']:.1f}]"
        ess_pct = 100.0 * r["prior_is_ess_frac"]
        ess_s = f"{ess_pct:.4f}%" if ess_pct < 0.01 else f"{ess_pct:.2f}%"
        err_s = f"{r['prior_is_err']:+.2f}"
        ref_s = f"{r['ref_log_z']:.2f}"
        enc_s = f"[{_fmt_lo(r['log_z_lower_cert'])}, {_fmt_hi(r['log_z_upper_cert'])}]"
        lines.append(
            f"  [{r['label']}], [{eig_s}], [{ess_s}], [{err_s}], [{ref_s}], "
            f"[{enc_s}], [{r['width_cert']:.2f}], [{100*r['accept_rate']:.2f}],"
        )
    lines.append("  table.hline(stroke: 1pt),")
    lines.append(")")
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
