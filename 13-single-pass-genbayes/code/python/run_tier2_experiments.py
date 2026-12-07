"""Tier-2 verification experiments for Paper 13:
A. Wishart-inverse bias elimination: compare ratio_mode in {raw, wishart_debiased, reciprocal}
   at d=8 (Exp 1 R0, R1), d=30 (Poisson M=5), and d=50 (Poisson M=5 and M=6).
B. Ribatet/Muller post-hoc sandwich-warp baseline on Exp 4b (anisotropic r in {1, 2, 4, 8})
   and Exp 1 R2 (heteroskedastic).
C. Non-Gaussian small-n quasi-separated Binomial-Logistic GLM comparing Standard Bayes,
   Same-Meat Plug-In (MLE), Same-Meat Plug-In (MAP), Ribatet/Muller Sandwich-Warp,
   and MBAR Path-Sandwich (wishart_debiased & reciprocal).

Saves results to results/tier2_experiments.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import binomtest

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
sys.path.insert(0, str(THIS_DIR))

from mbar_bridge import calibrate_path_from_bridge, compute_score_meat_matrix  # noqa: E402
from models import (  # noqa: E402
    Dataset,
    ModelSpec,
    make_anisotropic_dataset,
    make_exp1_dataset,
    make_highdim_dataset,
    pointwise_loglik_np,
    pointwise_score_and_hessian_np,
)
from run_bench import evaluate_posterior  # noqa: E402
from samplers import (  # noqa: E402
    compute_same_meat_eta,
    fit_mle_np,
    run_exact_path_conjugate_gaussian,
    run_same_meat_plugin_nuts,
    sample_bridge_single_pass,
    sample_fixed_eta,
)


def _spd_sqrt_and_inv_sqrt(mat: np.ndarray, floor_rel: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    sym = 0.5 * (mat + mat.T)
    ev, vec = np.linalg.eigh(sym)
    floor = max(1e-12, floor_rel * float(np.max(ev)))
    ev_safe = np.maximum(ev, floor)
    sqrt_m = (vec * np.sqrt(ev_safe)) @ vec.T
    inv_sqrt_m = (vec * (1.0 / np.sqrt(ev_safe))) @ vec.T
    return 0.5 * (sqrt_m + sqrt_m.T), 0.5 * (inv_sqrt_m + inv_sqrt_m.T)


def run_sandwich_warp_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    spec: ModelSpec,
    seed: int,
    draws_eta1: np.ndarray | None = None,
    eta1_wall_ms: float | None = None,
) -> tuple[np.ndarray, float]:
    """Ribatet (2012) / Muller (2013) post-hoc affine sandwich-warp on eta=1 NUTS draws.

    Computes theta_tilde = mu_hat + C (theta - mu_hat) with C = Sigma_sand^{1/2} Sigma(1)^{-1/2}.
    """
    t0 = time.perf_counter()
    if draws_eta1 is None:
        draws_eta1, mcmc_sec, _ = sample_fixed_eta(X_train, y_train, spec, eta=1.0, seed=seed)
        wall_ms = mcmc_sec * 1000.0
    else:
        wall_ms = float(eta1_wall_ms or 0.0)
    t_warp0 = time.perf_counter()
    d = X_train.shape[1]
    mu_hat = np.mean(draws_eta1, axis=0)
    cov_1 = np.cov(draws_eta1.T, ddof=1)
    P0 = (1.0 / (spec.prior_std ** 2)) * np.eye(d, dtype=np.float64)
    scores, w_hess, H_lik = pointwise_score_and_hessian_np(mu_hat, X_train, y_train, spec)
    H_tot = 0.5 * ((H_lik + P0) + (H_lik + P0).T)
    c_fac, low = cho_factor(H_tot, lower=True)
    H_tot_inv = cho_solve((c_fac, low), np.eye(d, dtype=np.float64))
    J_mat = compute_score_meat_matrix(
        scores=scores,
        w_hess=w_hess,
        X=X_train,
        H_tot_inv=H_tot_inv,
        eta=1.0,
        score_mode=spec.score_mode,
    )
    cov_sand = H_tot_inv @ J_mat @ H_tot_inv
    sand_sqrt, _ = _spd_sqrt_and_inv_sqrt(cov_sand)
    _, cov1_inv_sqrt = _spd_sqrt_and_inv_sqrt(cov_1)
    C_warp = sand_sqrt @ cov1_inv_sqrt
    warped = mu_hat[None, :] + (draws_eta1 - mu_hat[None, :]) @ C_warp.T
    warp_ms = (time.perf_counter() - t_warp0) * 1000.0
    total_ms = wall_ms + warp_ms if draws_eta1 is not None else (time.perf_counter() - t0) * 1000.0
    return warped, total_ms


def run_exp_a_wishart_bias() -> dict[str, Any]:
    """Compare raw vs wishart_debiased vs reciprocal on d=8, d=30, d=50."""
    print("=== Exp A: Wishart-Inverse Bias Elimination (d=8, 30, 50) ===", flush=True)
    out: dict[str, Any] = {}

    # 1. d=8 linear regression (R0 and R1, 20 datasets each) vs Exact Path
    for regime in ("R0_wellspec", "R1_heavy_tail"):
        ratios_vs_exact: dict[str, list[float]] = {"raw": [], "wishart_debiased": [], "reciprocal": []}
        ess_list: list[float] = []
        for idx in range(20):
            ds = make_exp1_dataset(regime, idx)
            seed_base = 10000 + (0 if regime == "R0_wellspec" else 1) * 1000 + idx
            _, ex_eta, *_ = run_exact_path_conjugate_gaussian(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 77
            )
            etas_ref = (0.04, 0.22360679774997896, 1.25)
            draws, etas_arr, _, diag = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base
            )
            ll_by_state = np.stack(
                [pointwise_loglik_np(draws[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
                axis=0,
            )
            for mode in ("raw", "wishart_debiased", "reciprocal"):
                cal = calibrate_path_from_bridge(
                    draws, etas_arr, ll_by_state, ds.X_train, ds.y_train, ds.spec,
                    seed=seed_base + 10, compute_loo=False, r_eff=diag.r_eff,
                    resample_on_boundary=True, resample_on_failure=True,
                    ratio_mode=mode,
                )
                ratios_vs_exact[mode].append(cal.eta_psand / ex_eta)
                if mode == "wishart_debiased":
                    ess_list.append(cal.ess_at_psand)
        out[f"d8_{regime}"] = {
            mode: {
                "mean_ratio_vs_exact": float(np.mean(vals)),
                "sd_ratio_vs_exact": float(np.std(vals, ddof=1)),
                "share_below_1": float(np.mean(np.array(vals) < 1.0)),
            }
            for mode, vals in ratios_vs_exact.items()
        }
        out[f"d8_{regime}"]["mean_ess"] = float(np.mean(ess_list))
        print(
            f"  d=8 {regime}: raw={out[f'd8_{regime}']['raw']['mean_ratio_vs_exact']:.4f} "
            f"(below1={out[f'd8_{regime}']['raw']['share_below_1']:.0%}), "
            f"deb={out[f'd8_{regime}']['wishart_debiased']['mean_ratio_vs_exact']:.4f} "
            f"(below1={out[f'd8_{regime}']['wishart_debiased']['share_below_1']:.0%}), "
            f"recip={out[f'd8_{regime}']['reciprocal']['mean_ratio_vs_exact']:.4f} "
            f"(below1={out[f'd8_{regime}']['reciprocal']['share_below_1']:.0%})",
            flush=True,
        )

    # 2. High-dim Poisson GLM: d=30 (M=5) and d=50 (M=5 and M=6), 10 datasets each
    for dim, M_list in ((30, (5,)), (50, (5, 6))):
        n_ds = 10
        plugin_etas: list[float] = []
        plugin_marg: list[float] = []
        plugin_joint: list[float] = []
        for idx in range(n_ds):
            ds = make_highdim_dataset("poisson", dim=dim, dataset_idx=idx)
            seed_base = 50000 + dim * 100 + idx
            draws_plug, eta_plug, *_ = run_same_meat_plugin_nuts(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 50
            )
            ev_p = evaluate_posterior(draws_plug, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
            plugin_etas.append(eta_plug)
            plugin_marg.append(ev_p["cov95_marg"])
            plugin_joint.append(ev_p["cov95_joint"])
        out[f"poisson_d{dim}_plugin"] = {
            "mean_eta": float(np.mean(plugin_etas)),
            "marg_cov": float(np.mean(plugin_marg)),
            "joint_cov": float(np.mean(plugin_joint)),
        }

        per_M_etas: dict[int, dict[str, list[float]]] = {}
        for M in M_list:
            per_M_etas[M] = {"raw": [], "wishart_debiased": [], "reciprocal": []}
            mode_metrics: dict[str, dict[str, list[float]]] = {
                m: {"ratio_vs_plug": [], "marg": [], "joint": [], "ess": []}
                for m in ("raw", "wishart_debiased", "reciprocal")
            }
            etas_ref = tuple(float(x) for x in np.geomspace(0.04, 1.25, M))
            for idx in range(n_ds):
                ds = make_highdim_dataset("poisson", dim=dim, dataset_idx=idx)
                seed_base = 50000 + dim * 100 + idx
                draws, etas_arr, _, diag = sample_bridge_single_pass(
                    ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base + M
                )
                ll_by_state = np.stack(
                    [pointwise_loglik_np(draws[k], ds.X_train, ds.y_train, ds.spec) for k in range(M)],
                    axis=0,
                )
                for mode in ("raw", "wishart_debiased", "reciprocal"):
                    cal = calibrate_path_from_bridge(
                        draws, etas_arr, ll_by_state, ds.X_train, ds.y_train, ds.spec,
                        seed=seed_base + 10 + M, compute_loo=False, r_eff=diag.r_eff,
                        resample_on_boundary=True, resample_on_failure=True,
                        ratio_mode=mode,
                    )
                    per_M_etas[M][mode].append(cal.eta_psand)
                    mode_metrics[mode]["ratio_vs_plug"].append(cal.eta_psand / plugin_etas[idx])
                    mode_metrics[mode]["ess"].append(cal.ess_at_psand)
                    if cal.samples_psand is not None:
                        ev = evaluate_posterior(cal.samples_psand, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
                        mode_metrics[mode]["marg"].append(ev["cov95_marg"])
                        mode_metrics[mode]["joint"].append(ev["cov95_joint"])

            key = f"poisson_d{dim}_M{M}"
            out[key] = {
                mode: {
                    "mean_eta_vs_plugin": float(np.mean(mm["ratio_vs_plug"])),
                    "share_below_plugin": float(np.mean(np.array(mm["ratio_vs_plug"]) < 1.0)),
                    "marg_cov": float(np.mean(mm["marg"])),
                    "joint_cov": float(np.mean(mm["joint"])),
                    "mean_ess": float(np.mean(mm["ess"])),
                }
                for mode, mm in mode_metrics.items()
            }
            print(
                f"  Poisson d={dim} M={M} (plugin marg={out[f'poisson_d{dim}_plugin']['marg_cov']:.3f}, "
                f"joint={out[f'poisson_d{dim}_plugin']['joint_cov']:.3f}): "
                f"raw={out[key]['raw']['mean_eta_vs_plugin']:.3f} (m={out[key]['raw']['marg_cov']:.3f}, j={out[key]['raw']['joint_cov']:.3f}) | "
                f"deb={out[key]['wishart_debiased']['mean_eta_vs_plugin']:.3f} (m={out[key]['wishart_debiased']['marg_cov']:.3f}, j={out[key]['wishart_debiased']['joint_cov']:.3f}) | "
                f"recip={out[key]['reciprocal']['mean_eta_vs_plugin']:.3f} (m={out[key]['reciprocal']['marg_cov']:.3f}, j={out[key]['reciprocal']['joint_cov']:.3f})",
                flush=True,
            )

        if dim == 50:
            out["poisson_d50_M6_vs_M5_ratio"] = {
                mode: float(np.mean(np.array(per_M_etas[6][mode]) / np.array(per_M_etas[5][mode])))
                for mode in ("raw", "wishart_debiased", "reciprocal")
            }
            print("  d=50 M=6/M=5 ratio:", out["poisson_d50_M6_vs_M5_ratio"], flush=True)

    return out


def run_exp_b_sandwich_warp() -> dict[str, Any]:
    """Ribatet/Muller post-hoc sandwich-warp baseline on Exp 4b (anisotropic) and Exp 1 R2."""
    print("=== Exp B: Ribatet/Muller Sandwich-Warp Baseline ===", flush=True)
    out: dict[str, Any] = {"exp4b_anisotropic": {}, "exp1_R2_heterosked": {}}

    # 1. Experiment 4b: r in {1, 2, 4, 8}, 20 datasets per level
    for r in (1.0, 2.0, 4.0, 8.0):
        mbar_noisy, mbar_clean, mbar_joint = [], [], []
        warp_noisy, warp_clean, warp_joint, warp_ms_list = [], [], [], []
        std_noisy, std_clean, std_joint = [], [], []
        for idx in range(20):
            ds = make_anisotropic_dataset(aniso_ratio=r, dataset_idx=idx)
            seed_base = 80000 + int(r * 100) + idx
            # Standard Bayes (eta=1) + Sandwich Warp
            draws_std, std_sec, _ = sample_fixed_eta(ds.X_train, ds.y_train, ds.spec, eta=1.0, seed=seed_base + 1)
            draws_warp, w_ms = run_sandwich_warp_baseline(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 1,
                draws_eta1=draws_std, eta1_wall_ms=std_sec * 1000.0,
            )
            warp_ms_list.append(w_ms)
            # MBAR Bridge (wishart_debiased)
            etas_ref = (0.04, 0.22360679774997896, 1.25)
            draws_b, etas_arr, _, diag = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base
            )
            ll_by_state = np.stack(
                [pointwise_loglik_np(draws_b[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
                axis=0,
            )
            cal = calibrate_path_from_bridge(
                draws_b, etas_arr, ll_by_state, ds.X_train, ds.y_train, ds.spec,
                seed=seed_base + 10, compute_loo=False, r_eff=diag.r_eff,
                resample_on_boundary=True, resample_on_failure=True,
                ratio_mode="wishart_debiased",
            )
            for samples, n_lst, c_lst, j_lst in (
                (draws_std, std_noisy, std_clean, std_joint),
                (draws_warp, warp_noisy, warp_clean, warp_joint),
                (cal.samples_psand, mbar_noisy, mbar_clean, mbar_joint),
            ):
                q_lo = np.quantile(samples, 0.025, axis=0)
                q_hi = np.quantile(samples, 0.975, axis=0)
                covered = (ds.theta_true >= q_lo) & (ds.theta_true <= q_hi)
                n_lst.append(float(covered[1]))
                c_lst.append(float(np.mean(covered[2:])))
                ev = evaluate_posterior(samples, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
                j_lst.append(float(ev["cov95_joint"]))

        out["exp4b_anisotropic"][f"r={int(r)}"] = {
            "std_bayes": {"noisy_cov": float(np.mean(std_noisy)), "clean_cov": float(np.mean(std_clean)), "joint_cov": float(np.mean(std_joint))},
            "mbar_debiased": {"noisy_cov": float(np.mean(mbar_noisy)), "clean_cov": float(np.mean(mbar_clean)), "joint_cov": float(np.mean(mbar_joint))},
            "sandwich_warp": {"noisy_cov": float(np.mean(warp_noisy)), "clean_cov": float(np.mean(warp_clean)), "joint_cov": float(np.mean(warp_joint)), "mean_ms": float(np.mean(warp_ms_list))},
        }
        res_r = out["exp4b_anisotropic"][f"r={int(r)}"]
        print(
            f"  Aniso r={int(r)}: MBAR noisy={res_r['mbar_debiased']['noisy_cov']:.3f} clean={res_r['mbar_debiased']['clean_cov']:.3f} joint={res_r['mbar_debiased']['joint_cov']:.3f} | "
            f"Warp noisy={res_r['sandwich_warp']['noisy_cov']:.3f} clean={res_r['sandwich_warp']['clean_cov']:.3f} joint={res_r['sandwich_warp']['joint_cov']:.3f} ({res_r['sandwich_warp']['mean_ms']:.1f}ms)",
            flush=True,
        )

    # 2. Experiment 1 R2 (heteroskedastic, 20 datasets)
    r2_warp_m, r2_warp_j, r2_warp_ms = [], [], []
    for idx in range(20):
        ds = make_exp1_dataset("R2_heteroscedastic", idx)
        seed_base = 12000 + idx
        draws_warp, w_ms = run_sandwich_warp_baseline(ds.X_train, ds.y_train, ds.spec, seed=seed_base)
        ev = evaluate_posterior(draws_warp, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
        r2_warp_m.append(ev["cov95_marg"])
        r2_warp_j.append(ev["cov95_joint"])
        r2_warp_ms.append(w_ms)
    out["exp1_R2_heterosked"] = {
        "sandwich_warp_marg_cov": float(np.mean(r2_warp_m)),
        "sandwich_warp_joint_cov": float(np.mean(r2_warp_j)),
        "sandwich_warp_mean_ms": float(np.mean(r2_warp_ms)),
    }
    print(f"  Exp1 R2 Sandwich-Warp: marg={np.mean(r2_warp_m):.3f}, joint={np.mean(r2_warp_j):.3f} ({np.mean(r2_warp_ms):.1f}ms)", flush=True)
    return out


def make_quasiseparated_binomial_dataset(dataset_idx: int, n_train: int = 40, d: int = 6) -> Dataset:
    """Small-n quasi-separated overdispersed Binomial GLM (m=3 trials, Beta-Binomial kappa=1.5).

    Strong signal + small n pushes the MLE toward the flat logistic tail (where
    H_lik(theta_MLE) collapses and MAP/MLE plug-in curvature disagrees strongly
    with the skewed, prior-regularized posterior covariance Sigma(eta)).
    """
    rng = np.random.default_rng(91000 + dataset_idx)
    X_train = rng.normal(size=(n_train, d))
    X_train[:, 0] = 1.0
    X_test = rng.normal(size=(100, d))
    X_test[:, 0] = 1.0

    theta_true = np.array([0.0, 2.2, -2.0, 1.5, -1.2, 0.8], dtype=np.float64)[:d]
    m_trials = 3.0
    kappa = 1.5  # Beta-Binomial overdispersion: Var(Y) = m p (1-p) * (1 + (m-1)/(kappa+1)) = 1.8x

    def _sim(X: np.ndarray) -> np.ndarray:
        lin = X @ theta_true
        p_mean = 1.0 / (1.0 + np.exp(-lin))
        a = np.clip(p_mean * kappa, 1e-4, 1e4)
        b = np.clip((1.0 - p_mean) * kappa, 1e-4, 1e4)
        p_draw = rng.beta(a, b)
        return rng.binomial(int(m_trials), p_draw).astype(np.float64)

    y_train = _sim(X_train)
    y_test = _sim(X_test)
    spec = ModelSpec(
        name="quasisep_binom_d6_n40",
        family="binomial",
        prior_std=2.0,
        n_trials=m_trials,
        score_mode="hc2",
    )
    return Dataset(
        regime=spec.name,
        dataset_idx=dataset_idx,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        theta_true=theta_true,
        theta_kl=theta_true.copy(),
        spec=spec,
    )


def run_exp_c_nongaussian() -> dict[str, Any]:
    """Non-Gaussian small-n quasi-separated Binomial GLM: MBAR vs Same-Meat Plug-In (MLE & MAP) vs Warp."""
    print("=== Exp C: Non-Gaussian Small-n Quasi-Separated Binomial GLM (d=6, n=40, 30 datasets) ===", flush=True)
    n_ds = 30
    methods = ("std_bayes", "plugin_mle", "plugin_map", "sandwich_warp", "mbar_debiased", "mbar_reciprocal")
    stats: dict[str, dict[str, list[float]]] = {
        m: {"marg": [], "joint": [], "eta": [], "width": []} for m in methods
    }

    for idx in range(n_ds):
        ds = make_quasiseparated_binomial_dataset(idx, n_train=40, d=6)
        seed_base = 92000 + idx
        d = ds.X_train.shape[1]
        P0 = (1.0 / (ds.spec.prior_std ** 2)) * np.eye(d, dtype=np.float64)

        # 1. Standard Bayes + Sandwich Warp
        draws_std, std_sec, _ = sample_fixed_eta(ds.X_train, ds.y_train, ds.spec, eta=1.0, seed=seed_base + 1)
        ev_std = evaluate_posterior(draws_std, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
        stats["std_bayes"]["marg"].append(ev_std["cov95_marg"])
        stats["std_bayes"]["joint"].append(ev_std["cov95_joint"])
        stats["std_bayes"]["eta"].append(1.0)
        stats["std_bayes"]["width"].append(ev_std["width95"])

        draws_warp, _ = run_sandwich_warp_baseline(
            ds.X_train, ds.y_train, ds.spec, seed=seed_base + 1,
            draws_eta1=draws_std, eta1_wall_ms=std_sec * 1000.0,
        )
        ev_w = evaluate_posterior(draws_warp, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
        stats["sandwich_warp"]["marg"].append(ev_w["cov95_marg"])
        stats["sandwich_warp"]["joint"].append(ev_w["cov95_joint"])
        stats["sandwich_warp"]["eta"].append(1.0)
        stats["sandwich_warp"]["width"].append(ev_w["width95"])

        # 2. Same-Meat Plug-In (MLE, exact paper baseline)
        draws_mle, eta_mle, *_ = run_same_meat_plugin_nuts(
            ds.X_train, ds.y_train, ds.spec, seed=seed_base + 2
        )
        ev_mle = evaluate_posterior(draws_mle, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
        stats["plugin_mle"]["marg"].append(ev_mle["cov95_marg"])
        stats["plugin_mle"]["joint"].append(ev_mle["cov95_joint"])
        stats["plugin_mle"]["eta"].append(eta_mle)
        stats["plugin_mle"]["width"].append(ev_mle["width95"])

        # 3. Same-Meat Plug-In (MAP at eta=1: evaluates H_tot = H_lik + P0 and J at MAP)
        theta_map = fit_mle_np(ds.X_train, ds.y_train, ds.spec, l2_reg=1.0 / (ds.spec.prior_std ** 2))
        scores_m, w_hess_m, H_lik_m = pointwise_score_and_hessian_np(theta_map, ds.X_train, ds.y_train, ds.spec)
        H_tot_m = 0.5 * ((H_lik_m + P0) + (H_lik_m + P0).T)
        c_fac, low = cho_factor(H_tot_m, lower=True)
        H_inv_m = cho_solve((c_fac, low), np.eye(d, dtype=np.float64))
        J_m = compute_score_meat_matrix(
            scores=scores_m, w_hess=w_hess_m, X=ds.X_train, H_tot_inv=H_inv_m, eta=1.0, score_mode="hc2"
        )
        eta_map = float(np.clip(d / max(float(np.trace(H_inv_m @ J_m)), 1e-12), 0.04, 1.25))
        draws_map, _, _ = sample_fixed_eta(ds.X_train, ds.y_train, ds.spec, eta=eta_map, seed=seed_base + 3)
        ev_map = evaluate_posterior(draws_map, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
        stats["plugin_map"]["marg"].append(ev_map["cov95_marg"])
        stats["plugin_map"]["joint"].append(ev_map["cov95_joint"])
        stats["plugin_map"]["eta"].append(eta_map)
        stats["plugin_map"]["width"].append(ev_map["width95"])

        # 4. MBAR Path-Sandwich (wishart_debiased & reciprocal)
        etas_ref = (0.04, 0.22360679774997896, 1.25)
        draws_b, etas_arr, _, diag = sample_bridge_single_pass(
            ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base + 4
        )
        ll_by_state = np.stack(
            [pointwise_loglik_np(draws_b[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
            axis=0,
        )
        for key, mode in (("mbar_debiased", "wishart_debiased"), ("mbar_reciprocal", "reciprocal")):
            cal = calibrate_path_from_bridge(
                draws_b, etas_arr, ll_by_state, ds.X_train, ds.y_train, ds.spec,
                seed=seed_base + 10, compute_loo=False, r_eff=diag.r_eff,
                resample_on_boundary=True, resample_on_failure=True,
                ratio_mode=mode,
            )
            ev_b = evaluate_posterior(cal.samples_psand, ds.theta_true, ds.X_test, ds.y_test, ds.spec)
            stats[key]["marg"].append(ev_b["cov95_marg"])
            stats[key]["joint"].append(ev_b["cov95_joint"])
            stats[key]["eta"].append(cal.eta_psand)
            stats[key]["width"].append(ev_b["width95"])

    summary: dict[str, Any] = {}
    for m in methods:
        summary[m] = {
            "marg_cov": float(np.mean(stats[m]["marg"])),
            "joint_cov": float(np.mean(stats[m]["joint"])),
            "joint_hits": int(np.sum(stats[m]["joint"])),
            "n_ds": n_ds,
            "mean_eta": float(np.mean(stats[m]["eta"])),
            "mean_ci_width": float(np.mean(stats[m]["width"])),
        }
        print(
            f"  {m:16s}: marg={summary[m]['marg_cov']:.3f}, joint={summary[m]['joint_cov']:.3f} "
            f"({summary[m]['joint_hits']}/{n_ds}), eta={summary[m]['mean_eta']:.3f}, width={summary[m]['mean_ci_width']:.2f}",
            flush=True,
        )

    # Exact paired McNemar tests on joint coverage: mbar_debiased vs plugin_mle and plugin_map
    for comp in ("plugin_mle", "plugin_map"):
        a = np.array(stats["mbar_debiased"]["joint"], dtype=int)
        b = np.array(stats[comp]["joint"], dtype=int)
        n10 = int(np.sum((a == 1) & (b == 0)))
        n01 = int(np.sum((a == 0) & (b == 1)))
        pval = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
        summary[f"mcnemar_mbar_vs_{comp}"] = {"mbar_only": n10, "comp_only": n01, "p_value": pval}
        print(f"  McNemar mbar_debiased vs {comp}: +{n10} / -{n01}, p={pval:.4f}", flush=True)

    return summary


def main() -> None:
    if "--only-exp-c" in sys.argv:
        res_c = run_exp_c_nongaussian()
        out_path = RESULTS_DIR / "tier2_exp_c.json"
        out_path.write_text(json.dumps(res_c, indent=2))
        print(f"Saved {out_path}", flush=True)
        return
    results = {
        "exp_a_wishart_bias": run_exp_a_wishart_bias(),
        "exp_b_sandwich_warp": run_exp_b_sandwich_warp(),
        "exp_c_nongaussian": run_exp_c_nongaussian(),
    }
    out_path = RESULTS_DIR / "tier2_experiments.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
