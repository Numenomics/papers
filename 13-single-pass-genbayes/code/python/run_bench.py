"""Master publication benchmark suite for Paper 13:
Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges.

Runs four comprehensive experiments with synchronized warm timings, method-specific MCMC budgets,
verified MBAR residuals (< 1e-11), strict interior [eta_1, eta_M] search, comparable
single-anchor path diagnostics, same-meat plug-in / exact conjugate comparators,
dependence-aware GPC & blocked CV on AR(1), exact LOO & direct-refit audits, and
leakage-free real-data split standardization.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import blackjax
import jax
import numpy as np
from scipy.stats import chi2

PY_DIR = Path(__file__).resolve().parent
PAPER_DIR = PY_DIR.parent.parent
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from mbar_bridge import (
    calibrate_path_from_bridge,
    exact_gaussian_loo_elpd,
    psis_smooth_detailed,
    safe_mahalanobis_sq,
    systematic_resample,
    theorem2_sup_weight_bound,
)
from models import (
    EXP1_REGIMES,
    POISSON_LIN_CAP,
    ModelSpec,
    build_epil_design,
    load_boston_raw,
    load_epil_dataset,
    load_epil_raw,
    make_anisotropic_dataset,
    make_confounder_bias_dataset,
    make_exp1_dataset,
    make_highdim_dataset,
    pointwise_loglik_np,
    predictive_log_score_np,
    standardize_design_from_train,
)
from samplers import (
    compute_cluster_cr1_wald,
    compute_coord_mean_mcse,
    fit_mle_np,
    run_brute_force_5fold_cv,
    run_exact_path_conjugate_gaussian,
    run_gaussian_exact_5fold_cv,
    run_gaussian_exact_gpc,
    run_lyddon_plugin,
    run_same_meat_exact_gaussian,
    run_same_meat_plugin_nuts,
    run_syring_martin_gpc,
    run_trace_ratio_plugin,
    sample_bridge_single_pass,
    sample_fixed_eta,
)


def _cpu_model() -> str:
    try:
        out = subprocess.check_output("lscpu | grep 'Model name' | head -n 1", shell=True, text=True)
        return out.split(":", 1)[-1].strip()
    except Exception:
        return platform.processor() or "unknown"


def evaluate_posterior(
    samples: np.ndarray,
    theta_target: np.ndarray,
    X_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    spec: ModelSpec | None = None,
) -> dict[str, float]:
    """Compute marginal 95% CI coverage, SPD-verified chi^2 moment-ellipsoid coverage, width, RMSE, and LPD.

    Joint ellipsoid coverage strictly verifies SPD covariance conditioning (lambda_min > 1e-12 * lambda_max)
    and non-negative Cholesky Mahalanobis distance (d2 >= 0.0). Singular or rank-deficient covariances
    are marked joint_valid=0 and cov95_joint=0.0.
    """
    d = theta_target.shape[0]
    lo = np.quantile(samples, 0.025, axis=0)
    hi = np.quantile(samples, 0.975, axis=0)
    cov_vec = (theta_target >= lo) & (theta_target <= hi)
    cov95_marg = float(np.mean(cov_vec))
    width95 = float(np.mean(hi - lo))

    mean = np.mean(samples, axis=0)
    cov = np.cov(samples, rowvar=False)
    diff = theta_target - mean
    maha2, joint_valid = safe_mahalanobis_sq(diff, cov, rcond=1e-12)
    cov95_joint = float(maha2 <= chi2.ppf(0.95, df=d)) if joint_valid else 0.0
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    pred_lpd = float("nan")
    if X_test is not None and y_test is not None and spec is not None:
        pred_lpd = predictive_log_score_np(samples, X_test, y_test, spec)

    return {
        "cov95_marg": cov95_marg,
        "cov95_joint": cov95_joint,
        "joint_valid": int(joint_valid),
        "width95": width95,
        "rmse": rmse,
        "pred_lpd": pred_lpd,
    }


def _compute_refit_audit_metrics(
    samples_mb: np.ndarray,
    draws_rf_flat: np.ndarray,
    draws_rf_3d: np.ndarray,
    mean_w_mb: np.ndarray | None = None,
    q025_w_mb: np.ndarray | None = None,
    q975_w_mb: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute averaged & coordinate-wise direct-refit errors plus chain-aware NUTS MCSEs.

    Uses the long-run variance of the original (untransformed) draws for the direct-refit mean MCSE
    (distinct from rank-normalized bulk ESS).
    """
    C = draws_rf_3d.shape[0]
    mu_rf = np.mean(draws_rf_flat, axis=0)
    mean_mcse_rf = compute_coord_mean_mcse(draws_rf_3d)

    w_rf_vec = np.quantile(draws_rf_flat, 0.975, axis=0) - np.quantile(draws_rf_flat, 0.025, axis=0)
    w_rf_chains = np.quantile(draws_rf_3d, 0.975, axis=1) - np.quantile(draws_rf_3d, 0.025, axis=1)  # (C, d)
    w_mcse_vec = np.std(w_rf_chains, axis=0, ddof=1) / np.sqrt(float(C)) if C > 1 else np.zeros_like(w_rf_vec)

    mu_mb = np.mean(samples_mb, axis=0)
    w_mb_vec = np.quantile(samples_mb, 0.975, axis=0) - np.quantile(samples_mb, 0.025, axis=0)
    w_rf_avg = float(np.mean(w_rf_vec))
    w_mb_avg = float(np.mean(w_mb_vec))

    coord_rel_err = np.abs(w_mb_vec - w_rf_vec) / np.maximum(w_rf_vec, 1e-12)
    coord_rel_mcse = w_mcse_vec / np.maximum(w_rf_vec, 1e-12)
    mean_diff = np.abs(mu_mb - mu_rf)

    out = {
        "mean_l2_vs_direct": float(np.linalg.norm(mu_mb - mu_rf)),
        "mean_max_coord_err": float(np.max(mean_diff)),
        "direct_mean_mcse_l2": float(np.linalg.norm(mean_mcse_rf)),
        "mean_max_z_mcse": float(np.max(mean_diff / np.maximum(mean_mcse_rf, 1e-12))),
        "width_rel_err_vs_direct": float(abs(w_mb_avg - w_rf_avg) / max(w_rf_avg, 1e-12)),
        "width_rel_err_coord_mean": float(np.mean(coord_rel_err)),
        "width_rel_err_coord_max": float(np.max(coord_rel_err)),
        "direct_width_rel_mcse_mean": float(np.mean(coord_rel_mcse)),
    }
    if mean_w_mb is not None and q025_w_mb is not None and q975_w_mb is not None:
        w_wt_vec = q975_w_mb - q025_w_mb
        w_wt_avg = float(np.mean(w_wt_vec))
        out["mean_l2_weighted_vs_direct"] = float(np.linalg.norm(mean_w_mb - mu_rf))
        out["width_rel_err_resampled_vs_weighted"] = float(abs(w_mb_avg - w_wt_avg) / max(w_wt_avg, 1e-12))
        out["width_rel_err_resampled_vs_weighted_coord_mean"] = float(
            np.mean(np.abs(w_mb_vec - w_wt_vec) / np.maximum(w_wt_vec, 1e-12))
        )
    return out


def _single_anchor_path_eval(
    draws_sb: np.ndarray,
    tot_ll_sb: np.ndarray,
    eta_grid: np.ndarray,
    eta_target: float,
    seed: int,
    n_out: int = 2000,
    r_eff: float = 1.0,
) -> tuple[np.ndarray, float, float, float, float, float]:
    """Evaluate Single-Anchor IS on the EXACT SAME interior grid as MBAR + at eta_target."""
    t0 = time.perf_counter()
    k_grid = np.empty(len(eta_grid), dtype=np.float64)
    ess_grid = np.empty(len(eta_grid), dtype=np.float64)
    for g_i, eta_v in enumerate(eta_grid):
        res_g = psis_smooth_detailed((float(eta_v) - 1.0) * tot_ll_sb, r_eff=r_eff)
        k_grid[g_i] = res_g.k_hat
        ess_grid[g_i] = res_g.ess

    res_t = psis_smooth_detailed((float(eta_target) - 1.0) * tot_ll_sb, r_eff=r_eff)
    draws_sa = systematic_resample(draws_sb, np.exp(res_t.log_weights), n_out=n_out, rng=np.random.default_rng(seed))
    cal_ms = (time.perf_counter() - t0) * 1e3
    return (
        draws_sa,
        float(res_t.k_hat),
        float(np.max(k_grid)),
        float(res_t.ess),
        float(np.min(ess_grid)),
        cal_ms,
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment_1(
    n_datasets: int = 60, dim: int = 8
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Experiment 1: 5-Regime x 60-Dataset Frequentist Calibration Study (300 datasets, d=8)."""
    print(f"\n=== Experiment 1: 5 Regimes x {n_datasets} Datasets (d={dim}) ===", flush=True)
    etas_ref = tuple(float(x) for x in np.geomspace(0.04, 1.25, 3))
    eta_grid_path = np.geomspace(0.04, 1.25, 50)

    # Warmup XLA compilations on dummy d=8 Gaussian dataset (all NUTS shapes)
    ds_warm = make_exp1_dataset("R0_wellspec", 9999, dim=dim)
    t_w = time.perf_counter()
    sample_fixed_eta(ds_warm.X_train, ds_warm.y_train, ds_warm.spec, eta=1.0)
    sample_bridge_single_pass(ds_warm.X_train, ds_warm.y_train, ds_warm.spec, etas_ref=etas_ref)
    run_syring_martin_gpc(ds_warm.X_train, ds_warm.y_train, ds_warm.spec, n_boot=16, n_iters=5)
    run_brute_force_5fold_cv(ds_warm.X_train, ds_warm.y_train, ds_warm.spec)
    print(f"Exp 1 XLA warmup complete in {time.perf_counter() - t_w:.1f}s", flush=True)

    rows: list[dict] = []
    profile_rows: list[dict] = []
    loo_audit_rows: list[dict] = []
    refit_audit_rows: list[dict] = []

    for regime in EXP1_REGIMES:
        t_reg = time.perf_counter()
        is_ar1 = (regime == "R3_correlated_ar1")
        for idx in range(n_datasets):
            ds = make_exp1_dataset(regime, idx, n_train=150, n_test=200, dim=dim)
            seed_base = 1000 * EXP1_REGIMES.index(regime) + idx

            # 1. Standard Bayes (eta = 1)
            draws_sb, wall_sb, diag_sb = sample_fixed_eta(
                ds.X_train, ds.y_train, ds.spec, eta=1.0, seed=seed_base + 1
            )
            m_sb = evaluate_posterior(draws_sb, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "StandardBayes",
                **m_sb, "eta_hat": 1.0, "root_eq_residual": float("nan"),
                "calib_status": "fixed_eta", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_sb.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sb.rhat_max, "min_chain_ess": diag_sb.min_chain_ess,
                "n_divergences": diag_sb.n_divergences,
                "wall_ms": wall_sb * 1e3, "mcmc_ms": wall_sb * 1e3, "calib_ms": 0.0,
            })

            # 2a. Exact Conjugate Gaussian Path-Sandwich (zero MC error along path — Minor 5!)
            draws_ep_c, eta_ep_c, wall_ep_c, st_ep_c, rres_ep_c = run_exact_path_conjugate_gaussian(
                ds.X_train, ds.y_train, ds.spec, eta_grid=eta_grid_path, n_out=2000,
                seed=seed_base + 10, eta_bounds=(0.04, 1.25),
            )
            m_ep_c = evaluate_posterior(draws_ep_c, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "ExactPath_Conjugate",
                **m_ep_c, "eta_hat": eta_ep_c, "root_eq_residual": rres_ep_c,
                "calib_status": st_ep_c, "pass_flag": int(st_ep_c == "calibrated_interior"),
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": 2000.0, "min_ess_path": float("nan"),
                "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "lower" if st_ep_c == "boundary_low" else ("upper" if st_ep_c == "boundary_high" else "none"),
                "rhat_max": 1.0, "min_chain_ess": 2000.0, "n_divergences": 0,
                "wall_ms": wall_ep_c * 1e3, "mcmc_ms": 0.0, "calib_ms": wall_ep_c * 1e3,
            })

            # 2b. Same-Meat Exact Conjugate Gaussian (closed form, zero MCMC — Astra M8 comparator!)
            draws_sm_ex, eta_sm_ex, wall_sm_ex = run_same_meat_exact_gaussian(
                ds.X_train, ds.y_train, ds.spec, n_out=2000, seed=seed_base + 11,
                eta_bounds=(0.04, 1.25),
            )
            m_sm_ex = evaluate_posterior(draws_sm_ex, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "SameMeat_Exact",
                **m_sm_ex, "eta_hat": eta_sm_ex, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": 2000.0, "min_ess_path": float("nan"),
                "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": 1.0, "min_chain_ess": 2000.0, "n_divergences": 0,
                "wall_ms": wall_sm_ex * 1e3, "mcmc_ms": 0.0, "calib_ms": wall_sm_ex * 1e3,
            })

            # 3. Same-Meat Plug-In + 1 NUTS Refit (apples-to-apples MCMC comparator)
            draws_sm_n, eta_sm_n, mcmc_sm_n, cal_sm_n, diag_sm_n = run_same_meat_plugin_nuts(
                ds.X_train, ds.y_train, ds.spec, eta_bounds=(0.04, 1.25), seed=seed_base + 12
            )
            m_sm_n = evaluate_posterior(draws_sm_n, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "SameMeat_PlugIn_NUTS",
                **m_sm_n, "eta_hat": eta_sm_n, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_sm_n.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sm_n.rhat_max, "min_chain_ess": diag_sm_n.min_chain_ess,
                "n_divergences": diag_sm_n.n_divergences,
                "wall_ms": (mcmc_sm_n + cal_sm_n) * 1e3,
                "mcmc_ms": mcmc_sm_n * 1e3, "calib_ms": cal_sm_n * 1e3,
            })

            # 4. MBAR Path-Sandwich Bridge (single pass) + MBAR PSIS-LOO on same bridge draws
            draws_br, etas_arr, wall_br, diag_br = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base + 2
            )
            t_ll = time.perf_counter()
            ll_br = np.stack(
                [pointwise_loglik_np(draws_br[k], ds.X_train, ds.y_train, ds.spec) for k in range(len(etas_ref))],
                axis=0,
            )
            ll_ms = (time.perf_counter() - t_ll) * 1e3
            compute_loo_now = (idx < 20)
            cal = calibrate_path_from_bridge(
                draws_br, etas_arr, ll_br, ds.X_train, ds.y_train, ds.spec,
                eta_grid=eta_grid_path, n_out=2000, seed=seed_base + 3,
                compute_loo=compute_loo_now, loo_stride=5, r_eff=diag_br.r_eff,
                ratio_mode="raw", resample_on_failure=True,
            )
            assert cal.samples_psand is not None
            m_psand = evaluate_posterior(cal.samples_psand, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "MBAR_PathSandwich",
                **m_psand, "eta_hat": cal.eta_psand, "root_eq_residual": cal.root_eq_residual,
                "calib_status": cal.status, "pass_flag": int(cal.pass_flag),
                "k_hat": cal.k_hat_at_psand,
                "max_k_path": cal.max_k_over_path, "loo_max_k": float("nan"),
                "ess": cal.ess_at_psand, "min_ess_path": cal.min_ess_over_path,
                "psis_passed": int(cal.psis_passed_psand), "path_passed": int(cal.path_passed),
                "mbar_converged": int(cal.mbar_converged),
                "mbar_residual": cal.mbar_residual, "mbar_spectral_gap": cal.mbar_spectral_gap,
                "n_crossings": cal.n_crossings, "boundary_hit": cal.boundary_hit,
                "rhat_max": diag_br.rhat_max, "min_chain_ess": diag_br.min_chain_ess,
                "n_divergences": diag_br.n_divergences,
                "wall_ms": wall_br * 1e3 + ll_ms + cal.calib_psand_ms,
                "mcmc_ms": wall_br * 1e3, "calib_ms": ll_ms + cal.calib_psand_ms,
            })

            if compute_loo_now:
                assert cal.samples_loo is not None
                m_loo = evaluate_posterior(cal.samples_loo, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
                # Standalone LOO total cost includes bridge + ll + shared MBAR + LOO scoring
                loo_pass = int(cal.mbar_converged and np.isfinite(cal.loo_max_k_at_loo) and cal.loo_max_k_at_loo < 0.7)
                rows.append({
                    "regime": regime, "dataset_idx": idx, "method": "MBAR_PSIS_LOO",
                    **m_loo, "eta_hat": cal.eta_loo, "root_eq_residual": float("nan"),
                    "calib_status": "loo_selected", "pass_flag": loo_pass,
                    "k_hat": cal.k_hat_at_loo,
                    "max_k_path": cal.max_k_over_path, "loo_max_k": cal.loo_max_k_at_loo,
                    "ess": cal.ess_at_loo, "min_ess_path": cal.min_ess_over_path,
                    "psis_passed": loo_pass,
                    "path_passed": int(cal.path_passed),
                    "mbar_converged": int(cal.mbar_converged),
                    "mbar_residual": cal.mbar_residual, "mbar_spectral_gap": cal.mbar_spectral_gap,
                    "n_crossings": 0, "boundary_hit": "none",
                    "rhat_max": diag_br.rhat_max, "min_chain_ess": diag_br.min_chain_ess,
                    "n_divergences": diag_br.n_divergences,
                    "wall_ms": wall_br * 1e3 + ll_ms + cal.calib_psand_ms + cal.calib_loo_ms,
                    "mcmc_ms": wall_br * 1e3, "calib_ms": ll_ms + cal.calib_psand_ms + cal.calib_loo_ms,
                })

                # Exact conjugate Gaussian LOO cross-check on exact same 10-point candidate grid (M11 & Major 6)
                loo_indices = list(range(0, len(eta_grid_path), 5))
                exact_elpds = np.array([
                    exact_gaussian_loo_elpd(ds.X_train, ds.y_train, ds.spec, float(eta_grid_path[g]))
                    for g in loo_indices
                ])
                psis_elpds = cal.elpd_loo_grid[loo_indices]
                loo_k_cand = cal.loo_max_k_grid[loo_indices]
                sel_pos = int(np.argmax(psis_elpds))
                best_ex_idx = loo_indices[int(np.argmax(exact_elpds))]
                eta_loo_exact = float(eta_grid_path[best_ex_idx])
                elpd_psis_sel = float(psis_elpds[sel_pos])
                elpd_exact_sel = float(exact_elpds[sel_pos])
                n_rel_cand = int(np.sum(np.isfinite(loo_k_cand) & (loo_k_cand < 0.7)))
                loo_audit_rows.append({
                    "regime": regime,
                    "dataset_idx": idx,
                    "eta_loo_psis": cal.eta_loo,
                    "eta_loo_exact": eta_loo_exact,
                    "eta_agree": int(abs(cal.eta_loo - eta_loo_exact) < 1e-12),
                    "elpd_psis_at_sel": elpd_psis_sel,
                    "elpd_exact_at_sel": elpd_exact_sel,
                    "sel_elpd_abs_diff": float(abs(elpd_psis_sel - elpd_exact_sel)),
                    "sel_elpd_signed_diff": float(elpd_psis_sel - elpd_exact_sel),
                    "max_elpd_abs_diff": float(np.max(np.abs(psis_elpds - exact_elpds))),
                    "k_hat_full_at_loo": cal.k_hat_at_loo,
                    "loo_max_k_per_obs": cal.loo_max_k_at_loo,
                    "grid_max_loo_k": float(np.nanmax(loo_k_cand)),
                    "n_reliable_candidates": n_rel_cand,
                    "n_candidates": len(loo_indices),
                    "all_candidates_reliable": int(n_rel_cand == len(loo_indices)),
                })

                # Warm closed-form Gaussian GPC & 5-fold CV timings (M10)
                _, eta_gpc_ex, w_gpc_ex = run_gaussian_exact_gpc(
                    ds.X_train, ds.y_train, ds.spec,
                    block_length=6 if is_ar1 else None, seed=seed_base + 50,
                )
                _, eta_cv_ex, w_cv_ex = run_gaussian_exact_5fold_cv(
                    ds.X_train, ds.y_train, ds.spec,
                    blocked_folds=is_ar1, seed=seed_base + 51,
                )
                rows.append({
                    "regime": regime, "dataset_idx": idx, "method": "Exact_Gaussian_GPC",
                    "cov95_marg": float("nan"), "cov95_joint": float("nan"), "joint_valid": 1,
                    "width95": float("nan"), "rmse": float("nan"), "pred_lpd": float("nan"),
                    "eta_hat": eta_gpc_ex, "root_eq_residual": float("nan"),
                    "calib_status": "exact_gpc", "pass_flag": 1,
                    "k_hat": float("nan"), "max_k_path": float("nan"),
                    "loo_max_k": float("nan"), "ess": 2000.0, "min_ess_path": float("nan"),
                    "psis_passed": 1, "path_passed": 1,
                    "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                    "n_crossings": 0, "boundary_hit": "none",
                    "rhat_max": 1.0, "min_chain_ess": 2000.0, "n_divergences": 0,
                    "wall_ms": w_gpc_ex * 1e3, "mcmc_ms": 0.0, "calib_ms": w_gpc_ex * 1e3,
                })
                rows.append({
                    "regime": regime, "dataset_idx": idx, "method": "Exact_Gaussian_5FoldCV",
                    "cov95_marg": float("nan"), "cov95_joint": float("nan"), "joint_valid": 1,
                    "width95": float("nan"), "rmse": float("nan"), "pred_lpd": float("nan"),
                    "eta_hat": eta_cv_ex, "root_eq_residual": float("nan"),
                    "calib_status": "exact_cv", "pass_flag": 1,
                    "k_hat": float("nan"), "max_k_path": float("nan"),
                    "loo_max_k": float("nan"), "ess": 2000.0, "min_ess_path": float("nan"),
                    "psis_passed": 1, "path_passed": 1,
                    "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                    "n_crossings": 0, "boundary_hit": "none",
                    "rhat_max": 1.0, "min_chain_ess": 2000.0, "n_divergences": 0,
                    "wall_ms": w_cv_ex * 1e3, "mcmc_ms": 0.0, "calib_ms": w_cv_ex * 1e3,
                })

            # Direct NUTS refit audit at cal.eta_psand (first 10 datasets/regime — Minor 5 chain-aware MCSEs!)
            if idx < 10:
                draws_refit, draws_rf_3d, _, diag_rf = sample_fixed_eta(
                    ds.X_train, ds.y_train, ds.spec, eta=cal.eta_psand, seed=seed_base + 60,
                    return_chains=True,
                )
                rf_metrics = _compute_refit_audit_metrics(
                    cal.samples_psand, draws_refit, draws_rf_3d,
                    mean_w_mb=cal.mean_weighted_psand,
                    q025_w_mb=cal.q025_weighted_psand,
                    q975_w_mb=cal.q975_weighted_psand,
                )
                refit_audit_rows.append({
                    "regime": regime, "dataset_idx": idx, "eta_psand": cal.eta_psand,
                    "rhat_max": diag_rf.rhat_max, "min_chain_ess": diag_rf.min_chain_ess,
                    "n_divergences": diag_rf.n_divergences,
                    **rf_metrics,
                })

            # 5. Single-Anchor IS Ablation (comparable full 50-point interior grid + at cal.eta_psand)
            t_ll_sb = time.perf_counter()
            ll_sb = pointwise_loglik_np(draws_sb, ds.X_train, ds.y_train, ds.spec)
            tot_ll_sb = np.sum(ll_sb, axis=1)
            ll_sb_ms = (time.perf_counter() - t_ll_sb) * 1e3
            draws_sa, k_sa, max_k_sa, ess_sa, min_ess_sa, sa_cal_ms = _single_anchor_path_eval(
                draws_sb, tot_ll_sb, eta_grid_path, cal.eta_psand,
                seed=seed_base + 4, n_out=2000, r_eff=diag_sb.r_eff,
            )
            m_sa = evaluate_posterior(draws_sa, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            sa_pass = int(np.isfinite(k_sa) and k_sa < 0.7)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "SingleAnchor_IS",
                **m_sa, "eta_hat": cal.eta_psand, "root_eq_residual": float("nan"),
                "calib_status": "supplied_eta_ok" if sa_pass else "psis_failed", "pass_flag": sa_pass,
                "k_hat": k_sa, "max_k_path": max_k_sa,
                "loo_max_k": float("nan"), "ess": ess_sa, "min_ess_path": min_ess_sa,
                "psis_passed": sa_pass,
                "path_passed": int(np.isfinite(max_k_sa) and max_k_sa < 0.7),
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sb.rhat_max, "min_chain_ess": diag_sb.min_chain_ess,
                "n_divergences": diag_sb.n_divergences,
                "wall_ms": wall_sb * 1e3 + ll_sb_ms + sa_cal_ms,
                "mcmc_ms": wall_sb * 1e3, "calib_ms": ll_sb_ms + sa_cal_ms,
            })

            # Save continuous interior path profile on dataset 0 of each regime for Figure 1
            if idx == 0:
                for g_i, eta_v in enumerate(eta_grid_path):
                    res_n_g = psis_smooth_detailed((float(eta_v) - 1.0) * tot_ll_sb, r_eff=diag_sb.r_eff)
                    profile_rows.append({
                        "regime": regime,
                        "eta": float(eta_v),
                        "ratio_psand": float(cal.ratio_grid[g_i]),
                        "k_hat_mbar": float(cal.k_hat_grid[g_i]),
                        "k_hat_naive": float(res_n_g.k_hat),
                        "ess_mbar": float(cal.ess_grid[g_i]),
                        "ess_naive": float(res_n_g.ess),
                        "elpd_loo": float(cal.elpd_loo_grid[g_i]) if np.isfinite(cal.elpd_loo_grid[g_i]) else "",
                        "eta_psand": float(cal.eta_psand),
                    })

            # 6. Trace-Ratio Plug-In (honestly relabelled sqrt(tr(H)/tr(J)) at MLE)
            draws_tr, eta_tr, mcmc_tr, cal_tr, diag_tr = run_trace_ratio_plugin(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 5
            )
            m_tr = evaluate_posterior(draws_tr, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "TraceRatio_PlugIn",
                **m_tr, "eta_hat": eta_tr, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_tr.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_tr.rhat_max, "min_chain_ess": diag_tr.min_chain_ess,
                "n_divergences": diag_tr.n_divergences,
                "wall_ms": (mcmc_tr + cal_tr) * 1e3,
                "mcmc_ms": mcmc_tr * 1e3, "calib_ms": cal_tr * 1e3,
            })

            # 7. Lyddon, Holmes & Walker (2019) Plug-In Godambe Trace Ratio
            draws_lhw, eta_lhw, mcmc_lhw, cal_lhw, diag_lhw = run_lyddon_plugin(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 6
            )
            m_lhw = evaluate_posterior(draws_lhw, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "Lyddon_PlugIn",
                **m_lhw, "eta_hat": eta_lhw, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_lhw.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_lhw.rhat_max, "min_chain_ess": diag_lhw.min_chain_ess,
                "n_divergences": diag_lhw.n_divergences,
                "wall_ms": (mcmc_lhw + cal_lhw) * 1e3,
                "mcmc_ms": mcmc_lhw * 1e3, "calib_ms": cal_lhw * 1e3,
            })

            # 8. Syring & Martin (2019) GPC (moving-block bootstrap on R3 AR(1) for fairness!)
            draws_gpc, eta_gpc, mcmc_gpc, cal_gpc, diag_gpc = run_syring_martin_gpc(
                ds.X_train, ds.y_train, ds.spec, n_boot=16, n_iters=5,
                block_length=6 if is_ar1 else None, seed=seed_base + 7,
            )
            m_gpc = evaluate_posterior(draws_gpc, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "SyringMartin_GPC",
                **m_gpc, "eta_hat": eta_gpc, "root_eq_residual": float("nan"),
                "calib_status": "gpc", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_gpc.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_gpc.rhat_max, "min_chain_ess": diag_gpc.min_chain_ess,
                "n_divergences": diag_gpc.n_divergences,
                "wall_ms": (mcmc_gpc + cal_gpc) * 1e3,
                "mcmc_ms": mcmc_gpc * 1e3, "calib_ms": cal_gpc * 1e3,
            })

            # 9. Brute-Force 5-Fold Nested-CV MCMC (contiguous blocked folds on R3 AR(1)!)
            draws_cv, eta_cv, _, mcmc_cv, cal_cv, diag_cv = run_brute_force_5fold_cv(
                ds.X_train, ds.y_train, ds.spec, blocked_folds=is_ar1, seed=seed_base + 8
            )
            m_cv = evaluate_posterior(draws_cv, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "regime": regime, "dataset_idx": idx, "method": "BruteForce_5Fold_CV",
                **m_cv, "eta_hat": eta_cv, "root_eq_residual": float("nan"),
                "calib_status": "cv", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "loo_max_k": float("nan"), "ess": diag_cv.median_chain_ess,
                "min_ess_path": float("nan"), "psis_passed": 1, "path_passed": 1,
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_cv.rhat_max, "min_chain_ess": diag_cv.min_chain_ess,
                "n_divergences": diag_cv.n_divergences,
                "wall_ms": (mcmc_cv + cal_cv) * 1e3,
                "mcmc_ms": mcmc_cv * 1e3, "calib_ms": cal_cv * 1e3,
            })

        sub_ps = [r for r in rows if r["regime"] == regime and r["method"] == "MBAR_PathSandwich"]
        sub_sm = [r for r in rows if r["regime"] == regime and r["method"] == "SameMeat_Exact"]
        print(
            f"  {regime:22s} ({time.perf_counter()-t_reg:.1f}s) | "
            f"SameMeat cov={np.mean([r['cov95_marg'] for r in sub_sm]):.3f} (joint {np.mean([r['cov95_joint'] for r in sub_sm]):.3f}) | "
            f"MBAR cov={np.mean([r['cov95_marg'] for r in sub_ps]):.3f} (joint {np.mean([r['cov95_joint'] for r in sub_ps]):.3f}), "
            f"eta={np.mean([r['eta_hat'] for r in sub_ps]):.3f}, res_max={np.max([r['mbar_residual'] for r in sub_ps]):.1e}, "
            f"fail={100*(1-np.mean([r['psis_passed'] for r in sub_ps])):.1f}%",
            flush=True,
        )

    write_csv(RESULTS_DIR / "exp1_calibration.csv", rows)
    write_csv(RESULTS_DIR / "exp1_path_profiles.csv", profile_rows)
    write_csv(RESULTS_DIR / "exp1_loo_audit.csv", loo_audit_rows)
    write_csv(RESULTS_DIR / "exp1_direct_refit_audit.csv", refit_audit_rows)
    return rows, profile_rows, loo_audit_rows, refit_audit_rows


def run_experiment_2() -> tuple[list[dict], list[dict], dict[str, float]]:
    """Experiment 2: High-Dimensional GLM Scaling (Poisson d in {5, 15, 30, 50} + Binomial d=20)."""
    print("\n=== Experiment 2: High-Dimensional GLM Scaling (Theorem 2 Validation) ===", flush=True)
    configs = [
        ("poisson", 5, 20, 20),
        ("poisson", 15, 20, 20),
        ("poisson", 30, 20, 15),
        ("poisson", 50, 20, 10),
        ("binomial", 20, 20, 15),
    ]
    eta_grid = np.geomspace(0.04, 1.25, 50)
    anchors_m3 = tuple(float(x) for x in np.geomspace(0.04, 1.25, 3))
    anchors_m5 = tuple(float(x) for x in np.geomspace(0.04, 1.25, 5))
    anchors_m6 = tuple(float(x) for x in np.geomspace(0.04, 1.25, 6))

    rows: list[dict] = []
    refit_rows: list[dict] = []
    global_max_abs_linpred = 0.0
    direct_refit_max_abs_linpred = 0.0
    inner_cv_max_abs_linpred = 0.0

    for family, dim, n_ds, n_cv_ds in configs:
        t_cfg = time.perf_counter()
        ds_w = make_highdim_dataset(family, dim, 9999)
        sample_fixed_eta(ds_w.X_train, ds_w.y_train, ds_w.spec, eta=1.0)
        sample_bridge_single_pass(ds_w.X_train, ds_w.y_train, ds_w.spec, etas_ref=anchors_m3)
        sample_bridge_single_pass(ds_w.X_train, ds_w.y_train, ds_w.spec, etas_ref=anchors_m5)
        if dim == 50:
            sample_bridge_single_pass(ds_w.X_train, ds_w.y_train, ds_w.spec, etas_ref=anchors_m6)
        run_brute_force_5fold_cv(ds_w.X_train, ds_w.y_train, ds_w.spec)

        bound_m3 = theorem2_sup_weight_bound(dim, np.array(anchors_m3))
        bound_m5 = theorem2_sup_weight_bound(dim, np.array(anchors_m5))
        bound_m6 = theorem2_sup_weight_bound(dim, np.array(anchors_m6))

        for idx in range(n_ds):
            ds = make_highdim_dataset(family, dim, idx)
            seed_base = 50000 + dim * 100 + idx
            if family == "poisson":
                global_max_abs_linpred = max(
                    global_max_abs_linpred,
                    float(np.max(np.abs(ds.X_train @ ds.theta_true))),
                    float(np.max(np.abs(ds.X_test @ ds.theta_true))),
                )

            def _track_linpred(samples_arr: np.ndarray) -> None:
                nonlocal global_max_abs_linpred
                if family == "poisson":
                    s2d = samples_arr.reshape(-1, dim)
                    global_max_abs_linpred = max(
                        global_max_abs_linpred,
                        float(np.max(np.abs(s2d @ ds.X_train.T))),
                        float(np.max(np.abs(s2d @ ds.X_test.T))),
                    )

            # 1. Standard Bayes
            draws_sb, wall_sb, diag_sb = sample_fixed_eta(
                ds.X_train, ds.y_train, ds.spec, eta=1.0, seed=seed_base + 1
            )
            _track_linpred(draws_sb)
            m_sb = evaluate_posterior(draws_sb, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "StandardBayes",
                "n_anchors": 1, **m_sb, "eta_hat": 1.0, "root_eq_residual": float("nan"),
                "calib_status": "fixed_eta", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "ess": diag_sb.median_chain_ess, "min_ess_path": float("nan"),
                "psis_passed": 1, "path_passed": 1, "theorem2_bound": float("nan"),
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sb.rhat_max, "min_chain_ess": diag_sb.min_chain_ess,
                "n_divergences": diag_sb.n_divergences,
                "wall_ms": wall_sb * 1e3, "mcmc_ms": wall_sb * 1e3, "calib_ms": 0.0,
            })

            # 2. Same-Meat Plug-In + 1 NUTS Refit (Astra M8 non-conjugate comparator)
            draws_sm, eta_sm, mcmc_sm, cal_sm, diag_sm = run_same_meat_plugin_nuts(
                ds.X_train, ds.y_train, ds.spec, eta_bounds=(0.04, 1.25), seed=seed_base + 11
            )
            _track_linpred(draws_sm)
            m_sm = evaluate_posterior(draws_sm, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "SameMeat_PlugIn",
                "n_anchors": 1, **m_sm, "eta_hat": eta_sm, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "ess": diag_sm.median_chain_ess, "min_ess_path": float("nan"),
                "psis_passed": 1, "path_passed": 1, "theorem2_bound": float("nan"),
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sm.rhat_max, "min_chain_ess": diag_sm.min_chain_ess,
                "n_divergences": diag_sm.n_divergences,
                "wall_ms": (mcmc_sm + cal_sm) * 1e3, "mcmc_ms": mcmc_sm * 1e3, "calib_ms": cal_sm * 1e3,
            })

            # 3. MBAR M=3 Bridge
            draws_m3, etas_m3, wall_m3, diag_m3 = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=anchors_m3, seed=seed_base + 2
            )
            _track_linpred(draws_m3)
            t_ll3 = time.perf_counter()
            ll_m3 = np.stack(
                [pointwise_loglik_np(draws_m3[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
                axis=0,
            )
            ll3_ms = (time.perf_counter() - t_ll3) * 1e3
            cal3 = calibrate_path_from_bridge(
                draws_m3, etas_m3, ll_m3, ds.X_train, ds.y_train, ds.spec,
                eta_grid=eta_grid, n_out=2000, seed=seed_base + 3, compute_loo=False,
                r_eff=diag_m3.r_eff, ratio_mode="raw", resample_on_failure=True,
            )
            assert cal3.samples_psand is not None
            m_m3 = evaluate_posterior(cal3.samples_psand, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "MBAR_M3",
                "n_anchors": 3, **m_m3, "eta_hat": cal3.eta_psand, "root_eq_residual": cal3.root_eq_residual,
                "calib_status": cal3.status, "pass_flag": int(cal3.pass_flag),
                "k_hat": cal3.k_hat_at_psand,
                "max_k_path": cal3.max_k_over_path, "ess": cal3.ess_at_psand,
                "min_ess_path": cal3.min_ess_over_path,
                "psis_passed": int(cal3.psis_passed_psand), "path_passed": int(cal3.path_passed),
                "theorem2_bound": bound_m3, "mbar_converged": int(cal3.mbar_converged),
                "mbar_residual": cal3.mbar_residual,
                "mbar_spectral_gap": cal3.mbar_spectral_gap,
                "n_crossings": cal3.n_crossings, "boundary_hit": cal3.boundary_hit,
                "rhat_max": diag_m3.rhat_max, "min_chain_ess": diag_m3.min_chain_ess,
                "n_divergences": diag_m3.n_divergences,
                "wall_ms": wall_m3 * 1e3 + ll3_ms + cal3.calib_psand_ms,
                "mcmc_ms": wall_m3 * 1e3, "calib_ms": ll3_ms + cal3.calib_psand_ms,
            })

            # 4. MBAR M=5 Bridge
            draws_m5, etas_m5, wall_m5, diag_m5 = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=anchors_m5, seed=seed_base + 4
            )
            _track_linpred(draws_m5)
            t_ll5 = time.perf_counter()
            ll_m5 = np.stack(
                [pointwise_loglik_np(draws_m5[k], ds.X_train, ds.y_train, ds.spec) for k in range(5)],
                axis=0,
            )
            ll5_ms = (time.perf_counter() - t_ll5) * 1e3
            cal5 = calibrate_path_from_bridge(
                draws_m5, etas_m5, ll_m5, ds.X_train, ds.y_train, ds.spec,
                eta_grid=eta_grid, n_out=2000, seed=seed_base + 5, compute_loo=False,
                r_eff=diag_m5.r_eff, ratio_mode="raw", resample_on_failure=True,
            )
            assert cal5.samples_psand is not None
            m_m5 = evaluate_posterior(cal5.samples_psand, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "MBAR_M5",
                "n_anchors": 5, **m_m5, "eta_hat": cal5.eta_psand, "root_eq_residual": cal5.root_eq_residual,
                "calib_status": cal5.status, "pass_flag": int(cal5.pass_flag),
                "k_hat": cal5.k_hat_at_psand,
                "max_k_path": cal5.max_k_over_path, "ess": cal5.ess_at_psand,
                "min_ess_path": cal5.min_ess_over_path,
                "psis_passed": int(cal5.psis_passed_psand), "path_passed": int(cal5.path_passed),
                "theorem2_bound": bound_m5, "mbar_converged": int(cal5.mbar_converged),
                "mbar_residual": cal5.mbar_residual,
                "mbar_spectral_gap": cal5.mbar_spectral_gap,
                "n_crossings": cal5.n_crossings, "boundary_hit": cal5.boundary_hit,
                "rhat_max": diag_m5.rhat_max, "min_chain_ess": diag_m5.min_chain_ess,
                "n_divergences": diag_m5.n_divergences,
                "wall_ms": wall_m5 * 1e3 + ll5_ms + cal5.calib_psand_ms,
                "mcmc_ms": wall_m5 * 1e3, "calib_ms": ll5_ms + cal5.calib_psand_ms,
            })

            cal_ref = cal5
            cal6 = None
            # 5. MBAR M=6 Bridge at d=50 (Exact Theorem 2 anchor schedule for C_0=1.6!)
            if dim == 50:
                draws_m6, etas_m6, wall_m6, diag_m6 = sample_bridge_single_pass(
                    ds.X_train, ds.y_train, ds.spec, etas_ref=anchors_m6, seed=seed_base + 14
                )
                _track_linpred(draws_m6)
                t_ll6 = time.perf_counter()
                ll_m6 = np.stack(
                    [pointwise_loglik_np(draws_m6[k], ds.X_train, ds.y_train, ds.spec) for k in range(6)],
                    axis=0,
                )
                ll6_ms = (time.perf_counter() - t_ll6) * 1e3
                cal6 = calibrate_path_from_bridge(
                    draws_m6, etas_m6, ll_m6, ds.X_train, ds.y_train, ds.spec,
                    eta_grid=eta_grid, n_out=2000, seed=seed_base + 15, compute_loo=False,
                    r_eff=diag_m6.r_eff, ratio_mode="raw", resample_on_failure=True,
                )
                assert cal6.samples_psand is not None
                m_m6 = evaluate_posterior(cal6.samples_psand, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
                rows.append({
                    "family": family, "dim": dim, "dataset_idx": idx, "method": "MBAR_M6",
                    "n_anchors": 6, **m_m6, "eta_hat": cal6.eta_psand, "root_eq_residual": cal6.root_eq_residual,
                    "calib_status": cal6.status, "pass_flag": int(cal6.pass_flag),
                    "k_hat": cal6.k_hat_at_psand,
                    "max_k_path": cal6.max_k_over_path, "ess": cal6.ess_at_psand,
                    "min_ess_path": cal6.min_ess_over_path,
                    "psis_passed": int(cal6.psis_passed_psand), "path_passed": int(cal6.path_passed),
                    "theorem2_bound": bound_m6, "mbar_converged": int(cal6.mbar_converged),
                    "mbar_residual": cal6.mbar_residual,
                    "mbar_spectral_gap": cal6.mbar_spectral_gap,
                    "n_crossings": cal6.n_crossings, "boundary_hit": cal6.boundary_hit,
                    "rhat_max": diag_m6.rhat_max, "min_chain_ess": diag_m6.min_chain_ess,
                    "n_divergences": diag_m6.n_divergences,
                    "wall_ms": wall_m6 * 1e3 + ll6_ms + cal6.calib_psand_ms,
                    "mcmc_ms": wall_m6 * 1e3, "calib_ms": ll6_ms + cal6.calib_psand_ms,
                })
                cal_ref = cal6

            # Direct NUTS refit audit (first 5 datasets/task; BOTH M5 and M6 at d=50 — Major 5 & Minor 5!)
            if idx < 5:
                audit_targets = [("MBAR_M5", cal5, seed_base + 70)]
                if cal6 is not None:
                    audit_targets.append(("MBAR_M6", cal6, seed_base + 75))
                for m_tag, cal_obj, rf_seed in audit_targets:
                    assert cal_obj.samples_psand is not None
                    draws_rf, draws_rf_3d, _, diag_rf = sample_fixed_eta(
                        ds.X_train, ds.y_train, ds.spec, eta=cal_obj.eta_psand, seed=rf_seed,
                        return_chains=True,
                    )
                    if family == "poisson":
                        direct_refit_max_abs_linpred = max(
                            direct_refit_max_abs_linpred,
                            float(np.max(np.abs(draws_rf @ ds.X_train.T))),
                            float(np.max(np.abs(draws_rf @ ds.X_test.T))),
                        )
                    rf_m = _compute_refit_audit_metrics(
                        cal_obj.samples_psand, draws_rf, draws_rf_3d,
                        mean_w_mb=cal_obj.mean_weighted_psand,
                        q025_w_mb=cal_obj.q025_weighted_psand,
                        q975_w_mb=cal_obj.q975_weighted_psand,
                    )
                    refit_rows.append({
                        "family": family, "dim": dim, "method": m_tag, "dataset_idx": idx,
                        "eta_psand": cal_obj.eta_psand,
                        "rhat_max": diag_rf.rhat_max, "min_chain_ess": diag_rf.min_chain_ess,
                        "n_divergences": diag_rf.n_divergences,
                        **rf_m,
                    })

            # 6. Single-Anchor M=1 Ablation (evaluated on EXACT SAME 50-point interior grid!)
            t_ll_sb = time.perf_counter()
            tot_ll_sb = np.sum(pointwise_loglik_np(draws_sb, ds.X_train, ds.y_train, ds.spec), axis=1)
            ll_sb_ms = (time.perf_counter() - t_ll_sb) * 1e3
            draws_m1, k_m1, max_k_m1, ess_m1, min_ess_m1, m1_cal_ms = _single_anchor_path_eval(
                draws_sb, tot_ll_sb, eta_grid, cal_ref.eta_psand,
                seed=seed_base + 6, n_out=2000, r_eff=diag_sb.r_eff,
            )
            m_m1 = evaluate_posterior(draws_m1, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            m1_pass = int(np.isfinite(k_m1) and k_m1 < 0.7)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "SingleAnchor_M1",
                "n_anchors": 1, **m_m1, "eta_hat": cal_ref.eta_psand, "root_eq_residual": float("nan"),
                "calib_status": "supplied_eta_ok" if m1_pass else "psis_failed", "pass_flag": m1_pass,
                "k_hat": k_m1,
                "max_k_path": max_k_m1, "ess": ess_m1, "min_ess_path": min_ess_m1,
                "psis_passed": m1_pass,
                "path_passed": int(np.isfinite(max_k_m1) and max_k_m1 < 0.7),
                "theorem2_bound": float("inf"), "mbar_converged": 1,
                "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_sb.rhat_max, "min_chain_ess": diag_sb.min_chain_ess,
                "n_divergences": diag_sb.n_divergences,
                "wall_ms": wall_sb * 1e3 + ll_sb_ms + m1_cal_ms,
                "mcmc_ms": wall_sb * 1e3, "calib_ms": ll_sb_ms + m1_cal_ms,
            })

            # 7. Lyddon Plug-In
            draws_lhw, eta_lhw, mcmc_lhw, cal_lhw, diag_lhw = run_lyddon_plugin(
                ds.X_train, ds.y_train, ds.spec, seed=seed_base + 7
            )
            _track_linpred(draws_lhw)
            m_lhw = evaluate_posterior(draws_lhw, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
            rows.append({
                "family": family, "dim": dim, "dataset_idx": idx, "method": "Lyddon_PlugIn",
                "n_anchors": 1, **m_lhw, "eta_hat": eta_lhw, "root_eq_residual": float("nan"),
                "calib_status": "plugin", "pass_flag": 1,
                "k_hat": float("nan"), "max_k_path": float("nan"),
                "ess": diag_lhw.median_chain_ess, "min_ess_path": float("nan"),
                "psis_passed": 1, "path_passed": 1, "theorem2_bound": float("nan"),
                "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                "n_crossings": 0, "boundary_hit": "none",
                "rhat_max": diag_lhw.rhat_max, "min_chain_ess": diag_lhw.min_chain_ess,
                "n_divergences": diag_lhw.n_divergences,
                "wall_ms": (mcmc_lhw + cal_lhw) * 1e3,
                "mcmc_ms": mcmc_lhw * 1e3, "calib_ms": cal_lhw * 1e3,
            })

            # 8. Brute-Force 5-Fold CV
            if idx < n_cv_ds:
                cv_inner_lp: list[float] = []
                draws_cv, eta_cv, _, mcmc_cv, cal_cv, diag_cv = run_brute_force_5fold_cv(
                    ds.X_train, ds.y_train, ds.spec, seed=seed_base + 8,
                    inner_linpred_designs=(ds.X_train, ds.X_test) if family == "poisson" else None,
                    inner_linpred_out=cv_inner_lp if family == "poisson" else None,
                )
                if family == "poisson" and cv_inner_lp:
                    inner_cv_max_abs_linpred = max(inner_cv_max_abs_linpred, float(max(cv_inner_lp)))
                _track_linpred(draws_cv)
                m_cv = evaluate_posterior(draws_cv, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
                rows.append({
                    "family": family, "dim": dim, "dataset_idx": idx, "method": "BruteForce_5Fold_CV",
                    "n_anchors": 9, **m_cv, "eta_hat": eta_cv, "root_eq_residual": float("nan"),
                    "calib_status": "cv", "pass_flag": 1,
                    "k_hat": float("nan"), "max_k_path": float("nan"),
                    "ess": diag_cv.median_chain_ess, "min_ess_path": float("nan"),
                    "psis_passed": 1, "path_passed": 1, "theorem2_bound": float("nan"),
                    "mbar_converged": 1, "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
                    "n_crossings": 0, "boundary_hit": "none",
                    "rhat_max": diag_cv.rhat_max, "min_chain_ess": diag_cv.min_chain_ess,
                    "n_divergences": diag_cv.n_divergences,
                    "wall_ms": (mcmc_cv + cal_cv) * 1e3,
                    "mcmc_ms": mcmc_cv * 1e3, "calib_ms": cal_cv * 1e3,
                })

        sub3 = [r for r in rows if r["family"] == family and r["dim"] == dim and r["method"] == "MBAR_M3"]
        sub5 = [r for r in rows if r["family"] == family and r["dim"] == dim and r["method"] == "MBAR_M5"]
        sub_sm = [r for r in rows if r["family"] == family and r["dim"] == dim and r["method"] == "SameMeat_PlugIn"]
        subcv = [r for r in rows if r["family"] == family and r["dim"] == dim and r["method"] == "BruteForce_5Fold_CV"]
        extra = ""
        if dim == 50:
            sub6 = [r for r in rows if r["family"] == family and r["dim"] == dim and r["method"] == "MBAR_M6"]
            extra = (
                f" | M6: cov={np.mean([r['cov95_marg'] for r in sub6]):.3f} (joint {np.mean([r['cov95_joint'] for r in sub6]):.3f}), "
                f"max_k={np.mean([r['max_k_path'] for r in sub6]):.2f}, fail={100*(1-np.mean([r['psis_passed'] for r in sub6])):.0f}%, "
                f"res={np.max([r['mbar_residual'] for r in sub6]):.1e}, {np.mean([r['wall_ms'] for r in sub6]):.0f}ms"
            )
        print(
            f"  {family:8s} d={dim:2d} ({time.perf_counter()-t_cfg:.1f}s) | "
            f"SM: cov={np.mean([r['cov95_marg'] for r in sub_sm]):.3f} (joint {np.mean([r['cov95_joint'] for r in sub_sm]):.3f}) | "
            f"M3: fail_path={100*(1-np.mean([r['path_passed'] for r in sub3])):.0f}%, res={np.max([r['mbar_residual'] for r in sub3]):.1e} | "
            f"M5: cov={np.mean([r['cov95_marg'] for r in sub5]):.3f} (joint {np.mean([r['cov95_joint'] for r in sub5]):.3f}), "
            f"max_k={np.mean([r['max_k_path'] for r in sub5]):.2f}, fail={100*(1-np.mean([r['psis_passed'] for r in sub5])):.0f}%, "
            f"res={np.max([r['mbar_residual'] for r in sub5]):.1e}, {np.mean([r['wall_ms'] for r in sub5]):.0f}ms"
            f"{extra} | CV: {np.mean([r['wall_ms'] for r in subcv]):.0f}ms",
            flush=True,
        )

    linpred_stats = {
        "primary_and_truth": global_max_abs_linpred,
        "direct_refit_audit": direct_refit_max_abs_linpred,
        "inner_cv": inner_cv_max_abs_linpred,
        "overall_recorded": max(global_max_abs_linpred, direct_refit_max_abs_linpred, inner_cv_max_abs_linpred),
    }
    print(
        f"  Exp 2 max |X theta| across Poisson draws: primary+truth={global_max_abs_linpred:.4f}, "
        f"direct_refits={direct_refit_max_abs_linpred:.4f}, inner_cv={inner_cv_max_abs_linpred:.4f} "
        f"(C^2 cap = {POISSON_LIN_CAP:.1f} -> {'ZERO hits' if linpred_stats['overall_recorded'] < POISSON_LIN_CAP else 'CAP HIT'})",
        flush=True,
    )
    write_csv(RESULTS_DIR / "exp2_highdim.csv", rows)
    write_csv(RESULTS_DIR / "exp2_direct_refit_audit.csv", refit_rows)
    return rows, refit_rows, linpred_stats


def _evaluate_disjoint_split_agreement(
    samples_a: np.ndarray, theta_hat_b: np.ndarray
) -> tuple[float, float, float, int]:
    """50/50 split-half parameter agreement check with sqrt(2)-scaled intervals around mean_A.

    Uses SPD-verified Cholesky Mahalanobis distance (returning joint_valid=0, agree_joint=0.0 if singular).
    """
    d = theta_hat_b.shape[0]
    mean_a = np.mean(samples_a, axis=0)
    sd_a = np.std(samples_a, axis=0, ddof=1)
    half_w = np.sqrt(2.0) * 1.959963984540054 * sd_a
    agree_marg = float(np.mean(np.abs(theta_hat_b - mean_a) <= half_w))

    cov_a = np.cov(samples_a, rowvar=False)
    diff = theta_hat_b - mean_a
    maha2, joint_valid = safe_mahalanobis_sq(diff, 2.0 * cov_a, rcond=1e-12)
    agree_joint = float(maha2 <= chi2.ppf(0.95, df=d)) if joint_valid else 0.0

    lo = np.quantile(samples_a, 0.025, axis=0)
    hi = np.quantile(samples_a, 0.975, axis=0)
    width95 = float(np.mean(hi - lo))
    return agree_marg, agree_joint, width95, int(joint_valid)


def run_experiment_3(n_splits: int = 40) -> tuple[list[dict], list[dict]]:
    """Experiment 3: Real-World Misspecified Case Studies (Epilepsy + Boston Housing)."""
    print(f"\n=== Experiment 3: Real-World Case Studies ({n_splits} splits each) ===", flush=True)
    split_rows: list[dict] = []
    epil_full_rows: list[dict] = []

    # ---- Case Study 3a: Epilepsy Seizure Counts (MASS::epil, Thall & Vail 1990) ----
    X_ep, y_ep, subj_ep, cols_ep, spec_ep = load_epil_dataset()
    etas_ep = tuple(float(x) for x in np.geomspace(0.04, 1.25, 3))
    eta_grid = np.geomspace(0.04, 1.25, 50)

    # Warmup XLA on full-data Epilepsy shapes BEFORE timing! (Resolves M10!)
    sample_fixed_eta(X_ep, y_ep, spec_ep, eta=1.0, seed=9901)
    sample_bridge_single_pass(X_ep, y_ep, spec_ep, etas_ref=etas_ep, seed=9902)
    run_brute_force_5fold_cv(X_ep, y_ep, spec_ep, cluster_ids=subj_ep, seed=9903)

    # Full-dataset timed warm fits for Table 4
    draws_ep_sb, w_ep_sb, diag_ep_sb = sample_fixed_eta(X_ep, y_ep, spec_ep, eta=1.0, seed=3001)
    theta_cr1, cov_cr1, lo_cr1, hi_cr1, w_cr1 = compute_cluster_cr1_wald(X_ep, y_ep, spec_ep, subj_ep)
    draws_ep_sm, eta_ep_sm, mcmc_ep_sm, cal_ep_sm, diag_ep_sm = run_same_meat_plugin_nuts(
        X_ep, y_ep, spec_ep, cluster_ids=subj_ep, score_mode_override="cluster", seed=3007
    )
    draws_ep_br, etas_ep_arr, w_ep_br, diag_ep_br = sample_bridge_single_pass(
        X_ep, y_ep, spec_ep, etas_ref=etas_ep, seed=3002
    )
    t_ll_ep = time.perf_counter()
    ll_ep_br = np.stack([pointwise_loglik_np(draws_ep_br[k], X_ep, y_ep, spec_ep) for k in range(3)], axis=0)
    ll_ep_ms = (time.perf_counter() - t_ll_ep) * 1e3

    cal_ep_hc2 = calibrate_path_from_bridge(
        draws_ep_br, etas_ep_arr, ll_ep_br, X_ep, y_ep, spec_ep,
        score_mode_override="hc2", eta_grid=eta_grid, n_out=2000, seed=3003,
        compute_loo=False, r_eff=diag_ep_br.r_eff, ratio_mode="raw", resample_on_failure=True,
    )
    cal_ep_cl = calibrate_path_from_bridge(
        draws_ep_br, etas_ep_arr, ll_ep_br, X_ep, y_ep, spec_ep,
        cluster_ids=subj_ep, score_mode_override="cluster", eta_grid=eta_grid,
        n_out=2000, seed=3004, compute_loo=False, r_eff=diag_ep_br.r_eff, ratio_mode="raw", resample_on_failure=True,
    )
    draws_ep_lhw, eta_ep_lhw, mcmc_ep_lhw, cal_ep_lhw, diag_ep_lhw = run_lyddon_plugin(
        X_ep, y_ep, spec_ep, seed=3005
    )
    draws_ep_cv, eta_ep_cv, _, mcmc_ep_cv, cal_ep_cv, diag_ep_cv = run_brute_force_5fold_cv(
        X_ep, y_ep, spec_ep, cluster_ids=subj_ep, seed=3006
    )

    # Record CR1 Wald directly
    se_cr1 = np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))
    for j, cname in enumerate(cols_ep):
        epil_full_rows.append({
            "method": "Cluster_CR1_Wald", "param": cname,
            "mean": float(theta_cr1[j]), "sd": float(se_cr1[j]),
            "ci_lo": float(lo_cr1[j]), "ci_hi": float(hi_cr1[j]),
            "ci_width": float(hi_cr1[j] - lo_cr1[j]),
            "covers_zero": float(lo_cr1[j] <= 0.0 <= hi_cr1[j]),
            "eta_hat": float("nan"), "root_eq_residual": float("nan"),
            "calib_status": "wald", "pass_flag": 1,
            "k_hat": float("nan"), "ess": float("nan"),
            "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
            "rhat_max": float("nan"), "n_divergences": 0,
            "wall_ms": float(w_cr1 * 1e3),
        })

    assert cal_ep_hc2.samples_psand is not None and cal_ep_cl.samples_psand is not None
    full_methods_ep = [
        ("StandardBayes", draws_ep_sb, 1.0, float("nan"), "fixed_eta", 1, float("nan"), diag_ep_sb.median_chain_ess,
         float("nan"), float("nan"), diag_ep_sb.rhat_max, diag_ep_sb.n_divergences, w_ep_sb * 1e3),
        ("SameMeat_Cluster_PlugIn", draws_ep_sm, eta_ep_sm, float("nan"), "plugin", 1, float("nan"), diag_ep_sm.median_chain_ess,
         float("nan"), float("nan"), diag_ep_sm.rhat_max, diag_ep_sm.n_divergences, (mcmc_ep_sm + cal_ep_sm) * 1e3),
        ("Lyddon_PlugIn", draws_ep_lhw, eta_ep_lhw, float("nan"), "plugin", 1, float("nan"), diag_ep_lhw.median_chain_ess,
         float("nan"), float("nan"), diag_ep_lhw.rhat_max, diag_ep_lhw.n_divergences, (mcmc_ep_lhw + cal_ep_lhw) * 1e3),
        ("MBAR_HC2", cal_ep_hc2.samples_psand, cal_ep_hc2.eta_psand, cal_ep_hc2.root_eq_residual,
         cal_ep_hc2.status, int(cal_ep_hc2.pass_flag), cal_ep_hc2.k_hat_at_psand,
         cal_ep_hc2.ess_at_psand, cal_ep_hc2.mbar_residual, cal_ep_hc2.mbar_spectral_gap,
         diag_ep_br.rhat_max, diag_ep_br.n_divergences,
         w_ep_br * 1e3 + ll_ep_ms + cal_ep_hc2.calib_psand_ms),
        ("MBAR_Cluster", cal_ep_cl.samples_psand, cal_ep_cl.eta_psand, cal_ep_cl.root_eq_residual,
         cal_ep_cl.status, int(cal_ep_cl.pass_flag), cal_ep_cl.k_hat_at_psand,
         cal_ep_cl.ess_at_psand, cal_ep_cl.mbar_residual, cal_ep_cl.mbar_spectral_gap,
         diag_ep_br.rhat_max, diag_ep_br.n_divergences,
         w_ep_br * 1e3 + ll_ep_ms + cal_ep_cl.calib_psand_ms),
        ("BruteForce_5Fold_CV", draws_ep_cv, eta_ep_cv, float("nan"), "cv", 1, float("nan"), diag_ep_cv.median_chain_ess,
         float("nan"), float("nan"), diag_ep_cv.rhat_max, diag_ep_cv.n_divergences, (mcmc_ep_cv + cal_ep_cv) * 1e3),
    ]
    for m_name, samp, eta_v, rres_v, st_v, pf_v, k_v, ess_v, res_v, gap_v, rhat_v, div_v, ms_v in full_methods_ep:
        means = np.mean(samp, axis=0)
        sds = np.std(samp, axis=0, ddof=1)
        los = np.quantile(samp, 0.025, axis=0)
        his = np.quantile(samp, 0.975, axis=0)
        for j, cname in enumerate(cols_ep):
            epil_full_rows.append({
                "method": m_name, "param": cname, "mean": float(means[j]),
                "sd": float(sds[j]), "ci_lo": float(los[j]), "ci_hi": float(his[j]),
                "ci_width": float(his[j] - los[j]), "covers_zero": float(los[j] <= 0.0 <= his[j]),
                "eta_hat": float(eta_v), "root_eq_residual": float(rres_v),
                "calib_status": st_v, "pass_flag": int(pf_v),
                "k_hat": float(k_v), "ess": float(ess_v),
                "mbar_residual": float(res_v), "mbar_spectral_gap": float(gap_v),
                "rhat_max": float(rhat_v), "n_divergences": int(div_v), "wall_ms": float(ms_v),
            })
    print(
        f"  Epilepsy full fit (warm): eta_SM={eta_ep_sm:.3f}, eta_HC2={cal_ep_hc2.eta_psand:.3f}, "
        f"eta_Cluster={cal_ep_cl.eta_psand:.3f} (k={cal_ep_cl.k_hat_at_psand:.2f}, ESS={cal_ep_cl.ess_at_psand:.0f}, "
        f"res={cal_ep_cl.mbar_residual:.1e}, {w_ep_br*1e3 + ll_ep_ms + cal_ep_cl.calib_psand_ms:.0f}ms), "
        f"eta_CV={eta_ep_cv:.3f} ({(mcmc_ep_cv+cal_ep_cv)*1e3:.0f}ms)",
        flush=True,
    )

    # Repeated 50/50 patient-level disjoint splits on Epilepsy (strictly Half-A centering!)
    raw_ep, y_ep_raw, subj_ep_raw, _, spec_ep = load_epil_raw()
    uniq_subj = np.unique(subj_ep_raw)
    n_half_subj = len(uniq_subj) // 2  # 29 vs 29 patients (59th omitted per split)
    rng_ep = np.random.default_rng(202631)

    perm0 = rng_ep.permutation(uniq_subj)
    idx_a0 = np.where(np.isin(subj_ep_raw, perm0[:n_half_subj]))[0]
    Xa0 = build_epil_design(raw_ep, idx_a0, float(np.mean(raw_ep["log_base4"][idx_a0])), float(np.mean(raw_ep["log_age"][idx_a0])))
    sample_fixed_eta(Xa0, y_ep_raw[idx_a0], spec_ep, eta=1.0)
    sample_bridge_single_pass(Xa0, y_ep_raw[idx_a0], spec_ep, etas_ref=etas_ep)
    run_brute_force_5fold_cv(Xa0, y_ep_raw[idx_a0], spec_ep, cluster_ids=subj_ep_raw[idx_a0])

    for s_idx in range(n_splits):
        perm = rng_ep.permutation(uniq_subj)
        idx_a = np.where(np.isin(subj_ep_raw, perm[:n_half_subj]))[0]
        idx_b = np.where(np.isin(subj_ep_raw, perm[n_half_subj:2 * n_half_subj]))[0]
        # Center strictly using Half A training patients (zero transductive leakage!)
        c_lbase = float(np.mean(raw_ep["log_base4"][idx_a]))
        c_lage = float(np.mean(raw_ep["log_age"][idx_a]))
        Xa = build_epil_design(raw_ep, idx_a, c_lbase, c_lage)
        Xb = build_epil_design(raw_ep, idx_b, c_lbase, c_lage)
        ya, sa = y_ep_raw[idx_a], subj_ep_raw[idx_a]
        yb = y_ep_raw[idx_b]
        theta_b = fit_mle_np(Xb, yb, spec_ep)

        dr_sb, w_sb, dg_sb = sample_fixed_eta(Xa, ya, spec_ep, eta=1.0, seed=3100 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_sb, theta_b)
        lpd = predictive_log_score_np(dr_sb, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "StandardBayes",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": 1.0, "root_eq_residual": float("nan"), "calib_status": "fixed_eta", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_sb.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_sb.rhat_max,
            "n_divergences": dg_sb.n_divergences,
            "wall_ms": w_sb * 1e3, "mcmc_ms": w_sb * 1e3, "calib_ms": 0.0,
        })

        dr_sm, eta_sm, mcmc_sm, cal_sm, dg_sm = run_same_meat_plugin_nuts(
            Xa, ya, spec_ep, cluster_ids=sa, score_mode_override="cluster", seed=3150 + s_idx
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_sm, theta_b)
        lpd = predictive_log_score_np(dr_sm, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "SameMeat_Cluster_PlugIn",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_sm, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_sm.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_sm.rhat_max,
            "n_divergences": dg_sm.n_divergences,
            "wall_ms": (mcmc_sm + cal_sm) * 1e3, "mcmc_ms": mcmc_sm * 1e3, "calib_ms": cal_sm * 1e3,
        })

        dr_br, et_br, w_br, dg_br = sample_bridge_single_pass(Xa, ya, spec_ep, etas_ref=etas_ep, seed=3200 + s_idx)
        t_ll = time.perf_counter()
        ll_br = np.stack([pointwise_loglik_np(dr_br[k], Xa, ya, spec_ep) for k in range(3)], axis=0)
        ll_ms = (time.perf_counter() - t_ll) * 1e3

        cal_hc2 = calibrate_path_from_bridge(
            dr_br, et_br, ll_br, Xa, ya, spec_ep, score_mode_override="hc2",
            eta_grid=eta_grid, n_out=2000, seed=3300 + s_idx, compute_loo=False,
            r_eff=dg_br.r_eff, ratio_mode="raw", resample_on_failure=True,
        )
        assert cal_hc2.samples_psand is not None
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(cal_hc2.samples_psand, theta_b)
        lpd = predictive_log_score_np(cal_hc2.samples_psand, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "MBAR_HC2",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": cal_hc2.eta_psand, "root_eq_residual": cal_hc2.root_eq_residual,
            "calib_status": cal_hc2.status, "pass_flag": int(cal_hc2.pass_flag),
            "k_hat": cal_hc2.k_hat_at_psand,
            "max_k_path": cal_hc2.max_k_over_path, "ess": cal_hc2.ess_at_psand,
            "psis_passed": int(cal_hc2.psis_passed_psand), "mbar_residual": cal_hc2.mbar_residual,
            "mbar_spectral_gap": cal_hc2.mbar_spectral_gap, "rhat_max": dg_br.rhat_max,
            "n_divergences": dg_br.n_divergences,
            "wall_ms": w_br * 1e3 + ll_ms + cal_hc2.calib_psand_ms,
            "mcmc_ms": w_br * 1e3, "calib_ms": ll_ms + cal_hc2.calib_psand_ms,
        })

        cal_cl = calibrate_path_from_bridge(
            dr_br, et_br, ll_br, Xa, ya, spec_ep, cluster_ids=sa, score_mode_override="cluster",
            eta_grid=eta_grid, n_out=2000, seed=3400 + s_idx, compute_loo=False,
            r_eff=dg_br.r_eff, ratio_mode="raw", resample_on_failure=True,
        )
        assert cal_cl.samples_psand is not None
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(cal_cl.samples_psand, theta_b)
        lpd = predictive_log_score_np(cal_cl.samples_psand, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "MBAR_Cluster",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": cal_cl.eta_psand, "root_eq_residual": cal_cl.root_eq_residual,
            "calib_status": cal_cl.status, "pass_flag": int(cal_cl.pass_flag),
            "k_hat": cal_cl.k_hat_at_psand,
            "max_k_path": cal_cl.max_k_over_path, "ess": cal_cl.ess_at_psand,
            "psis_passed": int(cal_cl.psis_passed_psand), "mbar_residual": cal_cl.mbar_residual,
            "mbar_spectral_gap": cal_cl.mbar_spectral_gap, "rhat_max": dg_br.rhat_max,
            "n_divergences": dg_br.n_divergences,
            "wall_ms": w_br * 1e3 + ll_ms + cal_cl.calib_psand_ms,
            "mcmc_ms": w_br * 1e3, "calib_ms": ll_ms + cal_cl.calib_psand_ms,
        })

        # Single-Anchor IS Ablation (actual measured timing + comparable 50-point interior grid!)
        t_ll_na = time.perf_counter()
        tot_ll_sb = np.sum(pointwise_loglik_np(dr_sb, Xa, ya, spec_ep), axis=1)
        ll_na_ms = (time.perf_counter() - t_ll_na) * 1e3
        dr_na, k_na, max_k_na, ess_na, _, na_cal_ms = _single_anchor_path_eval(
            dr_sb, tot_ll_sb, eta_grid, cal_cl.eta_psand, seed=3500 + s_idx, n_out=2000, r_eff=dg_sb.r_eff
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_na, theta_b)
        lpd = predictive_log_score_np(dr_na, Xb, yb, spec_ep)
        na_pass = int(np.isfinite(k_na) and k_na < 0.7)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "SingleAnchor_IS",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": cal_cl.eta_psand, "root_eq_residual": float("nan"),
            "calib_status": "supplied_eta_ok" if na_pass else "psis_failed", "pass_flag": na_pass,
            "k_hat": k_na, "max_k_path": max_k_na,
            "ess": ess_na, "psis_passed": na_pass,
            "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
            "rhat_max": dg_sb.rhat_max, "n_divergences": dg_sb.n_divergences,
            "wall_ms": w_sb * 1e3 + ll_na_ms + na_cal_ms,
            "mcmc_ms": w_sb * 1e3, "calib_ms": ll_na_ms + na_cal_ms,
        })

        dr_lhw, eta_lhw, mcmc_lhw, cal_lhw, dg_lhw = run_lyddon_plugin(Xa, ya, spec_ep, seed=3600 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_lhw, theta_b)
        lpd = predictive_log_score_np(dr_lhw, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "Lyddon_PlugIn",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_lhw, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_lhw.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_lhw.rhat_max,
            "n_divergences": dg_lhw.n_divergences,
            "wall_ms": (mcmc_lhw + cal_lhw) * 1e3, "mcmc_ms": mcmc_lhw * 1e3, "calib_ms": cal_lhw * 1e3,
        })

        dr_cv, eta_cv, _, mcmc_cv, cal_cv, dg_cv = run_brute_force_5fold_cv(
            Xa, ya, spec_ep, cluster_ids=sa, seed=3700 + s_idx
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_cv, theta_b)
        lpd = predictive_log_score_np(dr_cv, Xb, yb, spec_ep)
        split_rows.append({
            "dataset": "Epilepsy_Poisson", "split_idx": s_idx, "method": "BruteForce_5Fold_CV",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_cv, "root_eq_residual": float("nan"), "calib_status": "cv", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_cv.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_cv.rhat_max,
            "n_divergences": dg_cv.n_divergences,
            "wall_ms": (mcmc_cv + cal_cv) * 1e3, "mcmc_ms": mcmc_cv * 1e3, "calib_ms": cal_cv * 1e3,
        })

    # ---- Case Study 3b: Boston Housing (MASS::Boston, strictly Half-A standardization!) ----
    X_bo_raw, y_bo, _, spec_bo = load_boston_raw()
    etas_bo = tuple(float(x) for x in np.geomspace(0.04, 1.25, 3))
    n_half_bo = X_bo_raw.shape[0] // 2  # 253 vs 253
    rng_bo = np.random.default_rng(202632)

    Xa_w, _ = standardize_design_from_train(X_bo_raw[:n_half_bo], X_bo_raw[n_half_bo:2 * n_half_bo])
    sample_fixed_eta(Xa_w, y_bo[:n_half_bo], spec_bo, eta=1.0)
    sample_bridge_single_pass(Xa_w, y_bo[:n_half_bo], spec_bo, etas_ref=etas_bo)
    run_brute_force_5fold_cv(Xa_w, y_bo[:n_half_bo], spec_bo)

    for s_idx in range(n_splits):
        perm = rng_bo.permutation(X_bo_raw.shape[0])
        idx_a = perm[:n_half_bo]
        idx_b = perm[n_half_bo:2 * n_half_bo]
        # Standardize strictly using Half A training tracts (zero transductive leakage!)
        Xa, Xb = standardize_design_from_train(X_bo_raw[idx_a], X_bo_raw[idx_b])
        ya, yb = y_bo[idx_a], y_bo[idx_b]
        theta_b = fit_mle_np(Xb, yb, spec_bo)

        dr_sb, w_sb, dg_sb = sample_fixed_eta(Xa, ya, spec_bo, eta=1.0, seed=4100 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_sb, theta_b)
        lpd = predictive_log_score_np(dr_sb, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "StandardBayes",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": 1.0, "root_eq_residual": float("nan"), "calib_status": "fixed_eta", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_sb.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_sb.rhat_max,
            "n_divergences": dg_sb.n_divergences,
            "wall_ms": w_sb * 1e3, "mcmc_ms": w_sb * 1e3, "calib_ms": 0.0,
        })

        dr_sm_ex, eta_sm_ex, w_sm_ex = run_same_meat_exact_gaussian(
            Xa, ya, spec_bo, n_out=2000, seed=4125 + s_idx
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_sm_ex, theta_b)
        lpd = predictive_log_score_np(dr_sm_ex, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "SameMeat_Exact",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_sm_ex, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": 2000.0, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": 1.0, "n_divergences": 0,
            "wall_ms": w_sm_ex * 1e3, "mcmc_ms": 0.0, "calib_ms": w_sm_ex * 1e3,
        })

        dr_sm_n, eta_sm_n, mcmc_sm_n, cal_sm_n, dg_sm_n = run_same_meat_plugin_nuts(
            Xa, ya, spec_bo, seed=4150 + s_idx
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_sm_n, theta_b)
        lpd = predictive_log_score_np(dr_sm_n, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "SameMeat_PlugIn_NUTS",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_sm_n, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_sm_n.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_sm_n.rhat_max,
            "n_divergences": dg_sm_n.n_divergences,
            "wall_ms": (mcmc_sm_n + cal_sm_n) * 1e3, "mcmc_ms": mcmc_sm_n * 1e3, "calib_ms": cal_sm_n * 1e3,
        })

        dr_br, et_br, w_br, dg_br = sample_bridge_single_pass(Xa, ya, spec_bo, etas_ref=etas_bo, seed=4200 + s_idx)
        t_ll = time.perf_counter()
        ll_br = np.stack([pointwise_loglik_np(dr_br[k], Xa, ya, spec_bo) for k in range(3)], axis=0)
        ll_ms = (time.perf_counter() - t_ll) * 1e3
        cal_bo = calibrate_path_from_bridge(
            dr_br, et_br, ll_br, Xa, ya, spec_bo, eta_grid=eta_grid,
            n_out=2000, seed=4300 + s_idx, compute_loo=False,
            r_eff=dg_br.r_eff, ratio_mode="raw", resample_on_failure=True,
        )
        assert cal_bo.samples_psand is not None
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(cal_bo.samples_psand, theta_b)
        lpd = predictive_log_score_np(cal_bo.samples_psand, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "MBAR_PathSandwich",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": cal_bo.eta_psand, "root_eq_residual": cal_bo.root_eq_residual,
            "calib_status": cal_bo.status, "pass_flag": int(cal_bo.pass_flag),
            "k_hat": cal_bo.k_hat_at_psand,
            "max_k_path": cal_bo.max_k_over_path, "ess": cal_bo.ess_at_psand,
            "psis_passed": int(cal_bo.psis_passed_psand), "mbar_residual": cal_bo.mbar_residual,
            "mbar_spectral_gap": cal_bo.mbar_spectral_gap, "rhat_max": dg_br.rhat_max,
            "n_divergences": dg_br.n_divergences,
            "wall_ms": w_br * 1e3 + ll_ms + cal_bo.calib_psand_ms,
            "mcmc_ms": w_br * 1e3, "calib_ms": ll_ms + cal_bo.calib_psand_ms,
        })

        t_ll_na = time.perf_counter()
        tot_ll_sb = np.sum(pointwise_loglik_np(dr_sb, Xa, ya, spec_bo), axis=1)
        ll_na_ms = (time.perf_counter() - t_ll_na) * 1e3
        dr_na, k_na, max_k_na, ess_na, _, na_cal_ms = _single_anchor_path_eval(
            dr_sb, tot_ll_sb, eta_grid, cal_bo.eta_psand, seed=4400 + s_idx, n_out=2000, r_eff=dg_sb.r_eff
        )
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_na, theta_b)
        lpd = predictive_log_score_np(dr_na, Xb, yb, spec_bo)
        na_pass = int(np.isfinite(k_na) and k_na < 0.7)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "SingleAnchor_IS",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": cal_bo.eta_psand, "root_eq_residual": float("nan"),
            "calib_status": "supplied_eta_ok" if na_pass else "psis_failed", "pass_flag": na_pass,
            "k_hat": k_na, "max_k_path": max_k_na,
            "ess": ess_na, "psis_passed": na_pass,
            "mbar_residual": float("nan"), "mbar_spectral_gap": float("nan"),
            "rhat_max": dg_sb.rhat_max, "n_divergences": dg_sb.n_divergences,
            "wall_ms": w_sb * 1e3 + ll_na_ms + na_cal_ms,
            "mcmc_ms": w_sb * 1e3, "calib_ms": ll_na_ms + na_cal_ms,
        })

        dr_tr, eta_tr, mcmc_tr, cal_tr, dg_tr = run_trace_ratio_plugin(Xa, ya, spec_bo, seed=4500 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_tr, theta_b)
        lpd = predictive_log_score_np(dr_tr, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "TraceRatio_PlugIn",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_tr, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_tr.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_tr.rhat_max,
            "n_divergences": dg_tr.n_divergences,
            "wall_ms": (mcmc_tr + cal_tr) * 1e3, "mcmc_ms": mcmc_tr * 1e3, "calib_ms": cal_tr * 1e3,
        })

        dr_lhw, eta_lhw, mcmc_lhw, cal_lhw, dg_lhw = run_lyddon_plugin(Xa, ya, spec_bo, seed=4600 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_lhw, theta_b)
        lpd = predictive_log_score_np(dr_lhw, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "Lyddon_PlugIn",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_lhw, "root_eq_residual": float("nan"), "calib_status": "plugin", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_lhw.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_lhw.rhat_max,
            "n_divergences": dg_lhw.n_divergences,
            "wall_ms": (mcmc_lhw + cal_lhw) * 1e3, "mcmc_ms": mcmc_lhw * 1e3, "calib_ms": cal_lhw * 1e3,
        })

        dr_cv, eta_cv, _, mcmc_cv, cal_cv, dg_cv = run_brute_force_5fold_cv(Xa, ya, spec_bo, seed=4700 + s_idx)
        am, aj, wd, jv = _evaluate_disjoint_split_agreement(dr_cv, theta_b)
        lpd = predictive_log_score_np(dr_cv, Xb, yb, spec_bo)
        split_rows.append({
            "dataset": "Boston_Housing", "split_idx": s_idx, "method": "BruteForce_5Fold_CV",
            "agree95_marg": am, "agree95_joint": aj, "joint_valid": jv, "width95": wd, "pred_lpd": lpd,
            "eta_hat": eta_cv, "root_eq_residual": float("nan"), "calib_status": "cv", "pass_flag": 1,
            "k_hat": float("nan"), "max_k_path": float("nan"),
            "ess": dg_cv.median_chain_ess, "psis_passed": 1, "mbar_residual": float("nan"),
            "mbar_spectral_gap": float("nan"), "rhat_max": dg_cv.rhat_max,
            "n_divergences": dg_cv.n_divergences,
            "wall_ms": (mcmc_cv + cal_cv) * 1e3, "mcmc_ms": mcmc_cv * 1e3, "calib_ms": cal_cv * 1e3,
        })

    for ds_name in ("Epilepsy_Poisson", "Boston_Housing"):
        print(f"  Real-data split-agreement summary [{ds_name}]:", flush=True)
        for m in sorted(set(r["method"] for r in split_rows if r["dataset"] == ds_name)):
            sub = [r for r in split_rows if r["dataset"] == ds_name and r["method"] == m]
            print(
                f"    {m:24s}: marg={np.mean([r['agree95_marg'] for r in sub]):.3f}, "
                f"joint={np.mean([r['agree95_joint'] for r in sub]):.3f}, "
                f"lpd={np.mean([r['pred_lpd'] for r in sub]):.3f}, "
                f"eta={np.mean([r['eta_hat'] for r in sub]):.3f}, "
                f"ms={np.mean([r['wall_ms'] for r in sub]):.0f}",
                flush=True,
            )

    write_csv(RESULTS_DIR / "exp3_real_splits.csv", split_rows)
    write_csv(RESULTS_DIR / "exp3_epil_full.csv", epil_full_rows)
    return split_rows, epil_full_rows


def run_experiment_4(n_datasets: int = 30) -> tuple[list[dict], list[dict]]:
    """Experiment 4: Honest Failure-Mode Diagnostics (Proposition 1 Boundary)."""
    print(f"\n=== Experiment 4: Honest Failure-Mode Diagnostics ({n_datasets} datasets/level) ===", flush=True)
    etas_ref = tuple(float(x) for x in np.geomspace(0.04, 1.25, 3))
    eta_grid = np.geomspace(0.04, 1.25, 50)

    # ---- 4a: Directional Location Bias (Correlated Omitted Confounder) ----
    conf_rows: list[dict] = []
    ds_w4 = make_confounder_bias_dataset(0.5, 9999)
    sample_fixed_eta(ds_w4.X_train, ds_w4.y_train, ds_w4.spec, eta=1.0)
    sample_bridge_single_pass(ds_w4.X_train, ds_w4.y_train, ds_w4.spec, etas_ref=etas_ref)

    for rho_conf in (0.0, 0.25, 0.50, 0.75, 0.90):
        for idx in range(n_datasets):
            ds = make_confounder_bias_dataset(rho_conf, idx)
            dr_sb, _, dg_sb = sample_fixed_eta(ds.X_train, ds.y_train, ds.spec, eta=1.0, seed=7000 + idx)
            dr_br, et_br, _, dg_br = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=7100 + idx
            )
            ll_br = np.stack(
                [pointwise_loglik_np(dr_br[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
                axis=0,
            )
            cal = calibrate_path_from_bridge(
                dr_br, et_br, ll_br, ds.X_train, ds.y_train, ds.spec,
                eta_grid=eta_grid, n_out=2000, seed=7200 + idx, compute_loo=False,
                r_eff=dg_br.r_eff, ratio_mode="raw", resample_on_failure=True,
            )
            assert cal.samples_psand is not None

            for m_name, samp, eta_v, rres_v, st_v, pf_v, k_v, res_v, gap_v, rhat_v, div_v in (
                ("StandardBayes", dr_sb, 1.0, float("nan"), "fixed_eta", 1, float("nan"), float("nan"), float("nan"), dg_sb.rhat_max, dg_sb.n_divergences),
                ("MBAR_PathSandwich", cal.samples_psand, cal.eta_psand, cal.root_eq_residual, cal.status, int(cal.pass_flag),
                 cal.k_hat_at_psand, cal.mbar_residual, cal.mbar_spectral_gap, dg_br.rhat_max, dg_br.n_divergences),
            ):
                m_kl = evaluate_posterior(samp, ds.theta_kl, ds.X_test, ds.y_test, ds.spec)
                m_tr = evaluate_posterior(samp, ds.theta_true)
                lo1 = float(np.quantile(samp[:, 1], 0.025))
                hi1 = float(np.quantile(samp[:, 1], 0.975))
                cov1_kl = float(lo1 <= ds.theta_kl[1] <= hi1)
                cov1_tr = float(lo1 <= ds.theta_true[1] <= hi1)
                mean1 = float(np.mean(samp[:, 1]))
                sd1 = float(np.std(samp[:, 1], ddof=1))
                resid_var = float(np.mean((ds.y_train - ds.X_train @ np.mean(samp, axis=0)) ** 2))
                conf_rows.append({
                    "rho_conf": rho_conf, "dataset_idx": idx, "method": m_name,
                    "cov95_kl_marg": m_kl["cov95_marg"], "cov95_kl_joint": m_kl["cov95_joint"],
                    "joint_valid": m_kl["joint_valid"],
                    "cov95_true_marg": m_tr["cov95_marg"], "cov95_true_joint": m_tr["cov95_joint"],
                    "cov95_coord1_kl": cov1_kl, "cov95_coord1_true": cov1_tr,
                    "coord1_abs_err": abs(mean1 - ds.theta_true[1]),
                    "coord1_sd": sd1, "resid_var": resid_var,
                    "eta_hat": eta_v, "root_eq_residual": rres_v,
                    "calib_status": st_v, "pass_flag": int(pf_v),
                    "k_hat": k_v, "mbar_residual": res_v, "mbar_spectral_gap": gap_v,
                    "rhat_max": rhat_v, "n_divergences": int(div_v),
                    "pred_lpd": m_kl["pred_lpd"],
                })

        sub = [r for r in conf_rows if r["rho_conf"] == rho_conf and r["method"] == "MBAR_PathSandwich"]
        print(
            f"  Confounder rho={rho_conf:.2f} | MBAR cov(theta_KL)={np.mean([r['cov95_coord1_kl'] for r in sub]):.3f}, "
            f"cov(theta_true)={np.mean([r['cov95_coord1_true'] for r in sub]):.3f}, "
            f"eta={np.mean([r['eta_hat'] for r in sub]):.3f}",
            flush=True,
        )

    # ---- 4b: Extreme Anisotropic Misspecification (block-orthogonal noise) ----
    aniso_rows: list[dict] = []
    ds_wa = make_anisotropic_dataset(4.0, 9999)
    sample_fixed_eta(ds_wa.X_train, ds_wa.y_train, ds_wa.spec, eta=1.0)
    sample_bridge_single_pass(ds_wa.X_train, ds_wa.y_train, ds_wa.spec, etas_ref=etas_ref)

    for ratio in (1.0, 2.0, 4.0, 8.0):
        for idx in range(n_datasets):
            ds = make_anisotropic_dataset(ratio, idx)
            dr_br, et_br, _, dg_br = sample_bridge_single_pass(
                ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=8000 + idx
            )
            ll_br = np.stack(
                [pointwise_loglik_np(dr_br[k], ds.X_train, ds.y_train, ds.spec) for k in range(3)],
                axis=0,
            )
            cal = calibrate_path_from_bridge(
                dr_br, et_br, ll_br, ds.X_train, ds.y_train, ds.spec,
                eta_grid=eta_grid, n_out=2000, seed=8100 + idx, compute_loo=False,
                r_eff=dg_br.r_eff, ratio_mode="raw", resample_on_failure=True,
            )
            assert cal.samples_psand is not None
            samp = cal.samples_psand
            lo = np.quantile(samp, 0.025, axis=0)
            hi = np.quantile(samp, 0.975, axis=0)
            cov_vec = (ds.theta_true >= lo) & (ds.theta_true <= hi)
            m_all = evaluate_posterior(samp, ds.theta_true)
            aniso_rows.append({
                "aniso_ratio": ratio, "dataset_idx": idx,
                "cov95_noisy_coord": float(cov_vec[1]),
                "cov95_clean_coords": float(np.mean(cov_vec[2:])),
                "cov95_overall_marg": m_all["cov95_marg"],
                "cov95_joint": m_all["cov95_joint"],
                "joint_valid": m_all["joint_valid"],
                "width_noisy": float(hi[1] - lo[1]),
                "width_clean": float(np.mean(hi[2:] - lo[2:])),
                "eta_hat": cal.eta_psand, "root_eq_residual": cal.root_eq_residual,
                "calib_status": cal.status, "pass_flag": int(cal.pass_flag),
                "k_hat": cal.k_hat_at_psand,
                "mbar_residual": cal.mbar_residual, "mbar_spectral_gap": cal.mbar_spectral_gap,
                "rhat_max": dg_br.rhat_max, "n_divergences": dg_br.n_divergences,
            })

        sub = [r for r in aniso_rows if r["aniso_ratio"] == ratio]
        print(
            f"  Anisotropic ratio={ratio:.1f} | noisy_cov={np.mean([r['cov95_noisy_coord'] for r in sub]):.3f}, "
            f"clean_cov={np.mean([r['cov95_clean_coords'] for r in sub]):.3f}, "
            f"joint_cov={np.mean([r['cov95_joint'] for r in sub]):.3f}, eta={np.mean([r['eta_hat'] for r in sub]):.3f}",
            flush=True,
        )

    write_csv(RESULTS_DIR / "exp4_confounder_bias.csv", conf_rows)
    write_csv(RESULTS_DIR / "exp4_anisotropic.csv", aniso_rows)
    return conf_rows, aniso_rows


def main() -> None:
    t_total = time.perf_counter()
    exp1_rows, _, loo_audit, exp1_refit = run_experiment_1(n_datasets=60, dim=8)
    exp2_rows, exp2_refit, pois_linpred_stats = run_experiment_2()
    exp3_rows, exp3_epil_full = run_experiment_3(n_splits=40)
    exp4_conf, exp4_aniso = run_experiment_4(n_datasets=30)

    # Exact provenance counts across all four experiments (Minor 1 & Major 1)
    all_rows_with_res = (
        [r for r in exp1_rows if np.isfinite(r["mbar_residual"])]
        + [r for r in exp2_rows if np.isfinite(r["mbar_residual"])]
        + [r for r in exp3_rows if np.isfinite(r["mbar_residual"])]
        + [r for r in exp3_epil_full if np.isfinite(r["mbar_residual"])]
        + [r for r in exp4_conf if np.isfinite(r["mbar_residual"])]
        + [r for r in exp4_aniso if np.isfinite(r["mbar_residual"])]
    )
    # Distinct calibration calls: exclude repeated LOO rows (100) and repeated 6-param epil_full rows (10)
    cal_call_rows = (
        [r for r in exp1_rows if r["method"] == "MBAR_PathSandwich"]
        + [r for r in exp2_rows if r["method"] in ("MBAR_M3", "MBAR_M5", "MBAR_M6")]
        + [r for r in exp3_rows if r["method"] in ("MBAR_HC2", "MBAR_Cluster", "MBAR_PathSandwich")]
        + [r for r in exp3_epil_full if r["method"] in ("MBAR_HC2", "MBAR_Cluster") and r["param"] == "Intercept"]
        + [r for r in exp4_conf if r["method"] == "MBAR_PathSandwich"]
        + list(exp4_aniso)
    )
    # Distinct anchor draw sets: Epilepsy HC2 & Cluster share draws on 40 splits + 1 full fit (41 shared)
    n_distinct_anchor_draw_sets = len(cal_call_rows) - 41

    # Count post-warmup NUTS divergences strictly ONCE per unique trajectory
    # (excluding shared-trajectory rows SingleAnchor_*, MBAR_PSIS_LOO, and MBAR_Cluster which reuses
    # MBAR_HC2 bridge draws, and explicitly including all 80 direct-refit audit trajectories).
    exp1_unique_nuts = [
        r for r in exp1_rows
        if r["method"] in (
            "StandardBayes", "SameMeat_PlugIn_NUTS", "MBAR_PathSandwich",
            "TraceRatio_PlugIn", "Lyddon_PlugIn", "SyringMartin_GPC", "BruteForce_5Fold_CV",
        )
    ]
    exp2_unique_nuts = [
        r for r in exp2_rows
        if r["method"] in (
            "StandardBayes", "SameMeat_PlugIn", "MBAR_M3", "MBAR_M5", "MBAR_M6",
            "Lyddon_PlugIn", "BruteForce_5Fold_CV",
        )
    ]
    exp3_unique_nuts = [
        r for r in exp3_rows
        if r["method"] in (
            "StandardBayes", "SameMeat_PlugIn_NUTS", "SameMeat_Cluster_PlugIn",
            "MBAR_HC2", "MBAR_PathSandwich", "TraceRatio_PlugIn", "Lyddon_PlugIn", "BruteForce_5Fold_CV",
        )
    ]
    exp3_full_unique_nuts = [
        r for r in exp3_epil_full
        if r["param"] == "Intercept" and r["method"] in (
            "StandardBayes", "SameMeat_Cluster_PlugIn", "Lyddon_PlugIn", "MBAR_HC2", "BruteForce_5Fold_CV",
        )
    ]
    direct_refit_divs = (
        sum(int(r["n_divergences"]) for r in exp1_refit)
        + sum(int(r["n_divergences"]) for r in exp2_refit)
    )
    total_post_warmup_divs = (
        sum(int(r["n_divergences"]) for r in exp1_unique_nuts)
        + sum(int(r["n_divergences"]) for r in exp2_unique_nuts)
        + sum(int(r["n_divergences"]) for r in exp3_unique_nuts)
        + sum(int(r["n_divergences"]) for r in exp3_full_unique_nuts)
        + sum(int(r["n_divergences"]) for r in exp4_conf)
        + sum(int(r["n_divergences"]) for r in exp4_aniso)
        + direct_refit_divs
    )
    interior_root_res = [
        float(r["root_eq_residual"]) for r in cal_call_rows
        if r.get("calib_status") == "calibrated_interior" and np.isfinite(r["root_eq_residual"])
    ]
    n_boundary_sats = sum(
        1 for r in cal_call_rows if r.get("calib_status") in ("boundary_low", "boundary_high")
    )

    summary = {
        "total_wall_sec": round(time.perf_counter() - t_total, 2),
        "hardware": {
            "cpu": _cpu_model(),
            "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
            "mkl_num_threads": os.environ.get("MKL_NUM_THREADS", "unset"),
            "jax_version": jax.__version__,
            "blackjax_version": blackjax.__version__,
            "timing_mode": "warm_synchronized_x64_cpu_including_diagnostics",
        },
        "provenance": {
            "n_distinct_anchor_draw_sets": n_distinct_anchor_draw_sets,
            "n_calibration_calls": len(cal_call_rows),
            "n_residual_bearing_csv_rows": len(all_rows_with_res),
            "max_mbar_residual": float(max(r["mbar_residual"] for r in all_rows_with_res)),
            "max_interior_root_eq_residual": float(max(interior_root_res)) if interior_root_res else float("nan"),
            "n_boundary_saturations": n_boundary_sats,
            "n_direct_refit_trajectories": len(exp1_refit) + len(exp2_refit),
            "direct_refit_post_warmup_divergences": direct_refit_divs,
            "total_post_warmup_divergences_unique_trajectories": total_post_warmup_divs,
        },
        "exp1_n_rows": len(exp1_rows),
        "exp1_loo_audit_rows": len(loo_audit),
        "exp1_refit_audit_rows": len(exp1_refit),
        "exp2_n_rows": len(exp2_rows),
        "exp2_refit_audit_rows": len(exp2_refit),
        "exp2_max_abs_poisson_linpred": round(pois_linpred_stats["primary_and_truth"], 4),
        "exp2_max_abs_poisson_linpred_direct_refits": round(pois_linpred_stats["direct_refit_audit"], 5),
        "exp2_max_abs_poisson_linpred_inner_cv": round(pois_linpred_stats["inner_cv"], 5),
        "exp2_max_abs_poisson_linpred_overall": round(pois_linpred_stats["overall_recorded"], 4),
        "exp2_poisson_cap": POISSON_LIN_CAP,
        "exp3_n_rows": len(exp3_rows),
        "exp4_conf_rows": len(exp4_conf),
        "exp4_aniso_rows": len(exp4_aniso),
    }
    with (RESULTS_DIR / "bench_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll benchmarks completed in {summary['total_wall_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
