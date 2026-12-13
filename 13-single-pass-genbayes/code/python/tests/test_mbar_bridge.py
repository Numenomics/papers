"""Comprehensive unit and regression tests for MBAR Path-Sandwich Bridge calibration.

Covers every mathematical, numerical, and statistical invariant:
- M1: Verified MBAR convergence (< 1e-11 residual) including Poisson d=50 dataset index 2
- M2: Strictly interior [eta_1, eta_M] search, multiple crossings, continuous Brent refinement
- M5: End-to-end affine invariance under 100x column scaling & general invertible A (< 1e-10),
      exact Andrews (1991) AR(1) Bartlett formula 4*rho^2 / (1 - rho^2)^2
- M7: Exact Theorem 2 anchor schedule arithmetic (M=5 at d=25, M=6 at d=50, no cap at 7)
- M9/m2: Exact Epilepsy CR1 Wald intervals and explicit cluster G>=2 / n>d guards
- M11: Bulletproof PSIS on collapsed weights ([0]*1999+[100], [0]*1999+[1000]), positive &
       negative GPD shapes, and exact conjugate Gaussian LOO cross-check
- m3: Exact JAX autodiff gradient and Hessian consistency for Poisson (below & above cap) and Binomial
- m6: Weighted vs systematic-resampled quantile agreement
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PY_DIR = Path(__file__).resolve().parent.parent
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

from mbar_bridge import (
    calibrate_path_from_bridge,
    compute_score_meat_matrix,
    exact_gaussian_loo_elpd,
    mbar_raw_log_weights,
    psis_loo_from_log_weights,
    psis_smooth_detailed,
    psis_smooth_log_weights,
    recommended_anchors,
    safe_calibration_ratio,
    safe_mahalanobis_sq,
    solve_mbar,
    solve_mbar_detailed,
    theorem2_sup_weight_bound,
)
from models import (
    POISSON_LIN_CAP,
    ModelSpec,
    load_boston_dataset,
    load_epil_dataset,
    make_exp1_dataset,
    make_highdim_dataset,
    make_jax_logdensity,
    pointwise_loglik_np,
    pointwise_score_and_hessian_np,
)
from run_bench import _evaluate_disjoint_split_agreement, evaluate_posterior
from samplers import (
    _bulk_ess_1d,
    _mcse_mean_1d,
    _mean_ess_1d,
    _split_rhat_1d,
    compute_cluster_cr1_wald,
    compute_coord_mean_mcse,
    run_exact_path_conjugate_gaussian,
    sample_bridge_single_pass,
)

jax.config.update("jax_enable_x64", True)


def test_mbar_self_consistency_and_gaussian_free_energy():
    """Verify MBAR solves exact self-consistency equations (< 1e-11) and recovers Gaussian log Z."""
    rng = np.random.default_rng(42)
    d = 6
    n = 100
    X = rng.normal(size=(n, d))
    theta_true = rng.normal(size=d)
    y = X @ theta_true + rng.normal(size=n)
    spec = ModelSpec(name="test_gauss", family="gaussian", prior_std=2.5, sigma_model=1.0)
    prior_prec = 1.0 / (spec.prior_std ** 2)

    etas_ref = np.array([0.05, 0.25, 1.0])
    S_k = 2000
    samples_by_state = np.empty((len(etas_ref), S_k, d))
    total_ll_by_state = np.empty((len(etas_ref), S_k))
    true_log_z = np.empty(len(etas_ref))

    XtX = X.T @ X
    Xty = X.T @ y
    y_norm2 = float(np.sum(y ** 2))
    const_ll = -0.5 * n * np.log(2.0 * np.pi)

    for k, eta in enumerate(etas_ref):
        prec = eta * XtX + prior_prec * np.eye(d)
        cov = np.linalg.inv(prec)
        mean = cov @ (eta * Xty)
        samples_by_state[k] = rng.multivariate_normal(mean, cov, size=S_k)
        ll = pointwise_loglik_np(samples_by_state[k], X, y, spec)
        total_ll_by_state[k] = np.sum(ll, axis=1)

        sign, logdet_prec = np.linalg.slogdet(prec)
        assert sign > 0
        quad = float((eta * Xty) @ cov @ (eta * Xty))
        true_log_z[k] = eta * (const_ll - 0.5 * y_norm2) + 0.5 * quad - 0.5 * logdet_prec

    sol = solve_mbar_detailed(total_ll_by_state, etas_ref, tol=1e-12)
    assert sol.converged
    assert sol.max_residual < 1e-11
    assert sol.spectral_gap > 0.0
    assert sol.min_adjacent_overlap > 0.0

    f_true = -(true_log_z - true_log_z[0])
    assert np.allclose(sol.f_k, f_true, atol=0.15)


def test_m1_poisson_d50_idx2_mbar_convergence_and_m2_interior_root():
    """M1 & M2 regression test: Poisson d=50 dataset index 2 converges to < 1e-11 and selects interior root."""
    ds = make_highdim_dataset("poisson", dim=50, dataset_idx=2)
    seed_base = 50000 + 50 * 100 + 2

    for M in (3, 5):
        etas_ref = tuple(float(x) for x in np.geomspace(0.04, 1.25, M))
        draws, etas_arr, _, diag = sample_bridge_single_pass(
            ds.X_train, ds.y_train, ds.spec, etas_ref=etas_ref, seed=seed_base + M
        )
        ll_by_state = np.stack(
            [pointwise_loglik_np(draws[k], ds.X_train, ds.y_train, ds.spec) for k in range(M)],
            axis=0,
        )
        tot_ll = np.sum(ll_by_state, axis=-1)
        sol = solve_mbar_detailed(tot_ll, etas_arr, tol=1e-12)
        assert sol.converged, f"M={M} MBAR failed to converge: residual={sol.max_residual}"
        assert sol.max_residual < 1e-11, f"M={M} residual {sol.max_residual} >= 1e-11"
        assert sol.spectral_gap > 0.0

        cal = calibrate_path_from_bridge(
            draws, etas_arr, ll_by_state, ds.X_train, ds.y_train, ds.spec,
            seed=seed_base + 10 + M, compute_loo=False, r_eff=diag.r_eff,
        )
        assert cal.mbar_converged
        assert cal.mbar_residual < 1e-11
        # Strictly inside bracketed anchor interior [0.04, 1.25] (never extrapolates to 0.020!)
        assert 0.04 <= cal.eta_psand <= 1.25
        if M == 3:
            # At d=50 with M=3, PSIS fails -> strict pre-resampling check refuses to emit draws!
            if not cal.psis_passed_psand:
                assert cal.status == "psis_failed"
                assert not cal.pass_flag
                assert cal.samples_psand is None
        if M == 5:
            # Must find reliable interior crossing (~0.11-0.16), NOT boundary 0.04!
            assert cal.eta_psand > 0.06
            assert cal.psis_passed_psand
            assert cal.pass_flag
            assert cal.status == "calibrated_interior"
            assert cal.root_eq_residual < 1e-6
            assert cal.samples_psand is not None
            assert cal.k_hat_at_psand < 0.7
            assert cal.ess_at_psand > 50.0


def test_m2_strict_interior_and_brent_root_precision():
    """Verify Brent continuous root-finding solves R(eta) == 1 accurately inside [eta_1, eta_M]."""
    ds = make_exp1_dataset("R2_heteroscedastic", dataset_idx=3, n_train=180, dim=6)
    rng = np.random.default_rng(77)
    etas_ref = np.geomspace(0.04, 1.25, 3)
    S_k = 1000
    d = ds.X_train.shape[1]
    prior_prec = 1.0 / (ds.spec.prior_std ** 2)
    XtX = ds.X_train.T @ ds.X_train
    Xty = ds.X_train.T @ ds.y_train

    samples_by_state = np.empty((3, S_k, d))
    ll_by_state = np.empty((3, S_k, ds.X_train.shape[0]))
    for k, eta in enumerate(etas_ref):
        cov = np.linalg.inv(eta * XtX + prior_prec * np.eye(d))
        mean = cov @ (eta * Xty)
        samples_by_state[k] = rng.multivariate_normal(mean, cov, size=S_k)
        ll_by_state[k] = pointwise_loglik_np(samples_by_state[k], ds.X_train, ds.y_train, ds.spec)

    # Pass an out-of-range grid [0.01, 3.0]; calibrate_path_from_bridge must restrict strictly to [0.04, 1.25]
    cal = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_by_state, ds.X_train, ds.y_train, ds.spec,
        eta_grid=np.geomspace(0.01, 3.0, 20), seed=0, compute_loo=False,
    )
    assert cal.eta_grid[0] == pytest.approx(0.04, rel=1e-12)
    assert cal.eta_grid[-1] == pytest.approx(1.25, rel=1e-12)
    assert 0.04 <= cal.eta_psand <= 1.25

    # Verify continuous Brent root satisfies Wishart-debiased R(eta_psand) == 1.0 to tight tolerance
    lw_raw = mbar_raw_log_weights(np.sum(ll_by_state, axis=-1).reshape(-1), etas_ref, cal.f_k, cal.eta_psand)
    lw_sm, _, ess_at_root = psis_smooth_log_weights(lw_raw)
    w = np.exp(lw_sm)
    s_flat = samples_by_state.reshape(-1, d)
    mu = w @ s_flat
    diff = s_flat - mu[None, :]
    cov_eta = (diff.T * w[None, :]) @ diff
    scores, w_hess, H_lik = pointwise_score_and_hessian_np(mu, ds.X_train, ds.y_train, ds.spec)
    H_tot_inv = np.linalg.inv(cal.eta_psand * H_lik + prior_prec * np.eye(d))
    J_mat = compute_score_meat_matrix(scores, w_hess, ds.X_train, H_tot_inv, cal.eta_psand, score_mode="hc2")
    cov_sand = H_tot_inv @ ((cal.eta_psand ** 2) * J_mat) @ H_tot_inv
    raw_ratio = float(np.trace(np.linalg.solve(cov_eta, cov_sand)) / d)
    debiased_ratio = raw_ratio * (ess_at_root - d - 2.0) / ess_at_root
    assert abs(debiased_ratio - 1.0) < 1e-4

    # Also verify reciprocal ratio_mode solves [(1/d) tr(cov_sand^{-1} cov_eta)]^{-1} == 1.0
    cal_rec = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_by_state, ds.X_train, ds.y_train, ds.spec,
        eta_grid=np.geomspace(0.01, 3.0, 20), seed=0, compute_loo=False,
        ratio_mode="reciprocal",
    )
    assert cal_rec.status == "calibrated_interior"
    assert cal_rec.root_eq_residual < 1e-4

    # m6: verify systematic-resampled quantiles closely match exact weighted quantiles
    q025_rs = np.quantile(cal.samples_psand, 0.025, axis=0)
    q975_rs = np.quantile(cal.samples_psand, 0.975, axis=0)
    assert np.allclose(q025_rs, cal.q025_weighted_psand, atol=0.05)
    assert np.allclose(q975_rs, cal.q975_weighted_psand, atol=0.05)


def test_m5_end_to_end_affine_invariance_100x_scaling():
    """End-to-end affine invariance test on R3 AR(1) HAC from raw (X, y) under 100x column scaling & general A."""
    ds = make_exp1_dataset("R3_correlated_ar1", dataset_idx=0, n_train=150, dim=8)
    d = ds.X_train.shape[1]
    prior_prec = 1.0 / (ds.spec.prior_std ** 2)
    P0 = prior_prec * np.eye(d, dtype=np.float64)

    # 1) Astra's exact 100x intercept scaling + 2) general dense invertible matrix A
    rng = np.random.default_rng(1234)
    A_scale = np.eye(d, dtype=np.float64)
    A_scale[0, 0] = 0.01  # X_tilde = X @ A^{-1} multiplies column 0 by 100x!
    A_dense = np.diag([0.01, 5.0, 0.2, 10.0, 0.5, 2.0, 0.1, 3.0]) + 0.15 * rng.normal(size=(d, d))

    etas_ref = np.geomspace(0.04, 1.25, 3)
    S_k = 600
    XtX = ds.X_train.T @ ds.X_train
    Xty = ds.X_train.T @ ds.y_train
    samples_orig = np.empty((3, S_k, d))
    ll_orig = np.empty((3, S_k, ds.X_train.shape[0]))
    for k, eta in enumerate(etas_ref):
        cov = np.linalg.inv(eta * XtX + P0)
        mean = cov @ (eta * Xty)
        samples_orig[k] = rng.multivariate_normal(mean, cov, size=S_k)
        ll_orig[k] = pointwise_loglik_np(samples_orig[k], ds.X_train, ds.y_train, ds.spec)

    cal_orig = calibrate_path_from_bridge(
        samples_orig, etas_ref, ll_orig, ds.X_train, ds.y_train, ds.spec,
        prior_prec_mat=P0, seed=0, compute_loo=False,
    )

    for A in (A_scale, A_dense):
        A_inv = np.linalg.inv(A)
        X_tilde = ds.X_train @ A_inv
        P0_tilde = A_inv.T @ P0 @ A_inv
        # theta_tilde = A @ theta => samples_tilde = samples @ A.T
        samples_tilde = np.einsum("ksd,ed->kse", samples_orig, A)
        ll_tilde = np.stack(
            [pointwise_loglik_np(samples_tilde[k], X_tilde, ds.y_train, ds.spec) for k in range(3)],
            axis=0,
        )
        cal_tilde = calibrate_path_from_bridge(
            samples_tilde, etas_ref, ll_tilde, X_tilde, ds.y_train, ds.spec,
            prior_prec_mat=P0_tilde, seed=0, compute_loo=False,
        )
        assert np.allclose(cal_orig.ratio_grid, cal_tilde.ratio_grid, rtol=1e-10, atol=1e-10)
        assert abs(cal_orig.eta_psand - cal_tilde.eta_psand) < 1e-10


def test_m11_psis_collapsed_weights_and_gpd_shapes():
    """M11 regression: collapsed weights NEVER return k_hat=0.0 or overflow; positive & negative shapes work."""
    for spike in (100.0, 1000.0):
        lw_spike = np.zeros(2000, dtype=np.float64)
        lw_spike[-1] = spike
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = psis_smooth_detailed(lw_spike)
        assert res.status == "degenerate_collapse"
        assert np.isinf(res.k_hat)
        assert res.ess == pytest.approx(1.0, rel=1e-6)

    # Constant weights must be distinguished cleanly from collapse
    res_const = psis_smooth_detailed(np.zeros(2000, dtype=np.float64))
    assert res_const.status == "constant"
    assert res_const.k_hat == 0.0
    assert res_const.ess == pytest.approx(2000.0)

    # Positive heavy-tailed Pareto draws (k_true = 0.8 -> unreliable k_hat > 0.5)
    rng = np.random.default_rng(2026)
    u = rng.uniform(size=4000)
    k_pos = 0.8
    x_pos = (np.power(1.0 - u, -k_pos) - 1.0) / k_pos
    res_pos = psis_smooth_detailed(np.log1p(x_pos))
    assert np.isfinite(res_pos.k_hat)
    assert 0.55 < res_pos.k_hat < 1.15
    assert res_pos.status in ("marginal", "unreliable")

    # Negative bounded-tail weights (Uniform[0, 1] weights -> true k = -1)
    w_unif = rng.uniform(0.01, 1.0, size=4000)
    res_neg = psis_smooth_detailed(np.log(w_unif))
    assert np.isfinite(res_neg.k_hat)
    assert res_neg.k_hat < 0.0
    assert res_neg.status == "ok"


def test_m11_exact_conjugate_loo_cross_check():
    """Verify MBAR PSIS-LOO closely tracks exact analytical conjugate Gaussian LOO."""
    ds = make_exp1_dataset("R0_wellspec", dataset_idx=0, n_train=80, dim=5)
    rng = np.random.default_rng(314)
    etas_ref = np.geomspace(0.04, 1.25, 3)
    S_k = 1500
    d = ds.X_train.shape[1]
    prior_prec = 1.0 / (ds.spec.prior_std ** 2)
    XtX = ds.X_train.T @ ds.X_train
    Xty = ds.X_train.T @ ds.y_train

    samples_by_state = np.empty((3, S_k, d))
    ll_by_state = np.empty((3, S_k, ds.X_train.shape[0]))
    for k, eta in enumerate(etas_ref):
        cov = np.linalg.inv(eta * XtX + prior_prec * np.eye(d))
        mean = cov @ (eta * Xty)
        samples_by_state[k] = rng.multivariate_normal(mean, cov, size=S_k)
        ll_by_state[k] = pointwise_loglik_np(samples_by_state[k], ds.X_train, ds.y_train, ds.spec)

    tot_ll = np.sum(ll_by_state, axis=-1)
    f_k = solve_mbar(tot_ll, etas_ref)
    ll_flat = ll_by_state.reshape(-1, ds.X_train.shape[0])

    for eta_test in (0.10, 0.50, 1.00):
        lw_base = mbar_raw_log_weights(tot_ll.reshape(-1), etas_ref, f_k, eta_test)
        elpd_psis, max_k_loo, k_vec = psis_loo_from_log_weights(lw_base, ll_flat, eta_test)
        elpd_exact = exact_gaussian_loo_elpd(ds.X_train, ds.y_train, ds.spec, eta_test)
        assert k_vec.shape == (ds.X_train.shape[0],)
        assert np.isclose(max_k_loo, float(np.max(k_vec)))
        assert max_k_loo < 0.7
        assert abs(elpd_psis - elpd_exact) < 0.8


def test_m3_glm_autodiff_gradient_and_hessian_consistency():
    """Verify pointwise_score_and_hessian_np matches JAX autodiff identically for Poisson & Binomial."""
    rng = np.random.default_rng(55)
    n, d = 30, 5
    X = rng.normal(size=(n, d))

    # Poisson: test BOTH normal range (|lin| < 20) AND extreme range (lin > 20 above C^2 cap)
    y_pois = rng.poisson(3.0, size=n).astype(np.float64)
    spec_p = ModelSpec(name="p", family="poisson", prior_std=1e6)
    logp_p = make_jax_logdensity("poisson", prior_std=1e6)
    prior_prec = 1.0 / (1e6 ** 2)

    for scale in (0.3, 18.0):  # scale=18.0 triggers lin > 20.0 on some rows!
        theta = rng.normal(0.0, scale, size=d)
        scores, _, H_lik = pointwise_score_and_hessian_np(theta, X, y_pois, spec_p)
        # Negative log-likelihood gradient = -grad(logp) - prior_prec * theta
        grad_jax = -np.asarray(jax.grad(logp_p)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y_pois), 1.0))
        hess_jax = -np.asarray(jax.hessian(logp_p)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y_pois), 1.0))
        grad_np = np.sum(scores, axis=0) + prior_prec * theta
        hess_np = H_lik + prior_prec * np.eye(d)
        assert np.allclose(grad_np, grad_jax, rtol=1e-9, atol=1e-9)
        assert np.allclose(hess_np, hess_jax, rtol=1e-9, atol=1e-9)

    # Binomial: test moderate and extreme linear predictors (no clipping at all)
    m_trials = 10.0
    y_bin = rng.binomial(int(m_trials), 0.5, size=n).astype(np.float64)
    spec_b = ModelSpec(name="b", family="binomial", prior_std=1e6, n_trials=m_trials)
    logp_b = make_jax_logdensity("binomial", prior_std=1e6, n_trials=m_trials)
    for scale in (0.5, 12.0):
        theta = rng.normal(0.0, scale, size=d)
        scores, _, H_lik = pointwise_score_and_hessian_np(theta, X, y_bin, spec_b)
        grad_jax = -np.asarray(jax.grad(logp_b)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y_bin), 1.0))
        hess_jax = -np.asarray(jax.hessian(logp_b)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y_bin), 1.0))
        grad_np = np.sum(scores, axis=0) + prior_prec * theta
        hess_np = H_lik + prior_prec * np.eye(d)
        assert np.allclose(grad_np, grad_jax, rtol=1e-9, atol=1e-9)
        assert np.allclose(hess_np, hess_jax, rtol=1e-9, atol=1e-9)


def test_m7_theorem2_anchor_arithmetic_and_weight_bound():
    """Verify exact Theorem 2 anchor counts (M=5 at d=25, M=6 at d=50, uncapped) and weight bound."""
    assert len(recommended_anchors(5)) == 3
    assert len(recommended_anchors(8)) == 3
    assert len(recommended_anchors(25)) == 5
    assert len(recommended_anchors(30)) == 5
    assert len(recommended_anchors(50)) == 6
    assert len(recommended_anchors(200)) > 7  # No arbitrary cap at 7

    rng = np.random.default_rng(123)
    for d in (5, 15, 30):
        etas_ref = np.array(recommended_anchors(d, eta_min=0.04, eta_max=1.25))
        M = len(etas_ref)
        S_k = 1500
        total_ll_by_state = np.empty((M, S_k))
        for k, eta in enumerate(etas_ref):
            draws = rng.normal(0.0, 1.0 / np.sqrt(eta), size=(S_k, d))
            total_ll_by_state[k] = -0.5 * np.sum(draws ** 2, axis=1)

        f_exact = 0.5 * d * np.log(etas_ref)
        f_exact -= f_exact[0]
        ll_flat = total_ll_by_state.reshape(-1)
        bound = theorem2_sup_weight_bound(d, etas_ref)

        for k in range(M - 1):
            eta_mid = float(np.sqrt(etas_ref[k] * etas_ref[k + 1]))
            log_z_ratio = 0.5 * d * (np.log(eta_mid) - np.log(etas_ref[0]))
            lw_raw = mbar_raw_log_weights(ll_flat, etas_ref, f_exact, eta_mid)
            true_ratio = M * np.exp(lw_raw + log_z_ratio)
            assert np.max(true_ratio) <= bound * 1.02


def test_m9_epilepsy_cr1_wald_and_m2_cluster_guards():
    """Verify exact Epilepsy CR1 Wald intervals and explicit cluster G>=2 / n>d guards."""
    X_ep, y_ep, subj, cols_ep, spec_ep = load_epil_dataset()
    assert X_ep.shape == (236, 6)
    assert len(np.unique(subj)) == 59

    theta_hat, cov_cr1, ci_lo, ci_hi, _ = compute_cluster_cr1_wald(X_ep, y_ep, spec_ep, subj)
    idx_trt = cols_ep.index("Trt(progabide)")
    idx_v4 = cols_ep.index("V4")
    # Match exact MASS::epil Poisson CR1 Wald intervals: Trt [-0.703, 0.009], V4 [-0.292, -0.030]
    assert round(ci_lo[idx_trt], 3) == pytest.approx(-0.703, abs=0.002)
    assert round(ci_hi[idx_trt], 3) == pytest.approx(0.009, abs=0.002)
    assert round(ci_lo[idx_v4], 3) == pytest.approx(-0.292, abs=0.002)
    assert round(ci_hi[idx_v4], 3) == pytest.approx(-0.030, abs=0.002)

    # Explicit CR1 guard for G < 2 or n <= d
    with pytest.raises(ValueError, match="G >= 2"):
        compute_score_meat_matrix(
            np.ones((10, 2)), np.ones(10), np.ones((10, 2)), np.eye(2), 1.0,
            score_mode="cluster", cluster_ids=np.zeros(10, dtype=int),
        )
    with pytest.raises(ValueError, match="n > d"):
        compute_score_meat_matrix(
            np.ones((3, 3)), np.ones(3), np.ones((3, 3)), np.eye(3), 1.0,
            score_mode="cluster", cluster_ids=np.array([0, 1, 2]),
        )


def test_hac_and_cluster_sandwich_accuracy():
    """Verify Bartlett HAC with corrected 4*rho^2/(1-rho^2)^2 recovers AR(1) LRV and cluster inflation."""
    rng = np.random.default_rng(99)
    n = 4000
    rho = 0.7
    eps = np.empty(n)
    eps[0] = rng.normal()
    for t in range(1, n):
        eps[t] = rho * eps[t - 1] + np.sqrt(1.0 - rho ** 2) * rng.normal()
    X = np.ones((n, 1))
    scores = eps[:, None]
    w_hess = np.ones(n)
    H_inv = np.array([[1.0 / n]])
    J_hc2 = compute_score_meat_matrix(scores, w_hess, X, H_inv, eta=1.0, score_mode="hc2")[0, 0] / n
    J_hac = compute_score_meat_matrix(scores, w_hess, X, H_inv, eta=1.0, score_mode="hac")[0, 0] / n
    true_lrv = (1.0 + rho) / (1.0 - rho)
    assert abs(J_hc2 - 1.0) < 0.2
    assert abs(J_hac - true_lrv) / true_lrv < 0.20

    G, m = 100, 4
    c_vals = rng.normal(size=G)
    scores_c = np.repeat(c_vals, m)[:, None]
    c_ids = np.repeat(np.arange(G), m)
    X_c = np.ones((G * m, 1))
    w_c = np.ones(G * m)
    H_c_inv = np.array([[1.0 / (G * m)]])
    J_cl = compute_score_meat_matrix(scores_c, w_c, X_c, H_c_inv, eta=1.0, score_mode="cluster", cluster_ids=c_ids)[0, 0]
    J_iid = float(np.sum(scores_c ** 2))
    assert abs((J_cl / J_iid) - m) < 0.25

    X_bo, y_bo, _, spec_bo = load_boston_dataset()
    assert X_bo.shape == (506, 14)
    assert np.all(np.isfinite(pointwise_loglik_np(np.zeros((2, 14)), X_bo, y_bo, spec_bo)))


def test_r2_major1_continuous_hac_and_strict_pass_policy():
    """R2 Major 1: Continuous Bartlett HAC removes jump discontinuity on Astra's rng(5) counterexample."""
    rng = np.random.default_rng(5)
    n = 24
    X = np.column_stack([np.ones(n, dtype=np.float64), rng.normal(size=n)])
    y = 0.21574483843999429 * np.cumsum(rng.normal(size=n))
    # Prior precision 8*I => prior_std = 1 / sqrt(8)
    spec = ModelSpec(name="hac_cont", family="gaussian", prior_std=1.0 / np.sqrt(8.0), sigma_model=1.0, score_mode="hac")
    P0 = 8.0 * np.eye(2, dtype=np.float64)

    # 1. Exact path must be strictly continuous across old jump point eta = 0.98663765
    def exact_R(eta_v: float) -> float:
        H_tot = eta_v * (X.T @ X) + P0
        C_eta = np.linalg.inv(H_tot)
        mu_eta = C_eta @ (eta_v * (X.T @ y))
        scores, w_hess, _ = pointwise_score_and_hessian_np(mu_eta, X, y, spec)
        J = compute_score_meat_matrix(scores, w_hess, X, C_eta, eta_v, score_mode="hac")
        cov_sand = C_eta @ ((eta_v ** 2) * J) @ C_eta
        r, ok = safe_calibration_ratio(C_eta, cov_sand)
        assert ok
        return r

    r_left = exact_R(0.9866375)
    r_right = exact_R(0.9866378)
    assert abs(r_right - r_left) < 1e-5, f"Discontinuity detected: left={r_left}, right={r_right}"

    # 2. Exact conjugate path hits |R(eta_hat) - 1| < 1e-8
    _, eta_ex, _, st_ex, rres_ex = run_exact_path_conjugate_gaussian(X, y, spec, eta_bounds=(0.04, 1.25), seed=0)
    assert st_ex == "calibrated_interior"
    assert rres_ex < 1e-8
    assert abs(exact_R(eta_ex) - 1.0) < 1e-8

    # 3. Actual bridge with 6,000 independent conjugate draws/anchor, seed 1492 hits |R(eta_hat) - 1| < 1e-8
    rng_b = np.random.default_rng(1492)
    etas_ref = np.geomspace(0.04, 1.25, 3)
    S_k = 6000
    samples_by_state = np.empty((3, S_k, 2), dtype=np.float64)
    ll_by_state = np.empty((3, S_k, n), dtype=np.float64)
    for k, eta_k in enumerate(etas_ref):
        C_k = np.linalg.inv(eta_k * (X.T @ X) + P0)
        mu_k = C_k @ (eta_k * (X.T @ y))
        samples_by_state[k] = rng_b.multivariate_normal(mu_k, C_k, size=S_k)
        ll_by_state[k] = pointwise_loglik_np(samples_by_state[k], X, y, spec)

    cal = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_by_state, X, y, spec, seed=1492, compute_loo=False,
    )
    assert cal.mbar_converged
    assert cal.psis_passed_psand
    assert cal.pass_flag
    assert cal.status == "calibrated_interior"
    assert cal.root_eq_residual < 1e-8
    assert cal.samples_psand is not None

    # 4. solve_mbar raises RuntimeError if MBAR solver fails to converge
    with pytest.raises(RuntimeError, match="failed to converge"):
        solve_mbar(np.array([[np.nan, 0.0], [0.0, 0.0]]), np.array([0.04, 1.25]))


def test_r2_major2_hac_psd_floor_rank1_shear_congruence():
    """R2 Major 2: Active HAC PSD floor satisfies exact congruence J_tilde = A^{-T} J A^{-1} under shear."""
    X = np.vstack([np.tile([1.0, 2.0], (16, 1)), np.tile([2.0, -1.0], (16, 1))])
    resid = np.concatenate([np.tile([1.0, -1.0], 8), np.zeros(16)])
    P0 = np.eye(2, dtype=np.float64)
    A = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    A_inv = np.linalg.inv(A)
    X_tilde = X @ A_inv
    P0_tilde = A_inv.T @ P0 @ A_inv

    H_orig = X.T @ X + P0
    H_inv_orig = np.linalg.inv(H_orig)
    H_tilde = X_tilde.T @ X_tilde + P0_tilde
    H_inv_tilde = np.linalg.inv(H_tilde)

    scores_orig = resid[:, None] * X
    scores_tilde = resid[:, None] * X_tilde
    w_hess = np.ones(X.shape[0], dtype=np.float64)

    # 1. Exact Astra counterexample at bandwidth B=3: all four transformed meat entries == 1.06579
    J_o3 = compute_score_meat_matrix(scores_orig, w_hess, X, H_inv_orig, eta=1.0, score_mode="hac", hac_bandwidth=3)
    J_t3 = compute_score_meat_matrix(scores_tilde, w_hess, X_tilde, H_inv_tilde, eta=1.0, score_mode="hac", hac_bandwidth=3)
    assert np.allclose(J_t3, A_inv.T @ J_o3 @ A_inv, rtol=1e-12, atol=1e-12)
    assert np.allclose(J_t3, np.full((2, 2), 1.0657894736842106), atol=1e-5)

    r_o3, ok_o3 = safe_calibration_ratio(H_inv_orig, H_inv_orig @ J_o3 @ H_inv_orig)
    r_t3, ok_t3 = safe_calibration_ratio(H_inv_tilde, H_inv_tilde @ J_t3 @ H_inv_tilde)
    assert ok_o3 and ok_t3
    assert abs(r_o3 - r_t3) < 1e-10

    # 2. Automatic continuous bandwidth also preserves exact congruence & ratio invariance
    J_oa = compute_score_meat_matrix(scores_orig, w_hess, X, H_inv_orig, eta=1.0, score_mode="hac")
    J_ta = compute_score_meat_matrix(scores_tilde, w_hess, X_tilde, H_inv_tilde, eta=1.0, score_mode="hac")
    assert np.allclose(J_ta, A_inv.T @ J_oa @ A_inv, rtol=1e-12, atol=1e-12)
    r_oa, ok_oa = safe_calibration_ratio(H_inv_orig, H_inv_orig @ J_oa @ H_inv_orig)
    r_ta, ok_ta = safe_calibration_ratio(H_inv_tilde, H_inv_tilde @ J_ta @ H_inv_tilde)
    assert ok_oa and ok_ta
    assert abs(r_oa - r_ta) < 1e-10

    # 3. Singular covariance must be rejected explicitly (no Euclidean pinv fallback)
    cov_sing = np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    r_s, ok_s = safe_calibration_ratio(cov_sing, np.eye(2))
    assert not ok_s and np.isnan(r_s)


def test_r2_major4_singular_covariance_joint_coverage_false():
    """R2 Major 4: Rank-deficient resampled covariance (33 distinct draws in d=50) returns joint_valid=0, cov=0."""
    rng = np.random.default_rng(2026)
    d = 50
    uniq_pts = rng.normal(0.0, 1.0, size=(33, d))
    idx = rng.integers(0, 33, size=2000)
    samples_rank32 = uniq_pts[idx]
    theta_target = rng.normal(0.0, 1.0, size=d)

    cov = np.cov(samples_rank32, rowvar=False)
    d2, valid = safe_mahalanobis_sq(theta_target - np.mean(samples_rank32, axis=0), cov)
    assert not valid
    assert np.isnan(d2)

    ev = evaluate_posterior(samples_rank32, theta_target)
    assert ev["joint_valid"] == 0
    assert ev["cov95_joint"] == 0.0

    _, aj, _, jv = _evaluate_disjoint_split_agreement(samples_rank32, theta_target)
    assert jv == 0
    assert aj == 0.0


def test_r2_minor1_vehtari2021_rank_rhat_ess_stuck_chains():
    """R2 Minor 1: Rank-normalized folded split-Rhat and bulk ESS catch stuck chains and scale mismatch."""
    # Two constant chains stuck at 0 and 10 (100 draws each) -> Rhat = inf, ESS = 0
    stuck = np.vstack([np.zeros(100, dtype=np.float64), np.full(100, 10.0, dtype=np.float64)])
    assert np.isinf(_split_rhat_1d(stuck))
    assert _bulk_ess_1d(stuck) == 0.0

    # Same mean 0, different scales (SD 1 vs SD 10) -> folded split-Rhat catches it!
    rng = np.random.default_rng(11)
    scale_mismatch = np.vstack([rng.normal(0.0, 1.0, size=400), rng.normal(0.0, 10.0, size=400)])
    assert _split_rhat_1d(scale_mismatch) > 1.3

    # Well-mixed independent chains -> Rhat ~ 1, high bulk ESS
    good = rng.normal(0.0, 1.0, size=(4, 500))
    assert _split_rhat_1d(good) < 1.02
    assert _bulk_ess_1d(good) > 1500.0


def test_r2_minor3_poisson_exact_join_z20():
    """R2 Minor 3: JAX grad & Hessian match analytical Poisson derivatives at exact join z == 20.0."""
    c = POISSON_LIN_CAP
    X = np.array([[1.0, 0.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
    theta = np.array([c, 2.0], dtype=np.float64)  # X @ theta = [20.0, 18.0, 22.0] (exact join at row 0!)
    y = np.array([5.0, 3.0, 7.0], dtype=np.float64)
    spec = ModelSpec(name="p_join", family="poisson", prior_std=1e6)
    logp = make_jax_logdensity("poisson", prior_std=1e6)
    prior_prec = 1.0 / (1e6 ** 2)

    scores, w_hess, H_lik = pointwise_score_and_hessian_np(theta, X, y, spec)
    assert w_hess[0] == pytest.approx(np.exp(c), rel=1e-12)

    grad_jax = -np.asarray(jax.grad(logp)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y), 1.0))
    hess_jax = -np.asarray(jax.hessian(logp)(jnp.asarray(theta), jnp.asarray(X), jnp.asarray(y), 1.0))
    grad_np = np.sum(scores, axis=0) + prior_prec * theta
    hess_np = H_lik + prior_prec * np.eye(2)
    assert np.allclose(grad_np, grad_jax, rtol=1e-10, atol=1e-10)
    assert np.allclose(hess_np, hess_jax, rtol=1e-10, atol=1e-10)


def test_r3_major1_unconverged_root_and_boundary_return_policy():
    """R3 Major 1a: Failed interior root and boundary saturation return samples_psand=None by default."""
    # Exact Astra R3 counterexample: 24 alternating responses +-a, intercept-only Gaussian, unit prior & noise
    a = 2.7035866955822536
    X = np.ones((24, 1), dtype=np.float64)
    y = np.tile(np.array([-a, a], dtype=np.float64), 12)
    spec = ModelSpec(name="r3_unconv", family="gaussian", prior_std=1.0, sigma_model=1.0, score_mode="hc2")
    etas_ref = np.geomspace(0.04, 1.25, 3)

    rng = np.random.default_rng(1)
    samples_by_state = np.empty((3, 30, 1), dtype=np.float64)
    ll_by_state = np.empty((3, 30, 24), dtype=np.float64)
    for k, eta in enumerate(etas_ref):
        samples_by_state[k] = rng.normal(size=(30, 1)) / np.sqrt(1.0 + 24.0 * eta)
        ll_by_state[k] = pointwise_loglik_np(samples_by_state[k], X, y, spec)

    # Default policy (with raw mode matching the exact counterexample): strict pass_flag gating -> samples_psand MUST be None!
    cal = calibrate_path_from_bridge(samples_by_state, etas_ref, ll_by_state, X, y, spec, ratio_mode="raw")
    assert cal.status == "unconverged_root"
    assert cal.pass_flag is False
    assert cal.root_eq_residual > 1e-4
    assert cal.samples_psand is None

    # Even resample_on_boundary=True must NOT emit draws on unconverged_root
    cal_b = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_by_state, X, y, spec, resample_on_boundary=True, ratio_mode="raw"
    )
    assert cal_b.status == "unconverged_root"
    assert cal_b.pass_flag is False
    assert cal_b.samples_psand is None

    # Explicit diagnostic override emits draws
    cal_f = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_by_state, X, y, spec, resample_on_failure=True, ratio_mode="raw"
    )
    assert cal_f.status == "unconverged_root"
    assert cal_f.pass_flag is False
    assert cal_f.samples_psand is not None and cal_f.samples_psand.shape == (2000, 1)

    # Boundary saturation case (huge residual variance -> boundary_low):
    # default returns None; resample_on_boundary=True explicitly opts into boundary draws.
    y_huge = np.tile(np.array([-20.0, 20.0], dtype=np.float64), 12)
    ll_huge = np.stack([pointwise_loglik_np(samples_by_state[k], X, y_huge, spec) for k in range(3)], axis=0)
    cal_lo_default = calibrate_path_from_bridge(samples_by_state, etas_ref, ll_huge, X, y_huge, spec)
    assert cal_lo_default.status == "boundary_low"
    assert cal_lo_default.pass_flag is False
    assert cal_lo_default.samples_psand is None

    cal_lo_opt = calibrate_path_from_bridge(
        samples_by_state, etas_ref, ll_huge, X, y_huge, spec, resample_on_boundary=True
    )
    assert cal_lo_opt.status == "boundary_low"
    assert cal_lo_opt.pass_flag is False
    assert cal_lo_opt.samples_psand is not None


def test_r3_major1_nonfinite_mbar_input_no_linalg_error():
    """R3 Major 1b: 3-anchor input with one NaN log-likelihood returns mbar_failed cleanly without LinAlgError."""
    rng = np.random.default_rng(7)
    n, d = 20, 2
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = rng.normal(size=n)
    spec = ModelSpec(name="r3_nan", family="gaussian", prior_std=2.5, sigma_model=1.0, score_mode="hc2")
    etas_ref = np.geomspace(0.04, 1.25, 3)

    samples_by_state = rng.normal(size=(3, 40, d))
    ll_by_state = np.stack([pointwise_loglik_np(samples_by_state[k], X, y, spec) for k in range(3)], axis=0)
    ll_by_state[1, 5, 3] = np.nan

    # Direct solve_mbar_detailed must return converged=False without raising LinAlgError
    sol = solve_mbar_detailed(np.sum(ll_by_state, axis=-1), etas_ref)
    assert sol.converged is False
    assert not np.isfinite(sol.max_residual)

    # Full path calibration (with and without LOO) must return mbar_failed, pass_flag=False, samples_psand=None
    for compute_loo in (False, True):
        cal = calibrate_path_from_bridge(
            samples_by_state, etas_ref, ll_by_state, X, y, spec, compute_loo=compute_loo
        )
        assert cal.status == "mbar_failed"
        assert cal.mbar_converged is False
        assert cal.pass_flag is False
        assert cal.samples_psand is None
        assert cal.samples_loo is None


def test_r3_minor2_arviz_reference_bulk_ess_and_scale_invariance():
    """R3 Minor 2a: Reference Vehtari/ArviZ bulk ESS matches 6602.06 on AR(1) phi=-0.6 and survives 1e-16 scaling."""
    rng = np.random.default_rng(123)
    eps = rng.normal(size=(4, 500))
    chains = np.zeros((4, 500), dtype=np.float64)
    chains[:, 0] = eps[:, 0]
    for t in range(1, 500):
        chains[:, t] = -0.6 * chains[:, t - 1] + eps[:, t]

    ess_bulk = _bulk_ess_1d(chains)
    rhat = _split_rhat_1d(chains)
    # Matches ArviZ v0.22.0 reference 6602.06 to < 1e-2 without capping at N_draws = 2000
    assert ess_bulk == pytest.approx(6602.06, abs=1e-2)
    assert np.isfinite(rhat) and rhat < 1.02

    # Scale-independent degeneracy check: scaling by 1e-16 preserves Rhat and bulk ESS identically!
    chains_tiny = chains * 1e-16
    assert _bulk_ess_1d(chains_tiny) == pytest.approx(ess_bulk, rel=1e-12, abs=1e-9)
    assert _split_rhat_1d(chains_tiny) == pytest.approx(rhat, rel=1e-12, abs=1e-12)


def test_r3_minor2_mean_specific_mcse_original_draws():
    """R3 Minor 2b: Mean-specific MCSE uses original-draw LRV (distinct from rank-normalized bulk ESS) and scales equivariantly."""
    rng = np.random.default_rng(42)
    # Heavy-tailed skewed draws (exp of positively autocorrelated AR(1)): original-draw mean ESS differs from rank bulk ESS
    eps = rng.normal(size=(4, 500))
    ar = np.zeros((4, 500), dtype=np.float64)
    ar[:, 0] = eps[:, 0]
    for t in range(1, 500):
        ar[:, t] = 0.7 * ar[:, t - 1] + np.sqrt(1.0 - 0.7 ** 2) * eps[:, t]
    skewed = np.exp(1.5 * ar)

    ess_bulk = _bulk_ess_1d(skewed)
    ess_mean = _mean_ess_1d(skewed)
    mcse_mean = _mcse_mean_1d(skewed)
    assert ess_bulk > 0.0 and ess_mean > 0.0
    assert abs(ess_mean - ess_bulk) / ess_bulk > 0.05  # Distinct from rank-normalized bulk ESS
    assert np.isfinite(mcse_mean) and mcse_mean > 0.0

    # Strict linear equivariance of mean MCSE under 1e-16 rescaling
    mcse_tiny = _mcse_mean_1d(skewed * 1e-16)
    assert mcse_tiny == pytest.approx(mcse_mean * 1e-16, rel=1e-12)

    # 3D helper matches 1D coordinate-wise
    draws_3d = np.stack([ar, skewed], axis=-1)
    mcse_vec = compute_coord_mean_mcse(draws_3d)
    assert mcse_vec.shape == (2,)
    assert mcse_vec[0] == pytest.approx(_mcse_mean_1d(ar), rel=1e-12)
    assert mcse_vec[1] == pytest.approx(mcse_mean, rel=1e-12)


def test_bulk_ess_terminal_lag_and_odd_split():
    chains = np.random.default_rng(123).normal(size=(4, 12)) + np.arange(4)[:, None]
    assert _bulk_ess_1d(chains) == pytest.approx(17.62308235)
    odd = np.insert(chains, 6, 1000.0, axis=1)
    assert _bulk_ess_1d(odd) == pytest.approx(_bulk_ess_1d(chains))


@pytest.mark.parametrize("endpoint, status", [(0, "boundary_low"), (-1, "boundary_high")])
def test_root_on_outer_anchor_withholds_draws(monkeypatch, endpoint, status):
    import mbar_bridge

    X = np.ones((24, 1))
    y = np.tile([-1.0, 1.0], 12)
    spec = ModelSpec(name="endpoint", family="gaussian", prior_std=1.0, sigma_model=1.0, score_mode="hc2")
    etas = np.geomspace(0.04, 1.25, 3)
    samples = np.random.default_rng(1).normal(size=(3, 100, 1))
    ll = np.stack([pointwise_loglik_np(draws, X, y, spec) for draws in samples])
    # Make the ratio cross exactly at the chosen anchor, including the final recheck.
    ratios = iter([1.0 + eta - etas[endpoint] for eta in etas] + [1.0])
    monkeypatch.setattr(mbar_bridge, "safe_calibration_ratio", lambda *args, **kwargs: (next(ratios), True))
    result = calibrate_path_from_bridge(samples, etas, ll, X, y, spec, eta_grid=etas, compute_loo=False)
    assert result.status == status
    assert not result.pass_flag
    assert result.samples_psand is None
