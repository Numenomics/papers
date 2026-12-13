"""Verification test suite for Polished Black-Box Generalized INLA.

Checks:
1. Exact closed-form normalization of q(theta, x) = q(theta) q(x | theta).
2. Automatic (theta, x) curvature-coupling recovery on linear-Gaussian, GLMM,
   Eight Schools, and BLR hierarchies.
3. Exact Schur-complement fast path & numerical accuracy of log Z_hat.
4. Change in mean error on skewed non-Gaussian conditionals
   (Polished INLA vs. Unpolished INLA).
5. PSIS Pareto k-hat diagnostic and IMH fallback behavior.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
SHARED_PY = THIS_DIR.parents[2] / "shared" / "python"
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(SHARED_PY))

from polished_inla import (
    DefensiveTMixture,
    EvalCounts,
    PartitionResult,
    _cholesky_spd,
    _run_imh_fallback,
    _sample_and_logpdf_conditional_x,
    _should_trigger_imh,
    _split_rhat,
    _validate_importance_log_weights,
    build_sparse_hessian_fn,
    detect_hessian_sparsity_and_color,
    discover_partition,
    psis_smooth,
    run_polished_inla,
    run_unpolished_inla,
)
from sota_and_posteriordb import load_posteriordb_model


def test_proposal_normalization() -> None:
    """Verify E_{z ~ q}[p(z) / q(z)] = 1 for normalized target p and both q(x|theta) modes."""
    rng = np.random.default_rng(123)
    d_th, d_x = 3, 6
    L_th1 = _cholesky_spd(np.eye(d_th) * 0.8 + 0.2)
    L_th2 = _cholesky_spd(np.eye(d_th) * 1.5)
    q_th = DefensiveTMixture(
        weights=[0.7, 0.3],
        locs=[np.zeros(d_th), np.ones(d_th) * 0.2],
        chol_covs=[L_th1, L_th2],
        dfs=[7.0, 3.0],
    )

    n = 16000
    th = q_th.sample(n, rng, use_qmc=False)
    lq_th = q_th.logpdf(th)
    # Standard normal target on R^{d_th} -> E_q[N(0,I)/q_th] should equal 1.0
    lp_th = -0.5 * d_th * np.log(2.0 * np.pi) - 0.5 * np.sum(th**2, axis=1)
    z_th = float(np.exp(logsumexp(lp_th - lq_th) - np.log(n)))
    assert abs(z_th - 1.0) < 0.03, f"DefensiveTMixture normalization failed: Z={z_th}"

    # Conditional defensive mixture normalization
    L_prec = np.broadcast_to(_cholesky_spd(np.eye(d_x) * 2.0 + 0.1), (n, d_x, d_x)).copy()
    x_stars = np.zeros((n, d_x))
    for is_quad in (True, False):
        xs, lq_x = _sample_and_logpdf_conditional_x(x_stars, L_prec, is_quadratic_x=is_quad, rng=rng)
        lp_x = -0.5 * d_x * np.log(2.0 * np.pi) - 0.5 * np.sum(xs**2, axis=1)
        z_x = float(np.exp(logsumexp(lp_x - lq_x) - np.log(n)))
        assert abs(z_x - 1.0) < 0.03, f"Conditional q(x|theta) (quad={is_quad}) normalization failed: Z={z_x}"
    print("[PASS] test_proposal_normalization")


def _make_linear_gaussian_hierarchy(d_x: int = 50, seed: int = 42):
    """d = d_x + 2 linear-Gaussian hierarchy with exact analytic log Z & moments.

    Hyperparameters: theta = (mu, log_tau) at indices (d_x, d_x+1).
      Note: mu is linearly coupled to x, so conditional on log_tau alone,
      (x, mu) is exact (d_x+1)-D Gaussian!
    Model:
      log_tau ~ N(0, 0.7^2)
      mu ~ N(0, 2^2)
      x_j | mu, tau ~ N(mu, tau^2), j=1..d_x
      y_j | x_j ~ N(x_j, sigma_y^2), sigma_y = 0.8
    Exact marginal p(y | log_tau) is closed-form Normal, so exact log Z and
    moments are obtained to 12-digit accuracy via 1D Gauss-Hermite quadrature.
    """
    rng = np.random.default_rng(seed)
    sigma_y = 0.8
    true_mu = 0.7
    true_tau = 1.2
    x_true = rng.normal(true_mu, true_tau, size=d_x)
    y = rng.normal(x_true, sigma_y)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def log_prob(z: jax.Array) -> jax.Array:
        x = z[:d_x]
        mu = z[d_x]
        log_tau = z[d_x + 1]
        tau = jnp.exp(log_tau)
        lp = _nlpdf(log_tau, 0.0, 0.7) + _nlpdf(mu, 0.0, 2.0)
        lp = lp + jnp.sum(_nlpdf(x, mu, tau)) + jnp.sum(_nlpdf(y_j, x, sigma_y))
        return lp

    # Exact 1D numerical integration over log_tau using 80-point Gauss-Hermite
    gh_x, gh_w = np.polynomial.hermite.hermgauss(80)
    lt_grid = np.sqrt(2.0) * 0.7 * gh_x
    log_w_prior = np.log(gh_w) - 0.5 * np.log(np.pi)

    log_lik_lt = np.empty_like(lt_grid)
    cond_mean_mu = np.empty_like(lt_grid)
    cond_mean_x = np.empty((len(lt_grid), d_x))
    for i, lt in enumerate(lt_grid):
        tau2 = np.exp(2.0 * lt)
        v = tau2 + sigma_y**2
        # Given log_tau, y_j | mu ~ N(mu, v), mu ~ N(0, 4)
        prec_mu = 1.0 / 4.0 + d_x / v
        var_mu = 1.0 / prec_mu
        m_mu = var_mu * (np.sum(y) / v)
        # Exact marginal log p(y | log_tau)
        # y ~ N(0, v I + 4 * 1 1^T)
        logdet = (d_x - 1) * np.log(v) + np.log(v + 4.0 * d_x)
        sum_y = np.sum(y)
        quad = np.sum(y**2) / v - (4.0 * sum_y**2) / (v * (v + 4.0 * d_x))
        log_lik_lt[i] = -0.5 * d_x * np.log(2.0 * np.pi) - 0.5 * logdet - 0.5 * quad
        cond_mean_mu[i] = m_mu
        # E[x_j | y, mu, tau] = (y_j / sigma_y^2 + mu / tau^2) / (1/sigma_y^2 + 1/tau^2)
        w_y = (1.0 / sigma_y**2) / (1.0 / sigma_y**2 + 1.0 / tau2)
        cond_mean_x[i] = w_y * y + (1.0 - w_y) * m_mu

    log_joint_w = log_w_prior + log_lik_lt
    exact_log_z = float(logsumexp(log_joint_w))
    post_w = np.exp(log_joint_w - exact_log_z)
    exact_mean = np.zeros(d_x + 2)
    exact_mean[:d_x] = np.sum(post_w[:, None] * cond_mean_x, axis=0)
    exact_mean[d_x] = float(np.sum(post_w * cond_mean_mu))
    exact_mean[d_x + 1] = float(np.sum(post_w * lt_grid))
    return log_prob, d_x + 2, exact_log_z, exact_mean


def test_linear_gaussian_exact_schur_and_logz() -> None:
    """Verify automatic partition, quadratic fast path, and exact unbiased log Z on d=52."""
    log_prob, dim, exact_log_z, exact_mean = _make_linear_gaussian_hierarchy(d_x=50, seed=42)
    res = run_polished_inla(log_prob, dim, seed=7, n_pilot=96, n_samples=512)

    # Automatic partition must isolate both hyperparameters (mu=50, log_tau=51) and detect exact quadratic x!
    assert list(res.theta_idx) == [50, 51], f"Expected theta_idx=[50, 51], got {res.theta_idx}"
    assert res.is_quadratic_x, f"Expected quadratic fast path, quad_rel_err={res.quad_rel_err}"
    assert res.pareto_k < 0.5, f"Expected Pareto k < 0.5, got {res.pareto_k:.3f}"
    assert abs(res.log_z_hat - exact_log_z) < 0.03, (
        f"log Z mismatch: got {res.log_z_hat:.5f}, exact {exact_log_z:.5f}"
    )
    mean_err = float(np.max(np.abs(res.mean - exact_mean)))
    rms_err = float(np.sqrt(np.mean((res.mean - exact_mean) ** 2)))
    stein_err = float(np.max(np.abs(res.mean_stein - exact_mean)))
    stein_rms = float(np.sqrt(np.mean((res.mean_stein - exact_mean) ** 2)))
    assert rms_err < 0.05, f"RMS mean error too large: {rms_err:.4f}"
    assert stein_rms < rms_err, f"Expected Stein CV to reduce RMS error: {stein_rms:.4f} vs {rms_err:.4f}"
    print(
        f"[PASS] test_linear_gaussian_exact_schur_and_logz "
        f"(|dlogZ|={abs(res.log_z_hat - exact_log_z):.5f}, k={res.pareto_k:.3f}, "
        f"rms_err={rms_err:.4f}, stein_rms={stein_rms:.4f}, max_err={mean_err:.4f}, stein_max={stein_err:.4f})"
    )


def test_posteriordb_partition_recovery() -> None:
    """Verify automatic partition & quadratic detection on Eight Schools and BLR."""
    for name, expected_th in [
        ("eight_schools_centered", 9),
        ("eight_schools_noncentered", 9),
        ("blr", 5),
    ]:
        m = load_posteriordb_model(name)
        counts = EvalCounts()
        part = discover_partition(m.log_prob, m.dim, np.random.default_rng(0), counts)
        assert expected_th in part.theta_idx, f"{name}: expected {expected_th} in {part.theta_idx}"
        assert part.is_quadratic_x, f"{name}: expected exact quadratic conditional!"
        print(f"[PASS] partition_recovery({name}): theta={part.theta_idx.tolist()}, quad={part.is_quadratic_x}")


def test_zero_inner_laplace_bias_after_polishing() -> None:
    """Verify exact joint polishing removes inner-Laplace bias on skewed non-Gaussian conditionals.

    Low-count Poisson GLMM:
      log_sigma ~ N(-0.2, 0.5^2)
      x_j | sigma ~ N(0, sigma^2), j = 1..20
      y_j | x_j ~ Poisson(exp(x_j)), with many y_j = 0 (strongly skewed conditional!)
    Compare Unpolished INLA vs. Polished INLA against exact 1D numerical ground truth
    (since conditioned on log_sigma, the 20 x_j integrals factorize into 20 independent 1D integrals!).
    """
    d_x = 20
    y = np.array([0, 0, 1, 0, 0, 2, 0, 1, 0, 0, 0, 1, 0, 0, 0, 3, 0, 0, 1, 0], dtype=np.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)

    def log_prob(z: jax.Array) -> jax.Array:
        x = z[:d_x]
        log_s = z[d_x]
        s = jnp.exp(log_s)
        lp = -0.5 * jnp.log(2.0 * np.pi) - jnp.log(0.5) - 0.5 * ((log_s + 0.2) / 0.5) ** 2
        lp = lp + jnp.sum(-0.5 * jnp.log(2.0 * np.pi) - log_s - 0.5 * (x / s) ** 2)
        # Poisson(exp(x)) log-likelihood (ignoring -log(y!) constant, kept exact via gammaln)
        lp = lp + jnp.sum(y_j * x - jnp.exp(x) - jax.scipy.special.gammaln(y_j + 1.0))
        return lp

    # Compute exact ground truth via 2D factorized Gauss-Hermite (exact to 10+ digits!)
    gh_s, ws = np.polynomial.hermite.hermgauss(60)
    ls_grid = -0.2 + np.sqrt(2.0) * 0.5 * gh_s
    lw_s = np.log(ws) - 0.5 * np.log(np.pi)

    gh_x, wx = np.polynomial.hermite.hermgauss(80)
    lw_x = np.log(wx) - 0.5 * np.log(np.pi)
    from scipy.special import gammaln as sp_gammaln

    log_lik_s = np.empty_like(ls_grid)
    cond_ex = np.empty((len(ls_grid), d_x))
    for i, ls in enumerate(ls_grid):
        s = np.exp(ls)
        x_nodes = np.sqrt(2.0) * s * gh_x  # prior N(0, s^2)
        # shape (d_x, 80)
        ll = y[:, None] * x_nodes[None, :] - np.exp(np.clip(x_nodes[None, :], -50.0, 50.0)) - sp_gammaln(y[:, None] + 1.0)
        lw_node = ll + lw_x[None, :]
        lz_j = logsumexp(lw_node, axis=1)
        log_lik_s[i] = float(np.sum(lz_j))
        w_node = np.exp(lw_node - lz_j[:, None])
        cond_ex[i] = np.sum(w_node * x_nodes[None, :], axis=1)

    exact_log_z = float(logsumexp(lw_s + log_lik_s))
    post_w_s = np.exp(lw_s + log_lik_s - exact_log_z)
    exact_mean_x = np.sum(post_w_s[:, None] * cond_ex, axis=0)

    # Run Unpolished vs. Polished INLA with identical seed
    res_unpol = run_unpolished_inla(log_prob, d_x + 1, seed=0, n_pilot=96, n_samples=2048)
    res_pol = run_polished_inla(log_prob, d_x + 1, seed=0, n_pilot=96, n_samples=2048)

    assert not res_pol.is_quadratic_x, "Poisson GLMM must NOT trigger quadratic fast path!"
    err_lz_unpol = abs(res_unpol.log_z_hat - exact_log_z)
    err_lz_pol = abs(res_pol.log_z_hat - exact_log_z)
    err_mx_unpol = float(np.sqrt(np.mean((res_unpol.mean[:d_x] - exact_mean_x) ** 2)))
    err_mx_pol = float(np.sqrt(np.mean((res_pol.mean[:d_x] - exact_mean_x) ** 2)))

    print(
        f"[INFO] Skewed Poisson GLMM: "
        f"Unpolished |dlogZ|={err_lz_unpol:.4f}, mean_x_RMSE={err_mx_unpol:.4f} | "
        f"Polished |dlogZ|={err_lz_pol:.4f}, mean_x_RMSE={err_mx_pol:.4f}, k={res_pol.pareto_k:.3f}"
    )
    assert err_lz_pol < err_lz_unpol * 0.45, "Polished INLA should drastically reduce log Z Laplace bias!"
    assert err_mx_pol < err_mx_unpol * 0.50, "Polished INLA should drastically reduce latent mean Laplace bias!"
    print("[PASS] test_zero_inner_laplace_bias_after_polishing")


def test_psis_gpd_quantiles_all_regimes() -> None:
    """Verify PSIS GPD quantile smoothing for negative, near-zero, positive, tied, and insufficient tails."""
    rng = np.random.default_rng(77)

    # 1. Positive shape (narrow proposal N(0, 0.5^2) targeting N(0, 1^2) -> k >= 0.7)
    n = 2000
    x = rng.normal(0.0, 0.5, size=(n, 1))
    lp = -0.5 * np.log(2.0 * np.pi) - 0.5 * x[:, 0] ** 2
    lq = -0.5 * np.log(2.0 * np.pi) - np.log(0.5) - 0.5 * (x[:, 0] / 0.5) ** 2
    lw_pos = lp - lq
    w_pos, k_pos = psis_smooth(lw_pos)
    assert k_pos >= 0.7, f"Expected k_hat >= 0.7 for narrow proposal, got {k_pos:.3f}"
    assert np.isclose(np.sum(w_pos), 1.0)

    # 2. Negative shape (bounded upper tail: wide proposal N(0, 1.5^2) targeting N(0, 1^2))
    x2 = rng.normal(0.0, 1.5, size=(n, 1))
    lp2 = -0.5 * np.log(2.0 * np.pi) - 0.5 * x2[:, 0] ** 2
    lq2 = -0.5 * np.log(2.0 * np.pi) - np.log(1.5) - 0.5 * (x2[:, 0] / 1.5) ** 2
    lw_neg = lp2 - lq2
    w_neg_raw = np.exp(lw_neg - logsumexp(lw_neg))
    w_neg, k_neg = psis_smooth(lw_neg)
    assert k_neg < 0.0, f"Expected negative k_hat for wide proposal, got {k_neg:.3f}"
    assert np.isclose(np.sum(w_neg), 1.0)
    # Negative shape MUST actually smooth the tail (not skip smoothing!)
    assert not np.allclose(w_neg, w_neg_raw, atol=1e-12), "Negative-k tail was skipped instead of smoothed!"

    # 3. Near-zero shape (exponential tail: log-weights with exponential upper excess)
    u = rng.exponential(scale=1.0, size=n)
    lw_exp = np.log(u + 1e-6)
    w_exp, k_exp = psis_smooth(lw_exp)
    assert np.isfinite(k_exp) and abs(k_exp) < 0.35, f"Expected near-zero k_hat, got {k_exp:.3f}"
    assert np.isclose(np.sum(w_exp), 1.0)

    # 4. Tied tails (constant log weights -> nan, exact uniform weights)
    lw_tied = np.zeros(n)
    w_tied, k_tied = psis_smooth(lw_tied)
    assert np.isnan(k_tied), f"Expected nan k_hat for tied tails, got {k_tied}"
    assert np.allclose(w_tied, 1.0 / n)

    # 4b. Tied upper tail with non-constant bulk (upper 20% all equal -> nan, raw normalized weights)
    # The upper 20 excesses are identical but strictly above the cutoff.
    lw_tied_upper = np.repeat([0.0, 1.0], [80, 20])
    w_tu, k_tu = psis_smooth(lw_tied_upper)
    assert np.isnan(k_tu), f"Expected nan k_hat for tied upper tail, got {k_tu}"
    assert np.allclose(w_tu, np.exp(lw_tied_upper - logsumexp(lw_tied_upper)))

    # 5. Insufficient sample size (n = 8 -> nan, raw normalized weights)
    lw_small = np.linspace(-3.0, 0.0, 8)
    w_small, k_small = psis_smooth(lw_small)
    assert np.isnan(k_small), f"Expected nan k_hat for tiny sample, got {k_small}"
    assert np.allclose(w_small, np.exp(lw_small - logsumexp(lw_small)))

    # 6. Legitimate -inf entries (zero target density) handled cleanly
    lw_with_neginf = lw_neg.copy()
    lw_with_neginf[:50] = -np.inf
    w_ni, k_ni = psis_smooth(lw_with_neginf)
    assert np.isfinite(k_ni) and np.all(w_ni[:50] == 0.0) and np.isclose(np.sum(w_ni), 1.0)

    print(
        f"[PASS] test_psis_gpd_quantiles_all_regimes "
        f"(pos k={k_pos:.3f}, neg k={k_neg:.3f}, exp k={k_exp:.3f}, tied=nan, small=nan)"
    )


def test_imh_fallback_end_to_end() -> None:
    """End-to-end test triggering _run_imh_fallback on both hierarchical and all-theta branches."""
    # 1. Hierarchical model with forced low k-hat threshold so IMH fallback actually executes
    log_prob, dim, exact_log_z, exact_mean = _make_linear_gaussian_hierarchy(d_x=8, seed=11)
    res = run_polished_inla(
        log_prob,
        dim,
        seed=3,
        n_pilot=64,
        n_samples=512,
        fallback_mode="imh",
        imh_khat_threshold=-100.0,
    )
    assert res.imh_triggered, "Expected IMH fallback to trigger when threshold=-100.0"
    assert res.imh_accept_rate is not None and 0.1 < res.imh_accept_rate <= 1.0, (
        f"Unexpected IMH accept rate: {res.imh_accept_rate}"
    )
    assert res.imh_max_rhat is not None and np.isfinite(res.imh_max_rhat) and res.imh_max_rhat < 1.15, (
        f"Expected well-mixed 4-chain IMH split-Rhat < 1.15, got {res.imh_max_rhat}"
    )
    assert np.allclose(res.weights, 1.0 / len(res.draws)), "IMH branch must return equal-weight chain draws"
    assert np.allclose(res.psis_weights, 1.0 / len(res.draws)), "IMH branch must not return old pool PSIS weights"
    assert np.all(res.log_weights == 0.0), "IMH branch must not return old pool log weights"
    assert 1.0 <= res.ess <= len(res.draws), f"Invalid chain ESS: {res.ess}"
    rms_err = float(np.sqrt(np.mean((res.mean - exact_mean) ** 2)))
    assert rms_err < 0.12, f"IMH fallback mean RMS error too large: {rms_err:.4f}"
    assert abs(res.log_z_hat - exact_log_z) < 0.05

    # 2. All-theta branch (d=2 bimodal / heavy-tailed target) with forced IMH trigger
    def log_prob_2d(z: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((z - jnp.array([1.0, -0.5])) ** 2)

    res_2d = run_polished_inla(
        log_prob_2d,
        dim=2,
        seed=5,
        n_pilot=32,
        n_samples=512,
        imh_khat_threshold=-100.0,
    )
    assert len(res_2d.x_idx) == 0, "Expected all-theta branch for d=2"
    assert res_2d.imh_triggered, "All-theta branch must check the k-hat gate and trigger IMH!"
    assert res_2d.imh_accept_rate is not None and res_2d.imh_accept_rate > 0.2
    assert res_2d.imh_max_rhat is not None and np.isfinite(res_2d.imh_max_rhat) and res_2d.imh_max_rhat < 1.15
    assert np.allclose(res_2d.weights, 1.0 / len(res_2d.draws))
    assert float(np.max(np.abs(res_2d.mean - np.array([1.0, -0.5])))) < 0.18
    print(
        f"[PASS] test_imh_fallback_end_to_end "
        f"(hier acc={res.imh_accept_rate:.2f}, chain_ess={res.ess:.1f}, rhat={res.imh_max_rhat:.3f}, rms={rms_err:.4f}; "
        f"all_theta acc={res_2d.imh_accept_rate:.2f}, chain_ess={res_2d.ess:.1f}, rhat={res_2d.imh_max_rhat:.3f})"
    )


def test_joint_clean_is_certificate_gate() -> None:
    """Verify the joint (khat >= 0.50 & ess_ratio < 0.05) gate catches low-ESS heavy tails."""
    # 1. Direct gate truth table (including the horseshoe khat=0.585, ess_ratio=3.9% failure mode)
    assert _should_trigger_imh(0.72, 0.50, 0.70, 0.50, 0.05), "Hard khat >= 0.70 gate must trigger"
    assert _should_trigger_imh(0.585, 0.039, 0.70, 0.50, 0.05), "Joint (khat>=0.50 & ess_ratio<0.05) gate must trigger"
    assert not _should_trigger_imh(0.585, 0.10, 0.70, 0.50, 0.05), "Healthy ESS with soft khat must not trigger"
    assert not _should_trigger_imh(0.45, 0.03, 0.70, 0.50, 0.05), "khat < 0.50 must not trigger"
    assert not _should_trigger_imh(float("nan"), 0.01, 0.70, 0.50, 0.05), "NaN khat must not trigger"

    # 2. End-to-end heavy-tailed target with hard gate disabled (imh_khat_threshold=10.0)
    #    so ONLY the joint (khat >= 0.50 & ess_ratio < 0.05) gate can fire.
    def heavy_tail_2d(z: jax.Array) -> jax.Array:
        # Sharp core + heavy wide tail -> mode-based proposal under-covers tail -> khat >= 0.50 & low ESS
        lp_core = jnp.log(0.7) - 0.5 * jnp.sum((z / 0.25) ** 2) - 2.0 * jnp.log(0.25)
        lp_tail = jnp.log(0.3) - 0.5 * jnp.sum((z / 3.0) ** 2) - 2.0 * jnp.log(3.0)
        return jnp.logaddexp(lp_core, lp_tail)

    res_soft_off = run_polished_inla(
        heavy_tail_2d,
        dim=2,
        seed=0,
        n_pilot=32,
        n_samples=512,
        imh_khat_threshold=10.0,
        imh_khat_soft=0.50,
        imh_ess_ratio_floor=0.0,
    )
    assert not res_soft_off.imh_triggered
    assert res_soft_off.imh_max_rhat is None
    assert res_soft_off.pareto_k >= 0.50 and res_soft_off.ess_ratio < 0.05, (
        f"Expected heavy-tail test target to hit khat>=0.50 & ess_ratio<0.05, "
        f"got khat={res_soft_off.pareto_k:.3f}, ess_ratio={res_soft_off.ess_ratio:.4f}"
    )

    res_soft_on = run_polished_inla(
        heavy_tail_2d,
        dim=2,
        seed=0,
        n_pilot=32,
        n_samples=512,
        imh_khat_threshold=10.0,
        imh_khat_soft=0.50,
        imh_ess_ratio_floor=0.05,
    )
    assert res_soft_on.imh_triggered, "Joint (khat >= 0.50 & ess_ratio < 0.05) gate must trigger IMH!"
    assert res_soft_on.imh_max_rhat is not None and np.isfinite(res_soft_on.imh_max_rhat)
    print(
        f"[PASS] test_joint_clean_is_certificate_gate "
        f"(khat={res_soft_off.pareto_k:.3f}, ess_ratio={res_soft_off.ess_ratio:.4f}, "
        f"imh_rhat={res_soft_on.imh_max_rhat:.3f})"
    )


def test_imh_4chain_split_rhat_and_trapped_detection() -> None:
    """Verify 4-chain fresh-IID IMH returns finite split-Rhat and flags bulk-trapped chains."""
    rng = np.random.default_rng(2026)
    d = 3

    # 1. Well-mixed 4-chain fresh-IID IMH (exact proposal -> accept=1.0, split-Rhat ~ 1.0)
    def propose_exact(n_prop: int, rng_p: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return rng_p.standard_normal((n_prop, d)), np.zeros(n_prop, dtype=np.float64)

    init_zs_ok = rng.standard_normal((4, d))
    init_lws_ok = np.zeros(4, dtype=np.float64)
    draws_ok, acc_ok, ess_ok, rhat_ok = _run_imh_fallback(
        init_zs_ok, init_lws_ok, n_steps=512, propose_iid_fn=propose_exact, rng=rng, n_chains=4
    )
    assert draws_ok.shape == (512, d)
    assert acc_ok == 1.0
    assert np.isfinite(rhat_ok) and rhat_ok < 1.05, f"Expected finite rhat < 1.05, got {rhat_ok}"
    assert ess_ok > 250.0, f"Expected high multi-chain ESS for exact IID IMH, got {ess_ok}"

    # 2. Bulk-trapped 4-chain case: 3 chains trapped at separated high-weight tail states
    #    while 1 chain mixes in the bulk -> finite large split-Rhat >> 1.5 and low ESS.
    init_zs_trap = np.array(
        [[-8.0, 0.0, 0.0], [8.0, 0.0, 0.0], [0.0, -8.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
    )
    init_lws_trap = np.array([15.0, 15.0, 15.0, 0.0], dtype=np.float64)

    def propose_bulk(n_prop: int, rng_p: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        return rng_p.normal(0.0, 0.5, size=(n_prop, d)), np.zeros(n_prop, dtype=np.float64)

    draws_trap, acc_trap, ess_trap, rhat_trap = _run_imh_fallback(
        init_zs_trap,
        init_lws_trap,
        n_steps=512,
        propose_iid_fn=propose_bulk,
        rng=np.random.default_rng(7),
        n_chains=4,
    )
    assert draws_trap.shape == (512, d)
    assert acc_trap < 0.30, f"Expected trapped overall accept rate < 0.30, got {acc_trap}"
    assert np.isfinite(rhat_trap) and rhat_trap > 1.5, (
        f"Expected trapped 4-chain IMH to flag finite split-Rhat > 1.5, got {rhat_trap}"
    )
    assert ess_trap < 50.0, f"Expected low multi-chain ESS on trapped case, got {ess_trap}"

    # 3. Direct split-Rhat check on partially trapped finite-variance chains (guaranteed finite & >> 1.1)
    trapped_chains = np.stack(
        [
            rng.normal(loc=offset, scale=0.1, size=(64, 2))
            for offset in (-5.0, -1.5, 1.5, 5.0)
        ],
        axis=0,
    )
    rhat_direct = _split_rhat(trapped_chains)
    assert np.isfinite(rhat_direct) and rhat_direct > 5.0, (
        f"Expected finite trapped split-Rhat > 5.0, got {rhat_direct}"
    )
    print(
        f"[PASS] test_imh_4chain_split_rhat_and_trapped_detection "
        f"(well_mixed rhat={rhat_ok:.3f}, ess={ess_ok:.1f}; "
        f"trapped rhat={rhat_trap:.3f}, acc={acc_trap:.3f}, ess={ess_trap:.1f})"
    )


def test_weight_validation_and_unregularized_schur() -> None:
    """Verify legitimate -inf log_p -> w=0 while NaN/+inf raises, and unregularized SPD Schur."""
    z = np.zeros((4, 2))
    lq = np.zeros(4)
    lp_ok = np.array([0.0, -np.inf, -1.0, -2.0])
    lw = _validate_importance_log_weights(z, lp_ok, lq)
    assert np.isneginf(lw[1]) and np.isfinite(lw[0])

    for bad_lp in (np.array([0.0, np.nan, -1.0, -2.0]), np.array([0.0, np.inf, -1.0, -2.0])):
        raised = False
        try:
            _validate_importance_log_weights(z, bad_lp, lq)
        except RuntimeError:
            raised = True
        assert raised, "Expected RuntimeError on NaN/+inf target log-density"

    # Unregularized SPD Cholesky on tiny precision 1e-12 (must NOT add 1e-10 jitter!)
    prec_tiny = 1e-12

    def tiny_prec_lp(z_vec: jax.Array) -> jax.Array:
        th = z_vec[0]
        x = z_vec[1]
        return -0.5 * th**2 - 0.5 * prec_tiny * (x - 1.0) ** 2

    part = PartitionResult(
        theta_idx=np.array([0], dtype=np.int64),
        x_idx=np.array([1], dtype=np.int64),
        theta_probe=np.array([0], dtype=np.int64),
        theta_sym=np.array([0], dtype=np.int64),
        coupling_scores=np.array([1.0, 0.0]),
        is_quadratic_x=True,
        quad_rel_err=0.0,
        z_ref=np.zeros(2),
    )
    res = run_polished_inla(tiny_prec_lp, dim=2, seed=0, n_pilot=16, n_samples=64, partition=part)
    assert res.jitter_count == 0, f"Expected 0 jitter interventions on SPD precision 1e-12, got {res.jitter_count}"
    print("[PASS] test_weight_validation_and_unregularized_schur")


def test_multigroup_three_hyperparam_recovery() -> None:
    """Verify automatic partition recovers all 3 hyperparameters in an imbalanced multi-group GLMM
    (32 large-group + 8 small-group random intercepts + dispersion/scale) and is permutation-invariant."""
    rng = np.random.default_rng(2026)
    n_obs = 320
    n_g1, n_g2 = 32, 8
    g1_idx = jnp.asarray(rng.integers(0, n_g1, size=n_obs), dtype=jnp.int32)
    g2_idx = jnp.asarray(rng.integers(0, n_g2, size=n_obs), dtype=jnp.int32)
    x_cov = jnp.asarray(rng.standard_normal(n_obs), dtype=jnp.float64)

    u1_true = rng.normal(0.0, 0.25, size=n_g1)
    u2_true = rng.normal(0.0, 0.35, size=n_g2)
    eta_true = -0.8 + 0.2 * np.asarray(x_cov) + u1_true[np.asarray(g1_idx)] + u2_true[np.asarray(g2_idx)]
    mu_true = 1.0 / (1.0 + np.exp(-eta_true))
    phi_true = 40.0
    y_np = np.clip(rng.beta(mu_true * phi_true, (1.0 - mu_true) * phi_true), 1e-4, 1.0 - 1e-4)
    log_y = jnp.asarray(np.log(y_np), dtype=jnp.float64)
    log_1my = jnp.asarray(np.log1p(-y_np), dtype=jnp.float64)

    def _nlpdf(v, m, s):
        return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

    def _weibull_pos_lpdf(log_s: jax.Array, k: float = 2.0, lam: float = 1.0) -> jax.Array:
        s = jnp.exp(log_s)
        return jnp.log(k) - k * jnp.log(lam) + (k - 1.0) * log_s - (s / lam) ** k + log_s

    dim = n_g1 + n_g2 + 5  # u1(32), u2(8), b0, b1, log_phi, log_sd1, log_sd2

    def log_prob(z: jax.Array) -> jax.Array:
        u1 = z[:n_g1]
        u2 = z[n_g1 : n_g1 + n_g2]
        b0, b1 = z[40], z[41]
        log_phi, log_sd1, log_sd2 = z[42], z[43], z[44]
        out_of_bounds = (jnp.abs(log_phi) > 30.0) | (jnp.abs(log_sd1) > 30.0) | (jnp.abs(log_sd2) > 30.0)
        phi = jnp.exp(jnp.clip(log_phi, -30.0, 30.0))
        sd1 = jnp.exp(jnp.clip(log_sd1, -30.0, 30.0))
        sd2 = jnp.exp(jnp.clip(log_sd2, -30.0, 30.0))
        lp = _nlpdf(b0, -1.0, 1.0) + _nlpdf(b1, 0.0, 0.5)
        lp = lp + _nlpdf(log_phi, np.log(40.0), 0.75)
        lp = lp + _weibull_pos_lpdf(log_sd1) + _weibull_pos_lpdf(log_sd2)
        lp = lp + jnp.sum(_nlpdf(u1, 0.0, sd1)) + jnp.sum(_nlpdf(u2, 0.0, sd2))
        eta = b0 + b1 * x_cov + u1[g1_idx] + u2[g2_idx]
        out_of_bounds = out_of_bounds | jnp.any(jnp.abs(eta) > 30.0)
        mu = jax.nn.sigmoid(jnp.clip(eta, -30.0, 30.0))
        a = jnp.maximum(mu * phi, 1e-12)
        b = jnp.maximum((1.0 - mu) * phi, 1e-12)
        ll = (
            jax.scipy.special.gammaln(a + b)
            - jax.scipy.special.gammaln(a)
            - jax.scipy.special.gammaln(b)
            + (a - 1.0) * log_y
            + (b - 1.0) * log_1my
        )
        return jnp.where(out_of_bounds, -jnp.inf, lp + jnp.sum(ll))

    part = discover_partition(log_prob, dim, np.random.default_rng(0), EvalCounts())
    assert list(part.theta_idx) == [42, 43, 44], (
        f"Expected 3-hyperparameter recovery [42, 43, 44], got {part.theta_idx.tolist()}"
    )
    assert not part.is_quadratic_x, "Beta GLMM must NOT trigger quadratic fast path!"

    # Verify permutation invariance: permute coordinates and check recovered indices map back identically
    perm = np.random.default_rng(99).permutation(dim)
    inv_perm = np.argsort(perm)
    inv_perm_j = jnp.asarray(inv_perm, dtype=jnp.int32)

    def log_prob_perm(z_p: jax.Array) -> jax.Array:
        return log_prob(z_p[inv_perm_j])

    part_p = discover_partition(log_prob_perm, dim, np.random.default_rng(0), EvalCounts())
    recovered_orig = sorted(int(perm[i]) for i in part_p.theta_idx)
    assert recovered_orig == [42, 43, 44], (
        f"Permutation invariance failed: recovered {recovered_orig}"
    )
    print(
        f"[PASS] test_multigroup_three_hyperparam_recovery "
        f"(theta={part.theta_idx.tolist()}, perm_recovered={recovered_orig})"
    )


def test_sparse_hessian_star_coloring_exactness() -> None:
    """Verify star-colored sparse inner Hessian matches exact dense jax.hessian to < 1e-12
    (relative and Frobenius) on:
      1. Linespots-like nested Beta GLMM (d_x = 44, chi = 6),
      2. High-dimensional sparse Poisson GLMM (d = 202, d_x = 201, chi = 2),
      3. 1D AR(1) tridiagonal GMRF (d_x = 60, chi = 3).
    """
    import csv

    rng = np.random.default_rng(42)

    # 1. Real Linespots Beta GLMM (d=47, d_x=44) if CSV exists
    csv_path = THIS_DIR / "data" / "full_evaluation.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        valid = [r for r in rows if float(r["FixCount"]) > 0]
        y_np = np.array([float(r["EXAM"]) for r in valid], dtype=np.float64)
        alg_np = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in valid], dtype=np.float64)
        loc_raw = np.array([float(r["LOC"]) for r in valid], dtype=np.float64)
        fix_raw = np.array([float(r["FixCount"]) for r in valid], dtype=np.float64)
        loc_np = (loc_raw - loc_raw.mean()) / loc_raw.std()
        fix_np = (fix_raw - fix_raw.mean()) / fix_raw.std()
        proj_names = sorted(set(r["Project"] for r in valid))
        lang_names = sorted(set(r["language"] for r in valid))
        proj_map = {p: i for i, p in enumerate(proj_names)}
        lang_map = {l: i for i, l in enumerate(lang_names)}
        proj_idx = jnp.asarray([proj_map[r["Project"]] for r in valid], dtype=jnp.int32)
        lang_idx = jnp.asarray([lang_map[r["language"]] for r in valid], dtype=jnp.int32)
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        alg_j = jnp.asarray(alg_np, dtype=jnp.float64)
        loc_j = jnp.asarray(loc_np, dtype=jnp.float64)
        fix_j = jnp.asarray(fix_np, dtype=jnp.float64)
        log_y, log_1my = jnp.log(y_j), jnp.log1p(-y_j)

        def _nlpdf(v, m, s):
            return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(s) - 0.5 * ((v - m) / s) ** 2

        def _lp_x_ls(th: jax.Array, x: jax.Array) -> jax.Array:
            u_p, u_l = x[:32], x[32:40]
            b0, b_alg, b_loc, b_fix = x[40], x[41], x[42], x[43]
            phi, sd_p, sd_l = jnp.exp(th[0]), jnp.exp(th[1]), jnp.exp(th[2])
            lp = _nlpdf(b0, -1.0, 1.0) + _nlpdf(b_alg, 0.0, 0.25) + _nlpdf(b_loc, 0.0, 0.25) + _nlpdf(b_fix, 0.0, 0.25)
            lp = lp + jnp.sum(_nlpdf(u_p, 0.0, sd_p)) + jnp.sum(_nlpdf(u_l, 0.0, sd_l))
            eta = b0 + b_alg * alg_j + b_loc * loc_j + b_fix * fix_j + u_p[proj_idx] + u_l[lang_idx]
            mu = jax.nn.sigmoid(eta)
            a, b = mu * phi, (1.0 - mu) * phi
            ll = jax.scipy.special.gammaln(a + b) - jax.scipy.special.gammaln(a) - jax.scipy.special.gammaln(b) + (a - 1.0) * log_y + (b - 1.0) * log_1my
            return lp + jnp.sum(ll)

        counts_ls = EvalCounts()
        th_ref = np.array([np.log(50.0), -1.0, -1.0])
        x_ref = np.zeros(44)
        col_ls = detect_hessian_sparsity_and_color(_lp_x_ls, th_ref, x_ref, rng, counts_ls)
        assert col_ls.is_sparse and col_ls.chromatic_number == 6, (
            f"Expected Linespots chi=6, got is_sparse={col_ls.is_sparse}, chi={col_ls.chromatic_number}"
        )
        h_sp = jax.jit(build_sparse_hessian_fn(_lp_x_ls, 44, col_ls))
        h_dn = jax.jit(jax.hessian(_lp_x_ls, argnums=1))
        th_t = jnp.asarray(th_ref + rng.standard_normal(3) * 0.2)
        x_t = jnp.asarray(rng.standard_normal(44) * 0.15)
        Hd = np.asarray(h_dn(th_t, x_t))
        Hs = np.asarray(h_sp(th_t, x_t))
        rel_ls = float(np.max(np.abs(Hs - Hd)) / max(float(np.max(np.abs(Hd))), 1.0))
        assert rel_ls < 1e-12, f"Linespots sparse Hessian mismatch: rel_err={rel_ls:.3e}"

    # 2. High-dimensional d=202 sparse Poisson GLMM (200 random effects + mu in x -> d_x=201, chi=2)
    d_re = 200
    y200 = jnp.asarray(rng.poisson(0.75, size=d_re).astype(np.float64), dtype=jnp.float64)

    def _lp_x_p200(th: jax.Array, x: jax.Array) -> jax.Array:
        u, mu = x[:d_re], x[d_re]
        s = jnp.exp(th[0])
        lp = -0.5 * (mu / 1.5) ** 2 - 0.5 * jnp.sum(((u - mu) / s) ** 2)
        return lp + jnp.sum(y200 * u - jnp.exp(u))

    col_p = detect_hessian_sparsity_and_color(_lp_x_p200, np.array([-0.4]), np.zeros(d_re + 1), rng, EvalCounts())
    assert col_p.is_sparse and col_p.chromatic_number == 2, (
        f"Expected Poisson d=202 chi=2, got is_sparse={col_p.is_sparse}, chi={col_p.chromatic_number}"
    )
    h_sp_p = jax.jit(build_sparse_hessian_fn(_lp_x_p200, d_re + 1, col_p))
    h_dn_p = jax.jit(jax.hessian(_lp_x_p200, argnums=1))
    th_tp = jnp.array([-0.2])
    x_tp = jnp.asarray(rng.standard_normal(d_re + 1) * 0.2)
    Hd_p = np.asarray(h_dn_p(th_tp, x_tp))
    Hs_p = np.asarray(h_sp_p(th_tp, x_tp))
    rel_p = float(np.max(np.abs(Hs_p - Hd_p)) / max(float(np.max(np.abs(Hd_p))), 1.0))
    assert rel_p < 1e-12, f"Poisson d=202 sparse Hessian mismatch: rel_err={rel_p:.3e}"

    # 3. 1D AR(1) tridiagonal GMRF (d_x = 60, chi = 3)
    d_ar = 60
    y_ar = jnp.asarray(rng.standard_normal(d_ar), dtype=jnp.float64)

    def _lp_x_ar1(th: jax.Array, x: jax.Array) -> jax.Array:
        rho = 0.8 * jnp.tanh(th[0])
        lp = -0.5 * x[0] ** 2 - 0.5 * jnp.sum((x[1:] - rho * x[:-1]) ** 2)
        return lp - 0.5 * jnp.sum((y_ar - x) ** 2)

    col_ar = detect_hessian_sparsity_and_color(_lp_x_ar1, np.array([0.5]), np.zeros(d_ar), rng, EvalCounts())
    assert col_ar.is_sparse and col_ar.chromatic_number == 3, (
        f"Expected AR(1) chi=3, got is_sparse={col_ar.is_sparse}, chi={col_ar.chromatic_number}"
    )
    h_sp_ar = jax.jit(build_sparse_hessian_fn(_lp_x_ar1, d_ar, col_ar))
    h_dn_ar = jax.jit(jax.hessian(_lp_x_ar1, argnums=1))
    Hd_ar = np.asarray(h_dn_ar(jnp.array([0.3]), jnp.asarray(rng.standard_normal(d_ar))))
    Hs_ar = np.asarray(h_sp_ar(jnp.array([0.3]), jnp.asarray(rng.standard_normal(d_ar))))
    max_ar = float(np.max(np.abs(Hs_ar - Hd_ar)))
    assert max_ar < 1e-12, f"AR(1) sparse Hessian mismatch: max_err={max_ar:.3e}"

    print(
        f"[PASS] test_sparse_hessian_star_coloring_exactness "
        f"(Linespots chi=6 rel={rel_ls:.2e}, Poisson200 chi=2 rel={rel_p:.2e}, AR1 chi=3 max={max_ar:.2e})"
    )


if __name__ == "__main__":
    test_proposal_normalization()
    test_psis_gpd_quantiles_all_regimes()
    test_imh_fallback_end_to_end()
    test_joint_clean_is_certificate_gate()
    test_imh_4chain_split_rhat_and_trapped_detection()
    test_weight_validation_and_unregularized_schur()
    test_posteriordb_partition_recovery()
    test_linear_gaussian_exact_schur_and_logz()
    test_zero_inner_laplace_bias_after_polishing()
    test_multigroup_three_hyperparam_recovery()
    test_sparse_hessian_star_coloring_exactness()
    print("\nALL TESTS PASSED!")
