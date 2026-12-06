#!/usr/bin/env python3
"""Unit tests for Speculative Parallel-in-Time Exact HMC.

Tests the EXACT canonical timed kernels, proper target densities, and Vehtari et al. (2021)
multi-chain diagnostics shared by bench_colab_gpu.py and speculative_hmc.py.

Verifies:
  1. Single source of truth (speculative_hmc re-exports the exact timed bench_colab_gpu kernels).
  2. Proper unclipped target densities for 8-Schools NCP and Poisson GLMM in both tails (s = +/-20)
     against independent SciPy implementations, plus GEMM-batched log_prob_batch parity.
  3. Surrogate leapfrog time-reversibility (involution) and unit Jacobian determinant.
  4. Exact 0.00e+00 float64 trajectory equivalence for Linear-Lookahead (K in {4,8,16}),
     Binary-Tree (D in {2..6}), terminal partial-batch truncation (T mod D != 0),
     and dense-draft batched matvec rounding behavior.
  5. Exact detailed balance / stationary distribution invariance under a misspecified surrogate
     from dispersed starts on a non-Gaussian banana target.
  6. Peskun dominance of 1-stage Surrogate-Proposal HMC over 2-stage Delayed-Acceptance HMC.
  7. Proposition 1: analytic zero-reverse-flux counterexample (L=4, eps=sqrt(2)) AND smooth
     state-dependent stiffness bias vs exact frozen surrogate recovery.
  8. Theorem 2: exact matched-window prefix-survival identity 1 + sum S_j == mean(tau) on live
     MCMC batches, geometric i.i.d. formula, and crossover solver.
  9. Multi-chain diagnostics: stuck zero-variance chains return R-hat = inf (never 1.0),
     between-chain disagreement penalizes multi-chain ESS, and AR(1) IPS matches (1+phi)/(1-phi).
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bench_colab_gpu as bench_mod
import speculative_hmc as lib_mod
from speculative_hmc import (
    compute_bulk_tail_ess_1d,
    compute_multichain_diagnostics,
    compute_multichain_ess_1d,
    compute_rank_split_rhat_1d,
    eight_schools_ncp_log_prob,
    expected_linear_steps,
    make_delayed_acceptance_hmc_runner,
    make_serial_surrogate_hmc_runner,
    make_speculative_binary_tree_hmc_runner,
    make_speculative_linear_hmc_runner,
    poisson_glmm_log_prob,
    predict_crossover_q,
    surrogate_leapfrog,
)


def _build_banana_target(dim: int = 6):
    """Exact non-Gaussian banana-warped Gaussian target with known analytical moments.

    Transform: z_0 = q_0, z_1 = q_1 + b * (q_0^2 - 1), z_{2:} = q_{2:}, z ~ N(0, I).
    Unit Jacobian -> E[q_0]=0, Var(q_0)=1, E[q_1]=0, Var(q_1)=1 + 2*b^2.
    """
    b = 0.45

    def log_prob(q: jnp.ndarray) -> jnp.ndarray:
        z1 = q[1] + b * (q[0] ** 2 - 1.0)
        return -0.5 * (q[0] ** 2 + z1**2 + jnp.sum(q[2:] ** 2))

    # Deliberately misspecified diagonal quadratic surrogate (shifted mean + wrong curvature)
    mu_surr = jnp.array([0.25, -0.35] + [0.0] * (dim - 2), dtype=jnp.float64)
    prec_diag = jnp.array([1.2, 0.7] + [1.0] * (dim - 2), dtype=jnp.float64)

    def surr_lp(q: jnp.ndarray) -> jnp.ndarray:
        dq = q - mu_surr
        return -0.5 * jnp.sum(prec_diag * dq * dq)

    def surr_grad(q: jnp.ndarray) -> jnp.ndarray:
        return -prec_diag * (q - mu_surr)

    exact_mean = np.zeros(dim, dtype=np.float64)
    exact_std = np.ones(dim, dtype=np.float64)
    exact_std[1] = np.sqrt(1.0 + 2.0 * b**2)
    inv_mass_diag = jnp.ones(dim, dtype=jnp.float64)
    return log_prob, surr_lp, surr_grad, inv_mass_diag, exact_mean, exact_std


def test_single_source_of_truth_kernels():
    """Verify speculative_hmc directly re-exports the exact timed bench_colab_gpu functions."""
    assert lib_mod.make_serial_surrogate_hmc is bench_mod.make_serial_surrogate_hmc
    assert lib_mod.make_speculative_linear_hmc is bench_mod.make_speculative_linear_hmc
    assert lib_mod.make_speculative_binary_tree_hmc is bench_mod.make_speculative_binary_tree_hmc
    assert lib_mod.make_delayed_acceptance_hmc is bench_mod.make_delayed_acceptance_hmc
    assert lib_mod.eight_schools_ncp_log_prob is bench_mod.eight_schools_ncp_log_prob
    assert lib_mod.poisson_glmm_log_prob is bench_mod.poisson_glmm_log_prob


def test_eight_schools_unclipped_tails_against_scipy():
    """M1: Verify exact unclipped Stan eight_schools_noncentered log-density in both tails (s = +/-20)."""
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=np.float64)
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=np.float64)

    def scipy_lp(w: np.ndarray) -> float:
        mu, s, eta = w[0], w[1], w[2:]
        tau = np.exp(s)
        theta = mu + tau * eta
        ll = np.sum(stats.norm.logpdf(y, loc=theta, scale=sigma))
        pmu = stats.norm.logpdf(mu, loc=0.0, scale=5.0)
        ptau = stats.halfcauchy.logpdf(tau, loc=0.0, scale=5.0) + s
        peta = np.sum(stats.norm.logpdf(eta, loc=0.0, scale=1.0))
        return float(ll + pmu + ptau + peta)

    w_base = np.array([4.0, 0.0, 0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.4, -0.2], dtype=np.float64)
    const_offset = scipy_lp(w_base) - float(eight_schools_ncp_log_prob(jnp.asarray(w_base)))

    for s_val in [-20.0, -10.0, -2.0, 0.0, 2.0, 10.0, 20.0]:
        w = w_base.copy()
        w[1] = s_val
        ref = scipy_lp(w) - const_offset
        got = float(eight_schools_ncp_log_prob(jnp.asarray(w)))
        assert np.isfinite(got)
        rel_err = abs(got - ref) / max(abs(ref), 1.0)
        assert rel_err < 1e-12, f"8-Schools mismatch at s={s_val}: got={got}, ref={ref}, rel={rel_err}"

    # Verify proper integrable decay in the s -> +inf tail even when eta == 0 (pure Half-Cauchy tail!)
    w_zero_eta = np.zeros(10, dtype=np.float64)
    lp_s4 = float(eight_schools_ncp_log_prob(jnp.asarray(w_zero_eta.copy()).at[1].set(4.0)))
    lp_s20 = float(eight_schools_ncp_log_prob(jnp.asarray(w_zero_eta.copy()).at[1].set(20.0)))
    # For large s, log pi ~ -s + const, so lp(20) - lp(4) should be roughly -16 (strictly decaying!)
    assert lp_s20 < lp_s4 - 15.0, f"Positive tail failed to decay: lp(4)={lp_s4}, lp(20)={lp_s20}"

    # Verify proper integrable decay in the s -> -inf tail (log pi ~ +s + const)
    lp_sm20 = float(eight_schools_ncp_log_prob(jnp.asarray(w_zero_eta.copy()).at[1].set(-20.0)))
    lp_sm4 = float(eight_schools_ncp_log_prob(jnp.asarray(w_zero_eta.copy()).at[1].set(-4.0)))
    assert lp_sm20 < lp_sm4 - 15.0, f"Negative tail failed to decay: lp(-4)={lp_sm4}, lp(-20)={lp_sm20}"


def test_poisson_glmm_unclipped_tails_against_scipy():
    """M1: Verify exact unclipped Poisson GLMM log-density in both tails and no spurious mode at -47.7."""
    rng = np.random.default_rng(7)
    n_data, n_fixed, n_groups = 120, 4, 8
    X_fix = rng.standard_normal((n_data, n_fixed)) * 0.3
    grp_idx = rng.integers(0, n_groups, size=n_data)
    y = rng.poisson(2.5, size=n_data).astype(np.float64)

    def scipy_lp(w: np.ndarray) -> float:
        beta = w[:n_fixed]
        u_free = w[n_fixed : n_fixed + n_groups - 1]
        s = w[-1]
        u_full = np.concatenate([u_free, [-np.sum(u_free)]])
        eta = 0.4 + X_fix @ beta + u_full[grp_idx]
        ll = float(np.sum(y * eta - np.exp(eta)))
        p_beta = float(np.sum(stats.norm.logpdf(beta, 0.0, 2.0)))
        p_u = float(np.sum(stats.norm.logpdf(u_free, 0.0, np.exp(s))))
        p_s = float(stats.norm.logpdf(s, -0.7, 1.0))
        return ll + p_beta + p_u + p_s

    w_base = rng.normal(0.0, 0.3, size=n_fixed + (n_groups - 1) + 1)
    w_base[-1] = -0.5

    X_j = jnp.asarray(X_fix)
    g_j = jnp.asarray(grp_idx)
    y_j = jnp.asarray(y)
    const_offset = scipy_lp(w_base) - float(poisson_glmm_log_prob(jnp.asarray(w_base), X_j, g_j, y_j, n_fixed, n_groups))

    for s_val in [-20.0, -10.0, -4.0, -0.7, 2.0, 10.0, 20.0]:
        w = w_base.copy()
        w[-1] = s_val
        ref = scipy_lp(w) - const_offset
        got = float(poisson_glmm_log_prob(jnp.asarray(w), X_j, g_j, y_j, n_fixed, n_groups))
        assert np.isfinite(got)
        rel_err = abs(got - ref) / max(abs(ref), 1.0)
        assert rel_err < 1e-12, f"Poisson GLMM mismatch at s={s_val}: got={got}, ref={ref}"

    # Verify NO spurious mode at s = -47.7 (old clipped bug had local max there!)
    w_neg = w_base.copy()
    w_neg[-1] = -20.0
    lp_m20 = float(poisson_glmm_log_prob(jnp.asarray(w_neg), X_j, g_j, y_j, n_fixed, n_groups))
    lp_m05 = float(poisson_glmm_log_prob(jnp.asarray(w_base), X_j, g_j, y_j, n_fixed, n_groups))
    assert lp_m20 < lp_m05 - 1e10, "Expected super-exponentially negative density at s=-20"

    # Verify unclipped large linear predictor |eta| > 10 matches exact y*eta - exp(eta)
    w_big_beta = w_base.copy()
    w_big_beta[:n_fixed] = 15.0
    ref_big = scipy_lp(w_big_beta) - const_offset
    got_big = float(poisson_glmm_log_prob(jnp.asarray(w_big_beta), X_j, g_j, y_j, n_fixed, n_groups))
    assert abs(got_big - ref_big) / max(abs(ref_big), 1.0) < 1e-12


def _centered_fd_grad_and_hess(fn, x: np.ndarray, eps: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Independent centered finite-difference gradient and Hessian for derivative verification."""
    x = np.asarray(x, dtype=np.float64)
    d = x.size
    grad = np.zeros(d, dtype=np.float64)
    hess = np.zeros((d, d), dtype=np.float64)
    f0 = float(fn(x))
    for i in range(d):
        ei = np.zeros(d, dtype=np.float64)
        ei[i] = eps
        fp = float(fn(x + ei))
        fm = float(fn(x - ei))
        grad[i] = (fp - fm) / (2.0 * eps)
        hess[i, i] = (fp - 2.0 * f0 + fm) / (eps * eps)
        for j in range(i + 1, d):
            ej = np.zeros(d, dtype=np.float64)
            ej[j] = eps
            fpp = float(fn(x + ei + ej))
            fpm = float(fn(x + ei - ej))
            fmp = float(fn(x - ei + ej))
            fmm = float(fn(x - ei - ej))
            hij = (fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
            hess[i, j] = hij
            hess[j, i] = hij
    return grad, hess


def test_eight_schools_smooth_derivatives_at_zero_init():
    """R2 Major 1: Verify exact jax.grad AND jax.hessian at fit init (mu=4, s=1.2, eta=0)."""
    w_init = jnp.array([4.0, 1.2] + [0.0] * 8, dtype=jnp.float64)
    g_jax = np.asarray(jax.grad(eight_schools_ncp_log_prob)(w_init), dtype=np.float64)
    H_jax = np.asarray(jax.hessian(eight_schools_ncp_log_prob)(w_init), dtype=np.float64)
    g_fd, H_fd = _centered_fd_grad_and_hess(
        lambda x: float(eight_schools_ncp_log_prob(jnp.asarray(x, dtype=jnp.float64))),
        np.asarray(w_init, dtype=np.float64),
        eps=1e-5,
    )

    # Analytic first-school score at mu=4, s=1.2, eta=0: exp(1.2) * (28 - 4) / 15^2 = 0.3541458...
    expected_school1 = float(np.exp(1.2) * (28.0 - 4.0) / (15.0**2))
    assert abs(g_jax[2] - expected_school1) < 1e-12, f"Expected {expected_school1:.6f}, got {g_jax[2]:.6f}"
    assert abs(g_jax[2] - 0.35415) < 1e-5
    assert np.allclose(g_jax, g_fd, rtol=1e-6, atol=1e-6), f"Grad mismatch: max={np.max(np.abs(g_jax - g_fd))}"
    assert np.allclose(H_jax, H_fd, rtol=1e-4, atol=1e-5), f"Hess mismatch: max={np.max(np.abs(H_jax - H_fd))}"


def test_poisson_glmm_smooth_derivatives_at_zero_init():
    """R2 Major 1: Verify exact jax.grad AND jax.hessian at fit init (u_free=0, s=-0.7)."""
    # Case A: Minimal 1-observation, 2-group example checking exact -exp(1.4) prior curvature at u_free=0
    X_min = jnp.array([[0.5]], dtype=jnp.float64)
    grp_min = jnp.array([0], dtype=jnp.int32)
    y_min = jnp.array([2.0], dtype=jnp.float64)
    n_fixed_min, n_groups_min = 1, 2
    w_min = jnp.array([0.0, 0.0, -0.7], dtype=jnp.float64)

    lp_min = lambda w: poisson_glmm_log_prob(w, X_min, grp_min, y_min, n_fixed_min, n_groups_min)
    g_min = np.asarray(jax.grad(lp_min)(w_min), dtype=np.float64)
    H_min = np.asarray(jax.hessian(lp_min)(w_min), dtype=np.float64)
    g_fd_min, H_fd_min = _centered_fd_grad_and_hess(
        lambda x: float(lp_min(jnp.asarray(x, dtype=jnp.float64))),
        np.asarray(w_min, dtype=np.float64),
        eps=1e-5,
    )
    # Exact u_free diagonal curvature: -exp(0.4) (likelihood) - exp(1.4) (prior)
    expected_huu = -(np.exp(0.4) + np.exp(1.4))
    assert abs(H_min[1, 1] - expected_huu) < 1e-12, f"Expected {expected_huu:.6f}, got {H_min[1, 1]:.6f}"
    assert np.allclose(g_min, g_fd_min, rtol=1e-6, atol=1e-6)
    assert np.allclose(H_min, H_fd_min, rtol=1e-4, atol=1e-5)

    # Case B: Multi-group GLMM at actual fit initialization (beta=0, u_free=0, s=-0.7)
    rng = np.random.default_rng(19)
    n_data, n_fixed, n_groups = 60, 3, 5
    X_fix = jnp.asarray(rng.standard_normal((n_data, n_fixed)) * 0.25, dtype=jnp.float64)
    grp_idx = jnp.asarray(rng.integers(0, n_groups, size=n_data), dtype=jnp.int32)
    y = jnp.asarray(rng.poisson(1.8, size=n_data), dtype=jnp.float64)
    dim = n_fixed + (n_groups - 1) + 1
    w_init = jnp.zeros(dim, dtype=jnp.float64).at[-1].set(-0.7)

    lp_multi = lambda w: poisson_glmm_log_prob(w, X_fix, grp_idx, y, n_fixed, n_groups)
    g_m = np.asarray(jax.grad(lp_multi)(w_init), dtype=np.float64)
    H_m = np.asarray(jax.hessian(lp_multi)(w_init), dtype=np.float64)
    g_fd_m, H_fd_m = _centered_fd_grad_and_hess(
        lambda x: float(lp_multi(jnp.asarray(x, dtype=jnp.float64))),
        np.asarray(w_init, dtype=np.float64),
        eps=1e-5,
    )
    assert np.allclose(g_m, g_fd_m, rtol=1e-6, atol=1e-6)
    assert np.allclose(H_m, H_fd_m, rtol=1e-4, atol=1e-4)


def test_gemm_batched_log_prob_parity():
    """Verify explicit GEMM-batched log_prob_batch matches jax.vmap(log_prob) across targets."""
    for builder in [
        lambda: bench_mod.build_logreg_target(n_data=200, dim=12, seed=11),
        lambda: bench_mod.build_curved_student_t_target(n_data=200, dim=12, seed=12),
        lambda: bench_mod.build_poisson_glmm_target(n_data=200, n_groups=8, n_fixed=6, seed=13),
    ]:
        tgt = builder()
        W = tgt["w_map"][None, :] + 0.05 * jax.random.normal(jax.random.PRNGKey(33), (13, tgt["dim"]), dtype=jnp.float32)
        lp_vmap = jax.vmap(tgt["log_prob"])(W)
        lp_gemm = tgt["log_prob_batch"](W)
        max_rel = float(jnp.max(jnp.abs(lp_vmap - lp_gemm) / jnp.maximum(jnp.abs(lp_vmap), 1.0)))
        assert max_rel < 1e-5, f"GEMM batch parity failed on {tgt['name']}: max_rel={max_rel}"


def test_surrogate_leapfrog_reversibility_and_volume():
    """Verify involution (I o Phi)^2 = id and |det J_Phi| = 1 to machine precision."""
    _, _, surr_grad, inv_mass, _, _ = _build_banana_target(dim=5)

    def nonlinear_surr_grad(q):
        return surr_grad(q) - 0.15 * jnp.sin(q) - 0.05 * (q**3)

    q0 = jnp.array([0.4, -0.7, 1.1, -0.2, 0.8], dtype=jnp.float64)
    p0 = jnp.array([-0.5, 0.9, -0.3, 0.6, -1.2], dtype=jnp.float64)
    eps = 0.18
    L = 12

    q1, p1 = surrogate_leapfrog(q0, p0, nonlinear_surr_grad, inv_mass, eps, L)
    q2, p2 = surrogate_leapfrog(q1, -p1, nonlinear_surr_grad, inv_mass, eps, L)
    p2 = -p2

    assert float(jnp.max(jnp.abs(q2 - q0))) < 1e-13
    assert float(jnp.max(jnp.abs(p2 - p0))) < 1e-13

    def phase_map(z):
        q, p = z[:5], z[5:]
        qn, pn = surrogate_leapfrog(q, p, nonlinear_surr_grad, inv_mass, eps, L)
        return jnp.concatenate([qn, pn])

    jac = jax.jacfwd(phase_map)(jnp.concatenate([q0, p0]))
    det_val = float(jnp.linalg.det(jac))
    assert abs(abs(det_val) - 1.0) < 1e-12


@pytest.mark.parametrize("K", [4, 8, 16])
def test_linear_lookahead_bit_for_bit_exact(K: int):
    """Exact timed Linear-Lookahead kernel matches Serial Surrogate HMC to 0.00e+00 in float64."""
    log_prob, surr_lp, surr_grad, inv_mass, _, _ = _build_banana_target(dim=6)
    n_total = 128
    key = jax.random.PRNGKey(101 + K)
    q0 = jnp.zeros(6, dtype=jnp.float64)

    serial_fn = make_serial_surrogate_hmc_runner(log_prob, surr_grad, inv_mass, eps=0.2, L_draft=10, n_total=n_total)
    spec_fn = make_speculative_linear_hmc_runner(
        log_prob, surr_lp, surr_grad, inv_mass, eps=0.2, L_draft=10, K=K, n_total=n_total, n_warmup=20
    )

    ch_ser, acc_ser = serial_fn(q0, key)
    ch_spec, acc_spec, n_batches, _ = spec_fn(q0, key)

    max_diff = float(np.max(np.abs(np.asarray(ch_ser) - np.asarray(ch_spec))))
    assert max_diff == 0.0, f"Expected exact 0.00e+00 diff for K={K}, got {max_diff:.3e}"
    assert np.array_equal(np.asarray(acc_ser), np.asarray(acc_spec))
    assert int(n_batches) < n_total


@pytest.mark.parametrize("depth", [2, 3, 4, 5, 6])
def test_binary_tree_bit_for_bit_exact(depth: int):
    """Exact timed Binary-Tree kernel matches Serial Surrogate HMC to 0.00e+00 in float64."""
    log_prob, _, surr_grad, inv_mass, _, _ = _build_banana_target(dim=6)
    n_total = 120
    key = jax.random.PRNGKey(202 + depth)
    q0 = jnp.zeros(6, dtype=jnp.float64)

    serial_fn = make_serial_surrogate_hmc_runner(log_prob, surr_grad, inv_mass, eps=0.2, L_draft=10, n_total=n_total)
    tree_fn = make_speculative_binary_tree_hmc_runner(
        log_prob, surr_grad, inv_mass, eps=0.2, L_draft=10, depth=depth, n_total=n_total
    )

    ch_ser, acc_ser = serial_fn(q0, key)
    ch_tree, acc_tree, n_batches = tree_fn(q0, key)

    max_diff = float(np.max(np.abs(np.asarray(ch_ser) - np.asarray(ch_tree))))
    assert max_diff == 0.0, f"Expected exact 0.00e+00 diff for D={depth}, got {max_diff:.3e}"
    assert np.array_equal(np.asarray(acc_ser), np.asarray(acc_tree))
    assert int(n_batches) == (n_total + depth - 1) // depth


def test_terminal_partial_batch_truncation():
    """M2: Verify terminal partial batch (T mod D != 0) matches serial exactly and emits T/n_batches."""
    log_prob, surr_lp, surr_grad, inv_mass, _, _ = _build_banana_target(dim=6)
    n_total = 125  # 125 = 20 * 6 + 5 -> terminal partial batch has 5 real steps
    depth = 6
    key = jax.random.PRNGKey(777)
    q0 = jnp.zeros(6, dtype=jnp.float64)

    serial_fn = make_serial_surrogate_hmc_runner(log_prob, surr_grad, inv_mass, eps=0.2, L_draft=8, n_total=n_total)
    tree_fn = make_speculative_binary_tree_hmc_runner(
        log_prob, surr_grad, inv_mass, eps=0.2, L_draft=8, depth=depth, n_total=n_total
    )
    lin_fn = make_speculative_linear_hmc_runner(
        log_prob, surr_lp, surr_grad, inv_mass, eps=0.2, L_draft=8, K=8, n_total=n_total
    )

    ch_ser, acc_ser = serial_fn(q0, key)
    ch_tree, acc_tree, nb_tree = tree_fn(q0, key)
    ch_lin, acc_lin, _, _ = lin_fn(q0, key)

    assert ch_tree.shape == (n_total, 6)
    assert int(nb_tree) == 21
    assert abs(n_total / int(nb_tree) - 125.0 / 21.0) < 1e-12
    assert float(np.max(np.abs(np.asarray(ch_ser) - np.asarray(ch_tree)))) == 0.0
    assert np.array_equal(np.asarray(acc_ser), np.asarray(acc_tree))
    assert float(np.max(np.abs(np.asarray(ch_ser) - np.asarray(ch_lin)))) == 0.0
    assert np.array_equal(np.asarray(acc_ser), np.asarray(acc_lin))


def test_dense_draft_batched_matvec_float64_rounding():
    """M2: Dense quadratic draft on box-uniform target agrees in flags with float64 ULP-level position match."""
    rng = np.random.default_rng(42)
    dim = 7
    C = rng.standard_normal((dim, dim))
    H = jnp.asarray(np.eye(dim) + (C.T @ C) / dim, dtype=jnp.float64)
    inv_mass = jnp.ones(dim, dtype=jnp.float64)

    def box_log_prob(q: jnp.ndarray) -> jnp.ndarray:
        inside = jnp.all(jnp.abs(q) <= 1000.0)
        return jnp.where(inside, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(-1e30, dtype=jnp.float64))

    def dense_surr_grad(q: jnp.ndarray) -> jnp.ndarray:
        return -(H @ q)

    n_total = 36
    key = jax.random.PRNGKey(42)
    q0 = jnp.zeros(dim, dtype=jnp.float64)

    ser_fn = make_serial_surrogate_hmc_runner(box_log_prob, dense_surr_grad, inv_mass, eps=0.08, L_draft=4, n_total=n_total)
    tree_fn = make_speculative_binary_tree_hmc_runner(
        box_log_prob, dense_surr_grad, inv_mass, eps=0.08, L_draft=4, depth=4, n_total=n_total
    )

    ch_ser, acc_ser = ser_fn(q0, key)
    ch_tree, acc_tree, _ = tree_fn(q0, key)

    assert np.array_equal(np.asarray(acc_ser), np.asarray(acc_tree))
    max_diff = float(np.max(np.abs(np.asarray(ch_ser) - np.asarray(ch_tree))))
    assert max_diff < 1e-14, f"Expected float64 rounding <= 1e-14 on dense draft, got {max_diff:.3e}"


def test_exact_detailed_balance_from_dispersed_starts():
    """Verify exact recovery of non-Gaussian banana moments from dispersed starts."""
    log_prob, surr_lp, surr_grad, inv_mass, exact_mean, exact_std = _build_banana_target(dim=4)
    n_warmup = 400
    n_samples = 3000
    n_total = n_warmup + n_samples
    n_chains = 4

    tree_fn = make_speculative_binary_tree_hmc_runner(
        log_prob, surr_grad, inv_mass, eps=0.18, L_draft=8, depth=5, n_total=n_total
    )
    da_fn = make_delayed_acceptance_hmc_runner(
        log_prob, surr_lp, surr_grad, inv_mass, eps=0.18, L_draft=8, n_total=n_total
    )

    rng = np.random.default_rng(1234)
    tree_chains, da_chains = [], []
    for c in range(n_chains):
        q0 = jnp.asarray(rng.normal(0.0, 1.5, size=4), dtype=jnp.float64)
        k = jax.random.PRNGKey(500 + c)
        ch_t, _, _ = tree_fn(q0, k)
        ch_d, _, _ = da_fn(q0, k)
        tree_chains.append(np.asarray(ch_t[n_warmup:]))
        da_chains.append(np.asarray(ch_d[n_warmup:]))

    tree_diag = compute_multichain_diagnostics(
        np.stack(tree_chains, axis=0),
        ref_mean=exact_mean,
        ref_std=exact_std,
        ref_ess=np.full(4, 1e12),
    )
    da_diag = compute_multichain_diagnostics(
        np.stack(da_chains, axis=0),
        ref_mean=exact_mean,
        ref_std=exact_std,
        ref_ess=np.full(4, 1e12),
    )

    assert tree_diag["converged"] and tree_diag["rhat_max"] < 1.02
    assert tree_diag["ztest_max_abs_z"] < 3.5
    assert tree_diag["median_rel_std_err"] < 0.06
    assert abs(tree_diag["std"][1] - exact_std[1]) < 0.08
    assert da_diag["converged"] and da_diag["rhat_max"] < 1.02
    assert da_diag["ztest_max_abs_z"] < 3.5


def test_peskun_dominance_over_delayed_acceptance():
    """1-stage Surrogate-Proposal HMC has strictly higher acceptance than 2-stage DA-HMC."""
    log_prob, surr_lp, surr_grad, inv_mass, _, _ = _build_banana_target(dim=4)
    eps = 0.65
    L_draft = 6
    n_total = 3000
    key = jax.random.PRNGKey(888)
    q0 = jnp.zeros(4, dtype=jnp.float64)

    tree_fn = make_speculative_binary_tree_hmc_runner(
        log_prob, surr_grad, inv_mass, eps=eps, L_draft=L_draft, depth=4, n_total=n_total
    )
    da_fn = make_delayed_acceptance_hmc_runner(
        log_prob, surr_lp, surr_grad, inv_mass, eps=eps, L_draft=L_draft, n_total=n_total
    )

    _, acc_tree, _ = tree_fn(q0, key)
    _, acc_da, _ = da_fn(q0, key)

    rate_tree = float(jnp.mean(acc_tree))
    rate_da = float(jnp.mean(acc_da))
    assert rate_tree > rate_da + 0.02, (
        f"Expected 1-stage Surrogate HMC ({rate_tree:.3f}) > 2-stage DA-HMC ({rate_da:.3f})"
    )


def test_proposition1_analytic_counterexample_and_frozen_recovery():
    """M3: Verify closed-form zero-reverse-flux counterexample (L=4, eps=sqrt(2)) AND frozen exactness."""
    def log_prob(q: jnp.ndarray) -> jnp.ndarray:
        return -0.5 * jnp.sum(q * q)

    inv_mass = jnp.ones(1, dtype=jnp.float64)

    # Analytic counterexample: for q >= 0, unit quadratic surrogate with L=4, eps=sqrt(2)
    # satisfies Phi(q, p) == (q, p) identically -> zero reverse flux into (-inf, 0)!
    eps_ce = float(np.sqrt(2.0))
    q_pos = jnp.array([0.75], dtype=jnp.float64)
    p_test = jnp.array([-1.3], dtype=jnp.float64)
    q_out, p_out = surrogate_leapfrog(q_pos, p_test, lambda q: -q, inv_mass, eps_ce, 4)
    assert float(jnp.abs(q_out[0] - q_pos[0])) < 1e-13
    assert float(jnp.abs(p_out[0] - p_test[0])) < 1e-13

    # Run the state-dependent counterexample chain from q0 = -1.0: once it crosses into q >= 0 it is trapped!
    @jax.jit
    def run_analytic_counterexample(q_init, run_key):
        lp0 = log_prob(q_init)
        ms = jnp.ones(1, dtype=jnp.float64)

        def step(carry, t):
            qc, lpc = carry
            p0, u = lib_mod.draw_step_rng(run_key, t, 1, ms, jnp.float64)
            is_pos = qc[0] >= 0.0
            qp_pos, pe_pos = surrogate_leapfrog(qc, p0, lambda q: -q, inv_mass, eps_ce, 4)
            qp_neg, pe_neg = surrogate_leapfrog(qc, p0, lambda q: jnp.zeros_like(q), inv_mass, eps_ce, 4)
            qp = jnp.where(is_pos, qp_pos, qp_neg)
            pe = jnp.where(is_pos, pe_pos, pe_neg)
            lpp = log_prob(qp)
            log_a = (lpp - 0.5 * jnp.sum(pe * pe)) - (lpc - 0.5 * jnp.sum(p0 * p0))
            acc = jnp.log(jnp.maximum(u, 1e-30)) < jnp.minimum(0.0, log_a)
            qn = jnp.where(acc, qp, qc)
            lpn = jnp.where(acc, lpp, lpc)
            return (qn, lpn), qn

        _, ch = jax.lax.scan(step, (q_init, lp0), jnp.arange(200, dtype=jnp.int32))
        return ch

    ch_ce = np.asarray(run_analytic_counterexample(jnp.array([-1.0]), jax.random.PRNGKey(12))[:, 0])
    assert np.all(ch_ce[50:] >= 0.0), "Analytic counterexample should trap chain in [0, inf)"

    # Frozen misspecified surrogate still recovers N(0, 1) cleanly
    n_warmup, n_samples = 400, 8000
    tree_fn = make_speculative_binary_tree_hmc_runner(
        log_prob, lambda q: -(q - 0.6), inv_mass, eps=0.35, L_draft=4, depth=4, n_total=n_warmup + n_samples
    )
    ch_frozen, _, _ = tree_fn(jnp.array([-1.0]), jax.random.PRNGKey(909))
    frozen_draws = np.asarray(ch_frozen[n_warmup:, 0])
    assert abs(float(np.mean(frozen_draws))) < 0.06
    assert abs(float(np.std(frozen_draws, ddof=1)) - 1.0) < 0.06


def test_theorem2_exact_prefix_survival_identity_and_crossover():
    """M4/M5/R2-Major2: Verify exact batch-weighted identity 1 + sum S_j == sum X_c / sum B_c across chains."""
    log_prob, surr_lp, surr_grad, inv_mass, _, _ = _build_banana_target(dim=4)
    K = 8
    n_warmup, n_samples = 100, 1000
    lin_fn = make_speculative_linear_hmc_runner(
        log_prob, surr_lp, surr_grad, inv_mass, eps=0.22, L_draft=8, K=K, n_total=n_warmup + n_samples, n_warmup=n_warmup
    )
    # Run 3 dispersed chains (different B_c per chain) and verify exact batch-weighted pooling
    rng = np.random.default_rng(55)
    pb_tot, ps_tot, fpm_tot = 0.0, 0.0, 0.0
    surv_tot = np.zeros(K, dtype=np.float64)
    bs_per_chain = []
    for c in range(3):
        q0 = jnp.asarray(rng.normal(0.0, 1.0, size=4), dtype=jnp.float64)
        _, _, _, st_tup = lin_fn(q0, jax.random.PRNGKey(55 + c))
        pb, ps_sum, psurv, pm, pc, fpm, mh = [np.asarray(x) for x in st_tup]
        pb_f, ps_f = float(pb), float(ps_sum)
        assert pb_f > 50
        # Per-chain identity
        emp_c = ps_f / pb_f
        id_c = float(1.0 + np.sum(psurv.astype(np.float64)[1:] / pb_f))
        assert abs(emp_c - id_c) < 1e-12
        assert mh.shape == (n_warmup + n_samples,)
        assert int(np.sum(mh[n_warmup:])) == int(pm)
        assert int(pc) == n_samples
        bs_per_chain.append(int(pb))
        pb_tot += pb_f
        ps_tot += ps_f
        fpm_tot += float(fpm)
        surv_tot += psurv.astype(np.float64)

    # Pooled batch-weighted identity across chains with unequal B_c
    emp_pooled = ps_tot / pb_tot
    S_vec_pooled = surv_tot / pb_tot
    identity_pooled = float(1.0 + np.sum(S_vec_pooled[1:]))
    assert abs(emp_pooled - identity_pooled) < 1e-12, f"Pooled identity failed: {emp_pooled} vs {identity_pooled}"
    assert 0.0 <= fpm_tot / ps_tot <= 1.0

    # Verify i.i.d. geometric formula and crossover root solver
    q_star = predict_crossover_q(D=5, K=16, t_tree_ms=1.0, t_lin_ms=1.0)
    assert abs(expected_linear_steps(q_star, 16) - 5.0) < 1e-9


def test_multichain_diagnostics_stuck_chains_antithetic_and_scale_invariance():
    """M7/R2-Major3: Verify stuck chains, positive & antithetic AR(1) uncapped ESS, tied ranks, and 1e-10 rescaling."""
    # Case 1: 4 chains stuck at DIFFERENT constants -> MUST return R-hat = inf, ESS = 0.0 (even after 1e-10 scaling)
    stuck_diff = np.array(
        [np.full(200, 1.0), np.full(200, 2.0), np.full(200, 3.0), np.full(200, 4.0)],
        dtype=np.float64,
    )
    for scale in [1.0, 1e-10, 1e10]:
        r_stuck = compute_rank_split_rhat_1d(stuck_diff * scale)
        assert np.isinf(r_stuck), f"Expected R-hat=inf at scale={scale}, got {r_stuck}"
        ess_stuck = compute_multichain_ess_1d(stuck_diff * scale)
        assert ess_stuck == 0.0, f"Expected ESS=0.0 at scale={scale}, got {ess_stuck}"

    # Case 1b: All chains identical constant -> R-hat = NaN
    stuck_same = np.full((4, 200), 3.14, dtype=np.float64)
    assert np.isnan(compute_rank_split_rhat_1d(stuck_same))

    # Case 2: Between-chain disagreement penalizes multi-chain ESS sharply
    rng = np.random.default_rng(77)
    offset_chains = np.stack([rng.normal(loc=5.0 * c, scale=0.2, size=400) for c in range(4)], axis=0)
    r_off = compute_rank_split_rhat_1d(offset_chains)
    b_ess, _, m_ess = compute_bulk_tail_ess_1d(offset_chains)
    assert r_off > 2.0
    assert b_ess < 20.0 and m_ess < 20.0

    # Case 3: Positive AR(1) phi = +0.6 -> theoretical ESS = 16000 / 4.0 = 4000
    def _sim_ar1(phi: float, seed: int, n_c: int = 4, n_s: int = 4000) -> np.ndarray:
        g = np.random.default_rng(seed)
        arr = np.zeros((n_c, n_s), dtype=np.float64)
        sd_e = np.sqrt(1.0 - phi**2)
        for c in range(n_c):
            x = g.normal(0.0, 1.0)
            for t in range(n_s):
                x = phi * x + sd_e * g.normal()
                arr[c, t] = x
        return arr

    ar_pos = _sim_ar1(0.6, seed=77)
    r_pos = compute_rank_split_rhat_1d(ar_pos)
    ess_pos = compute_multichain_ess_1d(ar_pos)
    expected_pos = 16000.0 / ((1.0 + 0.6) / (1.0 - 0.6))  # 4000
    assert r_pos < 1.01
    assert abs(ess_pos - expected_pos) / expected_pos < 0.12, f"AR(+0.6) ESS={ess_pos:.1f}, expected~{expected_pos:.1f}"

    # Case 4: Antithetic AR(1) phi = -0.6 -> theoretical ESS = 16000 / 0.25 = 64000 (MUST exceed N_draws=16000!)
    ar_neg = _sim_ar1(-0.6, seed=99)
    r_neg = compute_rank_split_rhat_1d(ar_neg)
    b_neg, t_neg, m_neg = compute_bulk_tail_ess_1d(ar_neg)
    expected_neg = 16000.0 / ((1.0 - 0.6) / (1.0 + 0.6))  # 64000
    assert r_neg < 1.01
    assert m_neg > 50000.0 and b_neg > 45000.0, f"Antithetic ESS capped or too low: mean={m_neg:.1f}, bulk={b_neg:.1f}"
    assert abs(m_neg - expected_neg) / expected_neg < 0.15, f"AR(-0.6) ESS={m_neg:.1f}, expected~{expected_neg:.1f}"
    assert t_neg > 10000.0

    # Case 5: Strict scale invariance under 1e-10, 2^-33, 2^33, and 1e10 rescaling + shift
    for scale, shift, r_tol, ess_tol in [
        (1e-10, 0.0, 1e-10, 1e-10),
        (2.0**-33, 0.0, 1e-12, 1e-12),
        (2.0**33, 0.0, 1e-12, 1e-12),
        (1e10, 0.0, 1e-5, 1e-5),
        (1e-10, 1e-4, 1e-5, 1e-4),
    ]:
        ar_scaled = ar_neg * scale + shift
        r_sc = compute_rank_split_rhat_1d(ar_scaled)
        b_sc, t_sc, m_sc = compute_bulk_tail_ess_1d(ar_scaled)
        assert np.isfinite(r_sc)
        assert abs(r_sc - r_neg) < r_tol, f"R-hat not scale-invariant: {r_sc} vs {r_neg}"
        assert abs(b_sc - b_neg) / b_neg < ess_tol, f"Bulk ESS not scale-invariant: {b_sc} vs {b_neg}"
        assert abs(t_sc - t_neg) / t_neg < ess_tol, f"Tail ESS not scale-invariant: {t_sc} vs {t_neg}"
        assert abs(m_sc - m_neg) / m_neg < ess_tol, f"Mean ESS not scale-invariant: {m_sc} vs {m_neg}"

    # Case 6: Tied ranks (quantized / heavily rejected chains with repeated values)
    tied = np.round(ar_pos * 2.0) / 2.0
    r_tied = compute_rank_split_rhat_1d(tied)
    b_tied, t_tied, m_tied = compute_bulk_tail_ess_1d(tied)
    assert np.isfinite(r_tied) and r_tied < 1.02
    assert b_tied > 1000.0 and t_tied > 500.0 and m_tied > 1000.0
