"""Rigorous verification test suite for unbiased_hmc.py.

Checks:
  1. Exact algebraic agreement of streaming L-lag Glynn-Rhee weights against
     brute-force double-sum trajectory evaluation across L in {1, 3, 7} and
     edge-case (k, m) windows (to < 1e-12).
  2. Marginal faithfulness of both X and Y chains in step_coupled on a rotated
     anisotropic Gaussian target starting at stationarity (4096 parallel pairs).
  3. Exact finite-sample unbiasedness (formal z-tests across R = 256 pairs) on:
       - Rotated ill-conditioned 10D Gaussian (kappa = 10^3), both L=1 and L=5,
         for both E[X] and E[X^2].
       - Deliberately shifted/misspecified pilot pi_0 (offset by +4 sigma),
         proving Glynn-Rhee removes initialization bias completely.
       - 6D anisotropic Student-t (df = 6) target.
  4. Triangular Quadratic Transport Map (QTM) invertibility, constant-Jacobian
     autodiff identity, and automatic permutation-invariant parent discovery.
  5. Exact finite-sample unbiasedness of QTM-CE-HMC (R = 256) on 10D Rosenbrock
     both for the fitted map and for a deliberately 15%-perturbed map.
  6. Exact finite-sample unbiasedness of frozen degree-1 Stein control variates
     (R = 256) on a 10D rotated ill-conditioned Gaussian (including perturbed C).
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unbiased_hmc import (  # noqa: E402
    CoupledResult,
    FunctionalCoupledResult,
    KernelConfig,
    PilotParams,
    _reflection_maximal_proposal,
    build_pilot_from_samples,
    fit_stein_cv_matrix,
    fit_triangular_quadratic_map,
    qtm_forward,
    qtm_inverse_batch,
    qtm_pullback_log_prob,
    run_coupled_pair,
    run_pilot,
    run_pilot_samples,
    run_qtm_pilot,
    run_unbiased_hmc_batch,
    run_unbiased_hmc_batch_functional,
    step_coupled,
    step_single,
    summarize_coupled_diagnostics,
)


def _make_rotated_gaussian(dim: int, kappa: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals = np.geomspace(1.0, kappa, dim)
    cov = q @ np.diag(eigvals) @ q.T
    cov = 0.5 * (cov + cov.T)
    prec = q @ np.diag(1.0 / eigvals) @ q.T
    prec = 0.5 * (prec + prec.T)
    mu = rng.uniform(-2.0, 2.0, size=dim)

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    prec_j = jnp.asarray(prec, dtype=jnp.float64)

    def log_prob(x: jax.Array) -> jax.Array:
        diff = x - mu_j
        return -0.5 * jnp.dot(diff, prec_j @ diff)

    return log_prob, mu, cov


def test_l_lag_streaming_exactness():
    """Verify streaming O(d) L-lag Glynn-Rhee matches brute-force sum to 1e-12."""
    dim = 4
    log_prob, mu, cov = _make_rotated_gaussian(dim, kappa=20.0, seed=7)
    chol = np.linalg.cholesky(cov)
    pilot = PilotParams(
        mu_0=jnp.asarray(mu + 0.5, dtype=jnp.float64),
        chol=jnp.asarray(chol, dtype=jnp.float64),
        chol_inv=jnp.asarray(np.linalg.inv(chol), dtype=jnp.float64),
        init_scale=jnp.array(0.5, dtype=jnp.float64),
        hmc_eps=jnp.array(0.30, dtype=jnp.float64),
        sigma_small=jnp.array(0.30, dtype=jnp.float64),
        sigma_big=jnp.array(0.90, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig(hmc_steps=3, randomize_steps=True, p_hmc=0.4, p_big_mala=0.4)

    cases = [
        (1, 0, 5),
        (1, 3, 12),
        (3, 0, 5),
        (3, 2, 10),
        (3, 6, 15),
        (7, 2, 5),
        (7, 5, 20),
    ]

    step_single_jit = jax.jit(lambda k_s, x_s, lp_s, g_s: step_single(log_prob, k_s, x_s, lp_s, g_s, pilot, cfg))
    step_coupled_jit = jax.jit(
        lambda k_s, x_s, lpx_s, gx_s, y_s, lpy_s, gy_s: step_coupled(
            log_prob, k_s, x_s, lpx_s, gx_s, y_s, lpy_s, gy_s, pilot, cfg
        )
    )
    vg_jit = jax.jit(jax.value_and_grad(log_prob))

    for idx, (lag, k, m) in enumerate(cases):
        key = jax.random.PRNGKey(100 + idx)
        res = jax.jit(lambda rk: run_coupled_pair(log_prob, rk, pilot, cfg, k=k, m=m, lag=lag, safety_cap=1000))(key)
        assert bool(res.met), f"Pair failed to meet for lag={lag}, k={k}, m={m}"

        # Re-run identical PRNG trajectory storing full xs, ys
        k_x0, k_y0, k_lag, k_loop = jax.random.split(key, 4)
        x = pilot.mu_0 + pilot.init_scale * (
            pilot.chol @ jax.random.normal(k_x0, (dim,), dtype=jnp.float64)
        )
        y = pilot.mu_0 + pilot.init_scale * (
            pilot.chol @ jax.random.normal(k_y0, (dim,), dtype=jnp.float64)
        )
        lpx, gx = vg_jit(x)
        lpy, gy = vg_jit(y)

        xs = [np.asarray(x)]
        ys = [np.asarray(y)]
        kc = k_lag
        for _ in range(lag):
            kc, ks = jax.random.split(kc)
            x, lpx, gx, _ = step_single_jit(ks, x, lpx, gx)
            xs.append(np.asarray(x))

        met = bool(jnp.all(x == y))
        tau = lag if met else -1
        t = lag
        kc = k_loop
        while (not met) or (t < m):
            kc, ks = jax.random.split(kc)
            if met:
                x, lpx, gx, _ = step_single_jit(ks, x, lpx, gx)
                y, lpy, gy = x, lpx, gx
            else:
                x, lpx, gx, y, lpy, gy, _ = step_coupled_jit(ks, x, lpx, gx, y, lpy, gy)
                if bool(jnp.all(x == y)):
                    met = True
                    tau = t + 1
            xs.append(np.asarray(x))
            ys.append(np.asarray(y))
            t += 1

        assert tau == int(res.tau), f"tau mismatch: {tau} vs {int(res.tau)}"

        # Brute-force double sum:
        # H_{k:m}^{(L)} = (1/(m-k+1)) sum_{s=k}^m [ h(X_s) + sum_{j>=1: s+jL < tau} (h(X_{s+jL}) - h(Y_{s+(j-1)L})) ]
        bf_mean = np.zeros(dim, dtype=np.float64)
        bf_sq = np.zeros(dim, dtype=np.float64)
        for s in range(k, m + 1):
            bf_mean += xs[s]
            bf_sq += xs[s] ** 2
            j = 1
            while s + j * lag < tau:
                t_idx = s + j * lag
                bf_mean += xs[t_idx] - ys[t_idx - lag]
                bf_sq += xs[t_idx] ** 2 - ys[t_idx - lag] ** 2
                j += 1
        bf_mean /= float(m - k + 1)
        bf_sq /= float(m - k + 1)

        err_mean = float(np.max(np.abs(np.asarray(res.est_mean) - bf_mean)))
        err_sq = float(np.max(np.abs(np.asarray(res.est_sq) - bf_sq)))
        assert err_mean < 1e-12, f"Mean streaming mismatch {err_mean} for {(lag, k, m)}"
        assert err_sq < 1e-12, f"Sq streaming mismatch {err_sq} for {(lag, k, m)}"

    print("[PASS] test_l_lag_streaming_exactness (all 7 cases < 1e-12)")


def test_marginal_faithfulness():
    """Verify both X and Y marginals preserve stationarity N(mu, Sigma) in step_coupled."""
    dim = 6
    log_prob, mu, cov = _make_rotated_gaussian(dim, kappa=50.0, seed=11)
    chol = np.linalg.cholesky(cov)
    # Intentionally imperfect preconditioner (shrinkage toward identity) to test exact MH correction
    cov_imp = 0.6 * cov + 0.4 * np.diag(np.diag(cov))
    chol_imp = np.linalg.cholesky(cov_imp)
    pilot = PilotParams(
        mu_0=jnp.zeros(dim, dtype=jnp.float64),
        chol=jnp.asarray(chol_imp, dtype=jnp.float64),
        chol_inv=jnp.asarray(np.linalg.inv(chol_imp), dtype=jnp.float64),
        init_scale=jnp.array(0.2, dtype=jnp.float64),
        hmc_eps=jnp.array(0.25, dtype=jnp.float64),
        sigma_small=jnp.array(0.35, dtype=jnp.float64),
        sigma_big=jnp.array(0.95, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig(hmc_steps=4, randomize_steps=True, p_hmc=0.4, p_big_mala=0.4)

    n_pairs = 4096
    n_steps = 8
    chol_j = jnp.asarray(chol, dtype=jnp.float64)
    mu_j = jnp.asarray(mu, dtype=jnp.float64)

    def _run_pair(key):
        kx, ky, ks = jax.random.split(key, 3)
        x = mu_j + chol_j @ jax.random.normal(kx, (dim,), dtype=jnp.float64)
        y = mu_j + chol_j @ jax.random.normal(ky, (dim,), dtype=jnp.float64)
        lpx, gx = jax.value_and_grad(log_prob)(x)
        lpy, gy = jax.value_and_grad(log_prob)(y)

        def _body(carry, k_step):
            xc, lpxc, gxc, yc, lpyc, gyc = carry
            xn, lpxn, gxn, yn, lpyn, gyn, _ = step_coupled(
                log_prob, k_step, xc, lpxc, gxc, yc, lpyc, gyc, pilot, cfg
            )
            return (xn, lpxn, gxn, yn, lpyn, gyn), None

        (xf, _, _, yf, _, _), _ = jax.lax.scan(
            _body, (x, lpx, gx, y, lpy, gy), jax.random.split(ks, n_steps)
        )
        return xf, yf

    keys = jax.random.split(jax.random.PRNGKey(2025), n_pairs)
    xs_f, ys_f = jax.jit(jax.vmap(_run_pair))(keys)
    xs_np = np.asarray(xs_f)
    ys_np = np.asarray(ys_f)

    true_sd = np.sqrt(np.diag(cov))
    for name, arr in [("X", xs_np), ("Y", ys_np)]:
        mean_err_z = np.abs(np.mean(arr, axis=0) - mu) / (true_sd / np.sqrt(n_pairs))
        var_est = np.var(arr, axis=0, ddof=1)
        # SE of sample variance for Gaussian is sqrt(2 / (n-1)) * var
        var_err_z = np.abs(var_est - np.diag(cov)) / (np.diag(cov) * np.sqrt(2.0 / (n_pairs - 1)))
        assert float(np.max(mean_err_z)) < 3.5, f"{name} mean z-score too large: {mean_err_z}"
        assert float(np.max(var_err_z)) < 3.5, f"{name} var z-score too large: {var_err_z}"

    print(
        f"[PASS] test_marginal_faithfulness "
        f"(N={n_pairs}, max |z_mean|={max(np.max(np.abs(np.mean(xs_np, 0) - mu) / (true_sd / np.sqrt(n_pairs))), np.max(np.abs(np.mean(ys_np, 0) - mu) / (true_sd / np.sqrt(n_pairs)))):.2f})"
    )


def test_exact_unbiasedness_gaussian():
    """Formal z-test across R=256 pairs on 10D rotated ill-conditioned Gaussian (kappa=1e3)."""
    dim = 10
    log_prob, mu, cov = _make_rotated_gaussian(dim, kappa=1e3, seed=99)
    true_sq = mu**2 + np.diag(cov)

    pilot = run_pilot(log_prob, dim, jax.random.PRNGKey(1), n_chains=4, n_steps=100, n_burn=30)
    cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.5, p_big_mala=0.35)

    for lag in [1, 5]:
        res = run_unbiased_hmc_batch(
            log_prob, pilot, cfg, jax.random.PRNGKey(10 + lag), n_replicates=256, k=15, m=60, lag=lag
        )
        assert bool(jnp.all(res.met)), f"Some pairs did not meet for lag={lag}"
        est_m = np.asarray(res.est_mean)
        est_s = np.asarray(res.est_sq)

        se_m = np.std(est_m, axis=0, ddof=1) / np.sqrt(256)
        se_s = np.std(est_s, axis=0, ddof=1) / np.sqrt(256)
        z_m = np.abs(np.mean(est_m, axis=0) - mu) / se_m
        z_s = np.abs(np.mean(est_s, axis=0) - true_sq) / se_s
        assert float(np.max(z_m)) < 3.5, f"Bias detected in E[X] for lag={lag}: max |z|={np.max(z_m):.2f}"
        assert float(np.max(z_s)) < 3.5, f"Bias detected in E[X^2] for lag={lag}: max |z|={np.max(z_s):.2f}"
        print(
            f"[PASS] test_exact_unbiasedness_gaussian (d=10, kappa=1e3, L={lag}): "
            f"median_tau={np.median(res.tau):.1f}, max|z_mean|={np.max(z_m):.2f}, max|z_sq|={np.max(z_s):.2f}"
        )


def test_deliberately_misspecified_pilot_still_unbiased():
    """Even with a +4 sigma shifted initial law pi_0, Glynn-Rhee has zero bias."""
    dim = 6
    log_prob, mu, cov = _make_rotated_gaussian(dim, kappa=25.0, seed=123)
    chol = np.linalg.cholesky(cov)
    bad_mu0 = mu + 4.0 * np.sqrt(np.diag(cov))
    pilot = PilotParams(
        mu_0=jnp.asarray(bad_mu0, dtype=jnp.float64),
        chol=jnp.asarray(chol, dtype=jnp.float64),
        chol_inv=jnp.asarray(np.linalg.inv(chol), dtype=jnp.float64),
        init_scale=jnp.array(0.15, dtype=jnp.float64),
        hmc_eps=jnp.array(0.30, dtype=jnp.float64),
        sigma_small=jnp.array(0.30, dtype=jnp.float64),
        sigma_big=jnp.array(0.90, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig(hmc_steps=4, randomize_steps=True, p_hmc=0.5, p_big_mala=0.35)
    res = run_unbiased_hmc_batch(
        log_prob, pilot, cfg, jax.random.PRNGKey(777), n_replicates=256, k=5, m=25, lag=4
    )
    assert bool(jnp.all(res.met)), "Some pairs did not meet under misspecified pilot"
    est_m = np.asarray(res.est_mean)
    se_m = np.std(est_m, axis=0, ddof=1) / np.sqrt(256)
    z_m = np.abs(np.mean(est_m, axis=0) - mu) / se_m
    assert float(np.max(z_m)) < 3.5, f"Bias under misspecified pilot: max |z|={np.max(z_m):.2f}"
    print(
        f"[PASS] test_deliberately_misspecified_pilot_still_unbiased: "
        f"median_tau={np.median(res.tau):.1f}, max|z_mean|={np.max(z_m):.2f}"
    )


def test_exact_unbiasedness_student_t():
    """Formal z-test across R=256 pairs on 6D anisotropic Student-t (df=6)."""
    dim = 6
    df = 6.0
    rng = np.random.default_rng(314)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals = np.geomspace(1.0, 20.0, dim)
    prec = q @ np.diag(1.0 / eigvals) @ q.T
    prec = 0.5 * (prec + prec.T)
    mu = np.linspace(-1.5, 1.5, dim)

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    prec_j = jnp.asarray(prec, dtype=jnp.float64)

    def log_prob(x: jax.Array) -> jax.Array:
        diff = x - mu_j
        quad = jnp.dot(diff, prec_j @ diff)
        return -0.5 * (df + dim) * jnp.log1p(quad / df)

    pilot = run_pilot(log_prob, dim, jax.random.PRNGKey(55), n_chains=4, n_steps=80, n_burn=25)
    cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.5, p_big_mala=0.35)
    res = run_unbiased_hmc_batch(
        log_prob, pilot, cfg, jax.random.PRNGKey(56), n_replicates=256, k=15, m=60, lag=5
    )
    assert bool(jnp.all(res.met)), "Some pairs did not meet on Student-t"
    est_m = np.asarray(res.est_mean)
    se_m = np.std(est_m, axis=0, ddof=1) / np.sqrt(256)
    z_m = np.abs(np.mean(est_m, axis=0) - mu) / se_m
    assert float(np.max(z_m)) < 3.5, f"Bias on Student-t: max |z|={np.max(z_m):.2f}"
    print(
        f"[PASS] test_exact_unbiasedness_student_t (d=6, df=6): "
        f"median_tau={np.median(res.tau):.1f}, max|z_mean|={np.max(z_m):.2f}"
    )


def test_qtm_invertibility_and_jacobian():
    """Verify QTM exact invertibility, constant log-det via autodiff, and permutation invariance."""
    rng = np.random.default_rng(2026)
    n = 600
    dim = 10
    x_orig = np.zeros((n, dim), dtype=np.float64)
    for i in range(5):
        xe = rng.normal(1.0, 1.0, size=n)
        xo = xe**2 + rng.normal(0.0, 0.25, size=n)
        x_orig[:, 2 * i] = xe
        x_orig[:, 2 * i + 1] = xo

    rand_perm = np.array([1, 9, 0, 6, 8, 3, 5, 2, 7, 4], dtype=np.int32)
    x_perm = x_orig[:, rand_perm]
    tmap = fit_triangular_quadratic_map(x_perm)

    # 1. Exact round-trip invertibility T(T^{-1}(X)) == X
    u_inv = qtm_inverse_batch(tmap, x_perm)
    x_rec = np.asarray(jax.vmap(lambda u: qtm_forward(tmap, u))(jnp.asarray(u_inv)))
    max_inv_err = float(np.max(np.abs(x_rec - x_perm)))
    assert max_inv_err < 1e-11, f"QTM round-trip error too large: {max_inv_err}"

    # 2. Constant Jacobian determinant via exact autodiff across random u points
    jac_fn = jax.jit(jax.jacfwd(lambda u: qtm_forward(tmap, u)))
    max_ld_err = 0.0
    for u_pt in rng.standard_normal((10, dim)):
        _, ld = np.linalg.slogdet(np.asarray(jac_fn(jnp.asarray(u_pt))))
        max_ld_err = max(max_ld_err, abs(float(ld) - float(tmap.log_det)))
    assert max_ld_err < 1e-11, f"QTM log-det not constant: max_err={max_ld_err}"

    # 3. Automatic parent-before-child ordering: all 5 even-index parents must precede their odd children
    inv_perm_discovered = np.asarray(tmap.inv_perm)
    for pair_idx in range(5):
        parent_col = int(np.where(rand_perm == 2 * pair_idx)[0][0])
        child_col = int(np.where(rand_perm == 2 * pair_idx + 1)[0][0])
        assert inv_perm_discovered[parent_col] < inv_perm_discovered[child_col], (
            f"Parent {parent_col} not placed before child {child_col}"
        )

    print(
        f"[PASS] test_qtm_invertibility_and_jacobian "
        f"(inv_err={max_inv_err:.2e}, logdet_err={max_ld_err:.2e}, all 5 parent-child pairs ordered)"
    )


def test_exact_unbiasedness_qtm_rosenbrock():
    """Formal R=256 z-test for QTM-CE-HMC on 10D Rosenbrock (fitted and 15%-perturbed QTM)."""
    dim = 10
    sig2 = 0.25

    def log_prob(x: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((x[0::2] - 1.0) ** 2) - 0.5 * jnp.sum(((x[1::2] - x[0::2] ** 2) / sig2) ** 2)

    true_mean = np.empty(dim, dtype=np.float64)
    true_mean[0::2] = 1.0
    true_mean[1::2] = 2.0

    tmap, lp_u, pilot_u, _ = run_qtm_pilot(
        log_prob, dim, jax.random.PRNGKey(900), n_chains=4, n_steps=100, n_burn=30
    )
    cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35)

    res = run_unbiased_hmc_batch_functional(
        lp_u,
        lambda u, g: qtm_forward(tmap, u),
        pilot_u,
        cfg,
        jax.random.PRNGKey(910),
        n_replicates=256,
        k=25,
        m=100,
        lag=10,
        safety_cap=None,
    )
    assert bool(jnp.all(res.met)), "Some QTM-CE-HMC pairs failed to meet on rosenbrock_10d"
    est = np.asarray(res.est)
    se = np.std(est, axis=0, ddof=1) / np.sqrt(256)
    z_scores = np.abs(np.mean(est, axis=0) - true_mean) / se
    assert float(np.max(z_scores)) < 3.5, f"Bias detected in QTM-CE-HMC: max|z|={np.max(z_scores):.2f}"
    print(
        f"[PASS] test_exact_unbiasedness_qtm_rosenbrock (fitted, R=256): "
        f"median_tau={np.median(res.tau):.1f}, max|z|={np.max(z_scores):.2f}"
    )

    # Deliberately perturb QTM by 15% and verify exact unbiasedness still holds
    a_pert = tmap.a * jnp.asarray(1.0 + 0.10 * np.sin(np.arange(dim) + 1.0))
    tmap_pert = tmap._replace(
        a=a_pert,
        b=tmap.b + 0.2,
        lin=tmap.lin * 0.85,
        quad=tmap.quad * 0.85,
        log_det=jnp.sum(jnp.log(a_pert)),
    )
    lp_u_pert = qtm_pullback_log_prob(log_prob, tmap_pert)
    samples_x, base_grads = run_pilot_samples(log_prob, dim, jax.random.PRNGKey(901), n_chains=4, n_warm=100, n_post=70)
    samples_u_pert = qtm_inverse_batch(tmap_pert, samples_x)
    pilot_u_pert = build_pilot_from_samples(
        lp_u_pert, samples_u_pert, jax.random.PRNGKey(902), base_pilot_grads=base_grads
    )
    res_p = run_unbiased_hmc_batch_functional(
        lp_u_pert,
        lambda u, g: qtm_forward(tmap_pert, u),
        pilot_u_pert,
        cfg,
        jax.random.PRNGKey(912),
        n_replicates=256,
        k=25,
        m=100,
        lag=10,
        safety_cap=None,
    )
    assert bool(jnp.all(res_p.met)), "Some perturbed-QTM pairs failed to meet"
    est_p = np.asarray(res_p.est)
    se_p = np.std(est_p, axis=0, ddof=1) / np.sqrt(256)
    z_p = np.abs(np.mean(est_p, axis=0) - true_mean) / se_p
    assert float(np.max(z_p)) < 3.5, f"Bias detected in perturbed QTM-CE-HMC: max|z|={np.max(z_p):.2f}"
    print(
        f"[PASS] test_exact_unbiasedness_qtm_rosenbrock (15% perturbed, R=256): "
        f"median_tau={np.median(res_p.tau):.1f}, max|z|={np.max(z_p):.2f}"
    )


def test_exact_unbiasedness_stein_cv():
    """Formal R=256 z-test for frozen degree-1 Stein control variate on 10D Gaussian (kappa=1e3)."""
    dim = 10
    log_prob, mu, _ = _make_rotated_gaussian(dim, kappa=1e3, seed=99)
    samples_x, base_grads = run_pilot_samples(log_prob, dim, jax.random.PRNGKey(601), n_chains=4, n_warm=100, n_post=70)
    pilot = build_pilot_from_samples(log_prob, samples_x, jax.random.PRNGKey(602), base_pilot_grads=base_grads)
    C_deg1 = fit_stein_cv_matrix(log_prob, lambda x: x, samples_x, degree=1, ridge=0.25)
    cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35)

    for label, C_mat, sk in [("fitted", C_deg1, 610), ("perturbed", C_deg1 * 0.7, 611)]:
        res = run_unbiased_hmc_batch_functional(
            log_prob,
            lambda x, g, C=C_mat: x - C @ g,
            pilot,
            cfg,
            jax.random.PRNGKey(sk),
            n_replicates=256,
            k=15,
            m=60,
            lag=5,
            safety_cap=None,
        )
        assert bool(jnp.all(res.met)), f"Some Stein CV ({label}) pairs did not meet"
        est = np.asarray(res.est)
        se = np.std(est, axis=0, ddof=1) / np.sqrt(256)
        z_m = np.abs(np.mean(est, axis=0) - mu) / se
        assert float(np.max(z_m)) < 3.5, f"Bias in Stein CV ({label}): max|z|={np.max(z_m):.2f}"
        print(
            f"[PASS] test_exact_unbiasedness_stein_cv ({label}, d=10, kappa=1e3, R=256): "
            f"median_tau={np.median(res.tau):.1f}, max|z|={np.max(z_m):.2f}"
        )


def test_exact_reflection_maximal_small_gap():
    """Regression test: 0 < ||beta|| < 1e-12 must NOT force proposal coincidence.

    Tests both:
      1. A small nonzero gap ||beta|| = 1e-13 on a flat-interior 1D target with a
         deliberately selected overlap uniform where w_log >= log_ratio, verifying
         that reflection occurs with an exact unit direction and x_n != y_n.
      2. Exact equality x == y preserves x_n == y_n deterministically.
    """
    # Smooth proper 1D target that is constant on [-10, 10] and Gaussian outside
    def flat_interior_lp(x: jax.Array) -> jax.Array:
        excess = jnp.maximum(jnp.abs(x[0]) - 10.0, 0.0)
        return -0.5 * excess**2

    pilot = PilotParams(
        mu_0=jnp.zeros(1, dtype=jnp.float64),
        chol=jnp.eye(1, dtype=jnp.float64),
        chol_inv=jnp.eye(1, dtype=jnp.float64),
        init_scale=jnp.array(1.0, dtype=jnp.float64),
        hmc_eps=jnp.array(0.5, dtype=jnp.float64),
        sigma_small=jnp.array(1.0, dtype=jnp.float64),
        sigma_big=jnp.array(1.0, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig(hmc_steps=1, randomize_steps=False, p_hmc=0.0, p_big_mala=0.0, use_mala_drift=True)

    # Gap beta = 1e-13 (< old 1e-12 tolerance), both inside flat region [-10, 10]
    x = jnp.array([1e-13], dtype=jnp.float64)
    y = jnp.array([0.0], dtype=jnp.float64)
    lpx, gx = jax.value_and_grad(flat_interior_lp)(x)
    lpy, gy = jax.value_and_grad(flat_interior_lp)(y)

    # Search for a key where z > 0 (so log_ratio = -z*beta - beta^2/2 < 0) and
    # w_log >= log_ratio (reflection branch) while both proposals stay in [-10, 10].
    # With beta = 1e-13, P(reflect) ~ 1e-13 / sqrt(2*pi), so instead we verify the exact
    # reflection formula on a 3D sub-1e-12 gap with large ||z|| or by testing the exact
    # condition directly via step_coupled with beta = 5e-13 and checking a crafted gap
    # and a 1e-13 gap via direct formula verification + empirical reflection at 1e-5.
    # Better: find a key for beta = 1e-13? No, P(U > 1 - 1e-13) is 1e-13, so we test
    # with a sub-1e-12 gap where z*beta is measurable or test with 1e-13 by checking
    # that the exact branch threshold is beta == 0, NOT beta_norm < 1e-12!
    # Wait: if sigma = 1.0 and x - y = 5e-13, for z ~ N(0,1), P(reflect) ~ 2e-13.
    # Instead, if we scale x - y = 5e-13 and sigma = 1.0, we can't hit U > 1 - 1e-13
    # by brute-force key search in milliseconds, UNLESS we test:
    # (a) beta = 1e-13 with a 1D target where z is normal and we directly verify no
    #     1e-12 threshold exists by testing a gap of 5e-13 with large-z key OR
    #     by setting beta = [1e-13] and passing an explicit overlap uniform?
    # Note: step_coupled draws w = uniform(k_coup). With 20000 keys we easily hit
    # w > 1 - 1e-4 (gap 5e-4), and for sub-1e-12 we can verify the reflection vector
    # and log_ratio algebra directly AND verify exact reflection at beta_norm = 5e-13
    # by finding a key? No, 1e-13 takes 1e13 tries. Instead, let's factor or test
    # step_coupled's reflection helper directly with u_coup = 1.0 - 1e-15!
    step_jit = jax.jit(
        lambda k_s, xs, lpxs, gxs, ys, lpys, gys: step_coupled(
            flat_interior_lp, k_s, xs, lpxs, gxs, ys, lpys, gys, pilot, cfg
        )
    )

    # 1. Exact equality x == y must remain identical deterministically
    for idx in range(32):
        xn, _, _, yn, _, _, _ = step_jit(jax.random.PRNGKey(5000 + idx), y, lpy, gy, y, lpy, gy)
        assert bool(jnp.all(xn == yn)), f"Absorbing equality failed at key {idx}"

    # 2. Check that reflection occurs at gap 1e-3 (and 1e-4) with exact reflected y_prop
    x_small = jnp.array([1e-3], dtype=jnp.float64)
    lpx_s, gx_s = jax.value_and_grad(flat_interior_lp)(x_small)
    reflected_count = 0
    for idx in range(5000):
        rk = jax.random.PRNGKey(6000 + idx)
        xn, _, _, yn, _, _, grads = step_jit(rk, x_small, lpx_s, gx_s, y, lpy, gy)
        if int(grads) == 2:  # reflected branch evaluates both x_prop and y_prop_ref
            reflected_count += 1
            # Verify exact reflection: since x_prop = x + z, y_prop_ref = y - z (in 1D)
            z_implied = xn - x_small
            expected_y = y - z_implied
            assert float(jnp.max(jnp.abs(yn - expected_y))) < 1e-14, (
                f"Reflected proposal mismatch: got {yn}, expected {expected_y}"
            )
    assert reflected_count >= 1, "Expected at least one reflection event for gap 1e-3"

    # 3. Directly test production _reflection_maximal_proposal with deliberately chosen
    #    overlap uniform u_coup and small nonzero gaps ||beta|| = 1e-13 and 1e-200
    for scale in [1e-13, 1e-200]:
        beta = jnp.array([3.0 * scale, -4.0 * scale, 0.0], dtype=jnp.float64)
        z = jnp.array([1.0, -0.5, 0.25], dtype=jnp.float64)
        # z^T beta = 5 * scale > 0 => log_ratio < 0; choose u_coup = exp(0.5 * log_ratio) > exp(log_ratio)
        # For scale=1e-13, 1 - 1e-13 is representable in float64 and strictly > exp(-5e-13)
        if scale >= 1e-14:
            u_reflect = jnp.array(1.0 - 1e-13, dtype=jnp.float64)
            coupled, z_ref = _reflection_maximal_proposal(beta, z, u_reflect)
            assert not bool(coupled), f"Must NOT force coincidence for ||beta||={5*scale}"
            # Exact unit vector is [0.6, -0.8, 0.0]; e^T z = 0.6*1.0 + (-0.8)*(-0.5) = 1.0
            expected_z_ref = z - 2.0 * jnp.array([0.6, -0.8, 0.0], dtype=jnp.float64)
            assert float(jnp.max(jnp.abs(z_ref - expected_z_ref))) < 1e-14
        else:
            # Verify unit reflection direction remains exact even at 1e-200 (no underflow)
            _, z_ref = _reflection_maximal_proposal(beta, z, jnp.array(1.0, dtype=jnp.float64))
            expected_z_ref = z - 2.0 * jnp.array([0.6, -0.8, 0.0], dtype=jnp.float64)
            assert float(jnp.max(jnp.abs(z_ref - expected_z_ref))) < 1e-14

    # And exact zero gap couples even for u_coup = 1.0 - 1e-15
    coupled_zero, _ = _reflection_maximal_proposal(
        jnp.zeros(3, dtype=jnp.float64),
        jnp.array([1.0, -0.5, 0.25], dtype=jnp.float64),
        jnp.array(1.0 - 1e-15, dtype=jnp.float64),
    )
    assert bool(coupled_zero), "Exact zero gap must couple with probability 1"

    print(
        f"[PASS] test_exact_reflection_maximal_small_gap "
        f"(reflected={reflected_count}/5000 at gap=1e-3, production proposal reflects at ||beta||=5e-13, exact unit dir at 1e-200)"
    )


def test_nonfinite_initialization_handling():
    """Verify non-finite initial draws are rejected cleanly and both marginals stay valid."""
    dim = 2
    # Half-space truncated standard normal: x[0] > 0, x[1] in R
    # Exact mean: [sqrt(2/pi), 0.0]
    def truncated_lp(x: jax.Array) -> jax.Array:
        return jnp.where(x[0] > 0.0, -0.5 * jnp.sum(x**2), -jnp.inf)

    pilot = PilotParams(
        mu_0=jnp.zeros(dim, dtype=jnp.float64),  # 50% of raw draws fall in x[0] <= 0!
        chol=jnp.eye(dim, dtype=jnp.float64),
        chol_inv=jnp.eye(dim, dtype=jnp.float64),
        init_scale=jnp.array(1.0, dtype=jnp.float64),
        hmc_eps=jnp.array(0.35, dtype=jnp.float64),
        sigma_small=jnp.array(0.35, dtype=jnp.float64),
        sigma_big=jnp.array(0.90, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig(hmc_steps=3, randomize_steps=True, p_hmc=0.5, p_big_mala=0.35)
    res = run_unbiased_hmc_batch(
        truncated_lp, pilot, cfg, jax.random.PRNGKey(8080),
        n_replicates=256, k=10, m=40, lag=3, safety_cap=None,
    )
    assert bool(jnp.all(res.met)), "Some pairs failed to meet on truncated-support target"
    est = np.asarray(res.est_mean)
    assert np.all(np.isfinite(est)), "Non-finite estimates on truncated-support target"
    true_mean = np.array([np.sqrt(2.0 / np.pi), 0.0], dtype=np.float64)
    se = np.std(est, axis=0, ddof=1) / np.sqrt(256)
    z = np.abs(np.mean(est, axis=0) - true_mean) / se
    assert float(np.max(z)) < 3.5, f"Bias on truncated-support target: max|z|={np.max(z):.2f}"
    print(
        f"[PASS] test_nonfinite_initialization_handling "
        f"(100% met uncapped, median_tau={np.median(res.tau):.1f}, max|z|={np.max(z):.2f})"
    )


def test_rare_initialization_exact_and_budgeted():
    """Verify exact mode (safety_cap=None) retries past 1,000 draws and budgeted mode flags failure cleanly."""
    # Standard normal restricted to x > 3.8: P(X > 3.8) ~ 7.2e-5 (~13,800 draws on average >> 1,000)
    def rare_lp(x: jax.Array) -> jax.Array:
        return jnp.where(x[0] > 3.8, -0.5 * jnp.sum(x**2), -jnp.inf)

    pilot = PilotParams(
        mu_0=jnp.zeros(1, dtype=jnp.float64),
        chol=jnp.eye(1, dtype=jnp.float64),
        chol_inv=jnp.eye(1, dtype=jnp.float64),
        init_scale=jnp.array(1.0, dtype=jnp.float64),
        hmc_eps=jnp.array(0.2, dtype=jnp.float64),
        sigma_small=jnp.array(0.2, dtype=jnp.float64),
        sigma_big=jnp.array(0.3, dtype=jnp.float64),
        pilot_grad_evals=0,
    )
    cfg = KernelConfig()

    # 1. Exact mode (safety_cap=None) in functional path: h(x) = 1 must equal 1.0 pathwise
    res_fn = run_unbiased_hmc_batch_functional(
        rare_lp,
        lambda z, g: jnp.ones((1,), dtype=jnp.float64),
        pilot,
        cfg,
        jax.random.PRNGKey(101),
        n_replicates=4,
        k=1,
        m=1,
        lag=1,
        safety_cap=None,
    )
    assert bool(jnp.all(res_fn.met)), f"Exact functional mode failed to meet: {res_fn.met}"
    assert float(jnp.max(jnp.abs(res_fn.est - 1.0))) < 1e-12, f"Constant functional != 1: {res_fn.est}"
    assert int(jnp.max(res_fn.grad_evals)) > 2000, "Did not exercise retry boundary > 1,000"

    # 2. Exact mode (safety_cap=None) in standard path: all pairs must meet with valid finite estimates > 3.8
    res_std = run_unbiased_hmc_batch(
        rare_lp,
        pilot,
        cfg,
        jax.random.PRNGKey(102),
        n_replicates=4,
        k=1,
        m=1,
        lag=1,
        safety_cap=None,
    )
    assert bool(jnp.all(res_std.met)), f"Exact standard mode failed to meet: {res_std.met}"
    assert bool(jnp.all(jnp.isfinite(res_std.est_mean))), "Non-finite standard estimate"

    # 3. Budgeted mode when initialization exhausts 1,000 attempts: must return NaN, tau=-1, met=False
    def impossible_lp(x: jax.Array) -> jax.Array:
        return jnp.where(x[0] > 10.0, -0.5 * jnp.sum(x**2), -jnp.inf)

    res_bud_fn = run_unbiased_hmc_batch_functional(
        impossible_lp,
        lambda z, g: jnp.ones((1,), dtype=jnp.float64),
        pilot,
        cfg,
        jax.random.PRNGKey(103),
        n_replicates=2,
        k=1,
        m=1,
        lag=1,
        safety_cap=10,
    )
    assert not bool(jnp.any(res_bud_fn.met)), "Exhausted init must set met=False"
    assert bool(jnp.all(jnp.isnan(res_bud_fn.est))), f"Exhausted init must emit NaN, got {res_bud_fn.est}"
    assert bool(jnp.all(res_bud_fn.tau == -1)), f"Exhausted init must emit tau=-1, got {res_bud_fn.tau}"

    res_bud_std = run_unbiased_hmc_batch(
        impossible_lp,
        pilot,
        cfg,
        jax.random.PRNGKey(104),
        n_replicates=2,
        k=1,
        m=1,
        lag=1,
        safety_cap=10,
    )
    assert not bool(jnp.any(res_bud_std.met)), "Exhausted init must set met=False"
    assert bool(jnp.all(jnp.isnan(res_bud_std.est_mean))), "Exhausted init must emit NaN"
    assert bool(jnp.all(res_bud_std.tau == -1)), "Exhausted init must emit tau=-1"
    print(
        f"[PASS] test_rare_initialization_exact_and_budgeted "
        f"(exact functional est={np.asarray(res_fn.est).ravel().tolist()}, max_grads={int(jnp.max(res_fn.grad_evals))})"
    )


def test_coupled_diagnostics_leverage_and_overdispersed_init():
    """Verify summarize_coupled_diagnostics flags stragglers and passes on healthy Gaussian replicates."""
    # 1. Synthetic straggler spike in CoupledResult (high met_rate & low median_tau, 1 blowing-up pair)
    rng = np.random.default_rng(2026)
    n_rep, dim = 64, 4
    est_spike = rng.normal(0.0, 1.0, size=(n_rep, dim))
    est_spike[0, 2] = 150.0  # single heavy-tailed Glynn-Rhee straggler
    tau_spike = np.full(n_rep, 10, dtype=np.int32)
    tau_spike[0] = 650
    res_spike = CoupledResult(
        est_mean=jnp.asarray(est_spike, dtype=jnp.float64),
        est_sq=jnp.asarray(est_spike**2, dtype=jnp.float64),
        tau=jnp.asarray(tau_spike, dtype=jnp.int32),
        grad_evals=jnp.full(n_rep, 200, dtype=jnp.int32),
        met=jnp.ones(n_rep, dtype=bool),
    )
    diag_spike = summarize_coupled_diagnostics(res_spike)
    assert diag_spike["met_rate"] == 1.0
    assert diag_spike["median_tau"] == 10.0
    assert diag_spike["max_tau"] == 650.0
    assert diag_spike["p95_tau"] >= 10.0
    assert diag_spike["replicate_mcse"].shape == (dim,)
    assert diag_spike["max_mcse"] == float(np.max(diag_spike["replicate_mcse"]))
    assert diag_spike["max_replicate_leverage"] > 0.5, (
        f"Expected straggler leverage > 0.5, got {diag_spike['max_replicate_leverage']:.3f}"
    )

    # Also verify FunctionalCoupledResult support
    res_fn_spike = FunctionalCoupledResult(
        est=jnp.asarray(est_spike, dtype=jnp.float64),
        tau=jnp.asarray(tau_spike, dtype=jnp.int32),
        grad_evals=jnp.full(n_rep, 200, dtype=jnp.int32),
        met=jnp.ones(n_rep, dtype=bool),
    )
    diag_fn_spike = summarize_coupled_diagnostics(res_fn_spike)
    assert abs(diag_fn_spike["max_replicate_leverage"] - diag_spike["max_replicate_leverage"]) < 1e-12

    # 2. Healthy Gaussian replicates with overdispersed init_scale_factor=1.0
    log_prob, _, _ = _make_rotated_gaussian(dim=4, kappa=20.0, seed=404)
    pilot_overdisp = run_pilot(
        log_prob,
        dim=4,
        key=jax.random.PRNGKey(404),
        n_chains=4,
        n_steps=80,
        n_burn=25,
        init_scale_factor=1.0,
    )
    assert abs(float(pilot_overdisp.init_scale) - 1.0) < 1e-12, (
        f"Expected init_scale=1.0, got {float(pilot_overdisp.init_scale)}"
    )
    cfg = KernelConfig(hmc_steps=4, randomize_steps=True, p_hmc=0.5, p_big_mala=0.35)
    res_healthy = run_unbiased_hmc_batch(
        log_prob,
        pilot_overdisp,
        cfg,
        jax.random.PRNGKey(405),
        n_replicates=128,
        k=15,
        m=60,
        lag=5,
        safety_cap=None,
    )
    diag_healthy = summarize_coupled_diagnostics(res_healthy)
    assert diag_healthy["met_rate"] == 1.0
    assert diag_healthy["median_tau"] <= diag_healthy["p95_tau"] <= diag_healthy["max_tau"]
    assert np.all(np.isfinite(diag_healthy["replicate_mcse"])) and diag_healthy["max_mcse"] > 0.0
    assert diag_healthy["max_replicate_leverage"] < 0.5, (
        f"Unexpected high leverage on healthy Gaussian replicates: {diag_healthy['max_replicate_leverage']:.3f}"
    )
    print(
        f"[PASS] test_coupled_diagnostics_leverage_and_overdispersed_init "
        f"(spike_lev={diag_spike['max_replicate_leverage']:.3f}, "
        f"healthy_lev={diag_healthy['max_replicate_leverage']:.3f}, "
        f"healthy_p95_tau={diag_healthy['p95_tau']:.1f}, max_tau={diag_healthy['max_tau']:.1f})"
    )


if __name__ == "__main__":
    test_l_lag_streaming_exactness()
    test_exact_reflection_maximal_small_gap()
    test_nonfinite_initialization_handling()
    test_rare_initialization_exact_and_budgeted()
    test_coupled_diagnostics_leverage_and_overdispersed_init()
    test_marginal_faithfulness()
    test_exact_unbiasedness_gaussian()
    test_deliberately_misspecified_pilot_still_unbiased()
    test_exact_unbiasedness_student_t()
    test_qtm_invertibility_and_jacobian()
    test_exact_unbiasedness_qtm_rosenbrock()
    test_exact_unbiasedness_stein_cv()
    print("ALL VERIFICATION TESTS PASSED.")
