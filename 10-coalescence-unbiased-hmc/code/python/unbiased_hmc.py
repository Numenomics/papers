"""Exact Unbiased Parallel Hamiltonian Monte Carlo via Coalescence Engineering.

Pure-JAX, strictly exact implementation of:
  1. Pilot-conditioned frozen preconditioning (Phase 1): fits frozen initial law
     pi_0 = N(mu_0, init_scale^2 * L L^T), Cholesky preconditioner L = chol(Sigma_0),
     and step scales (eps_hmc, sigma_small, sigma_big). Conditioning on the pilot
     preserves exact finite-sample unbiasedness by the law of total expectation.
  2. Frozen Phase-1 invertible lower-triangular quadratic transport map (QTM-CE-HMC):
     permutation-invariant quadratic diffeomorphism x = T(u) with constant Jacobian
     determinant log |det J_T(u)| = sum_j log(a_j), flattening nonlinear curved
     valleys while preserving exact Theorem 1 unbiasedness.
  3. Optional frozen Phase-1 zero-mean Langevin-Stein control variates (degree 1 or 2)
     reusing Phase-2 target gradients at zero extra gradient cost.
  4. Three-regime contractive coupled kernel (Phase 2): fixed mixture of
       (a) synchronously coupled preconditioned HMC (macro-contraction),
       (b) meso-scale reflection-maximal preconditioned MALA (sigma_big),
       (c) micro-scale reflection-maximal preconditioned MALA (sigma_small),
     all in whitened coordinates with common Metropolis-Hastings uniforms, zero
     pair-rescue teleports, and zero mid-run adaptation.
  5. Exact untruncated L-lag Glynn-Rhee telescoping estimator (Biswas et al., 2019;
     Jacob, O'Leary & Atchade, 2020), computed in O(d) streaming memory and
     batchable across R independent pairs via jax.vmap.

Also provides faithful baseline kernels for benchmarking:
  - HJ19: Heng & Jacob (2019) synchronously coupled HMC + maximal-coupled RWMH.
  - Iso-CHMC: Unpreconditioned (L = I) synchronous HMC + two-scale reflection MALA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


class PilotParams(NamedTuple):
    """Frozen parameters learned in Phase 1 (pilot) and held constant in Phase 2."""

    mu_0: jax.Array          # (d,) initial mean
    chol: jax.Array          # (d, d) lower Cholesky factor L of Sigma_0
    chol_inv: jax.Array      # (d, d) L^{-1}
    init_scale: jax.Array    # scalar: pi_0 = N(mu_0, init_scale^2 * L L^T)
    hmc_eps: jax.Array       # scalar HMC leapfrog step size
    sigma_small: jax.Array   # scalar micro-scale MALA/RWMH step size
    sigma_big: jax.Array     # scalar meso-scale MALA/RWMH step size
    pilot_grad_evals: int    # total gradient evaluations spent in pilot


class KernelConfig(NamedTuple):
    """Static kernel hyperparameters for the frozen mixture kernel."""

    hmc_steps: int = 5
    randomize_steps: bool = True
    p_hmc: float = 0.50
    p_big_mala: float = 0.35
    drift_kappa: float = 1.5
    use_mala_drift: bool = True  # False => RWMH maximal coupling (HJ19)


class CoupledResult(NamedTuple):
    """Output of a single coupled pair (or batched via jax.vmap over R pairs)."""

    est_mean: jax.Array      # (d,) unbiased estimate of E_pi[X]
    est_sq: jax.Array        # (d,) unbiased estimate of E_pi[X^2]
    tau: jax.Array           # int32 meeting time tau^{(L)}
    grad_evals: jax.Array    # int32 total gradient evaluations for this pair
    met: jax.Array           # bool whether chains coalesced before safety_cap


class TriangularQuadraticMap(NamedTuple):
    """Frozen invertible lower-triangular quadratic diffeomorphism x = T(u).

    In permuted coordinates y = x[perm], for j = 0..d-1:
        y_j = b_j + a_j * u_j + sum_{k < j} lin[j, k] * u_k + sum_{k < j} quad[j, k] * u_k^2
    with a_j > 0. The Jacobian J_T(u) is lower-triangular (up to permutation) with
    constant diagonal a_j, so log |det J_T(u)| = sum_j log(a_j) is strictly constant
    with zero extra Jacobian-gradient overhead.
    """

    perm: jax.Array       # (d,) int32: y[j] = x[perm[j]]
    inv_perm: jax.Array   # (d,) int32: x[i] = y[inv_perm[i]]
    a: jax.Array          # (d,) float64 > 0
    b: jax.Array          # (d,) float64
    lin: jax.Array        # (d, d) float64 strictly lower-triangular
    quad: jax.Array       # (d, d) float64 strictly lower-triangular
    log_det: jax.Array    # scalar float64 = sum(log(a))


class FunctionalCoupledResult(NamedTuple):
    """Output of a single functional coupled pair (or batched via jax.vmap)."""

    est: jax.Array           # (p,) unbiased estimate of E_pi[eval_fn(Z, grad_Z)]
    tau: jax.Array           # int32 meeting time tau^{(L)}
    grad_evals: jax.Array    # int32 total gradient evaluations for this pair
    met: jax.Array           # bool whether chains coalesced before safety_cap


def _safe_val_and_grad(
    log_prob: Callable[[jax.Array], jax.Array],
    x: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate log_prob and gradient; sanitize non-finite values to -inf / 0."""
    lp, g = jax.value_and_grad(log_prob)(x)
    finite = jnp.isfinite(lp) & jnp.all(jnp.isfinite(g))
    lp_safe = jnp.where(finite, lp, -jnp.inf)
    g_safe = jnp.where(finite, g, jnp.zeros_like(g))
    return lp_safe, g_safe


def run_pilot_samples(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_chains: int = 4,
    n_warm: int = 100,
    n_post: int = 70,
) -> tuple[np.ndarray, int]:
    """Run short BlackJAX NUTS pilot chains and return pooled samples + approx grad evals."""
    import blackjax

    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

    def _nuts_pilot_chain(ck: jax.Array):
        k_i, k_w, k_r = jax.random.split(ck, 3)
        pos0 = jax.random.normal(k_i, (dim,), dtype=jnp.float64) * 0.25
        (state, params), adapt_info = warmup.run(k_w, pos0, num_steps=n_warm)
        warm_steps = jnp.sum(adapt_info.info.num_integration_steps)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, ks):
            st_n, info = kernel(ks, st)
            return st_n, (st_n.position, info.num_integration_steps)

        _, (pos_seq, steps_seq) = jax.lax.scan(_step, state, jax.random.split(k_r, n_post))
        return pos_seq, warm_steps + jnp.sum(steps_seq) + 1

    samples_all, total_steps = jax.jit(jax.vmap(_nuts_pilot_chain))(
        jax.random.split(key, n_chains)
    )
    samples_np = np.asarray(samples_all, dtype=np.float64).reshape(-1, dim)
    finite_mask = np.all(np.isfinite(samples_np), axis=1)
    samples_np = samples_np[finite_mask]
    pilot_grads = int(jnp.sum(total_steps))
    return samples_np, pilot_grads


def build_pilot_from_samples(
    log_prob: Callable[[jax.Array], jax.Array],
    samples_np: np.ndarray,
    key: jax.Array,
    base_pilot_grads: int,
    dim: int | None = None,
    target_acc: float = 0.75,
    precondition: bool = True,
    init_scale_factor: float = 0.20,
    shrinkage: float = 0.15,
) -> PilotParams:
    """Construct frozen PilotParams from Phase-1 samples plus 40-step whitened calibration."""
    if dim is None:
        dim = int(samples_np.shape[1])

    if precondition:
        if samples_np.shape[0] >= max(8, dim + 2):
            mu_0 = np.mean(samples_np, axis=0)
            cov_emp = np.cov(samples_np, rowvar=False)
            if cov_emp.ndim == 0:
                cov_emp = np.array([[float(cov_emp)]], dtype=np.float64)
        else:
            mu_0 = np.zeros(dim, dtype=np.float64)
            cov_emp = np.eye(dim, dtype=np.float64)

        diag_var = np.clip(np.diag(cov_emp), 1e-8, 1e6)
        lam = float(np.clip(shrinkage, 0.05, 0.90))
        if samples_np.shape[0] < 3 * dim:
            lam = max(lam, 0.35)
        cov_0 = (1.0 - lam) * cov_emp + lam * np.diag(diag_var)
        jitter = 1e-6 * float(np.mean(diag_var))
        chol_np = None
        for _ in range(8):
            try:
                chol_np = np.linalg.cholesky(cov_0 + jitter * np.eye(dim))
                break
            except np.linalg.LinAlgError:
                jitter = max(jitter * 10.0, 1e-6)
        if chol_np is None:
            chol_np = np.diag(np.sqrt(diag_var))
        chol_inv_np = np.linalg.inv(chol_np)
    else:
        mu_0 = np.mean(samples_np, axis=0) if samples_np.shape[0] >= 2 else np.zeros(dim, dtype=np.float64)
        chol_np = np.eye(dim, dtype=np.float64)
        chol_inv_np = np.eye(dim, dtype=np.float64)

    val_grad = jax.jit(lambda x: _safe_val_and_grad(log_prob, x))
    chol_j = jnp.asarray(chol_np, dtype=jnp.float64)
    mu0_j = jnp.asarray(mu_0, dtype=jnp.float64)
    n_cal = 40
    n_lf_cal = 5

    def _calibrate_eps(ck: jax.Array):
        k_i, k_l = jax.random.split(ck)
        x0 = mu0_j + 0.1 * (chol_j @ jax.random.normal(k_i, (dim,), dtype=jnp.float64))
        lp0, g0 = val_grad(x0)
        init_eps = 0.30 * (dim ** -0.25) if precondition else 0.05
        log_eps0 = jnp.log(jnp.array(init_eps, dtype=jnp.float64))

        def _cal_step(carry, inputs):
            x, lp, g, log_eps = carry
            t_idx, sk = inputs
            k_p, k_u = jax.random.split(sk)
            eps = jnp.exp(log_eps)
            p0 = jax.random.normal(k_p, (dim,), dtype=jnp.float64)
            qp, lpp, gp, pp, okp = _leapfrog_whitened(
                log_prob, x, g, p0, chol_j, eps, jnp.array(n_lf_cal, dtype=jnp.int32)
            )
            la = jnp.where(okp, (lpp - 0.5 * jnp.sum(pp**2)) - (lp - 0.5 * jnp.sum(p0**2)), -jnp.inf)
            la = jnp.where(jnp.isfinite(la), la, -jnp.inf)
            acc_p = jnp.exp(jnp.minimum(0.0, la))
            accept = jnp.log(jax.random.uniform(k_u, dtype=jnp.float64)) < la
            xn = jnp.where(accept, qp, x)
            lpn = jnp.where(accept, lpp, lp)
            gn = jnp.where(accept, gp, g)
            gamma = 0.55 / (jnp.power(t_idx + 1.0, 0.60) + 2.0)
            le_n = jnp.clip(log_eps + gamma * (acc_p - target_acc), jnp.log(1e-4), jnp.log(0.9))
            return (xn, lpn, gn, le_n), jnp.exp(le_n)

        _, eps_seq = jax.lax.scan(
            _cal_step,
            (x0, lp0, g0, log_eps0),
            (jnp.arange(n_cal, dtype=jnp.float64), jax.random.split(k_l, n_cal)),
        )
        return jnp.median(eps_seq[n_cal // 2 :])

    cal_eps_all = jax.jit(jax.vmap(_calibrate_eps))(jax.random.split(key, 2))
    pilot_grads = int(base_pilot_grads) + int(2 * (1 + n_cal * n_lf_cal))
    hmc_eps_val = float(np.clip(np.median(np.asarray(cal_eps_all)), 1e-4, 0.80))
    sigma_small_val = float(np.clip(0.95 * hmc_eps_val, 1e-4, 0.70))
    sigma_big_val = float(np.clip(2.40 * hmc_eps_val, 3e-4, 1.80))

    return PilotParams(
        mu_0=jnp.asarray(mu_0, dtype=jnp.float64),
        chol=jnp.asarray(chol_np, dtype=jnp.float64),
        chol_inv=jnp.asarray(chol_inv_np, dtype=jnp.float64),
        init_scale=jnp.asarray(init_scale_factor, dtype=jnp.float64),
        hmc_eps=jnp.asarray(hmc_eps_val, dtype=jnp.float64),
        sigma_small=jnp.asarray(sigma_small_val, dtype=jnp.float64),
        sigma_big=jnp.asarray(sigma_big_val, dtype=jnp.float64),
        pilot_grad_evals=pilot_grads,
    )


def run_pilot(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_chains: int = 4,
    n_steps: int = 120,
    n_burn: int = 40,
    n_leapfrog: int = 4,
    target_acc: float = 0.75,
    precondition: bool = True,
    init_scale_factor: float = 0.20,
    shrinkage: float = 0.15,
) -> PilotParams:
    """Phase 1: Two-stage frozen pilot to fit (mu_0, L, hmc_eps, sigma_small, sigma_big).

    Stage 1a runs `n_chains` short adaptive HMC chains (using BlackJAX window
    adaptation when preconditioning, or diagonal adaptive HMC) to estimate frozen
    posterior mean mu_0 and shrunk Cholesky preconditioner L = chol(Sigma_0).
    Stage 1b runs a short 40-step Robbins-Monro calibration directly in the frozen
    L-whitened coordinates to tune hmc_eps to `target_acc`, guaranteeing high
    acceptance in Phase 2. All parameters are strictly frozen before Phase 2.

    The frozen Phase-2 initial law is `pi_0 = N(mu_0, init_scale_factor^2 * L L^T)`.
    The default `init_scale_factor = 0.20` preserves backward compatibility with
    archived unimodal benchmarks; when screening potentially multimodal targets,
    set `init_scale_factor = 1.0` for overdispersed starts so opposite-mode
    stragglers are not masked by tightly concentrated initializations.
    """
    k_s1, k_s2 = jax.random.split(key)

    if precondition:
        n_warm = max(60, n_steps)
        n_post = max(50, n_steps - n_burn)
        samples_np, pilot_grads = run_pilot_samples(
            log_prob, dim, k_s1, n_chains=n_chains, n_warm=n_warm, n_post=n_post
        )
    else:
        val_grad = jax.jit(lambda x: _safe_val_and_grad(log_prob, x))

        def _iso_pilot_chain(ck: jax.Array):
            k_i, k_l = jax.random.split(ck)
            x0 = jax.random.normal(k_i, (dim,), dtype=jnp.float64) * 0.25
            lp0, g0 = val_grad(x0)
            log_eps0 = jnp.log(jnp.array(0.10, dtype=jnp.float64))

            def _step(carry, inputs):
                x, lp, g, log_eps = carry
                t_idx, sk = inputs
                k_p, k_u = jax.random.split(sk)
                eps = jnp.exp(log_eps)
                p0 = jax.random.normal(k_p, (dim,), dtype=jnp.float64)
                p = p0 + 0.5 * eps * g

                def _lf(i, lf_c):
                    qc, pc, lpc, gc, okc = lf_c
                    qn = qc + eps * pc
                    lpn, gn = val_grad(qn)
                    okn = okc & jnp.isfinite(lpn)
                    pn = jnp.where(i < n_leapfrog - 1, pc + eps * gn, pc + 0.5 * eps * gn)
                    return (qn, pn, lpn, gn, okn)

                qp, pp, lpp, gp, okp = jax.lax.fori_loop(
                    0, n_leapfrog, _lf, (x, p, lp, g, jnp.array(True))
                )
                la = jnp.where(okp, (lpp - 0.5 * jnp.sum(pp**2)) - (lp - 0.5 * jnp.sum(p0**2)), -jnp.inf)
                la = jnp.where(jnp.isfinite(la), la, -jnp.inf)
                acc_p = jnp.exp(jnp.minimum(0.0, la))
                accept = jnp.log(jax.random.uniform(k_u, dtype=jnp.float64)) < la
                xn = jnp.where(accept, qp, x)
                lpn = jnp.where(accept, lpp, lp)
                gn = jnp.where(accept, gp, g)
                gamma = 0.5 / (jnp.power(t_idx + 1.0, 0.65) + 3.0)
                le_n = jnp.clip(log_eps + gamma * (acc_p - target_acc), jnp.log(1e-4), jnp.log(1.0))
                return (xn, lpn, gn, le_n), xn

            _, xs = jax.lax.scan(
                _step,
                (x0, lp0, g0, log_eps0),
                (jnp.arange(n_steps, dtype=jnp.float64), jax.random.split(k_l, n_steps)),
            )
            return xs[n_burn:]

        samples_all = jax.jit(jax.vmap(_iso_pilot_chain))(jax.random.split(k_s1, n_chains))
        samples_np = np.asarray(samples_all, dtype=np.float64).reshape(-1, dim)
        finite_mask = np.all(np.isfinite(samples_np), axis=1)
        samples_np = samples_np[finite_mask]
        pilot_grads = int(n_chains * (1 + n_steps * n_leapfrog))

    return build_pilot_from_samples(
        log_prob,
        samples_np,
        k_s2,
        base_pilot_grads=pilot_grads,
        dim=dim,
        target_acc=target_acc,
        precondition=precondition,
        init_scale_factor=init_scale_factor,
        shrinkage=shrinkage,
    )


def run_laplace_pilot(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    target_acc: float = 0.75,
    init_scale_factor: float = 1.0,
    max_lbfgs_iter: int = 200,
) -> PilotParams:
    """Fast L-BFGS / Laplace (#04-style) Phase-1 pilot avoiding sequential NUTS warmup.

    Finds the MAP mu_0 via L-BFGS-B, evaluates the negative Hessian -H(mu_0) via
    forward-over-reverse AD (counted as `dim` gradient equivalents), forms the
    stabilized inverse-Hessian Cholesky factor S = chol(H^{-1}), and runs the
    same 40-step whitened HMC step-size calibration as `build_pilot_from_samples`.
    """
    from scipy.optimize import minimize

    val_grad_jit = jax.jit(lambda x: _safe_val_and_grad(log_prob, x))
    grad_counter = [0]

    def _neg_obj_and_grad(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        grad_counter[0] += 1
        lp, g = val_grad_jit(jnp.asarray(x_np, dtype=jnp.float64))
        lp_f = float(lp)
        g_np = np.asarray(g, dtype=np.float64)
        if not np.isfinite(lp_f) or not np.all(np.isfinite(g_np)):
            return 1e30, np.zeros(dim, dtype=np.float64)
        return -lp_f, -g_np

    k_init, k_cal = jax.random.split(key)
    x0 = np.asarray(jax.random.normal(k_init, (dim,), dtype=jnp.float64) * 0.1, dtype=np.float64)
    opt = minimize(
        _neg_obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_lbfgs_iter, "gtol": 1e-6, "ftol": 1e-12},
    )
    mu_0 = np.asarray(opt.x, dtype=np.float64)

    # Exact negative Hessian via forward-over-reverse AD (cost: dim HVPs ~= dim grad-equivs)
    hess_fn = jax.jit(jax.hessian(log_prob))
    neg_h = -np.asarray(hess_fn(jnp.asarray(mu_0, dtype=jnp.float64)), dtype=np.float64)
    neg_h = 0.5 * (neg_h + neg_h.T)
    eigvals, eigvecs = np.linalg.eigh(neg_h)
    eigvals_spd = np.maximum(eigvals, 1e-6)
    cov_0 = (eigvecs * (1.0 / eigvals_spd)[None, :]) @ eigvecs.T
    cov_0 = 0.5 * (cov_0 + cov_0.T)
    chol_np = np.linalg.cholesky(cov_0 + 1e-10 * np.eye(dim))
    chol_inv_np = np.linalg.inv(chol_np)

    # Count L-BFGS gradient calls + 2*dim gradient equivalents for Hessian AD
    base_pilot_grads = int(grad_counter[0] + 2 * dim)

    # Same 40-step whitened Robbins-Monro calibration as build_pilot_from_samples
    chol_j = jnp.asarray(chol_np, dtype=jnp.float64)
    mu0_j = jnp.asarray(mu_0, dtype=jnp.float64)
    n_cal = 40
    n_lf_cal = 5

    def _calibrate_eps(ck: jax.Array):
        k_i, k_l = jax.random.split(ck)
        xc0 = mu0_j + 0.1 * (chol_j @ jax.random.normal(k_i, (dim,), dtype=jnp.float64))
        lp0, g0 = val_grad_jit(xc0)
        init_eps = 0.30 * (dim ** -0.25)
        log_eps0 = jnp.log(jnp.array(init_eps, dtype=jnp.float64))

        def _cal_step(carry, inputs):
            x, lp, g, log_eps = carry
            t_idx, sk = inputs
            k_p, k_u = jax.random.split(sk)
            eps = jnp.exp(log_eps)
            p0 = jax.random.normal(k_p, (dim,), dtype=jnp.float64)
            qp, lpp, gp, pp, okp = _leapfrog_whitened(
                log_prob, x, g, p0, chol_j, eps, jnp.array(n_lf_cal, dtype=jnp.int32)
            )
            la = jnp.where(okp, (lpp - 0.5 * jnp.sum(pp**2)) - (lp - 0.5 * jnp.sum(p0**2)), -jnp.inf)
            la = jnp.where(jnp.isfinite(la), la, -jnp.inf)
            acc_p = jnp.exp(jnp.minimum(0.0, la))
            accept = jnp.log(jax.random.uniform(k_u, dtype=jnp.float64)) < la
            xn = jnp.where(accept, qp, x)
            lpn = jnp.where(accept, lpp, lp)
            gn = jnp.where(accept, gp, g)
            gamma = 0.55 / (jnp.power(t_idx + 1.0, 0.60) + 2.0)
            le_n = jnp.clip(log_eps + gamma * (acc_p - target_acc), jnp.log(1e-4), jnp.log(0.9))
            return (xn, lpn, gn, le_n), jnp.exp(le_n)

        _, eps_seq = jax.lax.scan(
            _cal_step,
            (xc0, lp0, g0, log_eps0),
            (jnp.arange(n_cal, dtype=jnp.float64), jax.random.split(k_l, n_cal)),
        )
        return jnp.median(eps_seq[n_cal // 2 :])

    cal_eps_all = jax.jit(jax.vmap(_calibrate_eps))(jax.random.split(k_cal, 2))
    pilot_grads = int(base_pilot_grads) + int(2 * (1 + n_cal * n_lf_cal))
    hmc_eps_val = float(np.clip(np.median(np.asarray(cal_eps_all)), 1e-4, 0.80))
    sigma_small_val = float(np.clip(0.95 * hmc_eps_val, 1e-4, 0.70))
    sigma_big_val = float(np.clip(2.40 * hmc_eps_val, 3e-4, 1.80))

    return PilotParams(
        mu_0=jnp.asarray(mu_0, dtype=jnp.float64),
        chol=jnp.asarray(chol_np, dtype=jnp.float64),
        chol_inv=jnp.asarray(chol_inv_np, dtype=jnp.float64),
        init_scale=jnp.asarray(init_scale_factor, dtype=jnp.float64),
        hmc_eps=jnp.asarray(hmc_eps_val, dtype=jnp.float64),
        sigma_small=jnp.asarray(sigma_small_val, dtype=jnp.float64),
        sigma_big=jnp.asarray(sigma_big_val, dtype=jnp.float64),
        pilot_grad_evals=pilot_grads,
    )


def _fit_quad_r2(src: np.ndarray, dst: np.ndarray, ridge: float = 1e-4) -> float:
    """R^2 of predicting dst from [1, src, src^2]."""
    y = dst - np.mean(dst)
    ss_tot = float(np.sum(y**2))
    if ss_tot < 1e-12:
        return 0.0
    s_std = (src - np.mean(src)) / (np.std(src) + 1e-12)
    X = np.column_stack([np.ones_like(s_std), s_std, s_std**2])
    coef = np.linalg.solve(X.T @ X + ridge * np.eye(3), X.T @ dst)
    resid = dst - X @ coef
    return float(max(0.0, 1.0 - np.sum(resid**2) / ss_tot))


def fit_triangular_quadratic_map(
    samples_np: np.ndarray,
    ridge_lin: float = 1e-2,
    ridge_quad: float = 1e-1,
    quad_r2_thresh: float = 0.04,
) -> TriangularQuadraticMap:
    """Fit a frozen permutation-invariant lower-triangular quadratic map from Phase-1 samples.

    1. Discovers variable ordering via pairwise asymmetric quadratic predictability
       Delta R^2_{j -> k} = R^2_quad(k <- j) - R^2_quad(j <- k), placing valley parents
       before children with no problem-specific hardcoding.
    2. Fits sequential lower-triangular linear + gated quadratic regressions.
    """
    n_samples, dim = samples_np.shape

    out_score = np.zeros(dim, dtype=np.float64)
    for j in range(dim):
        for k in range(j + 1, dim):
            r2_kj = _fit_quad_r2(samples_np[:, j], samples_np[:, k])
            r2_jk = _fit_quad_r2(samples_np[:, k], samples_np[:, j])
            diff = r2_kj - r2_jk
            if diff > 0.05:
                out_score[j] += diff
                out_score[k] -= diff
            elif diff < -0.05:
                out_score[k] += -diff
                out_score[j] -= -diff

    perm_np = np.array(
        sorted(range(dim), key=lambda idx: (-round(out_score[idx], 4), idx)),
        dtype=np.int32,
    )
    inv_perm_np = np.argsort(perm_np).astype(np.int32)

    Y = samples_np[:, perm_np]
    U = np.zeros_like(Y)
    a_np = np.ones(dim, dtype=np.float64)
    b_np = np.zeros(dim, dtype=np.float64)
    lin_np = np.zeros((dim, dim), dtype=np.float64)
    quad_np = np.zeros((dim, dim), dtype=np.float64)

    for j in range(dim):
        yj = Y[:, j]
        if j == 0:
            bj = float(np.mean(yj))
            rj = yj - bj
            aj = float(max(np.std(rj), 1e-4))
            b_np[j] = bj
            a_np[j] = aj
            U[:, j] = rj / aj
        else:
            U_prev = U[:, :j]
            X_lin = np.column_stack([np.ones(n_samples), U_prev])
            pen_lin = np.diag([0.0] + [ridge_lin] * j)
            coef_lin = np.linalg.solve(X_lin.T @ X_lin + pen_lin, X_lin.T @ yj)
            resid_lin = yj - X_lin @ coef_lin
            ss_tot = float(np.sum((yj - np.mean(yj)) ** 2)) + 1e-12
            r2_lin = 1.0 - float(np.sum(resid_lin**2)) / ss_tot

            X_quad = np.column_stack([np.ones(n_samples), U_prev, U_prev**2])
            pen_quad = np.diag([0.0] + [ridge_lin] * j + [ridge_quad] * j)
            coef_quad = np.linalg.solve(X_quad.T @ X_quad + pen_quad, X_quad.T @ yj)
            resid_quad = yj - X_quad @ coef_quad
            r2_quad = 1.0 - float(np.sum(resid_quad**2)) / ss_tot

            if (r2_quad - r2_lin) > quad_r2_thresh:
                q_cand = coef_quad[1 + j :].copy()
                q_contrib = np.abs(q_cand) * np.std(U_prev**2, axis=0)
                q_mask = q_contrib > 0.05 * (np.std(resid_lin) + 1e-8)
                if np.any(q_mask):
                    active_idx = np.where(q_mask)[0]
                    X_sel = np.column_stack([np.ones(n_samples), U_prev, U_prev[:, active_idx] ** 2])
                    pen_sel = np.diag([0.0] + [ridge_lin] * j + [ridge_quad] * len(active_idx))
                    coef_sel = np.linalg.solve(X_sel.T @ X_sel + pen_sel, X_sel.T @ yj)
                    b_np[j] = float(coef_sel[0])
                    lin_np[j, :j] = coef_sel[1 : 1 + j]
                    quad_np[j, active_idx] = coef_sel[1 + j :]
                    rj = yj - X_sel @ coef_sel
                else:
                    b_np[j] = float(coef_lin[0])
                    lin_np[j, :j] = coef_lin[1:]
                    rj = resid_lin
            else:
                b_np[j] = float(coef_lin[0])
                lin_np[j, :j] = coef_lin[1:]
                rj = resid_lin

            aj = float(max(np.std(rj), 1e-4))
            a_np[j] = aj
            U[:, j] = rj / aj

    log_det = float(np.sum(np.log(a_np)))
    return TriangularQuadraticMap(
        perm=jnp.asarray(perm_np, dtype=jnp.int32),
        inv_perm=jnp.asarray(inv_perm_np, dtype=jnp.int32),
        a=jnp.asarray(a_np, dtype=jnp.float64),
        b=jnp.asarray(b_np, dtype=jnp.float64),
        lin=jnp.asarray(lin_np, dtype=jnp.float64),
        quad=jnp.asarray(quad_np, dtype=jnp.float64),
        log_det=jnp.asarray(log_det, dtype=jnp.float64),
    )


def qtm_forward(tmap: TriangularQuadraticMap, u: jax.Array) -> jax.Array:
    """Exact forward diffeomorphism x = T(u)."""
    y = tmap.b + tmap.a * u + (tmap.lin @ u) + (tmap.quad @ (u**2))
    return y[tmap.inv_perm]


def qtm_inverse_batch(tmap: TriangularQuadraticMap, x_np: np.ndarray) -> np.ndarray:
    """Exact inverse U = T^{-1}(X) via forward substitution on a (N, d) sample array."""
    perm_np = np.asarray(tmap.perm)
    a_np = np.asarray(tmap.a)
    b_np = np.asarray(tmap.b)
    lin_np = np.asarray(tmap.lin)
    quad_np = np.asarray(tmap.quad)
    Y = x_np[:, perm_np]
    U = np.zeros_like(Y)
    dim = Y.shape[1]
    for j in range(dim):
        pred = b_np[j] + (U[:, :j] @ lin_np[j, :j]) + ((U[:, :j] ** 2) @ quad_np[j, :j])
        U[:, j] = (Y[:, j] - pred) / a_np[j]
    return U


def qtm_pullback_log_prob(
    log_prob_x: Callable[[jax.Array], jax.Array],
    tmap: TriangularQuadraticMap,
) -> Callable[[jax.Array], jax.Array]:
    """Exact pullback log-density log pi_tilde(u) = log pi(T(u)) + log |det J_T(u)|."""
    def _lp_u(u: jax.Array) -> jax.Array:
        return log_prob_x(qtm_forward(tmap, u)) + tmap.log_det
    return _lp_u


def run_qtm_pilot(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_chains: int = 4,
    n_steps: int = 100,
    n_burn: int = 30,
    target_acc: float = 0.75,
    init_scale_factor: float = 0.20,
    shrinkage: float = 0.15,
    ridge_lin: float = 1e-2,
    ridge_quad: float = 1e-1,
    quad_r2_thresh: float = 0.04,
) -> tuple[TriangularQuadraticMap, Callable[[jax.Array], jax.Array], PilotParams, np.ndarray]:
    """Phase 1 for QTM-CE-HMC: fit frozen triangular quadratic map and u-space PilotParams."""
    k_s1, k_s2 = jax.random.split(key)
    n_warm = max(60, n_steps)
    n_post = max(50, n_steps - n_burn)
    samples_x, base_grads = run_pilot_samples(
        log_prob, dim, k_s1, n_chains=n_chains, n_warm=n_warm, n_post=n_post
    )
    tmap = fit_triangular_quadratic_map(
        samples_x, ridge_lin=ridge_lin, ridge_quad=ridge_quad, quad_r2_thresh=quad_r2_thresh
    )
    lp_u = qtm_pullback_log_prob(log_prob, tmap)
    samples_u = qtm_inverse_batch(tmap, samples_x)
    pilot_u = build_pilot_from_samples(
        lp_u,
        samples_u,
        k_s2,
        base_pilot_grads=base_grads,
        dim=dim,
        target_acc=target_acc,
        precondition=True,
        init_scale_factor=init_scale_factor,
        shrinkage=shrinkage,
    )
    return tmap, lp_u, pilot_u, samples_u


def fit_stein_cv_matrix(
    log_prob_z: Callable[[jax.Array], jax.Array],
    h_fn: Callable[[jax.Array], jax.Array],
    z_samples_np: np.ndarray,
    degree: int = 1,
    ridge: float = 0.25,
) -> jax.Array:
    """Fit frozen Phase-1 Langevin-Stein control-variate matrix C (d_h, q).

    Reuses Phase-2 target gradients at zero extra gradient cost:
      degree=1: s_1(z) = grad_z log pi_z(z)               (q = d)
      degree=2: [s_1(z), 1 + z * grad_z log pi_z(z)]      (q = 2d)
    """
    z_j = jnp.asarray(z_samples_np, dtype=jnp.float64)
    g_fn = jax.jit(jax.vmap(lambda z: _safe_val_and_grad(log_prob_z, z)[1]))
    h_vmap = jax.jit(jax.vmap(h_fn))

    G = np.asarray(g_fn(z_j), dtype=np.float64)
    H = np.asarray(h_vmap(z_j), dtype=np.float64)
    S = G if degree == 1 else np.concatenate([G, 1.0 + z_samples_np * G], axis=1)

    H_c = H - np.mean(H, axis=0, keepdims=True)
    S_c = S - np.mean(S, axis=0, keepdims=True)
    n = S.shape[0]
    cov_ss = (S_c.T @ S_c) / max(n - 1, 1)
    cov_hs = (H_c.T @ S_c) / max(n - 1, 1)
    diag_scale = np.maximum(np.diag(cov_ss), 1e-6)
    C = np.linalg.solve(cov_ss + ridge * np.diag(diag_scale), cov_hs.T).T
    return jnp.asarray(C, dtype=jnp.float64)


def _mala_drift(
    g: jax.Array,
    chol: jax.Array,
    sigma: jax.Array,
    kappa: float,
    use_mala_drift: bool,
) -> jax.Array:
    if not use_mala_drift:
        return jnp.zeros_like(g)
    d = 0.5 * (sigma**2) * (chol.T @ g)
    cap = kappa * sigma
    return jnp.clip(d, -cap, cap)


def _log_q_mala(
    x_from: jax.Array,
    x_to: jax.Array,
    d_from: jax.Array,
    chol_inv: jax.Array,
    sigma: jax.Array,
) -> jax.Array:
    z = (chol_inv @ (x_to - x_from) - d_from) / sigma
    return -0.5 * jnp.sum(z**2)


def _leapfrog_whitened(
    log_prob: Callable[[jax.Array], jax.Array],
    x: jax.Array,
    g: jax.Array,
    p_w: jax.Array,
    chol: jax.Array,
    eps: jax.Array,
    n_steps: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact preconditioned leapfrog integrator with mass matrix (L L^T)^{-1}."""
    p_init = p_w + 0.5 * eps * (chol.T @ g)

    def _body(i, carry):
        q_c, p_c, lp_c, g_c, ok_c = carry
        q_n = q_c + eps * (chol @ p_c)
        lp_n, g_n = _safe_val_and_grad(log_prob, q_n)
        ok_n = ok_c & jnp.isfinite(lp_n)
        p_n = jnp.where(
            i < n_steps - 1,
            p_c + eps * (chol.T @ g_n),
            p_c + 0.5 * eps * (chol.T @ g_n),
        )
        return (q_n, p_n, lp_n, g_n, ok_n)

    q_f, p_f, lp_f, g_f, ok_f = jax.lax.fori_loop(
        0, n_steps, _body, (x, p_init, jnp.array(-jnp.inf, dtype=jnp.float64), g, jnp.array(True))
    )
    return q_f, lp_f, g_f, p_f, ok_f


def _draw_move_choice(
    key: jax.Array,
    pilot: PilotParams,
    cfg: KernelConfig,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select move type (HMC vs big MALA vs small MALA) and randomized step count."""
    k_move, k_steps = jax.random.split(key)
    u = jax.random.uniform(k_move, dtype=jnp.float64)
    is_hmc = u < cfg.p_hmc
    is_big = u < (cfg.p_hmc + (1.0 - cfg.p_hmc) * cfg.p_big_mala)
    sigma = jnp.where(is_big, pilot.sigma_big, pilot.sigma_small)
    if cfg.randomize_steps and cfg.hmc_steps >= 2:
        low = max(1, cfg.hmc_steps - 1)
        high = cfg.hmc_steps + 2  # randint upper bound is exclusive
        n_steps = jax.random.randint(k_steps, (), low, high, dtype=jnp.int32)
    else:
        n_steps = jnp.array(cfg.hmc_steps, dtype=jnp.int32)
    return is_hmc, sigma, n_steps


def step_single(
    log_prob: Callable[[jax.Array], jax.Array],
    key: jax.Array,
    x: jax.Array,
    lp: jax.Array,
    g: jax.Array,
    pilot: PilotParams,
    cfg: KernelConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact marginal transition P(x, .) of the frozen mixture kernel."""
    dim = x.shape[0]
    k_choice, k_draw, k_acc = jax.random.split(key, 3)
    is_hmc, sigma, n_steps = _draw_move_choice(k_choice, pilot, cfg)

    def _hmc_branch(_):
        p0 = jax.random.normal(k_draw, (dim,), dtype=jnp.float64)
        q_p, lp_p, g_p, p_p, ok_p = _leapfrog_whitened(
            log_prob, x, g, p0, pilot.chol, pilot.hmc_eps, n_steps
        )
        log_acc = jnp.where(
            ok_p,
            (lp_p - 0.5 * jnp.sum(p_p**2)) - (lp - 0.5 * jnp.sum(p0**2)),
            -jnp.inf,
        )
        log_acc = jnp.where(jnp.isfinite(log_acc), log_acc, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64)) < log_acc
        x_n = jnp.where(accept, q_p, x)
        lp_n = jnp.where(accept, lp_p, lp)
        g_n = jnp.where(accept, g_p, g)
        return x_n, lp_n, g_n, n_steps

    def _mala_branch(_):
        d = _mala_drift(g, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
        z = jax.random.normal(k_draw, (dim,), dtype=jnp.float64)
        x_prop = x + pilot.chol @ (d + sigma * z)
        lp_p, g_p = _safe_val_and_grad(log_prob, x_prop)
        d_p = _mala_drift(g_p, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
        log_acc = jnp.where(
            jnp.isfinite(lp_p),
            lp_p
            + _log_q_mala(x_prop, x, d_p, pilot.chol_inv, sigma)
            - lp
            - _log_q_mala(x, x_prop, d, pilot.chol_inv, sigma),
            -jnp.inf,
        )
        log_acc = jnp.where(jnp.isfinite(log_acc), log_acc, -jnp.inf)
        accept = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64)) < log_acc
        x_n = jnp.where(accept, x_prop, x)
        lp_n = jnp.where(accept, lp_p, lp)
        g_n = jnp.where(accept, g_p, g)
        return x_n, lp_n, g_n, jnp.array(1, dtype=jnp.int32)

    return jax.lax.cond(is_hmc, _hmc_branch, _mala_branch, operand=None)


def _reflection_maximal_proposal(
    beta: jax.Array,
    z: jax.Array,
    u_coup: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact reflection-maximal coupling decision for N(beta, I) vs N(0, I).

    Special-cases only an exactly zero gap (beta == 0). For every nonzero beta,
    uses the exact log overlap ratio -z^T beta - ||beta||^2 / 2 and a scale-invariant
    unit reflection direction e = beta / ||beta|| with no positive floor.
    """
    max_abs = jnp.max(jnp.abs(beta))
    beta_is_zero = max_abs == 0.0
    log_ratio = -jnp.dot(z, beta) - 0.5 * jnp.dot(beta, beta)
    coupled_prop = beta_is_zero | (jnp.log(u_coup) < log_ratio)

    safe_scale = jnp.where(beta_is_zero, 1.0, max_abs)
    beta_scaled = jnp.where(beta_is_zero, jnp.zeros_like(beta), beta / safe_scale)
    scaled_norm = jnp.linalg.norm(beta_scaled)
    e = jnp.where(
        beta_is_zero,
        jnp.zeros_like(beta),
        beta_scaled / jnp.where(beta_is_zero, 1.0, scaled_norm),
    )
    z_ref = z - 2.0 * jnp.dot(e, z) * e
    return coupled_prop, z_ref


def step_coupled(
    log_prob: Callable[[jax.Array], jax.Array],
    key: jax.Array,
    x: jax.Array,
    lp_x: jax.Array,
    g_x: jax.Array,
    y: jax.Array,
    lp_y: jax.Array,
    g_y: jax.Array,
    pilot: PilotParams,
    cfg: KernelConfig,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact faithful coupled transition P_bar((x, y), .) preserving both marginals."""
    dim = x.shape[0]
    k_choice, k_draw, k_coup, k_acc = jax.random.split(key, 4)
    is_hmc, sigma, n_steps = _draw_move_choice(k_choice, pilot, cfg)

    def _hmc_branch(_):
        p0 = jax.random.normal(k_draw, (dim,), dtype=jnp.float64)
        qx_p, lpx_p, gx_p, px_p, ok_x = _leapfrog_whitened(
            log_prob, x, g_x, p0, pilot.chol, pilot.hmc_eps, n_steps
        )
        qy_p, lpy_p, gy_p, py_p, ok_y = _leapfrog_whitened(
            log_prob, y, g_y, p0, pilot.chol, pilot.hmc_eps, n_steps
        )
        u_log = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64))
        ke0 = 0.5 * jnp.sum(p0**2)
        la_x = jnp.where(ok_x, (lpx_p - 0.5 * jnp.sum(px_p**2)) - (lp_x - ke0), -jnp.inf)
        la_y = jnp.where(ok_y, (lpy_p - 0.5 * jnp.sum(py_p**2)) - (lp_y - ke0), -jnp.inf)
        acc_x = u_log < jnp.where(jnp.isfinite(la_x), la_x, -jnp.inf)
        acc_y = u_log < jnp.where(jnp.isfinite(la_y), la_y, -jnp.inf)

        x_n = jnp.where(acc_x, qx_p, x)
        lpx_n = jnp.where(acc_x, lpx_p, lp_x)
        gx_n = jnp.where(acc_x, gx_p, g_x)
        y_n = jnp.where(acc_y, qy_p, y)
        lpy_n = jnp.where(acc_y, lpy_p, lp_y)
        gy_n = jnp.where(acc_y, gy_p, g_y)
        return x_n, lpx_n, gx_n, y_n, lpy_n, gy_n, 2 * n_steps

    def _mala_branch(_):
        d_x = _mala_drift(g_x, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
        d_y = _mala_drift(g_y, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
        # Exact whitened mean gap beta = (L^{-1}(x - y) + d_x - d_y) / sigma
        beta = (pilot.chol_inv @ (x - y) + (d_x - d_y)) / sigma

        z = jax.random.normal(k_draw, (dim,), dtype=jnp.float64)
        x_prop = x + pilot.chol @ (d_x + sigma * z)

        u_coup = jax.random.uniform(k_coup, dtype=jnp.float64)
        coupled_prop, z_ref = _reflection_maximal_proposal(beta, z, u_coup)
        y_prop_ref = y + pilot.chol @ (d_y + sigma * z_ref)

        lp_xp, g_xp = _safe_val_and_grad(log_prob, x_prop)
        d_xp = _mala_drift(g_xp, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
        u_log = jnp.log(jax.random.uniform(k_acc, dtype=jnp.float64))

        la_x = jnp.where(
            jnp.isfinite(lp_xp),
            lp_xp
            + _log_q_mala(x_prop, x, d_xp, pilot.chol_inv, sigma)
            - lp_x
            - _log_q_mala(x, x_prop, d_x, pilot.chol_inv, sigma),
            -jnp.inf,
        )
        acc_x = u_log < jnp.where(jnp.isfinite(la_x), la_x, -jnp.inf)

        def _y_coupled(_):
            la_y = jnp.where(
                jnp.isfinite(lp_xp),
                lp_xp
                + _log_q_mala(x_prop, y, d_xp, pilot.chol_inv, sigma)
                - lp_y
                - _log_q_mala(y, x_prop, d_y, pilot.chol_inv, sigma),
                -jnp.inf,
            )
            acc_y = u_log < jnp.where(jnp.isfinite(la_y), la_y, -jnp.inf)
            y_n = jnp.where(acc_y, x_prop, y)
            lpy_n = jnp.where(acc_y, lp_xp, lp_y)
            gy_n = jnp.where(acc_y, g_xp, g_y)
            return y_n, lpy_n, gy_n, jnp.array(1, dtype=jnp.int32)

        def _y_reflected(_):
            lp_yp, g_yp = _safe_val_and_grad(log_prob, y_prop_ref)
            d_yp = _mala_drift(g_yp, pilot.chol, sigma, cfg.drift_kappa, cfg.use_mala_drift)
            la_y = jnp.where(
                jnp.isfinite(lp_yp),
                lp_yp
                + _log_q_mala(y_prop_ref, y, d_yp, pilot.chol_inv, sigma)
                - lp_y
                - _log_q_mala(y, y_prop_ref, d_y, pilot.chol_inv, sigma),
                -jnp.inf,
            )
            acc_y = u_log < jnp.where(jnp.isfinite(la_y), la_y, -jnp.inf)
            y_n = jnp.where(acc_y, y_prop_ref, y)
            lpy_n = jnp.where(acc_y, lp_yp, lp_y)
            gy_n = jnp.where(acc_y, g_yp, g_y)
            return y_n, lpy_n, gy_n, jnp.array(2, dtype=jnp.int32)

        y_n, lpy_n, gy_n, grads = jax.lax.cond(
            coupled_prop, _y_coupled, _y_reflected, operand=None
        )
        x_n = jnp.where(acc_x, x_prop, x)
        lpx_n = jnp.where(acc_x, lp_xp, lp_x)
        gx_n = jnp.where(acc_x, g_xp, g_x)
        return x_n, lpx_n, gx_n, y_n, lpy_n, gy_n, grads

    return jax.lax.cond(is_hmc, _hmc_branch, _mala_branch, operand=None)


def _sample_valid_init(
    log_prob: Callable[[jax.Array], jax.Array],
    key: jax.Array,
    pilot: PilotParams,
    max_attempts: int | None = 1000,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Draw from frozen pi_0 conditioned on finite log-density and finite score.

    Both X_0 and Y_0 use this identical rejection-sampled initialization law so that
    neither chain can start at -inf log-density and stall on positive-infinite MH ratios.
    When `max_attempts is None` (exact mode), draws continue with fresh split keys
    until a valid state is found (requiring positive initial probability of finite
    density and score).
    """
    dim = pilot.mu_0.shape[0]
    x0 = pilot.mu_0 + pilot.init_scale * (
        pilot.chol @ jax.random.normal(key, (dim,), dtype=jnp.float64)
    )
    lp0, g0 = _safe_val_and_grad(log_prob, x0)
    ok0 = jnp.isfinite(lp0) & jnp.all(jnp.isfinite(g0))
    k_retry0 = jax.random.fold_in(key, 1)

    def _cond(st):
        _, _, _, ok, tries, _ = st
        if max_attempts is None:
            return ~ok
        return (~ok) & (tries < max_attempts)

    def _body(st):
        _, _, _, _, tries, kc = st
        kn, ks = jax.random.split(kc)
        x = pilot.mu_0 + pilot.init_scale * (
            pilot.chol @ jax.random.normal(ks, (dim,), dtype=jnp.float64)
        )
        lp, g = _safe_val_and_grad(log_prob, x)
        ok = jnp.isfinite(lp) & jnp.all(jnp.isfinite(g))
        return (x, lp, g, ok, tries + 1, kn)

    xf, lpf, gf, okf, tries_f, _ = jax.lax.while_loop(
        _cond, _body, (x0, lp0, g0, ok0, jnp.array(1, dtype=jnp.int32), k_retry0)
    )
    return xf, lpf, gf, okf, tries_f


def run_coupled_pair(
    log_prob: Callable[[jax.Array], jax.Array],
    key: jax.Array,
    pilot: PilotParams,
    cfg: KernelConfig,
    k: int = 20,
    m: int = 100,
    lag: int = 1,
    safety_cap: int | None = None,
) -> CoupledResult:
    """Run one L-lag coupled pair and return streaming Glynn-Rhee estimates.

    When `safety_cap is None` (exact mode), continues the same pair, accumulators,
    and random stream until both coalescence and completion of the averaging window
    [k, m]. When `safety_cap` is a positive integer (budgeted timing mode), halts at
    `t == safety_cap` and emits `met=False` for unfinished pairs.
    """
    dim = pilot.mu_0.shape[0]
    denom = float(m - k + 1)

    k_x0, k_y0, k_lag, k_loop = jax.random.split(key, 4)

    # 1. Draw X_0, Y_0 independently from the exact same valid frozen initial law pi_0
    init_cap = None if safety_cap is None else 1000
    x0, lpx0, gx0, ok_x0, tries_x0 = _sample_valid_init(log_prob, k_x0, pilot, max_attempts=init_cap)
    y0, lpy0, gy0, ok_y0, tries_y0 = _sample_valid_init(log_prob, k_y0, pilot, max_attempts=init_cap)
    init_ok = ok_x0 & ok_y0
    grads0 = tries_x0 + tries_y0

    # Accumulators for E[X] and E[X^2]
    avg_mean0 = jnp.zeros((dim,), dtype=jnp.float64)
    avg_sq0 = jnp.zeros((dim,), dtype=jnp.float64)
    bc_mean0 = jnp.zeros((dim,), dtype=jnp.float64)
    bc_sq0 = jnp.zeros((dim,), dtype=jnp.float64)

    # 2. Advance X by `lag` steps under exact marginal kernel P: X_0 -> ... -> X_L
    #    Accumulate any X_t with k <= t <= m during t = 0, ..., L-1.
    def _lag_step(i, carry):
        x_c, lpx_c, gx_c, am_c, asq_c, gr_c, k_c = carry
        in_win = (i >= k) & (i <= m)
        am_c = jnp.where(in_win, am_c + x_c / denom, am_c)
        asq_c = jnp.where(in_win, asq_c + (x_c**2) / denom, asq_c)
        k_next, k_step = jax.random.split(k_c)
        x_n, lpx_n, gx_n, g_step = step_single(log_prob, k_step, x_c, lpx_c, gx_c, pilot, cfg)
        return (x_n, lpx_n, gx_n, am_c, asq_c, gr_c + g_step, k_next)

    x_L, lpx_L, gx_L, avg_mean1, avg_sq1, grads1, _ = jax.lax.fori_loop(
        0, lag, _lag_step, (x0, lpx0, gx0, avg_mean0, avg_sq0, grads0, k_lag)
    )

    met0 = jnp.all(x_L == y0)
    tau0 = jnp.where(met0, jnp.array(lag, dtype=jnp.int32), jnp.array(-1, dtype=jnp.int32))

    # 3. Coupled loop: at iteration t >= lag we hold (X_t, Y_{t-L}).
    #    Accumulate time-t contributions, then advance to (X_{t+1}, Y_{t+1-L}) if needed.
    def _cond(state):
        t, met, *_ = state
        need_more = init_ok & ((~met) | (t <= m))
        if safety_cap is None:
            return need_more
        return need_more & (t < safety_cap)

    def _body(state):
        (
            t, met, tau,
            x_c, lpx_c, gx_c,
            y_c, lpy_c, gy_c,
            am_c, asq_c, bcm_c, bcsq_c,
            gr_c, k_c,
        ) = state

        # Accumulate MCMC average for t in [k, m]
        in_win = (t >= k) & (t <= m)
        am_c = jnp.where(in_win, am_c + x_c / denom, am_c)
        asq_c = jnp.where(in_win, asq_c + (x_c**2) / denom, asq_c)

        # Accumulate exact L-lag bias correction for t >= k + lag and not yet met
        j_max = (t - k) // lag
        j_min = jnp.maximum(1, (t - m + lag - 1) // lag)
        cnt = jnp.maximum(0, j_max - j_min + 1)
        weight = jnp.where((~met) & (t >= k + lag), cnt / denom, 0.0)
        bcm_c = bcm_c + weight * (x_c - y_c)
        bcsq_c = bcsq_c + weight * (x_c**2 - y_c**2)

        # Decide whether we need another transition after recording time t
        need_next = (~met) | (t < m)
        k_next, k_step = jax.random.split(k_c)

        def _do_step(_):
            def _met_step(_):
                xn, lpxn, gxn, gs = step_single(
                    log_prob, k_step, x_c, lpx_c, gx_c, pilot, cfg
                )
                return xn, lpxn, gxn, xn, lpxn, gxn, gs, jnp.array(True), tau

            def _unmet_step(_):
                xn, lpxn, gxn, yn, lpyn, gyn, gs = step_coupled(
                    log_prob, k_step, x_c, lpx_c, gx_c, y_c, lpy_c, gy_c, pilot, cfg
                )
                now_met = jnp.all(xn == yn)
                tau_n = jnp.where(now_met, t + 1, tau)
                return xn, lpxn, gxn, yn, lpyn, gyn, gs, now_met, tau_n

            return jax.lax.cond(met, _met_step, _unmet_step, operand=None)

        def _no_step(_):
            return x_c, lpx_c, gx_c, y_c, lpy_c, gy_c, jnp.array(0, dtype=jnp.int32), met, tau

        xn, lpxn, gxn, yn, lpyn, gyn, gs, met_n, tau_n = jax.lax.cond(
            need_next, _do_step, _no_step, operand=None
        )
        return (
            t + 1, met_n, tau_n,
            xn, lpxn, gxn,
            yn, lpyn, gyn,
            am_c, asq_c, bcm_c, bcsq_c,
            gr_c + gs, k_next,
        )

    init_state = (
        jnp.array(lag, dtype=jnp.int32),
        met0,
        tau0,
        x_L, lpx_L, gx_L,
        y0, lpy0, gy0,
        avg_mean1, avg_sq1, bc_mean0, bc_sq0,
        grads1, k_loop,
    )
    final_state = jax.lax.while_loop(_cond, _body, init_state)
    (
        t_end, met_end, tau_end,
        _, _, _,
        _, _, _,
        am_end, asq_end, bcm_end, bcsq_end,
        gr_end, _,
    ) = final_state

    completed = init_ok & met_end & (t_end > m)
    tau_out = jnp.where(init_ok, jnp.where(completed, tau_end, t_end), jnp.array(-1, dtype=jnp.int32))
    nan_vec = jnp.full((dim,), jnp.nan, dtype=jnp.float64)
    return CoupledResult(
        est_mean=jnp.where(init_ok, am_end + bcm_end, nan_vec),
        est_sq=jnp.where(init_ok, asq_end + bcsq_end, nan_vec),
        tau=tau_out,
        grad_evals=gr_end,
        met=completed,
    )


def run_unbiased_hmc_batch(
    log_prob: Callable[[jax.Array], jax.Array],
    pilot: PilotParams,
    cfg: KernelConfig,
    key: jax.Array,
    n_replicates: int = 64,
    k: int = 20,
    m: int = 100,
    lag: int = 1,
    safety_cap: int | None = None,
) -> CoupledResult:
    """Run R independent coupled pairs in parallel via jax.vmap."""
    keys = jax.random.split(key, n_replicates)
    vmapped = jax.jit(
        jax.vmap(
            lambda rk: run_coupled_pair(
                log_prob, rk, pilot, cfg, k=k, m=m, lag=lag, safety_cap=safety_cap
            )
        )
    )
    return vmapped(keys)


def run_coupled_pair_functional(
    log_prob_z: Callable[[jax.Array], jax.Array],
    eval_fn: Callable[[jax.Array, jax.Array], jax.Array],
    key: jax.Array,
    pilot: PilotParams,
    cfg: KernelConfig,
    k: int = 20,
    m: int = 100,
    lag: int = 1,
    safety_cap: int | None = None,
) -> FunctionalCoupledResult:
    """Streaming O(d+p) L-lag Glynn-Rhee estimator for arbitrary eval_fn(z, grad_z).

    Supports both pushforward functionals (e.g., QTM-CE-HMC with eval_fn(u, g) = T(u))
    and zero-cost Langevin-Stein control variates (eval_fn(x, g) = x - C @ g).
    When `safety_cap is None` (exact mode), continues until both coalescence and
    completion of the averaging window [k, m].
    """
    denom = float(m - k + 1)
    k_x0, k_y0, k_lag, k_loop = jax.random.split(key, 4)

    init_cap = None if safety_cap is None else 1000
    x0, lpx0, gx0, ok_x0, tries_x0 = _sample_valid_init(log_prob_z, k_x0, pilot, max_attempts=init_cap)
    y0, lpy0, gy0, ok_y0, tries_y0 = _sample_valid_init(log_prob_z, k_y0, pilot, max_attempts=init_cap)
    init_ok = ok_x0 & ok_y0
    grads0 = tries_x0 + tries_y0

    out_dim = eval_fn(x0, gx0).shape[0]
    avg0 = jnp.zeros((out_dim,), dtype=jnp.float64)
    bc0 = jnp.zeros((out_dim,), dtype=jnp.float64)

    def _lag_step(i, carry):
        xc, lpxc, gxc, amc, grc, kc = carry
        in_win = (i >= k) & (i <= m)
        amc = jnp.where(in_win, amc + eval_fn(xc, gxc) / denom, amc)
        kn, ks = jax.random.split(kc)
        xn, lpxn, gxn, gs = step_single(log_prob_z, ks, xc, lpxc, gxc, pilot, cfg)
        return (xn, lpxn, gxn, amc, grc + gs, kn)

    x_L, lpx_L, gx_L, avg1, grads1, _ = jax.lax.fori_loop(
        0, lag, _lag_step, (x0, lpx0, gx0, avg0, grads0, k_lag)
    )

    met0 = jnp.all(x_L == y0)
    tau0 = jnp.where(met0, jnp.array(lag, dtype=jnp.int32), jnp.array(-1, dtype=jnp.int32))

    def _cond(state):
        t, met, *_ = state
        need_more = init_ok & ((~met) | (t <= m))
        if safety_cap is None:
            return need_more
        return need_more & (t < safety_cap)

    def _body(state):
        t, met, tau, xc, lpxc, gxc, yc, lpyc, gyc, amc, bcc, grc, kc = state
        in_win = (t >= k) & (t <= m)
        hx = eval_fn(xc, gxc)
        amc = jnp.where(in_win, amc + hx / denom, amc)

        j_max = (t - k) // lag
        j_min = jnp.maximum(1, (t - m + lag - 1) // lag)
        cnt = jnp.maximum(0, j_max - j_min + 1)
        weight = jnp.where((~met) & (t >= k + lag), cnt / denom, 0.0)
        hy = eval_fn(yc, gyc)
        bcc = bcc + weight * (hx - hy)

        need_next = (~met) | (t < m)
        kn, ks = jax.random.split(kc)

        def _do_step(_):
            def _met_step(_):
                xn, lpxn, gxn, gs = step_single(log_prob_z, ks, xc, lpxc, gxc, pilot, cfg)
                return xn, lpxn, gxn, xn, lpxn, gxn, gs, jnp.array(True), tau

            def _unmet_step(_):
                xn, lpxn, gxn, yn, lpyn, gyn, gs = step_coupled(
                    log_prob_z, ks, xc, lpxc, gxc, yc, lpyc, gyc, pilot, cfg
                )
                now_met = jnp.all(xn == yn)
                tau_n = jnp.where(now_met, t + 1, tau)
                return xn, lpxn, gxn, yn, lpyn, gyn, gs, now_met, tau_n

            return jax.lax.cond(met, _met_step, _unmet_step, operand=None)

        def _no_step(_):
            return xc, lpxc, gxc, yc, lpyc, gyc, jnp.array(0, dtype=jnp.int32), met, tau

        xn, lpxn, gxn, yn, lpyn, gyn, gs, met_n, tau_n = jax.lax.cond(
            need_next, _do_step, _no_step, operand=None
        )
        return (t + 1, met_n, tau_n, xn, lpxn, gxn, yn, lpyn, gyn, amc, bcc, grc + gs, kn)

    init_state = (
        jnp.array(lag, dtype=jnp.int32),
        met0,
        tau0,
        x_L, lpx_L, gx_L,
        y0, lpy0, gy0,
        avg1, bc0,
        grads1, k_loop,
    )
    final_state = jax.lax.while_loop(_cond, _body, init_state)
    t_end, met_end, tau_end, _, _, _, _, _, _, am_end, bc_end, gr_end, _ = final_state
    completed = init_ok & met_end & (t_end > m)
    tau_out = jnp.where(init_ok, jnp.where(completed, tau_end, t_end), jnp.array(-1, dtype=jnp.int32))
    nan_out = jnp.full((out_dim,), jnp.nan, dtype=jnp.float64)
    return FunctionalCoupledResult(
        est=jnp.where(init_ok, am_end + bc_end, nan_out),
        tau=tau_out,
        grad_evals=gr_end,
        met=completed,
    )


def run_unbiased_hmc_batch_functional(
    log_prob_z: Callable[[jax.Array], jax.Array],
    eval_fn: Callable[[jax.Array, jax.Array], jax.Array],
    pilot: PilotParams,
    cfg: KernelConfig,
    key: jax.Array,
    n_replicates: int = 64,
    k: int = 20,
    m: int = 100,
    lag: int = 1,
    safety_cap: int | None = None,
) -> FunctionalCoupledResult:
    """Run R independent functional coupled pairs in parallel via jax.vmap."""
    keys = jax.random.split(key, n_replicates)
    vmapped = jax.jit(
        jax.vmap(
            lambda rk: run_coupled_pair_functional(
                log_prob_z, eval_fn, rk, pilot, cfg, k=k, m=m, lag=lag, safety_cap=safety_cap
            )
        )
    )
    return vmapped(keys)


def summarize_coupled_diagnostics(
    res: CoupledResult | FunctionalCoupledResult,
) -> dict[str, float | np.ndarray]:
    """Compute replicate-level meeting-time, MCSE, and leverage diagnostics.

    Accepts a batched `CoupledResult` (using `est_mean`) or `FunctionalCoupledResult`
    (using `est`) across `R` independent pairs. Returns a dict with:
      - `met_rate`: fraction of pairs that coalesced (`met == True`)
      - `median_tau`, `p95_tau`, `max_tau`: meeting-time quantiles and maximum
      - `replicate_mcse`: coordinatewise `std(est, ddof=1) / sqrt(R)`
      - `max_mcse`: maximum coordinatewise MCSE
      - `max_replicate_leverage`: maximum single-replicate absolute deviation
        `|est_r - mean(est)| / (R * mcse)` across replicates and coordinates;
        values `> 0.5` flag heavy-tailed Glynn-Rhee straggler dominance.
    """
    if isinstance(res, CoupledResult):
        est = np.asarray(res.est_mean, dtype=np.float64)
    elif isinstance(res, FunctionalCoupledResult):
        est = np.asarray(res.est, dtype=np.float64)
    else:
        raise TypeError(
            f"Expected CoupledResult or FunctionalCoupledResult, got {type(res).__name__}"
        )

    tau = np.asarray(res.tau, dtype=np.float64).reshape(-1)
    met = np.asarray(res.met, dtype=bool).reshape(-1)
    n_rep = int(met.shape[0])

    if est.ndim == 1:
        est = est.reshape(1, -1) if n_rep == 1 else est.reshape(n_rep, -1)

    if n_rep > 1:
        mean_est = np.mean(est, axis=0, keepdims=True)
        replicate_mcse = np.std(est, axis=0, ddof=1) / np.sqrt(float(n_rep))
        denom = float(n_rep) * replicate_mcse
        safe_denom = np.where(denom == 0.0, 1.0, denom)
        leverage = np.where(denom == 0.0, 0.0, np.abs(est - mean_est) / safe_denom)
        max_mcse = float(np.max(replicate_mcse))
        max_replicate_leverage = float(np.max(leverage))
    else:
        replicate_mcse = np.full((est.shape[1],), np.nan, dtype=np.float64)
        max_mcse = float("nan")
        max_replicate_leverage = float("nan")

    return {
        "met_rate": float(np.mean(met)),
        "median_tau": float(np.median(tau)),
        "p95_tau": float(np.percentile(tau, 95)),
        "max_tau": float(np.max(tau)),
        "replicate_mcse": replicate_mcse,
        "max_mcse": max_mcse,
        "max_replicate_leverage": max_replicate_leverage,
    }
