"""BlackJAX NUTS samplers, MCMC convergence diagnostics, and generalized-Bayes calibration competitors.

Implements:
- Standard Bayes (eta = 1) via BlackJAX NUTS with split-Rhat, bulk ESS, and divergence tracking
- Single-Pass MBAR Bridge via one jax.vmap-batched NUTS call across M anchors
- Same-Meat One-Fit Plug-In (exact conjugate Gaussian & 1-refit NUTS for GLMs)
- Frequentist Cluster-CR1 Wald estimator (for direct Epilepsy comparison)
- Lyddon, Holmes & Walker (2019) plug-in Godambe trace-ratio calibration + NUTS refit
- Sqrt-Trace Plug-In (MLE trace-ratio surrogate) + NUTS refit
- Syring & Martin (2019) GPC (supporting moving-block bootstrap for AR(1) + exact Gaussian fast mode)
- Brute-Force 5-Fold Nested-CV (supporting contiguous blocked folds for AR(1) + exact Gaussian fast mode)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize
from scipy.stats import chi2, norm, rankdata

from mbar_bridge import compute_score_meat_matrix, safe_calibration_ratio, safe_mahalanobis_sq
from models import (
    ModelSpec,
    make_jax_logdensity,
    pointwise_loglik_np,
    pointwise_score_and_hessian_np,
)

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class MCMCDiagnostics:
    rhat_max: float
    min_chain_ess: float
    median_chain_ess: float
    n_divergences: int
    total_draws: int

    @property
    def r_eff(self) -> float:
        if self.total_draws <= 0 or not np.isfinite(self.median_chain_ess):
            return 1.0
        return float(max(self.median_chain_ess / float(self.total_draws), 0.05))


def _has_zero_within_chain_spread(split: np.ndarray) -> bool:
    """Scale-independent check for zero within-chain spread across all split chains."""
    return bool(np.all(np.ptp(split, axis=1) == 0.0))


def _rank_normalize(arr: np.ndarray) -> np.ndarray:
    """Blom rank-normalization transformation (Vehtari et al. 2021, Eq. 14)."""
    flat = arr.reshape(-1)
    T = flat.shape[0]
    ranks = rankdata(flat, method="average")
    z = norm.ppf((ranks - 0.375) / (T + 0.25))
    return z.reshape(arr.shape)


def _raw_split_rhat_matrix(split: np.ndarray) -> float:
    """Scale-independent split-Rhat on a (M, N) array of split chains; inf when within-chain spread is zero."""
    M, N = split.shape
    if N < 4 or not np.all(np.isfinite(split)) or _has_zero_within_chain_spread(split):
        return float("inf")
    centered = split - np.mean(split, axis=1, keepdims=True)
    scale = float(np.max(np.abs(centered)))
    if not np.isfinite(scale) or scale == 0.0:
        return float("inf")
    ary = (split - float(np.mean(split))) / scale
    chain_vars = np.var(ary, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if not np.isfinite(W) or W <= 0.0:
        return float("inf")
    chain_means = np.mean(ary, axis=1)
    B = float(N * np.var(chain_means, ddof=1)) if M > 1 else 0.0
    var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
    return float(np.sqrt(max(var_hat / W, 1.0)))


def _split_rhat_1d(chains: np.ndarray) -> float:
    """Vehtari et al. (2021) rank-normalized folded split-Rhat for a single parameter (C, S).

    Uses a scale-independent within-chain degeneracy check (survives arbitrary rescaling such as
    1e-16 while flagging constant stuck chains with Rhat = inf).
    """
    C, S = chains.shape
    half = S // 2
    if half < 4 or not np.all(np.isfinite(chains)):
        return float("inf")
    split = np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)
    if _has_zero_within_chain_spread(split):
        return float("inf")
    z_bulk = _rank_normalize(split)
    rhat_bulk = _raw_split_rhat_matrix(z_bulk)
    folded = np.abs(split - float(np.median(split)))
    z_folded = _rank_normalize(folded)
    rhat_folded = _raw_split_rhat_matrix(z_folded)
    return float(max(rhat_bulk, rhat_folded))


def _ess_and_var_plus_1d(chains: np.ndarray, rank_normalize: bool = True) -> tuple[float, float]:
    """Vehtari et al. (2021) / ArviZ v0.22.0 reference split-chain ESS and split variance var_plus.

    Uses a scale-independent degeneracy check, FFT biased autocovariance, Geyer's initial positive
    and monotone paired-lag sequence with trailing positive even-lag improvement, and the
    1 / log10(M * N) floor on tau_hat without artificially capping ESS at M * N.
    """
    C, S = chains.shape
    if S < 8 or not np.all(np.isfinite(chains)):
        return 0.0, float("nan")
    half = S // 2
    split = np.concatenate([chains[:, :half], chains[:, -half:]], axis=0)
    M, N = split.shape
    if _has_zero_within_chain_spread(split):
        b_var = float(np.var(np.mean(split, axis=1), ddof=1)) if M > 1 else 0.0
        return 0.0, b_var

    if rank_normalize:
        ary = _rank_normalize(split)
        if _has_zero_within_chain_spread(ary):
            return 0.0, float("nan")
        scale = 1.0
    else:
        centered_raw = split - np.mean(split, axis=1, keepdims=True)
        scale = float(np.max(np.abs(centered_raw)))
        if not np.isfinite(scale) or scale == 0.0:
            return 0.0, float("nan")
        ary = (split - float(np.mean(split))) / scale

    # FFT biased autocovariance per split chain (Vehtari et al. 2021, Section 3.2; ArviZ v0.22.0)
    n_fft = 1 << int(np.ceil(np.log2(2 * N)))
    chain_means = np.mean(ary, axis=1, keepdims=True)
    centered = ary - chain_means
    fft_c = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_c * np.conj(fft_c), n=n_fft, axis=1)[:, :N] / N

    chain_vars = acov[:, 0] * (N / (N - 1.0))
    mean_var = float(np.mean(chain_vars))
    var_plus = mean_var * ((N - 1.0) / N)
    if M > 1:
        var_plus += float(np.var(chain_means[:, 0], ddof=1))
    if not np.isfinite(var_plus) or var_plus <= 0.0:
        return 0.0, float("nan")

    mean_acov = np.mean(acov, axis=0)
    rho_hat_t = np.zeros(N, dtype=np.float64)
    rho_hat_even = 1.0
    rho_hat_t[0] = rho_hat_even
    rho_hat_odd = 1.0 - (mean_var - float(mean_acov[1])) / var_plus
    rho_hat_t[1] = rho_hat_odd

    # Geyer's initial positive sequence on paired lags (even, odd), matching ArviZ v0.22.0
    t = 1
    while t < (N - 3) and (rho_hat_even + rho_hat_odd > 0.0):
        rho_hat_even = 1.0 - (mean_var - float(mean_acov[t + 1])) / var_plus
        rho_hat_odd = 1.0 - (mean_var - float(mean_acov[t + 2])) / var_plus
        if rho_hat_even + rho_hat_odd >= 0.0:
            rho_hat_t[t + 1] = rho_hat_even
            rho_hat_t[t + 2] = rho_hat_odd
        t += 2

    max_t = t - 2
    if rho_hat_even > 0.0:
        rho_hat_t[max_t + 1] = rho_hat_even

    # Geyer's initial monotone sequence on positive pairs
    k = 1
    while k <= max_t - 2:
        if (rho_hat_t[k + 1] + rho_hat_t[k + 2]) > (rho_hat_t[k - 1] + rho_hat_t[k]):
            avg_pair = 0.5 * (rho_hat_t[k - 1] + rho_hat_t[k])
            rho_hat_t[k + 1] = avg_pair
            rho_hat_t[k + 2] = avg_pair
        k += 2

    # Vehtari et al. (2021) Eq. (11) / ArviZ v0.22.0 _ess_mean
    tau_hat = -1.0 + 2.0 * float(np.sum(rho_hat_t[:max_t + 1])) + float(rho_hat_t[max_t + 1])
    n_draws = float(M * N)
    tau_hat = max(tau_hat, 1.0 / float(np.log10(max(n_draws, 10.0))))
    ess = n_draws / tau_hat
    var_plus_orig = var_plus * (scale ** 2)
    return float(ess), float(var_plus_orig)


def _bulk_ess_1d(chains: np.ndarray) -> float:
    """Vehtari et al. (2021) / ArviZ reference rank-normalized multi-chain bulk ESS."""
    ess, _ = _ess_and_var_plus_1d(chains, rank_normalize=True)
    return ess


def _mean_ess_1d(chains: np.ndarray) -> float:
    """Vehtari et al. (2021) / ArviZ reference multi-chain ESS on the original (untransformed) draws."""
    ess, _ = _ess_and_var_plus_1d(chains, rank_normalize=False)
    return ess


def _mcse_mean_1d(chains: np.ndarray) -> float:
    """Mean-specific MCSE from the multi-chain long-run variance of the original (untransformed) draws."""
    ess_mean, var_plus = _ess_and_var_plus_1d(chains, rank_normalize=False)
    if not np.isfinite(var_plus):
        return float("nan")
    if ess_mean <= 0.0:
        return float("inf") if var_plus > 0.0 else 0.0
    return float(np.sqrt(max(var_plus, 0.0) / ess_mean))


def compute_coord_ess(draws_3d: np.ndarray) -> np.ndarray:
    """Return per-coordinate Vehtari et al. (2021) rank-normalized bulk ESS for (C, S, d) chains."""
    d = draws_3d.shape[2]
    return np.array([_bulk_ess_1d(draws_3d[:, :, j]) for j in range(d)], dtype=np.float64)


def compute_coord_mean_mcse(draws_3d: np.ndarray) -> np.ndarray:
    """Return per-coordinate mean-specific MCSE from the long-run variance of the original draws."""
    d = draws_3d.shape[2]
    return np.array([_mcse_mean_1d(draws_3d[:, :, j]) for j in range(d)], dtype=np.float64)


def compute_mcmc_diagnostics(draws_3d: np.ndarray, is_divergent: np.ndarray) -> MCMCDiagnostics:
    """Compute Vehtari et al. (2021) rank-normalized folded split-Rhat, bulk ESS, and divergences."""
    C, S, d = draws_3d.shape
    rhats = np.array([_split_rhat_1d(draws_3d[:, :, j]) for j in range(d)], dtype=np.float64)
    esses = compute_coord_ess(draws_3d)
    return MCMCDiagnostics(
        rhat_max=float(np.max(rhats)),
        min_chain_ess=float(np.min(esses)),
        median_chain_ess=float(np.median(esses)),
        n_divergences=int(np.sum(is_divergent)),
        total_draws=int(C * S),
    )


@lru_cache(maxsize=24)
def _build_vmapped_nuts(
    family: str,
    prior_std: float,
    sigma_model: float,
    n_trials: float,
    num_warmup: int,
    num_samples: int,
):
    """Build JIT-compiled BlackJAX NUTS vmapped over (rng_key, eta) returning (draws, is_divergent)."""
    logdensity = make_jax_logdensity(
        family=family,
        prior_std=prior_std,
        sigma_model=sigma_model,
        n_trials=n_trials,
    )

    def sample_single_chain(rng_key, X, y, eta):
        d = X.shape[1]
        k_warm, k_samp = jax.random.split(rng_key)
        logp = lambda th: logdensity(th, X, y, eta)
        warmup = blackjax.window_adaptation(blackjax.nuts, logp)
        (state, params), _ = warmup.run(k_warm, jnp.zeros(d, dtype=jnp.float64), num_steps=num_warmup)
        kernel = blackjax.nuts(logp, **params).step

        def step_fn(st, k):
            st, info = kernel(k, st)
            return st, (st.position, info.is_divergent)

        keys = jax.random.split(k_samp, num_samples)
        _, (draws, divs) = jax.lax.scan(step_fn, state, keys)
        return draws, divs

    return jax.jit(jax.vmap(sample_single_chain, in_axes=(0, None, None, 0)))


@lru_cache(maxsize=12)
def _build_vmapped_boot_nuts(
    family: str,
    prior_std: float,
    sigma_model: float,
    n_trials: float,
    num_warmup: int,
    num_samples: int,
):
    """Build JIT-compiled BlackJAX NUTS vmapped over (rng_key, X_boot, y_boot) at shared eta."""
    logdensity = make_jax_logdensity(
        family=family,
        prior_std=prior_std,
        sigma_model=sigma_model,
        n_trials=n_trials,
    )

    def sample_boot_chain(rng_key, X_b, y_b, eta):
        d = X_b.shape[1]
        k_warm, k_samp = jax.random.split(rng_key)
        logp = lambda th: logdensity(th, X_b, y_b, eta)
        warmup = blackjax.window_adaptation(blackjax.nuts, logp)
        (state, params), _ = warmup.run(k_warm, jnp.zeros(d, dtype=jnp.float64), num_steps=num_warmup)
        kernel = blackjax.nuts(logp, **params).step

        def step_fn(st, k):
            st, info = kernel(k, st)
            return st, (st.position, info.is_divergent)

        keys = jax.random.split(k_samp, num_samples)
        _, (draws, divs) = jax.lax.scan(step_fn, state, keys)
        return draws, divs

    return jax.jit(jax.vmap(sample_boot_chain, in_axes=(0, 0, 0, None)))


def fit_mle_np(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    l2_reg: float = 1e-6,
    grad_tol: float = 1e-4,
) -> np.ndarray:
    """Verified empirical risk minimizer with exact analytical gradients, L-BFGS-B + Newton polish, and convergence check."""
    d = X.shape[1]
    if spec.family == "gaussian":
        XtX = X.T @ X
        if l2_reg > 0.0:
            XtX = XtX + l2_reg * np.eye(d)
        try:
            theta_hat = np.linalg.solve(XtX, X.T @ y)
        except np.linalg.LinAlgError:
            theta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
        return np.asarray(theta_hat, dtype=np.float64)

    def obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        ll = pointwise_loglik_np(theta[None, :], X, y, spec)[0]
        scores, _, _ = pointwise_score_and_hessian_np(theta, X, y, spec)
        loss = -float(np.sum(ll)) + 0.5 * l2_reg * float(np.sum(theta ** 2))
        grad = np.sum(scores, axis=0) + l2_reg * theta
        return loss, grad

    init = np.zeros(d, dtype=np.float64)
    if spec.family == "poisson":
        init[0] = float(np.log(max(np.mean(y), 1e-3)))

    res = minimize(obj_and_grad, init, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 500})
    theta = np.asarray(res.x, dtype=np.float64)
    loss, grad = obj_and_grad(theta)
    grad_norm = float(np.max(np.abs(grad))) if np.all(np.isfinite(grad)) else float("inf")

    if (not res.success) or grad_norm > grad_tol:
        res2 = minimize(
            obj_and_grad, theta, jac=True, method="L-BFGS-B",
            options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 1000},
        )
        theta2 = np.asarray(res2.x, dtype=np.float64)
        loss2, grad2 = obj_and_grad(theta2)
        grad_norm2 = float(np.max(np.abs(grad2))) if np.all(np.isfinite(grad2)) else float("inf")
        if grad_norm2 < grad_norm:
            theta, loss, grad, grad_norm = theta2, loss2, grad2, grad_norm2

    # Final damped Newton-Raphson polish using exact analytical Hessian if needed
    if grad_norm > grad_tol:
        eye_d = np.eye(d, dtype=np.float64)
        for _ in range(30):
            if grad_norm <= 1e-10:
                break
            scores, _, H_lik = pointwise_score_and_hessian_np(theta, X, y, spec)
            H = 0.5 * ((H_lik + l2_reg * eye_d) + (H_lik + l2_reg * eye_d).T)
            step = None
            for damp in (0.0, 1e-10, 1e-7, 1e-4, 1e-1):
                try:
                    c_fac, low = cho_factor(H + damp * eye_d, lower=True)
                    step = -cho_solve((c_fac, low), grad)
                    if float(np.dot(grad, step)) < 0.0:
                        break
                except np.linalg.LinAlgError:
                    continue
            if step is None:
                break
            alpha = 1.0
            improved = False
            for _ls in range(25):
                cand = theta + alpha * step
                cand_loss, cand_grad = obj_and_grad(cand)
                cand_gn = float(np.max(np.abs(cand_grad))) if np.all(np.isfinite(cand_grad)) else float("inf")
                if np.isfinite(cand_loss) and (cand_loss <= loss + 1e-12 or cand_gn < grad_norm):
                    theta, loss, grad, grad_norm = cand, cand_loss, cand_grad, cand_gn
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break

    if not np.isfinite(grad_norm) or grad_norm > grad_tol:
        raise RuntimeError(
            f"fit_mle_np failed to converge for {spec.name} (family={spec.family}): "
            f"max|grad|={grad_norm:.3e} > tol={grad_tol:.3e}"
        )
    return theta


def sample_fixed_eta(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    eta: float = 1.0,
    n_chains: int = 4,
    num_warmup: int = 300,
    num_samples: int = 500,
    seed: int = 0,
    return_chains: bool = False,
):
    """Run BlackJAX NUTS at a fixed temperature eta and return (draws_flat, wall_sec, diagnostics).

    Wall-clock timing covers synchronized NUTS sampling PLUS convergence diagnostics.
    When return_chains=True, returns (draws_flat, draws_3d, wall_sec, diagnostics).
    """
    fn = _build_vmapped_nuts(
        spec.family, spec.prior_std, spec.sigma_model, spec.n_trials, num_warmup, num_samples
    )
    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(seed), n_chains)
    etas = jnp.full((n_chains,), float(eta), dtype=jnp.float64)

    t0 = time.perf_counter()
    draws, divs = fn(keys, X_j, y_j, etas)
    draws.block_until_ready()
    draws_3d = np.asarray(draws, dtype=np.float64)
    divs_2d = np.asarray(divs, dtype=bool)
    diag = compute_mcmc_diagnostics(draws_3d, divs_2d)
    wall = time.perf_counter() - t0
    draws_np = draws_3d.reshape(-1, X.shape[1])
    if return_chains:
        return draws_np, draws_3d, wall, diag
    return draws_np, wall, diag


def sample_bridge_single_pass(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    etas_ref: tuple[float, ...] = (0.04, 0.22360679774997896, 1.25),
    chains_per_temp: int = 2,
    num_warmup: int = 300,
    num_samples: int = 400,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float, MCMCDiagnostics]:
    """Run ONE batched BlackJAX NUTS pass across M reference temperatures via jax.vmap.

    Wall-clock timing covers synchronized NUTS sampling PLUS host convergence diagnostics.
    """
    K = len(etas_ref)
    total_chains = K * chains_per_temp
    fn = _build_vmapped_nuts(
        spec.family, spec.prior_std, spec.sigma_model, spec.n_trials, num_warmup, num_samples
    )
    X_j = jnp.asarray(X, dtype=jnp.float64)
    y_j = jnp.asarray(y, dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(seed), total_chains)
    etas_flat = jnp.repeat(jnp.asarray(etas_ref, dtype=jnp.float64), chains_per_temp)

    t0 = time.perf_counter()
    draws, divs = fn(keys, X_j, y_j, etas_flat)
    draws.block_until_ready()

    d = X.shape[1]
    draws_4d = np.asarray(draws, dtype=np.float64).reshape(K, chains_per_temp, num_samples, d)
    divs_3d = np.asarray(divs, dtype=bool).reshape(K, chains_per_temp, num_samples)

    # Aggregate diagnostics across anchor temperatures
    rhat_list = []
    min_ess_list = []
    med_ess_list = []
    total_divs = int(np.sum(divs_3d))
    for k in range(K):
        dk = compute_mcmc_diagnostics(draws_4d[k], divs_3d[k])
        rhat_list.append(dk.rhat_max)
        min_ess_list.append(dk.min_chain_ess)
        med_ess_list.append(dk.median_chain_ess)

    diag = MCMCDiagnostics(
        rhat_max=float(max(rhat_list)),
        min_chain_ess=float(min(min_ess_list)),
        median_chain_ess=float(np.sum(med_ess_list)),  # pooled chain ESS across K anchors
        n_divergences=total_divs,
        total_draws=int(K * chains_per_temp * num_samples),
    )
    wall = time.perf_counter() - t0
    draws_by_state = draws_4d.reshape(K, chains_per_temp * num_samples, d)
    return draws_by_state, np.asarray(etas_ref, dtype=np.float64), wall, diag


def compute_same_meat_eta(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    cluster_ids: np.ndarray | None = None,
    score_mode_override: str | None = None,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[float, np.ndarray]:
    """Same-Meat One-Fit Plug-In learning rate: eta = d / tr(H_lik^{-1} J_same_meat) at MLE.

    Uses the EXACT same HC2 / affine-invariant HAC / CR1 cluster meat estimator as MBAR Path-Sandwich.
    """
    d = X.shape[1]
    score_mode = score_mode_override if score_mode_override is not None else spec.score_mode
    theta_hat = fit_mle_np(X, y, spec, l2_reg=1e-6 if spec.family != "gaussian" else 0.0)
    scores, w_hess, H_lik = pointwise_score_and_hessian_np(theta_hat, X, y, spec)
    H_inv = np.linalg.inv(H_lik + 1e-10 * np.eye(d))
    J_mat = compute_score_meat_matrix(
        scores=scores,
        w_hess=w_hess,
        X=X,
        H_tot_inv=H_inv,
        eta=1.0,
        score_mode=score_mode,
        cluster_ids=cluster_ids,
    )
    tr_val = max(float(np.trace(H_inv @ J_mat)), 1e-12)
    eta_plug = float(np.clip(d / tr_val, eta_bounds[0], eta_bounds[1]))
    return eta_plug, theta_hat


def run_same_meat_exact_gaussian(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    n_out: int = 2000,
    seed: int = 0,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[np.ndarray, float, float]:
    """Closed-form conjugate Gaussian posterior at Same-Meat Plug-In eta (zero MCMC)."""
    if spec.family != "gaussian":
        raise ValueError("run_same_meat_exact_gaussian requires family='gaussian'")
    t0 = time.perf_counter()
    d = X.shape[1]
    eta_plug, _ = compute_same_meat_eta(X, y, spec, eta_bounds=eta_bounds)
    inv_s2 = 1.0 / (spec.sigma_model ** 2)
    prior_prec = 1.0 / (spec.prior_std ** 2)
    prec = (eta_plug * inv_s2) * (X.T @ X) + prior_prec * np.eye(d)
    cov = np.linalg.inv(prec)
    mean = cov @ ((eta_plug * inv_s2) * (X.T @ y))
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mean, cov, size=n_out)
    wall = time.perf_counter() - t0
    return draws, eta_plug, wall


def run_exact_path_conjugate_gaussian(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    eta_grid: np.ndarray | None = None,
    n_out: int = 2000,
    seed: int = 0,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[np.ndarray, float, float, str, float]:
    """Exact conjugate Gaussian Path-Sandwich comparator (zero Monte Carlo path error).

    Evaluates exact posterior moments C_eta = ((eta/sigma^2) X^T X + P_0)^{-1} and
    mu_eta = (eta/sigma^2) C_eta X^T y directly inside the identical Path-Sandwich ratio R(eta)
    along the 50-point interior grid and refines the root via Brent's method.
    """
    if spec.family != "gaussian":
        raise ValueError("run_exact_path_conjugate_gaussian requires family='gaussian'")
    t0 = time.perf_counter()
    d = X.shape[1]
    inv_s2 = 1.0 / (spec.sigma_model ** 2)
    P0 = (1.0 / (spec.prior_std ** 2)) * np.eye(d, dtype=np.float64)
    XtX = X.T @ X
    Xty = X.T @ y

    if eta_grid is None:
        eta_grid = np.geomspace(eta_bounds[0], eta_bounds[1], 50)
    else:
        eta_grid = np.asarray(eta_grid, dtype=np.float64)

    def _exact_ratio(eta_val: float) -> tuple[float, np.ndarray, np.ndarray]:
        H_tot = 0.5 * (((eta_val * inv_s2) * XtX + P0) + ((eta_val * inv_s2) * XtX + P0).T)
        c_fac, low = cho_factor(H_tot, lower=True)
        C_eta = cho_solve((c_fac, low), np.eye(d, dtype=np.float64))
        C_eta = 0.5 * (C_eta + C_eta.T)
        mu_eta = C_eta @ ((eta_val * inv_s2) * Xty)
        scores, w_hess, _ = pointwise_score_and_hessian_np(mu_eta, X, y, spec)
        J_mat = compute_score_meat_matrix(
            scores=scores, w_hess=w_hess, X=X, H_tot_inv=C_eta, eta=eta_val,
            score_mode=spec.score_mode,
        )
        cov_sand = C_eta @ ((eta_val ** 2) * J_mat) @ C_eta
        ratio, ok = safe_calibration_ratio(C_eta, cov_sand)
        return (ratio if ok else float("nan")), mu_eta, C_eta

    ratios = np.array([_exact_ratio(float(e))[0] for e in eta_grid], dtype=np.float64)
    up_idx = [
        i for i in range(len(eta_grid) - 1)
        if np.isfinite(ratios[i]) and np.isfinite(ratios[i + 1])
        and (ratios[i] - 1.0) <= 0.0 and (ratios[i + 1] - 1.0) >= 0.0
        and ((ratios[i] - 1.0) < 0.0 or (ratios[i + 1] - 1.0) > 0.0)
    ]
    dn_idx = [
        i for i in range(len(eta_grid) - 1)
        if np.isfinite(ratios[i]) and np.isfinite(ratios[i + 1])
        and (ratios[i] - 1.0) >= 0.0 and (ratios[i + 1] - 1.0) <= 0.0
        and ((ratios[i] - 1.0) > 0.0 or (ratios[i + 1] - 1.0) < 0.0)
    ]
    boundary = "none"
    if up_idx:
        idx = up_idx[-1]
        eta_hat = float(brentq(lambda e: _exact_ratio(float(e))[0] - 1.0, float(eta_grid[idx]), float(eta_grid[idx + 1]), xtol=1e-10, rtol=1e-10, maxiter=60))
    elif dn_idx:
        idx = dn_idx[-1]
        eta_hat = float(brentq(lambda e: _exact_ratio(float(e))[0] - 1.0, float(eta_grid[idx]), float(eta_grid[idx + 1]), xtol=1e-10, rtol=1e-10, maxiter=60))
    else:
        if float(np.median(ratios[np.isfinite(ratios)])) >= 1.0:
            eta_hat = float(eta_grid[0])
            boundary = "lower"
        else:
            eta_hat = float(eta_grid[-1])
            boundary = "upper"

    ratio_sel, mu_sel, C_sel = _exact_ratio(eta_hat)
    root_res = float(abs(ratio_sel - 1.0)) if np.isfinite(ratio_sel) else float("inf")
    if boundary == "lower":
        status = "boundary_low"
    elif boundary == "upper":
        status = "boundary_high"
    elif root_res <= 1e-4:
        status = "calibrated_interior"
    else:
        status = "unconverged_root"

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(mu_sel, C_sel, size=n_out)
    wall = time.perf_counter() - t0
    return draws, eta_hat, wall, status, root_res


def run_same_meat_plugin_nuts(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    cluster_ids: np.ndarray | None = None,
    score_mode_override: str | None = None,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
    n_chains: int = 4,
    num_warmup: int = 300,
    num_samples: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, float, float, float, MCMCDiagnostics]:
    """Same-Meat Plug-In eta + 1 NUTS refit, returning (draws, eta, mcmc_sec, calib_sec, diag)."""
    t_cal = time.perf_counter()
    eta_plug, _ = compute_same_meat_eta(
        X, y, spec, cluster_ids=cluster_ids, score_mode_override=score_mode_override, eta_bounds=eta_bounds
    )
    calib_sec = time.perf_counter() - t_cal
    draws, mcmc_sec, diag = sample_fixed_eta(
        X, y, spec, eta=eta_plug,
        n_chains=n_chains, num_warmup=num_warmup, num_samples=num_samples,
        seed=seed,
    )
    return draws, eta_plug, mcmc_sec, calib_sec, diag


def compute_cluster_cr1_wald(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    cluster_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Direct frequentist unpenalized MLE + CR1 cluster-sandwich Wald 95% intervals."""
    t0 = time.perf_counter()
    theta_hat = fit_mle_np(X, y, spec, l2_reg=0.0)
    scores, w_hess, H_lik = pointwise_score_and_hessian_np(theta_hat, X, y, spec)
    H_inv = np.linalg.inv(H_lik)
    J_cl = compute_score_meat_matrix(
        scores=scores, w_hess=w_hess, X=X, H_tot_inv=H_inv, eta=1.0,
        score_mode="cluster", cluster_ids=cluster_ids,
    )
    cov_cr1 = H_inv @ J_cl @ H_inv
    se = np.sqrt(np.maximum(np.diag(cov_cr1), 0.0))
    z975 = 1.959963984540054
    ci_lo = theta_hat - z975 * se
    ci_hi = theta_hat + z975 * se
    wall = time.perf_counter() - t0
    return theta_hat, cov_cr1, ci_lo, ci_hi, wall


def compute_lyddon_eta(
    X: np.ndarray, y: np.ndarray, spec: ModelSpec, eta_bounds: tuple[float, float] = (0.04, 1.25)
) -> tuple[float, np.ndarray]:
    """Lyddon, Holmes & Walker (2019) plug-in asymptotic Godambe trace ratio at MLE."""
    theta_hat = fit_mle_np(X, y, spec)
    scores, _, H_lik = pointwise_score_and_hessian_np(theta_hat, X, y, spec)
    J_iid = scores.T @ scores + 1e-8 * np.eye(X.shape[1])
    num = float(np.trace(H_lik @ np.linalg.solve(J_iid, H_lik)))
    den = max(float(np.trace(H_lik)), 1e-12)
    eta_lhw = float(np.clip(num / den, eta_bounds[0], eta_bounds[1]))
    return eta_lhw, theta_hat


def compute_trace_ratio_eta(
    X: np.ndarray, y: np.ndarray, spec: ModelSpec, eta_bounds: tuple[float, float] = (0.04, 1.25)
) -> tuple[float, np.ndarray]:
    """Sqrt-Trace Plug-In surrogate at MLE: eta = sqrt(tr(H_MLE) / tr(J_MLE))."""
    theta_hat = fit_mle_np(X, y, spec)
    scores, _, H_lik = pointwise_score_and_hessian_np(theta_hat, X, y, spec)
    J_iid = scores.T @ scores
    tr_H = max(float(np.trace(H_lik)), 1e-12)
    tr_J = max(float(np.trace(J_iid)), 1e-12)
    eta_tr = float(np.clip(np.sqrt(tr_H / tr_J), eta_bounds[0], eta_bounds[1]))
    return eta_tr, theta_hat


def run_lyddon_plugin(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    n_chains: int = 4,
    num_warmup: int = 300,
    num_samples: int = 500,
    seed: int = 0,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[np.ndarray, float, float, float, MCMCDiagnostics]:
    """Run Lyddon-Holmes-Walker (2019) plug-in calibration + NUTS refit."""
    t_cal = time.perf_counter()
    eta_lhw, _ = compute_lyddon_eta(X, y, spec, eta_bounds=eta_bounds)
    calib_sec = time.perf_counter() - t_cal
    draws, mcmc_sec, diag = sample_fixed_eta(
        X, y, spec, eta=eta_lhw,
        n_chains=n_chains, num_warmup=num_warmup, num_samples=num_samples,
        seed=seed,
    )
    return draws, eta_lhw, mcmc_sec, calib_sec, diag


def run_trace_ratio_plugin(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    n_chains: int = 4,
    num_warmup: int = 300,
    num_samples: int = 500,
    seed: int = 0,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[np.ndarray, float, float, float, MCMCDiagnostics]:
    """Run Sqrt-Trace Plug-In surrogate + NUTS refit."""
    t_cal = time.perf_counter()
    eta_tr, _ = compute_trace_ratio_eta(X, y, spec, eta_bounds=eta_bounds)
    calib_sec = time.perf_counter() - t_cal
    draws, mcmc_sec, diag = sample_fixed_eta(
        X, y, spec, eta=eta_tr,
        n_chains=n_chains, num_warmup=num_warmup, num_samples=num_samples,
        seed=seed,
    )
    return draws, eta_tr, mcmc_sec, calib_sec, diag


def _draw_bootstrap_indices(
    rng: np.random.Generator, n: int, n_boot: int, block_length: int | None
) -> np.ndarray:
    """Draw i.i.d. pairs or moving-block bootstrap index matrix of shape (n_boot, n)."""
    if block_length is None or block_length <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    L = min(int(block_length), n)
    n_blocks = int(np.ceil(n / L))
    max_start = n - L + 1
    out = np.empty((n_boot, n), dtype=np.int64)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        out[b] = idx
    return out


def run_syring_martin_gpc(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    n_boot: int = 16,
    n_iters: int = 5,
    target_cov: float = 0.95,
    boot_warmup: int = 300,
    boot_samples: int = 250,
    final_chains: int = 4,
    final_warmup: int = 300,
    final_samples: int = 500,
    seed: int = 0,
    block_length: int | None = None,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
) -> tuple[np.ndarray, float, float, float, MCMCDiagnostics]:
    """Syring & Martin (2019) GPC via vmapped bootstrap NUTS (supports moving-block bootstrap)."""
    t_cal_start = time.perf_counter()
    n, d = X.shape
    theta_hat = fit_mle_np(X, y, spec)
    rng = np.random.default_rng(seed)
    thresh = float(chi2.ppf(target_cov, df=d))

    boot_idx = _draw_bootstrap_indices(rng, n, n_boot, block_length)
    X_boot = jnp.asarray(X[boot_idx], dtype=jnp.float64)
    y_boot = jnp.asarray(y[boot_idx], dtype=jnp.float64)

    boot_fn = _build_vmapped_boot_nuts(
        spec.family, spec.prior_std, spec.sigma_model, spec.n_trials, boot_warmup, boot_samples
    )

    log_eta = 0.0
    step_scale = 2.8
    eye_d = 1e-8 * np.eye(d)
    mcmc_sec = 0.0
    calib_sec = time.perf_counter() - t_cal_start
    inner_divs = 0

    for it in range(n_iters):
        eta_cur = float(np.clip(np.exp(log_eta), eta_bounds[0], eta_bounds[1]))
        keys = jax.random.split(jax.random.PRNGKey(seed * 100 + it + 1), n_boot)
        t_m = time.perf_counter()
        draws_b, divs_b = boot_fn(keys, X_boot, y_boot, jnp.asarray(eta_cur, dtype=jnp.float64))
        draws_b.block_until_ready()
        mcmc_sec += time.perf_counter() - t_m

        t_c = time.perf_counter()
        draws_np = np.asarray(draws_b, dtype=np.float64)
        inner_divs += int(np.sum(np.asarray(divs_b, dtype=bool)))
        covered = 0
        for b in range(n_boot):
            mu_b = np.mean(draws_np[b], axis=0)
            cov_b = np.cov(draws_np[b], rowvar=False) + eye_d
            diff = theta_hat - mu_b
            maha2, ok = safe_mahalanobis_sq(diff, cov_b)
            if ok and maha2 <= thresh:
                covered += 1
        emp_cov = covered / float(n_boot)
        kappa_t = step_scale / ((it + 1) ** 0.65)
        log_eta = float(np.clip(log_eta + kappa_t * (emp_cov - target_cov), np.log(eta_bounds[0]), np.log(eta_bounds[1])))
        calib_sec += time.perf_counter() - t_c

    eta_gpc = float(np.clip(np.exp(log_eta), eta_bounds[0], eta_bounds[1]))
    draws_final, mcmc_fin, diag_fin = sample_fixed_eta(
        X, y, spec, eta=eta_gpc,
        n_chains=final_chains, num_warmup=final_warmup, num_samples=final_samples,
        seed=seed * 100 + 99,
    )
    mcmc_sec += mcmc_fin
    diag_tot = MCMCDiagnostics(
        rhat_max=diag_fin.rhat_max,
        min_chain_ess=diag_fin.min_chain_ess,
        median_chain_ess=diag_fin.median_chain_ess,
        n_divergences=diag_fin.n_divergences + inner_divs,
        total_draws=diag_fin.total_draws,
    )
    return draws_final, eta_gpc, mcmc_sec, calib_sec, diag_tot


def run_gaussian_exact_gpc(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    n_boot: int = 100,
    n_iters: int = 12,
    target_cov: float = 0.95,
    block_length: int | None = None,
    eta_bounds: tuple[float, float] = (0.04, 1.25),
    n_out: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Closed-form conjugate Gaussian GPC (for warm exact-Gaussian timing comparison)."""
    t0 = time.perf_counter()
    n, d = X.shape
    inv_s2 = 1.0 / (spec.sigma_model ** 2)
    prior_prec = 1.0 / (spec.prior_std ** 2)
    eye_d = np.eye(d)
    theta_hat = fit_mle_np(X, y, spec, l2_reg=0.0)
    rng = np.random.default_rng(seed)
    thresh = float(chi2.ppf(target_cov, df=d))

    boot_idx = _draw_bootstrap_indices(rng, n, n_boot, block_length)
    XtX_b = [X[idx].T @ X[idx] for idx in boot_idx]
    Xty_b = [X[idx].T @ y[idx] for idx in boot_idx]

    log_eta = 0.0
    step_scale = 2.8
    for it in range(n_iters):
        eta_cur = float(np.clip(np.exp(log_eta), eta_bounds[0], eta_bounds[1]))
        covered = 0
        for b in range(n_boot):
            prec = (eta_cur * inv_s2) * XtX_b[b] + prior_prec * eye_d
            mu_b = np.linalg.solve(prec, (eta_cur * inv_s2) * Xty_b[b])
            diff = theta_hat - mu_b
            maha2 = float(diff @ (prec @ diff))
            if maha2 <= thresh:
                covered += 1
        emp_cov = covered / float(n_boot)
        kappa_t = step_scale / ((it + 1) ** 0.65)
        log_eta = float(np.clip(log_eta + kappa_t * (emp_cov - target_cov), np.log(eta_bounds[0]), np.log(eta_bounds[1])))

    eta_gpc = float(np.clip(np.exp(log_eta), eta_bounds[0], eta_bounds[1]))
    prec_f = (eta_gpc * inv_s2) * (X.T @ X) + prior_prec * eye_d
    cov_f = np.linalg.inv(prec_f)
    mean_f = cov_f @ ((eta_gpc * inv_s2) * (X.T @ y))
    draws = rng.multivariate_normal(mean_f, cov_f, size=n_out)
    return draws, eta_gpc, time.perf_counter() - t0


def run_brute_force_5fold_cv(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    eta_grid: tuple[float, ...] = (0.04, 0.06, 0.10, 0.16, 0.25, 0.40, 0.63, 0.90, 1.25),
    n_folds: int = 5,
    cv_chains: int = 2,
    cv_warmup: int = 300,
    cv_samples: int = 300,
    final_chains: int = 4,
    final_warmup: int = 300,
    final_samples: int = 500,
    seed: int = 0,
    cluster_ids: np.ndarray | None = None,
    blocked_folds: bool = False,
    inner_linpred_designs: tuple[np.ndarray, ...] | None = None,
    inner_linpred_out: list[float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray, float, float, MCMCDiagnostics]:
    """Brute-Force 5-Fold Nested-CV Power Posterior MCMC (supports grouped & contiguous blocked folds)."""
    t_setup = time.perf_counter()
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    if cluster_ids is not None:
        uniq = rng.permutation(np.unique(cluster_ids))
        c_folds = np.array_split(uniq, n_folds)
        folds = [np.where(np.isin(cluster_ids, cf))[0] for cf in c_folds]
    elif blocked_folds:
        # Contiguous temporal blocks preserving AR(1) serial dependence structure
        folds = np.array_split(np.arange(n), n_folds)
    else:
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_folds)

    cv_fn = _build_vmapped_nuts(
        spec.family, spec.prior_std, spec.sigma_model, spec.n_trials, cv_warmup, cv_samples
    )
    etas_arr = np.asarray(eta_grid, dtype=np.float64)
    G = len(etas_arr)
    cv_elpd = np.zeros(G, dtype=np.float64)
    etas_flat_j = jnp.repeat(jnp.asarray(etas_arr, dtype=jnp.float64), cv_chains)
    mcmc_sec = 0.0
    calib_sec = time.perf_counter() - t_setup
    inner_divs = 0

    for f_idx, va_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
        X_tr = jnp.asarray(X[tr_idx], dtype=jnp.float64)
        y_tr = jnp.asarray(y[tr_idx], dtype=jnp.float64)
        X_va = X[va_idx]
        y_va = y[va_idx]

        keys = jax.random.split(jax.random.PRNGKey(seed * 100 + f_idx + 1), G * cv_chains)
        t_m = time.perf_counter()
        draws, divs_cv = cv_fn(keys, X_tr, y_tr, etas_flat_j)
        draws.block_until_ready()
        mcmc_sec += time.perf_counter() - t_m

        t_c = time.perf_counter()
        draws_np = np.asarray(draws, dtype=np.float64).reshape(G, cv_chains * cv_samples, X.shape[1])
        inner_divs += int(np.sum(np.asarray(divs_cv, dtype=bool)))
        for g_idx in range(G):
            ll_va = pointwise_loglik_np(draws_np[g_idx], X_va, y_va, spec)
            m = np.max(ll_va, axis=0)
            lpd = m + np.log(np.mean(np.exp(ll_va - m[None, :]), axis=0))
            cv_elpd[g_idx] += float(np.sum(lpd))
        calib_sec += time.perf_counter() - t_c
        if inner_linpred_designs is not None and inner_linpred_out is not None:
            flat_cv = draws_np.reshape(-1, X.shape[1])
            for X_des in inner_linpred_designs:
                inner_linpred_out.append(float(np.max(np.abs(flat_cv @ X_des.T))))

    best_idx = int(np.argmax(cv_elpd))
    eta_cv = float(etas_arr[best_idx])

    samples_final, mcmc_fin, diag_fin = sample_fixed_eta(
        X, y, spec, eta=eta_cv,
        n_chains=final_chains, num_warmup=final_warmup, num_samples=final_samples,
        seed=seed * 100 + 99,
    )
    mcmc_sec += mcmc_fin
    diag_tot = MCMCDiagnostics(
        rhat_max=diag_fin.rhat_max,
        min_chain_ess=diag_fin.min_chain_ess,
        median_chain_ess=diag_fin.median_chain_ess,
        n_divergences=diag_fin.n_divergences + inner_divs,
        total_draws=diag_fin.total_draws,
    )
    return samples_final, eta_cv, cv_elpd / n, mcmc_sec, calib_sec, diag_tot


def run_gaussian_exact_5fold_cv(
    X: np.ndarray,
    y: np.ndarray,
    spec: ModelSpec,
    eta_grid: tuple[float, ...] = (0.04, 0.06, 0.10, 0.16, 0.25, 0.40, 0.63, 0.90, 1.25),
    n_folds: int = 5,
    blocked_folds: bool = False,
    n_out: int = 2000,
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """Closed-form conjugate Gaussian 5-fold CV (exact predictive marginal density per fold)."""
    t0 = time.perf_counter()
    n, d = X.shape
    s2 = spec.sigma_model ** 2
    inv_s2 = 1.0 / s2
    prior_prec = 1.0 / (spec.prior_std ** 2)
    eye_d = np.eye(d)
    rng = np.random.default_rng(seed)

    if blocked_folds:
        folds = np.array_split(np.arange(n), n_folds)
    else:
        folds = np.array_split(rng.permutation(n), n_folds)

    etas_arr = np.asarray(eta_grid, dtype=np.float64)
    cv_elpd = np.zeros(len(etas_arr), dtype=np.float64)
    for f_idx, va_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        XtX_tr = X_tr.T @ X_tr
        Xty_tr = X_tr.T @ y_tr
        for g_idx, eta_v in enumerate(etas_arr):
            prec = (eta_v * inv_s2) * XtX_tr + prior_prec * eye_d
            cov = np.linalg.inv(prec)
            mu = cov @ ((eta_v * inv_s2) * Xty_tr)
            pred_mu = X_va @ mu
            pred_var = s2 + np.sum((X_va @ cov) * X_va, axis=1)
            elpd_va = -0.5 * (np.log(2.0 * np.pi * pred_var) + ((y_va - pred_mu) ** 2) / pred_var)
            cv_elpd[g_idx] += float(np.sum(elpd_va))

    eta_cv = float(etas_arr[int(np.argmax(cv_elpd))])
    prec_f = (eta_cv * inv_s2) * (X.T @ X) + prior_prec * eye_d
    cov_f = np.linalg.inv(prec_f)
    mean_f = cov_f @ ((eta_cv * inv_s2) * (X.T @ y))
    draws = rng.multivariate_normal(mean_f, cov_f, size=n_out)
    return draws, eta_cv, time.perf_counter() - t0
