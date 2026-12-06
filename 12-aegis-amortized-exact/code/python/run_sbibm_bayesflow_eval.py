#!/usr/bin/env python3
"""BayesFlow-Standard sbibm Evaluation & Direct Comparison Suite for Paper 12 (Aegis-ABI).

Directly benchmarks actual BayesFlow 2.x (CouplingFlow and Optimal-Transport FlowMatching,
JAX backend) head-to-head against Aegis-ABI (Layer-1 amortized proposal + Layer-2 exact
scale-equivariant PSIS certification & Tempered SMC escalation) on 4 canonical sbibm tasks:

  1. two_moons       (d=2,  n_y=2,  bimodal crescent posterior; exact analytical reference)
  2. slcp            (d=5,  n_y=8,  4-mode non-identifiable posterior; high-budget symmetry-exact SMC reference + cross-seed check)
  3. gaussian_linear (d=10, n_y=10, conjugate Gaussian; exact analytical reference)
  4. bernoulli_glm   (d=10, n_y=10, 100-trial Bernoulli GLM; independent 4-chain BlackJAX NUTS reference)

Computes the exact BayesFlow publication metric suite:
  - C2ST (5-fold stratified MLP classifier accuracy on 1,000 draws; ideal = 0.50)
  - Multi-scale RBF MMD (square root of clipped multi-scale squared-MMD estimate with median-heuristic data-dependent bandwidths {0.25, 0.5, 1, 2, 4} on 500 draws)
  - NRMSE (dimension-averaged normalized RMSE of posterior means vs true parameters)
  - Posterior Contraction (1 - Var(theta | y) / Var(theta))
  - Posterior z-score (|mu_hat - theta*| / sd_hat)
  - SBC Rank ECDF-diff: global Bonferroni-adjusted KS + DKW check across coordinates AND within-coordinate 95% simultaneous Monte Carlo ECDF band (Sailynoja et al. 2022)
  - Aegis Layer-2 Certification (PSIS k-hat, ESS%, escalation rate, post-escalation C2ST/MMD)

Outputs:
  - results/sbibm_bayesflow_eval.csv
  - results/sbibm_bayesflow_per_obs.csv
  - results/sbibm_bayesflow_ecdf.csv
  - results/sbibm_bayesflow_eval.json (strict RFC-8259 JSON)
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import binom
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import bayesflow as bf
import blackjax
import jax
import jax.numpy as jnp
import keras

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from aegis_abi.diagnostics import global_sbc_audit, psis_log_weights


# =============================================================================
# Strict RFC-8259 JSON Sanitizer
# =============================================================================

def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


# =============================================================================
# Canonical sbibm Tasks (Lueckmann et al. 2021)
# =============================================================================

class SBIBMTask:
    name: str
    dim: int
    obs_dim: int
    prior_var: np.ndarray

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_likelihood(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def log_joint(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        lp = self.log_prior(theta)
        ll = np.where(np.isfinite(lp), self.log_likelihood(theta, y_obs), -np.inf)
        return lp + ll

    def sample_reference(self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class TwoMoonsTask(SBIBMTask):
    """sbibm two_moons (d=2, n_y=2): bimodal crescent posterior with exact rejection reference."""

    def __init__(self) -> None:
        self.name = "two_moons"
        self.dim = 2
        self.obs_dim = 2
        self.prior_var = np.full(2, (2.0 ** 2) / 12.0, dtype=np.float64)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-1.0, 1.0, size=(n, 2))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = theta.shape[0]
        a = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=n)
        r = rng.normal(0.1, 0.01, size=n)
        p1 = r * np.cos(a) + 0.25
        p2 = r * np.sin(a)
        x1 = p1 - np.abs(theta[:, 0] + theta[:, 1]) / np.sqrt(2.0)
        x2 = p2 + (-theta[:, 0] + theta[:, 1]) / np.sqrt(2.0)
        return np.stack([x1, x2], axis=-1)

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        in_box = np.all((theta >= -1.0) & (theta <= 1.0), axis=-1)
        return np.where(in_box, -2.0 * np.log(2.0), -np.inf)

    def log_likelihood(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        p1 = y_obs[0] + np.abs(theta[:, 0] + theta[:, 1]) / np.sqrt(2.0) - 0.25
        p2 = y_obs[1] - (-theta[:, 0] + theta[:, 1]) / np.sqrt(2.0)
        r = np.sqrt(p1 * p1 + p2 * p2)
        valid = (p1 > 0.0) & (r > 1e-12)
        r_safe = np.where(valid, r, 1.0)
        ll = (
            -np.log(np.pi)
            - np.log(r_safe)
            - 0.5 * np.log(2.0 * np.pi * (0.01 ** 2))
            - 0.5 * ((r_safe - 0.1) / 0.01) ** 2
        )
        return np.where(valid, ll, -np.inf)

    def sample_reference(self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        # Exact analytical rejection sampler (Lueckmann et al. 2021)
        accepted: List[np.ndarray] = []
        total = 0
        batch = max(4096, 4 * n_draws)
        inv_s2 = 1.0 / np.sqrt(2.0)
        while total < n_draws:
            a = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, size=batch)
            r = rng.normal(0.1, 0.01, size=batch)
            p1 = r * np.cos(a) + 0.25
            p2 = r * np.sin(a)
            q1 = p1 - y_obs[0]
            q2 = p2 - y_obs[1]
            signs = rng.choice(np.array([-1.0, 1.0]), size=batch)
            A = signs * q1
            B = -q2
            t1 = (A - B) * inv_s2
            t2 = (A + B) * inv_s2
            valid = (r > 0.0) & (q1 >= 0.0) & (np.abs(t1) <= 1.0) & (np.abs(t2) <= 1.0)
            if np.any(valid):
                pts = np.stack([t1[valid], t2[valid]], axis=-1)
                accepted.append(pts)
                total += pts.shape[0]
        return np.concatenate(accepted, axis=0)[:n_draws]


class SLCPTask(SBIBMTask):
    """sbibm slcp (d=5, n_y=8): 4-mode non-identifiable posterior."""

    def __init__(self) -> None:
        self.name = "slcp"
        self.dim = 5
        self.obs_dim = 8
        self.prior_var = np.full(5, (6.0 ** 2) / 12.0, dtype=np.float64)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-3.0, 3.0, size=(n, 5))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = theta.shape[0]
        m1, m2 = theta[:, 0], theta[:, 1]
        s1 = theta[:, 2] ** 2
        s2 = theta[:, 3] ** 2
        rho = np.tanh(theta[:, 4])
        # Exact upstream sbibm covariance: S + 1e-6 * I_2 (strictly PD for all theta)
        eps = 1e-6
        S00 = s1 ** 2 + eps
        S11 = s2 ** 2 + eps
        S01 = rho * s1 * s2
        det = S00 * S11 - S01 ** 2
        L00 = np.sqrt(S00)
        L10 = S01 / L00
        L11 = np.sqrt(np.maximum(det / S00, 1e-18))
        z = rng.normal(size=(n, 4, 2))
        y1 = m1[:, None] + L00[:, None] * z[:, :, 0]
        y2 = m2[:, None] + L10[:, None] * z[:, :, 0] + L11[:, None] * z[:, :, 1]
        y = np.stack([y1, y2], axis=-1).reshape(n, 8)
        return y

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        in_box = np.all((theta >= -3.0) & (theta <= 3.0), axis=-1)
        return np.where(in_box, -5.0 * np.log(6.0), -np.inf)

    def log_likelihood(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        y = y_obs.reshape(4, 2)
        m = theta[:, :2]  # (N, 2)
        s1 = theta[:, 2] ** 2
        s2 = theta[:, 3] ** 2
        rho = np.tanh(theta[:, 4])
        # Exact upstream sbibm covariance: S + 1e-6 * I_2 (no ad-hoc std flooring)
        eps = 1e-6
        S00 = s1 ** 2 + eps
        S11 = s2 ** 2 + eps
        S01 = rho * s1 * s2
        det = S00 * S11 - S01 ** 2
        log_det = np.log(det)

        dx1 = y[None, :, 0] - m[:, 0:1]
        dx2 = y[None, :, 1] - m[:, 1:2]
        quad = (
            S11[:, None] * dx1 ** 2
            - 2.0 * S01[:, None] * dx1 * dx2
            + S00[:, None] * dx2 ** 2
        ) / det[:, None]
        ll = -4.0 * np.log(2.0 * np.pi) - 2.0 * log_det - 0.5 * np.sum(quad, axis=1)
        return np.where(np.isfinite(ll), ll, -np.inf)

    def sample_reference(self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        # Exploit exact 4-way sign invariance (theta_3 -> -theta_3, theta_4 -> -theta_4):
        # run high-budget Tempered SMC (4,096 particles, 20 DE-MH steps, strict beta=1 completion)
        # on the positive quadrant (theta_3 >= 0, theta_4 >= 0), subsample without replacement,
        # then apply exact i.i.d. Rademacher sign flips to (theta_3, theta_4).
        def log_prior_pos(th: np.ndarray) -> np.ndarray:
            in_box = (
                (th[:, 0] >= -3.0) & (th[:, 0] <= 3.0)
                & (th[:, 1] >= -3.0) & (th[:, 1] <= 3.0)
                & (th[:, 2] >= 0.0) & (th[:, 2] <= 3.0)
                & (th[:, 3] >= 0.0) & (th[:, 3] <= 3.0)
                & (th[:, 4] >= -3.0) & (th[:, 4] <= 3.0)
            )
            return np.where(in_box, -5.0 * np.log(6.0) + 2.0 * np.log(2.0), -np.inf)

        def sample_prior_pos(n: int, r: np.random.Generator) -> np.ndarray:
            th = r.uniform(-3.0, 3.0, size=(n, 5))
            th[:, 2] = np.abs(th[:, 2])
            th[:, 3] = np.abs(th[:, 3])
            return th

        n_part = max(4096, n_draws)
        particles_pos = tempered_smc_demh(
            sample_init=sample_prior_pos,
            log_prior_fn=log_prior_pos,
            log_lik_fn=lambda th: self.log_likelihood(th, y_obs),
            n_particles=n_part,
            ess_target=0.80,
            n_rejuv_steps=20,
            rng=rng,
            max_stages=80,
            require_complete=True,
        )
        sel = rng.choice(n_part, size=n_draws, replace=False)
        draws_pos = particles_pos[sel].copy()
        s3 = rng.choice(np.array([-1.0, 1.0]), size=n_draws)
        s4 = rng.choice(np.array([-1.0, 1.0]), size=n_draws)
        draws_pos[:, 2] *= s3
        draws_pos[:, 3] *= s4
        return draws_pos


class GaussianLinearTask(SBIBMTask):
    """sbibm gaussian_linear (d=10, n_y=10): exact conjugate Gaussian posterior."""

    def __init__(self) -> None:
        self.name = "gaussian_linear"
        self.dim = 10
        self.obs_dim = 10
        self.var0 = 0.1
        self.var_lik = 0.1
        self.prior_var = np.full(10, self.var0, dtype=np.float64)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.normal(0.0, np.sqrt(self.var0), size=(n, self.dim))

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return theta + rng.normal(0.0, np.sqrt(self.var_lik), size=theta.shape)

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        return -0.5 * self.dim * np.log(2.0 * np.pi * self.var0) - 0.5 * np.sum(theta ** 2, axis=-1) / self.var0

    def log_likelihood(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        diff = y_obs[None, :] - theta
        return -0.5 * self.dim * np.log(2.0 * np.pi * self.var_lik) - 0.5 * np.sum(diff ** 2, axis=-1) / self.var_lik

    def sample_reference(self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        post_var = 1.0 / (1.0 / self.var0 + 1.0 / self.var_lik)
        post_mean = (post_var / self.var_lik) * y_obs
        return rng.normal(post_mean[None, :], np.sqrt(post_var), size=(n_draws, self.dim))


def compute_split_rhat(chains: np.ndarray) -> float:
    """Compute maximum split-Rhat across all dimensions for chains of shape (C, N, D)."""
    c, n, d = chains.shape
    half = n // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)  # (2C, half, D)
    m = split.shape[0]
    chain_means = np.mean(split, axis=1)  # (m, D)
    chain_vars = np.var(split, axis=1, ddof=1)  # (m, D)
    W = np.mean(chain_vars, axis=0)
    B = half * np.var(chain_means, axis=0, ddof=1)
    var_hat = ((half - 1.0) / half) * W + (1.0 / half) * B
    rhat = np.sqrt(np.maximum(var_hat / np.maximum(W, 1e-12), 1.0))
    return float(np.max(rhat))


class BernoulliGLMTask(SBIBMTask):
    """Exact upstream sbibm bernoulli_glm (d=10, n_y=10): 100-trial lagged-stimulus Bernoulli GLM."""

    def __init__(self, stimulus_seed: int = 42) -> None:
        self.name = "bernoulli_glm"
        self.dim = 10
        self.obs_dim = 10
        self.T = 100
        # Exact upstream sbibm stimulus sequence: N(0, 1) with RandomState(42), float32 -> float64
        stimulus_I = np.random.RandomState(stimulus_seed).randn(self.T).astype(np.float32).astype(np.float64)
        # Exact upstream sbibm design matrix: 9 lagged columns of the single fixed stimulus
        self.X = np.zeros((self.T, 9), dtype=np.float64)
        for j in range(9):
            self.X[j:, j] = stimulus_I[0 : self.T - j]
        # Exact upstream sbibm prior precision matrix Binv:
        # intercept precision = 0.5 (variance = 2.0), filter precision = F^T F
        M = self.dim - 1
        D = np.diag(np.ones(M, dtype=np.float64)) - np.diag(np.ones(M - 1, dtype=np.float64), -1)
        F = D @ D + np.diag(np.arange(M, dtype=np.float64) / float(M)) ** 0.5
        self.prior_prec = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.prior_prec[0, 0] = 0.5
        self.prior_prec[1:, 1:] = F.T @ F
        self.prior_cov = np.linalg.inv(self.prior_prec)
        self.prior_chol = np.linalg.cholesky(self.prior_cov)
        sign, logdet = np.linalg.slogdet(self.prior_cov)
        assert sign > 0
        self.prior_lognorm = -0.5 * (10.0 * np.log(2.0 * np.pi) + logdet)
        self.prior_var = np.diag(self.prior_cov).copy()
        self.ref_diagnostics: List[Dict[str, Any]] = []
        self._X_jnp = jnp.asarray(self.X, dtype=jnp.float32)
        self._prec_jnp = jnp.asarray(self.prior_prec, dtype=jnp.float32)

    def sample_prior(self, n: int, rng: np.random.Generator) -> np.ndarray:
        z = rng.normal(size=(n, 10))
        return z @ self.prior_chol.T

    def simulate(self, theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Linear predictor eta = beta + X f^T -> shape (N, T)
        beta = theta[:, 0:1]
        f = theta[:, 1:]
        eta = beta + f @ self.X.T
        probs = expit(eta)
        y = (rng.uniform(size=probs.shape) < probs).astype(np.float64)
        # Exact minimal sufficient statistics s(y) = (sum y, X^T y) matching upstream conv1d STA
        s0 = np.sum(y, axis=1, keepdims=True)
        sf = y @ self.X
        return np.concatenate([s0, sf], axis=1)

    def log_prior(self, theta: np.ndarray) -> np.ndarray:
        quad = np.einsum("ni,ij,nj->n", theta, self.prior_prec, theta)
        return self.prior_lognorm - 0.5 * quad

    def log_likelihood(self, theta: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
        # Canonical-link Bernoulli GLM log-likelihood depends only on s(y) = (sum y, X^T y)
        # up to a theta-independent constant!
        beta = theta[:, 0:1]
        f = theta[:, 1:]
        eta = beta + f @ self.X.T  # (N, T)
        sum_log1pexp = np.sum(np.logaddexp(0.0, eta), axis=1)
        linear_term = theta @ y_obs
        return linear_term - sum_log1pexp

    def sample_reference(self, y_obs: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        # Independent 4-chain BlackJAX NUTS on the strictly log-concave 10D posterior
        # (completely independent of Aegis's SMC routine).
        num_chains = 4
        num_warmup = 500
        num_samples = 1000
        y_jnp = jnp.asarray(y_obs, dtype=jnp.float32)
        X_jnp = self._X_jnp
        prec_jnp = self._prec_jnp

        def logdensity_fn(th: jax.Array) -> jax.Array:
            lp = -0.5 * jnp.dot(th, prec_jnp @ th)
            eta = th[0] + X_jnp @ th[1:]
            ll = jnp.dot(th, y_jnp) - jnp.sum(jnp.logaddexp(0.0, eta))
            return lp + ll

        init_positions = jnp.asarray(self.sample_prior(num_chains, rng) * 0.25, dtype=jnp.float32)
        seed_int = int(rng.integers(0, 2**31 - 1))
        master_key = jax.random.PRNGKey(seed_int)
        warmup_keys = jax.random.split(master_key, num_chains)
        sample_keys = jax.random.split(jax.random.fold_in(master_key, 1), num_chains)

        warmup = blackjax.window_adaptation(blackjax.nuts, logdensity_fn)

        def run_single_chain(init_pos: jax.Array, w_key: jax.Array, s_key: jax.Array):
            (state, params), _ = warmup.run(w_key, init_pos, num_steps=num_warmup)
            kernel = blackjax.nuts(logdensity_fn, **params).step

            def one_step(st, k):
                st, info = kernel(k, st)
                return st, (st.position, info.is_divergent, info.acceptance_rate)

            keys = jax.random.split(s_key, num_samples)
            _, (positions, is_div, acc) = jax.lax.scan(one_step, state, keys)
            return positions, is_div, acc

        chains_pos, chains_div, chains_acc = jax.jit(jax.vmap(run_single_chain))(
            init_positions, warmup_keys, sample_keys
        )
        chains_np = np.asarray(chains_pos, dtype=np.float64)  # (4, 1000, 10)
        total_div = int(np.sum(np.asarray(chains_div)))
        mean_acc = float(np.mean(np.asarray(chains_acc)))
        max_rhat = compute_split_rhat(chains_np)
        assert total_div == 0, f"Bernoulli GLM NUTS reference had {total_div} divergences"
        assert max_rhat < 1.01, f"Bernoulli GLM NUTS reference failed Rhat < 1.01 (got {max_rhat:.4f})"

        self.ref_diagnostics.append({
            "num_chains": num_chains,
            "num_warmup": num_warmup,
            "num_samples_per_chain": num_samples,
            "max_rhat": max_rhat,
            "total_divergences": total_div,
            "mean_accept_rate": mean_acc,
        })
        flat = chains_np.reshape(-1, self.dim)
        sel = rng.choice(flat.shape[0], size=n_draws, replace=False)
        return flat[sel]


# =============================================================================
# Vectorized Exact Split-Ensemble DE-MH & Tempered SMC
# =============================================================================

def _systematic_resample(weights: np.ndarray, n_out: int, rng: np.random.Generator) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w_sum = np.sum(w)
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return rng.integers(0, w.size, size=n_out)
    w = w / w_sum
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = rng.uniform(0.0, 1.0 / n_out)
    positions = u0 + np.arange(n_out, dtype=np.float64) / n_out
    return np.searchsorted(cdf, positions)


def demh_rejuvenate(
    particles: np.ndarray,
    log_target_fn: Callable[[np.ndarray], np.ndarray],
    n_steps: int,
    rng: np.random.Generator,
    mode_hop_prob: float = 0.25,
) -> np.ndarray:
    """Strictly invariant split-ensemble Differential-Evolution Metropolis-Hastings (ter Braak 2006).

    Splits particles into two halves A and B; updates A using difference vectors strictly from B,
    then updates B using difference vectors strictly from the updated A. Conditioned on the
    complementary half, the proposal is strictly symmetric so Metropolis acceptance is exact.
    """
    x = particles.copy()
    n, d = x.shape
    half = n // 2
    gamma_local = 2.38 / np.sqrt(2.0 * d)
    log_p = log_target_fn(x)

    for _ in range(n_steps):
        for upd_slice, ref_slice in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
            x_u = x[upd_slice]
            x_r = x[ref_slice]
            m_u = x_u.shape[0]
            m_r = x_r.shape[0]
            i1 = rng.integers(0, m_r, size=m_u)
            i2 = rng.integers(0, m_r - 1, size=m_u)
            i2 = np.where(i2 >= i1, i2 + 1, i2)
            hop = rng.uniform(size=m_u) < mode_hop_prob
            gamma = np.where(hop, 1.0, gamma_local)[:, None]
            scale_jit = np.maximum(np.std(x_r, axis=0, keepdims=True), 1e-4) * 1e-2
            prop = x_u + gamma * (x_r[i1] - x_r[i2]) + rng.normal(0.0, 1.0, size=(m_u, d)) * scale_jit
            log_p_prop = log_target_fn(prop)
            log_acc = log_p_prop - log_p[upd_slice]
            accept = np.isfinite(log_p_prop) & (np.log(rng.uniform(size=m_u)) < log_acc)
            x[upd_slice] = np.where(accept[:, None], prop, x_u)
            log_p[upd_slice] = np.where(accept, log_p_prop, log_p[upd_slice])
    return x


def tempered_smc_demh(
    sample_init: Callable[[int, np.random.Generator], np.ndarray],
    log_prior_fn: Callable[[np.ndarray], np.ndarray],
    log_lik_fn: Callable[[np.ndarray], np.ndarray],
    n_particles: int,
    ess_target: float,
    n_rejuv_steps: int,
    rng: np.random.Generator,
    max_stages: int = 80,
    require_complete: bool = True,
) -> np.ndarray:
    """Adaptive Tempered SMC from prior to exact posterior with exact split-ensemble DE-MH."""
    particles = sample_init(n_particles, rng)
    beta = 0.0

    for _ in range(max_stages):
        if beta >= 1.0 - 1e-12:
            break
        ll = log_lik_fn(particles)
        ll_finite = np.where(np.isfinite(ll), ll, -1e30)

        def ess_at_delta(delta: float) -> float:
            lw = delta * ll_finite
            lw = lw - logsumexp(lw)
            w = np.exp(lw)
            return float(1.0 / np.sum(w * w))

        rem = 1.0 - beta
        if ess_at_delta(rem) >= ess_target * n_particles:
            beta_next = 1.0
        else:
            lo, hi = 0.0, rem
            for _ in range(32):
                mid = 0.5 * (lo + hi)
                if ess_at_delta(mid) >= ess_target * n_particles:
                    lo = mid
                else:
                    hi = mid
            beta_next = min(1.0, beta + max(lo, 1e-4))

        delta = beta_next - beta
        lw = delta * ll
        valid = np.isfinite(lw)
        if not np.any(valid):
            if require_complete:
                raise RuntimeError(f"Tempered SMC encountered all non-finite log-weights at beta={beta:.6f}")
            break
        lw_norm = np.where(valid, lw - logsumexp(lw[valid]), -np.inf)
        w = np.exp(lw_norm)
        idx = _systematic_resample(w, n_particles, rng)
        particles = particles[idx]
        beta = beta_next

        def log_target(th: np.ndarray, b: float = beta) -> np.ndarray:
            lp = log_prior_fn(th)
            return np.where(np.isfinite(lp), lp + b * log_lik_fn(th), -np.inf)

        particles = demh_rejuvenate(particles, log_target, n_steps=n_rejuv_steps, rng=rng)

    if require_complete:
        assert beta >= 1.0 - 1e-6, f"Tempered SMC did not reach beta=1.0 (stopped at beta={beta:.6f})"

    return particles


# =============================================================================
# BayesFlow Publication Metrics (C2ST, Multi-Scale MMD, NRMSE, Contraction, z, SBC)
# =============================================================================

def compute_c2st(
    post_draws: np.ndarray,
    ref_draws: np.ndarray,
    seed: int = 0,
) -> float:
    """5-fold stratified MLP C2ST accuracy (sbibm / BayesFlow standard; ideal = 0.50)."""
    n = min(post_draws.shape[0], ref_draws.shape[0])
    X = np.vstack([post_draws[:n], ref_draws[:n]])
    y = np.concatenate([np.zeros(n, dtype=np.int32), np.ones(n, dtype=np.int32)])
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(10 * X.shape[1], 10 * X.shape[1]),
            max_iter=150,
            random_state=seed,
            early_stopping=True,
            n_iter_no_change=15,
        ),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores))


def compute_multiscale_mmd(
    post_draws: np.ndarray,
    ref_draws: np.ndarray,
    bandwidth_multipliers: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0),
) -> float:
    """Square root of clipped multi-scale squared-MMD estimate with data-dependent median bandwidth (500 draws)."""
    n = min(post_draws.shape[0], ref_draws.shape[0], 500)
    x = post_draws[:n]
    y = ref_draws[:n]
    mu = np.mean(y, axis=0, keepdims=True)
    sd = np.maximum(np.std(y, axis=0, keepdims=True), 1e-6)
    xs = (x - mu) / sd
    ys = (y - mu) / sd

    dxx = np.sum((xs[:, None, :] - xs[None, :, :]) ** 2, axis=-1)
    dyy = np.sum((ys[:, None, :] - ys[None, :, :]) ** 2, axis=-1)
    dxy = np.sum((xs[:, None, :] - ys[None, :, :]) ** 2, axis=-1)

    med_sq = float(np.median(dxy))
    if not np.isfinite(med_sq) or med_sq <= 1e-8:
        med_sq = float(xs.shape[1])

    mmd2 = 0.0
    for mult in bandwidth_multipliers:
        bw = 2.0 * mult * med_sq
        kxx = np.exp(-dxx / bw)
        kyy = np.exp(-dyy / bw)
        kxy = np.exp(-dxy / bw)
        np.fill_diagonal(kxx, 0.0)
        np.fill_diagonal(kyy, 0.0)
        term = (np.sum(kxx) + np.sum(kyy)) / (n * (n - 1)) - 2.0 * np.mean(kxy)
        mmd2 += term
    mmd2 /= len(bandwidth_multipliers)
    return float(np.sqrt(max(mmd2, 0.0)))


def sailynoja_simultaneous_band(
    n_trials: int,
    n_grid: int = 100,
    alpha: float = 0.05,
    n_mc: int = 4000,
    seed: int = 12345,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneous 1-alpha ECDF-diff confidence band (Sailynoja et al. 2022)."""
    rng = np.random.default_rng(seed)
    z = np.linspace(1.0 / (n_grid + 1), n_grid / (n_grid + 1), n_grid)
    u_mc = rng.uniform(0.0, 1.0, size=(n_mc, n_trials))
    # Count <= z for each MC draw
    counts = np.sum(u_mc[:, :, None] <= z[None, None, :], axis=1)  # (n_mc, n_grid)
    # Two-sided binomial p-value at each grid point
    cdf_lo = binom.cdf(counts, n_trials, z[None, :])
    cdf_hi = binom.sf(counts - 1, n_trials, z[None, :])
    p_two = 2.0 * np.minimum(cdf_lo, cdf_hi)
    min_p = np.min(p_two, axis=1)
    gamma = float(np.quantile(min_p, alpha))
    lo = binom.ppf(0.5 * gamma, n_trials, z) / float(n_trials) - z
    hi = binom.ppf(1.0 - 0.5 * gamma, n_trials, z) / float(n_trials) - z
    return z, lo, hi


# =============================================================================
# Aegis-ABI Layer-2 Wrapper Around BayesFlow 2.x CouplingFlow
# =============================================================================

def aegis_layer2_infer_batch(
    wf_cf: bf.BasicWorkflow,
    task: SBIBMTask,
    y_all: np.ndarray,
    n_proposal: int,
    n_out: int,
    rng: np.random.Generator,
    khat_thresh: float = 0.7,
    ess_smooth_thresh: float = 0.05,
    ess_raw_thresh: float = 0.01,
) -> Dict[str, Any]:
    """Batched Aegis-ABI Layer-2 exact-likelihood PSIS certification & Tier-2 Tempered SMC escalation."""
    n_batch = y_all.shape[0]
    y_f32 = y_all.astype(np.float32)
    props = np.asarray(
        wf_cf.sample(conditions={"y": y_f32}, num_samples=n_proposal)["theta"],
        dtype=np.float64,
    )  # (n_batch, n_proposal, dim)
    props_flat = props.reshape(n_batch * n_proposal, task.dim).astype(np.float32)
    y_rep = np.repeat(y_f32, n_proposal, axis=0)
    log_q_all = np.asarray(
        wf_cf.log_prob({"theta": props_flat, "y": y_rep}),
        dtype=np.float64,
    ).reshape(n_batch, n_proposal)

    draws_out = np.zeros((n_batch, n_out, task.dim), dtype=np.float64)
    k_hats: List[float] = []
    ess_smooth_pcts: List[float] = []
    ess_raw_pcts: List[float] = []
    escalated_list: List[bool] = []

    for i in range(n_batch):
        prop = props[i]
        log_q = log_q_all[i]
        y_obs = y_all[i]
        log_target = task.log_joint(prop, y_obs)
        log_w = log_target - log_q

        psis = psis_log_weights(log_w)
        k_hat = float(psis["k_hat"])
        ess_smooth_frac = float(psis["ess_frac"])
        ess_raw_frac = float(psis["raw_ess_frac"])

        certified = (
            math.isfinite(k_hat)
            and (k_hat <= khat_thresh)
            and (ess_smooth_frac >= ess_smooth_thresh)
            and (ess_raw_frac >= ess_raw_thresh)
        )

        if certified:
            idx = _systematic_resample(psis["w_smooth"], n_out, rng)
            draws = prop[idx]
            draws = demh_rejuvenate(
                draws,
                lambda th, yo=y_obs: task.log_joint(th, yo),
                n_steps=5,
                rng=rng,
            )
            escalated = False
        else:
            draws = tempered_smc_demh(
                sample_init=task.sample_prior,
                log_prior_fn=task.log_prior,
                log_lik_fn=lambda th, yo=y_obs: task.log_likelihood(th, yo),
                n_particles=n_out,
                ess_target=0.65,
                n_rejuv_steps=8,
                rng=rng,
            )
            escalated = True

        draws_out[i] = draws
        k_hats.append(k_hat)
        ess_smooth_pcts.append(100.0 * ess_smooth_frac)
        ess_raw_pcts.append(100.0 * ess_raw_frac)
        escalated_list.append(escalated)

    return {
        "draws": draws_out,
        "k_hats": k_hats,
        "ess_smooth_pcts": ess_smooth_pcts,
        "ess_raw_pcts": ess_raw_pcts,
        "escalated": escalated_list,
    }


# =============================================================================
# Main Benchmark Runner
# =============================================================================

def run_benchmark() -> None:
    t_global = time.time()
    n_sim = 10_000
    n_obs = 15        # Held-out test observations per task for C2ST & MMD (sbibm uses 10)
    n_sbc = 200       # Calibration trials for SBC Rank ECDF-diff, NRMSE, Contraction, z-score
    n_draws = 1000    # Posterior draws per test observation (for C2ST / MMD)
    n_sbc_draws = 250 # Posterior draws per SBC trial (250 ranks -> clean discrete resolution)
    n_proposal = 1500 # Aegis Layer-2 PSIS proposal budget
    epochs = 50
    batch_size = 256

    tasks: List[SBIBMTask] = [
        TwoMoonsTask(),
        SLCPTask(),
        GaussianLinearTask(),
        BernoulliGLMTask(),
    ]

    z_grid, band_lo, band_hi = sailynoja_simultaneous_band(n_trials=n_sbc, n_grid=100, alpha=0.05)

    summary_rows: List[Dict[str, Any]] = []
    per_obs_rows: List[Dict[str, Any]] = []
    ecdf_rows: List[Dict[str, Any]] = []
    json_tasks: Dict[str, Any] = {}

    for t_idx, task in enumerate(tasks):
        print(f"\n=== Task {t_idx + 1}/4: {task.name} (d={task.dim}, n_y={task.obs_dim}) ===", flush=True)
        rng = np.random.default_rng(1000 + t_idx)
        keras.utils.set_random_seed(2000 + t_idx)

        # 1. Shared training data (matched N_sim across all methods)
        theta_train = task.sample_prior(n_sim, rng).astype(np.float32)
        y_train = task.simulate(theta_train.astype(np.float64), rng).astype(np.float32)
        train_data = {"theta": theta_train, "y": y_train}

        # 2. Shared held-out test observations (n_obs for C2ST/MMD) + SBC set (n_sbc)
        theta_obs = task.sample_prior(n_obs, rng)
        y_obs_all = task.simulate(theta_obs, rng)

        theta_sbc = task.sample_prior(n_sbc, rng)
        y_sbc_all = task.simulate(theta_sbc, rng)

        # 3. Exact / high-precision reference posteriors on the n_obs held-out test observations
        t_ref0 = time.time()
        ref_draws_all = np.zeros((n_obs, n_draws, task.dim), dtype=np.float64)
        for i in range(n_obs):
            ref_draws_all[i] = task.sample_reference(y_obs_all[i], n_draws, rng)
        print(f"  Reference posteriors ({n_obs} obs x {n_draws} draws): {time.time() - t_ref0:.2f}s", flush=True)

        ref_validation: Dict[str, Any] = {}
        if task.name == "two_moons":
            ref_validation = {
                "method": "exact_analytical_rejection",
                "note": "Discards negative-normal-radius simulator tail (probability ~8e-24).",
            }
        elif task.name == "gaussian_linear":
            ref_validation = {"method": "exact_conjugate_gaussian"}
        elif task.name == "bernoulli_glm" and isinstance(task, BernoulliGLMTask):
            max_rhat_all = max(d["max_rhat"] for d in task.ref_diagnostics)
            total_div_all = sum(d["total_divergences"] for d in task.ref_diagnostics)
            mean_acc_all = float(np.mean([d["mean_accept_rate"] for d in task.ref_diagnostics]))
            ref_validation = {
                "method": "blackjax_nuts_4chain",
                "num_chains": 4,
                "num_warmup": 500,
                "num_samples_per_chain": 1000,
                "max_rhat": max_rhat_all,
                "total_divergences": total_div_all,
                "mean_accept_rate": mean_acc_all,
            }
            print(
                f"  Bernoulli GLM 4-chain BlackJAX NUTS ref: max_Rhat={max_rhat_all:.4f}, "
                f"divergences={total_div_all}, mean_accept={mean_acc_all:.3f}",
                flush=True,
            )
        elif task.name == "slcp":
            rng_ref2 = np.random.default_rng(9000 + t_idx)
            ref2_c2st: List[float] = []
            ref2_mmd: List[float] = []
            for i in range(n_obs):
                ref2_i = task.sample_reference(y_obs_all[i], n_draws, rng_ref2)
                ref2_c2st.append(compute_c2st(ref_draws_all[i], ref2_i, seed=800 + i))
                ref2_mmd.append(compute_multiscale_mmd(ref_draws_all[i], ref2_i))
            ref_validation = {
                "method": "high_budget_symmetry_smc_4096p_20steps",
                "n_particles": 4096,
                "n_rejuv_steps": 20,
                "ess_target": 0.80,
                "strict_beta_complete": True,
                "ref_vs_ref_c2st_mean": float(np.mean(ref2_c2st)),
                "ref_vs_ref_c2st_sd": float(np.std(ref2_c2st, ddof=1)),
                "ref_vs_ref_c2st_max": float(np.max(ref2_c2st)),
                "ref_vs_ref_mmd_mean": float(np.mean(ref2_mmd)),
                "ref_vs_ref_mmd_sd": float(np.std(ref2_mmd, ddof=1)),
                "ref_vs_ref_mmd_max": float(np.max(ref2_mmd)),
            }
            print(
                f"  SLCP ref-vs-ref (2nd seed, 4096p x 20 steps): "
                f"C2ST={ref_validation['ref_vs_ref_c2st_mean']:.3f}+/-{ref_validation['ref_vs_ref_c2st_sd']:.3f} "
                f"(max {ref_validation['ref_vs_ref_c2st_max']:.3f}) | "
                f"MMD={ref_validation['ref_vs_ref_mmd_mean']:.4f} (max {ref_validation['ref_vs_ref_mmd_max']:.4f})",
                flush=True,
            )

        # 4. Train actual BayesFlow 2.x CouplingFlow
        cf_net = bf.networks.CouplingFlow(depth=6, subnet_kwargs={"widths": (128, 128)})
        wf_cf = bf.BasicWorkflow(
            inference_network=cf_net,
            inference_variables=["theta"],
            inference_conditions=["y"],
            initial_learning_rate=1e-3,
        )
        t0 = time.time()
        wf_cf.fit_offline(train_data, epochs=epochs, batch_size=batch_size, verbose=0)
        cf_train_sec = time.time() - t0
        print(f"  BayesFlow 2.x CouplingFlow trained in {cf_train_sec:.2f}s", flush=True)

        # 5. Train actual BayesFlow 2.x OT-CFM (FlowMatching with use_optimal_transport=True)
        fm_net = bf.networks.FlowMatching(
            use_optimal_transport=True,
            subnet_kwargs={"widths": (128, 128, 128)},
        )
        wf_fm = bf.BasicWorkflow(
            inference_network=fm_net,
            inference_variables=["theta"],
            inference_conditions=["y"],
            initial_learning_rate=1e-3,
        )
        t0 = time.time()
        wf_fm.fit_offline(train_data, epochs=epochs, batch_size=batch_size, verbose=0)
        fm_train_sec = time.time() - t0
        print(f"  BayesFlow 2.x OT-CFM trained in {fm_train_sec:.2f}s", flush=True)

        # 6. Evaluate all three methods on identical test sets
        methods_spec = [
            ("BF-CouplingFlow", cf_train_sec),
            ("BF-OT-CFM", fm_train_sec),
            ("Aegis-ABI", cf_train_sec),  # Reuses exact trained BF-CouplingFlow; zero extra training!
        ]

        task_json: Dict[str, Any] = {
            "dim": task.dim,
            "obs_dim": task.obs_dim,
            "n_sim": n_sim,
            "n_obs": n_obs,
            "n_sbc": n_sbc,
            "reference_validation": ref_validation,
            "methods": {},
        }

        for m_name, train_sec in methods_spec:
            # --- A. Held-out sbibm observations (C2ST, MMD, Layer-2 diagnostics) ---
            t_inf0 = time.time()
            obs_draws = np.zeros((n_obs, n_draws, task.dim), dtype=np.float64)
            obs_khats: List[float] = []
            obs_ess_pcts: List[float] = []
            obs_escalated: List[bool] = []

            if m_name == "BF-CouplingFlow":
                obs_draws = np.asarray(
                    wf_cf.sample(conditions={"y": y_obs_all.astype(np.float32)}, num_samples=n_draws)["theta"],
                    dtype=np.float64,
                )
            elif m_name == "BF-OT-CFM":
                obs_draws = np.asarray(
                    wf_fm.sample(conditions={"y": y_obs_all.astype(np.float32)}, num_samples=n_draws)["theta"],
                    dtype=np.float64,
                )
            else:
                res_obs = aegis_layer2_infer_batch(
                    wf_cf=wf_cf,
                    task=task,
                    y_all=y_obs_all,
                    n_proposal=n_proposal,
                    n_out=n_draws,
                    rng=rng,
                )
                obs_draws = res_obs["draws"]
                obs_khats = res_obs["k_hats"]
                obs_ess_pcts = res_obs["ess_smooth_pcts"]
                obs_escalated = res_obs["escalated"]

            infer_ms_per_obs = 1000.0 * (time.time() - t_inf0) / float(n_obs)

            c2st_list: List[float] = []
            mmd_list: List[float] = []
            for i in range(n_obs):
                c2st_val = compute_c2st(obs_draws[i], ref_draws_all[i], seed=500 + i)
                mmd_val = compute_multiscale_mmd(obs_draws[i], ref_draws_all[i])
                c2st_list.append(c2st_val)
                mmd_list.append(mmd_val)

                post_mean_i = np.mean(obs_draws[i], axis=0)
                post_var_i = np.var(obs_draws[i], axis=0, ddof=1)
                contr_i = float(np.mean(1.0 - post_var_i / task.prior_var))
                z_i = float(np.mean(np.abs(post_mean_i - theta_obs[i]) / np.maximum(np.sqrt(post_var_i), 1e-8)))

                per_obs_rows.append({
                    "task": task.name,
                    "method": m_name,
                    "obs_idx": i,
                    "c2st": c2st_val,
                    "mmd": mmd_val,
                    "contraction": contr_i,
                    "z_score": z_i,
                    "psis_khat": obs_khats[i] if m_name == "Aegis-ABI" else np.nan,
                    "psis_ess_pct": obs_ess_pcts[i] if m_name == "Aegis-ABI" else np.nan,
                    "escalated": int(obs_escalated[i]) if m_name == "Aegis-ABI" else 0,
                })

            # --- B. SBC + Recovery set (n_sbc = 200 datasets) ---
            if m_name == "BF-CouplingFlow":
                sbc_draws = np.asarray(
                    wf_cf.sample(conditions={"y": y_sbc_all.astype(np.float32)}, num_samples=n_sbc_draws)["theta"],
                    dtype=np.float64,
                )
                sbc_esc_rate = 0.0
            elif m_name == "BF-OT-CFM":
                sbc_draws = np.asarray(
                    wf_fm.sample(conditions={"y": y_sbc_all.astype(np.float32)}, num_samples=n_sbc_draws)["theta"],
                    dtype=np.float64,
                )
                sbc_esc_rate = 0.0
            else:
                res_sbc = aegis_layer2_infer_batch(
                    wf_cf=wf_cf,
                    task=task,
                    y_all=y_sbc_all,
                    n_proposal=n_proposal,
                    n_out=n_sbc_draws,
                    rng=rng,
                )
                sbc_draws = res_sbc["draws"]
                sbc_esc_rate = float(np.mean(res_sbc["escalated"]))

            # Posterior recovery metrics on n_sbc datasets
            post_means = np.mean(sbc_draws, axis=1)             # (n_sbc, d)
            post_vars = np.var(sbc_draws, axis=1, ddof=1)       # (n_sbc, d)
            post_sds = np.maximum(np.sqrt(post_vars), 1e-8)

            # NRMSE: RMSE(mu_hat_j, theta*_j) / SD(theta*_j), averaged over dimensions
            rmse_per_dim = np.sqrt(np.mean((post_means - theta_sbc) ** 2, axis=0))
            theta_sd = np.maximum(np.std(theta_sbc, axis=0, ddof=1), 1e-8)
            nrmse = float(np.mean(rmse_per_dim / theta_sd))

            # Posterior contraction: mean over trials and dims of 1 - Var(theta|y) / Var(theta)
            contraction = float(np.mean(1.0 - post_vars / task.prior_var[None, :]))
            # Posterior z-score: mean absolute z-score
            z_score_mean = float(np.mean(np.abs(post_means - theta_sbc) / post_sds))

            # Exact SBC Rank ECDF-diff (aegis_abi.diagnostics.global_sbc_audit + Sailynoja simultaneous band)
            sbc_audit = global_sbc_audit(theta_sbc, sbc_draws, alpha=0.05, seed=700 + t_idx)
            ranks_u = sbc_audit["ranks_u"]  # (n_sbc, d)

            # Evaluate each dimension against Sailynoja et al. (2022) simultaneous 95% band
            dim_in_band = 0
            for j in range(task.dim):
                ecdf_vals = np.mean(ranks_u[:, j : j + 1] <= z_grid[None, :], axis=0)
                ecdf_diff = ecdf_vals - z_grid
                in_band = bool(np.all((ecdf_diff >= band_lo) & (ecdf_diff <= band_hi)))
                if in_band:
                    dim_in_band += 1
                for k_g in range(z_grid.size):
                    ecdf_rows.append({
                        "task": task.name,
                        "method": m_name,
                        "dim_idx": j + 1,
                        "u": float(z_grid[k_g]),
                        "ecdf_diff": float(ecdf_diff[k_g]),
                        "band_lo": float(band_lo[k_g]),
                        "band_hi": float(band_hi[k_g]),
                    })

            sbc_pass_rate_dims = float(dim_in_band) / float(task.dim)

            finite_khats = [k for k in obs_khats if math.isfinite(k)]
            khat_mean = float(np.mean(finite_khats)) if finite_khats else np.nan
            ess_mean = float(np.mean(obs_ess_pcts)) if obs_ess_pcts else np.nan
            esc_rate_obs = float(np.mean(obs_escalated)) if obs_escalated else 0.0

            row = {
                "task": task.name,
                "dim": task.dim,
                "n_sim": n_sim,
                "method": m_name,
                "c2st_mean": float(np.mean(c2st_list)),
                "c2st_sd": float(np.std(c2st_list, ddof=1)),
                "mmd_mean": float(np.mean(mmd_list)),
                "mmd_sd": float(np.std(mmd_list, ddof=1)),
                "nrmse": nrmse,
                "contraction": contraction,
                "z_score_mean": z_score_mean,
                "sbc_max_ecdf_diff": float(sbc_audit["max_ecdf_diff"]),
                "sbc_band_95": float(sbc_audit["band_95"]),
                "sbc_pass_rate_dims": sbc_pass_rate_dims,
                "sbc_simultaneous_pass": int(sbc_audit["passes_sbc"]),
                "psis_khat_mean": khat_mean,
                "psis_ess_pct_mean": ess_mean,
                "escalation_rate_obs": esc_rate_obs,
                "escalation_rate_sbc": sbc_esc_rate,
                "train_sec": float(train_sec),
                "infer_ms_per_obs": float(infer_ms_per_obs),
            }
            summary_rows.append(row)
            task_json["methods"][m_name] = row

            if m_name == "Aegis-ABI":
                acc_c2st = [c2st_list[i] for i in range(n_obs) if not obs_escalated[i]]
                esc_c2st = [c2st_list[i] for i in range(n_obs) if obs_escalated[i]]
                acc_mmd = [mmd_list[i] for i in range(n_obs) if not obs_escalated[i]]
                esc_mmd = [mmd_list[i] for i in range(n_obs) if obs_escalated[i]]
                task_json["aegis_accepted_vs_escalated"] = {
                    "n_accepted_obs": len(acc_c2st),
                    "n_escalated_obs": len(esc_c2st),
                    "accepted_c2st_mean": float(np.mean(acc_c2st)) if acc_c2st else None,
                    "escalated_c2st_mean": float(np.mean(esc_c2st)) if esc_c2st else None,
                    "accepted_mmd_mean": float(np.mean(acc_mmd)) if acc_mmd else None,
                    "escalated_mmd_mean": float(np.mean(esc_mmd)) if esc_mmd else None,
                    "dims_in_sailynoja_band": int(dim_in_band),
                }

            print(
                f"  [{m_name:15s}] C2ST={row['c2st_mean']:.3f}±{row['c2st_sd']:.3f} | "
                f"MMD={row['mmd_mean']:.4f} | NRMSE={row['nrmse']:.3f} | "
                f"Contr={row['contraction']:.3f} | |z|={row['z_score_mean']:.3f} | "
                f"SBC_diff={row['sbc_max_ecdf_diff']:.3f} (band {row['sbc_band_95']:.3f}, "
                f"{dim_in_band}/{task.dim} dims in 95% band)"
                + (
                    f" | k_hat={khat_mean:.2f}, ESS={ess_mean:.1f}%, Esc={100*esc_rate_obs:.0f}%/{100*sbc_esc_rate:.0f}%"
                    if m_name == "Aegis-ABI"
                    else ""
                ),
                flush=True,
            )

        json_tasks[task.name] = task_json

    # Save CSVs & strict RFC-8259 JSON
    res_dir = PAPER_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                clean = {k: ("" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
                writer.writerow(clean)

    write_csv(res_dir / "sbibm_bayesflow_eval.csv", summary_rows)
    write_csv(res_dir / "sbibm_bayesflow_per_obs.csv", per_obs_rows)
    write_csv(res_dir / "sbibm_bayesflow_ecdf.csv", ecdf_rows)

    payload = {
        "metadata": {
            "bayesflow_version": str(bf.__version__),
            "blackjax_version": str(blackjax.__version__),
            "jax_version": str(jax.__version__),
            "keras_backend": os.environ.get("KERAS_BACKEND", "jax"),
            "n_sim": n_sim,
            "n_obs": n_obs,
            "n_sbc": n_sbc,
            "n_draws": n_draws,
            "mmd_draws": 500,
            "n_sbc_draws": n_sbc_draws,
            "n_proposal": n_proposal,
            "epochs": epochs,
            "batch_size": batch_size,
            "total_wall_sec": float(time.time() - t_global),
        },
        "tasks": json_tasks,
    }
    json_path = res_dir / "sbibm_bayesflow_eval.json"
    with json_path.open("w") as f:
        json.dump(sanitize_json(payload), f, indent=2, allow_nan=False)

    print(f"\n[run_sbibm_bayesflow_eval.py] Completed in {time.time() - t_global:.1f}s. Archived to {res_dir}/sbibm_bayesflow_eval.{{csv,json}}", flush=True)


if __name__ == "__main__":
    run_benchmark()
