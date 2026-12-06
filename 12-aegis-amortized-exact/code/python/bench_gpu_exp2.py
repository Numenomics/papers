#!/usr/bin/env python3
"""
Aegis-ABI Experiment 2: Program-Conditioned Zero-Shot Generalization (Held-Out p=7
& 4 Likelihood Families) + Tier-2 Speculative HMC Escalation on NVIDIA T4 GPU.
===================================================================================
Self-contained JAX / Optax / BlackJAX benchmark runnable via:
    colab run --gpu T4 --timeout 0 bench_gpu_exp2.py

Uses the exact shared `aegis_abi.diagnostics` module (imported directly when run
locally, or unpacked byte-for-byte on an isolated remote Colab VM).

Emits complete structured JSON between ===AEGIS_EXP2_JSON_START=== and ===AEGIS_EXP2_JSON_END===.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import time
import types
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _ensure_packages() -> None:
    missing = []
    for pkg in ("blackjax", "optax", "scipy"):
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[setup] Installing {', '.join(missing)}...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


_ensure_packages()

# Embedded verbatim fallback for isolated remote `colab run` execution
# (Verified byte-for-byte against aegis_abi/diagnostics.py in test_aegis_abi.py)
_EMBEDDED_AEGIS_ABI: Dict[str, str] = {"diagnostics.py": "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"}


def _import_aegis_diagnostics():
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    try:
        from aegis_abi import diagnostics as diag_mod
        return diag_mod
    except ImportError:
        if "diagnostics.py" not in _EMBEDDED_AEGIS_ABI:
            raise
        pkg = types.ModuleType("aegis_abi")
        pkg.__path__ = []
        sys.modules["aegis_abi"] = pkg
        diag_mod = types.ModuleType("aegis_abi.diagnostics")
        sys.modules["aegis_abi.diagnostics"] = diag_mod
        src = zlib.decompress(base64.b64decode(_EMBEDDED_AEGIS_ABI["diagnostics.py"])).decode("utf-8")
        exec(compile(src, "aegis_abi/diagnostics.py", "exec"), diag_mod.__dict__)
        return diag_mod


_diag = _import_aegis_diagnostics()
snis_polish = _diag.snis_polish
joint_local_certificate = _diag.joint_local_certificate
prepare_tier2_hmc_init = _diag.prepare_tier2_hmc_init
run_tier2_hmc_or_refuse = _diag.run_tier2_hmc_or_refuse

import blackjax
import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import optax
from jax import lax, random, value_and_grad, vmap
from scipy.optimize import minimize as sp_minimize
from scipy.special import gammaln as sp_gammaln
from scipy.special import logsumexp as sp_logsumexp

jax.config.update("jax_default_matmul_precision", "highest")
print(f"[env] JAX {jax.__version__} | BlackJAX {blackjax.__version__} | Devices: {jax.devices()}", flush=True)

P_MAX = 8
D_MAX = P_MAX + 1  # intercept + up to 8 covariates (p=7 strictly held out!)
N_MAX = 140
STUDENT_T_LIK_DF = 4.0
STUDENT_T_PRIOR_DF = 3.0
# Single consistent Poisson log-rate clipping shared across training, data generation, and inference
POISSON_ETA_MIN = -6.0
POISSON_ETA_MAX = 6.0
LAPLACE_SMOOTH_EPS = 1e-6


# =============================================================================
# 1. Multivariate Student-t Proposal Utilities
# =============================================================================


def mvt_logpdf(theta: jnp.ndarray, mean: jnp.ndarray, chol: jnp.ndarray, df: float) -> jnp.ndarray:
    d = mean.shape[0]
    diff = theta - mean
    sol = jax.scipy.linalg.solve_triangular(chol, diff.T, lower=True).T
    maha2 = jnp.sum(sol * sol, axis=-1)
    log_det = jnp.sum(jnp.log(jnp.diag(chol)))
    const = jsp.gammaln(0.5 * (df + d)) - jsp.gammaln(0.5 * df) - 0.5 * d * jnp.log(df * jnp.pi) - log_det
    return const - 0.5 * (df + d) * jnp.log1p(maha2 / df)


def mvt_sample(key: jax.Array, mean: jnp.ndarray, chol: jnp.ndarray, df: float, n: int) -> jnp.ndarray:
    d = mean.shape[0]
    k1, k2 = random.split(key)
    z = random.normal(k1, (n, d))
    u = 2.0 * random.gamma(k2, 0.5 * df, shape=(n, 1))
    return mean[None, :] + jnp.sqrt(df / u) * (z @ chol.T)


def mvt_logpdf_f64(theta: np.ndarray, mean: np.ndarray, chol: np.ndarray, df: float) -> np.ndarray:
    d = mean.shape[0]
    diff = theta - mean[None, :]
    sol = np.linalg.solve(chol, diff.T).T
    maha2 = np.sum(sol * sol, axis=-1)
    log_det = float(np.sum(np.log(np.diag(chol))))
    const = float(
        sp_gammaln(0.5 * (df + d))
        - sp_gammaln(0.5 * df)
        - 0.5 * d * math.log(df * math.pi)
        - log_det
    )
    return const - 0.5 * (df + d) * np.log1p(maha2 / df)


def mvt_sample_f64(rng: np.random.Generator, mean: np.ndarray, chol: np.ndarray, df: float, n: int) -> np.ndarray:
    d = mean.shape[0]
    z = rng.normal(size=(n, d))
    u = rng.chisquare(df, size=(n, 1))
    return mean[None, :] + np.sqrt(df / u) * (z @ chol.T)


# =============================================================================
# 2. Universal GLM Model Space (Consistent Likelihoods in Float32 JAX & Float64 NumPy)
# =============================================================================


def build_model_spec_vec(lik_id: int, prior_id: int, prior_mean: float, prior_scale: float, lik_scale: float, p: int, n: int) -> jnp.ndarray:
    lik_oh = jax.nn.one_hot(lik_id, 4)
    pri_oh = jax.nn.one_hot(prior_id, 3)
    cont = jnp.array([
        prior_mean,
        jnp.log(prior_scale),
        jnp.log(lik_scale),
        float(p) / float(P_MAX),
        jnp.log(float(n) / 50.0),
        float(lik_id == 3),
    ], dtype=jnp.float32)
    return jnp.concatenate([lik_oh, pri_oh, cont], axis=-1)  # dim = 13


def sample_glm_prior_np(
    rng: np.random.Generator, prior_id: int, prior_mean: float, prior_scale: float, n: int, d: int
) -> np.ndarray:
    """Draw fresh independent target-valid prior fallback starts (never reusing proposal clouds)."""
    if prior_id == 0:
        return rng.normal(prior_mean, prior_scale, size=(n, d))
    if prior_id == 1:
        return rng.laplace(prior_mean, prior_scale, size=(n, d))
    if prior_id == 2:
        return prior_mean + prior_scale * rng.standard_t(STUDENT_T_PRIOR_DF, size=(n, d))
    raise ValueError(prior_id)


def glm_log_prob_active(
    theta: jnp.ndarray, X: jnp.ndarray, y: jnp.ndarray,
    lik_id: int, prior_id: int, prior_mean: float, prior_scale: float, lik_scale: float,
) -> jnp.ndarray:
    eta = jnp.einsum("...d,nd->...n", theta, X)
    if lik_id == 0:  # Gaussian
        ll = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(lik_scale) - 0.5 * ((y - eta) / lik_scale) ** 2, axis=-1)
    elif lik_id == 1:  # Student-t (nu=4)
        nu = STUDENT_T_LIK_DF
        z = (y - eta) / lik_scale
        c = jsp.gammaln(0.5 * (nu + 1.0)) - jsp.gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(lik_scale)
        ll = jnp.sum(c - 0.5 * (nu + 1.0) * jnp.log1p((z * z) / nu), axis=-1)
    elif lik_id == 2:  # Logistic
        ll = jnp.sum(y * eta - jnp.logaddexp(0.0, eta), axis=-1)
    elif lik_id == 3:  # Poisson (exact clipped-link likelihood matching simulator & data gen)
        eta_c = jnp.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX)
        ll = jnp.sum(y * eta_c - jnp.exp(eta_c) - jsp.gammaln(y + 1.0), axis=-1)
    else:
        raise ValueError(lik_id)

    if prior_id == 0:  # Normal
        lp = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(prior_scale) - 0.5 * ((theta - prior_mean) / prior_scale) ** 2, axis=-1)
    elif prior_id == 1:  # Laplace
        lp = jnp.sum(-math.log(2.0 * prior_scale) - jnp.abs(theta - prior_mean) / prior_scale, axis=-1)
    elif prior_id == 2:  # Student-t (nu=3)
        nu_p = STUDENT_T_PRIOR_DF
        zp = (theta - prior_mean) / prior_scale
        cp = jsp.gammaln(0.5 * (nu_p + 1.0)) - jsp.gammaln(0.5 * nu_p) - 0.5 * math.log(nu_p * math.pi) - math.log(prior_scale)
        lp = jnp.sum(cp - 0.5 * (nu_p + 1.0) * jnp.log1p((zp * zp) / nu_p), axis=-1)
    else:
        raise ValueError(prior_id)
    return ll + lp


def glm_log_prob_f64(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray,
    lik_id: int, prior_id: int, prior_mean: float, prior_scale: float, lik_scale: float,
) -> np.ndarray:
    """Exact float64 log joint density for reference IS, analytic checks, and float64 Laplace."""
    th = np.asarray(theta, dtype=np.float64)
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    eta = th @ Xf.T
    if lik_id == 0:
        ll = np.sum(-0.5 * math.log(2.0 * math.pi) - math.log(lik_scale) - 0.5 * ((yf - eta) / lik_scale) ** 2, axis=-1)
    elif lik_id == 1:
        nu = STUDENT_T_LIK_DF
        z = (yf - eta) / lik_scale
        c = float(sp_gammaln(0.5 * (nu + 1.0)) - sp_gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(lik_scale))
        ll = np.sum(c - 0.5 * (nu + 1.0) * np.log1p((z * z) / nu), axis=-1)
    elif lik_id == 2:
        ll = np.sum(yf * eta - np.logaddexp(0.0, eta), axis=-1)
    elif lik_id == 3:
        eta_c = np.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX)
        ll = np.sum(yf * eta_c - np.exp(eta_c) - sp_gammaln(yf + 1.0), axis=-1)
    else:
        raise ValueError(lik_id)

    if prior_id == 0:
        lp = np.sum(-0.5 * math.log(2.0 * math.pi) - math.log(prior_scale) - 0.5 * ((th - prior_mean) / prior_scale) ** 2, axis=-1)
    elif prior_id == 1:
        lp = np.sum(-math.log(2.0 * prior_scale) - np.abs(th - prior_mean) / prior_scale, axis=-1)
    elif prior_id == 2:
        nu_p = STUDENT_T_PRIOR_DF
        zp = (th - prior_mean) / prior_scale
        cp = float(sp_gammaln(0.5 * (nu_p + 1.0)) - sp_gammaln(0.5 * nu_p) - 0.5 * math.log(nu_p * math.pi) - math.log(prior_scale))
        lp = np.sum(cp - 0.5 * (nu_p + 1.0) * np.log1p((zp * zp) / nu_p), axis=-1)
    else:
        raise ValueError(prior_id)
    return ll + lp


def glm_neg_log_prob_grad_hess_f64(
    th: np.ndarray, X: np.ndarray, y: np.ndarray,
    lik_id: int, prior_id: int, prior_mean: float, prior_scale: float, lik_scale: float,
    smooth_laplace_eps: float = LAPLACE_SMOOTH_EPS,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact float64 negative log joint, analytic gradient, and analytic Hessian for BFGS & Laplace."""
    th = np.asarray(th, dtype=np.float64)
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    d = th.shape[0]
    eta = Xf @ th

    # Likelihood value, d(-ll)/d(eta), d^2(-ll)/d(eta)^2
    if lik_id == 0:
        r = (eta - yf) / (lik_scale * lik_scale)
        nll = float(np.sum(0.5 * math.log(2.0 * math.pi) + math.log(lik_scale) + 0.5 * ((yf - eta) / lik_scale) ** 2))
        g_eta = r
        h_eta = np.full_like(eta, 1.0 / (lik_scale * lik_scale))
    elif lik_id == 1:
        nu = STUDENT_T_LIK_DF
        z = (eta - yf) / lik_scale
        denom = nu + z * z
        c = float(sp_gammaln(0.5 * (nu + 1.0)) - sp_gammaln(0.5 * nu) - 0.5 * math.log(nu * math.pi) - math.log(lik_scale))
        nll = float(np.sum(-c + 0.5 * (nu + 1.0) * np.log1p((z * z) / nu)))
        g_eta = (nu + 1.0) * z / (lik_scale * denom)
        h_eta = (nu + 1.0) * (nu - z * z) / ((lik_scale * lik_scale) * (denom * denom))
    elif lik_id == 2:
        p_sig = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        nll = float(np.sum(np.logaddexp(0.0, eta) - yf * eta))
        g_eta = p_sig - yf
        h_eta = p_sig * (1.0 - p_sig)
    elif lik_id == 3:
        eta_c = np.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX)
        in_box = ((eta > POISSON_ETA_MIN) & (eta < POISSON_ETA_MAX)).astype(np.float64)
        lam = np.exp(eta_c)
        nll = float(np.sum(lam - yf * eta_c + sp_gammaln(yf + 1.0)))
        g_eta = (lam - yf) * in_box
        h_eta = lam * in_box
    else:
        raise ValueError(lik_id)

    grad = Xf.T @ g_eta
    hess = Xf.T @ (h_eta[:, None] * Xf)

    # Prior value, gradient, Hessian
    diff = th - prior_mean
    if prior_id == 0:
        inv_v = 1.0 / (prior_scale * prior_scale)
        nlp = float(np.sum(0.5 * math.log(2.0 * math.pi) + math.log(prior_scale) + 0.5 * (diff * diff) * inv_v))
        grad = grad + diff * inv_v
        hess = hess + inv_v * np.eye(d)
    elif prior_id == 1:
        # Smooth Huber-like approximation sqrt(diff^2 + eps^2) for nonsmooth Laplace prior
        rad = np.sqrt(diff * diff + smooth_laplace_eps * smooth_laplace_eps)
        nlp = float(np.sum(math.log(2.0 * prior_scale) + rad / prior_scale))
        grad = grad + (diff / rad) / prior_scale
        hess = hess + np.diag((smooth_laplace_eps * smooth_laplace_eps) / (prior_scale * rad * rad * rad))
    elif prior_id == 2:
        nu_p = STUDENT_T_PRIOR_DF
        zp = diff / prior_scale
        denom_p = nu_p + zp * zp
        cp = float(sp_gammaln(0.5 * (nu_p + 1.0)) - sp_gammaln(0.5 * nu_p) - 0.5 * math.log(nu_p * math.pi) - math.log(prior_scale))
        nlp = float(np.sum(-cp + 0.5 * (nu_p + 1.0) * np.log1p((zp * zp) / nu_p)))
        grad = grad + (nu_p + 1.0) * zp / (prior_scale * denom_p)
        hess = hess + np.diag((nu_p + 1.0) * (nu_p - zp * zp) / ((prior_scale * prior_scale) * (denom_p * denom_p)))
    else:
        raise ValueError(prior_id)

    return nll + nlp, grad, hess


def exact_gaussian_normal_conjugate(
    X: np.ndarray, y: np.ndarray, prior_mean: float, prior_scale: float, lik_scale: float
) -> Dict[str, Any]:
    """Closed-form float64 exact posterior mean, SD, and log marginal likelihood for Gaussian-Normal GLM."""
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.float64)
    n, d = Xf.shape
    s2 = lik_scale * lik_scale
    t2 = prior_scale * prior_scale
    mu0 = np.full(d, prior_mean, dtype=np.float64)
    prec_n = (Xf.T @ Xf) / s2 + np.eye(d) / t2
    cov_n = np.linalg.inv(prec_n)
    mean_n = cov_n @ ((Xf.T @ yf) / s2 + mu0 / t2)
    # Exact marginal y ~ N(X mu0, s2 I + t2 X X^T)
    cov_y = s2 * np.eye(n) + t2 * (Xf @ Xf.T)
    sign, logdet_y = np.linalg.slogdet(cov_y)
    r = yf - Xf @ mu0
    quad = float(r @ np.linalg.solve(cov_y, r))
    log_z = -0.5 * (n * math.log(2.0 * math.pi) + float(logdet_y) + quad)
    return {"mean": mean_n, "sd": np.sqrt(np.diag(cov_n)), "cov": cov_n, "log_z": float(log_z)}


def make_glm_batch_sampler(allowed_ps: Tuple[int, ...] = (2, 3, 4, 5, 6, 8)):
    allowed_arr = jnp.asarray(allowed_ps, dtype=jnp.int32)

    def sample_one(key: jax.Array):
        k_lik, k_pri, k_mu, k_tau, k_sig, k_p, k_n, k_x, k_th1, k_th2, k_y1, k_y2 = random.split(key, 12)
        lik_id = random.randint(k_lik, (), 0, 4)
        prior_id = random.randint(k_pri, (), 0, 3)
        prior_mean = random.uniform(k_mu, (), minval=-0.75, maxval=0.75)
        # Consistent unclipped prior draw: Poisson uses natural prior_scale in [0.25, 0.9]
        tau_gen = jnp.exp(random.uniform(k_tau, (), minval=math.log(0.25), maxval=math.log(2.5)))
        tau_poi = jnp.exp(random.uniform(k_tau, (), minval=math.log(0.25), maxval=math.log(0.9)))
        prior_scale = jnp.where(lik_id == 3, tau_poi, tau_gen)
        lik_scale = jnp.where(lik_id <= 1, jnp.exp(random.uniform(k_sig, (), minval=math.log(0.5), maxval=math.log(2.0))), 1.0)

        p = allowed_arr[random.randint(k_p, (), 0, allowed_arr.shape[0])]
        d = p + 1
        n = random.randint(k_n, (), 30, N_MAX + 1)

        obs_mask = (jnp.arange(N_MAX) < n).astype(jnp.float32)
        param_mask = (jnp.arange(D_MAX) < d).astype(jnp.float32)

        raw_x = random.normal(k_x, (N_MAX, D_MAX)) / jnp.sqrt(p.astype(jnp.float32))
        X = raw_x.at[:, 0].set(1.0) * obs_mask[:, None] * param_mask[None, :]

        # True unclipped draws from selected prior family (no artificial coefficient clipping!)
        z_n = random.normal(k_th1, (D_MAX,))
        z_lap = random.laplace(k_th1, (D_MAX,))
        u_t = 2.0 * random.gamma(k_th2, 0.5 * STUDENT_T_PRIOR_DF, shape=(D_MAX,))
        z_t = z_n * jnp.sqrt(STUDENT_T_PRIOR_DF / u_t)
        z_pri = jnp.where(prior_id == 0, z_n, jnp.where(prior_id == 1, z_lap, z_t))
        theta = (prior_mean + prior_scale * z_pri) * param_mask

        eta = X @ theta
        y_gauss = eta + lik_scale * random.normal(k_y1, (N_MAX,))
        u_tl = 2.0 * random.gamma(k_y2, 0.5 * STUDENT_T_LIK_DF, shape=(N_MAX,))
        y_st = eta + lik_scale * random.normal(k_y1, (N_MAX,)) * jnp.sqrt(STUDENT_T_LIK_DF / u_tl)
        y_log = random.bernoulli(k_y1, jax.nn.sigmoid(eta)).astype(jnp.float32)
        y_pois = random.poisson(k_y1, jnp.exp(jnp.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX))).astype(jnp.float32)

        y = jnp.where(lik_id == 0, y_gauss, jnp.where(lik_id == 1, y_st, jnp.where(lik_id == 2, y_log, y_pois)))
        y = y * obs_mask

        lik_oh = jax.nn.one_hot(lik_id, 4)
        pri_oh = jax.nn.one_hot(prior_id, 3)
        cont = jnp.array([
            prior_mean, jnp.log(prior_scale), jnp.log(lik_scale),
            p.astype(jnp.float32) / float(P_MAX), jnp.log(n.astype(jnp.float32) / 50.0),
            (lik_id == 3).astype(jnp.float32),
        ])
        spec = jnp.concatenate([lik_oh, pri_oh, cont], axis=-1)
        return X, y, obs_mask, param_mask, spec, theta

    return jax.jit(lambda key: vmap(sample_one)(random.split(key, 64)))


# =============================================================================
# 3. Permutation-Equivariant Bipartite Set-Transformer PC-PFN (Pure JAX)
# =============================================================================


def init_lin(key, din, dout, scale=1.0):
    w = random.normal(key, (din, dout)) * (scale / math.sqrt(din))
    b = jnp.zeros((dout,))
    return (w, b)


def apply_lin(wb, x):
    return x @ wb[0] + wb[1]


def init_pcpfn(key: jax.Array, hid: int = 96, rank: int = 8) -> Dict[str, Any]:
    keys = random.split(key, 40)
    k_i = iter(keys)
    blocks = []
    for _ in range(3):
        blocks.append({
            "cell_in": init_lin(next(k_i), hid * 3 + 2, hid),
            "film": init_lin(next(k_i), 13, 2 * hid, scale=0.3),
            "row_proj": init_lin(next(k_i), hid, hid),
            "col_proj": init_lin(next(k_i), hid * 2, hid),
            "att_q": init_lin(next(k_i), hid, hid),
            "att_k": init_lin(next(k_i), hid, hid),
            "att_v": init_lin(next(k_i), hid, hid),
            "att_o": init_lin(next(k_i), hid, hid),
            "ff1": init_lin(next(k_i), hid, hid * 2),
            "ff2": init_lin(next(k_i), hid * 2, hid),
        })
    return {
        "cell_emb": init_lin(next(k_i), 5, hid),
        "spec_emb": init_lin(next(k_i), 13, hid),
        "blocks": blocks,
        "head_mu": init_lin(next(k_i), hid + 13, 1, scale=0.3),
        "head_ls": init_lin(next(k_i), hid + 13, 1, scale=0.2),
        "head_v": init_lin(next(k_i), hid + 13, rank, scale=0.15),
    }


def apply_pcpfn(params: Dict[str, Any], X: jnp.ndarray, y: jnp.ndarray, obs_mask: jnp.ndarray, param_mask: jnp.ndarray, spec: jnp.ndarray):
    hid = params["cell_emb"][0].shape[1]
    n_cnt = jnp.maximum(jnp.sum(obs_mask), 1.0)
    d_cnt = jnp.maximum(jnp.sum(param_mask), 1.0)
    y_norm = jnp.arcsinh(y)
    # Intercept token (index 0) is distinguished; covariate tokens 1..p are strictly permutation-equivariant
    is_int = (jnp.arange(D_MAX) == 0).astype(jnp.float32)

    feats = jnp.stack([
        X,
        jnp.broadcast_to(y_norm[:, None], (N_MAX, D_MAX)),
        X * y_norm[:, None],
        X * X,
        jnp.broadcast_to(is_int[None, :], (N_MAX, D_MAX)),
    ], axis=-1)
    h_cell = jax.nn.silu(apply_lin(params["cell_emb"], feats))
    h_param = jnp.broadcast_to(jax.nn.silu(apply_lin(params["spec_emb"], spec))[None, :], (D_MAX, hid))
    mask_2d = obs_mask[:, None, None] * param_mask[None, :, None]

    for blk in params["blocks"]:
        row_sum = jnp.sum(h_cell * mask_2d, axis=1) / d_cnt
        row_f = jax.nn.silu(apply_lin(blk["row_proj"], row_sum))
        c_in = jnp.concatenate([
            h_cell,
            jnp.broadcast_to(row_f[:, None, :], h_cell.shape),
            jnp.broadcast_to(h_param[None, :, :], h_cell.shape),
            jnp.broadcast_to(y_norm[:, None, None], (N_MAX, D_MAX, 1)),
            X[:, :, None],
        ], axis=-1)
        h_cell = h_cell + 0.5 * jax.nn.silu(apply_lin(blk["cell_in"], c_in)) * mask_2d

        gs = apply_lin(blk["film"], spec)
        gamma, beta = jnp.split(gs, 2, axis=-1)
        h_cell = (h_cell * (1.0 + 0.2 * jnp.tanh(gamma)) + 0.2 * beta) * mask_2d

        col_mean = jnp.sum(h_cell * mask_2d, axis=0) / n_cnt
        col_var = jnp.sum(((h_cell - col_mean[None, :, :]) ** 2) * mask_2d, axis=0) / n_cnt
        col_std = jnp.sqrt(col_var + 1e-5)
        h_param = h_param + jax.nn.silu(apply_lin(blk["col_proj"], jnp.concatenate([col_mean, col_std], axis=-1)))

        q = apply_lin(blk["att_q"], h_param)
        k = apply_lin(blk["att_k"], h_param)
        v = apply_lin(blk["att_v"], h_param)
        logits = (q @ k.T) / math.sqrt(hid)
        logits = jnp.where(param_mask[None, :] > 0.5, logits, -1e9)
        attn = jax.nn.softmax(logits, axis=-1)
        h_param = h_param + apply_lin(blk["att_o"], attn @ v)
        h_param = h_param + apply_lin(blk["ff2"], jax.nn.silu(apply_lin(blk["ff1"], h_param)))
        h_param = h_param * param_mask[:, None]

    hp_in = jnp.concatenate([h_param, jnp.broadcast_to(spec[None, :], (D_MAX, 13))], axis=-1)
    mu = apply_lin(params["head_mu"], hp_in)[:, 0] * param_mask
    log_s = jnp.clip(apply_lin(params["head_ls"], hp_in)[:, 0], -3.5, 1.5)
    s_diag = jnp.exp(log_s) * param_mask + (1.0 - param_mask)
    V = apply_lin(params["head_v"], hp_in) * param_mask[:, None]
    # Note: cov is the Student-t scale matrix Sigma (posterior covariance is df/(df-2) * Sigma)
    cov = jnp.diag(s_diag**2) + V @ V.T + 1e-4 * jnp.eye(D_MAX)
    return mu, cov


def pcpfn_nll_one(params, X, y, obs_mask, param_mask, spec, theta, df: float = 8.0) -> jnp.ndarray:
    mu, cov = apply_pcpfn(params, X, y, obs_mask, param_mask, spec)
    pm = param_mask
    cov_m = cov * (pm[:, None] * pm[None, :]) + jnp.diag(1.0 - pm)
    chol = jnp.linalg.cholesky(cov_m + 1e-5 * jnp.eye(D_MAX))
    diff = (theta - mu) * pm
    sol = jax.scipy.linalg.solve_triangular(chol, diff, lower=True)
    maha2 = jnp.sum(sol * sol)
    d_act = jnp.sum(pm)
    log_det = jnp.sum(jnp.log(jnp.diag(chol)) * pm)
    const = jsp.gammaln(0.5 * (df + d_act)) - jsp.gammaln(0.5 * df) - 0.5 * d_act * jnp.log(df * jnp.pi) - log_det
    nll = -(const - 0.5 * (df + d_act) * jnp.log1p(maha2 / df))
    return nll / jnp.maximum(d_act, 1.0)


# =============================================================================
# 4. Baselines: Warm/Cold BlackJAX NUTS, Converged Float64 Laplace, Custom OT-CFM
# =============================================================================


def make_nuts_glm_runner(lik_id: int, prior_id: int, p_mu: float, p_sd: float, l_sd: float, n_chains: int = 4, n_warm: int = 500, n_samp: int = 800):
    @jax.jit
    def _run(X_a, y_a, k):
        d = X_a.shape[1]
        lp_fn = lambda th: glm_log_prob_active(th, X_a, y_a, lik_id, prior_id, p_mu, p_sd, l_sd)
        k_i, k_w, k_s = random.split(k, 3)
        pos0 = random.normal(k_i, (n_chains, d)) * 0.3

        def one_ch(kw, ks, p0):
            wa = blackjax.window_adaptation(blackjax.nuts, lp_fn)
            (st, prm), _ = wa.run(kw, p0, num_steps=n_warm)
            ker = blackjax.nuts(lp_fn, **prm).step
            _, sm = lax.scan(lambda s, kk: (ker(kk, s)[0], ker(kk, s)[0].position), st, random.split(ks, n_samp))
            return sm

        return vmap(one_ch)(random.split(k_w, n_chains), random.split(k_s, n_chains), pos0).reshape(-1, d)

    return _run


def run_laplace_glm_f64(
    X: np.ndarray, y: np.ndarray, lik_id: int, prior_id: int, p_mu: float, p_sd: float, l_sd: float
) -> Dict[str, Any]:
    """Converged float64 BFGS Laplace approximation with analytic score & Hessian verification."""
    t0 = time.perf_counter()
    d = X.shape[1]

    def obj_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
        val, gr, _ = glm_neg_log_prob_grad_hess_f64(th, X, y, lik_id, prior_id, p_mu, p_sd, l_sd)
        return val, gr

    res = sp_minimize(
        obj_and_grad,
        np.full(d, p_mu, dtype=np.float64),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-10, "maxiter": 500},
    )
    map_est = np.asarray(res.x, dtype=np.float64)
    _, grad_at_mode, H_np = glm_neg_log_prob_grad_hess_f64(map_est, X, y, lik_id, prior_id, p_mu, p_sd, l_sd)
    max_abs_grad = float(np.max(np.abs(grad_at_mode)))

    # Fallback polish with Newton-CG / L-BFGS-B if BFGS didn't hit 1e-8
    if max_abs_grad > 1e-8:
        res2 = sp_minimize(
            obj_and_grad,
            map_est,
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-15, "gtol": 1e-11, "maxiter": 1000},
        )
        map_est = np.asarray(res2.x, dtype=np.float64)
        _, grad_at_mode, H_np = glm_neg_log_prob_grad_hess_f64(map_est, X, y, lik_id, prior_id, p_mu, p_sd, l_sd)
        max_abs_grad = float(np.max(np.abs(grad_at_mode)))

    H_np = 0.5 * (H_np + H_np.T)
    eigvals = np.linalg.eigvalsh(H_np)
    hess_reg = False
    if float(np.min(eigvals)) <= 1e-8:
        H_np = H_np + (abs(float(np.min(eigvals))) + 1e-4) * np.eye(d)
        hess_reg = True
    cov_np = np.linalg.inv(H_np)
    _, logdet_H = np.linalg.slogdet(H_np)
    # Evaluate exact unsmoothed log joint at the mode for log Z
    lp_mode = float(glm_log_prob_f64(map_est[None, :], X, y, lik_id, prior_id, p_mu, p_sd, l_sd)[0])
    log_z = lp_mode + 0.5 * d * math.log(2.0 * math.pi) - 0.5 * float(logdet_H)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "mean": map_est,
        "sd": np.sqrt(np.maximum(np.diag(cov_np), 1e-12)),
        "cov": cov_np,
        "log_z": float(log_z),
        "max_abs_grad": max_abs_grad,
        "converged": bool(max_abs_grad < 1e-7),
        "hess_regularized": hess_reg,
        "nonsmooth_prior": bool(prior_id == 1),
        "ms": ms,
    }


def run_custom_cfm_retrain_glm(
    X_act: jnp.ndarray, y_act: jnp.ndarray, lik_id: int, prior_id: int, p_mu: float, p_sd: float, l_sd: float, key: jax.Array
) -> Dict[str, Any]:
    """Per-model custom JAX OT-CFM baseline (following the BayesFlow 2.x architecture) retrained from scratch."""
    t0 = time.perf_counter()
    n, d = X_act.shape

    def init_mlp(k, dims):
        ps = []
        for kk, (a, b) in zip(random.split(k, len(dims) - 1), zip(dims[:-1], dims[1:])):
            ps.append((random.normal(kk, (a, b)) * (1.0 / math.sqrt(a)), jnp.zeros((b,))))
        return ps

    def apply_mlp(ps, x):
        h = x
        for w, b in ps[:-1]:
            h = jax.nn.silu(h @ w + b)
        return h @ ps[-1][0] + ps[-1][1]

    def summ(y_b):
        yn = jnp.arcsinh(y_b)
        proj = (yn @ X_act) / math.sqrt(n)
        return jnp.concatenate([proj, jnp.mean(yn, axis=-1, keepdims=True), jnp.std(yn, axis=-1, keepdims=True)], axis=-1)

    cfm = init_mlp(key, [d + (d + 2) + 16, 128, 128, d])
    opt = optax.chain(
        optax.clip_by_global_norm(5.0),
        optax.adamw(optax.cosine_decay_schedule(3e-3, 1200, alpha=0.05), weight_decay=1e-4),
    )
    ost = opt.init(cfm)
    freqs = jnp.exp(jnp.linspace(0.0, math.log(100.0), 8))

    def vel(p, x, t, s):
        te = jnp.concatenate([jnp.sin(t[..., None] * freqs), jnp.cos(t[..., None] * freqs)], axis=-1)
        return apply_mlp(p, jnp.concatenate([x, s, te], axis=-1))

    @jax.jit
    def step(p, st, k):
        k1, k2, k3, k4, k5 = random.split(k, 5)
        if prior_id == 0:
            th1 = p_mu + p_sd * random.normal(k1, (128, d))
        elif prior_id == 1:
            th1 = p_mu + p_sd * random.laplace(k1, (128, d))
        else:
            u = 2.0 * random.gamma(k5, 0.5 * STUDENT_T_PRIOR_DF, shape=(128, d))
            th1 = p_mu + p_sd * random.normal(k1, (128, d)) * jnp.sqrt(STUDENT_T_PRIOR_DF / u)
        eta = th1 @ X_act.T
        if lik_id == 0:
            yb = eta + l_sd * random.normal(k2, (128, n))
        elif lik_id == 1:
            ul = 2.0 * random.gamma(k5, 0.5 * STUDENT_T_LIK_DF, shape=(128, n))
            yb = eta + l_sd * random.normal(k2, (128, n)) * jnp.sqrt(STUDENT_T_LIK_DF / ul)
        elif lik_id == 2:
            yb = random.bernoulli(k2, jax.nn.sigmoid(eta)).astype(jnp.float32)
        else:
            yb = random.poisson(k2, jnp.exp(jnp.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX))).astype(jnp.float32)
        sb = summ(yb)
        th0 = random.normal(k3, th1.shape)
        t = random.uniform(k4, (128,))
        xt = (1.0 - t[:, None]) * th0 + t[:, None] * th1
        loss, grads = value_and_grad(lambda pp: jnp.mean((vel(pp, xt, t, sb) - (th1 - th0)) ** 2))(p)
        upd, st = opt.update(grads, st, p)
        return optax.apply_updates(p, upd), st, loss

    k_tr = random.split(key)[1]
    for _ in range(1200):
        k_tr, ks = random.split(k_tr)
        cfm, ost, lv = step(cfm, ost, ks)
    jax.block_until_ready(lv)

    s_obs = summ(y_act[None, :])[0]
    x = random.normal(k_tr, (2000, d))
    sb_obs = jnp.broadcast_to(s_obs[None, :], (2000, s_obs.shape[0]))
    dt = 1.0 / 16.0
    for i in range(16):
        v0 = vel(cfm, x, jnp.full((2000,), i * dt), sb_obs)
        v1 = vel(cfm, x + dt * v0, jnp.full((2000,), (i + 1) * dt), sb_obs)
        x = x + 0.5 * dt * (v0 + v1)
    draws = np.asarray(x.block_until_ready(), dtype=np.float64)
    ms = (time.perf_counter() - t0) * 1000.0
    return {"mean": np.mean(draws, axis=0), "sd": np.std(draws, axis=0), "ms": ms}


def compute_ref_logz_f64(
    X: np.ndarray, y: np.ndarray, lik_id: int, prior_id: int, p_mu: float, p_sd: float, l_sd: float,
    center: np.ndarray, cov: np.ndarray, seed: int, n_draws: int = 100000,
) -> Tuple[float, float]:
    """High-precision float64 Student-t8 importance reference for log Z with exact MCSE."""
    d = center.shape[0]
    cov_s = 1.25 * (0.5 * (cov + cov.T)) + 1e-6 * np.eye(d)
    chol = np.linalg.cholesky(cov_s)
    rng = np.random.default_rng(seed)
    draws = mvt_sample_f64(rng, center, chol, 8.0, n_draws)
    lw = glm_log_prob_f64(draws, X, y, lik_id, prior_id, p_mu, p_sd, l_sd) - mvt_logpdf_f64(draws, center, chol, 8.0)
    lw_max = float(np.max(lw))
    w_rel = np.exp(lw - lw_max)
    z_mean = float(np.mean(w_rel))
    z_se = float(np.std(w_rel, ddof=1) / math.sqrt(n_draws))
    log_z = lw_max + math.log(z_mean)
    log_z_mcse = z_se / max(z_mean, 1e-300)
    return float(log_z), float(log_z_mcse)


# =============================================================================
# 5. Main Experiment 2 Runner
# =============================================================================


def main() -> None:
    t_all = time.perf_counter()
    print("\n=== Experiment 2: Pretraining PC-PFN on T4 GPU (p=7 STRICTLY HELD OUT) ===", flush=True)
    batch_sampler = make_glm_batch_sampler(allowed_ps=(2, 3, 4, 5, 6, 8))
    pcpfn = init_pcpfn(random.PRNGKey(2026), hid=96, rank=8)
    n_steps = 5000
    opt = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adamw(optax.cosine_decay_schedule(2.0e-3, n_steps, alpha=0.05), weight_decay=1e-4),
    )
    ost = opt.init(pcpfn)

    @jax.jit
    def train_step(p, st, key):
        X, y, om, pm, sp, th = batch_sampler(key)
        loss, grads = value_and_grad(
            lambda pp: jnp.mean(vmap(pcpfn_nll_one, in_axes=(None, 0, 0, 0, 0, 0, 0))(pp, X, y, om, pm, sp, th))
        )(p)
        upd, st = opt.update(grads, st, p)
        return optax.apply_updates(p, upd), st, loss

    t_tr0 = time.perf_counter()
    k_tr = random.PRNGKey(7777)
    loss_hist = []
    for step_i in range(n_steps):
        k_tr, ks = random.split(k_tr)
        pcpfn, ost, lv = train_step(pcpfn, ost, ks)
        if step_i in (0, 999, 2499, 3999, n_steps - 1):
            loss_hist.append({"step": step_i + 1, "nll_per_dim": float(lv)})
            print(f"  [PC-PFN] step {step_i+1}/{n_steps}: nll/dim = {float(lv):.4f}", flush=True)
    jax.block_until_ready(lv)
    pretrain_s = time.perf_counter() - t_tr0
    print(f"  [PC-PFN] Pretrained on {n_steps * 64:,} synthetic GLMs in {pretrain_s:.1f}s on T4 GPU!", flush=True)

    @jax.jit
    def pcpfn_forward(X, y, om, pm, sp):
        return apply_pcpfn(pcpfn, X, y, om, pm, sp)

    # Warm up forward pass
    _ = pcpfn_forward(
        jnp.zeros((N_MAX, D_MAX)), jnp.zeros((N_MAX,)), jnp.ones((N_MAX,)), jnp.ones((D_MAX,)), jnp.zeros((13,))
    )[0].block_until_ready()

    rng = np.random.default_rng(202602)

    def make_dataset(p: int, n: int, lik_id: int, true_theta: np.ndarray, lik_scale: float = 1.0, add_outliers: bool = False):
        X = np.hstack([np.ones((n, 1)), rng.normal(0.0, 1.0 / math.sqrt(p), size=(n, p))]).astype(np.float32)
        eta = X @ true_theta.astype(np.float32)
        if lik_id == 0:
            y = eta + lik_scale * rng.normal(size=n)
        elif lik_id == 1:
            y = eta + lik_scale * rng.standard_t(STUDENT_T_LIK_DF, size=n)
            if add_outliers:
                y[:4] += np.array([6.5, -6.5, 7.0, -6.0]) * lik_scale
        elif lik_id == 2:
            probs = 1.0 / (1.0 + np.exp(-eta))
            y = rng.binomial(1, probs).astype(np.float32)
        elif lik_id == 3:
            y = rng.poisson(np.exp(np.clip(eta, POISSON_ETA_MIN, POISSON_ETA_MAX))).astype(np.float32)
        else:
            raise ValueError(lik_id)
        return X, y.astype(np.float32)

    N_REPEATS = 5  # 5 independent test datasets per edit (30 datasets total, zero cross-edit data reuse!)
    edit_specs = [
        {"id": "edit_a_prior_scale", "label": "Prior scale shift (tau=2.5, Gauss, p=4)",
         "p": 4, "n": 80, "lik_id": 0, "prior_id": 0, "p_mu": 0.0, "p_sd": 2.5, "l_sd": 0.9,
         "true_theta": np.array([0.3, 0.9, -0.7, 0.5, -0.4]), "add_outliers": False},
        {"id": "edit_b_prior_studentt", "label": "Prior family swap (Student-t3, Gauss, p=4)",
         "p": 4, "n": 80, "lik_id": 0, "prior_id": 2, "p_mu": 0.0, "p_sd": 1.0, "l_sd": 0.9,
         "true_theta": np.array([-0.2, 0.85, -0.65, 0.55, -0.45]), "add_outliers": False},
        {"id": "edit_c_lik_studentt", "label": "Lik swap (Student-t4 + outliers, p=4)",
         "p": 4, "n": 80, "lik_id": 1, "prior_id": 0, "p_mu": 0.0, "p_sd": 1.2, "l_sd": 0.8,
         "true_theta": np.array([0.2, 0.8, -0.6, 0.5, -0.5]), "add_outliers": True},
        {"id": "edit_d_lik_logistic", "label": "Lik swap (Logistic, Laplace prior, p=4)",
         "p": 4, "n": 90, "lik_id": 2, "prior_id": 1, "p_mu": 0.0, "p_sd": 1.0, "l_sd": 1.0,
         "true_theta": np.array([0.2, 1.1, -0.9, 0.7, -0.6]), "add_outliers": False},
        {"id": "edit_e_lik_poisson", "label": "Lik swap (Poisson count, p=4)",
         "p": 4, "n": 80, "lik_id": 3, "prior_id": 0, "p_mu": 0.0, "p_sd": 0.8, "l_sd": 1.0,
         "true_theta": np.array([0.4, 0.6, -0.5, 0.4, -0.3]), "add_outliers": False},
        {"id": "edit_f_heldout_p7", "label": "Unseen dim p=7 (held out!, Logistic)",
         "p": 7, "n": 110, "lik_id": 2, "prior_id": 0, "p_mu": 0.0, "p_sd": 1.2, "l_sd": 1.0,
         "true_theta": np.array([0.2, 0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.6]), "add_outliers": False},
    ]

    edit_rows = []
    all_repeat_records = []

    for idx, ed in enumerate(edit_specs):
        p_dim, n_obs = ed["p"], ed["n"]
        d = p_dim + 1
        nuts_runner = make_nuts_glm_runner(ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"])

        @jax.jit
        def score_proposal_jit(X_a, y_a, mu_a, cov_a, key):
            chol_a = jnp.linalg.cholesky(1.21 * cov_a + 1e-4 * jnp.eye(d))
            draws = mvt_sample(key, mu_a, chol_a, 5.5, 4096)
            lp = glm_log_prob_active(draws, X_a, y_a, ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"])
            lq = mvt_logpdf(draws, mu_a, chol_a, 5.5)
            return draws, lp - lq

        rep_rows = []
        for rep in range(N_REPEATS):
            # Independent dataset per repeat with slight jitter on true_theta for diversity
            th_rep = ed["true_theta"] + rng.normal(0.0, 0.15, size=d)
            X_np, y_np = make_dataset(p_dim, n_obs, ed["lik_id"], th_rep, lik_scale=ed["l_sd"], add_outliers=ed["add_outliers"])
            X_a, y_a = jnp.asarray(X_np), jnp.asarray(y_np)

            # BlackJAX NUTS (record cold on rep==0, warm on rep>=1)
            t_n0 = time.perf_counter()
            nuts_draws = np.asarray(nuts_runner(X_a, y_a, random.PRNGKey(1000 + idx * 20 + rep)).block_until_ready(), dtype=np.float64)
            nuts_ms = (time.perf_counter() - t_n0) * 1000.0
            nuts_mu = np.mean(nuts_draws, axis=0)
            nuts_sd = np.std(nuts_draws, axis=0)

            # Converged float64 Laplace
            lap = run_laplace_glm_f64(X_np, y_np, ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"])

            # High-precision reference log Z (exact analytic for Gaussian-Normal, 100k float64 t_8 IS otherwise)
            if ed["lik_id"] == 0 and ed["prior_id"] == 0:
                conj = exact_gaussian_normal_conjugate(X_np, y_np, ed["p_mu"], ed["p_sd"], ed["l_sd"])
                ref_logz = conj["log_z"]
                ref_logz_mcse = 0.0
                ref_mu_true = conj["mean"]
                ref_sd_true = conj["sd"]
            else:
                ref_logz, ref_logz_mcse = compute_ref_logz_f64(
                    X_np, y_np, ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"],
                    center=lap["mean"], cov=np.cov(nuts_draws, rowvar=False), seed=1100 + idx * 20 + rep, n_draws=100000,
                )
                ref_mu_true = nuts_mu
                ref_sd_true = nuts_sd

            # Pad inputs for PC-PFN
            X_pad = np.zeros((N_MAX, D_MAX), dtype=np.float32)
            X_pad[:n_obs, :d] = X_np
            y_pad = np.zeros((N_MAX,), dtype=np.float32)
            y_pad[:n_obs] = y_np
            om = (np.arange(N_MAX) < n_obs).astype(np.float32)
            pm = (np.arange(D_MAX) < d).astype(np.float32)
            sp_vec = build_model_spec_vec(ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"], p_dim, n_obs)

            # Aegis-ABI PC-PFN Forward + SNIS (using unified aegis_abi.diagnostics.snis_polish!)
            t_p0 = time.perf_counter()
            mu_pad, cov_pad = pcpfn_forward(jnp.asarray(X_pad), jnp.asarray(y_pad), jnp.asarray(om), jnp.asarray(pm), sp_vec)
            mu_act = mu_pad[:d].block_until_ready()
            cov_act = cov_pad[:d, :d].block_until_ready()
            fwd_ms = (time.perf_counter() - t_p0) * 1000.0

            prop_draws_j, lw_j = score_proposal_jit(X_a, y_a, mu_act, cov_act, random.PRNGKey(1200 + idx * 20 + rep))
            prop_np = np.asarray(prop_draws_j.block_until_ready(), dtype=np.float64)
            lw_p = np.asarray(lw_j.block_until_ready(), dtype=np.float64)
            snis_r = snis_polish(prop_np, lw_p, use_psis_weights=True, k_threshold=0.5, ess_frac_threshold=0.15, min_ess=150.0)
            snis_ms = (time.perf_counter() - t_p0) * 1000.0

            raw_mean_rmse = float(np.sqrt(np.mean((np.asarray(mu_act, dtype=np.float64) - ref_mu_true) ** 2)))
            snis_mean_rmse = float(np.sqrt(np.mean((snis_r["mean"] - ref_mu_true) ** 2)))
            snis_sd_rmse = float(np.sqrt(np.mean((snis_r["sd"] - ref_sd_true) ** 2)))
            snis_logz_err = abs(snis_r["log_z"] - ref_logz)

            escalated = False
            status = "accepted_tier1"
            init_status = "tier1"
            final_mean_rmse, final_sd_rmse, final_ms = snis_mean_rmse, snis_sd_rmse, snis_ms
            if bool(snis_r["escalate"]):
                rng_e = np.random.default_rng(1300 + idx * 20 + rep)
                w_e = snis_r["weights"]
                fb_starts = sample_glm_prior_np(
                    rng_e, ed["prior_id"], ed["p_mu"], ed["p_sd"], 16, d
                )

                def _run_t2_hmc(p0_np, im_np):
                    init_p = jnp.asarray(p0_np, dtype=jnp.float32)
                    inv_m = jnp.asarray(im_np, dtype=jnp.float32)
                    lp_fn = lambda th, _X=X_a, _y=y_a, _e=ed: glm_log_prob_active(
                        th, _X, _y, _e["lik_id"], _e["prior_id"], _e["p_mu"], _e["p_sd"], _e["l_sd"]
                    )
                    hmc = blackjax.hmc(
                        lp_fn, step_size=jnp.asarray(0.18, dtype=jnp.float32), inverse_mass_matrix=inv_m, num_integration_steps=6
                    )

                    @jax.jit
                    def _run_t2(k, p0):
                        def ch(kk, pos):
                            st = hmc.init(pos)
                            _, tr = lax.scan(lambda s, k3: (hmc.step(k3, s)[0], hmc.step(k3, s)[0].position), st, random.split(kk, 180))
                            return tr[30:]
                        return vmap(ch)(random.split(k, 8), p0).reshape(-1, d)

                    t_e0 = time.perf_counter()
                    t2_draws = np.asarray(_run_t2(random.PRNGKey(1400 + idx * 20 + rep), init_p).block_until_ready(), dtype=np.float64)
                    return t2_draws, (time.perf_counter() - t_e0) * 1000.0

                esc = run_tier2_hmc_or_refuse(
                    prop_np, w_e, 8, rng_e, _run_t2_hmc, fallback_samples=fb_starts, var_clip=(0.01, 2.0)
                )
                init_status = esc["init_status"]
                status = esc["status"]
                if esc["refused"]:
                    escalated = False
                    final_mean_rmse = None
                    final_sd_rmse = None
                    final_ms = snis_ms
                else:
                    escalated = True
                    t2_draws, t2_elapsed_ms = esc["hmc_output"]
                    final_ms = snis_ms + t2_elapsed_ms
                    final_mean_rmse = float(np.sqrt(np.mean((np.mean(t2_draws, axis=0) - ref_mu_true) ** 2)))
                    final_sd_rmse = float(np.sqrt(np.mean((np.std(t2_draws, axis=0) - ref_sd_true) ** 2)))

            lap_mean_rmse = float(np.sqrt(np.mean((lap["mean"] - ref_mu_true) ** 2)))
            lap_sd_rmse = float(np.sqrt(np.mean((lap["sd"] - ref_sd_true) ** 2)))
            lap_logz_err = abs(lap["log_z"] - ref_logz)

            # Custom JAX OT-CFM retrain from scratch on this dataset
            bf = run_custom_cfm_retrain_glm(X_a, y_a, ed["lik_id"], ed["prior_id"], ed["p_mu"], ed["p_sd"], ed["l_sd"], random.PRNGKey(1500 + idx * 20 + rep))
            bf_mean_rmse = float(np.sqrt(np.mean((bf["mean"] - ref_mu_true) ** 2)))
            bf_sd_rmse = float(np.sqrt(np.mean((bf["sd"] - ref_sd_true) ** 2)))

            rr = {
                "id": ed["id"], "rep": rep, "p": p_dim,
                "status": status, "init_status": init_status,
                "fwd_ms": fwd_ms, "snis_ms": snis_ms, "aegis_ms": final_ms, "escalated": escalated,
                "raw_mean_rmse": raw_mean_rmse, "snis_mean_rmse": snis_mean_rmse,
                "aegis_mean_rmse": final_mean_rmse, "aegis_sd_rmse": final_sd_rmse,
                "k_hat": float(snis_r["k_hat"]), "ess_pct": float(snis_r["ess_pct"]), "raw_ess_pct": float(snis_r["raw_ess_pct"]),
                "logz_err": float(snis_logz_err), "ref_logz": float(ref_logz), "ref_logz_mcse": float(ref_logz_mcse),
                "laplace_ms": lap["ms"], "laplace_mean_rmse": lap_mean_rmse, "laplace_sd_rmse": lap_sd_rmse,
                "laplace_logz_err": float(lap_logz_err), "laplace_max_grad": lap["max_abs_grad"],
                "laplace_converged": lap["converged"], "nonsmooth_prior": lap["nonsmooth_prior"],
                "bf_retrain_ms": bf["ms"], "bf_mean_rmse": bf_mean_rmse, "bf_sd_rmse": bf_sd_rmse,
                "nuts_ms": nuts_ms,
            }
            rep_rows.append(rr)
            all_repeat_records.append(rr)

        # Aggregate across the N_REPEATS independent datasets (separating first-call rep=0 vs warm rep>=1 latency!)
        warm_reps = rep_rows[1:]
        valid_aegis_rmse = [r["aegis_mean_rmse"] for r in rep_rows if r["aegis_mean_rmse"] is not None]
        valid_aegis_sd_rmse = [r["aegis_sd_rmse"] for r in rep_rows if r["aegis_sd_rmse"] is not None]
        row = {
            "id": ed["id"], "label": ed["label"], "p": p_dim, "n_repeats": N_REPEATS,
            "cold_snis_ms": rep_rows[0]["snis_ms"],
            "warm_snis_ms": float(np.mean([r["snis_ms"] for r in warm_reps])),
            "fwd_ms": float(np.mean([r["fwd_ms"] for r in warm_reps])),
            "snis_ms": float(np.mean([r["snis_ms"] for r in warm_reps])),
            "aegis_ms": float(np.mean([r["aegis_ms"] for r in warm_reps])),
            "escalated_count": int(sum(r["escalated"] for r in rep_rows)),
            "refused_count": int(sum(r["status"] == "failed_zero_mass" for r in rep_rows)),
            "escalated": bool(any(r["escalated"] for r in rep_rows)),
            "raw_mean_rmse": float(np.mean([r["raw_mean_rmse"] for r in rep_rows])),
            "snis_mean_rmse": float(np.mean([r["snis_mean_rmse"] for r in rep_rows])),
            "aegis_mean_rmse": float(np.mean(valid_aegis_rmse)) if valid_aegis_rmse else None,
            "aegis_mean_rmse_se": (
                float(np.std(valid_aegis_rmse, ddof=1) / math.sqrt(len(valid_aegis_rmse)))
                if len(valid_aegis_rmse) > 1
                else None
            ),
            "aegis_sd_rmse": float(np.mean(valid_aegis_sd_rmse)) if valid_aegis_sd_rmse else None,
            "k_hat": float(np.mean([r["k_hat"] for r in rep_rows])),
            "ess_pct": float(np.mean([r["ess_pct"] for r in rep_rows])),
            "raw_ess_pct": float(np.mean([r["raw_ess_pct"] for r in rep_rows])),
            "logz_err": float(np.mean([r["logz_err"] for r in rep_rows])),
            "ref_logz_mcse": float(np.mean([r["ref_logz_mcse"] for r in rep_rows])),
            "laplace_ms": float(np.mean([r["laplace_ms"] for r in rep_rows])),
            "laplace_mean_rmse": float(np.mean([r["laplace_mean_rmse"] for r in rep_rows])),
            "laplace_sd_rmse": float(np.mean([r["laplace_sd_rmse"] for r in rep_rows])),
            "laplace_logz_err": float(np.mean([r["laplace_logz_err"] for r in rep_rows])),
            "laplace_max_grad": float(np.max([r["laplace_max_grad"] for r in rep_rows])),
            "laplace_all_converged": bool(all(r["laplace_converged"] for r in rep_rows)),
            "bf_retrain_ms": float(np.mean([r["bf_retrain_ms"] for r in rep_rows])),
            "bf_mean_rmse": float(np.mean([r["bf_mean_rmse"] for r in rep_rows])),
            "bf_sd_rmse": float(np.mean([r["bf_sd_rmse"] for r in rep_rows])),
            "nuts_cold_ms": rep_rows[0]["nuts_ms"],
            "nuts_ms": float(np.mean([r["nuts_ms"] for r in warm_reps])),
        }
        edit_rows.append(row)
        def _fmt_opt(val: Optional[float], spec: str = ".4f") -> str:
            return format(val, spec) if (val is not None and np.isfinite(val)) else "None"

        print(
            f"  [{ed['id']}] Aegis RMSE={_fmt_opt(row['aegis_mean_rmse'])} (k={row['k_hat']:.2f}, ESS={row['ess_pct']:.1f}%, "
            f"warm={row['warm_snis_ms']:.1f}ms, cold={row['cold_snis_ms']:.1f}ms, esc={row['escalated_count']}/{N_REPEATS}, ref={row['refused_count']}/{N_REPEATS}) | "
            f"Laplace RMSE={row['laplace_mean_rmse']:.4f} (|dlogZ|={row['laplace_logz_err']:.4f}, max|g|={row['laplace_max_grad']:.1e}) | "
            f"CFM-Retrain RMSE={row['bf_mean_rmse']:.4f} ({row['bf_retrain_ms']:.0f}ms) | NUTS warm={row['nuts_ms']:.0f}ms",
            flush=True,
        )

    # --- Evaluate 2 OOD Stress Models (with ACTUAL measured bimodal log Z error!) ---
    ood_rows = []
    # OOD 1: Extreme parameter/noise conflict: ||theta*||_2 = 9.24 under N(0, I_5) with tight noise sigma=0.15
    th_ext = np.array([4.5, -4.2, 3.8, -4.0, 4.1], dtype=np.float64)
    X_ood_ext, y_ood_ext = make_dataset(4, 80, 0, th_ext, lik_scale=0.15)
    X_pad = np.zeros((N_MAX, D_MAX), dtype=np.float32); X_pad[:80, :5] = X_ood_ext
    y_pad = np.zeros((N_MAX,), dtype=np.float32); y_pad[:80] = y_ood_ext
    om = (np.arange(N_MAX) < 80).astype(np.float32); pm = (np.arange(D_MAX) < 5).astype(np.float32)
    sp_ext = build_model_spec_vec(0, 0, 0.0, 1.0, 0.15, 4, 80)
    mu_e, cov_e = pcpfn_forward(jnp.asarray(X_pad), jnp.asarray(y_pad), jnp.asarray(om), jnp.asarray(pm), sp_ext)
    chol_e = jnp.linalg.cholesky(1.21 * cov_e[:5, :5] + 1e-4 * jnp.eye(5))
    dr_e = mvt_sample(random.PRNGKey(1800), mu_e[:5], chol_e, 5.5, 4096)
    lw_e = np.asarray(
        glm_log_prob_active(dr_e, jnp.asarray(X_ood_ext), jnp.asarray(y_ood_ext), 0, 0, 0.0, 1.0, 0.15)
        - mvt_logpdf(dr_e, mu_e[:5], chol_e, 5.5),
        dtype=np.float64,
    )
    snis_e = snis_polish(np.asarray(dr_e, dtype=np.float64), lw_e, k_threshold=0.5, ess_frac_threshold=0.15, min_ess=150.0)
    conj_ext = exact_gaussian_normal_conjugate(X_ood_ext, y_ood_ext, 0.0, 1.0, 0.15)
    ood_rows.append({
        "id": "ood_extreme_conflict",
        "prior_l2_norm": float(np.linalg.norm(th_ext)),
        "lik_scale": 0.15,
        "k_hat": float(snis_e["k_hat"]),
        "ess_pct": float(snis_e["ess_pct"]),
        "raw_ess_pct": float(snis_e["raw_ess_pct"]),
        "snis_logz": float(snis_e["log_z"]),
        "ref_logz": float(conj_ext["log_z"]),
        "logz_diff": float(snis_e["log_z"] - conj_ext["log_z"]),
        "status": snis_e["status"],
        "flagged": bool(snis_e["escalate"]),
    })

    # OOD 2: Symmetric global-sign-mixture GLM:
    # y | theta ~ 0.5 N(X theta, 0.5^2 I) + 0.5 N(-X theta, 0.5^2 I) (one global sign for entire dataset)
    X_ood_bi = np.hstack([np.ones((80, 1)), rng.normal(0.0, 0.5, size=(80, 4))]).astype(np.float32)
    th_bi = np.array([0.0, 1.8, -1.6, 1.4, -1.5], dtype=np.float32)
    y_ood_bi = (X_ood_bi @ th_bi + 0.5 * rng.normal(size=80)).astype(np.float32)
    X_pad2 = np.zeros((N_MAX, D_MAX), dtype=np.float32); X_pad2[:80, :5] = X_ood_bi
    y_pad2 = np.zeros((N_MAX,), dtype=np.float32); y_pad2[:80] = y_ood_bi
    sp_bi = build_model_spec_vec(0, 0, 0.0, 1.5, 0.5, 4, 80)
    mu_b, cov_b = pcpfn_forward(jnp.asarray(X_pad2), jnp.asarray(y_pad2), jnp.asarray(om), jnp.asarray(pm), sp_bi)
    chol_b = jnp.linalg.cholesky(1.21 * cov_b[:5, :5] + 1e-4 * jnp.eye(5))
    dr_b = mvt_sample(random.PRNGKey(1801), mu_b[:5], chol_b, 5.5, 4096)

    def lp_bimodal_jax(th):
        eta = jnp.einsum("...d,nd->...n", th, jnp.asarray(X_ood_bi))
        l1 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(0.5) - 0.5 * ((jnp.asarray(y_ood_bi) - eta) / 0.5) ** 2, axis=-1)
        l2 = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(0.5) - 0.5 * ((jnp.asarray(y_ood_bi) + eta) / 0.5) ** 2, axis=-1)
        ll = jnp.logaddexp(l1, l2) - math.log(2.0)
        lp = jnp.sum(-0.5 * math.log(2.0 * math.pi) - math.log(1.5) - 0.5 * (th / 1.5) ** 2, axis=-1)
        return ll + lp

    lw_b = np.asarray(lp_bimodal_jax(dr_b) - mvt_logpdf(dr_b, mu_b[:5], chol_b, 5.5), dtype=np.float64)
    snis_b = snis_polish(np.asarray(dr_b, dtype=np.float64), lw_b, k_threshold=0.5, ess_frac_threshold=0.15, min_ess=150.0)

    # Exact symmetric log Z for the bimodal sign-mixture GLM:
    # By exact symmetry theta <-> -theta (since prior N(0, 1.5^2 I) is even),
    # Z_bimodal = int [0.5 p(y | X th) + 0.5 p(y | -X th)] p(th) dth = Z_gaussian(y; X, 0.5, 1.5)!
    conj_bi = exact_gaussian_normal_conjugate(X_ood_bi, y_ood_bi, 0.0, 1.5, 0.5)
    ref_logz_bi = conj_bi["log_z"]
    bi_logz_diff = float(snis_b["log_z"] - ref_logz_bi)

    ood_rows.append({
        "id": "ood_bimodal_mixture",
        "k_hat": float(snis_b["k_hat"]),
        "ess_pct": float(snis_b["ess_pct"]),
        "raw_ess_pct": float(snis_b["raw_ess_pct"]),
        "snis_logz": float(snis_b["log_z"]),
        "ref_logz": float(ref_logz_bi),
        "logz_diff": bi_logz_diff,
        "status": snis_b["status"],
        "flagged": bool(snis_b["escalate"]),
    })
    print(
        f"  [OOD Stress] Extreme conflict: k={ood_rows[0]['k_hat']:.2f} (ESS={ood_rows[0]['ess_pct']:.2f}%, flag={ood_rows[0]['flagged']}) | "
        f"Bimodal: k={ood_rows[1]['k_hat']:.2f} (ESS={ood_rows[1]['ess_pct']:.2f}%, flag={ood_rows[1]['flagged']}, "
        f"measured dlogZ={bi_logz_diff:+.4f} vs -log2={-math.log(2.0):+.4f})",
        flush=True,
    )

    out = {
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "blackjax_version": blackjax.__version__,
        "pretrain_s": pretrain_s,
        "pretrain_tasks": n_steps * 64,
        "n_repeats_per_edit": N_REPEATS,
        "poisson_eta_clip": [POISSON_ETA_MIN, POISSON_ETA_MAX],
        "loss_history": loss_hist,
        "edits": edit_rows,
        "repeat_records": all_repeat_records,
        "ood_stress": ood_rows,
        "summary": {
            "mean_warm_snis_ms": float(np.mean([r["warm_snis_ms"] for r in edit_rows])),
            "mean_cold_snis_ms": float(np.mean([r["cold_snis_ms"] for r in edit_rows])),
            "mean_snis_ms": float(np.mean([r["snis_ms"] for r in edit_rows])),
            "mean_fwd_ms": float(np.mean([r["fwd_ms"] for r in edit_rows])),
            "mean_bf_retrain_ms": float(np.mean([r["bf_retrain_ms"] for r in edit_rows])),
            "mean_laplace_ms": float(np.mean([r["laplace_ms"] for r in edit_rows])),
            "mean_nuts_ms": float(np.mean([r["nuts_ms"] for r in edit_rows])),
            "mean_nuts_cold_ms": float(np.mean([r["nuts_cold_ms"] for r in edit_rows])),
            "mean_aegis_rmse": (
                float(np.mean([r["aegis_mean_rmse"] for r in edit_rows if r["aegis_mean_rmse"] is not None]))
                if any(r["aegis_mean_rmse"] is not None for r in edit_rows)
                else None
            ),
            "refused_total_count": int(sum(r["refused_count"] for r in edit_rows)),
            "mean_snis_rmse": float(np.mean([r["snis_mean_rmse"] for r in edit_rows])),
            "mean_raw_rmse": float(np.mean([r["raw_mean_rmse"] for r in edit_rows])),
            "mean_bf_rmse": float(np.mean([r["bf_mean_rmse"] for r in edit_rows])),
            "mean_laplace_rmse": float(np.mean([r["laplace_mean_rmse"] for r in edit_rows])),
            "mean_logz_err": float(np.mean([r["logz_err"] for r in edit_rows])),
            "mean_laplace_logz_err": float(np.mean([r["laplace_logz_err"] for r in edit_rows])),
            "laplace_all_converged": bool(all(r["laplace_all_converged"] for r in edit_rows)),
            "ood_catch_rate_pct": float(100.0 * np.mean([r["flagged"] for r in ood_rows])),
        },
        "total_wall_s": time.perf_counter() - t_all,
    }
    print(f"\n[DONE] Total Experiment 2 GPU wall time: {out['total_wall_s']:.1f}s", flush=True)
    print("===AEGIS_EXP2_JSON_START===", flush=True)
    print(json.dumps(out), flush=True)
    print("===AEGIS_EXP2_JSON_END===", flush=True)


if __name__ == "__main__":
    main()
