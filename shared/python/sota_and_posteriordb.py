"""Shared BlackJAX SOTA reference-point wrappers and exact JAX ports of posteriordb models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

import blackjax
import blackjax.vi.pathfinder as bj_pf
from jax.scipy.special import logsumexp

WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
_APIN_MODELS_DATA = WORKSPACE_ROOT / "apin" / "models" / "data"
APIN_DATA_DIR = _APIN_MODELS_DATA if _APIN_MODELS_DATA.is_dir() else (WORKSPACE_ROOT / "apin" / "data")
APIN_REF_DIR = WORKSPACE_ROOT / "apin" / "models" / "reference"


@dataclass(frozen=True)
class PosteriorDBModel:
    name: str
    posteriordb_id: str
    dim: int
    param_names: tuple[str, ...]
    log_prob: Callable[[jax.Array], jax.Array]
    to_constrained: Callable[[jax.Array], jax.Array]
    ref_loc: np.ndarray
    ref_scale: np.ndarray


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _normal_lpdf(x: jax.Array, mu: jax.Array | float, sigma: jax.Array | float) -> jax.Array:
    return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2


def _cauchy_lpdf(x: jax.Array, loc: float, scale: float) -> jax.Array:
    return -jnp.log(jnp.pi * scale) - jnp.log1p(((x - loc) / scale) ** 2)


def load_posteriordb_model(name: str) -> PosteriorDBModel:
    """Load an exact unconstrained JAX port of a shipped posteriordb model + reference moments."""
    ref = _load_json(APIN_REF_DIR / f"{name}.json")
    n_params = len(ref["names"])
    ref_loc = np.asarray(ref["loc"][:n_params], dtype=np.float64)
    ref_scale = np.asarray(ref["scale"][:n_params], dtype=np.float64)
    pdb_id = ref["meta"]["posteriordb_reference"]

    if name == "eight_schools_centered":
        data = _load_json(APIN_DATA_DIR / "eight_schools.json")
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        sigma = jnp.asarray(data["sigma"], dtype=jnp.float64)

        def log_prob(z: jax.Array) -> jax.Array:
            theta = z[:8]
            mu = z[8]
            log_tau = z[9]
            tau = jnp.exp(log_tau)
            lp = _cauchy_lpdf(tau, 0.0, 5.0) + log_tau  # positive constraint Jacobian
            lp = lp + _normal_lpdf(mu, 0.0, 5.0)
            lp = lp + jnp.sum(_normal_lpdf(theta, mu, tau))
            lp = lp + jnp.sum(_normal_lpdf(y, theta, sigma))
            return lp

        def to_constrained(z: jax.Array) -> jax.Array:
            return jnp.concatenate([z[..., :9], jnp.exp(z[..., 9:10])], axis=-1)

        return PosteriorDBModel(
            name=name, posteriordb_id=pdb_id, dim=10, param_names=tuple(ref["names"]),
            log_prob=log_prob, to_constrained=to_constrained, ref_loc=ref_loc, ref_scale=ref_scale,
        )

    if name == "eight_schools_noncentered":
        data = _load_json(APIN_DATA_DIR / "eight_schools.json")
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        sigma = jnp.asarray(data["sigma"], dtype=jnp.float64)

        def log_prob(z: jax.Array) -> jax.Array:
            theta_trans = z[:8]
            mu = z[8]
            log_tau = z[9]
            tau = jnp.exp(log_tau)
            theta = mu + tau * theta_trans
            lp = jnp.sum(_normal_lpdf(theta_trans, 0.0, 1.0))
            lp = lp + _normal_lpdf(mu, 0.0, 5.0)
            lp = lp + _cauchy_lpdf(tau, 0.0, 5.0) + log_tau
            lp = lp + jnp.sum(_normal_lpdf(y, theta, sigma))
            return lp

        def to_constrained(z: jax.Array) -> jax.Array:
            # Reference names order: theta.1..8, mu, tau
            theta_trans = z[..., :8]
            mu = z[..., 8:9]
            tau = jnp.exp(z[..., 9:10])
            theta = mu + tau * theta_trans
            return jnp.concatenate([theta, mu, tau], axis=-1)

        return PosteriorDBModel(
            name=name, posteriordb_id=pdb_id, dim=10, param_names=tuple(ref["names"]),
            log_prob=log_prob, to_constrained=to_constrained, ref_loc=ref_loc, ref_scale=ref_scale,
        )

    if name == "blr":
        data = _load_json(APIN_DATA_DIR / "sblrc.json")
        X = jnp.asarray(data["X"], dtype=jnp.float64)
        y = jnp.asarray(data["y"], dtype=jnp.float64)
        D = X.shape[1]

        def log_prob(z: jax.Array) -> jax.Array:
            beta = z[:D]
            log_sigma = z[D]
            sigma = jnp.exp(log_sigma)
            lp = jnp.sum(_normal_lpdf(beta, 0.0, 10.0))
            lp = lp + _normal_lpdf(sigma, 0.0, 10.0) + log_sigma
            lp = lp + jnp.sum(_normal_lpdf(y, X @ beta, sigma))
            return lp

        def to_constrained(z: jax.Array) -> jax.Array:
            return jnp.concatenate([z[..., :D], jnp.exp(z[..., D : D + 1])], axis=-1)

        return PosteriorDBModel(
            name=name, posteriordb_id=pdb_id, dim=D + 1, param_names=tuple(ref["names"]),
            log_prob=log_prob, to_constrained=to_constrained, ref_loc=ref_loc, ref_scale=ref_scale,
        )

    if name == "low_dim_gauss_mix":
        data = _load_json(APIN_DATA_DIR / "low_dim_gauss_mix.json")
        y = jnp.asarray(data["y"], dtype=jnp.float64)

        def log_prob(z: jax.Array) -> jax.Array:
            # Stan ordered[2] mu: mu1 = z[0], mu2 = z[0] + exp(z[1]), Jac = z[1]
            mu1 = z[0]
            log_dmu = z[1]
            mu2 = mu1 + jnp.exp(log_dmu)
            log_s1, log_s2 = z[2], z[3]
            s1, s2 = jnp.exp(log_s1), jnp.exp(log_s2)
            logit_th = z[4]
            th = jax.nn.sigmoid(logit_th)
            # Jacobian for sigmoid: log(th) + log(1 - th)
            log_th = jax.nn.log_sigmoid(logit_th)
            log_1m_th = jax.nn.log_sigmoid(-logit_th)
            lp = (
                _normal_lpdf(mu1, 0.0, 2.0)
                + _normal_lpdf(mu2, 0.0, 2.0)
                + log_dmu
                + _normal_lpdf(s1, 0.0, 2.0) + log_s1
                + _normal_lpdf(s2, 0.0, 2.0) + log_s2
                + 4.0 * log_th + 4.0 * log_1m_th + (log_th + log_1m_th)  # Beta(5,5) + sigmoid Jac
            )
            c1 = log_th + _normal_lpdf(y, mu1, s1)
            c2 = log_1m_th + _normal_lpdf(y, mu2, s2)
            lp = lp + jnp.sum(jnp.logaddexp(c1, c2))
            return lp

        def to_constrained(z: jax.Array) -> jax.Array:
            mu1 = z[..., 0:1]
            mu2 = mu1 + jnp.exp(z[..., 1:2])
            s1 = jnp.exp(z[..., 2:3])
            s2 = jnp.exp(z[..., 3:4])
            th = jax.nn.sigmoid(z[..., 4:5])
            return jnp.concatenate([mu1, mu2, s1, s2, th], axis=-1)

        return PosteriorDBModel(
            name=name, posteriordb_id=pdb_id, dim=5, param_names=tuple(ref["names"]),
            log_prob=log_prob, to_constrained=to_constrained, ref_loc=ref_loc, ref_scale=ref_scale,
        )

    raise ValueError(f"Unsupported posteriordb model: {name}")


def score_against_posteriordb(
    draws_unconstrained: np.ndarray,
    model: PosteriorDBModel,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compare empirical draws (or weighted draws) against posteriordb reference loc/scale."""
    c_draws = np.asarray(model.to_constrained(jnp.asarray(draws_unconstrained, dtype=jnp.float64)))
    if weights is None:
        mean = np.mean(c_draws, axis=0)
        sd = np.std(c_draws, axis=0, ddof=1)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.sum(w)
        mean = np.sum(w[:, None] * c_draws, axis=0)
        sd = np.sqrt(np.maximum(np.sum(w[:, None] * (c_draws - mean[None, :]) ** 2, axis=0), 1e-16))

    mean_z = np.abs(mean - model.ref_loc) / np.maximum(model.ref_scale, 1e-8)
    sd_ratio_err = np.abs(sd / np.maximum(model.ref_scale, 1e-8) - 1.0)
    return {
        "max_mean_z": float(np.max(mean_z)),
        "rms_mean_z": float(np.sqrt(np.mean(mean_z**2))),
        "max_sd_rel_err": float(np.max(sd_ratio_err)),
        "rms_sd_rel_err": float(np.sqrt(np.mean(sd_ratio_err**2))),
    }


def run_blackjax_nuts(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_warmup: int = 400,
    n_samples: int = 500,
    n_chains: int = 4,
    init_scale: float = 0.5,
) -> dict[str, Any]:
    """Run BlackJAX window-adapted NUTS across parallel chains and report draws + diagnostics."""
    t0 = time.perf_counter()
    k_init, k_warm, k_run = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (n_chains, dim)) * init_scale

    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

    def _run_chain(pos0, kw, kr):
        (state, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.is_divergent)

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(_step, state, jax.random.split(kr, n_samples))
        return pos_seq, steps_seq, div_seq

    warm_keys = jax.random.split(k_warm, n_chains)
    run_keys = jax.random.split(k_run, n_chains)
    chains, int_steps, divs = jax.vmap(_run_chain)(init_pos, warm_keys, run_keys)
    chains.block_until_ready()
    wall_s = time.perf_counter() - t0

    ess_vals = np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))
    rhat_vals = np.asarray(blackjax.diagnostics.potential_scale_reduction(chains, chain_axis=0, sample_axis=1))
    total_grad_evals = int(jnp.sum(int_steps))
    draws = np.asarray(chains).reshape(-1, dim)
    return {
        "draws": draws,
        "chains": np.asarray(chains),
        "min_ess": float(np.nanmin(ess_vals)),
        "median_ess": float(np.nanmedian(ess_vals)),
        "max_rhat": float(np.nanmax(rhat_vals)),
        "divergences": int(jnp.sum(divs)),
        "grad_evals": total_grad_evals,
        "ess_per_1k_grad": float(np.nanmin(ess_vals) / max(total_grad_evals / 1000.0, 1e-9)),
        "wall_s": float(wall_s),
    }


def run_blackjax_multipathfinder(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    num_paths: int = 8,
    num_samples: int = 1024,
    init_scale: float = 1.0,
) -> dict[str, Any]:
    """Run BlackJAX Multi-Path Pathfinder with exact IS weights & Pareto k-hat."""
    t0 = time.perf_counter()
    k_init, k_fit, k_samp = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (num_paths, dim)) * init_scale
    n_per_path = max(16, num_samples // num_paths)

    def _fit_one(pos0, kf, ks):
        state, _ = bj_pf.approximate(kf, log_prob, pos0)
        draws_k, logq_k = bj_pf.sample(ks, state, num_samples=n_per_path)
        logp_k = jax.vmap(log_prob)(draws_k)
        return draws_k, logp_k, logq_k

    fit_keys = jax.random.split(k_fit, num_paths)
    samp_keys = jax.random.split(k_samp, num_paths)
    draws_all, logp_all, logq_all = jax.vmap(_fit_one)(init_pos, fit_keys, samp_keys)
    draws_all.block_until_ready()
    wall_s = time.perf_counter() - t0

    draws = np.asarray(draws_all).reshape(-1, dim)
    log_w = np.asarray((logp_all - logq_all).reshape(-1), dtype=np.float64)
    finite = np.isfinite(log_w) & np.all(np.isfinite(draws), axis=-1)
    if np.sum(finite) < 8:
        return {"draws": draws, "log_w_norm": np.full(len(draws), -np.log(len(draws))), "log_z_hat": np.nan, "ess_ratio": 0.0, "wall_s": float(wall_s)}
    draws_f = draws[finite]
    lw_f = log_w[finite]
    log_z_hat = float(logsumexp(lw_f) - np.log(len(lw_f)))
    lw_norm = lw_f - float(logsumexp(lw_f))
    w = np.exp(lw_norm)
    ess = float(1.0 / np.sum(w**2))
    return {
        "draws": draws_f,
        "log_w_norm": lw_norm,
        "weights": w,
        "log_z_hat": log_z_hat,
        "ess": ess,
        "ess_ratio": ess / len(draws_f),
        "wall_s": float(wall_s),
    }


def run_blackjax_adaptive_smc(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    n_particles: int = 512,
    n_mcmc_steps: int = 5,
    prior_scale: float = 2.5,
) -> dict[str, Any]:
    """Run BlackJAX Adaptive Tempered SMC from an isotropic Gaussian base."""
    t0 = time.perf_counter()
    k_init, k_run = jax.random.split(key)

    def log_prior(x: jax.Array) -> jax.Array:
        return jnp.sum(_normal_lpdf(x, 0.0, prior_scale))

    def log_lik(x: jax.Array) -> jax.Array:
        return log_prob(x) - log_prior(x)

    init_particles = jax.random.normal(k_init, (n_particles, dim)) * prior_scale
    rmh_step = blackjax.rmh.build_kernel()
    rmh_init = blackjax.rmh.init

    def _rmh_proposal(rng_key, position):
        return position + jax.random.normal(rng_key, position.shape) * (0.5 / jnp.sqrt(dim))

    smc = blackjax.adaptive_tempered_smc(
        logprior_fn=log_prior,
        loglikelihood_fn=log_lik,
        mcmc_step_fn=lambda rng, state, lpdf: rmh_step(rng, state, lpdf, _rmh_proposal),
        mcmc_init_fn=rmh_init,
        mcmc_parameters={},
        resampling_fn=blackjax.smc.resampling.systematic,
        target_ess=0.75,
        num_mcmc_steps=n_mcmc_steps,
    )

    state = smc.init(init_particles)
    log_z_acc = 0.0
    n_steps = 0
    k_cur = k_run
    while float(state.tempering_param) < 1.0 and n_steps < 60:
        k_cur, k_step = jax.random.split(k_cur)
        state, info = jax.jit(smc.step)(k_step, state)
        log_z_acc += float(info.log_likelihood_increment)
        n_steps += 1

    draws = np.asarray(state.particles)
    wall_s = time.perf_counter() - t0
    return {
        "draws": draws,
        "log_z_hat": float(log_z_acc),
        "n_steps": n_steps,
        "wall_s": float(wall_s),
    }
