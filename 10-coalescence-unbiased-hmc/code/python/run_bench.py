"""Comprehensive benchmark suite for Paper 10: Coalescence Engineering for Unbiased Parallel HMC.

Runs four experiments and exports CSVs + strict RFC-8259 JSON to results/:
  1. Multi-target benchmark (9 targets x coupled methods):
       - Ill-conditioned rotated 20D Gaussian (kappa = 10^4)
       - Ill-conditioned rotated 50D Gaussian (kappa = 10^4)
       - 10D coupled Rosenbrock banana valley (analytic mean; includes QTM-CE-HMC)
       - 10D rotated anisotropic Student-t (df = 5, kappa = 50)
       - posteriordb eight_schools_noncentered (d = 10)
       - posteriordb blr (d = 6)
       - Real-world Bodyfat Gamma(log) regression (N = 249, d = 15)
       - Real-world Linespots mauroc4 Hierarchical Beta GLMM, Non-Centered (N = 480, d = 47; includes Stein CV)
       - Real-world Linespots mauroc4 Hierarchical Beta GLMM, Centered (N = 480, d = 47; includes Stein CV)
     Compares CE-HMC (L=1), CE-HMC (L-lag), Iso-CHMC, HJ19 (Heng & Jacob 2019),
     QTM-CE-HMC (on curved valleys), and optional degree-1 Stein CV (on smooth GLMMs).
  2. Parallel scaling (RMSE vs replicate count R in {4..512}) on 20D ill-conditioned
     Gaussian and Bodyfat (d=15): CE-HMC (L=1 & L-lag) vs Biased Short-Chain HMC
     and Biased Short-Chain BlackJAX NUTS, demonstrating O(1/sqrt(R)) decay vs plateau.
  3. Honest failure-mode sweep: 2D bimodal Gaussian mixture as mode separation delta
     increases, quantifying exponential explosion of meeting times tau.
  4. QTM-CE-HMC curved-valley stress test & exactness gate: standard 10D Rosenbrock
     (including Stein CV negative-result ablation), randomly permuted 10D Rosenbrock,
     non-quadratic sinusoidal valley, and R=256 exactness verification (including 15%
     deliberately perturbed QTM).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
RESULTS_DIR = PAPER_DIR / "results"
DATA_DIR = Path(__file__).resolve().parent / "data"

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(SHARED_PY_DIR))

from sota_and_posteriordb import load_posteriordb_model, run_blackjax_nuts  # noqa: E402
from unbiased_hmc import (  # noqa: E402
    KernelConfig,
    PilotParams,
    build_pilot_from_samples,
    fit_stein_cv_matrix,
    qtm_forward,
    qtm_inverse_batch,
    qtm_pullback_log_prob,
    run_pilot,
    run_pilot_samples,
    run_qtm_pilot,
    run_unbiased_hmc_batch,
    run_unbiased_hmc_batch_functional,
    step_single,
)


@dataclass(frozen=True)
class TargetSpec:
    name: str
    label: str
    dim: int
    log_prob: Callable[[jax.Array], jax.Array]
    true_mean: np.ndarray
    true_sd: np.ndarray
    to_eval: Callable[[np.ndarray], np.ndarray] | None = None
    k: int = 20
    m: int = 80
    lag: int = 10
    pilot_steps: int = 90
    pilot_burn: int = 30
    safety_cap: int = 1500


def _make_rotated_gaussian(name: str, label: str, dim: int, kappa: float, seed: int) -> TargetSpec:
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

    return TargetSpec(
        name=name,
        label=label,
        dim=dim,
        log_prob=log_prob,
        true_mean=mu,
        true_sd=np.sqrt(np.diag(cov)),
        k=20,
        m=80,
        lag=10,
        pilot_steps=100 if dim >= 50 else 80,
        pilot_burn=40 if dim >= 50 else 30,
        safety_cap=800 if dim >= 50 else 1000,
    )


def _make_rosenbrock_10d() -> TargetSpec:
    """10D coupled Rosenbrock: 5 independent 2D banana pairs with exact analytic moments.

    x_{2i} ~ N(1, 1), x_{2i+1} | x_{2i} ~ N(x_{2i}^2, 0.25^2).
    Exact moments: E[x_{2i}] = 1, Var(x_{2i}) = 1;
                   E[x_{2i+1}] = 2, Var(x_{2i+1}) = Var(x^2) + 0.25^2 = 6 + 0.0625 = 6.0625.
    """
    dim = 10
    sig2 = 0.25

    def log_prob(x: jax.Array) -> jax.Array:
        x_even = x[0::2]
        x_odd = x[1::2]
        return -0.5 * jnp.sum((x_even - 1.0) ** 2) - 0.5 * jnp.sum(((x_odd - x_even**2) / sig2) ** 2)

    true_mean = np.empty(dim, dtype=np.float64)
    true_sd = np.empty(dim, dtype=np.float64)
    true_mean[0::2] = 1.0
    true_mean[1::2] = 2.0
    true_sd[0::2] = 1.0
    true_sd[1::2] = math.sqrt(6.0 + sig2**2)

    return TargetSpec(
        name="rosenbrock_10d",
        label="10D Rosenbrock",
        dim=dim,
        log_prob=log_prob,
        true_mean=true_mean,
        true_sd=true_sd,
        k=25,
        m=100,
        lag=10,
        pilot_steps=100,
        pilot_burn=30,
        safety_cap=1000,
    )


def _make_student_t_10d() -> TargetSpec:
    dim = 10
    df = 5.0
    rng = np.random.default_rng(2026)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigvals = np.geomspace(1.0, 50.0, dim)
    scale_mat = q @ np.diag(eigvals) @ q.T
    prec = q @ np.diag(1.0 / eigvals) @ q.T
    prec = 0.5 * (prec + prec.T)
    mu = np.linspace(-1.5, 1.5, dim)

    mu_j = jnp.asarray(mu, dtype=jnp.float64)
    prec_j = jnp.asarray(prec, dtype=jnp.float64)

    def log_prob(x: jax.Array) -> jax.Array:
        diff = x - mu_j
        quad = jnp.dot(diff, prec_j @ diff)
        return -0.5 * (df + dim) * jnp.log1p(quad / df)

    cov = (df / (df - 2.0)) * scale_mat
    return TargetSpec(
        name="student_t_10d",
        label="10D Student-t (df=5)",
        dim=dim,
        log_prob=log_prob,
        true_mean=mu,
        true_sd=np.sqrt(np.diag(cov)),
        k=20,
        m=80,
        lag=10,
        pilot_steps=90,
        pilot_burn=30,
        safety_cap=1000,
    )


def _make_posteriordb_target(pdb_name: str, label: str) -> TargetSpec:
    model = load_posteriordb_model(pdb_name)
    # Note: posteriordb reference moments are in constrained space; for linear evaluation
    # of unbiased E[X] in unconstrained space, compute high-precision BlackJAX NUTS reference
    # in unconstrained space AND also verify constrained reference agreement!
    ref_nuts = run_blackjax_nuts(
        model.log_prob,
        model.dim,
        jax.random.PRNGKey(9001 if pdb_name == "blr" else 9002),
        n_warmup=800,
        n_samples=2000,
        n_chains=4,
    )
    draws = ref_nuts["draws"]
    ref_mean = np.mean(draws, axis=0)
    ref_sd = np.std(draws, axis=0, ddof=1)
    return TargetSpec(
        name=pdb_name,
        label=label,
        dim=model.dim,
        log_prob=model.log_prob,
        true_mean=ref_mean,
        true_sd=ref_sd,
        k=20,
        m=80,
        lag=10,
        pilot_steps=90,
        pilot_burn=30,
        safety_cap=1000,
    )


def _make_bodyfat_target() -> tuple[TargetSpec, dict[str, Any]]:
    """Real-world Bodyfat Gamma(log) regression (N=251, d=15) from implicit-priors."""
    path = DATA_DIR / "bodyfat.txt"
    predictors = [
        "age", "weight", "height", "neck", "chest", "abdomen",
        "hip", "thigh", "knee", "ankle", "biceps", "forearm", "wrist",
    ]
    ys_list: list[float] = []
    xs_list: list[list[float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            siri = float(row["siri"])
            if siri > 1.0:
                ys_list.append(siri)
                xs_list.append([float(row[c]) for c in predictors])

    y_np = np.asarray(ys_list, dtype=np.float64)
    X_raw = np.asarray(xs_list, dtype=np.float64)
    X_std = (X_raw - np.mean(X_raw, axis=0)) / np.std(X_raw, axis=0, ddof=0)
    n_obs, n_pred = X_std.shape
    dim = n_pred + 2  # intercept + 13 slopes + log_shape

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    log_y_j = jnp.log(y_j)
    X_j = jnp.asarray(X_std, dtype=jnp.float64)
    log_y_bar = float(np.log(np.mean(y_np)))

    def log_prob(theta: jax.Array) -> jax.Array:
        b0 = theta[0]
        beta = theta[1 : 1 + n_pred]
        log_alpha = theta[1 + n_pred]
        alpha = jnp.exp(log_alpha)
        eta = b0 + X_j @ beta
        # Weakly informative priors: b0 ~ N(log(y_bar), 1), beta ~ N(0, 1), alpha ~ Gamma(2, 0.1)
        lp = -0.5 * (b0 - log_y_bar) ** 2 - 0.5 * jnp.sum(beta**2)
        lp = lp + 2.0 * log_alpha - 0.1 * alpha  # includes Jacobian +log_alpha
        # Gamma(shape=alpha, rate=alpha/exp(eta))
        ll = jnp.sum(
            alpha * (log_alpha - eta)
            - gammaln(alpha)
            + (alpha - 1.0) * log_y_j
            - alpha * y_j * jnp.exp(-eta)
        )
        return lp + ll

    # High-precision BlackJAX NUTS reference (4 chains x 2500 draws = 10,000 draws)
    ref_nuts = run_blackjax_nuts(
        log_prob, dim, jax.random.PRNGKey(4242), n_warmup=1000, n_samples=2500, n_chains=4, init_scale=0.2
    )
    draws = ref_nuts["draws"]
    ref_mean = np.mean(draws, axis=0)
    ref_sd = np.std(draws, axis=0, ddof=1)
    cov_ref = np.cov(draws, rowvar=False)
    eigs = np.linalg.eigvalsh(cov_ref)
    cond_num = float(np.max(eigs) / max(np.min(eigs), 1e-15))

    meta = {
        "n_obs": int(n_obs),
        "dim": int(dim),
        "posterior_cond_num": cond_num,
        "ref_nuts_max_rhat": float(ref_nuts["max_rhat"]),
        "ref_nuts_min_ess": float(ref_nuts["min_ess"]),
        "ref_nuts_divergences": int(ref_nuts["divergences"]),
    }
    spec = TargetSpec(
        name="bodyfat_15d",
        label="Bodyfat Gamma GLM (d=15)",
        dim=dim,
        log_prob=log_prob,
        true_mean=ref_mean,
        true_sd=ref_sd,
        k=20,
        m=80,
        lag=10,
        pilot_steps=100,
        pilot_burn=30,
        safety_cap=1000,
    )
    return spec, meta


def _normal_lpdf(x: jax.Array, mu: float, sigma: jax.Array | float) -> jax.Array:
    return -0.5 * jnp.log(2.0 * jnp.pi) - jnp.log(sigma) - 0.5 * ((x - mu) / sigma) ** 2


def _weibull_log_scale_lpdf(log_s: jax.Array, k: float = 2.0, lam: float = 1.0) -> jax.Array:
    s = jnp.exp(log_s)
    return jnp.log(k) - k * jnp.log(lam) + k * log_s - (s / lam) ** k


def _gamma_log_param_lpdf(log_x: jax.Array, shape: float, rate: float) -> jax.Array:
    x = jnp.exp(log_x)
    return shape * jnp.log(rate) - gammaln(shape) + shape * log_x - rate * x


def _make_linespots_target(non_centered: bool, seed: int) -> tuple[TargetSpec, dict[str, Any]]:
    """Real-world Linespots mauroc4 Hierarchical Beta GLMM (N=480, 32 Projects, 8 Languages, d=47)."""
    csv_path = DATA_DIR / "full_evaluation.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if float(r["FixCount"]) > 0.0:
                rows.append(r)

    y_np = np.clip(np.array([float(r["AUROC"]) for r in rows], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    alg_np = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in rows], dtype=np.float64)
    loc_raw = np.array([float(r["LOC"]) for r in rows], dtype=np.float64)
    fix_raw = np.array([float(r["FixCount"]) for r in rows], dtype=np.float64)
    loc_z = (loc_raw - loc_raw.mean()) / (loc_raw.std() + 1e-12)
    fix_z = (fix_raw - fix_raw.mean()) / (fix_raw.std() + 1e-12)

    projects = sorted({r["Project"] for r in rows})
    languages = sorted({r["language"] for r in rows})
    proj_map = {p: i for i, p in enumerate(projects)}
    lang_map = {l: i for i, l in enumerate(languages)}
    proj_idx = jnp.asarray([proj_map[r["Project"]] for r in rows], dtype=jnp.int32)
    lang_idx = jnp.asarray([lang_map[r["language"]] for r in rows], dtype=jnp.int32)

    J_proj = len(projects)  # 32
    J_lang = len(languages)  # 8
    dim = 4 + J_proj + J_lang + 3  # 47
    assert len(rows) == 480 and J_proj == 32 and J_lang == 8 and dim == 47

    y_j = jnp.asarray(y_np, dtype=jnp.float64)
    log_y = jnp.log(y_j)
    log_1my = jnp.log1p(-y_j)
    alg_j = jnp.asarray(alg_np, dtype=jnp.float64)
    loc_j = jnp.asarray(loc_z, dtype=jnp.float64)
    fix_j = jnp.asarray(fix_z, dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        b0, b_alg, b_loc, b_fix = theta[0], theta[1], theta[2], theta[3]
        raw_proj = theta[4 : 4 + J_proj]
        raw_lang = theta[4 + J_proj : 4 + J_proj + J_lang]
        log_sp = theta[4 + J_proj + J_lang]
        log_sl = theta[5 + J_proj + J_lang]
        log_phi = theta[6 + J_proj + J_lang]

        sp = jnp.exp(log_sp)
        sl = jnp.exp(log_sl)
        phi = jnp.exp(log_phi)

        lp = (
            _normal_lpdf(b0, -2.0, 1.0)
            + _normal_lpdf(b_alg, 0.0, 0.25)
            + _normal_lpdf(b_loc, 0.0, 0.25)
            + _normal_lpdf(b_fix, 0.0, 0.25)
            + _weibull_log_scale_lpdf(log_sp, k=2.0, lam=1.0)
            + _weibull_log_scale_lpdf(log_sl, k=2.0, lam=1.0)
            + _gamma_log_param_lpdf(log_phi, shape=6.25, rate=0.125)
        )
        if non_centered:
            lp = lp + jnp.sum(_normal_lpdf(raw_proj, 0.0, 1.0))
            lp = lp + jnp.sum(_normal_lpdf(raw_lang, 0.0, 1.0))
            u_proj = sp * raw_proj
            u_lang = sl * raw_lang
        else:
            lp = lp + jnp.sum(_normal_lpdf(raw_proj, 0.0, sp))
            lp = lp + jnp.sum(_normal_lpdf(raw_lang, 0.0, sl))
            u_proj = raw_proj
            u_lang = raw_lang

        eta = b0 + b_alg * alg_j + b_loc * loc_j + b_fix * fix_j + u_proj[proj_idx] + u_lang[lang_idx]
        mu = jnp.clip(jax.nn.sigmoid(eta), 1e-7, 1.0 - 1e-7)
        a = mu * phi
        b = (1.0 - mu) * phi
        ll = jnp.sum(gammaln(phi) - gammaln(a) - gammaln(b) + (a - 1.0) * log_y + (b - 1.0) * log_1my)
        return lp + ll

    ref_nuts = run_blackjax_nuts(
        log_prob, dim, jax.random.PRNGKey(seed),
        n_warmup=1200, n_samples=2000, n_chains=4, init_scale=0.1,
    )
    draws = ref_nuts["draws"]
    ref_mean = np.mean(draws, axis=0)
    ref_sd = np.std(draws, axis=0, ddof=1)
    cov_ref = np.cov(draws, rowvar=False)
    eigs = np.linalg.eigvalsh(cov_ref)
    cond_num = float(np.max(eigs) / max(np.min(eigs), 1e-15))

    param_tag = "non_centered" if non_centered else "centered"
    meta = {
        "n_obs": len(rows),
        "J_proj": J_proj,
        "J_lang": J_lang,
        "dim": dim,
        "parameterization": param_tag,
        "posterior_cond_num": cond_num,
        "ref_nuts_max_rhat": float(ref_nuts["max_rhat"]),
        "ref_nuts_min_ess": float(ref_nuts["min_ess"]),
        "ref_nuts_divergences": int(ref_nuts["divergences"]),
    }
    spec = TargetSpec(
        name="linespots_ncp_47d" if non_centered else "linespots_cp_47d",
        label="Linespots Beta GLMM (NCP, d=47)" if non_centered else "Linespots Beta GLMM (CP, d=47)",
        dim=dim,
        log_prob=log_prob,
        true_mean=ref_mean,
        true_sd=ref_sd,
        k=20,
        m=80,
        lag=10,
        pilot_steps=120,
        pilot_burn=40,
        safety_cap=1000,
    )
    return spec, meta


def _run_biased_short_chain_hmc(
    log_prob: Callable[[jax.Array], jax.Array],
    pilot: PilotParams,
    cfg: KernelConfig,
    key: jax.Array,
    n_replicates: int,
    k: int,
    m: int,
) -> tuple[np.ndarray, int]:
    """Run R independent uncorrected short-chain HMC replicates from pilot's pi_0.

    Computes the exact uncorrected MCMC average (1/(m-k+1)) sum_{t=k}^m X_t using the
    identical frozen kernel and initial law pi_0 as CE-HMC, isolating the effect of
    Glynn-Rhee bias correction.
    """
    dim = pilot.mu_0.shape[0]
    total_steps = m

    def _one_chain(rk: jax.Array):
        k_init, k_loop = jax.random.split(rk)
        x0 = pilot.mu_0 + pilot.init_scale * (
            pilot.chol @ jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        )
        lp0, g0 = jax.value_and_grad(log_prob)(x0)
        lp0 = jnp.where(jnp.isfinite(lp0), lp0, -jnp.inf)
        g0 = jnp.where(jnp.all(jnp.isfinite(g0)), g0, jnp.zeros_like(g0))

        def _body(carry, k_step):
            xc, lpc, gc, grc = carry
            xn, lpn, gn, gs = step_single(log_prob, k_step, xc, lpc, gc, pilot, cfg)
            return (xn, lpn, gn, grc + gs), xn

        (_, _, _, gr_end), xs = jax.lax.scan(
            _body, (x0, lp0, g0, jnp.array(1, dtype=jnp.int32)), jax.random.split(k_loop, total_steps)
        )
        # xs[0] is X_1, ..., xs[m-1] is X_m
        xs_full = jnp.concatenate([x0[None, :], xs], axis=0)
        return jnp.mean(xs_full[k : m + 1], axis=0), gr_end

    keys = jax.random.split(key, n_replicates)
    ests, grads = jax.jit(jax.vmap(_one_chain))(keys)
    return np.asarray(ests, dtype=np.float64), float(np.mean(np.asarray(grads)))


def _run_biased_short_chain_nuts(
    log_prob: Callable[[jax.Array], jax.Array],
    pilot: PilotParams,
    key: jax.Array,
    n_replicates: int,
    n_warmup: int = 10,
    n_samples: int = 15,
) -> tuple[np.ndarray, int]:
    """Run R independent short-warmup BlackJAX NUTS chains from pilot's pi_0.

    Counts actual leapfrog gradient evaluations across both warmup and sampling.
    """
    import blackjax

    dim = pilot.mu_0.shape[0]
    warmup = blackjax.window_adaptation(blackjax.nuts, log_prob)

    def _one_chain(rk: jax.Array):
        k_init, k_warm, k_run = jax.random.split(rk, 3)
        pos0 = pilot.mu_0 + pilot.init_scale * (
            pilot.chol @ jax.random.normal(k_init, (dim,), dtype=jnp.float64)
        )
        (state, params), adapt_info = warmup.run(k_warm, pos0, num_steps=n_warmup)
        warm_steps = jnp.sum(adapt_info.info.num_integration_steps)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, ks):
            st_n, info = kernel(ks, st)
            return st_n, (st_n.position, info.num_integration_steps)

        _, (pos_seq, steps_seq) = jax.lax.scan(_step, state, jax.random.split(k_run, n_samples))
        return jnp.mean(pos_seq, axis=0), warm_steps + jnp.sum(steps_seq) + 1

    vmapped = jax.jit(jax.vmap(_one_chain))
    all_ests = []
    all_grads = []
    keys = jax.random.split(key, n_replicates)
    chunk = 64
    for start in range(0, n_replicates, chunk):
        e_c, g_c = vmapped(keys[start : start + chunk])
        all_ests.append(np.asarray(e_c, dtype=np.float64))
        all_grads.append(np.asarray(g_c, dtype=np.int64))
    return np.concatenate(all_ests, axis=0), float(np.mean(np.concatenate(all_grads)))


def _std_rmse(est: np.ndarray, true_mean: np.ndarray, true_sd: np.ndarray) -> float:
    """Standardized RMSE: sqrt(mean_j ((est_j - mu_j) / sd_j)^2)."""
    z = (est - true_mean) / np.maximum(true_sd, 1e-8)
    return float(np.sqrt(np.mean(z**2)))


def _censored_quantile_flags(taus: np.ndarray, met: np.ndarray, p: float) -> tuple[bool, bool]:
    """Return (uses_censored_upper, strictly_above_cap) for percentile p in [0, 100].

    Under linear interpolation on sorted order statistics 0..n-1 with n_met uncensored
    values (all < cap) followed by n - n_met censored values (all == cap):
      - uses_censored_upper: ceil((p/100)*(n-1)) >= n_met
      - strictly_above_cap:  floor((p/100)*(n-1)) >= n_met
    """
    n = len(taus)
    n_met = int(np.sum(met))
    idx = (p / 100.0) * (n - 1)
    return (math.ceil(idx) >= n_met), (math.floor(idx) >= n_met)


def _paired_variance_summary(
    est_plain: np.ndarray,
    est_stein: np.ndarray,
    true_sd: np.ndarray,
    seed: int = 202612,
    n_boot: int = 2000,
) -> dict[str, float]:
    """Paired coordinatewise standardized sample variance comparison on identical paths."""
    sd_safe = np.maximum(true_sd[None, :], 1e-8)
    z_p = est_plain / sd_safe
    z_s = est_stein / sd_safe
    var_p = float(np.mean(np.var(z_p, axis=0, ddof=1)))
    var_s = float(np.mean(np.var(z_s, axis=0, ddof=1)))
    ratio = var_s / max(var_p, 1e-15)
    red = var_p / max(var_s, 1e-15)

    rng = np.random.default_rng(seed)
    n = est_plain.shape[0]
    ratios = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vp = float(np.mean(np.var(z_p[idx], axis=0, ddof=1)))
        vs = float(np.mean(np.var(z_s[idx], axis=0, ddof=1)))
        ratios[b] = vs / max(vp, 1e-15)
    ci_lo, ci_hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "plain_rep_var_std": var_p,
        "stein_rep_var_std": var_s,
        "var_ratio_stein_over_plain": ratio,
        "var_ratio_ci95_lo": float(ci_lo),
        "var_ratio_ci95_hi": float(ci_hi),
        "var_reduction_plain_over_stein": red,
    }


def run_experiment_1(targets: list[TargetSpec], n_replicates: int = 64):
    """Multi-target benchmark comparing CE-HMC (L=1, L-lag), Iso-CHMC, and HJ19."""
    summary_rows: list[dict[str, Any]] = []
    tau_rows: list[dict[str, Any]] = []
    paired_stein_diag: dict[str, Any] = {}

    methods = [
        ("CE-HMC (L=1)", True, True, 1),
        ("CE-HMC (L-lag)", True, True, None),  # uses target.lag
        ("Iso-CHMC", False, True, 1),
        ("HJ19 (HMC+RWMH)", False, False, 1),
    ]

    for t_idx, target in enumerate(targets):
        print(f"\n[Exp 1] Target: {target.label} (d={target.dim})")
        # Fit one frozen preconditioned pilot and one frozen isotropic pilot
        k_p1, k_p2 = jax.random.split(jax.random.PRNGKey(1000 + t_idx))
        n_warm = max(60, target.pilot_steps)
        n_post = max(50, target.pilot_steps - target.pilot_burn)
        pilot_pre_samples, pilot_pre_base_grads = run_pilot_samples(
            target.log_prob, target.dim, k_p1, n_chains=4, n_warm=n_warm, n_post=n_post
        )
        pilot_pre = build_pilot_from_samples(
            target.log_prob,
            pilot_pre_samples,
            k_p2,
            base_pilot_grads=pilot_pre_base_grads,
            dim=target.dim,
            precondition=True,
        )
        pilot_iso = run_pilot(
            target.log_prob,
            target.dim,
            jax.random.PRNGKey(2000 + t_idx),
            n_chains=4,
            n_steps=target.pilot_steps,
            n_burn=target.pilot_burn,
            precondition=False,
        )

        plain_llag_est: np.ndarray | None = None
        plain_llag_taus: np.ndarray | None = None

        for m_idx, (m_name, use_pre, use_mala, fixed_lag) in enumerate(methods):
            pilot = pilot_pre if use_pre else pilot_iso
            lag = target.lag if fixed_lag is None else fixed_lag
            cfg = KernelConfig(
                hmc_steps=5,
                randomize_steps=True,
                p_hmc=0.50,
                p_big_mala=0.35,
                use_mala_drift=use_mala,
            )

            t0 = time.perf_counter()
            res = run_unbiased_hmc_batch(
                target.log_prob,
                pilot,
                cfg,
                jax.random.PRNGKey(3000 + 100 * t_idx + m_idx),
                n_replicates=n_replicates,
                k=target.k,
                m=target.m,
                lag=lag,
                safety_cap=target.safety_cap,
            )
            res.est_mean.block_until_ready()
            wall_s = time.perf_counter() - t0

            taus = np.asarray(res.tau, dtype=np.float64)
            grads = np.asarray(res.grad_evals, dtype=np.float64)
            met = np.asarray(res.met, dtype=bool)
            est_m = np.asarray(res.est_mean, dtype=np.float64)
            if m_name == "CE-HMC (L-lag)":
                plain_llag_est = est_m
                plain_llag_taus = taus

            met_rate = float(np.mean(met))
            mean_est = np.mean(est_m, axis=0)
            se_est = np.std(est_m, axis=0, ddof=1) / math.sqrt(n_replicates)
            rmse_std = _std_rmse(mean_est, target.true_mean, target.true_sd)
            sd_safe = np.maximum(target.true_sd[None, :], 1e-8)
            rep_mse = float(np.mean(((est_m - target.true_mean[None, :]) / sd_safe) ** 2))
            rep_var_std = float(np.mean(np.var(est_m / sd_safe, axis=0, ddof=1)))
            mean_grads = float(np.mean(grads))
            amort_grads = mean_grads + float(pilot.pilot_grad_evals) / float(n_replicates)
            var_cost = mean_grads * rep_mse
            max_z = float(np.max(np.abs(mean_est - target.true_mean) / np.maximum(se_est, 1e-12)))

            t50_c, t50_hi = _censored_quantile_flags(taus, met, 50.0)
            t90_c, t90_hi = _censored_quantile_flags(taus, met, 90.0)
            t99_c, t99_hi = _censored_quantile_flags(taus, met, 99.0)

            row = {
                "target": target.name,
                "target_label": target.label,
                "dim": int(target.dim),
                "method": m_name,
                "lag": int(lag),
                "n_replicates": int(n_replicates),
                "safety_cap": int(target.safety_cap),
                "n_met": int(np.sum(met)),
                "tau_50": float(np.percentile(taus, 50)),
                "tau_90": float(np.percentile(taus, 90)),
                "tau_99": float(np.percentile(taus, 99)),
                "tau_50_censored": int(t50_c),
                "tau_90_censored": int(t90_c),
                "tau_99_censored": int(t99_c),
                "tau_50_above_cap": int(t50_hi),
                "tau_90_above_cap": int(t90_hi),
                "tau_99_above_cap": int(t99_hi),
                "tau_mean": float(np.mean(taus)),
                "met_rate": met_rate,
                "mean_grad_evals": mean_grads,
                "pilot_grad_evals": int(pilot.pilot_grad_evals),
                "amortized_grad_evals": amort_grads,
                "rmse_std": rmse_std,
                "rep_mse_std": rep_mse,
                "rep_var_std": rep_var_std,
                "var_cost_product": var_cost,
                "max_z": max_z,
                "wall_s": float(wall_s),
            }
            summary_rows.append(row)

            for r_i in range(n_replicates):
                tau_rows.append(
                    {
                        "target": target.name,
                        "target_label": target.label,
                        "method": m_name,
                        "replicate": int(r_i),
                        "tau": int(taus[r_i]),
                        "grad_evals": int(grads[r_i]),
                        "met": int(met[r_i]),
                    }
                )

            print(
                f"  {m_name:26s} | met={met_rate*100:5.1f}% | "
                f"tau50={row['tau_50']:6.1f} tau90={row['tau_90']:6.1f} tau99={row['tau_99']:6.1f} | "
                f"grads={mean_grads:7.0f} | stdRMSE={rmse_std:.4f} | max|z|={max_z:.2f}",
                flush=True,
            )

        # Frontier 1a: QTM-CE-HMC on curved valley target (rosenbrock_10d)
        if target.name == "rosenbrock_10d":
            tmap, lp_u, pilot_u, _ = run_qtm_pilot(
                target.log_prob,
                target.dim,
                jax.random.PRNGKey(3500 + t_idx),
                n_chains=4,
                n_steps=target.pilot_steps,
                n_burn=target.pilot_burn,
            )
            cfg_qtm = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35, use_mala_drift=True)
            for q_idx, (q_name, q_lag) in enumerate([("QTM-CE-HMC (L=1)", 1), ("QTM-CE-HMC (L-lag)", target.lag)]):
                t0 = time.perf_counter()
                res_q = run_unbiased_hmc_batch_functional(
                    lp_u,
                    lambda u, g, tm=tmap: qtm_forward(tm, u),
                    pilot_u,
                    cfg_qtm,
                    jax.random.PRNGKey(3600 + 10 * t_idx + q_idx),
                    n_replicates=n_replicates,
                    k=target.k,
                    m=target.m,
                    lag=q_lag,
                    safety_cap=target.safety_cap,
                )
                res_q.est.block_until_ready()
                wall_s = time.perf_counter() - t0
                taus = np.asarray(res_q.tau, dtype=np.float64)
                grads = np.asarray(res_q.grad_evals, dtype=np.float64)
                met = np.asarray(res_q.met, dtype=bool)
                est_m = np.asarray(res_q.est, dtype=np.float64)
                met_rate = float(np.mean(met))
                mean_est = np.mean(est_m, axis=0)
                se_est = np.std(est_m, axis=0, ddof=1) / math.sqrt(n_replicates)
                rmse_std = _std_rmse(mean_est, target.true_mean, target.true_sd)
                sd_safe = np.maximum(target.true_sd[None, :], 1e-8)
                rep_mse = float(np.mean(((est_m - target.true_mean[None, :]) / sd_safe) ** 2))
                rep_var_std = float(np.mean(np.var(est_m / sd_safe, axis=0, ddof=1)))
                mean_grads = float(np.mean(grads))
                amort_grads = mean_grads + float(pilot_u.pilot_grad_evals) / float(n_replicates)
                max_z = float(np.max(np.abs(mean_est - target.true_mean) / np.maximum(se_est, 1e-12)))
                t50_c, t50_hi = _censored_quantile_flags(taus, met, 50.0)
                t90_c, t90_hi = _censored_quantile_flags(taus, met, 90.0)
                t99_c, t99_hi = _censored_quantile_flags(taus, met, 99.0)
                row = {
                    "target": target.name,
                    "target_label": target.label,
                    "dim": int(target.dim),
                    "method": q_name,
                    "lag": int(q_lag),
                    "n_replicates": int(n_replicates),
                    "safety_cap": int(target.safety_cap),
                    "n_met": int(np.sum(met)),
                    "tau_50": float(np.percentile(taus, 50)),
                    "tau_90": float(np.percentile(taus, 90)),
                    "tau_99": float(np.percentile(taus, 99)),
                    "tau_50_censored": int(t50_c),
                    "tau_90_censored": int(t90_c),
                    "tau_99_censored": int(t99_c),
                    "tau_50_above_cap": int(t50_hi),
                    "tau_90_above_cap": int(t90_hi),
                    "tau_99_above_cap": int(t99_hi),
                    "tau_mean": float(np.mean(taus)),
                    "met_rate": met_rate,
                    "mean_grad_evals": mean_grads,
                    "pilot_grad_evals": int(pilot_u.pilot_grad_evals),
                    "amortized_grad_evals": amort_grads,
                    "rmse_std": rmse_std,
                    "rep_mse_std": rep_mse,
                    "rep_var_std": rep_var_std,
                    "var_cost_product": mean_grads * rep_mse,
                    "max_z": max_z,
                    "wall_s": float(wall_s),
                }
                summary_rows.append(row)
                for r_i in range(n_replicates):
                    tau_rows.append(
                        {
                            "target": target.name,
                            "target_label": target.label,
                            "method": q_name,
                            "replicate": int(r_i),
                            "tau": int(taus[r_i]),
                            "grad_evals": int(grads[r_i]),
                            "met": int(met[r_i]),
                        }
                    )
                print(
                    f"  {q_name:26s} | met={met_rate*100:5.1f}% | "
                    f"tau50={row['tau_50']:6.1f} tau90={row['tau_90']:6.1f} tau99={row['tau_99']:6.1f} | "
                    f"grads={mean_grads:7.0f} | stdRMSE={rmse_std:.4f} | max|z|={max_z:.2f}",
                    flush=True,
                )

        # Frontier 2 optional zero-cost-rollout degree-1 Stein CV on smooth hierarchical GLMMs (Linespots)
        # Applied to the EXACT SAME frozen pilot and IDENTICAL Phase-2 rollout paths as CE-HMC (L-lag)
        if target.name.startswith("linespots_"):
            C_deg1 = fit_stein_cv_matrix(target.log_prob, lambda x: x, pilot_pre_samples, degree=1, ridge=0.25)
            stein_pilot_grads = int(pilot_pre.pilot_grad_evals) + int(pilot_pre_samples.shape[0])
            cfg_cv = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35, use_mala_drift=True)
            t0 = time.perf_counter()
            res_cv = run_unbiased_hmc_batch_functional(
                target.log_prob,
                lambda x, g, C=C_deg1: x - C @ g,
                pilot_pre,
                cfg_cv,
                jax.random.PRNGKey(3000 + 100 * t_idx + 1),  # IDENTICAL rollout key to CE-HMC (L-lag)
                n_replicates=n_replicates,
                k=target.k,
                m=target.m,
                lag=target.lag,
                safety_cap=target.safety_cap,
            )
            res_cv.est.block_until_ready()
            wall_s = time.perf_counter() - t0
            taus = np.asarray(res_cv.tau, dtype=np.float64)
            grads = np.asarray(res_cv.grad_evals, dtype=np.float64)
            met = np.asarray(res_cv.met, dtype=bool)
            est_m = np.asarray(res_cv.est, dtype=np.float64)
            assert plain_llag_taus is not None and np.array_equal(plain_llag_taus, taus), (
                "Paired Stein CV paths must match CE-HMC (L-lag) trajectories identically"
            )
            assert plain_llag_est is not None
            paired_stein_diag[target.name] = _paired_variance_summary(
                plain_llag_est, est_m, target.true_sd, seed=202612 + t_idx
            )

            met_rate = float(np.mean(met))
            mean_est = np.mean(est_m, axis=0)
            se_est = np.std(est_m, axis=0, ddof=1) / math.sqrt(n_replicates)
            rmse_std = _std_rmse(mean_est, target.true_mean, target.true_sd)
            sd_safe = np.maximum(target.true_sd[None, :], 1e-8)
            rep_mse = float(np.mean(((est_m - target.true_mean[None, :]) / sd_safe) ** 2))
            rep_var_std = float(np.mean(np.var(est_m / sd_safe, axis=0, ddof=1)))
            mean_grads = float(np.mean(grads))
            amort_grads = mean_grads + float(stein_pilot_grads) / float(n_replicates)
            max_z = float(np.max(np.abs(mean_est - target.true_mean) / np.maximum(se_est, 1e-12)))
            t50_c, t50_hi = _censored_quantile_flags(taus, met, 50.0)
            t90_c, t90_hi = _censored_quantile_flags(taus, met, 90.0)
            t99_c, t99_hi = _censored_quantile_flags(taus, met, 99.0)
            cv_name = "CE-HMC (L-lag) + Stein CV"
            row = {
                "target": target.name,
                "target_label": target.label,
                "dim": int(target.dim),
                "method": cv_name,
                "lag": int(target.lag),
                "n_replicates": int(n_replicates),
                "safety_cap": int(target.safety_cap),
                "n_met": int(np.sum(met)),
                "tau_50": float(np.percentile(taus, 50)),
                "tau_90": float(np.percentile(taus, 90)),
                "tau_99": float(np.percentile(taus, 99)),
                "tau_50_censored": int(t50_c),
                "tau_90_censored": int(t90_c),
                "tau_99_censored": int(t99_c),
                "tau_50_above_cap": int(t50_hi),
                "tau_90_above_cap": int(t90_hi),
                "tau_99_above_cap": int(t99_hi),
                "tau_mean": float(np.mean(taus)),
                "met_rate": met_rate,
                "mean_grad_evals": mean_grads,
                "pilot_grad_evals": stein_pilot_grads,
                "amortized_grad_evals": amort_grads,
                "rmse_std": rmse_std,
                "rep_mse_std": rep_mse,
                "rep_var_std": rep_var_std,
                "var_cost_product": mean_grads * rep_mse,
                "max_z": max_z,
                "wall_s": float(wall_s),
            }
            summary_rows.append(row)
            for r_i in range(n_replicates):
                tau_rows.append(
                    {
                        "target": target.name,
                        "target_label": target.label,
                        "method": cv_name,
                        "replicate": int(r_i),
                        "tau": int(taus[r_i]),
                        "grad_evals": int(grads[r_i]),
                        "met": int(met[r_i]),
                    }
                )
            pdiag = paired_stein_diag[target.name]
            print(
                f"  {cv_name:26s} | met={met_rate*100:5.1f}% | "
                f"tau50={row['tau_50']:6.1f} tau90={row['tau_90']:6.1f} tau99={row['tau_99']:6.1f} | "
                f"grads={mean_grads:7.0f} | stdRMSE={rmse_std:.4f} | "
                f"var_ratio={pdiag['var_ratio_stein_over_plain']:.3f} "
                f"[{pdiag['var_ratio_ci95_lo']:.3f}, {pdiag['var_ratio_ci95_hi']:.3f}] | max|z|={max_z:.2f}",
                flush=True,
            )

    return summary_rows, tau_rows, paired_stein_diag


def run_experiment_2(targets_for_scaling: list[TargetSpec], r_max: int = 512):
    """RMSE vs replicate count R: O(1/sqrt(R)) decay vs biased parallel plateau.

    All samplers start from the identical shifted initial distribution
    pi_0^{shift} = N(mu_0 + 2.5 * sd_0, 0.2^2 Sigma_0) and run a short per-replicate
    window (k=3, m=18), directly isolating Glynn-Rhee bias elimination.
    """
    r_grid = [4, 8, 16, 32, 64, 128, 256, 512]
    r_grid = [r for r in r_grid if r <= r_max]
    n_boot = 40
    rng = np.random.default_rng(20261206)

    rows: list[dict[str, Any]] = []
    for t_idx, target in enumerate(targets_for_scaling):
        print(f"\n[Exp 2] Parallel scaling (R_max={r_max}) on {target.label}")
        pilot_base = run_pilot(
            target.log_prob,
            target.dim,
            jax.random.PRNGKey(5000 + t_idx),
            n_chains=4,
            n_steps=target.pilot_steps,
            n_burn=target.pilot_burn,
            precondition=True,
        )
        # Apply a realistic initialization offset (+2.5 posterior SDs) to pi_0
        diag_sd = jnp.sqrt(jnp.sum(pilot_base.chol**2, axis=1))
        pilot = pilot_base._replace(mu_0=pilot_base.mu_0 + 2.5 * diag_sd)
        cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35)

        k_short, m_short, lag_short = 3, 18, 6

        res_l1 = run_unbiased_hmc_batch(
            target.log_prob, pilot, cfg, jax.random.PRNGKey(6000 + t_idx),
            n_replicates=r_max, k=k_short, m=m_short, lag=1, safety_cap=target.safety_cap,
        )
        res_ll = run_unbiased_hmc_batch(
            target.log_prob, pilot, cfg, jax.random.PRNGKey(6100 + t_idx),
            n_replicates=r_max, k=k_short, m=m_short, lag=lag_short, safety_cap=target.safety_cap,
        )
        # Uncorrected short-chain HMC on the exact same (k_short, m_short) window and pi_0
        biased_hmc, biased_hmc_grads = _run_biased_short_chain_hmc(
            target.log_prob, pilot, cfg, jax.random.PRNGKey(6200 + t_idx),
            n_replicates=r_max, k=k_short, m=m_short,
        )
        # Biased short-chain BlackJAX NUTS (short warmup=8, samples=15) from the same pi_0
        biased_nuts, biased_nuts_grads = _run_biased_short_chain_nuts(
            target.log_prob, pilot, jax.random.PRNGKey(6300 + t_idx),
            n_replicates=r_max, n_warmup=8, n_samples=15,
        )

        assert bool(jnp.all(res_l1.met)), f"Scaling L=1 did not reach 100% coalescence on {target.name}"
        assert bool(jnp.all(res_ll.met)), f"Scaling L-lag did not reach 100% coalescence on {target.name}"

        method_pools = [
            (
                "CE-HMC (L=1)",
                np.asarray(res_l1.est_mean),
                float(np.mean(res_l1.grad_evals)),
                float(np.mean(res_l1.met)),
                int(np.max(res_l1.tau)),
            ),
            (
                "CE-HMC (L-lag)",
                np.asarray(res_ll.est_mean),
                float(np.mean(res_ll.grad_evals)),
                float(np.mean(res_ll.met)),
                int(np.max(res_ll.tau)),
            ),
            ("Biased Short-Chain HMC", biased_hmc, float(biased_hmc_grads), 1.0, 0),
            ("Biased Short-Chain NUTS", biased_nuts, float(biased_nuts_grads), 1.0, 0),
        ]

        for m_name, pool, avg_grads, met_rate_pool, max_tau_pool in method_pools:
            for R in r_grid:
                rmses = []
                mses = []
                for _ in range(n_boot):
                    # Consistent bootstrap resampling with replacement across all R
                    idx = rng.choice(r_max, size=R, replace=True)
                    avg = np.mean(pool[idx], axis=0)
                    err = _std_rmse(avg, target.true_mean, target.true_sd)
                    rmses.append(err)
                    mses.append(err**2)
                rmses_arr = np.asarray(rmses, dtype=np.float64)
                mses_arr = np.asarray(mses, dtype=np.float64)
                rows.append(
                    {
                        "target": target.name,
                        "target_label": target.label,
                        "method": m_name,
                        "R": int(R),
                        "rmse_mean": float(np.mean(rmses_arr)),
                        "rmse_sd": float(np.std(rmses_arr, ddof=1)),
                        "mse_mean": float(np.mean(mses_arr)),
                        "rmse_of_mse": float(math.sqrt(float(np.mean(mses_arr)))),
                        "mean_grad_evals_per_rep": avg_grads,
                        "met_rate": met_rate_pool,
                        "max_tau": max_tau_pool,
                        "safety_cap": int(target.safety_cap),
                    }
                )
            r4 = [r["rmse_mean"] for r in rows if r["target"] == target.name and r["method"] == m_name and r["R"] == 4][0]
            r512 = [r["rmse_mean"] for r in rows if r["target"] == target.name and r["method"] == m_name and r["R"] == r_grid[-1]][0]
            print(f"  {m_name:24s} | RMSE(R=4)={r4:.4f} -> RMSE(R={r_grid[-1]})={r512:.4f} (ratio={r4/max(r512,1e-9):.2f}x)")

    return rows


def run_experiment_3(n_replicates: int = 48):
    """Honest failure-mode sweep: 2D symmetric bimodal Gaussian mixture vs separation delta.

    Uses an overdispersed symmetric initial law pi_0 = N(0, (delta^2 + 1) I_2) with
    local within-mode scale chol = I_2 so pairs start in opposite modes with probability
    1/2, exposing the exponential barrier-crossing explosion of meeting times tau.
    """
    deltas = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    rows: list[dict[str, Any]] = []
    print("\n[Exp 3] Multimodal failure-mode sweep (2D Gaussian mixture)")
    for i, delta in enumerate(deltas):
        m1 = jnp.array([-delta, -delta], dtype=jnp.float64)
        m2 = jnp.array([delta, delta], dtype=jnp.float64)

        def log_prob(x: jax.Array, m1=m1, m2=m2) -> jax.Array:
            lp1 = -0.5 * jnp.sum((x - m1) ** 2)
            lp2 = -0.5 * jnp.sum((x - m2) ** 2)
            return jnp.logaddexp(lp1, lp2) - jnp.log(2.0)

        pilot = PilotParams(
            mu_0=jnp.zeros(2, dtype=jnp.float64),
            chol=jnp.eye(2, dtype=jnp.float64),
            chol_inv=jnp.eye(2, dtype=jnp.float64),
            init_scale=jnp.array(math.sqrt(delta**2 + 1.0), dtype=jnp.float64),
            hmc_eps=jnp.array(0.35, dtype=jnp.float64),
            sigma_small=jnp.array(0.35, dtype=jnp.float64),
            sigma_big=jnp.array(0.95, dtype=jnp.float64),
            pilot_grad_evals=0,
        )
        cfg = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35)
        batch_key = jax.random.PRNGKey(8100 + i)
        cap_multi = 2000
        res = run_unbiased_hmc_batch(
            log_prob, pilot, cfg, batch_key,
            n_replicates=n_replicates, k=20, m=80, lag=1, safety_cap=cap_multi,
        )
        taus = np.asarray(res.tau, dtype=np.float64)
        met = np.asarray(res.met, dtype=bool)

        # Exact initial-mode Voronoi assignment: sign(x0[0] + x0[1]) == sign(y0[0] + y0[1])
        pair_keys = jax.random.split(batch_key, n_replicates)
        same_mode_mask = np.zeros(n_replicates, dtype=bool)
        for r_i in range(n_replicates):
            k_x0, k_y0, _, _ = jax.random.split(pair_keys[r_i], 4)
            x0 = pilot.mu_0 + pilot.init_scale * (pilot.chol @ jax.random.normal(k_x0, (2,), dtype=jnp.float64))
            y0 = pilot.mu_0 + pilot.init_scale * (pilot.chol @ jax.random.normal(k_y0, (2,), dtype=jnp.float64))
            same_mode_mask[r_i] = (float(x0[0] + x0[1]) >= 0.0) == (float(y0[0] + y0[1]) >= 0.0)

        opp_mode_mask = ~same_mode_mask
        same_taus = taus[same_mode_mask]
        same_met = met[same_mode_mask]
        opp_taus = taus[opp_mode_mask]
        opp_met = met[opp_mode_mask]

        t50_c, t50_hi = _censored_quantile_flags(taus, met, 50.0)
        t90_c, t90_hi = _censored_quantile_flags(taus, met, 90.0)
        row = {
            "delta": float(delta),
            "mode_distance": float(2.0 * math.sqrt(2.0) * delta),
            "safety_cap": cap_multi,
            "tau_50": float(np.percentile(taus, 50)),
            "tau_90": float(np.percentile(taus, 90)),
            "tau_50_censored": int(t50_c),
            "tau_90_censored": int(t90_c),
            "tau_50_above_cap": int(t50_hi),
            "tau_90_above_cap": int(t90_hi),
            "tau_mean_capped": float(np.mean(taus)),
            "met_rate": float(np.mean(met)),
            "n_met": int(np.sum(met)),
            "n_replicates": int(n_replicates),
            "n_same_mode": int(np.sum(same_mode_mask)),
            "n_same_met": int(np.sum(same_met)),
            "tau_50_same": float(np.percentile(same_taus, 50)) if len(same_taus) > 0 else float("nan"),
            "n_opp_mode": int(np.sum(opp_mode_mask)),
            "n_opp_met": int(np.sum(opp_met)),
            "tau_50_opp": float(np.percentile(opp_taus, 50)) if len(opp_taus) > 0 else float("nan"),
            "tau_opp_met_min": int(np.min(opp_taus[opp_met])) if np.any(opp_met) else -1,
        }
        rows.append(row)
        print(
            f"  delta={delta:.1f} (dist={row['mode_distance']:.2f}) | "
            f"met={row['met_rate']*100:5.1f}% ({row['n_met']}/{n_replicates}) | "
            f"same={row['n_same_met']}/{row['n_same_mode']} (med={row['tau_50_same']:.1f}) | "
            f"opp={row['n_opp_met']}/{row['n_opp_mode']} (min_met={row['tau_opp_met_min']}) | "
            f"tau50={row['tau_50']:6.1f} | tau90={row['tau_90']:6.1f}"
        )
    return rows


def _make_permuted_rosenbrock_10d(perm_order: np.ndarray) -> tuple[Callable[[jax.Array], jax.Array], np.ndarray, np.ndarray]:
    dim = 10
    sig2 = 0.25
    inv_order = np.argsort(perm_order).astype(np.int32)
    inv_j = jnp.asarray(inv_order, dtype=jnp.int32)

    def log_prob(x: jax.Array) -> jax.Array:
        xo = x[inv_j]
        return -0.5 * jnp.sum((xo[0::2] - 1.0) ** 2) - 0.5 * jnp.sum(((xo[1::2] - xo[0::2] ** 2) / sig2) ** 2)

    true_mean_o = np.empty(dim, dtype=np.float64)
    true_sd_o = np.empty(dim, dtype=np.float64)
    true_mean_o[0::2] = 1.0
    true_mean_o[1::2] = 2.0
    true_sd_o[0::2] = 1.0
    true_sd_o[1::2] = math.sqrt(6.0 + sig2**2)
    return log_prob, true_mean_o[perm_order], true_sd_o[perm_order]


def _make_sinusoidal_valley_10d() -> tuple[Callable[[jax.Array], jax.Array], np.ndarray, np.ndarray]:
    """10D non-quadratic curved valley: x_{2i} ~ N(1, 1), x_{2i+1} | x_{2i} ~ N(x_{2i}^2 + 0.35 sin(2 x_{2i}), 0.25^2)."""
    dim = 10
    sig2 = 0.25
    amp = 0.35

    def log_prob(x: jax.Array) -> jax.Array:
        xe = x[0::2]
        xo = x[1::2]
        ridge = xe**2 + amp * jnp.sin(2.0 * xe)
        return -0.5 * jnp.sum((xe - 1.0) ** 2) - 0.5 * jnp.sum(((xo - ridge) / sig2) ** 2)

    rng = np.random.default_rng(777)
    xe_mc = rng.normal(1.0, 1.0, size=2_000_000)
    xo_mc = xe_mc**2 + amp * np.sin(2.0 * xe_mc) + rng.normal(0.0, sig2, size=2_000_000)
    true_mean = np.empty(dim, dtype=np.float64)
    true_sd = np.empty(dim, dtype=np.float64)
    true_mean[0::2] = 1.0
    true_mean[1::2] = 2.0 + amp * math.sin(2.0) * math.exp(-2.0)
    true_sd[0::2] = 1.0
    true_sd[1::2] = float(np.std(xo_mc))
    return log_prob, true_mean, true_sd


def run_experiment_4_qtm_valleys(n_replicates: int = 64) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Frontier 1a: QTM-CE-HMC ordering discovery, non-quadratic valley, paired Stein CV ablation, and R=256 gate."""
    print("\n[Exp 4] QTM-CE-HMC Curved-Valley Ablation & Stress Test", flush=True)
    rows: list[dict[str, Any]] = []
    qtm_meta: dict[str, Any] = {}
    cfg_ce = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35, use_mala_drift=True)
    cfg_hj = KernelConfig(hmc_steps=5, randomize_steps=True, p_hmc=0.50, p_big_mala=0.35, use_mala_drift=False)

    def _record(suite: str, method: str, est_m: np.ndarray, taus: np.ndarray, grads: np.ndarray,
                met: np.ndarray, true_mean: np.ndarray, true_sd: np.ndarray, pilot_grads: int,
                safety_cap: int = 1000) -> None:
        n_rep = est_m.shape[0]
        mean_est = np.mean(est_m, axis=0)
        se_est = np.std(est_m, axis=0, ddof=1) / math.sqrt(n_rep)
        rmse_std = _std_rmse(mean_est, true_mean, true_sd)
        sd_safe = np.maximum(true_sd[None, :], 1e-8)
        rep_mse = float(np.mean(((est_m - true_mean[None, :]) / sd_safe) ** 2))
        rep_var_std = float(np.mean(np.var(est_m / sd_safe, axis=0, ddof=1)))
        mean_grads = float(np.mean(grads))
        amort_grads = mean_grads + float(pilot_grads) / float(n_rep)
        max_z = float(np.max(np.abs(mean_est - true_mean) / np.maximum(se_est, 1e-12)))
        t50_c, t50_hi = _censored_quantile_flags(taus, met, 50.0)
        t90_c, t90_hi = _censored_quantile_flags(taus, met, 90.0)
        t99_c, t99_hi = _censored_quantile_flags(taus, met, 99.0)
        row = {
            "suite": suite,
            "method": method,
            "n_replicates": int(n_rep),
            "safety_cap": int(safety_cap),
            "n_met": int(np.sum(met)),
            "tau_50": float(np.percentile(taus, 50)),
            "tau_90": float(np.percentile(taus, 90)),
            "tau_99": float(np.percentile(taus, 99)),
            "tau_50_censored": int(t50_c),
            "tau_90_censored": int(t90_c),
            "tau_99_censored": int(t99_c),
            "tau_50_above_cap": int(t50_hi),
            "tau_90_above_cap": int(t90_hi),
            "tau_99_above_cap": int(t99_hi),
            "met_rate": float(np.mean(met)),
            "mean_grad_evals": mean_grads,
            "pilot_grad_evals": int(pilot_grads),
            "amortized_grad_evals": amort_grads,
            "rmse_std": rmse_std,
            "rep_mse_std": rep_mse,
            "rep_var_std": rep_var_std,
            "var_cost_product": float(mean_grads * rep_mse),
            "max_z": max_z,
        }
        rows.append(row)
        print(
            f"  [{suite:22s}] {method:28s} | met={row['met_rate']*100:5.1f}% | "
            f"tau50={row['tau_50']:5.1f} tau90={row['tau_90']:6.1f} | "
            f"grads={row['mean_grad_evals']:5.0f} | stdRMSE={rmse_std:.4f} | "
            f"repVar={rep_var_std:.4f} | max|z|={max_z:.2f}",
            flush=True,
        )

    rand_perm = np.array([1, 9, 0, 6, 8, 3, 5, 2, 7, 4], dtype=np.int32)
    lp_std, tm_std, sd_std = _make_permuted_rosenbrock_10d(np.arange(10, dtype=np.int32))
    lp_perm, tm_perm, sd_perm = _make_permuted_rosenbrock_10d(rand_perm)
    lp_sin, tm_sin, sd_sin = _make_sinusoidal_valley_10d()

    # 1. Standard Rosenbrock (includes paired QTM + deg-2 Stein CV ablation on IDENTICAL paths)
    tmap_s, lp_u_s, pil_u_s, su_s = run_qtm_pilot(lp_std, 10, jax.random.PRNGKey(9100), n_chains=4, n_steps=100, n_burn=30)
    C_u_deg2 = fit_stein_cv_matrix(lp_u_s, lambda u: qtm_forward(tmap_s, u), su_s, degree=2, ridge=0.10)
    stein_ros_pilot_grads = int(pil_u_s.pilot_grad_evals) + int(su_s.shape[0])
    res_q1 = run_unbiased_hmc_batch_functional(
        lp_u_s, lambda u, g: qtm_forward(tmap_s, u), pil_u_s, cfg_ce, jax.random.PRNGKey(9101),
        n_replicates=n_replicates, k=25, m=100, lag=1, safety_cap=1000,
    )
    _record("Rosenbrock 10D", "QTM-CE-HMC (L=1)", np.asarray(res_q1.est), np.asarray(res_q1.tau),
            np.asarray(res_q1.grad_evals), np.asarray(res_q1.met), tm_std, sd_std, pil_u_s.pilot_grad_evals)

    res_ql = run_unbiased_hmc_batch_functional(
        lp_u_s, lambda u, g: qtm_forward(tmap_s, u), pil_u_s, cfg_ce, jax.random.PRNGKey(9102),
        n_replicates=n_replicates, k=25, m=100, lag=10, safety_cap=1000,
    )
    _record("Rosenbrock 10D", "QTM-CE-HMC (L-lag)", np.asarray(res_ql.est), np.asarray(res_ql.tau),
            np.asarray(res_ql.grad_evals), np.asarray(res_ql.met), tm_std, sd_std, pil_u_s.pilot_grad_evals)

    # IDENTICAL rollout key 9102 as QTM-CE-HMC (L-lag) for paired variance comparison
    res_qs = run_unbiased_hmc_batch_functional(
        lp_u_s, lambda u, g: qtm_forward(tmap_s, u) - C_u_deg2 @ jnp.concatenate([g, 1.0 + u * g]),
        pil_u_s, cfg_ce, jax.random.PRNGKey(9102),
        n_replicates=n_replicates, k=25, m=100, lag=10, safety_cap=1000,
    )
    assert np.array_equal(np.asarray(res_ql.tau), np.asarray(res_qs.tau)), "Paired Rosenbrock Stein paths mismatch"
    qtm_meta["rosenbrock_stein_paired"] = _paired_variance_summary(
        np.asarray(res_ql.est), np.asarray(res_qs.est), sd_std, seed=202699
    )
    _record("Rosenbrock 10D", "QTM-CE-HMC + Stein CV", np.asarray(res_qs.est), np.asarray(res_qs.tau),
            np.asarray(res_qs.grad_evals), np.asarray(res_qs.met), tm_std, sd_std, stein_ros_pilot_grads)

    # 2. Randomly permuted Rosenbrock 10D & Non-Quadratic Sinusoidal Valley 10D
    for s_idx, (suite_label, lp_t, tm_t, sd_t) in enumerate([
        ("Permuted Rosenbrock", lp_perm, tm_perm, sd_perm),
        ("Sinusoidal Valley 10D", lp_sin, tm_sin, sd_sin),
    ]):
        pil_pre = run_pilot(lp_t, 10, jax.random.PRNGKey(9200 + 20 * s_idx), n_chains=4, n_steps=100, n_burn=30, precondition=True)
        pil_iso = run_pilot(lp_t, 10, jax.random.PRNGKey(9201 + 20 * s_idx), n_chains=4, n_steps=100, n_burn=30, precondition=False)
        tmap_t, lp_u_t, pil_u_t, _ = run_qtm_pilot(lp_t, 10, jax.random.PRNGKey(9202 + 20 * s_idx), n_chains=4, n_steps=100, n_burn=30)

        if suite_label == "Permuted Rosenbrock":
            inv_p = np.asarray(tmap_t.inv_perm)
            pairs_ok = 0
            for pair_idx in range(5):
                p_col = int(np.where(rand_perm == 2 * pair_idx)[0][0])
                c_col = int(np.where(rand_perm == 2 * pair_idx + 1)[0][0])
                if inv_p[p_col] < inv_p[c_col]:
                    pairs_ok += 1
            qtm_meta["permuted_rosenbrock_perm"] = [int(x) for x in np.asarray(tmap_t.perm)]
            qtm_meta["permuted_rosenbrock_parents_recovered"] = int(pairs_ok)

        r_hj = run_unbiased_hmc_batch(lp_t, pil_iso, cfg_hj, jax.random.PRNGKey(9210 + 20 * s_idx),
                                      n_replicates=n_replicates, k=25, m=100, lag=1, safety_cap=1000)
        _record(suite_label, "HJ19 (HMC+RWMH)", np.asarray(r_hj.est_mean), np.asarray(r_hj.tau),
                np.asarray(r_hj.grad_evals), np.asarray(r_hj.met), tm_t, sd_t, pil_iso.pilot_grad_evals)

        r_ce = run_unbiased_hmc_batch(lp_t, pil_pre, cfg_ce, jax.random.PRNGKey(9211 + 20 * s_idx),
                                      n_replicates=n_replicates, k=25, m=100, lag=10, safety_cap=1000)
        _record(suite_label, "CE-HMC (L-lag)", np.asarray(r_ce.est_mean), np.asarray(r_ce.tau),
                np.asarray(r_ce.grad_evals), np.asarray(r_ce.met), tm_t, sd_t, pil_pre.pilot_grad_evals)

        r_qtm = run_unbiased_hmc_batch_functional(
            lp_u_t, lambda u, g, tm=tmap_t: qtm_forward(tm, u), pil_u_t, cfg_ce, jax.random.PRNGKey(9212 + 20 * s_idx),
            n_replicates=n_replicates, k=25, m=100, lag=10, safety_cap=1000,
        )
        _record(suite_label, "QTM-CE-HMC (L-lag)", np.asarray(r_qtm.est), np.asarray(r_qtm.tau),
                np.asarray(r_qtm.grad_evals), np.asarray(r_qtm.met), tm_t, sd_t, pil_u_t.pilot_grad_evals)

    # 3. R=256 Exactness Verification Gate (uncapped exact mode, fitted and perturbed QTM)
    r_256 = run_unbiased_hmc_batch_functional(
        lp_u_s, lambda u, g: qtm_forward(tmap_s, u), pil_u_s, cfg_ce, jax.random.PRNGKey(9301),
        n_replicates=256, k=25, m=100, lag=10, safety_cap=None,
    )
    _record("Exactness Gate (R=256)", "QTM-CE-HMC (L-lag)", np.asarray(r_256.est), np.asarray(r_256.tau),
            np.asarray(r_256.grad_evals), np.asarray(r_256.met), tm_std, sd_std, pil_u_s.pilot_grad_evals, safety_cap=0)

    a_pert = tmap_s.a * jnp.asarray(1.0 + 0.10 * np.sin(np.arange(10) + 1.0))
    tmap_p = tmap_s._replace(
        a=a_pert, b=tmap_s.b + 0.2, lin=tmap_s.lin * 0.85, quad=tmap_s.quad * 0.85, log_det=jnp.sum(jnp.log(a_pert))
    )
    lp_u_p = qtm_pullback_log_prob(lp_std, tmap_p)
    sx_p, bp_p = run_pilot_samples(lp_std, 10, jax.random.PRNGKey(9302), n_chains=4, n_warm=100, n_post=70)
    pil_u_p = build_pilot_from_samples(lp_u_p, qtm_inverse_batch(tmap_p, sx_p), jax.random.PRNGKey(9303), bp_p)
    r_256_p = run_unbiased_hmc_batch_functional(
        lp_u_p, lambda u, g: qtm_forward(tmap_p, u), pil_u_p, cfg_ce, jax.random.PRNGKey(9304),
        n_replicates=256, k=25, m=100, lag=10, safety_cap=None,
    )
    _record("Exactness Gate (R=256)", "Perturbed QTM", np.asarray(r_256_p.est), np.asarray(r_256_p.tau),
            np.asarray(r_256_p.grad_evals), np.asarray(r_256_p.met), tm_std, sd_std, pil_u_p.pilot_grad_evals, safety_cap=0)

    return rows, qtm_meta


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Building benchmark targets (including posteriordb, Bodyfat, and Linespots d=47)...", flush=True)
    t_g20 = _make_rotated_gaussian("gauss_20d", "20D Gaussian (k=1e4)", 20, 1e4, seed=101)
    t_g50 = _make_rotated_gaussian("gauss_50d", "50D Gaussian (k=1e4)", 50, 1e4, seed=102)
    t_ros = _make_rosenbrock_10d()
    t_st = _make_student_t_10d()
    t_es = _make_posteriordb_target("eight_schools_noncentered", "Eight Schools NC (d=10)")
    t_blr = _make_posteriordb_target("blr", "posteriordb BLR (d=6)")
    t_bf, bf_meta = _make_bodyfat_target()
    print(f"Bodyfat metadata: {bf_meta}", flush=True)
    t_ls_ncp, ls_ncp_meta = _make_linespots_target(non_centered=True, seed=5001)
    print(f"Linespots NCP metadata: {ls_ncp_meta}", flush=True)
    t_ls_cp, ls_cp_meta = _make_linespots_target(non_centered=False, seed=6001)
    print(f"Linespots CP metadata: {ls_cp_meta}", flush=True)

    targets = [t_g20, t_g50, t_ros, t_st, t_es, t_blr, t_bf, t_ls_ncp, t_ls_cp]

    summary_rows, tau_rows, paired_stein_diag = run_experiment_1(targets, n_replicates=64)
    scaling_rows = run_experiment_2([t_g20, t_bf], r_max=512)
    multimodal_rows = run_experiment_3(n_replicates=48)
    qtm_valley_rows, qtm_meta = run_experiment_4_qtm_valleys(n_replicates=64)

    _write_csv(RESULTS_DIR / "benchmark_summary.csv", summary_rows)
    _write_csv(RESULTS_DIR / "meeting_times.csv", tau_rows)
    _write_csv(RESULTS_DIR / "rmse_scaling.csv", scaling_rows)
    _write_csv(RESULTS_DIR / "multimodal_failure.csv", multimodal_rows)
    _write_csv(RESULTS_DIR / "qtm_curved_valleys.csv", qtm_valley_rows)

    payload = {
        "total_wall_s": float(time.perf_counter() - t_start),
        "bodyfat_meta": bf_meta,
        "linespots_ncp_meta": ls_ncp_meta,
        "linespots_cp_meta": ls_cp_meta,
        "paired_stein_diagnostics": paired_stein_diag,
        "qtm_meta": qtm_meta,
        "experiment_1_summary": summary_rows,
        "experiment_2_scaling": scaling_rows,
        "experiment_3_multimodal": multimodal_rows,
        "experiment_4_qtm_valleys": qtm_valley_rows,
    }
    (RESULTS_DIR / "benchmark_summary.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nBenchmark suite complete in {payload['total_wall_s']:.1f}s. Saved to {RESULTS_DIR}", flush=True)


if __name__ == "__main__":
    main()
