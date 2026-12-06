"""Model definitions, simulation regimes, and real-world data loaders for
Single-Pass Calibrated Generalized Bayes via MBAR Path-Sandwich Bridges.

Supports Gaussian linear regression, canonical-link Poisson GLM (with C^2-consistent
quadratic overflow guard above lin = 20.0 so derivatives match JAX autodiff identically
everywhere on R), and unclipped grouped Binomial/Logistic GLM in both JAX and NumPy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import expit, gammaln

POISSON_LIN_CAP = 20.0


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str  # "gaussian", "poisson", or "binomial"
    prior_std: float = 2.5
    sigma_model: float = 1.0  # Gaussian working noise std
    n_trials: float = 1.0     # Binomial trial count m (1.0 for Bernoulli)
    score_mode: str = "hc2"   # "hc2", "hac", or "cluster"


@dataclass
class Dataset:
    regime: str
    dataset_idx: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    theta_true: np.ndarray
    theta_kl: np.ndarray
    spec: ModelSpec
    cluster_ids: np.ndarray | None = None


EXP1_REGIMES = [
    "R0_wellspec",
    "R1_heavy_tail",
    "R2_heteroscedastic",
    "R3_correlated_ar1",
    "R4_nonlinear_omitted",
]


def _simulate_ar1(rng: np.random.Generator, n: int, rho: float, marginal_std: float) -> np.ndarray:
    """Stationary Gaussian AR(1) series with exact marginal standard deviation."""
    innov_std = marginal_std * np.sqrt(max(1.0 - rho ** 2, 1e-12))
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, marginal_std)
    for t in range(1, n):
        out[t] = rho * out[t - 1] + rng.normal(0.0, innov_std)
    return out


def make_exp1_dataset(
    regime: str,
    dataset_idx: int,
    n_train: int = 150,
    n_test: int = 200,
    dim: int = 8,
) -> Dataset:
    """Generate a deterministic dataset for Experiment 1 (5 regimes, d=8)."""
    regime_offset = EXP1_REGIMES.index(regime) * 10000
    rng = np.random.default_rng(202613 + regime_offset + dataset_idx)

    score_mode = "hac" if regime == "R3_correlated_ar1" else "hc2"
    spec = ModelSpec(
        name=regime,
        family="gaussian",
        prior_std=2.5,
        sigma_model=1.0,
        score_mode=score_mode,
    )

    X_tr = np.ones((n_train, dim), dtype=np.float64)
    X_te = np.ones((n_test, dim), dtype=np.float64)

    if regime == "R3_correlated_ar1":
        for j in range(1, dim):
            X_tr[:, j] = _simulate_ar1(rng, n_train, rho=0.65, marginal_std=1.0)
            X_te[:, j] = _simulate_ar1(rng, n_test, rho=0.65, marginal_std=1.0)
    else:
        X_tr[:, 1:] = rng.normal(0.0, 1.0, size=(n_train, dim - 1))
        X_te[:, 1:] = rng.normal(0.0, 1.0, size=(n_test, dim - 1))

    theta_true = rng.normal(0.0, 0.75, size=dim)

    if regime == "R0_wellspec":
        eps_tr = rng.normal(0.0, spec.sigma_model, size=n_train)
        eps_te = rng.normal(0.0, spec.sigma_model, size=n_test)
    elif regime == "R1_heavy_tail":
        eps_tr = rng.standard_t(df=2.5, size=n_train) * 1.6
        eps_te = rng.standard_t(df=2.5, size=n_test) * 1.6
        out_tr = rng.uniform(size=n_train) < 0.05
        out_te = rng.uniform(size=n_test) < 0.05
        eps_tr[out_tr] += rng.choice([-1.0, 1.0], size=int(np.sum(out_tr))) * 7.0
        eps_te[out_te] += rng.choice([-1.0, 1.0], size=int(np.sum(out_te))) * 7.0
    elif regime == "R2_heteroscedastic":
        sig_tr = 0.5 + 1.5 * np.abs(X_tr[:, 1]) + 1.3 * np.abs(X_tr[:, 2]) + 0.6 * (X_tr[:, 3] ** 2)
        sig_te = 0.5 + 1.5 * np.abs(X_te[:, 1]) + 1.3 * np.abs(X_te[:, 2]) + 0.6 * (X_te[:, 3] ** 2)
        eps_tr = rng.normal(0.0, sig_tr)
        eps_te = rng.normal(0.0, sig_te)
    elif regime == "R3_correlated_ar1":
        eps_tr = _simulate_ar1(rng, n_train, rho=0.75, marginal_std=1.8)
        eps_te = _simulate_ar1(rng, n_test, rho=0.75, marginal_std=1.8)
    elif regime == "R4_nonlinear_omitted":
        c0 = np.exp(-0.5 * (1.5 ** 2))
        z_tr = rng.normal(0.0, 1.0, size=n_train)
        z_te = rng.normal(0.0, 1.0, size=n_test)
        nl_tr = 1.5 * (np.cos(1.5 * X_tr[:, 1]) - c0) + 1.1 * (X_tr[:, 2] ** 2 - 1.0) + 1.7 * z_tr
        nl_te = 1.5 * (np.cos(1.5 * X_te[:, 1]) - c0) + 1.1 * (X_te[:, 2] ** 2 - 1.0) + 1.7 * z_te
        eps_tr = nl_tr + rng.normal(0.0, 1.0, size=n_train)
        eps_te = nl_te + rng.normal(0.0, 1.0, size=n_test)
    else:
        raise ValueError(f"Unknown Experiment 1 regime: {regime}")

    y_tr = X_tr @ theta_true + eps_tr
    y_te = X_te @ theta_true + eps_te

    return Dataset(
        regime=regime,
        dataset_idx=dataset_idx,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        theta_true=theta_true,
        theta_kl=theta_true.copy(),
        spec=spec,
    )


def make_highdim_dataset(
    family: str,
    dim: int,
    dataset_idx: int,
    overdispersed: bool = True,
) -> Dataset:
    """Generate high-dimensional overdispersed Poisson or Binomial GLM dataset for Experiment 2.

    Uses exact unclipped canonical mean exp(X @ theta_true) or expit(X @ theta_true).
    For Binomial, E[Y | X] matches the unclipped working GLM mean everywhere so theta_KL == theta_true.
    For Poisson with unbounded Gaussian covariates, theta_true is the exact KL minimizer of the
    unclipped exponential working family and an approximate population target for the overflow-guarded
    C^2 surrogate loss above POISSON_LIN_CAP = 20.0 (whose derivative is smaller than exp(z) for
    z > 20.0, though no recorded draw or design point enters that region).
    """
    fam_code = 1 if family == "poisson" else 2
    rng = np.random.default_rng(202650 + fam_code * 100000 + dim * 1000 + dataset_idx)
    n_train = max(180, 7 * dim)
    n_test = 200

    X_tr = np.ones((n_train, dim), dtype=np.float64)
    X_te = np.ones((n_test, dim), dtype=np.float64)
    x_scale = 0.8 / np.sqrt(max(dim - 1, 1))
    X_tr[:, 1:] = rng.normal(0.0, x_scale, size=(n_train, dim - 1))
    X_te[:, 1:] = rng.normal(0.0, x_scale, size=(n_test, dim - 1))

    theta_true = np.empty(dim, dtype=np.float64)
    if family == "poisson":
        spec = ModelSpec(
            name=f"poisson_d{dim}",
            family="poisson",
            prior_std=2.5,
            score_mode="hc2",
        )
        theta_true[0] = 1.25
        theta_true[1:] = rng.normal(0.0, 0.55, size=dim - 1)
        lin_tr = X_tr @ theta_true
        lin_te = X_te @ theta_true
        mu_tr = np.exp(lin_tr)
        mu_te = np.exp(lin_te)
        if overdispersed:
            alpha = 1.0  # Var(Y) = mu + alpha * mu^2 (Negative Binomial)
            r = 1.0 / alpha
            lam_tr = rng.gamma(shape=r, scale=mu_tr / r)
            lam_te = rng.gamma(shape=r, scale=mu_te / r)
            y_tr = rng.poisson(lam_tr).astype(np.float64)
            y_te = rng.poisson(lam_te).astype(np.float64)
        else:
            y_tr = rng.poisson(mu_tr).astype(np.float64)
            y_te = rng.poisson(mu_te).astype(np.float64)
    elif family == "binomial":
        n_trials = 10.0
        spec = ModelSpec(
            name=f"binomial_d{dim}",
            family="binomial",
            prior_std=2.5,
            n_trials=n_trials,
            score_mode="hc2",
        )
        theta_true[0] = 0.1
        theta_true[1:] = rng.normal(0.0, 0.65, size=dim - 1)
        p_tr = expit(X_tr @ theta_true)
        p_te = expit(X_te @ theta_true)
        if overdispersed:
            kappa = 2.0  # Beta-Binomial overdispersion
            q_tr = rng.beta(kappa * p_tr, kappa * (1.0 - p_tr))
            q_te = rng.beta(kappa * p_te, kappa * (1.0 - p_te))
            y_tr = rng.binomial(int(n_trials), q_tr).astype(np.float64)
            y_te = rng.binomial(int(n_trials), q_te).astype(np.float64)
        else:
            y_tr = rng.binomial(int(n_trials), p_tr).astype(np.float64)
            y_te = rng.binomial(int(n_trials), p_te).astype(np.float64)
    else:
        raise ValueError(f"Unsupported family: {family}")

    return Dataset(
        regime=spec.name,
        dataset_idx=dataset_idx,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        theta_true=theta_true,
        theta_kl=theta_true.copy(),
        spec=spec,
    )


def make_confounder_bias_dataset(
    rho_conf: float,
    dataset_idx: int,
    n_train: int = 150,
    n_test: int = 200,
    dim: int = 6,
) -> Dataset:
    """Experiment 4a: Correlated omitted confounder inducing directional bias theta_KL != theta_true."""
    rng = np.random.default_rng(202690 + int(round(rho_conf * 100)) * 1000 + dataset_idx)
    spec = ModelSpec(
        name=f"confounder_rho{rho_conf:.2f}",
        family="gaussian",
        prior_std=2.5,
        sigma_model=1.0,
        score_mode="hc2",
    )
    X_tr = np.ones((n_train, dim), dtype=np.float64)
    X_te = np.ones((n_test, dim), dtype=np.float64)
    X_tr[:, 1:] = rng.normal(0.0, 1.0, size=(n_train, dim - 1))
    X_te[:, 1:] = rng.normal(0.0, 1.0, size=(n_test, dim - 1))

    u_tr = rng.normal(0.0, 1.0, size=n_train)
    u_te = rng.normal(0.0, 1.0, size=n_test)
    z_tr = rho_conf * X_tr[:, 1] + np.sqrt(max(1.0 - rho_conf ** 2, 0.0)) * u_tr
    z_te = rho_conf * X_te[:, 1] + np.sqrt(max(1.0 - rho_conf ** 2, 0.0)) * u_te

    gamma = 1.8
    theta_true = np.array([0.4, 0.8, -0.6, 0.5, -0.4, 0.3], dtype=np.float64)[:dim]
    theta_kl = theta_true.copy()
    theta_kl[1] = theta_true[1] + gamma * rho_conf

    y_tr = X_tr @ theta_true + gamma * z_tr + rng.normal(0.0, 1.0, size=n_train)
    y_te = X_te @ theta_true + gamma * z_te + rng.normal(0.0, 1.0, size=n_test)

    return Dataset(
        regime=spec.name,
        dataset_idx=dataset_idx,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        theta_true=theta_true,
        theta_kl=theta_kl,
        spec=spec,
    )


def make_anisotropic_dataset(
    aniso_ratio: float,
    dataset_idx: int,
    n_train: int = 180,
    dim: int = 8,
) -> Dataset:
    """Experiment 4b: Variance inflation concentrated on a single orthogonal block x_1."""
    rng = np.random.default_rng(202695 + int(round(aniso_ratio * 10)) * 1000 + dataset_idx)
    spec = ModelSpec(
        name=f"anisotropic_r{aniso_ratio:.1f}",
        family="gaussian",
        prior_std=2.5,
        sigma_model=1.0,
        score_mode="hc2",
    )
    X_tr = np.ones((n_train, dim), dtype=np.float64)
    X_tr[:, 1:] = rng.normal(0.0, 1.0, size=(n_train, dim - 1))
    theta_true = rng.normal(0.0, 0.7, size=dim)

    X_tr = np.zeros((n_train, dim), dtype=np.float64)
    X_tr[:, 0] = 1.0
    X_tr[:, 1:] = rng.normal(0.0, 1.0, size=(n_train, dim - 1))
    X_tr[:, 1] = 0.0
    active = np.arange(n_train) < (n_train // 2)
    X_tr[active, 1] = rng.normal(0.0, np.sqrt(2.0), size=int(np.sum(active)))
    X_tr[active, 2:] = 0.0
    X_tr[~active, 2:] = rng.normal(0.0, np.sqrt(2.0), size=(int(np.sum(~active)), dim - 2))

    sig = np.where(active, aniso_ratio, 1.0)
    y_tr = X_tr @ theta_true + rng.normal(0.0, sig)

    return Dataset(
        regime=spec.name,
        dataset_idx=dataset_idx,
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_tr[:20],
        y_test=y_tr[:20],
        theta_true=theta_true,
        theta_kl=theta_true.copy(),
        spec=spec,
    )


def load_epil_raw(
    data_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[str], ModelSpec]:
    """Load raw uncentered Thall & Vail (1990) Epilepsy columns for leakage-free split centering."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    csv_path = data_dir / "epil.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    raw = {
        "trt": np.array([1.0 if r["trt"] == "progabide" else 0.0 for r in rows], dtype=np.float64),
        "log_base4": np.log(np.array([float(r["base"]) for r in rows], dtype=np.float64) / 4.0),
        "log_age": np.log(np.array([float(r["age"]) for r in rows], dtype=np.float64)),
        "v4": np.array([float(r["V4"]) for r in rows], dtype=np.float64),
        "lbase_full": np.array([float(r["lbase"]) for r in rows], dtype=np.float64),
        "lage_full": np.array([float(r["lage"]) for r in rows], dtype=np.float64),
    }
    y = np.array([float(r["y"]) for r in rows], dtype=np.float64)
    subjects = np.array([int(r["subject"]) for r in rows], dtype=np.int64)
    col_names = ["Intercept", "Trt(progabide)", "log(base/4)", "log(age)", "Trt*log(base)", "V4"]
    spec = ModelSpec(
        name="epil_poisson",
        family="poisson",
        prior_std=3.0,
        score_mode="cluster",
    )
    return raw, y, subjects, col_names, spec


def build_epil_design(
    raw: dict[str, np.ndarray],
    idx: np.ndarray,
    lbase_center: float,
    lage_center: float,
) -> np.ndarray:
    """Build Epilepsy design matrix centered strictly using training-derived offsets."""
    trt = raw["trt"][idx]
    lbase = raw["log_base4"][idx] - lbase_center
    lage = raw["log_age"][idx] - lage_center
    v4 = raw["v4"][idx]
    return np.column_stack([
        np.ones(len(idx), dtype=np.float64),
        trt,
        lbase,
        lage,
        trt * lbase,
        v4,
    ])


def load_epil_dataset(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], ModelSpec]:
    """Load full-sample centered Thall & Vail (1990) Epilepsy Seizure dataset (MASS::epil)."""
    raw, y, subjects, col_names, spec = load_epil_raw(data_dir=data_dir)
    X = np.column_stack([
        np.ones(len(y), dtype=np.float64),
        raw["trt"],
        raw["lbase_full"],
        raw["lage_full"],
        raw["trt"] * raw["lbase_full"],
        raw["v4"],
    ])
    return X, y, subjects, col_names, spec


def load_boston_raw(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[str], ModelSpec]:
    """Load raw unstandardized Harrison & Rubinfeld (1978) Boston Housing covariates for leakage-free splits."""
    if data_dir is None:
        data_dir = Path(__file__).resolve().parent / "data"
    csv_path = data_dir / "boston.csv"
    rows = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for r in reader:
            rows.append(r)

    cov_cols = [c for c in fieldnames if c != "medv"]
    X_raw = np.array([[float(r[c]) for c in cov_cols] for r in rows], dtype=np.float64)
    y_raw = np.array([float(r["medv"]) for r in rows], dtype=np.float64)
    y = y_raw / 2.0  # working units ($2,000s), working sigma_model = 1.0
    col_names = ["Intercept"] + cov_cols
    spec = ModelSpec(
        name="boston_linreg",
        family="gaussian",
        prior_std=5.0,
        sigma_model=1.0,
        score_mode="hc2",
    )
    return X_raw, y, col_names, spec


def standardize_design_from_train(
    X_raw_train: np.ndarray, X_raw_eval: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize covariates using strictly training-set mean & SD, prepending intercept."""
    mu = np.mean(X_raw_train, axis=0)
    sd = np.std(X_raw_train, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X_tr = np.column_stack([np.ones(X_raw_train.shape[0], dtype=np.float64), (X_raw_train - mu) / sd])
    X_ev = np.column_stack([np.ones(X_raw_eval.shape[0], dtype=np.float64), (X_raw_eval - mu) / sd])
    return X_tr, X_ev


def load_boston_dataset(data_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray, list[str], ModelSpec]:
    """Load full-sample standardized Boston Housing dataset (for full-sample summaries/tests)."""
    X_raw, y, col_names, spec = load_boston_raw(data_dir=data_dir)
    X_std, _ = standardize_design_from_train(X_raw, X_raw)
    return X_std, y, col_names, spec


def _poisson_safe_exp_jax(lin: jnp.ndarray) -> jnp.ndarray:
    """Exact exp(lin) for lin <= POISSON_LIN_CAP, C^2 quadratic extension above for overflow safety.

    Uses double-where branch masking rather than jnp.minimum at the join so jax.grad and
    jax.hessian match the analytical derivatives (exp(c), exp(c)) even at exact equality lin == c.
    Above POISSON_LIN_CAP, y*lin - b(lin) - log(y!) acts as a C^2 surrogate loss.
    """
    c = POISSON_LIN_CAP
    is_below = lin <= c
    lin_below = jnp.where(is_below, lin, c)
    dz = jnp.where(is_below, 0.0, lin - c)
    ec = jnp.exp(c)
    return jnp.where(is_below, jnp.exp(lin_below), ec * (1.0 + dz + 0.5 * dz * dz))


def make_jax_logdensity(
    family: str,
    prior_std: float = 2.5,
    sigma_model: float = 1.0,
    n_trials: float = 1.0,
) -> Callable:
    """Return a pure JAX log-posterior density fn(theta, X, y, eta) with exact C^2 derivatives."""
    prior_prec = 1.0 / (prior_std ** 2)
    inv_s2 = 1.0 / (sigma_model ** 2)

    if family == "gaussian":
        def logdensity(theta: jnp.ndarray, X: jnp.ndarray, y: jnp.ndarray, eta: float) -> jnp.ndarray:
            resid = y - X @ theta
            ll = -0.5 * inv_s2 * jnp.sum(resid ** 2)
            lp = -0.5 * prior_prec * jnp.sum(theta ** 2)
            return eta * ll + lp
    elif family == "poisson":
        def logdensity(theta: jnp.ndarray, X: jnp.ndarray, y: jnp.ndarray, eta: float) -> jnp.ndarray:
            lin = X @ theta
            ll = jnp.sum(y * lin - _poisson_safe_exp_jax(lin))
            lp = -0.5 * prior_prec * jnp.sum(theta ** 2)
            return eta * ll + lp
    elif family == "binomial":
        m = float(n_trials)
        def logdensity(theta: jnp.ndarray, X: jnp.ndarray, y: jnp.ndarray, eta: float) -> jnp.ndarray:
            lin = X @ theta
            ll = jnp.sum(y * lin - m * jax.nn.softplus(lin))
            lp = -0.5 * prior_prec * jnp.sum(theta ** 2)
            return eta * ll + lp
    else:
        raise ValueError(f"Unknown family: {family}")

    return logdensity


def pointwise_loglik_np(samples: np.ndarray, X: np.ndarray, y: np.ndarray, spec: ModelSpec) -> np.ndarray:
    """Compute exact pointwise log-likelihood matrix of shape (S, n) in NumPy."""
    lin = samples @ X.T  # (S, n)
    if spec.family == "gaussian":
        s2 = spec.sigma_model ** 2
        const = -0.5 * np.log(2.0 * np.pi * s2)
        return const - 0.5 * ((y[None, :] - lin) ** 2) / s2
    elif spec.family == "poisson":
        c = POISSON_LIN_CAP
        lin_safe = np.minimum(lin, c)
        dz = np.maximum(lin - c, 0.0)
        ec = np.exp(c)
        exp_val = np.where(lin <= c, np.exp(lin_safe), ec * (1.0 + dz + 0.5 * dz * dz))
        return y[None, :] * lin - exp_val - gammaln(y[None, :] + 1.0)
    elif spec.family == "binomial":
        m = spec.n_trials
        log_binom = gammaln(m + 1.0) - gammaln(y[None, :] + 1.0) - gammaln(m - y[None, :] + 1.0)
        softplus = np.logaddexp(0.0, lin)
        return log_binom + y[None, :] * lin - m * softplus
    else:
        raise ValueError(f"Unknown family: {spec.family}")


def pointwise_score_and_hessian_np(
    theta: np.ndarray, X: np.ndarray, y: np.ndarray, spec: ModelSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-observation loss gradients (n, d), Hessian weights (n,), and total loss Hessian (d, d).

    Matches jax.grad / jax.hessian of -pointwise_loglik_np identically everywhere on R^d.
    """
    lin = X @ theta
    if spec.family == "gaussian":
        inv_s2 = 1.0 / (spec.sigma_model ** 2)
        resid = lin - y
        scores = (resid * inv_s2)[:, None] * X
        w_hess = np.full(X.shape[0], inv_s2, dtype=np.float64)
    elif spec.family == "poisson":
        c = POISSON_LIN_CAP
        lin_safe = np.minimum(lin, c)
        dz = np.maximum(lin - c, 0.0)
        ec = np.exp(c)
        mu_grad = np.where(lin <= c, np.exp(lin_safe), ec * (1.0 + dz))
        w_hess = np.where(lin <= c, np.exp(lin_safe), ec)
        scores = (mu_grad - y)[:, None] * X
    elif spec.family == "binomial":
        m = spec.n_trials
        p = expit(lin)
        scores = (m * p - y)[:, None] * X
        w_hess = m * p * (1.0 - p)
    else:
        raise ValueError(f"Unknown family: {spec.family}")

    H_lik = X.T @ (X * w_hess[:, None])
    return scores, w_hess, H_lik


def predictive_log_score_np(samples: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, spec: ModelSpec) -> float:
    """Mean held-out log predictive density: (1/n_test) sum_j log( (1/S) sum_s p(y_j | x_j, theta_s) )."""
    ll = pointwise_loglik_np(samples, X_test, y_test, spec)  # (S, n_test)
    m = np.max(ll, axis=0)
    lpd = m + np.log(np.mean(np.exp(ll - m[None, :]), axis=0))
    return float(np.mean(lpd))
