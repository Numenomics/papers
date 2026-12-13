"""FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayesian Inference.

Implements exact conditional Student-t dimension-lifting bridges, sparse
2-edge-connected perturbation graphs, an adaptive 3-tier edge estimator router
(Direct IS/PSIS, Meng-Wong BAR bridge, Bidirectional Replicated Model-Tempering
SMC with forward-reverse discrepancy alarms), Generalized DiffNet GLS
reconciliation with exact empirical influence-function edge covariance, exact
generalized Sherman-Morrison leave-one-edge-out blame localization, and strict
two-phase (plan_key / exec_key) holonomy refinement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp
from scipy import optimize, stats

assert jax.config.jax_enable_x64, (
    "model_fep_graph.py requires jax_enable_x64=True for stable bridge and Laplacian solves."
)


# =============================================================================
# 1. Model Registry, Edge Schema Diff & Conditional Student-t Pseudo-Priors
# =============================================================================


@dataclass(frozen=True)
class ModelSpec:
    """Specification of a candidate Bayesian model in a multi-model family."""

    name: str
    param_names: tuple[str, ...]
    log_prob: Callable[[jax.Array], jax.Array]
    log_prob_batch: Callable[[jax.Array], jax.Array] | None = None

    @property
    def dim(self) -> int:
        return len(self.param_names)


@dataclass(frozen=True)
class EdgeSchema:
    """Coordinate partition for lifting two models (src, dst) onto a common space."""

    src: int
    dst: int
    shared_src_idx: tuple[int, ...]
    shared_dst_idx: tuple[int, ...]
    priv_src_idx: tuple[int, ...]
    priv_dst_idx: tuple[int, ...]
    reconstruct_src_idx: tuple[int, ...]
    reconstruct_dst_idx: tuple[int, ...]
    d_shared: int
    d_priv_src: int
    d_priv_dst: int

    @property
    def d_lifted(self) -> int:
        return self.d_shared + self.d_priv_src + self.d_priv_dst


def build_edge_schema(m_i: ModelSpec, m_j: ModelSpec, src: int, dst: int) -> EdgeSchema:
    """Partition parameter names of models m_i and m_j into shared and private blocks."""
    map_i = {p: k for k, p in enumerate(m_i.param_names)}
    map_j = {p: k for k, p in enumerate(m_j.param_names)}
    shared = [p for p in m_i.param_names if p in map_j]
    priv_i = [p for p in m_i.param_names if p not in map_j]
    priv_j = [p for p in m_j.param_names if p not in map_i]

    lifted_names = shared + priv_i + priv_j
    lifted_pos = {p: k for k, p in enumerate(lifted_names)}

    return EdgeSchema(
        src=src,
        dst=dst,
        shared_src_idx=tuple(map_i[p] for p in shared),
        shared_dst_idx=tuple(map_j[p] for p in shared),
        priv_src_idx=tuple(map_i[p] for p in priv_i),
        priv_dst_idx=tuple(map_j[p] for p in priv_j),
        reconstruct_src_idx=tuple(lifted_pos[p] for p in m_i.param_names),
        reconstruct_dst_idx=tuple(lifted_pos[p] for p in m_j.param_names),
        d_shared=len(shared),
        d_priv_src=len(priv_i),
        d_priv_dst=len(priv_j),
    )


@dataclass(frozen=True)
class ConditionalPseudoPrior:
    """Strictly normalized conditional Multivariate Student-t(df) pseudo-prior.

    theta_P | theta_S ~ t_df(mu_P + A @ (theta_S - mu_S), L L^T).
    Integrates to identically 1 over theta_P for every theta_S, ensuring
    exact evidence invariance of lifted densities via Fubini's theorem.
    """

    d_priv: int
    d_shared: int
    mu_s: jax.Array       # (d_shared,)
    mu_p: jax.Array       # (d_priv,)
    A: jax.Array          # (d_priv, d_shared)
    L: jax.Array          # (d_priv, d_priv)
    L_inv: jax.Array      # (d_priv, d_priv)
    log_det_L: jax.Array  # ()
    df: float = 5.0

    def log_prob(self, theta_p: jax.Array, theta_s: jax.Array) -> jax.Array:
        if self.d_priv == 0:
            return jnp.asarray(0.0, dtype=jnp.float64)
        mean_p = (
            self.mu_p
            if self.d_shared == 0
            else (self.mu_p + (theta_s - self.mu_s) @ self.A.T)
        )
        z = (theta_p - mean_p) @ self.L_inv.T
        quad = jnp.sum(z**2, axis=-1)
        d = self.d_priv
        nu = self.df
        c = (
            gammaln(0.5 * (nu + d))
            - gammaln(0.5 * nu)
            - 0.5 * d * jnp.log(nu * jnp.pi)
            - self.log_det_L
        )
        return c - 0.5 * (nu + d) * jnp.log1p(quad / nu)

    def sample(self, key: jax.Array, theta_s: jax.Array) -> jax.Array:
        """Draw theta_p | theta_s with batch shape matching theta_s.shape[:-1]."""
        batch_shape = theta_s.shape[:-1]
        if self.d_priv == 0:
            return jnp.zeros(batch_shape + (0,), dtype=jnp.float64)
        k_g, k_c = jax.random.split(key)
        g = jax.random.normal(k_g, batch_shape + (self.d_priv,), dtype=jnp.float64)
        chi2 = 2.0 * jax.random.gamma(
            k_c, 0.5 * self.df, shape=batch_shape + (1,), dtype=jnp.float64
        )
        z = g / jnp.sqrt(chi2 / self.df)
        mean_p = (
            self.mu_p
            if self.d_shared == 0
            else (self.mu_p + (theta_s - self.mu_s) @ self.A.T)
        )
        return mean_p + z @ self.L.T


def fit_conditional_pseudo_prior(
    pilot_draws: jax.Array,
    shared_idx: tuple[int, ...],
    priv_idx: tuple[int, ...],
    df: float = 5.0,
    ridge: float = 1e-3,
    scale_inflate: float = 1.15,
) -> ConditionalPseudoPrior:
    """Fit a ridge-regularized conditional Student-t pseudo-prior from Phase 1 pilot draws."""
    d_s, d_p = len(shared_idx), len(priv_idx)
    if d_p == 0:
        empty = jnp.zeros((0,), dtype=jnp.float64)
        return ConditionalPseudoPrior(
            d_priv=0,
            d_shared=d_s,
            mu_s=jnp.zeros((d_s,), dtype=jnp.float64),
            mu_p=empty,
            A=jnp.zeros((0, d_s), dtype=jnp.float64),
            L=jnp.zeros((0, 0), dtype=jnp.float64),
            L_inv=jnp.zeros((0, 0), dtype=jnp.float64),
            log_det_L=jnp.asarray(0.0, dtype=jnp.float64),
            df=df,
        )

    draws = jnp.asarray(pilot_draws, dtype=jnp.float64)
    p_draws = draws[:, jnp.asarray(priv_idx)]
    mu_p = jnp.mean(p_draws, axis=0)
    dp = p_draws - mu_p[None, :]
    n = draws.shape[0]

    if d_s > 0:
        s_draws = draws[:, jnp.asarray(shared_idx)]
        mu_s = jnp.mean(s_draws, axis=0)
        ds = s_draws - mu_s[None, :]
        cov_ss = (ds.T @ ds) / max(n - 1, 1) + ridge * jnp.eye(d_s, dtype=jnp.float64)
        cov_ps = (dp.T @ ds) / max(n - 1, 1)
        A = jnp.linalg.solve(cov_ss, cov_ps.T).T
        resid = dp - ds @ A.T
    else:
        mu_s = jnp.zeros((0,), dtype=jnp.float64)
        A = jnp.zeros((d_p, 0), dtype=jnp.float64)
        resid = dp

    # Student-t(df) has Var = df/(df-2) * Sigma; rescale + slight inflation for tail dominance
    cov_cond = (resid.T @ resid) / max(n - 1, 1)
    cov_cond = 0.5 * (cov_cond + cov_cond.T) * ((df - 2.0) / df) * (scale_inflate**2)
    cov_cond = cov_cond + 1e-4 * jnp.eye(d_p, dtype=jnp.float64)
    L = jnp.linalg.cholesky(cov_cond)
    L_inv = jnp.linalg.inv(L)
    log_det_L = jnp.sum(jnp.log(jnp.diag(L)))
    return ConditionalPseudoPrior(
        d_priv=d_p,
        d_shared=d_s,
        mu_s=mu_s,
        mu_p=mu_p,
        A=A,
        L=L,
        L_inv=L_inv,
        log_det_L=log_det_L,
        df=df,
    )


@dataclass(frozen=True)
class ConditionalMixStudentT:
    """Strictly normalized C-component conditional Mixture of Multivariate Student-t(df).

    q_mix(theta_P | theta_S) = sum_{c=1}^C pi_c t_df(theta_P | mu_{P,c} + A_c (theta_S - mu_{S,c}), L_c L_c^T).
    Because sum_c pi_c = 1 and each component integrates identically to 1 over theta_P for
    every theta_S, integral q_mix(theta_P | theta_S) d(theta_P) == 1 identically, preserving
    exact evidence invariance of lifted densities via Fubini's theorem.
    """

    d_priv: int
    d_shared: int
    log_weights: jax.Array                         # (C,) normalized so logsumexp == 0
    components: tuple[ConditionalPseudoPrior, ...]
    df: float = 5.0

    @property
    def n_components(self) -> int:
        return len(self.components)

    def log_prob(self, theta_p: jax.Array, theta_s: jax.Array) -> jax.Array:
        if self.d_priv == 0:
            return jnp.asarray(0.0, dtype=jnp.float64)
        comp_lps = jnp.stack(
            [
                self.log_weights[c] + comp.log_prob(theta_p, theta_s)
                for c, comp in enumerate(self.components)
            ],
            axis=-1,
        )
        return logsumexp(comp_lps, axis=-1)

    def sample(self, key: jax.Array, theta_s: jax.Array) -> jax.Array:
        """Exact sampling via categorical component selection and conditional Student-t draw."""
        batch_shape = theta_s.shape[:-1]
        if self.d_priv == 0:
            return jnp.zeros(batch_shape + (0,), dtype=jnp.float64)
        n_c = len(self.components)
        keys = jax.random.split(key, n_c + 1)
        k_cat, comp_keys = keys[0], keys[1:]
        comp_idx = jax.random.categorical(k_cat, self.log_weights, shape=batch_shape)
        all_samples = jnp.stack(
            [comp.sample(kc, theta_s) for comp, kc in zip(self.components, comp_keys)],
            axis=-2,
        )
        return jnp.take_along_axis(all_samples, comp_idx[..., None, None], axis=-2)[..., 0, :]


PseudoPrior = ConditionalPseudoPrior | ConditionalMixStudentT


def fit_conditional_mix_pseudo_prior(
    pilot_draws: jax.Array,
    shared_idx: tuple[int, ...],
    priv_idx: tuple[int, ...],
    n_components: int = 2,
    df: float = 5.0,
    ridge: float = 1e-3,
    scale_inflate: float = 1.15,
    n_em_iters: int = 25,
    min_weight: float = 0.05,
) -> ConditionalMixStudentT:
    """Fit a C-component conditional Mixture of Multivariate Student-t(df) via deterministic EM."""
    d_s, d_p = len(shared_idx), len(priv_idx)
    if d_p == 0 or n_components <= 1 or pilot_draws.shape[0] < 2 * n_components:
        base = fit_conditional_pseudo_prior(
            pilot_draws, shared_idx, priv_idx, df=df, ridge=ridge, scale_inflate=scale_inflate
        )
        return ConditionalMixStudentT(
            d_priv=d_p,
            d_shared=d_s,
            log_weights=jnp.zeros((1,), dtype=jnp.float64),
            components=(base,),
            df=df,
        )

    draws_np = np.asarray(pilot_draws, dtype=np.float64)
    p_draws = draws_np[:, list(priv_idx)]
    n = draws_np.shape[0]
    if d_s > 0:
        s_draws = draws_np[:, list(shared_idx)]
        mu_s0 = np.mean(s_draws, axis=0)
        ds0 = s_draws - mu_s0[None, :]
        mu_p0 = np.mean(p_draws, axis=0)
        dp0 = p_draws - mu_p0[None, :]
        cov_ss0 = (ds0.T @ ds0) / max(n - 1, 1) + ridge * np.eye(d_s, dtype=np.float64)
        cov_ps0 = (dp0.T @ ds0) / max(n - 1, 1)
        A0 = np.linalg.solve(cov_ss0, cov_ps0.T).T
        resid0 = dp0 - ds0 @ A0.T
    else:
        s_draws = np.zeros((n, 0), dtype=np.float64)
        resid0 = p_draws - np.mean(p_draws, axis=0, keepdims=True)

    # Deterministic 1st-PC quantile initialization on conditional residuals
    _, _, vt = np.linalg.svd(resid0, full_matrices=False)
    proj = resid0 @ vt[0]
    quantiles = np.quantile(proj, np.linspace(0.0, 1.0, n_components + 1))
    gamma = np.full((n, n_components), 0.1 / max(n_components - 1, 1), dtype=np.float64)
    for c in range(n_components):
        if c < n_components - 1:
            mask = (proj >= quantiles[c]) & (proj < quantiles[c + 1])
        else:
            mask = proj >= quantiles[c]
        gamma[mask, :] = 0.1 / max(n_components - 1, 1)
        gamma[mask, c] = 0.9
    gamma /= np.sum(gamma, axis=1, keepdims=True)

    u_weights = np.ones((n, n_components), dtype=np.float64)
    const_t = float(
        gammaln(0.5 * (df + d_p)) - gammaln(0.5 * df) - 0.5 * d_p * np.log(df * np.pi)
    )
    eye_s = np.eye(d_s, dtype=np.float64)
    eye_p = np.eye(d_p, dtype=np.float64)

    mu_s_list: list[np.ndarray] = []
    mu_p_list: list[np.ndarray] = []
    A_list: list[np.ndarray] = []
    cov_list: list[np.ndarray] = []
    log_pi = np.full(n_components, -np.log(n_components), dtype=np.float64)

    for _ in range(n_em_iters):
        # M-step
        mu_s_list, mu_p_list, A_list, cov_list = [], [], [], []
        L_inv_list, log_det_list = [], []
        n_k = np.sum(gamma, axis=0)
        pi = np.maximum(n_k / float(n), min_weight)
        pi /= np.sum(pi)
        log_pi = np.log(pi)

        for c in range(n_components):
            w_c = gamma[:, c] * u_weights[:, c]
            w_sum = max(float(np.sum(w_c)), 1e-12)
            mu_p_c = (w_c @ p_draws) / w_sum
            dp = p_draws - mu_p_c[None, :]
            if d_s > 0:
                mu_s_c = (w_c @ s_draws) / w_sum
                ds = s_draws - mu_s_c[None, :]
                cov_ss = ((ds.T * w_c[None, :]) @ ds) / w_sum + ridge * eye_s
                cov_ps = ((dp.T * w_c[None, :]) @ ds) / w_sum
                A_c = np.linalg.solve(cov_ss, cov_ps.T).T
                resid_c = dp - ds @ A_c.T
            else:
                mu_s_c = np.zeros((0,), dtype=np.float64)
                A_c = np.zeros((d_p, 0), dtype=np.float64)
                resid_c = dp

            cov_c = ((resid_c.T * w_c[None, :]) @ resid_c) / max(float(n_k[c]), 1.0)
            cov_c = 0.5 * (cov_c + cov_c.T) + 1e-4 * eye_p
            L_c = np.linalg.cholesky(cov_c)
            L_inv_c = np.linalg.inv(L_c)
            log_det_c = float(np.sum(np.log(np.diag(L_c))))

            mu_s_list.append(mu_s_c)
            mu_p_list.append(mu_p_c)
            A_list.append(A_c)
            cov_list.append(cov_c)
            L_inv_list.append(L_inv_c)
            log_det_list.append(log_det_c)

        # E-step
        log_joint = np.empty((n, n_components), dtype=np.float64)
        for c in range(n_components):
            mean_p = (
                mu_p_list[c][None, :]
                if d_s == 0
                else mu_p_list[c][None, :] + (s_draws - mu_s_list[c][None, :]) @ A_list[c].T
            )
            z = (p_draws - mean_p) @ L_inv_list[c].T
            quad = np.sum(z**2, axis=-1)
            log_joint[:, c] = log_pi[c] + const_t - log_det_list[c] - 0.5 * (df + d_p) * np.log1p(quad / df)
            u_weights[:, c] = (df + d_p) / (df + quad)

        lse = np.max(log_joint, axis=1, keepdims=True)
        lse = lse + np.log(np.sum(np.exp(log_joint - lse), axis=1, keepdims=True))
        gamma = np.exp(log_joint - lse)

    # Finalize components with scale inflation for tail dominance
    components: list[ConditionalPseudoPrior] = []
    for c in range(n_components):
        cov_inf = 0.5 * (cov_list[c] + cov_list[c].T) * (scale_inflate**2) + 1e-4 * eye_p
        L_c = np.linalg.cholesky(cov_inf)
        L_inv_c = np.linalg.inv(L_c)
        log_det_c = float(np.sum(np.log(np.diag(L_c))))
        components.append(
            ConditionalPseudoPrior(
                d_priv=d_p,
                d_shared=d_s,
                mu_s=jnp.asarray(mu_s_list[c], dtype=jnp.float64),
                mu_p=jnp.asarray(mu_p_list[c], dtype=jnp.float64),
                A=jnp.asarray(A_list[c], dtype=jnp.float64),
                L=jnp.asarray(L_c, dtype=jnp.float64),
                L_inv=jnp.asarray(L_inv_c, dtype=jnp.float64),
                log_det_L=jnp.asarray(log_det_c, dtype=jnp.float64),
                df=df,
            )
        )

    lw_norm = log_pi - float(np.log(np.sum(np.exp(log_pi))))
    return ConditionalMixStudentT(
        d_priv=d_p,
        d_shared=d_s,
        log_weights=jnp.asarray(lw_norm, dtype=jnp.float64),
        components=tuple(components),
        df=df,
    )


_BATCH_LOG_PROB_CACHE: dict[int, Callable[[jax.Array], jax.Array]] = {}


def _get_batched_log_prob(model: ModelSpec) -> Callable[[jax.Array], jax.Array]:
    if model.log_prob_batch is not None:
        return model.log_prob_batch
    key = id(model.log_prob)
    fn = _BATCH_LOG_PROB_CACHE.get(key)
    if fn is None:
        fn = jax.vmap(model.log_prob)
        _BATCH_LOG_PROB_CACHE[key] = fn
    return fn


def _eval_batched(fn: Callable[[jax.Array], jax.Array], xs: jax.Array) -> jax.Array:
    if getattr(fn, "_supports_batch", False):
        return fn(xs)
    return jax.vmap(fn)(xs)


def make_lifted_pair(
    m_i: ModelSpec,
    m_j: ModelSpec,
    schema: EdgeSchema,
    q_priv_j: PseudoPrior,
    q_priv_i: PseudoPrior,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Construct lifted unnormalized log-densities (log_P_i, log_P_j) on R^{d_lifted}."""
    idx_i = jnp.asarray(schema.reconstruct_src_idx)
    idx_j = jnp.asarray(schema.reconstruct_dst_idx)
    ds, dpi = schema.d_shared, schema.d_priv_src
    m_i_batch = _get_batched_log_prob(m_i)
    m_j_batch = _get_batched_log_prob(m_j)

    def log_P_i(theta_ij: jax.Array) -> jax.Array:
        if theta_ij.ndim == 1:
            th_s = theta_ij[:ds]
            th_pj = theta_ij[ds + dpi :]
            th_i = theta_ij[idx_i]
            return m_i.log_prob(th_i) + q_priv_j.log_prob(th_pj, th_s)
        th_s = theta_ij[:, :ds]
        th_pj = theta_ij[:, ds + dpi :]
        th_i = theta_ij[:, idx_i]
        return m_i_batch(th_i) + q_priv_j.log_prob(th_pj, th_s)

    def log_P_j(theta_ij: jax.Array) -> jax.Array:
        if theta_ij.ndim == 1:
            th_s = theta_ij[:ds]
            th_pi = theta_ij[ds : ds + dpi]
            th_j = theta_ij[idx_j]
            return m_j.log_prob(th_j) + q_priv_i.log_prob(th_pi, th_s)
        th_s = theta_ij[:, :ds]
        th_pi = theta_ij[:, ds : ds + dpi]
        th_j = theta_ij[:, idx_j]
        return m_j_batch(th_j) + q_priv_i.log_prob(th_pi, th_s)

    log_P_i._supports_batch = True  # type: ignore[attr-defined]
    log_P_j._supports_batch = True  # type: ignore[attr-defined]
    return log_P_i, log_P_j


def lift_node_draws(
    key: jax.Array,
    draws_node: jax.Array,
    schema: EdgeSchema,
    q_other_priv: PseudoPrior,
    is_src: bool,
) -> jax.Array:
    """Lift endpoint draws (N, d_node) into unified edge coordinates (N, d_lifted)."""
    draws = jnp.asarray(draws_node, dtype=jnp.float64)
    n = draws.shape[0]
    s_idx = jnp.asarray(schema.shared_src_idx if is_src else schema.shared_dst_idx)
    p_idx = jnp.asarray(schema.priv_src_idx if is_src else schema.priv_dst_idx)
    th_s = draws[:, s_idx] if schema.d_shared > 0 else jnp.zeros((n, 0), dtype=jnp.float64)
    th_own = draws[:, p_idx] if p_idx.size > 0 else jnp.zeros((n, 0), dtype=jnp.float64)
    th_other = q_other_priv.sample(key, th_s)
    blocks = [th_s, th_own, th_other] if is_src else [th_s, th_other, th_own]
    return jnp.concatenate(blocks, axis=-1)


# =============================================================================
# 2. Sparse 2-Edge-Connected Perturbation Graph Builder
# =============================================================================


def _bhattacharyya_gaussian(
    mu1: np.ndarray, cov1: np.ndarray, mu2: np.ndarray, cov2: np.ndarray
) -> float:
    d = mu1.shape[0]
    if d == 0:
        return 0.0
    reg = 1e-4 * np.eye(d, dtype=np.float64)
    s1, s2 = cov1 + reg, cov2 + reg
    sm = 0.5 * (s1 + s2)
    diff = mu1 - mu2
    quad = 0.125 * float(diff @ np.linalg.solve(sm, diff))
    _, ld_m = np.linalg.slogdet(sm)
    _, ld_1 = np.linalg.slogdet(s1)
    _, ld_2 = np.linalg.slogdet(s2)
    return max(0.0, quad + 0.5 * (ld_m - 0.5 * (ld_1 + ld_2)))


def _tree_path_edges(
    adj: dict[int, list[tuple[int, int, int]]], u: int, v: int
) -> list[tuple[int, int]]:
    """BFS path in spanning tree returning list of (edge_idx, sign) from u to v."""
    queue: list[tuple[int, list[tuple[int, int]]]] = [(u, [])]
    visited = {u}
    while queue:
        cur, path = queue.pop(0)
        if cur == v:
            return path
        for nxt, e_idx, sgn in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [(e_idx, sgn)]))
    return []


def build_2connected_perturbation_graph(
    models: list[ModelSpec],
    pilot_draws: list[jax.Array],
    lift_penalty: float = 0.35,
    extra_chords_ratio: float = 0.6,
    spanning_tree_only: bool = False,
) -> tuple[list[tuple[int, int]], list[int], list[list[tuple[int, int]]]]:
    """Construct a sparse 2-edge-connected perturbation graph (or MST if spanning_tree_only).

    1. Kruskal MST (M-1 edges) minimizing shared-parameter Bhattacharyya distance + lift penalty.
    2. Greedy chord augmentation ensuring every tree edge lies in >= 1 cycle (2-edge-connected).
    3. Extra low-cost chords up to target_chords for overlapping-cycle blame localization.

    Returns (edges[(i, j)], tree_edge_indices, fundamental_cycles).
    """
    m_count = len(models)
    means = [np.asarray(jnp.mean(d, axis=0), dtype=np.float64) for d in pilot_draws]
    covs = [
        np.atleast_2d(np.cov(np.asarray(d, dtype=np.float64).T)) for d in pilot_draws
    ]

    cand_edges: list[tuple[float, int, int]] = []
    for i in range(m_count):
        for j in range(i + 1, m_count):
            sch = build_edge_schema(models[i], models[j], i, j)
            if sch.d_shared > 0:
                si = list(sch.shared_src_idx)
                sj = list(sch.shared_dst_idx)
                db = _bhattacharyya_gaussian(
                    means[i][si],
                    covs[i][np.ix_(si, si)],
                    means[j][sj],
                    covs[j][np.ix_(sj, sj)],
                )
            else:
                db = 5.0
            cost = db + lift_penalty * (sch.d_priv_src + sch.d_priv_dst)
            cand_edges.append((cost, i, j))
    cand_edges.sort(key=lambda t: t[0])

    # 1. Kruskal MST
    parent = list(range(m_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges: list[tuple[int, int]] = []
    non_tree: list[tuple[float, int, int]] = []
    tree_adj: dict[int, list[tuple[int, int, int]]] = {m: [] for m in range(m_count)}

    for cost, i, j in cand_edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            e_idx = len(edges)
            edges.append((i, j))
            tree_adj[i].append((j, e_idx, +1))
            tree_adj[j].append((i, e_idx, -1))
        else:
            non_tree.append((cost, i, j))

    tree_indices = list(range(len(edges)))
    if spanning_tree_only or m_count <= 2:
        return edges, tree_indices, []

    tree_cov_count = np.zeros(len(tree_indices), dtype=int)
    cycles: list[list[tuple[int, int]]] = []
    target_chords = max(1, int(np.ceil(extra_chords_ratio * m_count)))
    used_chords: set[tuple[int, int]] = set()

    # 2. Pass A: Cover every tree edge inside at least one cycle (2-edge-connectivity)
    while np.any(tree_cov_count == 0) and non_tree:
        best_score, best_item, best_path = -1.0, None, []
        for cost, u, v in non_tree:
            if (u, v) in used_chords:
                continue
            path = _tree_path_edges(tree_adj, u, v)
            newly_covered = sum(1 for e_idx, _ in path if tree_cov_count[e_idx] == 0)
            if newly_covered > 0:
                score = newly_covered / (cost + 0.25 * len(path))
                if score > best_score:
                    best_score, best_item, best_path = score, (cost, u, v), path
        if best_item is None:
            break
        _, u, v = best_item
        used_chords.add((u, v))
        c_idx = len(edges)
        edges.append((u, v))
        for e_idx, _ in best_path:
            tree_cov_count[e_idx] += 1
        cycles.append(best_path + [(c_idx, -1)])

    # 3. Pass B: Add lowest-cost extra chords up to target_chords for overlapping-cycle blame
    for _, u, v in non_tree:
        if len(cycles) >= target_chords:
            break
        if (u, v) in used_chords:
            continue
        used_chords.add((u, v))
        path = _tree_path_edges(tree_adj, u, v)
        c_idx = len(edges)
        edges.append((u, v))
        cycles.append(path + [(c_idx, -1)])

    return edges, tree_indices, cycles


# =============================================================================
# 3. Adaptive 3-Tier Exact Edge Estimators (IS / Meng-Wong BAR / Replicated SMC)
# =============================================================================


@dataclass(frozen=True)
class EdgeEstimate:
    """Result of estimating a single directed edge delta = log(Z_j / Z_i).

    For Tier A/B estimators that reuse endpoint posterior draws, `psi_src` and
    `psi_dst` store the centered plug-in per-sample empirical influence vectors
    corresponding to the population expansion:
      delta_hat - delta = (1/N_i) sum_n psi_src^*(theta_{i,n}) + (1/N_j) sum_n psi_dst^*(theta_{j,n}) + o_p(N^{-1/2}).
    For Bidirectional Tier C SMC bridges, `bi_discrepancy_z` records the
    forward-reverse discrepancy diagnostic |delta_fwd + delta_rev| / sqrt(v_fwd + v_rev).
    """

    delta: float
    var: float
    overlap: float
    tier_used: str
    n_evals: int = 0
    khat: float = float("nan")
    psi_src: np.ndarray | None = None
    psi_dst: np.ndarray | None = None
    delta_fwd: float = float("nan")
    delta_rev: float = float("nan")
    var_fwd: float = float("nan")
    var_rev: float = float("nan")
    bi_discrepancy_z: float = float("nan")
    bar_residual: float = float("nan")
    bar_converged: bool = True


def _pareto_khat(log_weights: np.ndarray) -> float:
    """PSIS Pareto shape k_hat (Zhang & Stephens 2009; Vehtari et al. 2017 / ArviZ).

    Invariant to additive shifts in log_weights. Returns +inf on invalid or failed
    tail fits so the router safely escalates to Tier B BAR.
    """
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    lw = lw - np.max(lw)
    if float(np.max(lw) - np.min(lw)) <= 1e-12:
        return 0.0
    w_sorted = np.sort(np.exp(lw))
    s = len(w_sorted)
    m_tail = max(5, min(int(np.ceil(3.0 * np.sqrt(s))), s // 5))
    u = w_sorted[s - m_tail - 1]
    x = w_sorted[s - m_tail :] - u
    x = x[x > 0.0]
    n = len(x)
    if n < 5:
        return float("inf")
    m_grid = 30 + int(np.floor(np.sqrt(n)))
    q25 = x[max(0, int(np.floor(n / 4.0 + 0.5)) - 1)]
    if q25 <= 1e-15:
        q25 = float(np.mean(x))
    if q25 <= 1e-15 or x[-1] <= 1e-15:
        return float("inf")
    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)
    prod = np.clip(1.0 - theta[:, None] * x[None, :], 1e-15, None)
    k_grid = -np.mean(np.log(prod), axis=1)
    valid = np.abs(k_grid) > 1e-12
    ratio = np.where(valid, theta / np.where(valid, k_grid, 1.0), -1.0)
    valid = valid & (ratio > 0.0)
    log_lik = np.full(m_grid, -np.inf, dtype=np.float64)
    log_lik[valid] = n * (np.log(ratio[valid]) + k_grid[valid] - 1.0)
    if not np.any(np.isfinite(log_lik)):
        return float("inf")
    log_lik -= np.max(log_lik)
    weights = np.exp(log_lik)
    w_sum = float(np.sum(weights))
    if not np.isfinite(w_sum) or w_sum <= 0.0:
        return float("inf")
    weights /= w_sum
    theta_hat = float(np.sum(weights * theta))
    if not np.isfinite(theta_hat) or theta_hat * x[-1] >= 1.0:
        return float("inf")
    k_hat = float(np.mean(np.log1p(-theta_hat * x)))
    # Weakly informative prior shrinkage toward 0.5 (Vehtari et al. 2017 / ArviZ)
    k_hat = (n * k_hat + 10.0 * 0.5) / (n + 10.0)
    return float(k_hat) if np.isfinite(k_hat) else float("inf")


def estimate_edge_direct_is(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
) -> EdgeEstimate:
    """Tier A: Fast 1-way importance sampling from lifted M_i -> M_j with exact IF."""
    diff = _eval_batched(log_P_j, draws_i_lifted) - _eval_batched(log_P_i, draws_i_lifted)
    n = diff.shape[0]
    delta = float(logsumexp(diff) - jnp.log(n))
    w_norm = jax.nn.softmax(diff)
    ess = float(1.0 / jnp.sum(w_norm**2))
    # Exact delta-method empirical influence function on source draws:
    # psi_i[n] = (w_n - w_bar) / w_bar = N * w_norm[n] - 1
    psi_src = np.asarray(n * w_norm - 1.0, dtype=np.float64)
    var_if = float(np.sum(psi_src**2) / (n * max(n - 1, 1)))
    var = max(var_if, float(1.0 / max(ess, 1.5) - 1.0 / n), 1e-6)
    khat = _pareto_khat(np.asarray(diff, dtype=np.float64))
    return EdgeEstimate(
        delta=delta,
        var=var,
        overlap=ess / n,
        tier_used="tier_a_is",
        n_evals=2 * n,
        khat=khat,
        psi_src=psi_src,
        psi_dst=None,
    )


def solve_meng_wong_np(
    l1: np.ndarray,
    l2: np.ndarray,
    max_iters: int = 200,
    tol: float = 1e-10,
) -> tuple[float, np.ndarray, np.ndarray, float, float, float, float, float, bool]:
    """Solve log-space Meng-Wong BAR estimating equation to `tol` in centered coordinates
    with a bracketed `brentq` fallback enforcing the same residual tolerance `tol`.

    Finds the unique root r of the strictly decreasing function
      h(r) = (logsumexp(-logaddexp(log_s1 + r - l1, log_s2)) - log(n1))
           - (logsumexp(-logaddexp(log_s1, log_s2 + l2 - r)) - log(n2)) = 0.
    Solving in centered coordinates (l1_c = l1 - shift, l2_c = l2 - shift) preserves
    shift invariance of residuals, weights, and overlap even for large common offsets.
    """
    l1_np = np.asarray(l1, dtype=np.float64).ravel()
    l2_np = np.asarray(l2, dtype=np.float64).ravel()
    n1, n2 = l1_np.size, l2_np.size
    if n1 == 0 or n2 == 0 or not (np.all(np.isfinite(l1_np)) and np.all(np.isfinite(l2_np))):
        nan_f1 = np.full(n1, np.nan, dtype=np.float64)
        nan_f2 = np.full(n2, np.nan, dtype=np.float64)
        return float("nan"), nan_f1, nan_f2, float("nan"), float("nan"), float("nan"), float("nan"), float("inf"), False

    log_s1 = float(np.log(n1 / (n1 + n2)))
    log_s2 = float(np.log(n2 / (n1 + n2)))
    log_n1 = float(np.log(n1))
    log_n2 = float(np.log(n2))

    shift = float(0.5 * (np.median(l1_np) + np.median(l2_np)))
    l1_c = l1_np - shift
    l2_c = l2_np - shift

    def _lse(arr: np.ndarray) -> float:
        m = float(np.max(arr))
        return m + float(np.log(np.sum(np.exp(arr - m))))

    def _residual(rc_val: float) -> float:
        lf1 = -np.logaddexp(log_s1 + rc_val - l1_c, log_s2)
        lf2 = -np.logaddexp(log_s1, log_s2 + l2_c - rc_val)
        return (_lse(lf1) - log_n1) - (_lse(lf2) - log_n2)

    r_c = 0.0
    res = float("inf")
    converged = False
    for _ in range(max_iters):
        res = _residual(r_c)
        if not np.isfinite(res):
            break
        if abs(res) <= tol:
            converged = True
            break
        r_c = r_c + res

    if not converged or not np.isfinite(r_c):
        # Bracketed root find on the strictly decreasing function h(r_c) in centered coordinates
        lo = float(min(np.min(l1_c), np.min(l2_c))) - 10.0
        hi = float(max(np.max(l1_c), np.max(l2_c))) + 10.0
        span = max(hi - lo, 20.0)
        for _ in range(30):
            if _residual(lo) > 0.0:
                break
            lo -= span
            span *= 2.0
        span = max(hi - lo, 20.0)
        for _ in range(30):
            if _residual(hi) < 0.0:
                break
            hi += span
            span *= 2.0
        if _residual(lo) > 0.0 and _residual(hi) < 0.0:
            r_c = float(optimize.brentq(_residual, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200))
            res = _residual(r_c)
            converged = bool(np.isfinite(res) and abs(res) <= tol)

    r = shift + r_c
    f1 = np.exp(-np.logaddexp(log_s1 + r_c - l1_c, log_s2))
    f2 = np.exp(-np.logaddexp(log_s1, log_s2 + l2_c - r_c))
    mf1 = float(np.mean(f1))
    mf2 = float(np.mean(f2))
    vf1 = float(np.var(f1, ddof=1)) if n1 > 1 else 0.0
    vf2 = float(np.var(f2, ddof=1)) if n2 > 1 else 0.0
    return r, f1, f2, mf1, mf2, vf1, vf2, abs(float(res)), converged


def estimate_edge_meng_wong(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
    draws_j_lifted: jax.Array,
    n_iters: int = 200,
    tol: float = 1e-10,
    ess_ratio_i: float = 1.0,
    ess_ratio_j: float = 1.0,
) -> EdgeEstimate:
    """Tier B: Log-space Meng-Wong (BAR) optimal bridge sampling + plug-in IF & variance."""
    l1 = np.asarray(
        _eval_batched(log_P_j, draws_i_lifted) - _eval_batched(log_P_i, draws_i_lifted),
        dtype=np.float64,
    )
    l2 = np.asarray(
        _eval_batched(log_P_j, draws_j_lifted) - _eval_batched(log_P_i, draws_j_lifted),
        dtype=np.float64,
    )
    n1, n2 = l1.shape[0], l2.shape[0]
    r_hat, f1, f2, mf1, mf2, var_f1, var_f2, bar_res, bar_conv = solve_meng_wong_np(
        l1, l2, max_iters=n_iters, tol=tol
    )
    overlap = float(0.5 * (mf1 + mf2))

    # Plug-in centered empirical influence vectors corresponding to the population M-estimator IF:
    # psi_src = +(f1 - mean_f1) / mean_f1,  psi_dst = -(f2 - mean_f2) / mean_f2
    psi_src = np.asarray((f1 - mf1) / max(mf1, 1e-15), dtype=np.float64)
    psi_dst = np.asarray(-(f2 - mf2) / max(mf2, 1e-15), dtype=np.float64)

    n1_eff = max(n1 * ess_ratio_i, 2.0)
    n2_eff = max(n2 * ess_ratio_j, 2.0)
    var_hat = float(
        var_f1 / (n1_eff * (mf1**2 + 1e-24))
        + var_f2 / (n2_eff * (mf2**2 + 1e-24))
    )
    return EdgeEstimate(
        delta=float(r_hat),
        var=max(var_hat, 1e-6),
        overlap=overlap,
        tier_used="tier_b_bridge",
        n_evals=2 * (n1 + n2),
        psi_src=psi_src,
        psi_dst=psi_dst,
        bar_residual=bar_res,
        bar_converged=bar_conv,
    )


_SMC_RUNNER_CACHE: dict[tuple[int, int, int, int], Callable] = {}


def estimate_edge_smc_bridge(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    init_draws_i: jax.Array,
    rng_key: jax.Array,
    n_betas: int = 16,
    n_rejuv: int = 3,
    rw_scale: float = 0.35,
    step_std: jax.Array | None = None,
    return_particles: bool = False,
) -> EdgeEstimate | tuple[EdgeEstimate, jax.Array]:
    """Tier C: Replicated Model-Tempering SMC Bridge from P_i^{(ij)} -> P_j^{(ij)}.

    Uses a fixed temperature schedule and R parallel replicates. When `step_std`
    is supplied (fitted from Phase 1 pilot draws), proposal scales are frozen
    independently of execution particles.
    """
    n_reps, n_sub, d = init_draws_i.shape
    betas = jnp.linspace(0.0, 1.0, n_betas + 1, dtype=jnp.float64)
    if step_std is None:
        step_std_use = jnp.maximum(
            jnp.std(init_draws_i.reshape(-1, d), axis=0), 1e-3
        ) * (rw_scale / jnp.sqrt(max(d, 1)))
    else:
        step_std_use = jnp.asarray(step_std, dtype=jnp.float64)

    cache_key = (id(log_P_i), id(log_P_j), n_betas, n_rejuv)
    runner = _SMC_RUNNER_CACHE.get(cache_key)
    if runner is None:
        vg_i = jax.vmap(log_P_i)
        vg_j = jax.vmap(log_P_j)

        def _run_one_rep(
            x0: jax.Array, rep_key: jax.Array, s_std: jax.Array, b_grid: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            n_p = x0.shape[0]
            lp_i0 = vg_i(x0)
            lp_j0 = vg_j(x0)
            step_keys = jax.random.split(rep_key, n_betas)

            def _smc_step(carry, inp):
                x, lpi, lpj, log_z = carry
                b_prev, b_next, sk = inp
                db = b_next - b_prev
                log_w = db * (lpj - lpi)
                log_z = log_z + (logsumexp(log_w) - jnp.log(n_p))
                w_norm = jax.nn.softmax(log_w)
                ess_frac = 1.0 / (n_p * jnp.sum(w_norm**2))

                k_res, k_mh = jax.random.split(sk)
                cdf = jnp.cumsum(w_norm)
                u = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_p)) / n_p
                anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n_p - 1)
                x, lpi, lpj = x[anc], lpi[anc], lpj[anc]

                def _rejuv(rcarry, rk):
                    xr, lpi_r, lpj_r = rcarry
                    k_prop, k_u = jax.random.split(rk)
                    x_prop = xr + jax.random.normal(k_prop, xr.shape, dtype=jnp.float64) * s_std[None, :]
                    lpi_p, lpj_p = vg_i(x_prop), vg_j(x_prop)
                    cur_t = (1.0 - b_next) * lpi_r + b_next * lpj_r
                    prop_t = (1.0 - b_next) * lpi_p + b_next * lpj_p
                    acc = jnp.log(jax.random.uniform(k_u, (n_p,), dtype=jnp.float64)) < (prop_t - cur_t)
                    return (
                        jnp.where(acc[:, None], x_prop, xr),
                        jnp.where(acc, lpi_p, lpi_r),
                        jnp.where(acc, lpj_p, lpj_r),
                    ), None

                (x, lpi, lpj), _ = jax.lax.scan(
                    _rejuv, (x, lpi, lpj), jax.random.split(k_mh, n_rejuv)
                )
                return (x, lpi, lpj, log_z), ess_frac

            (x_final, _, _, log_z_final), ess_hist = jax.lax.scan(
                _smc_step,
                (x0, lp_i0, lp_j0, jnp.asarray(0.0, dtype=jnp.float64)),
                (b_grid[:-1], b_grid[1:], step_keys),
            )
            return log_z_final, jnp.min(ess_hist), x_final

        runner = jax.jit(jax.vmap(_run_one_rep, in_axes=(0, 0, None, None)))
        _SMC_RUNNER_CACHE[cache_key] = runner

    rep_keys = jax.random.split(rng_key, n_reps)
    log_zs, min_esses, x_finals = runner(init_draws_i, rep_keys, step_std_use, betas)
    delta_pool = float(logsumexp(log_zs) - jnp.log(n_reps))
    # Delta-method variance on the ratio scale for log-mean-exp of R replicates,
    # floored by replicate log-variance / R when weights are degenerate.
    if n_reps > 1:
        w_rep = jax.nn.softmax(log_zs)
        var_delta_ratio = float(jnp.sum((n_reps * w_rep - 1.0) ** 2) / (n_reps * (n_reps - 1)))
        var_log_rep = float(jnp.var(log_zs, ddof=1) / n_reps)
        var_rep = max(var_delta_ratio, var_log_rep)
    else:
        var_rep = 1e-2
    n_evals = 2 * n_reps * n_sub * (1 + n_betas * n_rejuv)
    est = EdgeEstimate(
        delta=delta_pool,
        var=max(var_rep, 1e-6),
        overlap=float(jnp.mean(min_esses)),
        tier_used="tier_c_smc",
        n_evals=n_evals,
    )
    if return_particles:
        return est, x_finals
    return est


def _split_bidirectional_init_pools(
    draws_lifted: jax.Array, n_reps: int, n_avail: int
) -> jax.Array:
    """Partition `n_avail` draws evenly across `n_reps` disjoint segments (spanning all chains)
    with 2x stride thinning so each replicate draws `n_avail // (2 * n_reps)` particles without
    slicing only the first half of a multi-chain array."""
    seg_len = n_avail // n_reps
    n_sub_dir = seg_len // 2
    return draws_lifted[: n_reps * seg_len].reshape(n_reps, seg_len, -1)[
        :, : 2 * n_sub_dir : 2, :
    ]


def estimate_edge_smc_bridge_bidirectional(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
    draws_j_lifted: jax.Array,
    rng_key: jax.Array,
    n_reps: int = 4,
    n_betas: int = 16,
    n_rejuv: int = 3,
    rw_scale: float = 0.35,
    step_std_fwd: jax.Array | None = None,
    step_std_rev: jax.Array | None = None,
    pooling: str = "equal",
) -> EdgeEstimate:
    """Tier C (Bidirectional): 50/50 matched-budget forward (i->j) & reverse (j->i) SMC.

    Splits the particle budget 50/50 between forward and reverse replicated SMC
    bridges so total log-density evaluations match unidirectional Tier C SMC.
    Combines forward (delta_fwd) and reverse (delta_rev estimating -delta) via
    prespecified equal weighting (`pooling="equal"`, default) or inverse-variance
    weighting (`pooling="ivw"`), and emits the forward-reverse discrepancy
    diagnostic z_bi = |delta_fwd + delta_rev| / sqrt(var_fwd + var_rev).
    """
    n_avail = min(draws_i_lifted.shape[0], draws_j_lifted.shape[0])
    if n_avail < 2 * n_reps:
        raise ValueError(
            f"Bidirectional Tier C SMC requires at least 2 * n_reps = {2 * n_reps} draws per endpoint; got {n_avail}."
        )
    k_fwd, k_rev = jax.random.split(rng_key)

    init_fwd = _split_bidirectional_init_pools(draws_i_lifted, n_reps, n_avail)
    init_rev = _split_bidirectional_init_pools(draws_j_lifted, n_reps, n_avail)

    est_fwd = estimate_edge_smc_bridge(
        log_P_i,
        log_P_j,
        init_fwd,
        k_fwd,
        n_betas=n_betas,
        n_rejuv=n_rejuv,
        rw_scale=rw_scale,
        step_std=step_std_fwd,
    )
    est_rev = estimate_edge_smc_bridge(
        log_P_j,
        log_P_i,
        init_rev,
        k_rev,
        n_betas=n_betas,
        n_rejuv=n_rejuv,
        rw_scale=rw_scale,
        step_std=step_std_rev,
    )

    v_fwd = max(est_fwd.var, 1e-6)
    v_rev = max(est_rev.var, 1e-6)
    if pooling == "equal":
        delta_pool = float(0.5 * (est_fwd.delta - est_rev.delta))
        var_pool = float(0.25 * (v_fwd + v_rev))
    elif pooling == "ivw":
        w_fwd = 1.0 / v_fwd
        w_rev = 1.0 / v_rev
        delta_pool = float((w_fwd * est_fwd.delta + w_rev * (-est_rev.delta)) / (w_fwd + w_rev))
        var_pool = float(1.0 / (w_fwd + w_rev))
    else:
        raise ValueError(f"Unknown bidirectional pooling mode: {pooling!r}")
    bi_z = float(abs(est_fwd.delta + est_rev.delta) / np.sqrt(v_fwd + v_rev))

    return EdgeEstimate(
        delta=delta_pool,
        var=max(var_pool, 1e-6),
        overlap=min(est_fwd.overlap, est_rev.overlap),
        tier_used="tier_c_smc_bi",
        n_evals=est_fwd.n_evals + est_rev.n_evals,
        delta_fwd=est_fwd.delta,
        delta_rev=est_rev.delta,
        var_fwd=v_fwd,
        var_rev=v_rev,
        bi_discrepancy_z=bi_z,
    )


@dataclass(frozen=True)
class FrozenAdaptiveTierCLadder:
    """Immutable Phase-1 ESS-adaptive temperature ladder and per-step proposals for Tier C SMC.

    Discovered strictly on Phase-1 pilot draws and frozen for Phase-2 execution (zero adaptation
    during execution). Supports both Cholesky-preconditioned RMH (`kernel="rmh"`) and
    whitened-coordinate preconditioned HMC (`kernel="hmc"`).
    """

    betas: np.ndarray                     # shape (K+1,), 0.0 ... 1.0
    chols: np.ndarray                     # shape (K, d, d), per-step Cholesky at beta_{k+1}
    kernel: str = "rmh"                   # "rmh" or "hmc"
    n_rejuv: int = 16
    step_sizes: np.ndarray | None = None  # shape (K,) frozen HMC step sizes
    n_leapfrog: int = 4
    reached_target: bool = True           # False if max_steps bound before reaching beta=1.0
    min_ess_frac: float = float("nan")    # minimum observed ESS fraction across pilot steps


def _ess_frac_from_logw(log_w: np.ndarray) -> float:
    m = float(np.max(log_w))
    w = np.exp(log_w - m)
    s = float(np.sum(w))
    if s <= 0.0 or not np.isfinite(s):
        return 0.0
    w /= s
    return float(1.0 / (len(w) * np.sum(w * w)))


def _bisect_next_beta(
    diff: np.ndarray, beta_cur: float, target_ess: float, min_db: float = 1e-6
) -> float:
    rem = 1.0 - beta_cur
    if rem <= min_db:
        return 1.0
    if _ess_frac_from_logw(rem * diff) >= target_ess:
        return 1.0
    lo, hi = 0.0, rem
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _ess_frac_from_logw(mid * diff) >= target_ess:
            lo = mid
        else:
            hi = mid
    db = max(lo, min_db)
    return min(1.0, beta_cur + db)


def _particles_chol(x: np.ndarray, scale_mult: float | None = 2.38) -> np.ndarray:
    """Compute regularized Cholesky factor of particle covariance.

    When `scale_mult` is a float (RMH), scales covariance by `(scale_mult^2) / d`.
    When `scale_mult` is None (preconditioned HMC), returns the unscaled covariance Cholesky.
    """
    _, d = x.shape
    cov = np.cov(x, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    scale = (scale_mult**2) / max(d, 1) if scale_mult is not None else 1.0
    diag_floor = np.maximum(np.diag(cov) * 1e-4, 1e-10)
    cov_reg = scale * cov + np.diag(diag_floor)
    cov_reg = 0.5 * (cov_reg + cov_reg.T)
    try:
        return np.linalg.cholesky(cov_reg)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(cov_reg)
        eigvals = np.maximum(eigvals, 1e-10)
        return np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)


def _make_precond_hmc_block(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    n_rejuv: int,
    n_leapfrog: int,
):
    """Preconditioned HMC in whitened coordinates q = L^{-1} x (unit mass matrix)."""
    vg_i = jax.vmap(jax.value_and_grad(log_P_i))
    vg_j = jax.vmap(jax.value_and_grad(log_P_j))

    def _hmc_block(x, lpi, lpj, beta_next, chol, eps, key):
        n_p, d = x.shape

        def _val_and_grad_t(pos):
            vi, gi = vg_i(pos)
            vj, gj = vg_j(pos)
            vt = (1.0 - beta_next) * vi + beta_next * vj
            gt = (1.0 - beta_next) * gi + beta_next * gj
            return vi, vj, vt, gt

        def _one_hmc(carry, rk):
            xr, lpi_r, lpj_r = carry
            k_p, k_u = jax.random.split(rk)
            p0 = jax.random.normal(k_p, (n_p, d), dtype=jnp.float64)
            _, _, cur_t, g0 = _val_and_grad_t(xr)
            g_w = g0 @ chol  # (n_p, d): L^T g

            p = p0 + 0.5 * eps * g_w
            q = xr

            def _lf_step(lf_carry, _):
                q_c, p_c = lf_carry
                q_n = q_c + eps * (p_c @ chol.T)
                _, _, _, g_n = _val_and_grad_t(q_n)
                p_n = p_c + eps * (g_n @ chol)
                return (q_n, p_n), None

            if n_leapfrog > 1:
                (q, p), _ = jax.lax.scan(_lf_step, (q, p), None, length=n_leapfrog - 1)
            q_prop = q + eps * (p @ chol.T)
            lpi_p, lpj_p, prop_t, g_end = _val_and_grad_t(q_prop)
            p_prop = p + 0.5 * eps * (g_end @ chol)

            kin0 = 0.5 * jnp.sum(p0**2, axis=-1)
            kin1 = 0.5 * jnp.sum(p_prop**2, axis=-1)
            log_alpha = (prop_t - kin1) - (cur_t - kin0)
            valid = jnp.isfinite(log_alpha)
            acc = valid & (
                jnp.log(jax.random.uniform(k_u, (n_p,), dtype=jnp.float64)) < log_alpha
            )
            return (
                jnp.where(acc[:, None], q_prop, xr),
                jnp.where(acc, lpi_p, lpi_r),
                jnp.where(acc, lpj_p, lpj_r),
            ), jnp.mean(acc.astype(jnp.float64))

        (xf, lpif, lpjf), acc_hist = jax.lax.scan(
            _one_hmc, (x, lpi, lpj), jax.random.split(key, n_rejuv)
        )
        return xf, lpif, lpjf, jnp.mean(acc_hist)

    return jax.jit(_hmc_block)


def discover_phase1_adaptive_tier_c_ladder(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    pilot_lifted_i: jax.Array,
    rng_key: jax.Array,
    kernel: str = "rmh",
    target_ess: float = 0.85,
    n_rejuv: int | None = None,
    n_leapfrog: int = 4,
    init_eps: float = 0.35,
    max_steps: int = 350,
) -> tuple[FrozenAdaptiveTierCLadder, int, float]:
    """Phase 1 ONLY: discover ESS-adaptive beta ladder and per-step Cholesky proposals.

    Returns `(frozen_ladder, n_evals, log_z_pilot)`. All adaptation (ESS bisection,
    per-step empirical Cholesky covariance, and HMC step-size tuning) occurs strictly
    inside Phase 1 on pilot draws.
    """
    if kernel not in {"rmh", "hmc"}:
        raise ValueError(f"Unknown adaptive Tier C kernel={kernel!r}; expected 'rmh' or 'hmc'.")
    n_rejuv_use = (16 if kernel == "rmh" else 4) if n_rejuv is None else int(n_rejuv)

    vg_i = jax.jit(jax.vmap(log_P_i))
    vg_j = jax.jit(jax.vmap(log_P_j))

    if kernel == "rmh":
        @jax.jit
        def _rejuv_rmh(x, lpi, lpj, beta_next, chol, key):
            n_p = x.shape[0]

            def _one_mh(carry, rk):
                xr, lpi_r, lpj_r = carry
                k_prop, k_u = jax.random.split(rk)
                eps = jax.random.normal(k_prop, xr.shape, dtype=jnp.float64)
                x_prop = xr + eps @ chol.T
                lpi_p = vg_i(x_prop)
                lpj_p = vg_j(x_prop)
                cur_t = (1.0 - beta_next) * lpi_r + beta_next * lpj_r
                prop_t = (1.0 - beta_next) * lpi_p + beta_next * lpj_p
                acc = jnp.log(jax.random.uniform(k_u, (n_p,), dtype=jnp.float64)) < (
                    prop_t - cur_t
                )
                return (
                    jnp.where(acc[:, None], x_prop, xr),
                    jnp.where(acc, lpi_p, lpi_r),
                    jnp.where(acc, lpj_p, lpj_r),
                ), jnp.mean(acc.astype(jnp.float64))

            (xf, lpif, lpjf), acc_hist = jax.lax.scan(
                _one_mh, (x, lpi, lpj), jax.random.split(key, n_rejuv_use)
            )
            return xf, lpif, lpjf, jnp.mean(acc_hist)

        hmc_block = None
    else:
        _rejuv_rmh = None
        hmc_block = _make_precond_hmc_block(
            log_P_i, log_P_j, n_rejuv=n_rejuv_use, n_leapfrog=n_leapfrog
        )

    x = jnp.asarray(pilot_lifted_i, dtype=jnp.float64)
    n_p = int(x.shape[0])
    lpi = vg_i(x)
    lpj = vg_j(x)
    n_evals = 2 * n_p

    betas = [0.0]
    chols: list[np.ndarray] = []
    step_sizes: list[float] = []
    beta_cur = 0.0
    eps_cur = float(init_eps)
    k_cur = rng_key
    log_z_pilot = 0.0
    min_ess_frac = 1.0

    def _execute_step(
        x_in: jax.Array,
        lpi_in: jax.Array,
        lpj_in: jax.Array,
        b_cur: float,
        b_next: float,
        eps_in: float,
        key_in: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, float, float, float, np.ndarray, float | None, int, jax.Array]:
        db = b_next - b_cur
        log_w = db * (lpj_in - lpi_in)
        obs_ess = _ess_frac_from_logw(np.asarray(log_w, dtype=np.float64))
        lz_inc = float(logsumexp(log_w) - jnp.log(n_p))
        w_norm = jax.nn.softmax(log_w)

        key_out, k_res, k_mh = jax.random.split(key_in, 3)
        cdf = jnp.cumsum(w_norm)
        u = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_p)) / n_p
        anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n_p - 1)
        x_s, lpi_s, lpj_s = x_in[anc], lpi_in[anc], lpj_in[anc]

        if kernel == "rmh":
            chol_np = _particles_chol(np.asarray(x_s, dtype=np.float64), scale_mult=2.38)
            x_s, lpi_s, lpj_s, _ = _rejuv_rmh(  # type: ignore[misc]
                x_s,
                lpi_s,
                lpj_s,
                jnp.asarray(b_next, dtype=jnp.float64),
                jnp.asarray(chol_np, dtype=jnp.float64),
                k_mh,
            )
            step_ev = 2 * n_p * n_rejuv_use
            return x_s, lpi_s, lpj_s, lz_inc, obs_ess, eps_in, chol_np, None, step_ev, key_out

        chol_np = _particles_chol(np.asarray(x_s, dtype=np.float64), scale_mult=None)
        x_s, lpi_s, lpj_s, acc_rate = hmc_block(  # type: ignore[misc]
            x_s,
            lpi_s,
            lpj_s,
            jnp.asarray(b_next, dtype=jnp.float64),
            jnp.asarray(chol_np, dtype=jnp.float64),
            jnp.asarray(eps_in, dtype=jnp.float64),
            k_mh,
        )
        step_ev = 2 * n_p * n_rejuv_use * (n_leapfrog + 1)
        eps_used = eps_in
        acc_f = float(acc_rate)
        eps_next = eps_in
        if acc_f < 0.55:
            eps_next = max(eps_in * 0.75, 0.02)
        elif acc_f > 0.85:
            eps_next = min(eps_in * 1.20, 0.90)
        return x_s, lpi_s, lpj_s, lz_inc, obs_ess, eps_next, chol_np, eps_used, step_ev, key_out

    for _ in range(max_steps):
        if beta_cur >= 1.0 - 1e-12:
            break
        diff_np = np.asarray(lpj - lpi, dtype=np.float64)
        beta_next = _bisect_next_beta(diff_np, beta_cur, target_ess)
        x, lpi, lpj, lz_inc, obs_ess, eps_cur, chol_np, eps_used, step_ev, k_cur = _execute_step(
            x, lpi, lpj, beta_cur, beta_next, eps_cur, k_cur
        )
        log_z_pilot += lz_inc
        min_ess_frac = min(min_ess_frac, obs_ess)
        n_evals += step_ev
        betas.append(beta_next)
        chols.append(chol_np)
        if eps_used is not None:
            step_sizes.append(eps_used)
        beta_cur = beta_next

    reached_target = bool(beta_cur >= 1.0 - 1e-12)
    if not reached_target:
        # Step limit bound before reaching beta=1.0: explicitly execute the final jump
        # to beta=1.0 so log_z_pilot, chols, step_sizes, and min_ess_frac remain exact,
        # while signaling exhaustion via reached_target=False.
        x, lpi, lpj, lz_inc, obs_ess, eps_cur, chol_np, eps_used, step_ev, k_cur = _execute_step(
            x, lpi, lpj, beta_cur, 1.0, eps_cur, k_cur
        )
        log_z_pilot += lz_inc
        min_ess_frac = min(min_ess_frac, obs_ess)
        n_evals += step_ev
        betas.append(1.0)
        chols.append(chol_np)
        if eps_used is not None:
            step_sizes.append(eps_used)
        beta_cur = 1.0

    ladder = FrozenAdaptiveTierCLadder(
        betas=np.asarray(betas, dtype=np.float64),
        chols=np.asarray(chols, dtype=np.float64),
        kernel=kernel,
        n_rejuv=n_rejuv_use,
        step_sizes=np.asarray(step_sizes, dtype=np.float64) if kernel == "hmc" else None,
        n_leapfrog=n_leapfrog,
        reached_target=reached_target,
        min_ess_frac=float(min_ess_frac),
    )
    return ladder, n_evals, log_z_pilot


def estimate_edge_adaptive_smc_unidir(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    init_draws: jax.Array,
    ladder: FrozenAdaptiveTierCLadder,
    rng_key: jax.Array,
    reverse: bool = False,
) -> EdgeEstimate:
    """Phase-2 execution of a frozen Phase-1 ESS-adaptive SMC ladder (zero adaptation)."""
    n_reps, n_sub, _ = init_draws.shape
    if not reverse:
        b_grid = jnp.asarray(ladder.betas, dtype=jnp.float64)
        c_grid = jnp.asarray(ladder.chols, dtype=jnp.float64)
        e_grid = (
            jnp.asarray(ladder.step_sizes, dtype=jnp.float64)
            if ladder.step_sizes is not None
            else None
        )
        fn_i, fn_j = log_P_i, log_P_j
    else:
        b_grid = jnp.asarray(1.0 - ladder.betas[::-1], dtype=jnp.float64)
        c_grid = jnp.asarray(ladder.chols[::-1], dtype=jnp.float64)
        e_grid = (
            jnp.asarray(ladder.step_sizes[::-1], dtype=jnp.float64)
            if ladder.step_sizes is not None
            else None
        )
        fn_i, fn_j = log_P_j, log_P_i

    n_betas = int(b_grid.shape[0] - 1)
    n_rejuv = int(ladder.n_rejuv)
    vg_i = jax.vmap(fn_i)
    vg_j = jax.vmap(fn_j)

    if ladder.kernel == "hmc":
        if e_grid is None:
            raise ValueError("FrozenAdaptiveTierCLadder with kernel='hmc' requires step_sizes.")
        hmc_block = _make_precond_hmc_block(
            fn_i, fn_j, n_rejuv=n_rejuv, n_leapfrog=ladder.n_leapfrog
        )

        def _run_one_rep(x0, rep_key):
            n_p = x0.shape[0]
            lpi0 = vg_i(x0)
            lpj0 = vg_j(x0)
            step_keys = jax.random.split(rep_key, n_betas)

            def _smc_step(carry, inp):
                x, lpi, lpj, log_z = carry
                b_prev, b_next, chol, eps, sk = inp
                db = b_next - b_prev
                log_w = db * (lpj - lpi)
                log_z = log_z + (logsumexp(log_w) - jnp.log(n_p))
                w_norm = jax.nn.softmax(log_w)
                ess_frac = 1.0 / (n_p * jnp.sum(w_norm**2))

                k_res, k_mh = jax.random.split(sk)
                cdf = jnp.cumsum(w_norm)
                u = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_p)) / n_p
                anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n_p - 1)
                x, lpi, lpj = x[anc], lpi[anc], lpj[anc]

                x, lpi, lpj, _ = hmc_block(x, lpi, lpj, b_next, chol, eps, k_mh)
                return (x, lpi, lpj, log_z), ess_frac

            (_, _, _, log_z_final), ess_hist = jax.lax.scan(
                _smc_step,
                (x0, lpi0, lpj0, jnp.asarray(0.0, dtype=jnp.float64)),
                (b_grid[:-1], b_grid[1:], c_grid, e_grid, step_keys),
            )
            return log_z_final, jnp.min(ess_hist)

        n_evals = 2 * n_reps * n_sub * (1 + n_betas * n_rejuv * (ladder.n_leapfrog + 1))
        tier_label = "tier_c_adaptive_hmc"
    else:

        def _run_one_rep(x0, rep_key):
            n_p = x0.shape[0]
            lpi0 = vg_i(x0)
            lpj0 = vg_j(x0)
            step_keys = jax.random.split(rep_key, n_betas)

            def _smc_step(carry, inp):
                x, lpi, lpj, log_z = carry
                b_prev, b_next, chol, sk = inp
                db = b_next - b_prev
                log_w = db * (lpj - lpi)
                log_z = log_z + (logsumexp(log_w) - jnp.log(n_p))
                w_norm = jax.nn.softmax(log_w)
                ess_frac = 1.0 / (n_p * jnp.sum(w_norm**2))

                k_res, k_mh = jax.random.split(sk)
                cdf = jnp.cumsum(w_norm)
                u = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_p)) / n_p
                anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n_p - 1)
                x, lpi, lpj = x[anc], lpi[anc], lpj[anc]

                def _rejuv(rcarry, rk):
                    xr, lpi_r, lpj_r = rcarry
                    k_prop, k_u = jax.random.split(rk)
                    eps = jax.random.normal(k_prop, xr.shape, dtype=jnp.float64)
                    x_prop = xr + eps @ chol.T
                    lpi_p, lpj_p = vg_i(x_prop), vg_j(x_prop)
                    cur_t = (1.0 - b_next) * lpi_r + b_next * lpj_r
                    prop_t = (1.0 - b_next) * lpi_p + b_next * lpj_p
                    acc = jnp.log(jax.random.uniform(k_u, (n_p,), dtype=jnp.float64)) < (
                        prop_t - cur_t
                    )
                    return (
                        jnp.where(acc[:, None], x_prop, xr),
                        jnp.where(acc, lpi_p, lpi_r),
                        jnp.where(acc, lpj_p, lpj_r),
                    ), None

                (x, lpi, lpj), _ = jax.lax.scan(
                    _rejuv, (x, lpi, lpj), jax.random.split(k_mh, n_rejuv)
                )
                return (x, lpi, lpj, log_z), ess_frac

            (_, _, _, log_z_final), ess_hist = jax.lax.scan(
                _smc_step,
                (x0, lpi0, lpj0, jnp.asarray(0.0, dtype=jnp.float64)),
                (b_grid[:-1], b_grid[1:], c_grid, step_keys),
            )
            return log_z_final, jnp.min(ess_hist)

        n_evals = 2 * n_reps * n_sub * (1 + n_betas * n_rejuv)
        tier_label = "tier_c_adaptive_smc"

    runner = jax.jit(jax.vmap(_run_one_rep))
    rep_keys = jax.random.split(rng_key, n_reps)
    log_zs, min_esses = runner(init_draws, rep_keys)
    delta_pool = float(logsumexp(log_zs) - jnp.log(n_reps))
    if n_reps > 1:
        w_rep = jax.nn.softmax(log_zs)
        var_delta_ratio = float(
            jnp.sum((n_reps * w_rep - 1.0) ** 2) / (n_reps * (n_reps - 1))
        )
        var_log_rep = float(jnp.var(log_zs, ddof=1) / n_reps)
        var_rep = max(var_delta_ratio, var_log_rep)
    else:
        var_rep = 1e-2
    return EdgeEstimate(
        delta=delta_pool,
        var=max(var_rep, 1e-6),
        overlap=float(jnp.mean(min_esses)),
        tier_used=tier_label,
        n_evals=n_evals,
    )


def estimate_edge_adaptive_smc_bidirectional(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
    draws_j_lifted: jax.Array,
    ladder: FrozenAdaptiveTierCLadder,
    rng_key: jax.Array,
    n_reps: int = 4,
    pooling: str = "equal",
) -> EdgeEstimate:
    """Tier C (ESS-Adaptive Bidirectional): 50/50 forward & reversed frozen-ladder SMC."""
    n_avail = min(draws_i_lifted.shape[0], draws_j_lifted.shape[0])
    if n_avail < 2 * n_reps:
        raise ValueError(
            f"Bidirectional Adaptive Tier C SMC requires at least 2 * n_reps = {2 * n_reps} draws per endpoint; got {n_avail}."
        )
    k_fwd, k_rev = jax.random.split(rng_key)
    init_fwd = _split_bidirectional_init_pools(draws_i_lifted, n_reps, n_avail)
    init_rev = _split_bidirectional_init_pools(draws_j_lifted, n_reps, n_avail)

    est_fwd = estimate_edge_adaptive_smc_unidir(
        log_P_i, log_P_j, init_fwd, ladder, k_fwd, reverse=False
    )
    est_rev = estimate_edge_adaptive_smc_unidir(
        log_P_i, log_P_j, init_rev, ladder, k_rev, reverse=True
    )

    v_fwd = max(est_fwd.var, 1e-6)
    v_rev = max(est_rev.var, 1e-6)
    if pooling == "equal":
        delta_pool = float(0.5 * (est_fwd.delta - est_rev.delta))
        var_pool = float(0.25 * (v_fwd + v_rev))
    elif pooling == "ivw":
        w_fwd, w_rev = 1.0 / v_fwd, 1.0 / v_rev
        delta_pool = float(
            (w_fwd * est_fwd.delta + w_rev * (-est_rev.delta)) / (w_fwd + w_rev)
        )
        var_pool = float(1.0 / (w_fwd + w_rev))
    else:
        raise ValueError(f"Unknown bidirectional pooling mode: {pooling!r}")
    bi_z = float(abs(est_fwd.delta + est_rev.delta) / np.sqrt(v_fwd + v_rev))
    tier_label = (
        "tier_c_adaptive_hmc_bi" if ladder.kernel == "hmc" else "tier_c_adaptive_smc_bi"
    )
    return EdgeEstimate(
        delta=delta_pool,
        var=max(var_pool, 1e-6),
        overlap=min(est_fwd.overlap, est_rev.overlap),
        tier_used=tier_label,
        n_evals=est_fwd.n_evals + est_rev.n_evals,
        delta_fwd=est_fwd.delta,
        delta_rev=est_rev.delta,
        var_fwd=v_fwd,
        var_rev=v_rev,
        bi_discrepancy_z=bi_z,
    )


# =============================================================================
# 4. Generalized DiffNet GLS, Influence-Function Covariance & Blame Localization
# =============================================================================


def _andrews_bartlett_bandwidth(x: np.ndarray) -> int:
    """Andrews (1991) data-driven AR(1) plug-in bandwidth for the Bartlett kernel.

    `x` has shape (k, L_c). Computes the pooled AR(1) persistence factor
    alpha(1) = sum_j [4 rho_j^2 sigma_j^4 / ((1 - rho_j)^4 (1 + rho_j)^2)]
               / sum_j [sigma_j^4 / (1 - rho_j)^4]
    and returns bw = floor(1.1447 * (alpha(1) * L_c)^(1/3)), clipped to
    [max(1, floor(L_c^(1/3))), min(L_c - 1, max(1, L_c // 3))].
    """
    k, L_c = x.shape
    bw_min = max(1, int(np.floor(L_c ** (1.0 / 3.0))))
    bw_max = min(L_c - 1, max(bw_min, L_c // 3))
    if L_c < 4:
        return bw_min
    x0 = x[:, :-1]
    x1 = x[:, 1:]
    denom = np.sum(x0 * x0, axis=1)
    num = np.sum(x0 * x1, axis=1)
    rho = np.where(denom > 1e-15, num / np.maximum(denom, 1e-15), 0.0)
    rho = np.clip(rho, -0.95, 0.95)
    resid = x1 - rho[:, None] * x0
    sig2 = np.mean(resid * resid, axis=1)
    one_minus_rho4 = np.maximum((1.0 - rho) ** 4, 1e-8)
    w_den = (sig2 * sig2) / one_minus_rho4
    w_num = (4.0 * (rho * rho) * (sig2 * sig2)) / (one_minus_rho4 * np.maximum((1.0 + rho) ** 2, 1e-8))
    den_sum = float(np.sum(w_den))
    if den_sum <= 1e-30:
        return bw_min
    alpha1 = float(np.sum(w_num)) / den_sum
    bw_est = int(np.floor(1.1447 * ((max(alpha1, 0.0) * float(L_c)) ** (1.0 / 3.0))))
    return int(np.clip(bw_est, bw_min, bw_max))


def _bartlett_long_run_gram(psi_mat: np.ndarray, chain_ids: np.ndarray) -> np.ndarray:
    """Within-chain multivariate Bartlett (Newey-West HAC) long-run covariance / N_m.

    `psi_mat` has shape (k, N_m) (centered across all N_m draws); `chain_ids` has
    shape (N_m,) with integer chain identifiers. Computes the PSD Bartlett HAC
    estimator within each chain using Andrews (1991) data-driven AR(1) plug-in
    bandwidth and combines them across independent chains:
      Cov(mean(psi)) = (1 / N_m^2) * sum_c L_c * S_c,
    where S_c = Gamma_c(0) + sum_{l=1}^{B_c} (1 - l/(B_c+1)) (Gamma_c(l) + Gamma_c(l)^T).
    """
    n_m = psi_mat.shape[1]
    k = psi_mat.shape[0]
    total_cov = np.zeros((k, k), dtype=np.float64)
    unique_chains = np.unique(chain_ids)
    for cid in unique_chains:
        mask = chain_ids == cid
        x = psi_mat[:, mask]  # (k, L_c)
        L_c = x.shape[1]
        if L_c < 2:
            continue
        # Center within global mean (already ~0) and accumulate Bartlett lags
        s_c = x @ x.T
        bw = _andrews_bartlett_bandwidth(x)
        for lag in range(1, bw + 1):
            w_lag = 1.0 - float(lag) / float(bw + 1)
            g_lag = x[:, lag:] @ x[:, :-lag].T
            s_c = s_c + w_lag * (g_lag + g_lag.T)
        total_cov += s_c
    # Scale by 1 / (N_m * (N_m - 1)) to match finite-sample lag-0 convention
    return total_cov / float(n_m * max(n_m - 1, 1))


def _assemble_edge_covariance_pair(
    n_models: int,
    edges: list[tuple[int, int]],
    estimates: list[EdgeEstimate],
    shrinkage: float | None = None,
    jitter: float = 1e-8,
    chain_ids: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Assemble both unshrunk IF covariance Sigma_IF and working shrunk Sigma_Delta.

    When `shrinkage is None` (default), uses decaying O(N^{-1/2}) correlation-preserving
    shrinkage alpha_N = min(0.08, 1.0 / sqrt(N_eff)) with O(N^{-1})-scaled jitter for stability.
    Fixed edge variance floors preclude a general scaled covariance limit.
    Returns (sigma_working, sigma_if_raw, alpha_used).
    """
    n_edges = len(edges)
    sigma_raw = np.zeros((n_edges, n_edges), dtype=np.float64)

    # Group edge influence functions by shared node and draw count N_m
    node_contribs: dict[tuple[int, int], list[tuple[int, np.ndarray]]] = {}
    node_draw_counts: list[int] = []
    for e_idx, ((i, j), est) in enumerate(zip(edges, estimates)):
        if est.psi_src is not None and est.psi_src.size >= 2:
            psi = np.asarray(est.psi_src, dtype=np.float64).ravel()
            node_contribs.setdefault((i, psi.size), []).append((e_idx, psi))
            node_draw_counts.append(psi.size)
        if est.psi_dst is not None and est.psi_dst.size >= 2:
            psi = np.asarray(est.psi_dst, dtype=np.float64).ravel()
            node_contribs.setdefault((j, psi.size), []).append((e_idx, psi))
            node_draw_counts.append(psi.size)

    for (m_idx, n_m), items in node_contribs.items():
        e_idxs = [it[0] for it in items]
        psi_mat = np.stack([it[1] for it in items], axis=0)  # (k, N_m)
        if chain_ids is not None and m_idx < len(chain_ids) and chain_ids[m_idx] is not None:
            cids = np.asarray(chain_ids[m_idx]).ravel()
            if cids.size == n_m:
                gram = _bartlett_long_run_gram(psi_mat, cids)
            else:
                gram = (psi_mat @ psi_mat.T) / float(n_m * max(n_m - 1, 1))
        else:
            gram = (psi_mat @ psi_mat.T) / float(n_m * max(n_m - 1, 1))
        sigma_raw[np.ix_(e_idxs, e_idxs)] += gram

    # Ensure every edge diagonal is at least est.var (covers Tier C SMC & variance floors).
    # If an edge variance is unavailable (NaN, e.g., single-run pilot adaptive ladder),
    # use a finite working fallback (1.0) inside GLS without mutating est.var.
    for e_idx, est in enumerate(estimates):
        v_target = max(float(est.var), 1e-8) if np.isfinite(est.var) else 1.0
        if sigma_raw[e_idx, e_idx] < v_target:
            sigma_raw[e_idx, e_idx] = v_target

    sigma_raw = 0.5 * (sigma_raw + sigma_raw.T)

    if shrinkage is None:
        n_eff = min(node_draw_counts) if node_draw_counts else 1
        alpha_used = min(0.08, 1.0 / float(np.sqrt(max(n_eff, 1))))
        jitter_used = jitter / float(max(n_eff, 1))
    else:
        alpha_used = float(shrinkage)
        jitter_used = float(jitter)

    diag_vals = np.maximum(np.diag(sigma_raw), 1e-10)
    sigma_work = (1.0 - alpha_used) * sigma_raw + alpha_used * np.diag(diag_vals)
    sigma_work = 0.5 * (sigma_work + sigma_work.T) + jitter_used * np.eye(n_edges, dtype=np.float64)
    return sigma_work, sigma_raw, alpha_used


def assemble_edge_covariance(
    n_models: int,
    edges: list[tuple[int, int]],
    estimates: list[EdgeEstimate],
    shrinkage: float | None = None,
    jitter: float = 1e-8,
    chain_ids: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Assemble the empirical influence-function edge covariance Sigma_Delta.

    Whenever two edges e1, e2 share a model node m and reuse its posterior draws,
    their first-order asymptotic covariance is estimated from aligned per-sample
    plug-in influence vectors. When `chain_ids` is provided (one integer chain-ID
    array per model), within-chain multivariate Bartlett (Newey-West HAC)
    long-run covariances with Andrews AR(1) plug-in bandwidth are computed instead
    of lag-zero Gram matrices. When `shrinkage is None`, applies decaying O(N^{-1/2})
    shrinkage alpha_N = min(0.08, N_eff^{-1/2}) -> 0.
    """
    sigma_work, _, _ = _assemble_edge_covariance_pair(
        n_models, edges, estimates, shrinkage=shrinkage, jitter=jitter, chain_ids=chain_ids
    )
    return sigma_work


def _combine_loeo_and_bi_z(loeo_z: np.ndarray, bi_z: np.ndarray) -> np.ndarray:
    """Combine LOEO blame t_e and forward-reverse z_e^{bi} on a common ranking scale.

    Maps S = t_e^2 + (z_e^{bi})^2 via Phi^{-1}(1 - 0.5 * exp(-S/2)). This is used
    as a heuristic ranking score (not a calibrated exact chi^2_2 test statistic).
    """
    out = np.array(loeo_z, dtype=np.float64, copy=True)
    has_bi = np.isfinite(bi_z)
    if np.any(has_bi):
        s = loeo_z[has_bi] ** 2 + bi_z[has_bi] ** 2
        z_comb = np.where(
            s <= 700.0,
            stats.norm.isf(np.clip(0.5 * np.exp(-0.5 * np.minimum(s, 700.0)), 1e-300, 0.5)),
            np.sqrt(np.maximum(s - np.log(np.maximum(0.5 * np.pi * s, 1.0)), 0.0)),
        )
        out[has_bi] = z_comb
    return out


def compute_edge_equivalence_classes(
    n_edges: int,
    cycles: list[list[tuple[int, int]]],
) -> tuple[list[list[int]], np.ndarray]:
    """Partition edges into structural LOEO equivalence classes from the cycle matrix C.

    Because M_Omega = C^T (C Sigma C^T)^{-1} C for any cycle basis C in row form,
    two edges e1, e2 whose columns in C are identical up to sign (c_{:,e1} = +/- c_{:,e2})
    have identical absolute standardized LOEO blame |t_e^blame| for EVERY positive-definite
    covariance matrix Sigma and every residual vector.
    Returns (classes, class_id_per_edge).
    """
    if n_edges == 0:
        return [], np.zeros((0,), dtype=int)
    n_cyc = len(cycles)
    C = np.zeros((n_cyc, n_edges), dtype=int)
    for r_idx, cyc in enumerate(cycles):
        for e_idx, sgn in cyc:
            C[r_idx, e_idx] += int(sgn)

    sig_to_class: dict[tuple[int, ...], int] = {}
    classes: list[list[int]] = []
    class_ids = np.zeros(n_edges, dtype=int)
    for e_idx in range(n_edges):
        col = C[:, e_idx]
        # Canonicalize sign: first nonzero entry is positive
        nz = np.flatnonzero(col)
        if nz.size == 0:
            sig = tuple(0 for _ in range(n_cyc))
        else:
            sgn = 1 if col[nz[0]] > 0 else -1
            sig = tuple(int(v * sgn) for v in col)
        if sig not in sig_to_class:
            sig_to_class[sig] = len(classes)
            classes.append([])
        cid = sig_to_class[sig]
        classes[cid].append(e_idx)
        class_ids[e_idx] = cid
    return classes, class_ids


def rank_edges_with_ties(
    scores: np.ndarray,
    target_edge: int,
    tie_tol: float = 1e-8,
    shortlist_k: int = 3,
) -> dict[str, Any]:
    """Tie-aware blame ranking with prespecified absolute tolerance `tie_tol`.

    Returns:
      - unique_top1: target strictly exceeds all other edges by > tie_tol
      - tied_top1: target is within tie_tol of max score (including ties)
      - is_top1_tied_with_clean: target is tied at top-1 with >= 1 clean edge
      - shortlist_edges: all edges in top-`shortlist_k` plus any edges tied within
        `tie_tol` of the `shortlist_k`-th score (expanding across boundary ties)
      - in_shortlist: target_edge in shortlist_edges
    """
    sc = np.asarray(scores, dtype=np.float64).ravel()
    n = sc.size
    order = np.argsort(-sc, kind="mergesort")
    max_sc = float(sc[order[0]]) if n > 0 else 0.0
    t_sc = float(sc[target_edge]) if 0 <= target_edge < n else float("-inf")
    other_mask = np.ones(n, dtype=bool)
    if 0 <= target_edge < n:
        other_mask[target_edge] = False
    max_other = float(np.max(sc[other_mask])) if np.any(other_mask) else float("-inf")

    unique_top1 = bool(t_sc > max_other + tie_tol)
    tied_top1 = bool(t_sc >= max_sc - tie_tol)
    is_tied_with_clean = bool(tied_top1 and (max_other >= max_sc - tie_tol))

    k_eff = min(shortlist_k, n)
    if k_eff == 0:
        shortlist_edges: list[int] = []
    else:
        cutoff = float(sc[order[k_eff - 1]])
        shortlist_edges = [int(e) for e in order if sc[e] >= cutoff - tie_tol]

    return {
        "unique_top1": unique_top1,
        "tied_top1": tied_top1,
        "is_top1_tied_with_clean": is_tied_with_clean,
        "shortlist_edges": shortlist_edges,
        "shortlist_size": len(shortlist_edges),
        "in_shortlist": bool(target_edge in shortlist_edges),
    }


def _find_topological_bridges(n_models: int, edges: list[tuple[int, int]]) -> set[int]:
    """Return set of edge indices that are bridges (cut-edges) in the undirected graph."""
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_models)]
    for e_idx, (u, v) in enumerate(edges):
        adj[u].append((v, e_idx))
        adj[v].append((u, e_idx))
    disc = [-1] * n_models
    low = [0] * n_models
    bridges: set[int] = set()
    timer = [0]

    def _dfs(u: int, parent_edge: int) -> None:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v, e_idx in adj[u]:
            if e_idx == parent_edge:
                continue
            if disc[v] == -1:
                _dfs(v, e_idx)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    bridges.add(e_idx)
            else:
                low[u] = min(low[u], disc[v])

    for node in range(n_models):
        if disc[node] == -1:
            _dfs(node, -1)
    return bridges


@dataclass(frozen=True)
class CycleClosureSolution:
    """Global GLS reconciliation solution and cycle-closure failure diagnostics."""

    log_z_hat: jax.Array         # (M,) globally consistent log-evidences
    cov_log_z: jax.Array         # (M, M) analytical working covariance matrix (centered gauge)
    edge_residuals: jax.Array    # (E,) r = delta_hat - B @ z_rel
    edge_blame_z: jax.Array      # (E,) combined blame score (LOEO + bidirectional when present)
    cycle_holonomy_z: jax.Array  # (C,) per-fundamental-cycle h_C
    global_chi2: float           # r^T Omega r
    cycle_df: int                # E - M + 1
    edge_loeo_blame_z: jax.Array | None = None  # (E,) pure generalized LOEO t_e^blame
    edge_bi_z: jax.Array | None = None          # (E,) per-edge z_e^{bi} (NaN if absent)
    edge_cov: np.ndarray | None = None          # (E, E) working edge covariance Sigma_Delta
    max_abs_edge_corr: float = 0.0              # max off-diagonal |Corr(delta_e1, delta_e2)|
    used_full_covariance: bool = False
    laplacian_rank: int = 0
    is_ill_conditioned: bool = False


def solve_cycle_closure_laplacian(
    n_models: int,
    edges: list[tuple[int, int]],
    estimates: list[EdgeEstimate],
    cycles: list[list[tuple[int, int]]],
    unary_anchors: dict[int, tuple[float, float]] | None = None,
    use_full_covariance: bool = True,
    cov_shrinkage: float | None = None,
    use_bidirectional_blame: bool = True,
    chain_ids: list[np.ndarray] | None = None,
    use_sandwich_covariance: bool = True,
) -> CycleClosureSolution:
    """Solve Generalized DiffNet GLS (or Diagonal-GLS) for globally consistent log Z_m.

    When `use_full_covariance=True`, assembles the empirical influence-function
    edge covariance Sigma_Delta, forms Omega = Sigma_Delta^{-1}, solves
      z_rel = (B^T Omega B)^+ B^T Omega delta_hat,
    and computes exact profile-GLS leave-one-edge-out blame:
      t_e^blame = |(Omega r)_e| / sqrt((M_Omega)_{ee}),
      M_Omega = Omega - Omega B L_Omega^+ B^T Omega.
    When `use_full_covariance=False`, reduces identically to Diagonal-GLS with
    Omega = diag(1 / v_e).
    """
    n_edges = len(edges)
    B = np.zeros((n_edges, n_models), dtype=np.float64)
    deltas = np.array([est.delta for est in estimates], dtype=np.float64)
    variances = np.array(
        [max(float(est.var), 1e-8) if np.isfinite(est.var) else 1.0 for est in estimates],
        dtype=np.float64,
    )
    bi_z_arr = np.array([est.bi_discrepancy_z for est in estimates], dtype=np.float64)

    for e_idx, (i, j) in enumerate(edges):
        B[e_idx, i] = -1.0
        B[e_idx, j] = +1.0

    has_any_if = any(
        (est.psi_src is not None) or (est.psi_dst is not None) for est in estimates
    )
    use_full = bool(use_full_covariance and has_any_if and n_edges > 0)

    if use_full:
        sigma, sigma_if, _ = _assemble_edge_covariance_pair(
            n_models, edges, estimates, shrinkage=cov_shrinkage, chain_ids=chain_ids
        )
        omega = np.linalg.solve(sigma, np.eye(n_edges, dtype=np.float64))
        omega = 0.5 * (omega + omega.T)
        std_diag = np.sqrt(np.maximum(np.diag(sigma), 1e-15))
        corr_mat = sigma / np.outer(std_diag, std_diag)
        off_mask = ~np.eye(n_edges, dtype=bool)
        max_abs_corr = float(np.max(np.abs(corr_mat[off_mask]))) if n_edges > 1 else 0.0
    else:
        sigma = np.diag(variances)
        sigma_if = sigma
        omega = np.diag(1.0 / variances)
        max_abs_corr = 0.0

    # 1. Generalized Graph Laplacian L_Omega = B^T Omega B and spectral pseudoinverse L_Omega^+
    L = B.T @ omega @ B
    L = 0.5 * (L + L.T)
    eigvals, eigvecs = np.linalg.eigh(L)
    eig_tol = max(1e-12, 1e-11 * float(np.max(eigvals))) if eigvals.size > 0 else 1e-12
    laplacian_rank = int(np.sum(eigvals > eig_tol))
    is_ill_conditioned = bool(laplacian_rank < max(n_models - 1, 0))
    inv_eigs = np.where(eigvals > eig_tol, 1.0 / np.maximum(eigvals, eig_tol), 0.0)
    L_pinv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T
    L_pinv = 0.5 * (L_pinv + L_pinv.T)

    # Pure-edge Generalized GLS MLE & residuals
    Bt_omega = B.T @ omega
    z_rel = L_pinv @ (Bt_omega @ deltas)
    r = deltas - B @ z_rel
    u = omega @ r  # Precision-weighted residual M_Omega @ deltas
    global_chi2 = float(r @ u)

    # Exact Profile-GLS LOEO blame:
    # M_Omega = Omega - Omega B L_Omega^+ B^T Omega;  t_e^blame = |u_e| / sqrt((M_Omega)_{ee})
    M_omega = omega - (Bt_omega.T @ L_pinv @ Bt_omega)
    M_diag = np.maximum(np.diag(M_omega), 0.0)
    omega_diag = np.maximum(np.diag(omega), 1e-12)
    bridges = _find_topological_bridges(n_models, edges)
    non_bridge_mask = np.array([e_idx not in bridges for e_idx in range(n_edges)], dtype=bool)
    loeo_blame = np.where(
        non_bridge_mask & (M_diag > 1e-12 * omega_diag),
        np.abs(u) / np.sqrt(np.maximum(M_diag, 1e-15)),
        0.0,
    )

    if use_bidirectional_blame:
        combined_blame = _combine_loeo_and_bi_z(loeo_blame, bi_z_arr)
    else:
        combined_blame = loeo_blame

    # Fundamental cycle holonomy h_C = |c_C^T delta| / sqrt(c_C^T Sigma_Delta c_C)
    hol_list = []
    for cyc in cycles:
        c_vec = np.zeros(n_edges, dtype=np.float64)
        for e_idx, sgn in cyc:
            c_vec[e_idx] += float(sgn)
        signed_sum = float(c_vec @ deltas)
        cyc_var = float(c_vec @ sigma @ c_vec)
        hol_list.append(abs(signed_sum) / np.sqrt(max(cyc_var, 1e-12)))
    cycle_hol = jnp.asarray(hol_list, dtype=jnp.float64)

    # 2. Optional unary anchors D_u for absolute log Z (else pin model 0 to 0.0)
    if unary_anchors:
        D_u = np.zeros(n_models, dtype=np.float64)
        z_u = np.zeros(n_models, dtype=np.float64)
        for m_idx, (zm, vm) in unary_anchors.items():
            D_u[m_idx] = 1.0 / max(vm, 1e-8)
            z_u[m_idx] = zm
        A_sys = L + np.diag(D_u)
        cov_work = np.linalg.inv(A_sys)
        log_z_hat = cov_work @ (D_u * z_u + Bt_omega @ deltas)
        if use_full and use_sandwich_covariance:
            cov_z = cov_work @ (np.diag(D_u) + Bt_omega @ sigma_if @ Bt_omega.T) @ cov_work.T
            cov_z = 0.5 * (cov_z + cov_z.T)
        else:
            cov_z = cov_work
    else:
        log_z_hat = z_rel - z_rel[0]
        if use_full and use_sandwich_covariance:
            A_gls = L_pinv @ Bt_omega
            cov_z = A_gls @ sigma_if @ A_gls.T
            cov_z = 0.5 * (cov_z + cov_z.T)
        else:
            cov_z = L_pinv

    return CycleClosureSolution(
        log_z_hat=jnp.asarray(log_z_hat, dtype=jnp.float64),
        cov_log_z=jnp.asarray(cov_z, dtype=jnp.float64),
        edge_residuals=jnp.asarray(r, dtype=jnp.float64),
        edge_blame_z=jnp.asarray(combined_blame, dtype=jnp.float64),
        cycle_holonomy_z=cycle_hol,
        global_chi2=global_chi2,
        cycle_df=max(0, n_edges - n_models + 1),
        edge_loeo_blame_z=jnp.asarray(loeo_blame, dtype=jnp.float64),
        edge_bi_z=jnp.asarray(bi_z_arr, dtype=jnp.float64),
        edge_cov=sigma,
        max_abs_edge_corr=max_abs_corr,
        used_full_covariance=use_full,
        laplacian_rank=laplacian_rank,
        is_ill_conditioned=is_ill_conditioned,
    )


# =============================================================================
# 5. Two-Phase Orchestrator: plan_and_refine_fep_graph -> execute_frozen_fep_graph
# =============================================================================


@dataclass(frozen=True)
class WhiteningTransform:
    """Affine whitening map theta = mu + L @ psi, psi = L_inv @ (theta - mu)."""

    mu: np.ndarray
    L: np.ndarray
    L_inv: np.ndarray
    log_det_L: float


def fit_whitening_transform(
    pilot_draws: np.ndarray,
    cov_inflate: float = 1.0,
    jitter: float = 1e-10,
) -> WhiteningTransform:
    """Fit location and Cholesky scale strictly from Phase-1 pilot draws.

    Uses the unregularized empirical Cholesky factor whenever the sample covariance is
    numerically positive definite, falling back to a scale-aware ridge only on Cholesky failure.
    """
    x = np.asarray(pilot_draws, dtype=np.float64)
    n, d = x.shape
    mu = np.mean(x, axis=0)
    centered = x - mu[None, :]
    cov = (centered.T @ centered) / max(n - 1, 1)
    cov = 0.5 * (cov + cov.T) * cov_inflate
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        pos_diag = np.diag(cov)[np.diag(cov) > 0.0]
        diag_scale = float(np.min(pos_diag)) if pos_diag.size > 0 else 1.0
        reg = max(jitter * diag_scale, 1e-15)
        for _ in range(12):
            try:
                L = np.linalg.cholesky(cov + reg * np.eye(d, dtype=np.float64))
                break
            except np.linalg.LinAlgError:
                reg *= 10.0
        else:
            eigvals, eigvecs = np.linalg.eigh(cov)
            eig_floor = max(float(np.max(eigvals)) * 1e-12, 1e-15)
            eigvals = np.maximum(eigvals, eig_floor)
            L = np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)
    L_inv = np.linalg.inv(L)
    log_det_L = float(np.sum(np.log(np.diag(L))))
    return WhiteningTransform(mu=mu, L=L, L_inv=L_inv, log_det_L=log_det_L)


def estimate_independent_warp3_single(
    log_prob_batch_np: Callable[[np.ndarray], np.ndarray],
    pilot_draws: np.ndarray,
    exec_draws: np.ndarray,
    rng: np.random.Generator,
    n_prop_draws: int,
    cov_inflate: float = 1.0,
    max_iters: int = 200,
    tol: float = 1e-10,
) -> dict[str, float | int | bool]:
    """Single-model Warp-III Bridge Sampling (Meng & Schilling 2002; Gronau et al. 2017).

    Transforms the target into whitened coordinates psi = L^{-1}(theta - mu) and
    symmetrizes via mirror-whitening against N(0, I_d), with strict pilot/exec split.
    Exact target evaluations: 2 * (n_post + n_prop_draws).
    """
    p_np = np.asarray(pilot_draws, dtype=np.float64)
    e_np = np.asarray(exec_draws, dtype=np.float64)
    n_post, d = e_np.shape

    wt = fit_whitening_transform(p_np, cov_inflate=cov_inflate)
    g_const = -0.5 * d * np.log(2.0 * np.pi)
    log2 = float(np.log(2.0))

    psi_prop = rng.normal(0.0, 1.0, size=(n_prop_draws, d))
    step_prop = psi_prop @ wt.L.T
    lp_prop_plus = np.asarray(log_prob_batch_np(wt.mu[None, :] + step_prop), dtype=np.float64)
    lp_prop_minus = np.asarray(log_prob_batch_np(wt.mu[None, :] - step_prop), dtype=np.float64)
    log_pw3_prop = wt.log_det_L - log2 + np.logaddexp(lp_prop_plus, lp_prop_minus)
    log_g_prop = g_const - 0.5 * np.sum(psi_prop**2, axis=-1)
    l_prop = log_pw3_prop - log_g_prop

    psi_post = (e_np - wt.mu[None, :]) @ wt.L_inv.T
    lp_post_plus = np.asarray(log_prob_batch_np(e_np), dtype=np.float64)
    lp_post_minus = np.asarray(log_prob_batch_np(2.0 * wt.mu[None, :] - e_np), dtype=np.float64)
    log_pw3_post = wt.log_det_L - log2 + np.logaddexp(lp_post_plus, lp_post_minus)
    log_g_post = g_const - 0.5 * np.sum(psi_post**2, axis=-1)
    l_post = log_pw3_post - log_g_post

    r_hat, _, _, mf1, mf2, vf1, vf2, bar_res, conv = solve_meng_wong_np(
        l_prop, l_post, max_iters=max_iters, tol=tol
    )
    overlap = float(0.5 * (mf1 + mf2))
    var_hat = float(
        vf1 / (max(n_prop_draws, 2) * (mf1**2 + 1e-24))
        + vf2 / (max(n_post, 2) * (mf2**2 + 1e-24))
    )
    return {
        "log_z": float(r_hat),
        "var": var_hat,
        "overlap": overlap,
        "n_evals": int(2 * (n_post + n_prop_draws)),
        "bar_residual": float(bar_res),
        "bar_converged": bool(conv),
    }


def estimate_edge_warp3_bridge(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
    draws_j_lifted: jax.Array,
    wt_i: WhiteningTransform,
    wt_j: WhiteningTransform,
    n_iters: int = 200,
    tol: float = 1e-10,
    ess_ratio_i: float = 1.0,
    ess_ratio_j: float = 1.0,
) -> EdgeEstimate:
    """Upgraded Tier B: Two-sample Warp-III Bridge Sampling with frozen pilot whitening.

    Maps both lifted densities P_i, P_j into a common standardized space via frozen
    Phase-1 whitening transforms (mu_i, L_i) and (mu_j, L_j), then applies symmetric
    mirror-whitening to both. Exact target evaluations: 4 * (n1 + n2).
    """
    xi = np.asarray(draws_i_lifted, dtype=np.float64)
    xj = np.asarray(draws_j_lifted, dtype=np.float64)
    n1, n2 = xi.shape[0], xj.shape[0]
    log2 = float(np.log(2.0))

    psi_1 = (xi - wt_i.mu[None, :]) @ wt_i.L_inv.T
    psi_2 = (xj - wt_j.mu[None, :]) @ wt_j.L_inv.T

    def _log_P_w3(
        log_P: Callable[[jax.Array], jax.Array],
        wt: WhiteningTransform,
        psi: np.ndarray,
    ) -> np.ndarray:
        step = psi @ wt.L.T
        x_plus = jnp.asarray(wt.mu[None, :] + step, dtype=jnp.float64)
        x_minus = jnp.asarray(wt.mu[None, :] - step, dtype=jnp.float64)
        lp_plus = np.asarray(_eval_batched(log_P, x_plus), dtype=np.float64)
        lp_minus = np.asarray(_eval_batched(log_P, x_minus), dtype=np.float64)
        return wt.log_det_L - log2 + np.logaddexp(lp_plus, lp_minus)

    l1 = _log_P_w3(log_P_j, wt_j, psi_1) - _log_P_w3(log_P_i, wt_i, psi_1)
    l2 = _log_P_w3(log_P_j, wt_j, psi_2) - _log_P_w3(log_P_i, wt_i, psi_2)

    r_hat, f1, f2, mf1, mf2, var_f1, var_f2, bar_res, bar_conv = solve_meng_wong_np(
        l1, l2, max_iters=n_iters, tol=tol
    )
    overlap = float(0.5 * (mf1 + mf2))

    psi_src = np.asarray((f1 - mf1) / max(mf1, 1e-15), dtype=np.float64)
    psi_dst = np.asarray(-(f2 - mf2) / max(mf2, 1e-15), dtype=np.float64)

    n1_eff = max(n1 * ess_ratio_i, 2.0)
    n2_eff = max(n2 * ess_ratio_j, 2.0)
    var_hat = float(
        var_f1 / (n1_eff * (mf1**2 + 1e-24))
        + var_f2 / (n2_eff * (mf2**2 + 1e-24))
    )
    return EdgeEstimate(
        delta=float(r_hat),
        var=max(var_hat, 1e-6),
        overlap=overlap,
        tier_used="tier_b_warp3",
        n_evals=4 * (n1 + n2),
        psi_src=psi_src,
        psi_dst=psi_dst,
        bar_residual=bar_res,
        bar_converged=bar_conv,
    )


def _tier_a_passes_bidirectional_check(
    models: list[ModelSpec],
    ep: FrozenEdgePlan,
    est_fwd: EdgeEstimate,
    lifted_j: jax.Array,
    bi_z_thresh: float = 3.0,
) -> tuple[bool, int]:
    """Verify Tier A Direct IS in reverse direction to prevent silent mode-drop routing."""
    m_i, m_j = models[ep.schema.src], models[ep.schema.dst]
    log_P_i, log_P_j = make_lifted_pair(m_i, m_j, ep.schema, ep.q_priv_j, ep.q_priv_i)
    est_rev = estimate_edge_direct_is(log_P_j, log_P_i, lifted_j)
    rev_ok = (
        est_rev.overlap >= 0.25
        and np.isfinite(est_rev.khat)
        and est_rev.khat <= 0.5
    )
    denom = float(np.sqrt(max(est_fwd.var + est_rev.var, 1e-12)))
    bi_z = float(abs(est_fwd.delta + est_rev.delta) / denom)
    return bool(rev_ok and np.isfinite(bi_z) and bi_z <= bi_z_thresh), est_rev.n_evals


@dataclass(frozen=True)
class FrozenEdgePlan:
    """Immutable Phase 1 plan for a single directed edge."""

    schema: EdgeSchema
    q_priv_j: PseudoPrior
    q_priv_i: PseudoPrior
    tier: str
    smc_betas: int
    step_std_fwd: jax.Array | None = None
    step_std_rev: jax.Array | None = None
    wt_i: WhiteningTransform | None = None
    wt_j: WhiteningTransform | None = None
    adaptive_ladder: FrozenAdaptiveTierCLadder | None = None


@dataclass(frozen=True)
class FrozenFEPGraphPlan:
    """Immutable Phase 1 perturbation graph plan passed to Phase 2 execution."""

    edges: list[tuple[int, int]]
    cycles: list[list[tuple[int, int]]]
    edge_plans: list[FrozenEdgePlan]
    plan_max_holonomy: float
    plan_evals: int = 0
    refine_rounds_used: int = 0
    pilot_estimates: list[EdgeEstimate] = field(default_factory=list)
    use_bidirectional_tier_c: bool = True


def _fit_smc_step_std(lifted_pilot: jax.Array, rw_scale: float = 0.35) -> jax.Array:
    """Fit frozen per-coordinate SMC proposal scale from Phase 1 lifted pilot draws."""
    d = lifted_pilot.shape[-1]
    return jnp.maximum(jnp.std(lifted_pilot, axis=0), 1e-3) * (rw_scale / jnp.sqrt(max(d, 1)))


def _run_edge_with_plan(
    models: list[ModelSpec],
    ep: FrozenEdgePlan,
    draws_i: jax.Array,
    draws_j: jax.Array,
    edge_key: jax.Array,
    n_smc_reps: int = 4,
    use_bidirectional_tier_c: bool = True,
    tier_c_pooling: str = "equal",
    require_bar_convergence: bool = False,
) -> EdgeEstimate:
    m_i, m_j = models[ep.schema.src], models[ep.schema.dst]
    log_P_i, log_P_j = make_lifted_pair(m_i, m_j, ep.schema, ep.q_priv_j, ep.q_priv_i)
    k_li, k_lj, k_smc = jax.random.split(edge_key, 3)
    lifted_i = lift_node_draws(k_li, draws_i, ep.schema, ep.q_priv_j, is_src=True)

    if ep.tier == "tier_a_is":
        return estimate_edge_direct_is(log_P_i, log_P_j, lifted_i)
    if ep.tier == "tier_b_bridge":
        lifted_j = lift_node_draws(k_lj, draws_j, ep.schema, ep.q_priv_i, is_src=False)
        est = estimate_edge_meng_wong(log_P_i, log_P_j, lifted_i, lifted_j)
        if require_bar_convergence and not est.bar_converged:
            raise RuntimeError(
                f"Frozen Tier B BAR failed to converge on edge {m_i.name}->{m_j.name} "
                f"(residual={est.bar_residual:.3e})."
            )
        return est
    if ep.tier == "tier_b_warp3":
        if ep.wt_i is None or ep.wt_j is None:
            raise ValueError(
                f"Frozen Tier B Warp-III edge {m_i.name}->{m_j.name} requires pilot whitening transforms."
            )
        lifted_j = lift_node_draws(k_lj, draws_j, ep.schema, ep.q_priv_i, is_src=False)
        est = estimate_edge_warp3_bridge(
            log_P_i, log_P_j, lifted_i, lifted_j, ep.wt_i, ep.wt_j
        )
        if require_bar_convergence and not est.bar_converged:
            raise RuntimeError(
                f"Frozen Tier B Warp-III failed to converge on edge {m_i.name}->{m_j.name} "
                f"(residual={est.bar_residual:.3e})."
            )
        return est

    if ep.adaptive_ladder is not None:
        if use_bidirectional_tier_c:
            lifted_j = lift_node_draws(k_lj, draws_j, ep.schema, ep.q_priv_i, is_src=False)
            return estimate_edge_adaptive_smc_bidirectional(
                log_P_i,
                log_P_j,
                lifted_i,
                lifted_j,
                ep.adaptive_ladder,
                k_smc,
                n_reps=n_smc_reps,
                pooling=tier_c_pooling,
            )
        if lifted_i.shape[0] < n_smc_reps:
            raise ValueError(
                f"Unidirectional Adaptive Tier C SMC requires at least n_smc_reps={n_smc_reps} draws; got {lifted_i.shape[0]}."
            )
        n_sub = lifted_i.shape[0] // n_smc_reps
        init_pools = lifted_i[: n_smc_reps * n_sub].reshape(n_smc_reps, n_sub, -1)
        return estimate_edge_adaptive_smc_unidir(
            log_P_i,
            log_P_j,
            init_pools,
            ep.adaptive_ladder,
            k_smc,
            reverse=False,
        )

    if use_bidirectional_tier_c:
        lifted_j = lift_node_draws(k_lj, draws_j, ep.schema, ep.q_priv_i, is_src=False)
        return estimate_edge_smc_bridge_bidirectional(
            log_P_i,
            log_P_j,
            lifted_i,
            lifted_j,
            k_smc,
            n_reps=n_smc_reps,
            n_betas=ep.smc_betas,
            step_std_fwd=ep.step_std_fwd,
            step_std_rev=ep.step_std_rev,
            pooling=tier_c_pooling,
        )

    if lifted_i.shape[0] < n_smc_reps:
        raise ValueError(
            f"Unidirectional Tier C SMC requires at least n_smc_reps={n_smc_reps} draws; got {lifted_i.shape[0]}."
        )
    n_sub = lifted_i.shape[0] // n_smc_reps
    init_pools = lifted_i[: n_smc_reps * n_sub].reshape(n_smc_reps, n_sub, -1)
    return estimate_edge_smc_bridge(
        log_P_i,
        log_P_j,
        init_pools,
        k_smc,
        n_betas=ep.smc_betas,
        step_std=ep.step_std_fwd,
    )


def plan_and_refine_fep_graph(
    models: list[ModelSpec],
    pilot_draws: list[jax.Array],
    plan_key: jax.Array,
    holonomy_thresh: float = 3.0,
    max_refine_rounds: int = 3,
    extra_chords_ratio: float = 0.6,
    spanning_tree_only: bool = False,
    use_full_covariance: bool = True,
    use_bidirectional_tier_c: bool = True,
    n_mix_components: int = 1,
    pilot_chain_ids: list[np.ndarray] | None = None,
    tier_b_mode: str = "standard",
    adaptive_overlap_trigger: float = 0.50,
    verify_tier_a_bidirectional: bool = True,
    tier_c_mode: str = "linear",
    tier_c_target_ess: float = 0.85,
    tier_c_rejuv: int | None = None,
    tier_c_leapfrog: int = 4,
    tier_c_max_steps: int = 350,
) -> FrozenFEPGraphPlan:
    """Phase 1 (uses plan_key ONLY): plan graph, fit pseudo-priors, and refine via holonomy."""
    if tier_b_mode not in {"standard", "warp3_all", "warp3_adaptive"}:
        raise ValueError(f"Unknown tier_b_mode={tier_b_mode!r}.")
    if tier_c_mode not in {"linear", "adaptive_rmh", "adaptive_hmc"}:
        raise ValueError(f"Unknown tier_c_mode={tier_c_mode!r}.")
    tier_c_kernel = "hmc" if tier_c_mode == "adaptive_hmc" else "rmh"

    def _fit_adaptive_tier_c_edge(
        ep_cur: FrozenEdgePlan,
        p_draws_i: jax.Array,
        rk: jax.Array,
    ) -> tuple[FrozenEdgePlan, EdgeEstimate, int]:
        m_i, m_j = models[ep_cur.schema.src], models[ep_cur.schema.dst]
        log_P_i, log_P_j = make_lifted_pair(
            m_i, m_j, ep_cur.schema, ep_cur.q_priv_j, ep_cur.q_priv_i
        )
        k_li, k_lad = jax.random.split(rk)
        p_li = lift_node_draws(k_li, p_draws_i, ep_cur.schema, ep_cur.q_priv_j, is_src=True)
        ladder, lad_evals, lz_pilot = discover_phase1_adaptive_tier_c_ladder(
            log_P_i,
            log_P_j,
            p_li,
            k_lad,
            kernel=tier_c_kernel,
            target_ess=tier_c_target_ess,
            n_rejuv=tier_c_rejuv,
            n_leapfrog=tier_c_leapfrog,
            max_steps=tier_c_max_steps,
        )
        ep_out = replace(
            ep_cur,
            tier="tier_c_smc",
            smc_betas=int(len(ladder.betas) - 1),
            adaptive_ladder=ladder,
        )
        pilot_est = EdgeEstimate(
            delta=float(lz_pilot),
            var=float("nan"),
            overlap=float(ladder.min_ess_frac),
            tier_used=(
                "tier_c_adaptive_hmc_pilot_fwd"
                if tier_c_kernel == "hmc"
                else "tier_c_adaptive_smc_pilot_fwd"
            ),
            n_evals=int(lad_evals),
        )
        return ep_out, pilot_est, int(lad_evals)
    edges, _, cycles = build_2connected_perturbation_graph(
        models,
        pilot_draws,
        extra_chords_ratio=extra_chords_ratio,
        spanning_tree_only=spanning_tree_only,
    )
    edge_plans: list[FrozenEdgePlan] = []
    pilot_ests: list[EdgeEstimate] = []
    k_run = plan_key
    plan_evals = 0
    default_tier_b = "tier_b_warp3" if tier_b_mode == "warp3_all" else "tier_b_bridge"

    for i, j in edges:
        sch = build_edge_schema(models[i], models[j], i, j)
        if n_mix_components > 1:
            q_pj: PseudoPrior = fit_conditional_mix_pseudo_prior(
                pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx, n_components=n_mix_components
            )
            q_pi: PseudoPrior = fit_conditional_mix_pseudo_prior(
                pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx, n_components=n_mix_components
            )
        else:
            q_pj = fit_conditional_pseudo_prior(
                pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx
            )
            q_pi = fit_conditional_pseudo_prior(
                pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx
            )
        # Fit frozen SMC proposal scales (and optional Warp-III whitening) from Phase 1 lifted pilot draws
        k_run, k_si, k_sj, ke = jax.random.split(k_run, 4)
        lifted_pi = lift_node_draws(k_si, pilot_draws[i], sch, q_pj, is_src=True)
        lifted_pj = lift_node_draws(k_sj, pilot_draws[j], sch, q_pi, is_src=False)
        step_std_fwd = _fit_smc_step_std(lifted_pi)
        step_std_rev = _fit_smc_step_std(lifted_pj)
        wt_i = fit_whitening_transform(np.asarray(lifted_pi)) if tier_b_mode != "standard" else None
        wt_j = fit_whitening_transform(np.asarray(lifted_pj)) if tier_b_mode != "standard" else None

        # Tier A Direct IS is only eligible when BOTH endpoints share the exact same
        # coordinate space (d_priv_dst == 0 and d_priv_src == 0) AND passes bidirectional
        # forward/reverse agreement to guard against silent mode-drop blindness.
        init_tier = (
            "tier_a_is" if (sch.d_priv_dst == 0 and sch.d_priv_src == 0) else default_tier_b
        )
        ep = FrozenEdgePlan(
            sch,
            q_pj,
            q_pi,
            tier=init_tier,
            smc_betas=16,
            step_std_fwd=step_std_fwd,
            step_std_rev=step_std_rev,
            wt_i=wt_i,
            wt_j=wt_j,
        )
        est = _run_edge_with_plan(
            models, ep, pilot_draws[i], pilot_draws[j], ke,
            use_bidirectional_tier_c=use_bidirectional_tier_c,
        )
        plan_evals += est.n_evals

        if ep.tier == "tier_a_is":
            fwd_ok = (
                est.overlap >= 0.25
                and np.isfinite(est.khat)
                and est.khat <= 0.5
            )
            bi_ok = True
            if fwd_ok and verify_tier_a_bidirectional:
                bi_ok, rev_evals = _tier_a_passes_bidirectional_check(
                    models, ep, est, lifted_pj
                )
                plan_evals += rev_evals
            if not (fwd_ok and bi_ok):
                ep = replace(ep, tier=default_tier_b)
                k_run, ke = jax.random.split(k_run)
                est = _run_edge_with_plan(
                    models, ep, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est.n_evals

        if (
            tier_b_mode == "warp3_adaptive"
            and ep.tier == "tier_b_bridge"
            and (est.overlap < adaptive_overlap_trigger or not est.bar_converged)
        ):
            ep_w3 = replace(ep, tier="tier_b_warp3")
            k_run, ke = jax.random.split(k_run)
            est_w3 = _run_edge_with_plan(
                models, ep_w3, pilot_draws[i], pilot_draws[j], ke,
                use_bidirectional_tier_c=use_bidirectional_tier_c,
            )
            plan_evals += est_w3.n_evals
            eff_std = est.var * est.n_evals if est.bar_converged else float("inf")
            eff_w3 = est_w3.var * est_w3.n_evals if est_w3.bar_converged else float("inf")
            if est_w3.bar_converged and (
                (not est.bar_converged) or (eff_w3 < eff_std and est_w3.overlap > est.overlap)
            ):
                ep = ep_w3
                est = est_w3

        if est.overlap < 0.05 or (
            ep.tier in {"tier_b_bridge", "tier_b_warp3"} and not est.bar_converged
        ):
            k_run, ke = jax.random.split(k_run)
            if tier_c_mode != "linear":
                ep, est, lad_ev = _fit_adaptive_tier_c_edge(ep, pilot_draws[i], ke)
                plan_evals += lad_ev
            else:
                ep = replace(ep, tier="tier_c_smc", smc_betas=16)
                est = _run_edge_with_plan(
                    models, ep, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est.n_evals

        edge_plans.append(ep)
        pilot_ests.append(est)

    sol = solve_cycle_closure_laplacian(
        len(models), edges, pilot_ests, cycles,
        use_full_covariance=use_full_covariance,
        use_bidirectional_blame=use_bidirectional_tier_c,
        chain_ids=pilot_chain_ids,
    )
    rounds_used = 0
    for _ in range(max_refine_rounds):
        max_hol = float(jnp.max(sol.cycle_holonomy_z)) if cycles else 0.0
        max_bi = float(np.nanmax(np.asarray(sol.edge_bi_z))) if np.any(np.isfinite(np.asarray(sol.edge_bi_z))) else 0.0
        if max_hol <= holonomy_thresh and max_bi <= holonomy_thresh:
            break
        rounds_used += 1
        e_star = int(jnp.argmax(sol.edge_blame_z))
        ep_old = edge_plans[e_star]
        i, j = edges[e_star]
        k_run, ke = jax.random.split(k_run)
        if ep_old.tier == "tier_a_is":
            ep_new = replace(ep_old, tier=default_tier_b)
            est_new = _run_edge_with_plan(
                models, ep_new, pilot_draws[i], pilot_draws[j], ke,
                use_bidirectional_tier_c=use_bidirectional_tier_c,
            )
            plan_evals += est_new.n_evals
        elif ep_old.tier == "tier_b_bridge":
            if tier_b_mode == "warp3_adaptive" and ep_old.wt_i is not None and ep_old.wt_j is not None:
                ep_new = replace(ep_old, tier="tier_b_warp3")
                est_new = _run_edge_with_plan(
                    models, ep_new, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est_new.n_evals
            elif tier_c_mode != "linear":
                ep_new, est_new, lad_ev = _fit_adaptive_tier_c_edge(ep_old, pilot_draws[i], ke)
                plan_evals += lad_ev
            else:
                ep_new = replace(ep_old, tier="tier_c_smc", smc_betas=20)
                est_new = _run_edge_with_plan(
                    models, ep_new, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est_new.n_evals
        elif ep_old.tier == "tier_b_warp3":
            if tier_c_mode != "linear":
                ep_new, est_new, lad_ev = _fit_adaptive_tier_c_edge(ep_old, pilot_draws[i], ke)
                plan_evals += lad_ev
            else:
                ep_new = replace(ep_old, tier="tier_c_smc", smc_betas=20)
                est_new = _run_edge_with_plan(
                    models, ep_new, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est_new.n_evals
        else:
            if tier_c_mode != "linear":
                ep_new, est_new, lad_ev = _fit_adaptive_tier_c_edge(ep_old, pilot_draws[i], ke)
                plan_evals += lad_ev
            else:
                ep_new = replace(ep_old, smc_betas=min(ep_old.smc_betas * 2, 128))
                est_new = _run_edge_with_plan(
                    models, ep_new, pilot_draws[i], pilot_draws[j], ke,
                    use_bidirectional_tier_c=use_bidirectional_tier_c,
                )
                plan_evals += est_new.n_evals
        edge_plans[e_star] = ep_new
        pilot_ests[e_star] = est_new
        sol = solve_cycle_closure_laplacian(
            len(models), edges, pilot_ests, cycles,
            use_full_covariance=use_full_covariance,
            use_bidirectional_blame=use_bidirectional_tier_c,
            chain_ids=pilot_chain_ids,
        )

    final_hol = float(jnp.max(sol.cycle_holonomy_z)) if cycles else 0.0
    return FrozenFEPGraphPlan(
        edges=edges,
        cycles=cycles,
        edge_plans=edge_plans,
        plan_max_holonomy=final_hol,
        plan_evals=plan_evals,
        refine_rounds_used=rounds_used,
        pilot_estimates=pilot_ests,
        use_bidirectional_tier_c=use_bidirectional_tier_c,
    )


def execute_frozen_fep_graph(
    models: list[ModelSpec],
    exec_draws: list[jax.Array],
    plan: FrozenFEPGraphPlan,
    exec_key: jax.Array,
    unary_anchors: dict[int, tuple[float, float]] | None = None,
    use_full_covariance: bool = True,
    use_bidirectional_tier_c: bool | None = None,
    exec_chain_ids: list[np.ndarray] | None = None,
) -> tuple[CycleClosureSolution, list[EdgeEstimate]]:
    """Phase 2 (uses exec_key ONLY): execute the frozen plan once with zero adaptive re-routing."""
    if use_bidirectional_tier_c is None:
        bi_flag = plan.use_bidirectional_tier_c
    else:
        if bool(use_bidirectional_tier_c) != bool(plan.use_bidirectional_tier_c):
            raise ValueError(
                f"Inconsistent use_bidirectional_tier_c: plan froze {plan.use_bidirectional_tier_c}, "
                f"but execute_frozen_fep_graph received {use_bidirectional_tier_c}."
            )
        bi_flag = bool(use_bidirectional_tier_c)

    edge_keys = jax.random.split(exec_key, len(plan.edges))
    estimates = [
        _run_edge_with_plan(
            models, ep, exec_draws[ep.schema.src], exec_draws[ep.schema.dst], ek,
            use_bidirectional_tier_c=bi_flag,
            require_bar_convergence=True,
        )
        for ep, ek in zip(plan.edge_plans, edge_keys)
    ]
    for ep, est in zip(plan.edge_plans, estimates):
        if est.tier_used in {"tier_b_bridge", "tier_b_warp3"} and not est.bar_converged:
            raise RuntimeError(
                f"Frozen execution BAR failed to converge on edge "
                f"{models[ep.schema.src].name}->{models[ep.schema.dst].name} "
                f"(residual={est.bar_residual:.3e})."
            )
    sol = solve_cycle_closure_laplacian(
        len(models),
        plan.edges,
        estimates,
        plan.cycles,
        unary_anchors=unary_anchors,
        use_full_covariance=use_full_covariance,
        use_bidirectional_blame=bi_flag,
        chain_ids=exec_chain_ids,
    )
    return sol, estimates


# =============================================================================
# 6. Incremental Online Model Attachment (M -> M+1 Hot-Reload)
# =============================================================================


@dataclass(frozen=True)
class FEPGraphState:
    """Cached state of an executed M-model FEP graph for O(1) online attachment."""

    models: list[ModelSpec]
    pilot_draws: list[jax.Array]
    exec_draws: list[jax.Array]
    plan: FrozenFEPGraphPlan
    estimates: list[EdgeEstimate]
    solution: CycleClosureSolution


@dataclass(frozen=True)
class AttachmentResult:
    """Diagnostics for a single M -> M+1 incremental online model attachment."""

    new_model_idx: int
    neighbor_indices: tuple[int, ...]
    new_edges: tuple[tuple[int, int], ...]
    new_cycles_added: int
    plan_evals: int
    exec_evals: int
    total_evals: int
    wall_time_s: float
    max_new_cycle_holonomy: float
    bridge_time_s: float = 0.0
    reconcile_time_s: float = 0.0
    attach_refine_rounds: int = 0


def _graph_shortest_path_edges(
    edges: list[tuple[int, int]], u: int, v: int
) -> list[tuple[int, int]]:
    """BFS shortest path in an undirected graph returning [(edge_idx, sign)] from u to v."""
    adj: dict[int, list[tuple[int, int, int]]] = {}
    for e_idx, (i, j) in enumerate(edges):
        adj.setdefault(i, []).append((j, e_idx, +1))
        adj.setdefault(j, []).append((i, e_idx, -1))
    return _tree_path_edges(adj, u, v)


def attach_model_to_fep_graph(
    state: FEPGraphState,
    new_model: ModelSpec,
    new_pilot_draws: jax.Array,
    new_exec_draws: jax.Array,
    plan_key: jax.Array,
    exec_key: jax.Array,
    k_neighbors: int = 3,
    lift_penalty: float = 0.35,
    holonomy_thresh: float = 3.0,
    max_refine_rounds: int = 2,
    use_full_covariance: bool = True,
    use_bidirectional_tier_c: bool | None = None,
    n_mix_components: int = 1,
) -> tuple[FEPGraphState, AttachmentResult]:
    """Attach a new candidate model M_{M+1} to a cached M-model FEP graph at O(1) cost.

    Selects the k_neighbors (default 3, >= 2) closest Bhattacharyya neighbors in the cached
    graph, preserving 2-edge-connectivity and creating (k - 1) >= 1 new diagnostic cycles.
    Plans and executes ONLY the k new edges under strict two-phase separation (plan_key vs.
    exec_key), reuses all cached EdgeEstimates (including empirical influence functions
    psi_src / psi_dst for cross-covariance with incident cached edges), and runs
    Generalized GLS reconciliation to update all (M+1 choose 2) pairwise log-Bayes factors.
    """
    t0 = time.perf_counter()
    if len(state.plan.pilot_estimates) != len(state.plan.edges):
        raise ValueError(
            "state.plan.pilot_estimates must match state.plan.edges to preserve Phase 1 / Phase 2 separation."
        )
    if use_bidirectional_tier_c is None:
        bi_flag = state.plan.use_bidirectional_tier_c
    else:
        if bool(use_bidirectional_tier_c) != bool(state.plan.use_bidirectional_tier_c):
            raise ValueError(
                f"Inconsistent use_bidirectional_tier_c: cached plan froze {state.plan.use_bidirectional_tier_c}, "
                f"but attach_model_to_fep_graph received {use_bidirectional_tier_c}."
            )
        bi_flag = bool(use_bidirectional_tier_c)

    m_old = len(state.models)
    m_new = m_old
    k = min(max(2, k_neighbors), m_old)

    # 1. Score Bhattacharyya + dimension-lift cost from each cached model to new_model
    new_mu = np.asarray(jnp.mean(new_pilot_draws, axis=0), dtype=np.float64)
    new_cov = np.atleast_2d(np.cov(np.asarray(new_pilot_draws, dtype=np.float64).T))
    cand_neighbors: list[tuple[float, int]] = []
    for i in range(m_old):
        sch = build_edge_schema(state.models[i], new_model, i, m_new)
        if sch.d_shared > 0:
            si = list(sch.shared_src_idx)
            sj = list(sch.shared_dst_idx)
            mu_i = np.asarray(jnp.mean(state.pilot_draws[i], axis=0), dtype=np.float64)
            cov_i = np.atleast_2d(np.cov(np.asarray(state.pilot_draws[i], dtype=np.float64).T))
            db = _bhattacharyya_gaussian(
                mu_i[si], cov_i[np.ix_(si, si)], new_mu[sj], new_cov[np.ix_(sj, sj)]
            )
        else:
            db = 5.0
        cost = db + lift_penalty * (sch.d_priv_src + sch.d_priv_dst)
        cand_neighbors.append((cost, i))
    cand_neighbors.sort(key=lambda t: t[0])
    neighbors = tuple(idx for _, idx in cand_neighbors[:k])

    # 2. Form k new edges and (k - 1) new independent diagnostic cycles
    e_base = len(state.plan.edges)
    new_edges = tuple((u, m_new) for u in neighbors)
    new_cycles: list[list[tuple[int, int]]] = []
    for r in range(1, k):
        path = _graph_shortest_path_edges(state.plan.edges, neighbors[0], neighbors[r])
        if path:
            new_cycles.append(path + [(e_base + r, +1), (e_base, -1)])

    all_models = list(state.models) + [new_model]
    all_pilot = list(state.pilot_draws) + [new_pilot_draws]
    all_exec = list(state.exec_draws) + [new_exec_draws]
    all_edges = list(state.plan.edges) + list(new_edges)
    all_cycles = list(state.plan.cycles) + new_cycles

    # 3. Phase 1 (plan_key ONLY): fit pseudo-priors and route ONLY the k new edges
    t_bridge_start = time.perf_counter()
    k_run = plan_key
    new_edge_plans: list[FrozenEdgePlan] = []
    new_pilot_ests: list[EdgeEstimate] = []
    attach_plan_evals = 0

    for u, v in new_edges:
        sch = build_edge_schema(all_models[u], all_models[v], u, v)
        if n_mix_components > 1:
            q_pj: PseudoPrior = fit_conditional_mix_pseudo_prior(
                all_pilot[v], sch.shared_dst_idx, sch.priv_dst_idx, n_components=n_mix_components
            )
            q_pi: PseudoPrior = fit_conditional_mix_pseudo_prior(
                all_pilot[u], sch.shared_src_idx, sch.priv_src_idx, n_components=n_mix_components
            )
        else:
            q_pj = fit_conditional_pseudo_prior(all_pilot[v], sch.shared_dst_idx, sch.priv_dst_idx)
            q_pi = fit_conditional_pseudo_prior(all_pilot[u], sch.shared_src_idx, sch.priv_src_idx)

        k_run, k_si, k_sj, ke = jax.random.split(k_run, 4)
        lifted_pi = lift_node_draws(k_si, all_pilot[u], sch, q_pj, is_src=True)
        lifted_pj = lift_node_draws(k_sj, all_pilot[v], sch, q_pi, is_src=False)
        step_std_fwd = _fit_smc_step_std(lifted_pi)
        step_std_rev = _fit_smc_step_std(lifted_pj)

        init_tier = (
            "tier_a_is" if (sch.d_priv_dst == 0 and sch.d_priv_src == 0) else "tier_b_bridge"
        )
        ep = FrozenEdgePlan(
            sch,
            q_pj,
            q_pi,
            tier=init_tier,
            smc_betas=16,
            step_std_fwd=step_std_fwd,
            step_std_rev=step_std_rev,
        )
        est = _run_edge_with_plan(
            all_models, ep, all_pilot[u], all_pilot[v], ke,
            use_bidirectional_tier_c=bi_flag,
        )
        attach_plan_evals += est.n_evals

        if ep.tier == "tier_a_is":
            fwd_ok = (
                est.overlap >= 0.25
                and np.isfinite(est.khat)
                and est.khat <= 0.5
            )
            bi_ok = True
            if fwd_ok:
                bi_ok, rev_evals = _tier_a_passes_bidirectional_check(
                    all_models, ep, est, lifted_pj
                )
                attach_plan_evals += rev_evals
            if not (fwd_ok and bi_ok):
                ep = replace(ep, tier="tier_b_bridge")
                k_run, ke = jax.random.split(k_run)
                est = _run_edge_with_plan(
                    all_models, ep, all_pilot[u], all_pilot[v], ke,
                    use_bidirectional_tier_c=bi_flag,
                )
                attach_plan_evals += est.n_evals
        if est.overlap < 0.05 or (ep.tier == "tier_b_bridge" and not est.bar_converged):
            ep = replace(ep, tier="tier_c_smc", smc_betas=16)
            k_run, ke = jax.random.split(k_run)
            est = _run_edge_with_plan(
                all_models, ep, all_pilot[u], all_pilot[v], ke,
                use_bidirectional_tier_c=bi_flag,
            )
            attach_plan_evals += est.n_evals

        new_edge_plans.append(ep)
        new_pilot_ests.append(est)

    # Check holonomy on newly formed cycles (refining ONLY new edges, strictly on plan_key).
    # Use cached Phase 1 pilot estimates (never Phase 2 state.estimates) to prevent
    # exec_key -> plan_key leakage across sequential attachments.
    cached_pilot_ests = list(state.plan.pilot_estimates)
    attach_rounds_used = 0

    for _ in range(max_refine_rounds):
        if not new_cycles:
            break
        pilot_combined_ests = cached_pilot_ests + new_pilot_ests
        sol_pilot = solve_cycle_closure_laplacian(
            len(all_models),
            all_edges,
            pilot_combined_ests,
            all_cycles,
            use_full_covariance=use_full_covariance,
            use_bidirectional_blame=bi_flag,
        )
        new_hols = np.asarray(sol_pilot.cycle_holonomy_z[-len(new_cycles) :], dtype=np.float64)
        new_bi = np.asarray(sol_pilot.edge_bi_z[e_base:], dtype=np.float64)
        max_new_hol = float(np.max(new_hols)) if new_hols.size > 0 else 0.0
        max_new_bi = float(np.nanmax(new_bi)) if np.any(np.isfinite(new_bi)) else 0.0
        if max_new_hol <= holonomy_thresh and max_new_bi <= holonomy_thresh:
            break

        attach_rounds_used += 1
        new_blames = np.asarray(sol_pilot.edge_blame_z[e_base:], dtype=np.float64)
        local_idx = int(np.argmax(new_blames))
        ep_old = new_edge_plans[local_idx]
        if ep_old.tier == "tier_a_is":
            ep_new = replace(ep_old, tier="tier_b_bridge")
        elif ep_old.tier == "tier_b_bridge":
            ep_new = replace(ep_old, tier="tier_c_smc", smc_betas=20)
        else:
            ep_new = replace(ep_old, smc_betas=min(ep_old.smc_betas * 2, 128))
        new_edge_plans[local_idx] = ep_new
        u, v = new_edges[local_idx]
        k_run, ke = jax.random.split(k_run)
        est_new = _run_edge_with_plan(
            all_models, ep_new, all_pilot[u], all_pilot[v], ke,
            use_bidirectional_tier_c=bi_flag,
        )
        attach_plan_evals += est_new.n_evals
        new_pilot_ests[local_idx] = est_new

    # Compute final frozen-plan holonomy strictly from Phase 1 pilot estimates (never Phase 2!)
    all_pilot_estimates = cached_pilot_ests + new_pilot_ests
    sol_pilot_final = solve_cycle_closure_laplacian(
        len(all_models),
        all_edges,
        all_pilot_estimates,
        all_cycles,
        use_full_covariance=use_full_covariance,
        use_bidirectional_blame=bi_flag,
    )
    final_plan_max_hol = float(jnp.max(sol_pilot_final.cycle_holonomy_z)) if all_cycles else 0.0

    # 4. Phase 2 (exec_key ONLY): execute ONLY the k new edges once and reconcile globally
    exec_edge_keys = jax.random.split(exec_key, len(new_edge_plans))
    new_exec_ests = [
        _run_edge_with_plan(
            all_models, ep, all_exec[ep.schema.src], all_exec[ep.schema.dst], ek,
            use_bidirectional_tier_c=bi_flag,
            require_bar_convergence=True,
        )
        for ep, ek in zip(new_edge_plans, exec_edge_keys)
    ]
    bridge_time_s = time.perf_counter() - t_bridge_start
    attach_exec_evals = sum(e.n_evals for e in new_exec_ests)

    all_edge_plans = list(state.plan.edge_plans) + new_edge_plans
    all_estimates = list(state.estimates) + new_exec_ests
    for ep, est in zip(all_edge_plans, all_estimates):
        if est.tier_used == "tier_b_bridge" and not est.bar_converged:
            raise RuntimeError(
                f"Attachment execution BAR failed to converge on edge "
                f"{all_models[ep.schema.src].name}->{all_models[ep.schema.dst].name} "
                f"(residual={est.bar_residual:.3e})."
            )

    t_rec_start = time.perf_counter()
    sol_new = solve_cycle_closure_laplacian(
        len(all_models),
        all_edges,
        all_estimates,
        all_cycles,
        use_full_covariance=use_full_covariance,
        use_bidirectional_blame=bi_flag,
    )
    reconcile_time_s = time.perf_counter() - t_rec_start
    max_hol_new = (
        float(jnp.max(sol_new.cycle_holonomy_z[-len(new_cycles) :]))
        if new_cycles
        else 0.0
    )

    new_plan = FrozenFEPGraphPlan(
        edges=all_edges,
        cycles=all_cycles,
        edge_plans=all_edge_plans,
        plan_max_holonomy=final_plan_max_hol,
        plan_evals=state.plan.plan_evals + attach_plan_evals,
        refine_rounds_used=state.plan.refine_rounds_used + attach_rounds_used,
        pilot_estimates=all_pilot_estimates,
        use_bidirectional_tier_c=bi_flag,
    )
    new_state = FEPGraphState(
        models=all_models,
        pilot_draws=all_pilot,
        exec_draws=all_exec,
        plan=new_plan,
        estimates=all_estimates,
        solution=sol_new,
    )
    dt = time.perf_counter() - t0
    info = AttachmentResult(
        new_model_idx=m_new,
        neighbor_indices=neighbors,
        new_edges=new_edges,
        new_cycles_added=len(new_cycles),
        plan_evals=attach_plan_evals,
        exec_evals=attach_exec_evals,
        total_evals=attach_plan_evals + attach_exec_evals,
        wall_time_s=dt,
        max_new_cycle_holonomy=max_hol_new,
        bridge_time_s=bridge_time_s,
        reconcile_time_s=reconcile_time_s,
        attach_refine_rounds=attach_rounds_used,
    )
    return new_state, info


__all__ = [
    "ModelSpec",
    "EdgeSchema",
    "build_edge_schema",
    "ConditionalPseudoPrior",
    "ConditionalMixStudentT",
    "PseudoPrior",
    "fit_conditional_pseudo_prior",
    "fit_conditional_mix_pseudo_prior",
    "make_lifted_pair",
    "lift_node_draws",
    "build_2connected_perturbation_graph",
    "EdgeEstimate",
    "WhiteningTransform",
    "fit_whitening_transform",
    "solve_meng_wong_np",
    "estimate_independent_warp3_single",
    "estimate_edge_direct_is",
    "estimate_edge_meng_wong",
    "estimate_edge_warp3_bridge",
    "estimate_edge_smc_bridge",
    "estimate_edge_smc_bridge_bidirectional",
    "FrozenAdaptiveTierCLadder",
    "discover_phase1_adaptive_tier_c_ladder",
    "estimate_edge_adaptive_smc_unidir",
    "estimate_edge_adaptive_smc_bidirectional",
    "assemble_edge_covariance",
    "compute_edge_equivalence_classes",
    "rank_edges_with_ties",
    "CycleClosureSolution",
    "solve_cycle_closure_laplacian",
    "FrozenEdgePlan",
    "FrozenFEPGraphPlan",
    "plan_and_refine_fep_graph",
    "execute_frozen_fep_graph",
    "FEPGraphState",
    "AttachmentResult",
    "attach_model_to_fep_graph",
]
