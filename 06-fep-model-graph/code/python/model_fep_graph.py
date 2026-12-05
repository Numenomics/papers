"""FEP-Style Cycle-Closure Perturbation Graphs for Multi-Model Bayes (Project #110).

Implements exact conditional Student-t dimension-lifting bridges, sparse
2-edge-connected perturbation graphs, an adaptive 3-tier edge estimator router
(Direct IS/PSIS, Meng-Wong BAR bridge, Replicated Model-Tempering SMC),
weighted Graph Laplacian GLS reconciliation with exact Sherman-Morrison
leave-one-edge-out blame localization, and strict two-phase (plan_key / exec_key)
holonomy refinement.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln, logsumexp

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


def make_lifted_pair(
    m_i: ModelSpec,
    m_j: ModelSpec,
    schema: EdgeSchema,
    q_priv_j: ConditionalPseudoPrior,
    q_priv_i: ConditionalPseudoPrior,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array]]:
    """Construct lifted unnormalized log-densities (log_P_i, log_P_j) on R^{d_lifted}."""
    idx_i = jnp.asarray(schema.reconstruct_src_idx)
    idx_j = jnp.asarray(schema.reconstruct_dst_idx)
    ds, dpi = schema.d_shared, schema.d_priv_src

    def log_P_i(theta_ij: jax.Array) -> jax.Array:
        th_s = theta_ij[:ds]
        th_pj = theta_ij[ds + dpi :]
        th_i = theta_ij[idx_i]
        return m_i.log_prob(th_i) + q_priv_j.log_prob(th_pj, th_s)

    def log_P_j(theta_ij: jax.Array) -> jax.Array:
        th_s = theta_ij[:ds]
        th_pi = theta_ij[ds : ds + dpi]
        th_j = theta_ij[idx_j]
        return m_j.log_prob(th_j) + q_priv_i.log_prob(th_pi, th_s)

    return log_P_i, log_P_j


def lift_node_draws(
    key: jax.Array,
    draws_node: jax.Array,
    schema: EdgeSchema,
    q_other_priv: ConditionalPseudoPrior,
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
    """Result of estimating a single directed edge delta = log(Z_j / Z_i)."""

    delta: float
    var: float
    overlap: float
    tier_used: str
    n_evals: int = 0
    khat: float = float("nan")


def _pareto_khat(log_weights: np.ndarray) -> float:
    """PSIS Pareto shape k_hat (Zhang & Stephens 2009 / Vehtari et al. 2017)."""
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    if np.allclose(lw, lw[0], atol=1e-12):
        return 0.0
    lw = lw - np.max(lw)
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
    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x[-1]) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * q25)
    prod = np.clip(1.0 - theta[:, None] * x[None, :], 1e-15, None)
    k_zs = -np.mean(np.log(prod), axis=1)
    valid = np.abs(k_zs) > 1e-12
    log_lik = np.full(m_grid, -np.inf, dtype=np.float64)
    log_lik[valid] = n * (np.log(theta[valid] / k_zs[valid]) + k_zs[valid] - 1.0)
    if not np.any(np.isfinite(log_lik)):
        return 0.0
    log_lik -= np.max(log_lik)
    weights = np.exp(log_lik)
    weights /= np.sum(weights)
    return float(-np.sum(weights * k_zs))


def estimate_edge_direct_is(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
) -> EdgeEstimate:
    """Tier A: Fast 1-way importance sampling from lifted M_i -> M_j."""
    diff = jax.vmap(log_P_j)(draws_i_lifted) - jax.vmap(log_P_i)(draws_i_lifted)
    n = diff.shape[0]
    delta = float(logsumexp(diff) - jnp.log(n))
    w_norm = jax.nn.softmax(diff)
    ess = float(1.0 / jnp.sum(w_norm**2))
    var = max(float(1.0 / max(ess, 1.5) - 1.0 / n), 1e-6)
    khat = _pareto_khat(np.asarray(diff, dtype=np.float64))
    return EdgeEstimate(
        delta=delta,
        var=var,
        overlap=ess / n,
        tier_used="tier_a_is",
        n_evals=2 * n,
        khat=khat,
    )


@partial(jax.jit, static_argnames=("n_iters",))
def _meng_wong_solve(l1: jax.Array, l2: jax.Array, n_iters: int = 35):
    n1, n2 = l1.shape[0], l2.shape[0]
    log_s1 = jnp.log(n1 / (n1 + n2))
    log_s2 = jnp.log(n2 / (n1 + n2))
    r0 = 0.5 * (jnp.median(l1) + jnp.median(l2))

    def _step(_, r):
        log_f1 = -jnp.logaddexp(log_s1 + r - l1, log_s2)
        log_f2 = -jnp.logaddexp(log_s1, log_s2 + l2 - r)
        num = logsumexp(log_f1) - jnp.log(n1)
        den = logsumexp(log_f2) - jnp.log(n2)
        return r + (num - den)

    r_hat = jax.lax.fori_loop(0, n_iters, _step, r0)
    f1 = jnp.exp(-jnp.logaddexp(log_s1 + r_hat - l1, log_s2))
    f2 = jnp.exp(-jnp.logaddexp(log_s1, log_s2 + l2 - r_hat))
    return r_hat, jnp.mean(f1), jnp.mean(f2), jnp.var(f1), jnp.var(f2)


def estimate_edge_meng_wong(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    draws_i_lifted: jax.Array,
    draws_j_lifted: jax.Array,
    n_iters: int = 35,
    ess_ratio_i: float = 1.0,
    ess_ratio_j: float = 1.0,
) -> EdgeEstimate:
    """Tier B: Log-space Meng-Wong (BAR) optimal bridge sampling + exact asymptotic variance."""
    l1 = jax.vmap(log_P_j)(draws_i_lifted) - jax.vmap(log_P_i)(draws_i_lifted)
    l2 = jax.vmap(log_P_j)(draws_j_lifted) - jax.vmap(log_P_i)(draws_j_lifted)
    n1, n2 = l1.shape[0], l2.shape[0]
    r_hat, mean_f1, mean_f2, var_f1, var_f2 = _meng_wong_solve(l1, l2, n_iters=n_iters)
    overlap = float(0.5 * (mean_f1 + mean_f2))

    n1_eff = max(n1 * ess_ratio_i, 2.0)
    n2_eff = max(n2 * ess_ratio_j, 2.0)
    var_hat = float(
        var_f1 / (n1_eff * (mean_f1**2 + 1e-24))
        + var_f2 / (n2_eff * (mean_f2**2 + 1e-24))
    )
    return EdgeEstimate(
        delta=float(r_hat),
        var=max(var_hat, 1e-6),
        overlap=overlap,
        tier_used="tier_b_bridge",
        n_evals=2 * (n1 + n2),
    )


def estimate_edge_smc_bridge(
    log_P_i: Callable[[jax.Array], jax.Array],
    log_P_j: Callable[[jax.Array], jax.Array],
    init_draws_i: jax.Array,
    rng_key: jax.Array,
    n_betas: int = 16,
    n_rejuv: int = 3,
    rw_scale: float = 0.35,
) -> EdgeEstimate:
    """Tier C: Replicated exact Model-Tempering SMC Bridge from P_i^{(ij)} -> P_j^{(ij)}.

    Uses a fixed frozen resampling schedule for strict finite-N unbiasedness of
    exp(delta_hat), and R parallel replicates for honest empirical variance.
    """
    n_reps, n_sub, d = init_draws_i.shape
    betas = jnp.linspace(0.0, 1.0, n_betas + 1, dtype=jnp.float64)
    step_std = jnp.maximum(
        jnp.std(init_draws_i.reshape(-1, d), axis=0), 1e-3
    ) * (rw_scale / jnp.sqrt(max(d, 1)))
    vg_i = jax.vmap(log_P_i)
    vg_j = jax.vmap(log_P_j)

    def _run_one_rep(x0: jax.Array, rep_key: jax.Array) -> tuple[jax.Array, jax.Array]:
        lp_i0 = vg_i(x0)
        lp_j0 = vg_j(x0)
        step_keys = jax.random.split(rep_key, n_betas)

        def _smc_step(carry, inp):
            x, lpi, lpj, log_z = carry
            b_prev, b_next, sk = inp
            db = b_next - b_prev
            # 1. Exact Feynman-Kac incremental weight & unbiased log_Z accumulation
            log_w = db * (lpj - lpi)
            log_z = log_z + (logsumexp(log_w) - jnp.log(n_sub))
            w_norm = jax.nn.softmax(log_w)
            ess_frac = 1.0 / (n_sub * jnp.sum(w_norm**2))

            # 2. Frozen-schedule systematic resampling (strictly unbiased for Z_j / Z_i)
            k_res, k_mh = jax.random.split(sk)
            cdf = jnp.cumsum(w_norm)
            u = (jax.random.uniform(k_res, dtype=jnp.float64) + jnp.arange(n_sub)) / n_sub
            anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n_sub - 1)
            x, lpi, lpj = x[anc], lpi[anc], lpj[anc]

            # 3. Exact RWMH rejuvenation targeting (1 - b_next)*log_P_i + b_next*log_P_j
            def _rejuv(rcarry, rk):
                xr, lpi_r, lpj_r = rcarry
                k_prop, k_u = jax.random.split(rk)
                x_prop = xr + jax.random.normal(k_prop, xr.shape, dtype=jnp.float64) * step_std[None, :]
                lpi_p, lpj_p = vg_i(x_prop), vg_j(x_prop)
                cur_t = (1.0 - b_next) * lpi_r + b_next * lpj_r
                prop_t = (1.0 - b_next) * lpi_p + b_next * lpj_p
                acc = jnp.log(jax.random.uniform(k_u, (n_sub,), dtype=jnp.float64)) < (prop_t - cur_t)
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
            (x0, lp_i0, lp_j0, jnp.asarray(0.0, dtype=jnp.float64)),
            (betas[:-1], betas[1:], step_keys),
        )
        return log_z_final, jnp.min(ess_hist)

    rep_keys = jax.random.split(rng_key, n_reps)
    log_zs, min_esses = jax.jit(jax.vmap(_run_one_rep))(init_draws_i, rep_keys)
    delta_pool = float(logsumexp(log_zs) - jnp.log(n_reps))
    var_rep = float(jnp.var(log_zs, ddof=1) / n_reps) if n_reps > 1 else 1e-2
    n_evals = 2 * n_reps * n_sub * (1 + n_betas * n_rejuv)
    return EdgeEstimate(
        delta=delta_pool,
        var=max(var_rep, 1e-6),
        overlap=float(jnp.mean(min_esses)),
        tier_used="tier_c_smc",
        n_evals=n_evals,
    )


# =============================================================================
# 4. Weighted Graph Laplacian MLE & Exact GLS Cycle-Closure Diagnostics
# =============================================================================


@dataclass(frozen=True)
class CycleClosureSolution:
    """Global GLS reconciliation solution and cycle-closure failure diagnostics."""

    log_z_hat: jax.Array         # (M,) globally consistent log-evidences
    cov_log_z: jax.Array         # (M, M) analytical covariance matrix
    edge_residuals: jax.Array    # (E,) r = delta_hat - B @ z_rel
    edge_blame_z: jax.Array      # (E,) exact leave-one-edge-out t_e^blame
    cycle_holonomy_z: jax.Array  # (C,) per-fundamental-cycle h_C
    global_chi2: float           # r^T W_E r
    cycle_df: int                # E - M + 1


def solve_cycle_closure_laplacian(
    n_models: int,
    edges: list[tuple[int, int]],
    estimates: list[EdgeEstimate],
    cycles: list[list[tuple[int, int]]],
    unary_anchors: dict[int, tuple[float, float]] | None = None,
) -> CycleClosureSolution:
    """Solve the weighted Graph Laplacian for globally consistent log Z_m.

    Computes exact GLS leave-one-edge-out blame z-scores t_e^blame via the
    Sherman-Morrison identity and fundamental-cycle holonomy z-scores h_C.
    """
    n_edges = len(edges)
    B = np.zeros((n_edges, n_models), dtype=np.float64)
    deltas = np.array([est.delta for est in estimates], dtype=np.float64)
    variances = np.array([max(est.var, 1e-8) for est in estimates], dtype=np.float64)
    weights = 1.0 / variances

    for e_idx, (i, j) in enumerate(edges):
        B[e_idx, i] = -1.0
        B[e_idx, j] = +1.0

    B_j = jnp.asarray(B, dtype=jnp.float64)
    W_j = jnp.asarray(weights, dtype=jnp.float64)
    d_j = jnp.asarray(deltas, dtype=jnp.float64)
    v_j = jnp.asarray(variances, dtype=jnp.float64)

    # 1. Pure-edge Graph Laplacian L = B^T W_E B and spectral pseudoinverse L^+
    L = (B_j.T * W_j[None, :]) @ B_j
    eigvals, eigvecs = jnp.linalg.eigh(L)
    inv_eigs = jnp.where(eigvals > 1e-10, 1.0 / jnp.maximum(eigvals, 1e-10), 0.0)
    L_pinv = (eigvecs * inv_eigs[None, :]) @ eigvecs.T

    # Pure-edge relative MLE & residuals (uncontaminated by unary anchor noise)
    z_rel = L_pinv @ (B_j.T @ (W_j * d_j))
    r = d_j - B_j @ z_rel
    global_chi2 = float(jnp.sum(W_j * (r**2)))

    # Exact Hat-matrix diagonal H_ee = w_e * (B L^+ B^T)_ee = w_e * R_eff(e)
    BLpB_diag = jnp.sum((B_j @ L_pinv) * B_j, axis=-1)
    H_diag = jnp.clip(W_j * BLpB_diag, 0.0, 1.0)
    blame_z = jnp.where(
        H_diag < 1.0 - 1e-7,
        jnp.abs(r) / jnp.sqrt(v_j * jnp.maximum(1.0 - H_diag, 1e-12)),
        0.0,
    )

    # Fundamental cycle holonomy h_C
    hol_list = []
    for cyc in cycles:
        signed_sum = sum(sgn * deltas[e_idx] for e_idx, sgn in cyc)
        cyc_var = sum(variances[e_idx] for e_idx, _ in cyc)
        hol_list.append(abs(signed_sum) / np.sqrt(max(cyc_var, 1e-12)))
    cycle_hol = jnp.asarray(hol_list, dtype=jnp.float64)

    # 2. Optional unary anchors D_u for absolute log Z (else pin model 0 to 0.0)
    if unary_anchors:
        D_u = np.zeros(n_models, dtype=np.float64)
        z_u = np.zeros(n_models, dtype=np.float64)
        for m_idx, (zm, vm) in unary_anchors.items():
            D_u[m_idx] = 1.0 / max(vm, 1e-8)
            z_u[m_idx] = zm
        A_sys = L + jnp.diag(jnp.asarray(D_u, dtype=jnp.float64))
        cov_z = jnp.linalg.inv(A_sys)
        log_z_hat = cov_z @ (
            jnp.asarray(D_u, dtype=jnp.float64) * jnp.asarray(z_u, dtype=jnp.float64)
            + B_j.T @ (W_j * d_j)
        )
    else:
        log_z_hat = z_rel - z_rel[0]
        cov_z = L_pinv

    return CycleClosureSolution(
        log_z_hat=log_z_hat,
        cov_log_z=cov_z,
        edge_residuals=r,
        edge_blame_z=blame_z,
        cycle_holonomy_z=cycle_hol,
        global_chi2=global_chi2,
        cycle_df=max(0, n_edges - n_models + 1),
    )


# =============================================================================
# 5. Two-Phase Orchestrator: plan_and_refine_fep_graph -> execute_frozen_fep_graph
# =============================================================================


@dataclass(frozen=True)
class FrozenEdgePlan:
    """Immutable Phase 1 plan for a single directed edge."""

    schema: EdgeSchema
    q_priv_j: ConditionalPseudoPrior
    q_priv_i: ConditionalPseudoPrior
    tier: str
    smc_betas: int


@dataclass(frozen=True)
class FrozenFEPGraphPlan:
    """Immutable Phase 1 perturbation graph plan passed to Phase 2 execution."""

    edges: list[tuple[int, int]]
    cycles: list[list[tuple[int, int]]]
    edge_plans: list[FrozenEdgePlan]
    plan_max_holonomy: float
    plan_evals: int = 0
    refine_rounds_used: int = 0


def _run_edge_with_plan(
    models: list[ModelSpec],
    ep: FrozenEdgePlan,
    draws_i: jax.Array,
    draws_j: jax.Array,
    edge_key: jax.Array,
    n_smc_reps: int = 4,
) -> EdgeEstimate:
    m_i, m_j = models[ep.schema.src], models[ep.schema.dst]
    log_P_i, log_P_j = make_lifted_pair(m_i, m_j, ep.schema, ep.q_priv_j, ep.q_priv_i)
    k_li, k_lj, k_smc = jax.random.split(edge_key, 3)
    lifted_i = lift_node_draws(k_li, draws_i, ep.schema, ep.q_priv_j, is_src=True)

    if ep.tier == "tier_a_is":
        return estimate_edge_direct_is(log_P_i, log_P_j, lifted_i)
    if ep.tier == "tier_b_bridge":
        lifted_j = lift_node_draws(k_lj, draws_j, ep.schema, ep.q_priv_i, is_src=False)
        return estimate_edge_meng_wong(log_P_i, log_P_j, lifted_i, lifted_j)

    n_sub = max(1, lifted_i.shape[0] // n_smc_reps)
    init_pools = lifted_i[: n_smc_reps * n_sub].reshape(n_smc_reps, n_sub, -1)
    return estimate_edge_smc_bridge(
        log_P_i, log_P_j, init_pools, k_smc, n_betas=ep.smc_betas
    )


def plan_and_refine_fep_graph(
    models: list[ModelSpec],
    pilot_draws: list[jax.Array],
    plan_key: jax.Array,
    holonomy_thresh: float = 3.0,
    max_refine_rounds: int = 3,
    extra_chords_ratio: float = 0.6,
    spanning_tree_only: bool = False,
) -> FrozenFEPGraphPlan:
    """Phase 1 (uses plan_key ONLY): plan graph, fit pseudo-priors, and refine via holonomy."""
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

    for i, j in edges:
        sch = build_edge_schema(models[i], models[j], i, j)
        q_pj = fit_conditional_pseudo_prior(
            pilot_draws[j], sch.shared_dst_idx, sch.priv_dst_idx
        )
        q_pi = fit_conditional_pseudo_prior(
            pilot_draws[i], sch.shared_src_idx, sch.priv_src_idx
        )
        k_run, ke = jax.random.split(k_run)
        init_tier = "tier_a_is" if sch.d_priv_dst == 0 else "tier_b_bridge"
        ep = FrozenEdgePlan(sch, q_pj, q_pi, tier=init_tier, smc_betas=16)
        est = _run_edge_with_plan(models, ep, pilot_draws[i], pilot_draws[j], ke)
        plan_evals += est.n_evals

        if ep.tier == "tier_a_is" and (est.overlap < 0.25 or est.khat > 0.5):
            ep = replace(ep, tier="tier_b_bridge")
            k_run, ke = jax.random.split(k_run)
            est = _run_edge_with_plan(models, ep, pilot_draws[i], pilot_draws[j], ke)
            plan_evals += est.n_evals
        if est.overlap < 0.05:
            ep = replace(ep, tier="tier_c_smc", smc_betas=16)
            k_run, ke = jax.random.split(k_run)
            est = _run_edge_with_plan(models, ep, pilot_draws[i], pilot_draws[j], ke)
            plan_evals += est.n_evals

        edge_plans.append(ep)
        pilot_ests.append(est)

    sol = solve_cycle_closure_laplacian(len(models), edges, pilot_ests, cycles)
    rounds_used = 0
    for _ in range(max_refine_rounds):
        max_hol = float(jnp.max(sol.cycle_holonomy_z)) if cycles else 0.0
        if max_hol <= holonomy_thresh:
            break
        rounds_used += 1
        e_star = int(jnp.argmax(sol.edge_blame_z))
        ep_old = edge_plans[e_star]
        if ep_old.tier == "tier_a_is":
            ep_new = replace(ep_old, tier="tier_b_bridge")
        elif ep_old.tier == "tier_b_bridge":
            ep_new = replace(ep_old, tier="tier_c_smc", smc_betas=20)
        else:
            ep_new = replace(ep_old, smc_betas=min(ep_old.smc_betas * 2, 128))
        edge_plans[e_star] = ep_new
        i, j = edges[e_star]
        k_run, ke = jax.random.split(k_run)
        est_new = _run_edge_with_plan(models, ep_new, pilot_draws[i], pilot_draws[j], ke)
        plan_evals += est_new.n_evals
        pilot_ests[e_star] = est_new
        sol = solve_cycle_closure_laplacian(len(models), edges, pilot_ests, cycles)

    final_hol = float(jnp.max(sol.cycle_holonomy_z)) if cycles else 0.0
    return FrozenFEPGraphPlan(
        edges=edges,
        cycles=cycles,
        edge_plans=edge_plans,
        plan_max_holonomy=final_hol,
        plan_evals=plan_evals,
        refine_rounds_used=rounds_used,
    )


def execute_frozen_fep_graph(
    models: list[ModelSpec],
    exec_draws: list[jax.Array],
    plan: FrozenFEPGraphPlan,
    exec_key: jax.Array,
    unary_anchors: dict[int, tuple[float, float]] | None = None,
) -> tuple[CycleClosureSolution, list[EdgeEstimate]]:
    """Phase 2 (uses exec_key ONLY): execute the frozen plan once with zero adaptive re-routing."""
    edge_keys = jax.random.split(exec_key, len(plan.edges))
    estimates = [
        _run_edge_with_plan(
            models, ep, exec_draws[ep.schema.src], exec_draws[ep.schema.dst], ek
        )
        for ep, ek in zip(plan.edge_plans, edge_keys)
    ]
    sol = solve_cycle_closure_laplacian(
        len(models), plan.edges, estimates, plan.cycles, unary_anchors=unary_anchors
    )
    return sol, estimates


__all__ = [
    "ModelSpec",
    "EdgeSchema",
    "build_edge_schema",
    "ConditionalPseudoPrior",
    "fit_conditional_pseudo_prior",
    "make_lifted_pair",
    "lift_node_draws",
    "build_2connected_perturbation_graph",
    "EdgeEstimate",
    "estimate_edge_direct_is",
    "estimate_edge_meng_wong",
    "estimate_edge_smc_bridge",
    "CycleClosureSolution",
    "solve_cycle_closure_laplacian",
    "FrozenEdgePlan",
    "FrozenFEPGraphPlan",
    "plan_and_refine_fep_graph",
    "execute_frozen_fep_graph",
]
