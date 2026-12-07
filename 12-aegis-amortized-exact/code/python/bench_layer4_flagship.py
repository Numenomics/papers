#!/usr/bin/env python3
"""Flagship Layer-4 Benchmark Suite for Paper 12:
Cycle-Regularized Pairwise Log-Bayes-Factor Graphs & Hodge Holonomy OOD Auditing.

Runs three decisive, fully reproducible experiments (real runs only):
  1. Multi-Seed Replication (S = 5 independent training seeds) on the K = 5
     time-series model-comparison & OOD benchmark (Conditions A-E), reporting
     mean +/- SD, 95% CIs, and paired statistical tests across seeds.
  2. Broad-Reference Anchored Hodge Graph (dummy vertex M_0) closing the
     ker(C) = im(B) coherent gradient-subspace blind spot (Condition E) across
     coherent shift magnitudes alpha in {1, 2, 3, 5}.
  3. Sparse 2-Edge-Connected Graph (Harlequin #110: Kruskal MST + cycle chords)
     + Weighted Graph Laplacian + Sherman-Morrison LOEO Blame at K = 12 models,
     comparing Dense K_12 (66 edges) vs. Sparse O(K) (~20 edges) across 5 seeds.

Outputs JSON, CSVs, and Typst tables under papers/12-aegis-amortized-exact/results/.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
import jax.scipy.special as jsp
import numpy as np
import optax
from jax import random, value_and_grad
from scipy import stats as sp_stats
from scipy.special import gammaln as sp_gammaln
from scipy.special import logsumexp as sp_logsumexp

# Ensure local aegis_abi package is importable
SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent.parent
RESULTS_DIR = PAPER_DIR / "results"
TABLES_DIR = RESULTS_DIR / "tables"
sys.path.insert(0, str(SCRIPT_DIR))

from aegis_abi.calibrator import exchangeable_order_statistic_threshold
from aegis_abi.diagnostics import (
    roc_auc_and_recall,
    summary_mmd_loo_on_ref,
    summary_mmd_score,
)
from aegis_abi.hodge import (
    AnchoredPairwiseGraphHodge,
    PairwiseGraphHodge,
    build_sparse_2connected_graph,
)


# =============================================================================
# Shared MLP & Feature Helpers
# =============================================================================


def init_mlp(key: jax.Array, dims: List[int]) -> List[Tuple[jax.Array, jax.Array]]:
    params = []
    keys = random.split(key, len(dims) - 1)
    for k, (din, dout) in zip(keys, zip(dims[:-1], dims[1:])):
        w = random.normal(k, (din, dout), dtype=jnp.float32) * math.sqrt(2.0 / din)
        b = jnp.zeros((dout,), dtype=jnp.float32)
        params.append((w, b))
    return params


def count_params(tree: Any) -> int:
    return int(sum(x.size for x in jax.tree_util.tree_leaves(tree)))


def apply_mlp(params: List[Tuple[jax.Array, jax.Array]], x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    w, b = params[-1]
    return h @ w + b


def apply_embed(params: List[Tuple[jax.Array, jax.Array]], x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for w, b in params[:-1]:
        h = jax.nn.silu(h @ w + b)
    return h


def featurize_ts(y: jnp.ndarray) -> jnp.ndarray:
    n_pt = y.shape[-1]
    mu = jnp.mean(y, axis=-1, keepdims=True)
    sd = jnp.std(y, axis=-1, keepdims=True) + 1e-4
    dy = y[:, 1:] - y[:, :-1]
    d2y = dy[:, 1:] - dy[:, :-1]
    ac1 = jnp.sum((y[:, 1:] - mu) * (y[:, :-1] - mu), axis=-1, keepdims=True) / (n_pt * sd * sd)
    stats = jnp.concatenate(
        [
            jnp.arcsinh(mu),
            jnp.log(sd),
            jnp.log(jnp.std(dy, axis=-1, keepdims=True) + 1e-4),
            jnp.log(jnp.std(d2y, axis=-1, keepdims=True) + 1e-4),
            ac1,
            jnp.arcsinh(jnp.max(jnp.abs(y), axis=-1, keepdims=True)),
        ],
        axis=-1,
    )
    return jnp.concatenate([jnp.arcsinh(y / 2.0), stats], axis=-1)


def nig_logz(y_mat: np.ndarray, X: np.ndarray, a0: float = 2.0, b0: float = 0.5, prec0: float = 1.0) -> np.ndarray:
    n, p = X.shape
    V0_inv = prec0 * np.eye(p)
    Vn_inv = V0_inv + X.T @ X
    _, ld0 = np.linalg.slogdet(V0_inv)
    _, ldn = np.linalg.slogdet(Vn_inv)
    Vn = np.linalg.inv(Vn_inv)
    xty = y_mat @ X
    mn = xty @ Vn
    yty = np.sum(y_mat**2, axis=1)
    quad = yty - np.sum(mn * xty, axis=1)
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * np.maximum(quad, 0.0)
    return (
        0.5 * (ld0 - ldn)
        + a0 * np.log(b0)
        - an * np.log(bn)
        + sp_gammaln(an)
        - sp_gammaln(a0)
        - 0.5 * n * np.log(2.0 * np.pi)
    )


def brier_score(probs: np.ndarray, labels: np.ndarray, k: int) -> float:
    oh = np.eye(k)[labels]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def ood_metrics(
    score_a: np.ndarray,
    score_ood: np.ndarray,
    p_ood: np.ndarray,
    thresh: float,
    true_labels_ood: np.ndarray | None = None,
) -> Dict[str, Any]:
    y_bin = np.r_[np.zeros(len(score_a)), np.ones(len(score_ood))]
    sc = np.r_[score_a, score_ood]
    r_auc = roc_auc_and_recall(y_bin, sc, fpr_target=0.05)
    achieved_id_fpr = float(np.mean(score_a > thresh))
    flagged = score_ood > thresh
    high_conf = np.max(p_ood, axis=1) > 0.95
    out_m: Dict[str, Any] = {
        "roc_auc": float(r_auc["roc_auc"]),
        "tpr_at_5fpr": float(r_auc["recall_at_fpr"]),
        "achieved_id_fpr": achieved_id_fpr,
        "flag_rate": float(np.mean(flagged)),
        "raw_high_conf_95": float(np.mean(high_conf)),
        "unflagged_high_conf_95": float(np.mean(high_conf & (~flagged))),
    }
    if true_labels_ood is not None:
        wrong = np.argmax(p_ood, axis=1) != true_labels_ood
        out_m["raw_conf_wrong_95"] = float(np.mean(high_conf & wrong))
        out_m["unflagged_conf_wrong_95"] = float(np.mean(high_conf & wrong & (~flagged)))
    return out_m


def summarize_seeds(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_ttest(a: List[float], b: List[float]) -> Dict[str, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    if sd_d <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else float(np.sign(mean_d) * 1e6)
        p_val = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        res = sp_stats.ttest_rel(arr_a, arr_b)
        t_stat = float(res.statistic)
        p_val = float(res.pvalue)
    return {"mean_diff": mean_d, "sd_diff": sd_d, "t_stat": t_stat, "p_value": p_val}


def sample_broad_reference_m0(rng: np.random.Generator, n_ds: int, x_grid: np.ndarray) -> np.ndarray:
    """Broad predictive reference M_0 covering smooth & non-smooth trajectories (zero OOD leak)."""
    n_pt = len(x_grid)
    out = np.zeros((n_ds, n_pt), dtype=np.float64)
    # 50% broad independent Student-t_3 noise + random offset; 50% broad random-basis GP-like curves
    n_half = n_ds // 2
    scale_a = np.exp(rng.uniform(np.log(0.4), np.log(4.0), size=(n_half, 1)))
    offset_a = rng.normal(0.0, 2.5, size=(n_half, 1))
    out[:n_half] = offset_a + scale_a * rng.standard_t(3.0, size=(n_half, n_pt))

    n_rem = n_ds - n_half
    # Random Fourier features + broad noise
    freqs = rng.uniform(0.5, 5.0 * np.pi, size=(n_rem, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_rem, 3))
    amps = rng.normal(0.0, 1.5, size=(n_rem, 3))
    scale_b = np.exp(rng.uniform(np.log(0.3), np.log(2.5), size=(n_rem, 1)))
    offset_b = rng.normal(0.0, 2.0, size=(n_rem, 1))
    for i in range(n_rem):
        curve = np.sum(
            amps[i, :, None] * np.sin(freqs[i, :, None] * x_grid[None, :] + phases[i, :, None]),
            axis=0,
        )
        out[n_half + i] = offset_b[i, 0] + curve + scale_b[i, 0] * rng.normal(0.0, 1.0, size=n_pt)
    return out


# =============================================================================
# Experiment 1 & 2: Multi-Seed K = 5 Benchmark + Anchored M_0 Condition E
# =============================================================================


def run_k5_multiseed_and_anchor(n_seeds: int = 5, n_steps: int = 2500) -> Dict[str, Any]:
    print(f"\n=== [Exp 1 & 2] K=5 Multi-Seed ({n_seeds} seeds) + Anchored M_0 (Condition E) ===", flush=True)
    t0 = time.perf_counter()
    K_MOD = 5
    N_PT = 40
    x_grid = np.linspace(-1.0, 1.0, N_PT, dtype=np.float64)
    a0, b0 = 2.0, 0.5
    X1 = np.stack([np.ones(N_PT), x_grid], axis=1)
    X2 = np.stack([np.ones(N_PT), x_grid, x_grid**2], axis=1)

    def exact_log_z_all(
        y_mat: np.ndarray, n_gl: int = 256, n_is_m4: int = 32768, seed_m4: int = 999
    ) -> Tuple[np.ndarray, np.ndarray]:
        m = y_mat.shape[0]
        lz = np.zeros((m, K_MOD), dtype=np.float64)
        lz[:, 0] = nig_logz(y_mat, X1, a0, b0)
        lz[:, 1] = nig_logz(y_mat, X2, a0, b0)

        gl_u, gl_w = np.polynomial.legendre.leggauss(n_gl)
        omegas = np.pi + (gl_u + 1.0) * np.pi
        w_gl = 0.5 * gl_w
        rhos = 0.25 + 0.35 * (gl_u + 1.0)

        l3_grid = np.zeros((m, len(omegas)))
        for idx, om in enumerate(omegas):
            X3 = np.stack([np.ones(N_PT), np.sin(om * x_grid), np.cos(om * x_grid)], axis=1)
            l3_grid[:, idx] = nig_logz(y_mat, X3, a0, b0) + np.log(w_gl[idx])
        lz[:, 2] = sp_logsumexp(l3_grid, axis=1)

        rng_m4 = np.random.default_rng(seed_m4)
        nu4, df_q = 2.5, 8.0
        c4 = sp_gammaln(0.5 * (nu4 + 1.0)) - sp_gammaln(0.5 * nu4) - 0.5 * np.log(nu4 * np.pi)
        cq = sp_gammaln(0.5 * (df_q + 1.0)) - sp_gammaln(0.5 * df_q) - 0.5 * np.log(df_q * np.pi)
        m4_mcses = np.zeros(m, dtype=np.float64)
        for i in range(m):
            yi = y_mat[i]
            beta_hat = np.linalg.lstsq(X1, yi, rcond=None)[0]
            res = yi - X1 @ beta_hat
            sig_hat = max(float(np.median(np.abs(res))) * 1.4826, 0.15)
            prop_b = beta_hat[None, :] + rng_m4.standard_t(df_q, size=(n_is_m4, 2)) * (sig_hat * 0.55)
            prop_ls = np.log(sig_hat) + rng_m4.standard_t(df_q, size=(n_is_m4,)) * 0.35
            prop_s = np.exp(prop_ls)
            lq_b = np.sum(
                cq
                - np.log(sig_hat * 0.55)
                - 0.5 * (df_q + 1.0) * np.log1p(((prop_b - beta_hat[None, :]) / (sig_hat * 0.55)) ** 2 / df_q),
                axis=1,
            )
            lq_ls = cq - np.log(0.35) - 0.5 * (df_q + 1.0) * np.log1p(((prop_ls - np.log(sig_hat)) / 0.35) ** 2 / df_q)
            lp_sig2 = a0 * np.log(b0) - sp_gammaln(a0) - 2.0 * a0 * prop_ls - b0 * np.exp(-2.0 * prop_ls) + np.log(2.0)
            lp_b = np.sum(-0.5 * np.log(2.0 * np.pi) - prop_ls[:, None] - 0.5 * (prop_b / prop_s[:, None]) ** 2, axis=1)
            pred = prop_b @ X1.T
            z = (yi[None, :] - pred) / prop_s[:, None]
            ll = np.sum(c4 - prop_ls[:, None] - 0.5 * (nu4 + 1.0) * np.log1p((z * z) / nu4), axis=1)
            lw_m4 = ll + lp_b + lp_sig2 - lq_b - lq_ls
            lw_max = float(np.max(lw_m4))
            w_rel = np.exp(lw_m4 - lw_max)
            z_mean = float(np.mean(w_rel))
            z_se = float(np.std(w_rel, ddof=1) / math.sqrt(n_is_m4))
            lz[i, 3] = lw_max + math.log(z_mean)
            m4_mcses[i] = z_se / max(z_mean, 1e-300)

        l5_grid = np.zeros((m, len(rhos)))
        for idx, rho in enumerate(rhos):
            s_r = math.sqrt(1.0 - rho * rho)
            yw = np.empty_like(y_mat)
            yw[:, 0] = s_r * y_mat[:, 0]
            yw[:, 1:] = y_mat[:, 1:] - rho * y_mat[:, :-1]
            X5 = np.ones((N_PT, 1))
            Xw = np.empty_like(X5)
            Xw[0] = s_r * X5[0]
            Xw[1:] = X5[1:] - rho * X5[:-1]
            l5_grid[:, idx] = nig_logz(yw, Xw, a0, b0) + 0.5 * math.log(1.0 - rho * rho) + np.log(w_gl[idx])
        lz[:, 4] = sp_logsumexp(l5_grid, axis=1)
        return lz, m4_mcses

    def sample_model_data(rng: np.random.Generator, model_id: int, n_ds: int):
        sig2 = 1.0 / rng.gamma(a0, 1.0 / b0, size=n_ds)
        sig = np.sqrt(sig2)
        if model_id == 0:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 2))
            return beta @ X1.T + rng.normal(0.0, sig[:, None], size=(n_ds, N_PT))
        if model_id == 1:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 3))
            return beta @ X2.T + rng.normal(0.0, sig[:, None], size=(n_ds, N_PT))
        if model_id == 2:
            om = rng.uniform(np.pi, 3.0 * np.pi, size=n_ds)
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 3))
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                X3 = np.stack([np.ones(N_PT), np.sin(om[i] * x_grid), np.cos(om[i] * x_grid)], axis=1)
                out[i] = X3 @ beta[i] + rng.normal(0.0, sig[i], size=N_PT)
            return out
        if model_id == 3:
            beta = rng.normal(0.0, sig[:, None], size=(n_ds, 2))
            return beta @ X1.T + sig[:, None] * rng.standard_t(2.5, size=(n_ds, N_PT))
        if model_id == 4:
            rho = rng.uniform(0.25, 0.95, size=n_ds)
            mu = rng.normal(0.0, sig, size=n_ds)
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                e = np.zeros(N_PT)
                e[0] = rng.normal(0.0, sig[i] / math.sqrt(1.0 - rho[i] ** 2))
                for t in range(1, N_PT):
                    e[t] = rho[i] * e[t - 1] + rng.normal(0.0, sig[i])
                out[i] = mu[i] + e
            return out
        if model_id == 5:
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                amp = rng.uniform(1.5, 3.0)
                step = amp * np.where(x_grid > rng.uniform(-0.3, 0.3), 1.0, -1.0)
                chirp = 0.8 * np.sin(10.0 * x_grid**2)
                out[i] = step + chirp + rng.normal(0.0, 0.25, size=N_PT)
            return out
        if model_id == 6:
            base_m = rng.integers(0, K_MOD, size=n_ds)
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                y0 = sample_model_data(rng, int(base_m[i]), 1)[0]
                out[i] = 4.5 * y0 + rng.choice([-6.0, 6.0])
            return out, base_m.astype(np.int32)
        raise ValueError(model_id)

    # Fixed high-sample evaluation sets (200 per condition -> 40/model in Cond A)
    rng_data = np.random.default_rng(5050)
    y_tr = np.vstack([sample_model_data(rng_data, m, 5000) for m in range(K_MOD)]).astype(np.float32)
    l_tr = np.repeat(np.arange(K_MOD), 5000).astype(np.int32)
    perm_tr = rng_data.permutation(y_tr.shape[0])
    y_tr, l_tr = y_tr[perm_tr], l_tr[perm_tr]

    # Broad reference M_0 training draws for anchor edges (5,000 draws, zero OOD leak)
    y_m0_tr = sample_broad_reference_m0(rng_data, 5000, x_grid).astype(np.float32)

    # Stratified disjoint val_ref (200/model = 1,000) and val_cal (300/model = 1,500)
    y_val_ref_l, l_val_ref_l, y_val_cal_l, l_val_cal_l = [], [], [], []
    for m in range(K_MOD):
        ym = sample_model_data(rng_data, m, 500).astype(np.float32)
        y_val_ref_l.append(ym[:200])
        l_val_ref_l.append(np.full(200, m, dtype=np.int32))
        y_val_cal_l.append(ym[200:500])
        l_val_cal_l.append(np.full(300, m, dtype=np.int32))
    y_val_ref = np.vstack(y_val_ref_l)
    y_val_cal = np.vstack(y_val_cal_l)

    # 200 test datasets per condition
    y_cond_a = np.vstack([sample_model_data(rng_data, m, 40) for m in range(K_MOD)]).astype(np.float32)
    l_cond_a = np.repeat(np.arange(K_MOD), 40).astype(np.int32)
    y_cond_b = sample_model_data(rng_data, 5, 200).astype(np.float32)
    y_cond_c_raw, l_cond_c = sample_model_data(rng_data, 6, 200)
    y_cond_c = y_cond_c_raw.astype(np.float32)

    lz_a, m4_mcses = exact_log_z_all(y_cond_a.astype(np.float64), n_gl=256, n_is_m4=32768, seed_m4=999)
    exact_probs_a = np.exp(lz_a - sp_logsumexp(lz_a, axis=1, keepdims=True))
    exact_acc_a = float(np.mean(np.argmax(exact_probs_a, axis=1) == l_cond_a))
    print(f"  [K=5] Reference Oracle ID Acc = {exact_acc_a:.3f} (200 datasets, M4 mean MCSE={np.mean(m4_mcses):.2e})", flush=True)

    F_DIM = N_PT + 6
    f_tr = featurize_ts(jnp.asarray(y_tr))
    f_m0_tr = featurize_ts(jnp.asarray(y_m0_tr))
    f_val_ref = featurize_ts(jnp.asarray(y_val_ref))
    f_val_cal = featurize_ts(jnp.asarray(y_val_cal))
    f_a = featurize_ts(jnp.asarray(y_cond_a))
    f_b = featurize_ts(jnp.asarray(y_cond_b))
    f_c = featurize_ts(jnp.asarray(y_cond_c))
    l_tr_j = jnp.asarray(l_tr)

    # Pre-split training indices by model for anchor training
    tr_idx_by_model = [jnp.asarray(np.where(l_tr == m)[0]) for m in range(K_MOD)]

    hodge = PairwiseGraphHodge(k_models=K_MOD)
    anc_hodge = AnchoredPairwiseGraphHodge(k_models=K_MOD, anchor_weight=1.0)
    edges = hodge.edges
    n_edges = hodge.n_edges
    B_np = hodge.B
    C_j = jnp.asarray(hodge.C, dtype=jnp.float32)
    edges_i = jnp.asarray([i for i, _ in edges])
    edges_j = jnp.asarray([j for _, j in edges])
    r_true_a = lz_a @ B_np.T

    def apply_all_edges(edge_nets, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.stack([apply_mlp(net, x)[..., 0] for net in edge_nets], axis=-1)

    opt_5 = optax.adamw(optax.cosine_decay_schedule(2.5e-3, n_steps, alpha=0.05), weight_decay=1e-4)

    @jax.jit
    def step_soft(p, ost, key):
        idx = random.randint(key, (256,), 0, f_tr.shape[0])
        xb, yb = f_tr[idx], l_tr_j[idx]
        loss, grads = value_and_grad(
            lambda pp: jnp.mean(optax.softmax_cross_entropy_with_integer_labels(apply_mlp(pp, xb), yb))
        )(p)
        upd, ost = opt_5.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    @jax.jit
    def step_evid(p, ost, key):
        idx = random.randint(key, (256,), 0, f_tr.shape[0])
        xb, yb = f_tr[idx], l_tr_j[idx]
        y_oh = jax.nn.one_hot(yb, K_MOD)

        def loss_fn(pp):
            ev = jax.nn.softplus(apply_mlp(pp, xb))
            alpha = ev + 1.0
            S = jnp.sum(alpha, axis=-1, keepdims=True)
            p_hat = alpha / S
            mse = jnp.sum((y_oh - p_hat) ** 2 + p_hat * (1.0 - p_hat) / (S + 1.0), axis=-1)
            alpha_tilde = y_oh + (1.0 - y_oh) * alpha
            S_t = jnp.sum(alpha_tilde, axis=-1)
            kl = (
                jsp.gammaln(S_t)
                - jsp.gammaln(float(K_MOD))
                - jnp.sum(jsp.gammaln(alpha_tilde), axis=-1)
                + jnp.sum((alpha_tilde - 1.0) * (jsp.digamma(alpha_tilde) - jsp.digamma(S_t[:, None])), axis=-1)
            )
            return jnp.mean(mse + 0.05 * kl)

        loss, grads = value_and_grad(loss_fn)(p)
        upd, ost = opt_5.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    def make_pair_step(lam_cyc: float):
        @jax.jit
        def step_pair(p, ost, key):
            idx = random.randint(key, (256,), 0, f_tr.shape[0])
            xb, yb = f_tr[idx], l_tr_j[idx]

            def loss_fn(pp):
                r = apply_all_edges(pp, xb)
                is_i = (yb[:, None] == edges_i[None, :]).astype(jnp.float32)
                is_j = (yb[:, None] == edges_j[None, :]).astype(jnp.float32)
                active = is_i + is_j
                bce = optax.sigmoid_binary_cross_entropy(r, is_i)
                l_bce = jnp.sum(bce * active) / jnp.maximum(jnp.sum(active), 1.0)
                r_curl = r @ C_j.T
                l_cyc = jnp.mean(jnp.sum(r_curl**2, axis=-1))
                return l_bce + lam_cyc * l_cyc

            loss, grads = value_and_grad(loss_fn)(p)
            upd, ost = opt_5.update(grads, ost, p)
            return optax.apply_updates(p, upd), ost, loss

        return step_pair

    step_pair_raw = make_pair_step(0.0)
    step_pair_cyc = make_pair_step(0.025)

    # Anchor edge training: K binary classifiers distinguishing M_k (label 1) vs broad reference M_0 (label 0)
    @jax.jit
    def step_anchor_single(p, ost, key, f_pos):
        k1, k2 = random.split(key)
        i_pos = random.randint(k1, (128,), 0, f_pos.shape[0])
        i_neg = random.randint(k2, (128,), 0, f_m0_tr.shape[0])
        xb = jnp.concatenate([f_pos[i_pos], f_m0_tr[i_neg]], axis=0)
        yb = jnp.concatenate([jnp.ones((128,), dtype=jnp.float32), jnp.zeros((128,), dtype=jnp.float32)], axis=0)

        def loss_fn(pp):
            logits = apply_mlp(pp, xb)[..., 0]
            return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, yb))

        loss, grads = value_and_grad(loss_fn)(p)
        upd, ost = opt_5.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    f_pos_by_model = [f_tr[tr_idx_by_model[m]] for m in range(K_MOD)]

    seed_results: List[Dict[str, Any]] = []
    param_counts: Dict[str, int] = {}

    for s_idx in range(n_seeds):
        ts = time.perf_counter()
        base_seed = 5000 + 100 * s_idx
        p_soft = init_mlp(random.PRNGKey(base_seed + 1), [F_DIM, 144, 112, 64, K_MOD])
        p_evid = init_mlp(random.PRNGKey(base_seed + 2), [F_DIM, 144, 112, 64, K_MOD])
        p_pair_raw = [init_mlp(k, [F_DIM, 44, 20, 1]) for k in random.split(random.PRNGKey(base_seed + 3), n_edges)]
        p_pair_cyc = [init_mlp(k, [F_DIM, 44, 20, 1]) for k in random.split(random.PRNGKey(base_seed + 4), n_edges)]
        p_anc = [init_mlp(k, [F_DIM, 44, 20, 1]) for k in random.split(random.PRNGKey(base_seed + 5), K_MOD)]

        if s_idx == 0:
            param_counts = {
                "softmax": count_params(p_soft),
                "evidential": count_params(p_evid),
                "pairwise_k5": count_params(p_pair_cyc),
                "anchor_5_edges": count_params(p_anc),
                "anchored_total": count_params(p_pair_cyc) + count_params(p_anc),
                "hybrid_total": count_params(p_pair_cyc) + count_params(p_soft),
            }

        st_soft, st_evid = opt_5.init(p_soft), opt_5.init(p_evid)
        st_pr, st_pc = opt_5.init(p_pair_raw), opt_5.init(p_pair_cyc)
        st_anc = [opt_5.init(pa) for pa in p_anc]

        k_loop = random.PRNGKey(base_seed + 50)
        for _ in range(n_steps):
            k_loop, k1, k2, k3, k4, k5 = random.split(k_loop, 6)
            p_soft, st_soft, _ = step_soft(p_soft, st_soft, k1)
            p_evid, st_evid, _ = step_evid(p_evid, st_evid, k2)
            p_pair_raw, st_pr, _ = step_pair_raw(p_pair_raw, st_pr, k3)
            p_pair_cyc, st_pc, _ = step_pair_cyc(p_pair_cyc, st_pc, k4)
            k_a = random.split(k5, K_MOD)
            for m in range(K_MOD):
                p_anc[m], st_anc[m], _ = step_anchor_single(p_anc[m], st_anc[m], k_a[m], f_pos_by_model[m])

        def soft_eval(f_in):
            logits = np.asarray(apply_mlp(p_soft, f_in), dtype=np.float64)
            sh = logits - np.max(logits, axis=1, keepdims=True)
            p = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
            ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)
            return p, ent

        def evid_eval(f_in):
            ev = np.asarray(jax.nn.softplus(apply_mlp(p_evid, f_in)), dtype=np.float64)
            alpha = ev + 1.0
            S = np.sum(alpha, axis=1, keepdims=True)
            return alpha / S, float(K_MOD) / S[:, 0]

        def anc_eval(f_in):
            return np.asarray(apply_all_edges(p_anc, f_in), dtype=np.float64)

        # Calibration on disjoint stratified val_ref / val_cal
        emb_val_ref = np.asarray(apply_embed(p_soft, f_val_ref), dtype=np.float64)
        emb_val_cal = np.asarray(apply_embed(p_soft, f_val_cal), dtype=np.float64)

        _, ent_cal = soft_eval(f_val_cal)
        _, vac_cal = evid_eval(f_val_cal)
        mmd_cal = summary_mmd_score(emb_val_ref, emb_val_cal)

        r_raw_cal = np.asarray(apply_all_edges(p_pair_raw, f_val_cal), dtype=np.float64)
        h_raw_cal = hodge.cycle_holonomy(r_raw_cal)

        r_cyc_ref = np.asarray(apply_all_edges(p_pair_cyc, f_val_ref), dtype=np.float64)
        h_cyc_ref = hodge.cycle_holonomy(r_cyc_ref)
        mmd_ref_loo = summary_mmd_loo_on_ref(emb_val_ref)

        r_cyc_cal = np.asarray(apply_all_edges(p_pair_cyc, f_val_cal), dtype=np.float64)
        h_cyc_cal = hodge.cycle_holonomy(r_cyc_cal)
        h_rel_cal = hodge.relative_holonomy(r_cyc_cal)

        r_anc_cal = anc_eval(f_val_cal)
        h_anc_cal = anc_hodge.project_and_holonomy(r_cyc_cal, r_anc_cal)["h_anc"]

        h_mu, h_sd = float(np.mean(h_cyc_ref)), float(np.std(h_cyc_ref)) + 1e-6
        m_mu, m_sd = float(np.mean(mmd_ref_loo)), float(np.std(mmd_ref_loo)) + 1e-6
        hyb_cal = (h_cyc_cal - h_mu) / h_sd + (mmd_cal - m_mu) / m_sd

        th = {
            "softmax_entropy": exchangeable_order_statistic_threshold(ent_cal, channel_alpha=0.05),
            "evidential_vacuity": exchangeable_order_statistic_threshold(vac_cal, channel_alpha=0.05),
            "summary_mmd": exchangeable_order_statistic_threshold(mmd_cal, channel_alpha=0.05),
            "pairwise_raw": exchangeable_order_statistic_threshold(h_raw_cal, channel_alpha=0.05),
            "hodge_holonomy": exchangeable_order_statistic_threshold(h_cyc_cal, channel_alpha=0.05),
            "hodge_rel_holonomy": exchangeable_order_statistic_threshold(h_rel_cal, channel_alpha=0.05),
            "hodge_hybrid": exchangeable_order_statistic_threshold(hyb_cal, channel_alpha=0.05),
            "anchored_holonomy": exchangeable_order_statistic_threshold(h_anc_cal, channel_alpha=0.05),
        }

        def eval_split(f_in):
            ps, ent = soft_eval(f_in)
            pe, vac = evid_eval(f_in)
            mmd = summary_mmd_score(emb_val_ref, np.asarray(apply_embed(p_soft, f_in), dtype=np.float64))
            r_raw = np.asarray(apply_all_edges(p_pair_raw, f_in), dtype=np.float64)
            s_raw, rg_raw, _ = hodge.hodge_project(r_raw)
            h_raw = hodge.cycle_holonomy(r_raw)
            p_raw = hodge.posteriors_from_s(s_raw)

            r_cyc = np.asarray(apply_all_edges(p_pair_cyc, f_in), dtype=np.float64)
            s_cyc, rg_cyc, _ = hodge.hodge_project(r_cyc)
            h_cyc = hodge.cycle_holonomy(r_cyc)
            h_rel = hodge.relative_holonomy(r_cyc)
            p_cyc = hodge.posteriors_from_s(s_cyc)
            hyb = (h_cyc - h_mu) / h_sd + (mmd - m_mu) / m_sd

            r_anc = anc_eval(f_in)
            anc_out = anc_hodge.project_and_holonomy(r_cyc, r_anc)
            return {
                "p_soft": ps, "ent": ent,
                "p_evid": pe, "vac": vac,
                "mmd": mmd,
                "r_raw": r_raw, "rg_raw": rg_raw, "h_raw": h_raw, "p_raw": p_raw,
                "r_cyc": r_cyc, "rg_cyc": rg_cyc, "h_cyc": h_cyc, "h_rel": h_rel, "p_cyc": p_cyc,
                "hyb": hyb,
                "r_anc": r_anc, "h_anc": anc_out["h_anc"], "p_anc": anc_out["probs_cand"],
            }

        ev_a, ev_b, ev_c = eval_split(f_a), eval_split(f_b), eval_split(f_c)

        mse_raw_id = float(np.mean((ev_a["r_cyc"] - r_true_a) ** 2))
        mse_grad_id = float(np.mean((ev_a["rg_cyc"] - r_true_a) ** 2))

        cond_a = {
            "exact_acc": exact_acc_a,
            "softmax_acc": float(np.mean(np.argmax(ev_a["p_soft"], axis=1) == l_cond_a)),
            "softmax_brier": brier_score(ev_a["p_soft"], l_cond_a, K_MOD),
            "evidential_acc": float(np.mean(np.argmax(ev_a["p_evid"], axis=1) == l_cond_a)),
            "evidential_brier": brier_score(ev_a["p_evid"], l_cond_a, K_MOD),
            "pairwise_raw_acc": float(np.mean(np.argmax(ev_a["p_raw"], axis=1) == l_cond_a)),
            "hodge_acc": float(np.mean(np.argmax(ev_a["p_cyc"], axis=1) == l_cond_a)),
            "hodge_brier": brier_score(ev_a["p_cyc"], l_cond_a, K_MOD),
            "anchored_acc": float(np.mean(np.argmax(ev_a["p_anc"], axis=1) == l_cond_a)),
            "anchored_brier": brier_score(ev_a["p_anc"], l_cond_a, K_MOD),
            "mse_raw": mse_raw_id,
            "mse_grad": mse_grad_id,
            "mse_red_pct": float(100.0 * (mse_raw_id - mse_grad_id) / max(mse_raw_id, 1e-12)),
        }

        def build_ood_dict(ev_ood, labels_ood=None):
            return {
                "softmax_entropy": ood_metrics(ev_a["ent"], ev_ood["ent"], ev_ood["p_soft"], th["softmax_entropy"], labels_ood),
                "evidential_vacuity": ood_metrics(ev_a["vac"], ev_ood["vac"], ev_ood["p_evid"], th["evidential_vacuity"], labels_ood),
                "summary_mmd": ood_metrics(ev_a["mmd"], ev_ood["mmd"], ev_ood["p_soft"], th["summary_mmd"], labels_ood),
                "pairwise_raw": ood_metrics(ev_a["h_raw"], ev_ood["h_raw"], ev_ood["p_raw"], th["pairwise_raw"], labels_ood),
                "hodge_holonomy": ood_metrics(ev_a["h_cyc"], ev_ood["h_cyc"], ev_ood["p_cyc"], th["hodge_holonomy"], labels_ood),
                "hodge_rel_holonomy": ood_metrics(ev_a["h_rel"], ev_ood["h_rel"], ev_ood["p_cyc"], th["hodge_rel_holonomy"], labels_ood),
                "hodge_hybrid": ood_metrics(ev_a["hyb"], ev_ood["hyb"], ev_ood["p_cyc"], th["hodge_hybrid"], labels_ood),
                "anchored_holonomy": ood_metrics(ev_a["h_anc"], ev_ood["h_anc"], ev_ood["p_anc"], th["anchored_holonomy"], labels_ood),
            }

        cond_b = build_ood_dict(ev_b)
        cond_c = build_ood_dict(ev_c, l_cond_c)

        # Condition D: Single-Edge Fault Localization across all 10 edges
        rng_d = np.random.default_rng(base_seed + 77)
        per_ds_loc, batch_loc, acc_corr, acc_rec, fault_aucs = [], [], [], [], []
        for e_idx in range(n_edges):
            r_cor = ev_a["r_cyc"].copy()
            r_cor[:, e_idx] += rng_d.normal(5.0, 1.0, size=r_cor.shape[0]) * rng_d.choice([-1.0, 1.0], size=r_cor.shape[0])
            s_cor, _, _ = hodge.hodge_project(r_cor)
            h_cor = hodge.cycle_holonomy(r_cor)
            p_cor = hodge.posteriors_from_s(s_cor)
            pred_e, scores_e = hodge.localize_single_edge_fault(r_cor)
            per_ds_loc.append(float(np.mean(pred_e == e_idx)))
            batch_loc.append(int(np.argmax(np.mean(scores_e, axis=0)) == e_idx))
            acc_corr.append(float(np.mean(np.argmax(p_cor, axis=1) == l_cond_a)))
            s_rec, _ = hodge.robust_hodge_drop_localized_edge(r_cor)
            p_rec = hodge.posteriors_from_s(s_rec)
            acc_rec.append(float(np.mean(np.argmax(p_rec, axis=1) == l_cond_a)))
            fault_aucs.append(
                float(roc_auc_and_recall(np.r_[np.zeros(len(ev_a["h_cyc"])), np.ones(len(h_cor))], np.r_[ev_a["h_cyc"], h_cor])["roc_auc"])
            )
        cond_d = {
            "fault_auroc": float(np.mean(fault_aucs)),
            "per_ds_loc_acc": float(np.mean(per_ds_loc)),
            "batch_loc_acc": float(np.mean(batch_loc)),
            "acc_corrupted": float(np.mean(acc_corr)),
            "acc_recovered": float(np.mean(acc_rec)),
        }

        # Condition E: Coherent Gradient-Subspace Shift delta_r_E = B [alpha, 0, 0, 0, 0]^T
        cond_e_sweep = {}
        for alpha_val in [1.0, 2.0, 3.0, 5.0]:
            b_vec = np.array([alpha_val, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            delta_grad = (B_np @ b_vec)[None, :]
            r_coh = ev_a["r_cyc"] + delta_grad
            s_coh, _, _ = hodge.hodge_project(r_coh)
            h_coh = hodge.cycle_holonomy(r_coh)
            p_coh = hodge.posteriors_from_s(s_coh)
            max_dh_unanc = float(np.max(np.abs(h_coh - ev_a["h_cyc"])))
            unanc_acc = float(np.mean(np.argmax(p_coh, axis=1) == l_cond_a))
            unanc_ood = ood_metrics(ev_a["h_cyc"], h_coh, p_coh, th["hodge_holonomy"])

            # Anchored graph: candidate edges shifted by delta_grad, anchor edges untouched
            anc_coh_out = anc_hodge.project_and_holonomy(r_coh, ev_a["r_anc"])
            h_anc_coh = anc_coh_out["h_anc"]
            p_anc_coh = anc_coh_out["probs_cand"]
            anc_acc = float(np.mean(np.argmax(p_anc_coh, axis=1) == l_cond_a))
            anc_ood = ood_metrics(ev_a["h_anc"], h_anc_coh, p_anc_coh, th["anchored_holonomy"])
            cond_e_sweep[f"alpha_{int(alpha_val)}"] = {
                "alpha": alpha_val,
                "theoretical_delta_h_anc": anc_hodge.theoretical_coherent_shift_holonomy(b_vec),
                "unanchored_max_dh": max_dh_unanc,
                "unanchored_auroc": unanc_ood["roc_auc"],
                "unanchored_flag_rate": unanc_ood["flag_rate"],
                "unanchored_acc": unanc_acc,
                "anchored_mean_h_id": float(np.mean(ev_a["h_anc"])),
                "anchored_mean_h_shifted": float(np.mean(h_anc_coh)),
                "anchored_auroc": anc_ood["roc_auc"],
                "anchored_flag_rate": anc_ood["flag_rate"],
                "anchored_tpr_5fpr": anc_ood["tpr_at_5fpr"],
                "anchored_acc": anc_acc,
            }

        seed_results.append(
            {
                "seed_idx": s_idx,
                "wall_s": time.perf_counter() - ts,
                "cond_a": cond_a,
                "cond_b": cond_b,
                "cond_c": cond_c,
                "cond_d": cond_d,
                "cond_e": cond_e_sweep,
            }
        )
        print(
            f"  [K=5 Seed {s_idx+1}/{n_seeds}] {time.perf_counter()-ts:.1f}s | "
            f"ID Acc: Soft={cond_a['softmax_acc']:.3f} Hodge={cond_a['hodge_acc']:.3f} Anc={cond_a['anchored_acc']:.3f} | "
            f"M6 AUC: Hol={cond_b['hodge_holonomy']['roc_auc']:.3f} Hyb={cond_b['hodge_hybrid']['roc_auc']:.3f} Anc={cond_b['anchored_holonomy']['roc_auc']:.3f} | "
            f"Shift AUC: Hol={cond_c['hodge_holonomy']['roc_auc']:.3f} Anc={cond_c['anchored_holonomy']['roc_auc']:.3f} | "
            f"CondE(a=5) AncAUC={cond_e_sweep['alpha_5']['anchored_auroc']:.4f} Flag={cond_e_sweep['alpha_5']['anchored_flag_rate']*100:.1f}%",
            flush=True,
        )

    # Aggregate across seeds + paired statistical tests
    methods = [
        "softmax_entropy",
        "evidential_vacuity",
        "summary_mmd",
        "pairwise_raw",
        "hodge_holonomy",
        "hodge_rel_holonomy",
        "hodge_hybrid",
        "anchored_holonomy",
    ]
    agg_cond_a = {
        k: summarize_seeds([sr["cond_a"][k] for sr in seed_results]) for k in seed_results[0]["cond_a"]
    }
    agg_cond_b = {
        m: {
            metric: summarize_seeds([sr["cond_b"][m][metric] for sr in seed_results])
            for metric in seed_results[0]["cond_b"][m]
        }
        for m in methods
    }
    agg_cond_c = {
        m: {
            metric: summarize_seeds([sr["cond_c"][m][metric] for sr in seed_results])
            for metric in seed_results[0]["cond_c"][m]
        }
        for m in methods
    }
    agg_cond_d = {
        k: summarize_seeds([sr["cond_d"][k] for sr in seed_results]) for k in seed_results[0]["cond_d"]
    }
    agg_cond_e = {
        ak: {
            metric: summarize_seeds([sr["cond_e"][ak][metric] for sr in seed_results])
            for metric in seed_results[0]["cond_e"][ak]
        }
        for ak in ["alpha_1", "alpha_2", "alpha_3", "alpha_5"]
    }

    paired_tests = {
        "id_acc_hodge_vs_softmax": paired_ttest(
            [sr["cond_a"]["hodge_acc"] for sr in seed_results],
            [sr["cond_a"]["softmax_acc"] for sr in seed_results],
        ),
        "id_brier_hodge_vs_softmax": paired_ttest(
            [sr["cond_a"]["hodge_brier"] for sr in seed_results],
            [sr["cond_a"]["softmax_brier"] for sr in seed_results],
        ),
        "m6_auc_holonomy_vs_pairwise_raw": paired_ttest(
            [sr["cond_b"]["hodge_holonomy"]["roc_auc"] for sr in seed_results],
            [sr["cond_b"]["pairwise_raw"]["roc_auc"] for sr in seed_results],
        ),
        "m6_auc_hybrid_vs_mmd": paired_ttest(
            [sr["cond_b"]["hodge_hybrid"]["roc_auc"] for sr in seed_results],
            [sr["cond_b"]["summary_mmd"]["roc_auc"] for sr in seed_results],
        ),
        "shift_auc_holonomy_vs_mmd": paired_ttest(
            [sr["cond_c"]["hodge_holonomy"]["roc_auc"] for sr in seed_results],
            [sr["cond_c"]["summary_mmd"]["roc_auc"] for sr in seed_results],
        ),
        "shift_auc_holonomy_vs_pairwise_raw": paired_ttest(
            [sr["cond_c"]["hodge_holonomy"]["roc_auc"] for sr in seed_results],
            [sr["cond_c"]["pairwise_raw"]["roc_auc"] for sr in seed_results],
        ),
        "cond_e_alpha5_anchored_vs_unanchored_auc": paired_ttest(
            [sr["cond_e"]["alpha_5"]["anchored_auroc"] for sr in seed_results],
            [sr["cond_e"]["alpha_5"]["unanchored_auroc"] for sr in seed_results],
        ),
    }

    return {
        "n_seeds": n_seeds,
        "n_test_per_cond": 200,
        "param_counts": param_counts,
        "wall_s": time.perf_counter() - t0,
        "agg_cond_a": agg_cond_a,
        "agg_cond_b": agg_cond_b,
        "agg_cond_c": agg_cond_c,
        "agg_cond_d": agg_cond_d,
        "agg_cond_e": agg_cond_e,
        "paired_tests": paired_tests,
        "per_seed": seed_results,
    }


# =============================================================================
# Experiment 3: K = 12 Sparse 2-Edge-Connected Graph + Weighted Laplacian + LOEO Blame
# =============================================================================


def run_k12_sparse_vs_dense(n_seeds: int = 5, n_steps: int = 2000) -> Dict[str, Any]:
    print(f"\n=== [Exp 3] K=12 Dense K_12 (66 edges) vs Sparse 2-Edge-Connected O(K) ({n_seeds} seeds) ===", flush=True)
    t0 = time.perf_counter()
    K_MOD = 12
    N_PT = 40
    x_grid = np.linspace(-1.0, 1.0, N_PT, dtype=np.float64)
    a0, b0 = 2.0, 0.5
    rho_ar = 0.75
    s_ar = math.sqrt(1.0 - rho_ar**2)

    # 12 distinct time-series regression models with exact closed-form conjugate NIG log Z
    designs: List[np.ndarray] = [
        np.ones((N_PT, 1)),                                                          # M1: Constant
        np.stack([np.ones(N_PT), x_grid], axis=1),                                   # M2: Linear
        np.stack([np.ones(N_PT), x_grid, x_grid**2], axis=1),                        # M3: Quadratic
        np.stack([np.ones(N_PT), x_grid, x_grid**2, x_grid**3], axis=1),             # M4: Cubic
        np.stack([np.ones(N_PT), np.sin(np.pi * x_grid), np.cos(np.pi * x_grid)], axis=1),           # M5: Low-freq Sine
        np.stack([np.ones(N_PT), np.sin(2.5 * np.pi * x_grid), np.cos(2.5 * np.pi * x_grid)], axis=1), # M6: Mid-freq Sine
        np.stack([np.ones(N_PT), np.sin(4.5 * np.pi * x_grid), np.cos(4.5 * np.pi * x_grid)], axis=1), # M7: High-freq Sine
        np.stack([np.ones(N_PT), (x_grid > 0.0).astype(np.float64)], axis=1),        # M8: Step at 0
        np.stack([np.ones(N_PT), x_grid, np.maximum(0.0, x_grid)], axis=1),          # M9: Hinge
        np.stack([np.ones(N_PT), np.exp(1.5 * x_grid)], axis=1),                     # M10: Exp Trend
        np.ones((N_PT, 1)),                                                          # M11: AR(1) rho=0.75 (whitened)
        np.stack([np.ones(N_PT), np.exp(-1.5 * np.abs(x_grid)) * np.cos(3.0 * np.pi * x_grid)], axis=1), # M12: Damped Cosine
    ]

    Xw_ar = np.empty((N_PT, 1), dtype=np.float64)
    Xw_ar[0, 0] = s_ar
    Xw_ar[1:, 0] = 1.0 - rho_ar

    def exact_log_z_k12(y_mat: np.ndarray) -> np.ndarray:
        m = y_mat.shape[0]
        lz = np.zeros((m, K_MOD), dtype=np.float64)
        for k_idx in range(K_MOD):
            if k_idx == 10:
                yw = np.empty_like(y_mat)
                yw[:, 0] = s_ar * y_mat[:, 0]
                yw[:, 1:] = y_mat[:, 1:] - rho_ar * y_mat[:, :-1]
                lz[:, k_idx] = nig_logz(yw, Xw_ar, a0, b0) + 0.5 * math.log(1.0 - rho_ar**2)
            else:
                lz[:, k_idx] = nig_logz(y_mat, designs[k_idx], a0, b0)
        return lz

    def sample_k12_model(rng: np.random.Generator, model_id: int, n_ds: int) -> np.ndarray:
        sig2 = 1.0 / rng.gamma(a0, 1.0 / b0, size=n_ds)
        sig = np.sqrt(sig2)
        if model_id == 10:
            mu = rng.normal(0.0, sig, size=n_ds)
            out = np.zeros((n_ds, N_PT))
            for i in range(n_ds):
                e = np.zeros(N_PT)
                e[0] = rng.normal(0.0, sig[i] / s_ar)
                for t in range(1, N_PT):
                    e[t] = rho_ar * e[t - 1] + rng.normal(0.0, sig[i])
                out[i] = mu[i] + e
            return out
        X = designs[model_id]
        p = X.shape[1]
        beta = rng.normal(0.0, sig[:, None], size=(n_ds, p))
        return beta @ X.T + rng.normal(0.0, sig[:, None], size=(n_ds, N_PT))

    def sample_k12_ood_m13(rng: np.random.Generator, n_ds: int) -> np.ndarray:
        out = np.zeros((n_ds, N_PT))
        for i in range(n_ds):
            amp = rng.uniform(1.8, 3.2)
            saw = amp * ((2.5 * x_grid) % 1.0 - 0.5)
            chirp = 1.2 * np.sin(14.0 * x_grid**2)
            out[i] = saw + chirp + rng.normal(0.0, 0.25, size=N_PT)
        return out

    rng_d = np.random.default_rng(1200)
    n_tr_per = 2500  # 30,000 total training draws
    y_tr = np.vstack([sample_k12_model(rng_d, m, n_tr_per) for m in range(K_MOD)]).astype(np.float32)
    l_tr = np.repeat(np.arange(K_MOD), n_tr_per).astype(np.int32)
    perm = rng_d.permutation(y_tr.shape[0])
    y_tr, l_tr = y_tr[perm], l_tr[perm]

    y_val_ref_l, y_val_cal_l = [], []
    for m in range(K_MOD):
        ym = sample_k12_model(rng_d, m, 350).astype(np.float32)
        y_val_ref_l.append(ym[:150])
        y_val_cal_l.append(ym[150:350])
    y_val_ref = np.vstack(y_val_ref_l)
    y_val_cal = np.vstack(y_val_cal_l)

    y_a = np.vstack([sample_k12_model(rng_d, m, 20) for m in range(K_MOD)]).astype(np.float32)  # 240 ID test
    l_a = np.repeat(np.arange(K_MOD), 20).astype(np.int32)
    y_b = sample_k12_ood_m13(rng_d, 240).astype(np.float32)
    base_c = rng_d.integers(0, K_MOD, size=240)
    y_c = np.vstack([4.5 * sample_k12_model(rng_d, int(bm), 1) + rng_d.choice([-6.0, 6.0]) for bm in base_c]).astype(np.float32)

    lz_a = exact_log_z_k12(y_a.astype(np.float64))
    exact_probs_a = np.exp(lz_a - sp_logsumexp(lz_a, axis=1, keepdims=True))
    exact_acc_a = float(np.mean(np.argmax(exact_probs_a, axis=1) == l_a))

    F_DIM = N_PT + 6
    f_tr = featurize_ts(jnp.asarray(y_tr))
    f_val_ref = featurize_ts(jnp.asarray(y_val_ref))
    f_val_cal = featurize_ts(jnp.asarray(y_val_cal))
    f_a = featurize_ts(jnp.asarray(y_a))
    f_b = featurize_ts(jnp.asarray(y_b))
    f_c = featurize_ts(jnp.asarray(y_c))
    l_tr_j = jnp.asarray(l_tr)

    # Build sparse 2-edge-connected graph from pairwise Bhattacharyya distance in feature space (val_ref)
    f_ref_np = np.asarray(f_val_ref, dtype=np.float64)
    means_k, covs_k = [], []
    for m in range(K_MOD):
        fm = f_ref_np[m * 150 : (m + 1) * 150]
        means_k.append(np.mean(fm, axis=0))
        covs_k.append(np.cov(fm.T) + 1e-2 * np.eye(F_DIM))

    cost_mat = np.zeros((K_MOD, K_MOD), dtype=np.float64)
    for i in range(K_MOD):
        for j in range(i + 1, K_MOD):
            dm = means_k[i] - means_k[j]
            s_avg = 0.5 * (covs_k[i] + covs_k[j])
            _, ld_avg = np.linalg.slogdet(s_avg)
            _, ld_i = np.linalg.slogdet(covs_k[i])
            _, ld_j = np.linalg.slogdet(covs_k[j])
            db = 0.125 * float(dm @ np.linalg.solve(s_avg, dm)) + 0.5 * (ld_avg - 0.5 * (ld_i + ld_j))
            cost_mat[i, j] = cost_mat[j, i] = max(db, 0.0)

    sparse_edges, tree_idx, cycles = build_sparse_2connected_graph(
        cost_mat, extra_chords_ratio=0.65, ensure_identifiable=True
    )
    g_sparse = PairwiseGraphHodge(k_models=K_MOD, edges=sparse_edges, allow_bridges=False)
    g_dense = PairwiseGraphHodge(k_models=K_MOD, edges=None, allow_bridges=False)
    assert g_sparse.is_two_edge_connected and g_sparse.is_single_edge_identifiable
    print(
        f"  [K=12] Oracle ID Acc={exact_acc_a:.3f} | Dense edges={g_dense.n_edges} vs Sparse edges={g_sparse.n_edges} "
        f"(identifiable={g_sparse.is_single_edge_identifiable}, {len(cycles)} fundamental cycles)",
        flush=True,
    )

    # Vectorized edge-network parameterization via vmap over stacked edge weights (fast on CPU!)
    def init_batched_edges(key: jax.Array, n_e: int, h1: int = 44, h2: int = 20):
        k1, k2, k3 = random.split(key, 3)
        w1 = random.normal(k1, (n_e, F_DIM, h1), dtype=jnp.float32) * math.sqrt(2.0 / F_DIM)
        b1 = jnp.zeros((n_e, h1), dtype=jnp.float32)
        w2 = random.normal(k2, (n_e, h1, h2), dtype=jnp.float32) * math.sqrt(2.0 / h1)
        b2 = jnp.zeros((n_e, h2), dtype=jnp.float32)
        w3 = random.normal(k3, (n_e, h2, 1), dtype=jnp.float32) * math.sqrt(2.0 / h2)
        b3 = jnp.zeros((n_e, 1), dtype=jnp.float32)
        return (w1, b1, w2, b2, w3, b3)

    def apply_batched_edges(params, x: jnp.ndarray) -> jnp.ndarray:
        w1, b1, w2, b2, w3, b3 = params
        h = jax.nn.silu(jnp.einsum("bd,edh->beh", x, w1) + b1[None, :, :])
        h = jax.nn.silu(jnp.einsum("beh,ehk->bek", h, w2) + b2[None, :, :])
        out = jnp.einsum("bek,eko->beo", h, w3) + b3[None, :, :]
        return out[..., 0]

    opt_12 = optax.adamw(optax.cosine_decay_schedule(2.5e-3, n_steps, alpha=0.05), weight_decay=1e-4)

    def make_graph_step(graph: PairwiseGraphHodge, lam_cyc: float):
        ei = jnp.asarray([i for i, _ in graph.edges])
        ej = jnp.asarray([j for _, j in graph.edges])
        C_g = jnp.asarray(graph.C, dtype=jnp.float32)

        @jax.jit
        def step_fn(p, ost, key):
            idx = random.randint(key, (256,), 0, f_tr.shape[0])
            xb, yb = f_tr[idx], l_tr_j[idx]

            def loss_fn(pp):
                r = apply_batched_edges(pp, xb)
                is_i = (yb[:, None] == ei[None, :]).astype(jnp.float32)
                is_j = (yb[:, None] == ej[None, :]).astype(jnp.float32)
                active = is_i + is_j
                bce = optax.sigmoid_binary_cross_entropy(r, is_i)
                l_bce = jnp.sum(bce * active) / jnp.maximum(jnp.sum(active), 1.0)
                r_curl = r @ C_g.T
                l_cyc = jnp.mean(jnp.sum(r_curl**2, axis=-1))
                return l_bce + lam_cyc * l_cyc

            loss, grads = value_and_grad(loss_fn)(p)
            upd, ost = opt_12.update(grads, ost, p)
            return optax.apply_updates(p, upd), ost, loss

        return step_fn

    @jax.jit
    def step_soft_12(p, ost, key):
        idx = random.randint(key, (256,), 0, f_tr.shape[0])
        xb, yb = f_tr[idx], l_tr_j[idx]
        loss, grads = value_and_grad(
            lambda pp: jnp.mean(optax.softmax_cross_entropy_with_integer_labels(apply_mlp(pp, xb), yb))
        )(p)
        upd, ost = opt_12.update(grads, ost, p)
        return optax.apply_updates(p, upd), ost, loss

    step_sparse = make_graph_step(g_sparse, lam_cyc=0.025)
    step_dense = make_graph_step(g_dense, lam_cyc=0.025)

    # Warm-up JIT compilation before timing seeds
    _p_sp_w = init_batched_edges(random.PRNGKey(1), g_sparse.n_edges)
    _p_dn_w = init_batched_edges(random.PRNGKey(2), g_dense.n_edges)
    _p_sf_w = init_mlp(random.PRNGKey(3), [F_DIM, 160, 128, 64, K_MOD])
    _, _, _l1 = step_sparse(_p_sp_w, opt_12.init(_p_sp_w), random.PRNGKey(11))
    _, _, _l2 = step_dense(_p_dn_w, opt_12.init(_p_dn_w), random.PRNGKey(12))
    _, _, _l3 = step_soft_12(_p_sf_w, opt_12.init(_p_sf_w), random.PRNGKey(13))
    jax.block_until_ready((_l1, _l2, _l3))

    seed_runs = []
    for s_idx in range(n_seeds):
        bseed = 12000 + 100 * s_idx
        p_soft = init_mlp(random.PRNGKey(bseed + 1), [F_DIM, 160, 128, 64, K_MOD])
        p_sp = init_batched_edges(random.PRNGKey(bseed + 2), g_sparse.n_edges)
        p_dn = init_batched_edges(random.PRNGKey(bseed + 3), g_dense.n_edges)

        st_soft, st_sp, st_dn = opt_12.init(p_soft), opt_12.init(p_sp), opt_12.init(p_dn)

        # Time each system separately for clean wall-time scaling comparison
        t_sf0 = time.perf_counter()
        k_s = random.PRNGKey(bseed + 10)
        for _ in range(n_steps):
            k_s, kk = random.split(k_s)
            p_soft, st_soft, l_sf = step_soft_12(p_soft, st_soft, kk)
        jax.block_until_ready(l_sf)
        wall_soft = time.perf_counter() - t_sf0

        t_sp0 = time.perf_counter()
        k_s = random.PRNGKey(bseed + 20)
        for _ in range(n_steps):
            k_s, kk = random.split(k_s)
            p_sp, st_sp, l_sp = step_sparse(p_sp, st_sp, kk)
        jax.block_until_ready(l_sp)
        wall_sparse = time.perf_counter() - t_sp0

        t_dn0 = time.perf_counter()
        k_s = random.PRNGKey(bseed + 30)
        for _ in range(n_steps):
            k_s, kk = random.split(k_s)
            p_dn, st_dn, l_dn = step_dense(p_dn, st_dn, kk)
        jax.block_until_ready(l_dn)
        wall_dense = time.perf_counter() - t_dn0

        # Evaluate Softmax
        def eval_soft_12(f_in):
            logits = np.asarray(apply_mlp(p_soft, f_in), dtype=np.float64)
            sh = logits - np.max(logits, axis=1, keepdims=True)
            p = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
            ent = -np.sum(p * np.log(np.maximum(p, 1e-12)), axis=1)
            return p, ent

        _, ent_cal = eval_soft_12(f_val_cal)
        th_ent = exchangeable_order_statistic_threshold(ent_cal, channel_alpha=0.05)
        ps_a, ent_a = eval_soft_12(f_a)
        ps_b, ent_b = eval_soft_12(f_b)
        ps_c, ent_c = eval_soft_12(f_c)

        # Helper to evaluate a graph (Sparse or Dense) with both unweighted and weighted LOEO blame
        def eval_graph(graph: PairwiseGraphHodge, params, rng_fault: np.random.Generator) -> Dict[str, Any]:
            r_cal = np.asarray(apply_batched_edges(params, f_val_cal), dtype=np.float64)
            # Zero-ground-truth edge variance estimate from validation cycle residuals:
            # Var((C r)_e) approx C_ee * var_e -> var_hat_e = Var((C r)_e) / C_ee
            r_curl_cal = r_cal @ graph.C.T
            c_diag = np.maximum(np.diag(graph.C), 1e-6)
            var_hat = np.maximum(np.var(r_curl_cal, axis=0) / c_diag, 1e-3)

            h_cal = graph.cycle_holonomy(r_cal)
            q_cal = graph.sherman_morrison_loeo_blame(r_cal, var_hat=var_hat)["q_cycle"]
            th_h = exchangeable_order_statistic_threshold(h_cal, channel_alpha=0.05)
            th_q = exchangeable_order_statistic_threshold(q_cal, channel_alpha=0.05)

            r_a = np.asarray(apply_batched_edges(params, f_a), dtype=np.float64)
            r_b = np.asarray(apply_batched_edges(params, f_b), dtype=np.float64)
            r_c = np.asarray(apply_batched_edges(params, f_c), dtype=np.float64)

            s_a_unw, rg_a_unw, _ = graph.hodge_project(r_a)
            p_a_unw = graph.posteriors_from_s(s_a_unw)
            sm_a = graph.sherman_morrison_loeo_blame(r_a, var_hat=var_hat)
            p_a_w = graph.posteriors_from_s(sm_a["s_hat"])

            r_true_g = lz_a @ graph.B.T
            mse_raw = float(np.mean((r_a - r_true_g) ** 2))
            mse_unw = float(np.mean((rg_a_unw - r_true_g) ** 2))
            mse_w = float(np.mean((sm_a["r_grad"] - r_true_g) ** 2))

            h_a, h_b, h_c = graph.cycle_holonomy(r_a), graph.cycle_holonomy(r_b), graph.cycle_holonomy(r_c)
            p_b = graph.posteriors_from_s(graph.hodge_project(r_b)[0])
            p_c = graph.posteriors_from_s(graph.hodge_project(r_c)[0])
            q_b = graph.sherman_morrison_loeo_blame(r_b, var_hat=var_hat)["q_cycle"]
            q_c = graph.sherman_morrison_loeo_blame(r_c, var_hat=var_hat)["q_cycle"]

            ood_b_h = ood_metrics(h_a, h_b, p_b, th_h)
            ood_c_h = ood_metrics(h_a, h_c, p_c, th_h, base_c)
            ood_b_q = ood_metrics(sm_a["q_cycle"], q_b, p_b, th_q)
            ood_c_q = ood_metrics(sm_a["q_cycle"], q_c, p_c, th_q, base_c)

            # Single-edge fault localization across EVERY edge using Sherman-Morrison LOEO blame
            loc_unw, loc_w, batch_unw, batch_w = [], [], [], []
            acc_corr_l, acc_rec_unw_l, acc_rec_w_l, fault_auc_l = [], [], [], []
            for e_idx in range(graph.n_edges):
                r_cor = r_a.copy()
                r_cor[:, e_idx] += rng_fault.normal(5.0, 1.0, size=r_cor.shape[0]) * rng_fault.choice(
                    [-1.0, 1.0], size=r_cor.shape[0]
                )
                # Unweighted matched filter
                pred_u, sc_u = graph.localize_single_edge_fault(r_cor)
                loc_unw.append(float(np.mean(pred_u == e_idx)))
                batch_unw.append(int(np.argmax(np.mean(sc_u, axis=0)) == e_idx))

                # Weighted Sherman-Morrison LOEO blame
                sm_cor = graph.sherman_morrison_loeo_blame(r_cor, var_hat=var_hat)
                loc_w.append(float(np.mean(sm_cor["pred_edge"] == e_idx)))
                batch_w.append(int(np.argmax(np.mean(sm_cor["blame_scores"], axis=0)) == e_idx))

                # Accuracy before & after dropping localized edge
                p_cor = graph.posteriors_from_s(sm_cor["s_hat"])
                acc_corr_l.append(float(np.mean(np.argmax(p_cor, axis=1) == l_a)))
                s_rec_u, _ = graph.robust_hodge_drop_localized_edge(r_cor)
                acc_rec_unw_l.append(float(np.mean(np.argmax(graph.posteriors_from_s(s_rec_u), axis=1) == l_a)))
                s_rec_w, _, _ = graph.robust_weighted_drop_localized_edge(r_cor, var_hat=var_hat)
                acc_rec_w_l.append(float(np.mean(np.argmax(graph.posteriors_from_s(s_rec_w), axis=1) == l_a)))

                fault_auc_l.append(
                    float(
                        roc_auc_and_recall(
                            np.r_[np.zeros(len(sm_a["q_cycle"])), np.ones(len(sm_cor["q_cycle"]))],
                            np.r_[sm_a["q_cycle"], sm_cor["q_cycle"]],
                        )["roc_auc"]
                    )
                )

            return {
                "id_acc_unw": float(np.mean(np.argmax(p_a_unw, axis=1) == l_a)),
                "id_brier_unw": brier_score(p_a_unw, l_a, K_MOD),
                "id_acc_w": float(np.mean(np.argmax(p_a_w, axis=1) == l_a)),
                "id_brier_w": brier_score(p_a_w, l_a, K_MOD),
                "mse_raw": mse_raw,
                "mse_unw": mse_unw,
                "mse_w": mse_w,
                "ood_b_hol_auc": ood_b_h["roc_auc"],
                "ood_b_hol_flag": ood_b_h["flag_rate"],
                "ood_b_q_auc": ood_b_q["roc_auc"],
                "ood_c_hol_auc": ood_c_h["roc_auc"],
                "ood_c_hol_flag": ood_c_h["flag_rate"],
                "ood_c_q_auc": ood_c_q["roc_auc"],
                "fault_q_auroc": float(np.mean(fault_auc_l)),
                "fault_loc_unw": float(np.mean(loc_unw)),
                "fault_loc_sm_w": float(np.mean(loc_w)),
                "fault_batch_unw": float(np.mean(batch_unw)),
                "fault_batch_sm_w": float(np.mean(batch_w)),
                "fault_acc_corrupted": float(np.mean(acc_corr_l)),
                "fault_acc_rec_unw": float(np.mean(acc_rec_unw_l)),
                "fault_acc_rec_sm_w": float(np.mean(acc_rec_w_l)),
            }

        res_sp = eval_graph(g_sparse, p_sp, np.random.default_rng(bseed + 91))
        res_dn = eval_graph(g_dense, p_dn, np.random.default_rng(bseed + 92))
        res_sf = {
            "id_acc": float(np.mean(np.argmax(ps_a, axis=1) == l_a)),
            "id_brier": brier_score(ps_a, l_a, K_MOD),
            "ood_b_auc": ood_metrics(ent_a, ent_b, ps_b, th_ent)["roc_auc"],
            "ood_c_auc": ood_metrics(ent_a, ent_c, ps_c, th_ent, base_c)["roc_auc"],
        }

        seed_runs.append(
            {
                "seed_idx": s_idx,
                "wall_soft_s": wall_soft,
                "wall_sparse_s": wall_sparse,
                "wall_dense_s": wall_dense,
                "speedup_sparse_vs_dense": wall_dense / max(wall_sparse, 1e-6),
                "softmax": res_sf,
                "sparse": res_sp,
                "dense": res_dn,
            }
        )
        print(
            f"  [K=12 Seed {s_idx+1}/{n_seeds}] Wall: Sparse={wall_sparse:.2f}s vs Dense={wall_dense:.2f}s ({wall_dense/wall_sparse:.2f}x) | "
            f"ID Acc: Soft={res_sf['id_acc']:.3f} Sparse={res_sp['id_acc_w']:.3f} Dense={res_dn['id_acc_w']:.3f} | "
            f"OOD M13 AUC: Sparse={res_sp['ood_b_hol_auc']:.3f} Dense={res_dn['ood_b_hol_auc']:.3f} | "
            f"Fault Loc (SM-W): Sparse={res_sp['fault_loc_sm_w']*100:.1f}% (batch {res_sp['fault_batch_sm_w']*100:.0f}%) Dense={res_dn['fault_loc_sm_w']*100:.1f}%",
            flush=True,
        )

    agg_sparse = {k: summarize_seeds([sr["sparse"][k] for sr in seed_runs]) for k in seed_runs[0]["sparse"]}
    agg_dense = {k: summarize_seeds([sr["dense"][k] for sr in seed_runs]) for k in seed_runs[0]["dense"]}
    agg_soft = {k: summarize_seeds([sr["softmax"][k] for sr in seed_runs]) for k in seed_runs[0]["softmax"]}

    return {
        "k_models": K_MOD,
        "n_seeds": n_seeds,
        "exact_oracle_acc": exact_acc_a,
        "sparse_edges": g_sparse.n_edges,
        "dense_edges": g_dense.n_edges,
        "sparse_cycles": len(cycles),
        "sparse_identifiable": g_sparse.is_single_edge_identifiable,
        "sparse_params": count_params(_p_sp_w),
        "dense_params": count_params(_p_dn_w),
        "softmax_params": count_params(_p_sf_w),
        "wall_sparse_s": summarize_seeds([sr["wall_sparse_s"] for sr in seed_runs]),
        "wall_dense_s": summarize_seeds([sr["wall_dense_s"] for sr in seed_runs]),
        "wall_soft_s": summarize_seeds([sr["wall_soft_s"] for sr in seed_runs]),
        "speedup_sparse_vs_dense": summarize_seeds([sr["speedup_sparse_vs_dense"] for sr in seed_runs]),
        "agg_softmax": agg_soft,
        "agg_sparse": agg_sparse,
        "agg_dense": agg_dense,
        "paired_tests": {
            "id_acc_sparse_vs_dense": paired_ttest(
                [sr["sparse"]["id_acc_w"] for sr in seed_runs],
                [sr["dense"]["id_acc_w"] for sr in seed_runs],
            ),
            "ood_b_sparse_vs_dense": paired_ttest(
                [sr["sparse"]["ood_b_hol_auc"] for sr in seed_runs],
                [sr["dense"]["ood_b_hol_auc"] for sr in seed_runs],
            ),
            "fault_loc_sm_w_vs_unw_sparse": paired_ttest(
                [sr["sparse"]["fault_loc_sm_w"] for sr in seed_runs],
                [sr["sparse"]["fault_loc_unw"] for sr in seed_runs],
            ),
        },
        "wall_total_s": time.perf_counter() - t0,
        "per_seed": seed_runs,
    }


# =============================================================================
# Table & CSV Exporters
# =============================================================================


def fmt_ms(d: Dict[str, float], scale: float = 1.0, digits: int = 3, pct: bool = False) -> str:
    suf = "%" if pct else ""
    return f"{d['mean']*scale:.{digits}f} ± {d['sd']*scale:.{digits}f}{suf}"


def write_outputs(exp_k5: Dict[str, Any], exp_k12: Dict[str, Any]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "k5_multiseed_and_anchor": exp_k5,
        "k12_sparse_vs_dense": exp_k12,
    }
    json_path = RESULTS_DIR / "layer4_flagship_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Saved] {json_path}", flush=True)

    # 1. Typst table: K=5 Multi-Seed OOD Benchmark (5 seeds, mean +/- SD)
    labels_k5 = [
        ("softmax_entropy", "Softmax (Entropy)"),
        ("evidential_vacuity", "Evidential Dirichlet (Vacuity)"),
        ("summary_mmd", "Summary-MMD (Emb.)"),
        ("pairwise_raw", "Pairwise Raw (No Cycle Reg.)"),
        ("hodge_holonomy", "Cycle-Reg. Holonomy H(y)"),
        ("hodge_rel_holonomy", "Rel. Holonomy H_rel(y)"),
        ("hodge_hybrid", "Hybrid (H + MMD, ~60k)"),
        ("anchored_holonomy", "Anchored Holonomy H_anc (M_0)"),
    ]
    lines_t1 = [
        "// Auto-generated by bench_layer4_flagship.py",
        "#table(",
        "  columns: 8,",
        "  align: (left, right, right, right, right, right, right, right),",
        "  stroke: none,",
        "  inset: (x: 2.6pt, y: 2.8pt),",
        "  table.hline(stroke: 1.0pt),",
        "  table.header([*Method*], [*ID FPR*], [*M6 AUC*], [*M6 Flag*], [*M6 Unfl >95%*], [*Shift AUC*], [*Shift Flag*], [*Shift Unfl >95%*]),",
        "  table.hline(stroke: 0.6pt),",
    ]
    for key, name in labels_k5:
        b = exp_k5["agg_cond_b"][key]
        c = exp_k5["agg_cond_c"][key]
        lines_t1.append(
            f"  [{name}], [{fmt_ms(b['achieved_id_fpr'], 100, 1, True)}], "
            f"[{fmt_ms(b['roc_auc'], 1, 3)}], [{fmt_ms(b['flag_rate'], 100, 1, True)}], "
            f"[{fmt_ms(b['unflagged_high_conf_95'], 100, 1, True)}], "
            f"[{fmt_ms(c['roc_auc'], 1, 3)}], [{fmt_ms(c['flag_rate'], 100, 1, True)}], "
            f"[{fmt_ms(c['unflagged_high_conf_95'], 100, 1, True)}],"
        )
    lines_t1.append("  table.hline(stroke: 1.0pt),")
    lines_t1.append(")")
    (TABLES_DIR / "tab_l4_k5_multiseed.typ").write_text("\n".join(lines_t1) + "\n", encoding="utf-8")

    # 2. Typst table: Condition E Coherent Gradient-Subspace Shift Sweep (Anchored vs Unanchored)
    lines_t2 = [
        "// Auto-generated by bench_layer4_flagship.py",
        "#table(",
        "  columns: 7,",
        "  align: (right, right, right, right, right, right, right),",
        "  stroke: none,",
        "  inset: (x: 3.0pt, y: 2.8pt),",
        "  table.hline(stroke: 1.0pt),",
        "  table.header([*Shift $alpha$*], [*Theory $Delta H_" + '"anc"' + "$*], [*Unanc. max $|Delta H|$*], [*Unanc. AUC*], [*Anc. AUC*], [*Anc. Flag*], [*Unanc. -> Anc. Acc*]),",
        "  table.hline(stroke: 0.6pt),",
    ]
    for ak in ["alpha_1", "alpha_2", "alpha_3", "alpha_5"]:
        ce = exp_k5["agg_cond_e"][ak]
        lines_t2.append(
            f"  [`{ce['alpha']['mean']:.0f}`], [`{ce['theoretical_delta_h_anc']['mean']:.3f}`], "
            f"[`{ce['unanchored_max_dh']['mean']:.2e}`], [{fmt_ms(ce['unanchored_auroc'], 1, 3)}], "
            f"[{fmt_ms(ce['anchored_auroc'], 1, 3)}], [{fmt_ms(ce['anchored_flag_rate'], 100, 1, True)}], "
            f"[{ce['unanchored_acc']['mean']*100:.1f}% -> {ce['anchored_acc']['mean']*100:.1f}%],"
        )
    lines_t2.append("  table.hline(stroke: 1.0pt),")
    lines_t2.append(")")
    (TABLES_DIR / "tab_l4_cond_e_anchored.typ").write_text("\n".join(lines_t2) + "\n", encoding="utf-8")

    # 3. Typst table: K=12 Sparse 2-Edge-Connected vs Dense K_12
    sp = exp_k12["agg_sparse"]
    dn = exp_k12["agg_dense"]
    sf = exp_k12["agg_softmax"]
    lines_t3 = [
        "// Auto-generated by bench_layer4_flagship.py",
        "#table(",
        "  columns: 8,",
        "  align: (left, right, right, right, right, right, right, right),",
        "  stroke: none,",
        "  inset: (x: 2.6pt, y: 2.8pt),",
        "  table.hline(stroke: 1.0pt),",
        "  table.header([*Graph / Model ($K=12$)*], [*Edges*], [*Params*], [*Train Wall*], [*ID Acc*], [*M13 AUC*], [*Shift AUC*], [*Fault Loc (SM-W)*]),",
        "  table.hline(stroke: 0.6pt),",
        f"  [Softmax ($K$-way)], [--], [`{exp_k12['softmax_params']:,}`], [{fmt_ms(exp_k12['wall_soft_s'], 1, 2)} s], "
        f"[{fmt_ms(sf['id_acc'], 100, 1, True)}], [{fmt_ms(sf['ood_b_auc'], 1, 3)}], [{fmt_ms(sf['ood_c_auc'], 1, 3)}], [--],",
        f"  [Dense $K_(12)$ Hodge], [`{exp_k12['dense_edges']}`], [`{exp_k12['dense_params']:,}`], [{fmt_ms(exp_k12['wall_dense_s'], 1, 2)} s], "
        f"[{fmt_ms(dn['id_acc_w'], 100, 1, True)}], [{fmt_ms(dn['ood_b_hol_auc'], 1, 3)}], [{fmt_ms(dn['ood_c_hol_auc'], 1, 3)}], [{fmt_ms(dn['fault_loc_sm_w'], 100, 1, True)}],",
        f"  [Sparse 2-EC $O(K)$ Hodge], [`{exp_k12['sparse_edges']}`], [`{exp_k12['sparse_params']:,}`], [{fmt_ms(exp_k12['wall_sparse_s'], 1, 2)} s], "
        f"[{fmt_ms(sp['id_acc_w'], 100, 1, True)}], [{fmt_ms(sp['ood_b_hol_auc'], 1, 3)}], [{fmt_ms(sp['ood_c_hol_auc'], 1, 3)}], [{fmt_ms(sp['fault_loc_sm_w'], 100, 1, True)}],",
        "  table.hline(stroke: 1.0pt),",
        ")",
    ]
    (TABLES_DIR / "tab_l4_k12_sparse_vs_dense.typ").write_text("\n".join(lines_t3) + "\n", encoding="utf-8")
    print("[Saved] Typst tables in results/tables/tab_l4_*.typ", flush=True)


def main() -> None:
    exp_k5 = run_k5_multiseed_and_anchor(n_seeds=5, n_steps=2500)
    exp_k12 = run_k12_sparse_vs_dense(n_seeds=5, n_steps=2000)
    write_outputs(exp_k5, exp_k12)


if __name__ == "__main__":
    main()
