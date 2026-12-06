#!/usr/bin/env python3
"""GPU-Native Benchmark Suite & Canonical Kernels for Paper 11:
Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo.

Single source of truth imported by speculative_hmc.py and tested directly by
test_speculative_hmc.py, while remaining 100% self-contained for Google Colab:
    colab run --gpu T4 --timeout 0 code/python/bench_colab_gpu.py

Outputs a structured JSON summary delimited by <<<JSON_START>>> and <<<JSON_END>>>
for automated extraction into results/gpu_bench_results.json and CSV tables.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats


def _ensure_dependencies() -> None:
    """Install optional benchmark dependencies on fresh Colab runtimes (called only in main)."""
    for pkg in ["blackjax", "scipy", "scikit-learn"]:
        mod = "sklearn" if pkg == "scikit-learn" else pkg
        try:
            __import__(mod)
        except ImportError:
            print(f"[setup] Installing {pkg}...", flush=True)
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pkg],
                stdout=subprocess.DEVNULL,
            )


# =============================================================================
# Core Reversible Volume-Preserving Surrogate Leapfrog & In-Kernel PRNG
# =============================================================================


def surrogate_leapfrog(
    q: jnp.ndarray,
    p0: jnp.ndarray,
    surr_grad: Callable[[jnp.ndarray], jnp.ndarray],
    inv_mass_diag: jnp.ndarray,
    eps: float | jnp.ndarray,
    L_draft: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """L_draft-step symplectic leapfrog on a frozen surrogate potential U_tilde.

    surr_grad(q) returns grad_q log pi_tilde(q) = -grad_q U_tilde(q).
    Combined with the anti-symplectic momentum flip (q, p) -> (q, -p), this map
    is a volume-preserving involution on phase space regardless of approximation
    error in U_tilde, so exact one-stage MH acceptance preserves pi(q) N(p; 0, M)
    with zero exact target gradient evaluations.
    """
    eps_arr = jnp.asarray(eps, dtype=q.dtype)
    g0 = surr_grad(q)
    p = p0 + 0.5 * eps_arr * g0
    q_cur = q
    for _ in range(L_draft - 1):
        q_cur = q_cur + eps_arr * (inv_mass_diag * p)
        p = p + eps_arr * surr_grad(q_cur)
    q_end = q_cur + eps_arr * (inv_mass_diag * p)
    g_end = surr_grad(q_end)
    p_end = p + 0.5 * eps_arr * g_end
    return q_end, p_end


def kinetic_energy(p: jnp.ndarray, inv_mass_diag: jnp.ndarray) -> jnp.ndarray:
    """Quadratic kinetic energy K(p) = 0.5 * sum(p^2 * M^{-1})."""
    return 0.5 * jnp.sum((p * p) * inv_mass_diag, axis=-1)


def draw_step_rng(
    key: jax.Array,
    step_idx: jnp.ndarray,
    dim: int,
    mass_sqrt: jnp.ndarray,
    dtype: Any,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Deterministic step-indexed PRNG draw (p_t, u_t) with O(1) memory overhead.

    Using jax.random.fold_in(key, step_idx) guarantees that Serial Surrogate HMC,
    Speculative Linear-Lookahead, and Speculative Binary-Tree consume bit-for-bit
    identical (p_t, u_t) draws at every transition index t while generating all
    randomness inside the compiled timed kernel (O(d)/O(Kd)/O(Dd) scalar memory per batch).
    """
    kt = jax.random.fold_in(key, step_idx)
    kp, ku = jax.random.split(kt)
    p = jax.random.normal(kp, (dim,), dtype=dtype) * mass_sqrt
    u = jax.random.uniform(ku, (), dtype=dtype)
    return p, u


def draw_step_rng_da(
    key: jax.Array,
    step_idx: jnp.ndarray,
    dim: int,
    mass_sqrt: jnp.ndarray,
    dtype: Any,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Deterministic step-indexed PRNG draw (p_t, u1_t, u2_t) for two-stage DA-HMC."""
    kt = jax.random.fold_in(key, step_idx)
    kp, ku1, ku2 = jax.random.split(kt, 3)
    p = jax.random.normal(kp, (dim,), dtype=dtype) * mass_sqrt
    u1 = jax.random.uniform(ku1, (), dtype=dtype)
    u2 = jax.random.uniform(ku2, (), dtype=dtype)
    return p, u1, u2


# =============================================================================
# 1. Sequential Surrogate-Proposal Exact HMC (Serial Reference Kernel)
# =============================================================================


def make_serial_surrogate_hmc(
    log_prob: Callable[[jnp.ndarray], jnp.ndarray],
    surr_grad: Callable[[jnp.ndarray], jnp.ndarray],
    inv_mass_diag: jnp.ndarray,
    eps: float,
    L_draft: int,
    n_total: int,
):
    """Return a JIT-compiled sequential Surrogate-Proposal Exact HMC runner.

    Generates all momenta and uniforms inside the timed kernel via fold_in(key, t).
    """
    mass_sqrt = jnp.sqrt(1.0 / inv_mass_diag)

    @jax.jit
    def _run(q0: jnp.ndarray, key: jax.Array) -> tuple[jnp.ndarray, jnp.ndarray]:
        dim = q0.shape[0]
        dtype = q0.dtype
        ms = mass_sqrt.astype(dtype)
        inv_m = inv_mass_diag.astype(dtype)
        lp0 = log_prob(q0)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        eps_u = jnp.asarray(1e-30, dtype=dtype)

        def one_step(carry, t):
            qc, lpc = carry
            p0, u = draw_step_rng(key, t, dim, ms, dtype)
            qp, pe = surrogate_leapfrog(qc, p0, surr_grad, inv_m, eps, L_draft)
            lpp = log_prob(qp)
            k0 = kinetic_energy(p0, inv_m)
            k1 = kinetic_energy(pe, inv_m)
            log_a = (lpp - k1) - (lpc - k0)
            acc = jnp.log(jnp.maximum(u, eps_u)) < jnp.minimum(zero_f, log_a)
            qn = jnp.where(acc, qp, qc)
            lpn = jnp.where(acc, lpp, lpc)
            return (qn, lpn), (qn, acc)

        _, (chain, accs) = jax.lax.scan(one_step, (q0, lp0), jnp.arange(n_total, dtype=jnp.int32))
        return chain, accs

    return _run


# =============================================================================
# 2. Speculative Linear-Lookahead Exact HMC (Maximal Bernoulli Coupling)
# =============================================================================


def make_speculative_linear_hmc(
    log_prob: Callable[[jnp.ndarray], jnp.ndarray],
    surr_lp: Callable[[jnp.ndarray], jnp.ndarray],
    surr_grad: Callable[[jnp.ndarray], jnp.ndarray],
    inv_mass_diag: jnp.ndarray,
    eps: float,
    L_draft: int,
    K: int,
    n_total: int,
    n_warmup: int = 0,
    log_prob_batch: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
):
    """Return a JIT-compiled Speculative Linear-Lookahead Exact HMC runner.

    Generates (p_{b+k}, u_{b+k}) inside the timed kernel via fold_in(key, b + k),
    evaluates all K proposals in one parallel batch (GEMM-batched when provided),
    and tracks matched post-warmup prefix survival S_j and committed steps per
    full batch directly inside the compiled loop.
    """
    lp_batch = jax.vmap(log_prob) if log_prob_batch is None else log_prob_batch
    mass_sqrt = jnp.sqrt(1.0 / inv_mass_diag)

    @jax.jit
    def _run(q0: jnp.ndarray, key: jax.Array):
        dim = q0.shape[0]
        dtype = q0.dtype
        ms = mass_sqrt.astype(dtype)
        inv_m = inv_mass_diag.astype(dtype)
        lp0 = log_prob(q0)
        chain_init = jnp.zeros((n_total, dim), dtype=dtype)
        acc_init = jnp.zeros((n_total,), dtype=jnp.bool_)
        match_init = jnp.zeros((n_total,), dtype=jnp.bool_)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        eps_u = jnp.asarray(1e-30, dtype=dtype)
        k_offsets = jnp.arange(K, dtype=jnp.int32)

        def draw_window(b_start: jnp.ndarray):
            return jax.vmap(lambda off: draw_step_rng(key, b_start + off, dim, ms, dtype))(k_offsets)

        def cond_fn(state):
            return state[2] < n_total

        def body_fn(state):
            (
                qc,
                lpc,
                b,
                ch,
                ah,
                mh,
                nb,
                post_batches,
                post_steps_sum,
                post_surv_counts,
                post_match_steps,
                post_committed_steps,
                full_post_match_steps,
            ) = state

            p_win, u_win = draw_window(b)
            lps0 = surr_lp(qc)

            def draft_step(dc, inp):
                qd, lpsd = dc
                p0, u = inp
                yd, pe = surrogate_leapfrog(qd, p0, surr_grad, inv_m, eps, L_draft)
                lpsy = surr_lp(yd)
                k0 = kinetic_energy(p0, inv_m)
                k1 = kinetic_energy(pe, inv_m)
                log_as = (lpsy - k1) - (lpsd - k0)
                accd = jnp.log(jnp.maximum(u, eps_u)) < jnp.minimum(zero_f, log_as)
                return (jnp.where(accd, yd, qd), jnp.where(accd, lpsy, lpsd)), (yd, k0, k1, accd)

            _, (y_props, k0s, k1s, acc_draft) = jax.lax.scan(draft_step, (qc, lps0), (p_win, u_win))
            lp_props = lp_batch(y_props)

            # Verify sequentially starting from fixed batch origin b
            def verify_step(vc, k_idx):
                qv, lpv, tv, chain_c, acc_c, match_c, active, batch_tau, pm_steps, pc_steps = vc
                in_bounds = tv < n_total
                do_step = active & in_bounds
                yp = y_props[k_idx]
                lpp = lp_props[k_idx]
                log_ae = (lpp - k1s[k_idx]) - (lpv - k0s[k_idx])
                acce = jnp.log(jnp.maximum(u_win[k_idx], eps_u)) < jnp.minimum(zero_f, log_ae)
                matched = acce == acc_draft[k_idx]

                qn = jnp.where(acce, yp, qv)
                lpn = jnp.where(acce, lpp, lpv)
                qv_o = jnp.where(do_step, qn, qv)
                lpv_o = jnp.where(do_step, lpn, lpv)
                ch_o = jax.lax.cond(do_step, lambda c: c.at[tv].set(qn), lambda c: c, chain_c)
                ah_o = jax.lax.cond(do_step, lambda a: a.at[tv].set(acce), lambda a: a, acc_c)
                mh_o = jax.lax.cond(do_step, lambda m: m.at[tv].set(matched), lambda m: m, match_c)
                tv_o = jnp.where(do_step, tv + 1, tv)
                tau_o = jnp.where(do_step, batch_tau + 1, batch_tau)

                in_post = do_step & (tv >= n_warmup)
                pm_o = jnp.where(in_post & matched, pm_steps + 1, pm_steps)
                pc_o = jnp.where(in_post, pc_steps + 1, pc_steps)
                still = do_step & matched
                return (qv_o, lpv_o, tv_o, ch_o, ah_o, mh_o, still, tau_o, pm_o, pc_o), still

            (
                q_new,
                lp_new,
                t_new,
                ch_new,
                ah_new,
                mh_new,
                _,
                batch_tau,
                pm_new,
                pc_new,
            ), prefix_alive = jax.lax.scan(
                verify_step,
                (qc, lpc, b, ch, ah, mh, jnp.bool_(True), jnp.int32(0), post_match_steps, post_committed_steps),
                k_offsets,
            )

            # Record exact prefix survival only on full post-warmup batches (no terminal truncation bias)
            is_full_post = (b >= n_warmup) & ((b + K) <= n_total)
            pb_new = jnp.where(is_full_post, post_batches + 1, post_batches)
            ps_new = jnp.where(is_full_post, post_steps_sum + batch_tau, post_steps_sum)
            batch_matches = jnp.sum(prefix_alive.astype(jnp.int32), dtype=jnp.int32)
            fpm_new = jnp.where(is_full_post, full_post_match_steps + batch_matches, full_post_match_steps)
            # prefix_alive[j-1] is True iff transitions 0..j-1 all matched, i.e. tau >= j+1
            surv_inc = jnp.concatenate(
                [jnp.array([1], dtype=jnp.int32), prefix_alive[:-1].astype(jnp.int32)],
                axis=0,
            )
            psurv_new = jnp.where(is_full_post, post_surv_counts + surv_inc, post_surv_counts)

            return (
                q_new,
                lp_new,
                t_new,
                ch_new,
                ah_new,
                mh_new,
                nb + 1,
                pb_new,
                ps_new,
                psurv_new,
                pm_new,
                pc_new,
                fpm_new,
            )

        init_carry = (
            q0,
            lp0,
            jnp.int32(0),
            chain_init,
            acc_init,
            match_init,
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.zeros((K,), dtype=jnp.int32),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
        )
        (
            _,
            _,
            _,
            final_ch,
            final_ah,
            final_mh,
            total_batches,
            post_batches,
            post_steps_sum,
            post_surv_counts,
            post_match_steps,
            post_committed_steps,
            full_post_match_steps,
        ) = jax.lax.while_loop(cond_fn, body_fn, init_carry)
        stats_tuple = (
            post_batches,
            post_steps_sum,
            post_surv_counts,
            post_match_steps,
            post_committed_steps,
            full_post_match_steps,
            final_mh,
        )
        return final_ch, final_ah, total_batches, stats_tuple

    return _run


# =============================================================================
# 3. Speculative Binary-Tree Exact HMC (Depth D, Level-Shared PRNG Coupling)
# =============================================================================


def make_speculative_binary_tree_hmc(
    log_prob: Callable[[jnp.ndarray], jnp.ndarray],
    surr_grad: Callable[[jnp.ndarray], jnp.ndarray],
    inv_mass_diag: jnp.ndarray,
    eps: float,
    L_draft: int,
    depth: int,
    n_total: int,
    log_prob_batch: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
):
    """Return a JIT-compiled Speculative Binary-Tree Exact HMC runner.

    Generates only D level-shared (p, u) draws per batch via fold_in(key, b*D + d)
    inside the compiled scan (O(Dd) momentum scalars per batch), builds levels via
    list concatenation (zero per-level scatter copies), evaluates all 2^D - 1
    proposals in one parallel batch (GEMM-batched when provided), and truncates
    any terminal partial batch cleanly to exactly n_total transitions.
    """
    lp_batch = jax.vmap(log_prob) if log_prob_batch is None else log_prob_batch
    mass_sqrt = jnp.sqrt(1.0 / inv_mass_diag)
    n_batches = (n_total + depth - 1) // depth
    padded_total = n_batches * depth

    @jax.jit
    def _run(q0: jnp.ndarray, key: jax.Array):
        dim = q0.shape[0]
        dtype = q0.dtype
        ms = mass_sqrt.astype(dtype)
        inv_m = inv_mass_diag.astype(dtype)
        lp0 = log_prob(q0)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        eps_u = jnp.asarray(1e-30, dtype=dtype)
        d_offsets = jnp.arange(depth, dtype=jnp.int32)

        batched_lf = jax.vmap(
            lambda q_in, p_in: surrogate_leapfrog(q_in, p_in, surr_grad, inv_m, eps, L_draft),
            in_axes=(0, None),
        )

        def one_tree_batch(carry, batch_idx):
            qc, lpc = carry
            b_start = batch_idx * jnp.int32(depth)
            p_lvls, u_lvls = jax.vmap(
                lambda off: draw_step_rng(key, b_start + off, dim, ms, dtype)
            )(d_offsets)

            # Build all levels with zero scatter copies; concatenate once before batch log_prob
            st_lvl = qc[None, :]
            props_list = []
            k0_list = []
            k1_list = []
            for lvl in range(depth):
                width = 1 << lvl
                p_lvl = p_lvls[lvl]
                prop_lvl, pend_lvl = batched_lf(st_lvl, p_lvl)
                k0_s = kinetic_energy(p_lvl, inv_m)
                k1_l = kinetic_energy(pend_lvl, inv_m)
                props_list.append(prop_lvl)
                k0_list.append(jnp.full((width,), k0_s, dtype=dtype))
                k1_list.append(k1_l)
                if lvl + 1 < depth:
                    # Interleave: even = left child (accept -> prop_lvl), odd = right child (reject -> st_lvl)
                    st_lvl = jnp.stack([prop_lvl, st_lvl], axis=1).reshape(2 * width, dim)

            node_prop = jnp.concatenate(props_list, axis=0)
            node_k0 = jnp.concatenate(k0_list, axis=0)
            node_k1 = jnp.concatenate(k1_list, axis=0)

            lp_props = lp_batch(node_prop)

            # Exact root-to-leaf MH traversal (statically unrolled)
            q_w, lp_w, idx_w = qc, lpc, jnp.int32(0)
            qs_list, accs_list = [], []
            for lvl in range(depth):
                u = u_lvls[lvl]
                yp = node_prop[idx_w]
                lpp = lp_props[idx_w]
                log_a = (lpp - node_k1[idx_w]) - (lp_w - node_k0[idx_w])
                acc = jnp.log(jnp.maximum(u, eps_u)) < jnp.minimum(zero_f, log_a)
                q_w = jnp.where(acc, yp, q_w)
                lp_w = jnp.where(acc, lpp, lp_w)
                idx_w = jnp.where(acc, 2 * idx_w + 1, 2 * idx_w + 2)
                qs_list.append(q_w)
                accs_list.append(acc)
            return (q_w, lp_w), (jnp.stack(qs_list, axis=0), jnp.stack(accs_list, axis=0))

        _, (all_qs, all_accs) = jax.lax.scan(
            one_tree_batch, (q0, lp0), jnp.arange(n_batches, dtype=jnp.int32)
        )
        return (
            all_qs.reshape(padded_total, dim)[:n_total],
            all_accs.reshape(padded_total)[:n_total],
            jnp.int32(n_batches),
        )

    return _run


# =============================================================================
# 4. Delayed-Acceptance HMC Baseline (Christen & Fox 2005; Banterle et al. 2019)
# =============================================================================


def make_delayed_acceptance_hmc(
    log_prob: Callable[[jnp.ndarray], jnp.ndarray],
    surr_lp: Callable[[jnp.ndarray], jnp.ndarray],
    surr_grad: Callable[[jnp.ndarray], jnp.ndarray],
    inv_mass_diag: jnp.ndarray,
    eps: float,
    L_draft: int,
    n_total: int,
):
    """Return a JIT-compiled sequential Delayed-Acceptance HMC runner."""
    mass_sqrt = jnp.sqrt(1.0 / inv_mass_diag)

    @jax.jit
    def _run(q0: jnp.ndarray, key: jax.Array):
        dim = q0.shape[0]
        dtype = q0.dtype
        ms = mass_sqrt.astype(dtype)
        inv_m = inv_mass_diag.astype(dtype)
        lp0 = log_prob(q0)
        lps0 = surr_lp(q0)
        zero_f = jnp.asarray(0.0, dtype=dtype)
        eps_u = jnp.asarray(1e-30, dtype=dtype)

        def one_step(carry, t):
            qc, lpc, lpsc = carry
            p0, u1, u2 = draw_step_rng_da(key, t, dim, ms, dtype)
            qp, pe = surrogate_leapfrog(qc, p0, surr_grad, inv_m, eps, L_draft)
            lpsp = surr_lp(qp)
            k0 = kinetic_energy(p0, inv_m)
            k1 = kinetic_energy(pe, inv_m)
            log_a1 = (lpsp - k1) - (lpsc - k0)
            acc1 = jnp.log(jnp.maximum(u1, eps_u)) < jnp.minimum(zero_f, log_a1)

            def do_stage2(_):
                lpp = log_prob(qp)
                log_a2 = (lpp - lpsp) - (lpc - lpsc)
                acc2 = jnp.log(jnp.maximum(u2, eps_u)) < jnp.minimum(zero_f, log_a2)
                return (
                    jnp.where(acc2, qp, qc),
                    jnp.where(acc2, lpp, lpc),
                    jnp.where(acc2, lpsp, lpsc),
                    acc2,
                )

            def skip_stage2(_):
                return qc, lpc, lpsc, jnp.bool_(False)

            qn, lpn, lpsn, accf = jax.lax.cond(acc1, do_stage2, skip_stage2, operand=None)
            return (qn, lpn, lpsn), (qn, accf, acc1)

        _, (ch, accs, s1_accs) = jax.lax.scan(
            one_step, (q0, lp0, lps0), jnp.arange(n_total, dtype=jnp.int32)
        )
        return ch, accs, s1_accs

    return _run


# =============================================================================
# Theorem 2 Closed-Form Helpers
# =============================================================================


def expected_linear_steps(q: float | np.ndarray, K: int) -> float | np.ndarray:
    """Geometric i.i.d.-match approximation E[tau_lin(K)] = (1 - q^K) / (1 - q)."""
    q_arr = np.asarray(q, dtype=np.float64)
    out = np.where(
        np.abs(1.0 - q_arr) < 1e-12,
        float(K),
        (1.0 - np.power(q_arr, K)) / np.where(np.abs(1.0 - q_arr) < 1e-12, 1.0, 1.0 - q_arr),
    )
    return float(out) if np.ndim(q) == 0 else out


def predict_crossover_q(D: int, K: int, t_tree_ms: float, t_lin_ms: float) -> float:
    """Solve D / t_tree_ms == ((1 - q^K) / (1 - q)) / t_lin_ms for q in [0, 1]."""
    target_steps = D * (t_lin_ms / max(t_tree_ms, 1e-12))
    if target_steps <= 1.0:
        return 0.0
    if target_steps >= float(K):
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if expected_linear_steps(mid, K) < target_steps:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# =============================================================================
# Validated Multi-Chain Diagnostics (Vehtari et al. 2021)
# =============================================================================


def _split_chains(chains_2d: np.ndarray) -> np.ndarray:
    """Split each chain in half -> shape (2*M, N//2)."""
    chains_2d = np.asarray(chains_2d, dtype=np.float64)
    if chains_2d.ndim == 1:
        chains_2d = chains_2d[None, :]
    m, n = chains_2d.shape
    half = n // 2
    if half < 2:
        return chains_2d
    return np.concatenate([chains_2d[:, :half], chains_2d[:, half : 2 * half]], axis=0)


def _rank_normalize(chains_2d: np.ndarray) -> np.ndarray:
    """Blom's normal-score rank transformation across all chains (Vehtari et al. 2021)."""
    flat = chains_2d.reshape(-1)
    s = flat.size
    ranks = stats.rankdata(flat, method="average")
    z = stats.norm.ppf((ranks - 0.375) / (s + 0.25))
    return z.reshape(chains_2d.shape)


def _split_rhat_1d_raw(chains_2d: np.ndarray) -> float:
    """Classical split-Rhat on shape (M, N), strictly scale-invariant with stuck-chain detection."""
    split = _split_chains(chains_2d)
    m_s, n_s = split.shape
    if m_s < 2 or n_s < 2:
        return float("nan")
    if not np.all(np.isfinite(split)):
        return float("nan")
    scale = float(np.ptp(split))
    if scale == 0.0:
        return float("nan")
    if np.all(np.ptp(split, axis=1) == 0.0):
        return float("inf")
    s_norm = (split - float(np.median(split))) / scale
    chain_means = np.mean(s_norm, axis=1)
    chain_vars = np.var(s_norm, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n_s * np.var(chain_means, ddof=1))
    if w <= 1e-28 * max(b, 1.0):
        if b > 0.0:
            return float("inf")
        return float("nan")
    var_hat = ((n_s - 1.0) / n_s) * w + (1.0 / n_s) * b
    return float(np.sqrt(max(var_hat / w, 1.0)))


def compute_rank_split_rhat_1d(chains_2d: np.ndarray) -> float:
    """Rank-normalized folded split-Rhat (Vehtari et al. 2021) for shape (C, N).

    Strictly invariant to positive rescaling and shifts. Explicitly detects
    stuck/zero-variance chains: if raw chains have zero within-chain variance
    and nonzero between-chain variance, returns +inf.
    """
    chains_2d = np.asarray(chains_2d, dtype=np.float64)
    if chains_2d.ndim == 1:
        chains_2d = chains_2d[None, :]
    if not np.all(np.isfinite(chains_2d)):
        return float("nan")
    if float(np.ptp(chains_2d)) == 0.0:
        return float("nan")
    raw_r = _split_rhat_1d_raw(chains_2d)
    if not np.isfinite(raw_r):
        return raw_r
    z_bulk = _rank_normalize(chains_2d)
    r_bulk = _split_rhat_1d_raw(z_bulk)
    med = np.median(chains_2d)
    z_tail = _rank_normalize(np.abs(chains_2d - med))
    r_tail = _split_rhat_1d_raw(z_tail)
    if not (np.isfinite(r_bulk) and np.isfinite(r_tail)):
        return float("inf") if (np.isinf(r_bulk) or np.isinf(r_tail)) else float("nan")
    return float(max(r_bulk, r_tail))


def compute_multichain_ess_1d(chains_2d: np.ndarray) -> float:
    """Multi-chain split ESS (Vehtari et al. 2021, Section 4, Eq. 10).

    Strictly scale-invariant; uses split chains, combined between/within
    autocorrelation rho_t, and Geyer's initial positive & monotone sequence
    starting strictly at lag pairs (0,1), (2,3), ... Allows antithetic negative
    autocorrelation to yield ESS > N_draws (bounded only by N_draws * log10(N_draws)
    per Vehtari et al. 2021, Section 3.2). Penalizes between-chain disagreement
    and returns 0.0 on distinct stuck chains.
    """
    split = _split_chains(chains_2d)
    s_chains, n_s = split.shape
    total = s_chains * n_s
    if n_s < 4:
        return float(total)
    if not np.all(np.isfinite(split)):
        return float("nan")

    scale = float(np.ptp(split))
    if scale == 0.0:
        return 1.0
    if np.all(np.ptp(split, axis=1) == 0.0):
        return 0.0
    s_norm = (split - float(np.median(split))) / scale

    chain_means = np.mean(s_norm, axis=1)
    chain_vars = np.var(s_norm, axis=1, ddof=1)
    w = float(np.mean(chain_vars))
    b = float(n_s * np.var(chain_means, ddof=1)) if s_chains > 1 else 0.0
    if w <= 1e-28 * max(b, 1.0):
        return 0.0 if b > 0.0 else 1.0

    var_plus = ((n_s - 1.0) / n_s) * w + (1.0 / n_s) * b
    if var_plus == 0.0:
        return 1.0

    # Compute per-split-chain autocovariance normalized so acov(0) == s_m^2 (ddof=1)
    n_fft = 1 << (2 * n_s - 1).bit_length()
    centered = s_norm - chain_means[:, None]
    fx = np.fft.rfft(centered, n=n_fft, axis=1)
    acov_all = np.fft.irfft(fx * np.conj(fx), n=n_fft, axis=1)[:, :n_s] / float(n_s - 1)
    mean_acov = np.mean(acov_all, axis=0)

    # Combined multi-chain autocorrelation (Vehtari et al. 2021, Eq. 10): rho_0 == 1.0
    rho = 1.0 - (w - mean_acov) / var_plus
    rho[0] = 1.0

    # Geyer's Initial Positive & Monotone Sequence starting strictly at (0, 1), (2, 3), ...
    max_pairs = n_s // 2
    p_hat = np.empty(max_pairs, dtype=np.float64)
    n_pos = 0
    for k in range(max_pairs):
        pair_val = rho[2 * k] + rho[2 * k + 1]
        if pair_val <= 0.0:
            break
        if n_pos > 0 and pair_val > p_hat[n_pos - 1]:
            pair_val = p_hat[n_pos - 1]
        p_hat[n_pos] = pair_val
        n_pos += 1

    if n_pos == 0:
        tau = 1.0
    else:
        tau = -1.0 + 2.0 * float(np.sum(p_hat[:n_pos]))
        # Optional single positive odd tail term as in Vehtari et al. (2021)
        next_idx = 2 * n_pos
        if next_idx < n_s and rho[next_idx] > 0.0:
            tau += max(0.0, float(rho[next_idx]))

    tau = max(tau, 1.0 / max(math.log10(max(total, 10)), 1.0))
    ess = float(total) / tau
    return float(max(1.0, ess))


def compute_bulk_tail_ess_1d(chains_2d: np.ndarray) -> tuple[float, float, float]:
    """Return (bulk_ess, tail_ess, mean_ess) across all chains (Vehtari et al. 2021)."""
    chains_2d = np.asarray(chains_2d, dtype=np.float64)
    if chains_2d.ndim == 1:
        chains_2d = chains_2d[None, :]
    mean_ess = compute_multichain_ess_1d(chains_2d)
    bulk_ess = compute_multichain_ess_1d(_rank_normalize(chains_2d))
    q05 = np.quantile(chains_2d, 0.05)
    q95 = np.quantile(chains_2d, 0.95)
    ess_q05 = compute_multichain_ess_1d((chains_2d <= q05).astype(np.float64))
    ess_q95 = compute_multichain_ess_1d((chains_2d <= q95).astype(np.float64))
    tail_ess = min(ess_q05, ess_q95)
    return float(bulk_ess), float(tail_ess), float(mean_ess)


def compute_ess_1d(x: np.ndarray) -> float:
    """Single-chain Geyer IPS ESS starting strictly at lag pairs (0, 1), (2, 3), ..."""
    x = np.asarray(x, dtype=np.float64)
    return compute_multichain_ess_1d(x[None, :])


def compute_multichain_diagnostics(
    chains: np.ndarray,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
    ref_ess: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute validated Vehtari et al. (2021) multi-chain bulk/tail/mean ESS,
    rank-normalized folded split-Rhat, and MCSE z-tests against an independent reference.

    Args:
        chains: Array of shape (n_chains, n_samples, dim).
    """
    chains = np.asarray(chains, dtype=np.float64)
    if chains.ndim == 2:
        chains = chains[None, :, :]
    n_chains, n_samples, dim = chains.shape

    bulk_ess_dim = np.zeros(dim, dtype=np.float64)
    tail_ess_dim = np.zeros(dim, dtype=np.float64)
    mean_ess_dim = np.zeros(dim, dtype=np.float64)
    rhats = np.zeros(dim, dtype=np.float64)

    for d in range(dim):
        c2d = chains[:, :, d]
        b_e, t_e, m_e = compute_bulk_tail_ess_1d(c2d)
        bulk_ess_dim[d] = b_e
        tail_ess_dim[d] = t_e
        mean_ess_dim[d] = m_e
        rhats[d] = compute_rank_split_rhat_1d(c2d)

    pooled = chains.reshape(-1, dim)
    mean_est = np.mean(pooled, axis=0)
    std_est = np.std(pooled, axis=0, ddof=1)
    mcse_mean = std_est / np.sqrt(np.maximum(mean_ess_dim, 1.0))

    finite_rhats = rhats[np.isfinite(rhats)]
    rhat_max = float(np.max(rhats)) if finite_rhats.size == dim else float("inf")
    rhat_med = float(np.median(finite_rhats)) if finite_rhats.size > 0 else float("inf")

    out: dict[str, Any] = {
        "bulk_ess_min": float(np.min(bulk_ess_dim)),
        "bulk_ess_median": float(np.median(bulk_ess_dim)),
        "tail_ess_min": float(np.min(tail_ess_dim)),
        "tail_ess_median": float(np.median(tail_ess_dim)),
        "mean_ess_min": float(np.min(mean_ess_dim)),
        "rhat_max": rhat_max,
        "rhat_median": rhat_med,
        "converged": bool(np.isfinite(rhat_max) and rhat_max < 1.02 and float(np.min(bulk_ess_dim)) >= 100.0),
        "mean": mean_est,
        "std": std_est,
        "mcse_mean": mcse_mean,
        "mean_ess_dim": mean_ess_dim,
        "bulk_ess_dim": bulk_ess_dim,
        "tail_ess_dim": tail_ess_dim,
    }

    if ref_mean is not None and ref_std is not None and ref_ess is not None:
        mcse_ref = ref_std / np.sqrt(np.maximum(ref_ess, 1.0))
        denom = np.sqrt(mcse_mean**2 + mcse_ref**2) + 1e-12
        abs_z = np.abs(mean_est - ref_mean) / denom
        rel_std = np.abs(std_est - ref_std) / (ref_std + 1e-12)
        out["ztest_max_abs_z"] = float(np.max(abs_z))
        out["ztest_mean_abs_z"] = float(np.mean(abs_z))
        out["ztest_frac_lt_2_5"] = float(np.mean(abs_z < 2.5))
        out["median_rel_std_err"] = float(np.median(rel_std))
        out["ztest_pass"] = bool(np.mean(abs_z < 2.5) >= 0.90 and np.max(abs_z) < 4.5)

    return out


# =============================================================================
# Standalone Proper Target Log-Densities (Zero Clipping, Tail-Verified)
# =============================================================================


def eight_schools_ncp_log_prob(
    w: jnp.ndarray,
    y: jnp.ndarray | None = None,
    sigma: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Exact unclipped Stan eight_schools_noncentered log-posterior in unconstrained space.

    Parameters: w = [mu, s = log(tau), eta_1..eta_8] in R^10.
    Priors:
      mu ~ N(0, 5^2)
      tau ~ Half-Cauchy(0, 5) with Jacobian +s -> -logaddexp(0, 2*(s - log 5)) + s
      eta_j ~ N(0, 1)
    Likelihood:
      y_j ~ N(mu + exp(s) * eta_j, sigma_j^2)
    Zero clipping anywhere; proper and integrable in both s -> -inf and s -> +inf tails.
    """
    dtype = w.dtype
    if y is None:
        y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=dtype)
    if sigma is None:
        sigma = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=dtype)
    mu = w[0]
    s = w[1]
    eta = w[2:]
    tau = jnp.exp(s)
    # Strictly smooth exact product preserving first and second derivatives at eta == 0
    theta = mu + tau * eta
    ll = -0.5 * jnp.sum(((y - theta) / sigma) ** 2)
    prior_mu = -0.5 * (mu / jnp.asarray(5.0, dtype=dtype)) ** 2
    log5 = jnp.log(jnp.asarray(5.0, dtype=dtype))
    prior_tau = -jnp.logaddexp(jnp.asarray(0.0, dtype=dtype), 2.0 * (s - log5)) + s
    prior_eta = -0.5 * jnp.sum(eta * eta)
    return ll + prior_mu + prior_tau + prior_eta


def poisson_glmm_log_prob(
    w: jnp.ndarray,
    X_fix: jnp.ndarray,
    grp_idx: jnp.ndarray,
    y: jnp.ndarray,
    n_fixed: int,
    n_groups: int,
) -> jnp.ndarray:
    """Exact unclipped Hierarchical Poisson-Log-Normal GLMM log-posterior.

    Parameters: w = [beta (n_fixed), u_free (n_groups - 1), s = log(tau)].
    Zero clipping on s = log(tau) and zero clipping on the linear predictor eta.
    Random-effect prior: u_free ~ N(0, exp(2s) I_{G-1}) with exact normalizer -(G-1)*s.
    Hyperprior: s ~ N(-0.7, 1^2).
    """
    dtype = w.dtype
    beta = w[:n_fixed]
    u_free = w[n_fixed : n_fixed + n_groups - 1]
    s = w[-1]
    u_full = jnp.concatenate([u_free, jnp.array([-jnp.sum(u_free)], dtype=dtype)])
    eta = jnp.asarray(0.4, dtype=dtype) + X_fix @ beta + u_full[grp_idx]
    ll = jnp.sum(y * eta - jnp.exp(eta))
    prior_beta = -0.5 * jnp.sum(beta * beta) / jnp.asarray(4.0, dtype=dtype)
    inv_tau_sq = jnp.exp(-2.0 * s)
    u_sq = jnp.sum(u_free * u_free)
    # Strictly smooth exact quadratic preserving first and second derivatives at u_free == 0
    quad_u = u_sq * inv_tau_sq
    prior_u = -0.5 * quad_u - jnp.asarray(float(n_groups - 1), dtype=dtype) * s
    prior_s = -0.5 * ((s + jnp.asarray(0.7, dtype=dtype)) ** 2)
    return ll + prior_beta + prior_u + prior_s


def _pad_batch_matrix(W: jnp.ndarray, align: int = 8) -> tuple[jnp.ndarray, int]:
    """Pad batch dimension B to a multiple of `align` for cuBLAS SGEMM tile alignment."""
    B = W.shape[0]
    if B <= 1 or (B % align) == 0:
        return W, B
    pad = align - (B % align)
    W_pad = jnp.concatenate([W, jnp.zeros((pad, W.shape[1]), dtype=W.dtype)], axis=0)
    return W_pad, B


def _make_laplace_surrogate(
    w_map: jnp.ndarray, lp_map: jnp.ndarray, g_map: jnp.ndarray, H_map: jnp.ndarray
):
    def surr_lp(w: jnp.ndarray) -> jnp.ndarray:
        dw = w - w_map
        return lp_map + jnp.dot(g_map, dw) - 0.5 * jnp.dot(dw, H_map @ dw)

    def surr_grad(w: jnp.ndarray) -> jnp.ndarray:
        return g_map - H_map @ (w - w_map)

    return surr_lp, surr_grad


def _make_dispersed_inits(
    w_map: jnp.ndarray,
    inv_mass_diag: jnp.ndarray,
    n_chains: int,
    seed: int,
    scale: float = 1.5,
    max_step_norm: float | None = None,
) -> list[jnp.ndarray]:
    """Generate dispersed starting positions around w_map for multi-chain convergence testing."""
    rng = np.random.default_rng(seed)
    w_np = np.asarray(w_map, dtype=np.float64)
    sd_np = np.sqrt(np.asarray(inv_mass_diag, dtype=np.float64))
    inits = []
    for _ in range(n_chains):
        delta = scale * sd_np * rng.standard_normal(w_np.shape)
        if max_step_norm is not None:
            norm = float(np.linalg.norm(delta))
            if norm > max_step_norm:
                delta = delta * (max_step_norm / norm)
        inits.append(jnp.asarray(w_np + delta, dtype=w_map.dtype))
    return inits


def _time_phase1(fit_fn: Callable[[], tuple[Any, ...]]) -> tuple[tuple[Any, ...], float, float]:
    """Measure both cold (with JIT compile) and warm Phase-1 execution times uniformly."""
    t0 = time.perf_counter()
    res = fit_fn()
    jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, res)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    res = fit_fn()
    jax.tree_util.tree_map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, res)
    warm_ms = (time.perf_counter() - t1) * 1000.0
    return res, cold_ms, warm_ms


# =============================================================================
# Target Builders (6 Benchmarks, GEMM-Batched log_prob_batch, Uniform Phase 1)
# =============================================================================


def build_logreg_target(n_data: int, dim: int, seed: int = 99, prior_sd: float = 1.0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rho = 0.5
    idx = np.arange(dim)
    cov = rho ** np.abs(idx[:, None] - idx[None, :])
    chol = np.linalg.cholesky(cov)
    X_np = (rng.standard_normal((n_data, dim)) @ chol.T).astype(np.float32) / np.sqrt(dim)
    w_true = rng.normal(0.0, 0.8, size=(dim,)).astype(np.float32)
    probs = 1.0 / (1.0 + np.exp(-(X_np @ w_true)))
    y_np = (rng.random(n_data) < probs).astype(np.float32)

    X = jnp.asarray(X_np)
    y = jnp.asarray(y_np)
    inv_var = jnp.asarray(1.0 / (prior_sd * prior_sd), dtype=jnp.float32)

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        logits = X @ w
        ll = jnp.sum(y * logits - jax.nn.softplus(logits))
        prior = -0.5 * inv_var * jnp.sum(w * w)
        return ll + prior

    def log_prob_batch(W: jnp.ndarray) -> jnp.ndarray:
        """Explicit GEMM-batched log_prob evaluating X @ W.T as a single cuBLAS SGEMM."""
        W_pad, B = _pad_batch_matrix(W, align=8)
        logits = X @ W_pad.T  # (N, B_pad) single cuBLAS SGEMM
        ll = jnp.sum(y[:, None] * logits - jax.nn.softplus(logits), axis=0)[:B]
        prior = -0.5 * inv_var * jnp.sum(W * W, axis=1)
        return ll + prior

    @jax.jit
    def fit_laplace():
        eye = jnp.eye(dim, dtype=jnp.float32)

        def newton_step(w, _):
            logits = X @ w
            p = jax.nn.sigmoid(logits)
            grad = X.T @ (y - p) - inv_var * w
            wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
            H = (X.T * wt[None, :]) @ X + inv_var * eye
            w_next = (w + jnp.linalg.solve(H, grad)).astype(jnp.float32)
            return w_next, None

        w_fin, _ = jax.lax.scan(newton_step, jnp.zeros(dim, dtype=jnp.float32), None, length=10)
        logits = X @ w_fin
        p = jax.nn.sigmoid(logits)
        wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
        H_fin = (X.T * wt[None, :]) @ X + inv_var * eye
        lp_m, g_m = jax.value_and_grad(log_prob)(w_fin)
        return w_fin, lp_m, g_m, H_fin

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.maximum(jnp.diag(H_map), 1e-4)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": f"logreg_{n_data // 1000}k_d{dim}",
        "label": f"Logistic Reg. ({n_data // 1000}k, d={dim})",
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": log_prob_batch,
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.14,
        "L_hmc": 16,
        "L_draft": 16,
        "disp_scale": 1.5,
        "is_main_target": True,
    }


def build_covtype_target(n_data: int = 200_000, seed: int = 77) -> dict[str, Any]:
    """Real-world UCI Forest Covertype (Blackard & Dean 1999): N=200,000, full-rank features.

    Drops one reference category from each mutually exclusive one-hot block
    (Wilderness_Area4 and the modal Soil_Type) to eliminate exact multicollinearity
    with the intercept while preserving the full information of the UCI dataset.
    """
    from sklearn.datasets import fetch_covtype

    is_real_uci = True
    try:
        data = fetch_covtype()
        X_raw = data.data.astype(np.float64)
        y_raw = (data.target == 1).astype(np.float32)  # Class 1 (Spruce/Fir) vs rest
        rng = np.random.default_rng(seed)
        idx = rng.choice(X_raw.shape[0], size=n_data, replace=False)
        X_sub = X_raw[idx]
        y_np = y_raw[idx]

        # Full-rank, non-collinear real UCI Covertype encoding:
        # 1) Drop one reference category from each mutually exclusive one-hot block
        #    (Wilderness_Area4 = col 13, and the modal Soil_Type in cols 14..53).
        # 2) Keep active features (std >= 0.08) and prune strongly collinear columns
        #    (e.g., Hillshade_3pm which is nearly a linear combination of Hillshade_9am/Noon,
        #    and soil indicators collinear with wilderness area) via greedy VIF < 5 screening.
        soil_counts = X_sub[:, 14:].sum(axis=0)
        ref_soil = 14 + int(np.argmax(soil_counts))
        cand_cols = (
            list(range(10))
            + [10, 11, 12]
            + [j for j in range(14, X_sub.shape[1]) if j != ref_soil and X_sub[:, j].std() >= 0.08]
        )
        X_cand = X_sub[:, cand_cols]
        X_cand = (X_cand - X_cand.mean(axis=0)) / X_cand.std(axis=0)
        kept_idx: list[int] = []
        for j in range(X_cand.shape[1]):
            if not kept_idx:
                kept_idx.append(j)
                continue
            A = X_cand[:, kept_idx]
            col = X_cand[:, j]
            coef, _, _, _ = np.linalg.lstsq(A, col, rcond=None)
            r2 = float(1.0 - np.sum((col - A @ coef) ** 2) / np.sum(col**2))
            vif = 1.0 / max(1.0 - r2, 1e-12)
            if vif < 3.0:
                kept_idx.append(j)
        X_std = X_cand[:, kept_idx]
        X_np = np.concatenate([np.ones((n_data, 1), dtype=np.float32), X_std.astype(np.float32)], axis=1)
        cond_x = float(np.linalg.cond(X_np.astype(np.float64)))
        print(
            f"[data] Loaded REAL UCI Covertype (VIF<3 full-rank): N={X_np.shape[0]}, d={X_np.shape[1]}, "
            f"pos_rate={y_np.mean():.3f}, cond(X)={cond_x:.2f}",
            flush=True,
        )
    except Exception as e:
        print(f"[warn] fetch_covtype failed ({e}); falling back to synthetic logreg", flush=True)
        is_real_uci = False
        fallback = build_logreg_target(n_data=n_data, dim=34, seed=seed)
        fallback["name"] = "covtype_200k"
        fallback["label"] = "Covertype Fallback (200k)"
        fallback["is_real_uci"] = False
        return fallback

    dim = X_np.shape[1]
    X = jnp.asarray(X_np)
    y = jnp.asarray(y_np)
    inv_var = jnp.asarray(1.0, dtype=jnp.float32)

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        logits = X @ w
        ll = jnp.sum(y * logits - jax.nn.softplus(logits))
        prior = -0.5 * inv_var * jnp.sum(w * w)
        return ll + prior

    def log_prob_batch(W: jnp.ndarray) -> jnp.ndarray:
        W_pad, B = _pad_batch_matrix(W, align=8)
        logits = X @ W_pad.T
        ll = jnp.sum(y[:, None] * logits - jax.nn.softplus(logits), axis=0)[:B]
        prior = -0.5 * inv_var * jnp.sum(W * W, axis=1)
        return ll + prior

    @jax.jit
    def fit_laplace():
        eye = jnp.eye(dim, dtype=jnp.float32)

        def newton_step(w, _):
            logits = X @ w
            p = jax.nn.sigmoid(logits)
            grad = X.T @ (y - p) - inv_var * w
            wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
            H = (X.T * wt[None, :]) @ X + inv_var * eye
            w_next = (w + jnp.linalg.solve(H + jnp.asarray(1e-3, dtype=jnp.float32) * eye, grad)).astype(jnp.float32)
            return w_next, None

        w_fin, _ = jax.lax.scan(newton_step, jnp.zeros(dim, dtype=jnp.float32), None, length=12)
        logits = X @ w_fin
        p = jax.nn.sigmoid(logits)
        wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
        H_fin = (X.T * wt[None, :]) @ X + inv_var * eye
        lp_m, g_m = jax.value_and_grad(log_prob)(w_fin)
        eigvals, eigvecs = jnp.linalg.eigh(H_fin)
        eigvals = jnp.maximum(eigvals, 1.0)
        H_spd = (eigvecs * eigvals[None, :]) @ eigvecs.T
        return w_fin, lp_m, g_m, H_spd

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.maximum(jnp.diag(H_map), 1.0)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": "covtype_200k",
        "label": f"UCI Covertype (200k, d={dim})",
        "is_real_uci": is_real_uci,
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": log_prob_batch,
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.22,
        "L_hmc": 16,
        "L_draft": 16,
        "disp_scale": 1.2,
        "is_main_target": True,
    }


def build_curved_student_t_target(n_data: int = 100_000, dim: int = 32, seed: int = 123) -> dict[str, Any]:
    """Non-Gaussian paraboloid-warped Student-t regression (N=100,000, d=32).

    Coordinate w_1 is radially banana-coupled to four weakly constrained coordinates
    via w_1 + 0.20 * (w_0^2 + w_2^2 + w_4^2 + w_6^2), creating a clear Jensen mean
    shift, variance inflation, and left skewness relative to the frozen Gaussian
    Laplace surrogate while remaining well-conditioned for exact samplers (Figure 4).
    """
    rng = np.random.default_rng(seed)
    X_np = rng.standard_normal((n_data, dim)).astype(np.float32) * 0.08
    X_np[:, [0, 2, 4, 6]] *= 0.18
    X_np[:, 1] *= 0.65
    w_true = rng.normal(0.0, 0.5, size=(dim,)).astype(np.float32)
    w_true[[0, 1, 2, 4, 6]] = 0.0

    def _warp_np(w):
        out = w.copy()
        out[1] = w[1] + 0.20 * (w[0] ** 2 + w[2] ** 2 + w[4] ** 2 + w[6] ** 2)
        return out

    nu = 3.0
    y_np = (X_np @ _warp_np(w_true) + rng.standard_t(df=nu, size=n_data).astype(np.float32)).astype(np.float32)
    X = jnp.asarray(X_np)
    y = jnp.asarray(y_np)

    def warp(w: jnp.ndarray) -> jnp.ndarray:
        rad = w[0] * w[0] + w[2] * w[2] + w[4] * w[4] + w[6] * w[6]
        return w.at[1].set(w[1] + jnp.asarray(0.20, dtype=w.dtype) * rad)

    def warp_batch(W: jnp.ndarray) -> jnp.ndarray:
        rad = W[:, 0] ** 2 + W[:, 2] ** 2 + W[:, 4] ** 2 + W[:, 6] ** 2
        return W.at[:, 1].set(W[:, 1] + jnp.asarray(0.20, dtype=W.dtype) * rad)

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        resid = y - X @ warp(w)
        ll = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((resid * resid) / nu))
        prior = -0.5 * jnp.sum(w * w) / 4.0
        return ll + prior

    def log_prob_batch(W: jnp.ndarray) -> jnp.ndarray:
        W_w = warp_batch(W)
        W_pad, B = _pad_batch_matrix(W_w, align=8)
        preds = X @ W_pad.T
        resid = y[:, None] - preds[:, :B]
        ll = -0.5 * (nu + 1.0) * jnp.sum(jnp.log1p((resid * resid) / nu), axis=0)
        prior = -0.5 * jnp.sum(W * W, axis=1) / 4.0
        return ll + prior

    @jax.jit
    def fit_laplace():
        vg = jax.value_and_grad(log_prob)
        w = jnp.zeros(dim, dtype=jnp.float32)
        m = jnp.zeros_like(w)
        v = jnp.zeros_like(w)

        def step(carry, t):
            wc, mc, vc = carry
            _, g = vg(wc)
            mc = 0.9 * mc + 0.1 * g
            vc = 0.999 * vc + 0.001 * (g * g)
            mh = mc / (1.0 - 0.9**t)
            vh = vc / (1.0 - 0.999**t)
            wc = wc + 0.05 * mh / (jnp.sqrt(vh) + 1e-8)
            return (wc, mc, vc), None

        (w_fin, _, _), _ = jax.lax.scan(step, (w, m, v), jnp.arange(1, 241, dtype=jnp.float32))
        lp_m, g_m = vg(w_fin)
        H_m = -jax.jacfwd(jax.grad(log_prob))(w_fin)
        eigvals, eigvecs = jnp.linalg.eigh(H_m)
        eigvals = jnp.maximum(eigvals, 0.25)
        H_m = (eigvecs * eigvals[None, :]) @ eigvecs.T
        return w_fin, lp_m, g_m, H_m

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.diag(H_map)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": f"curved_student_t_{n_data // 1000}k_d{dim}",
        "label": f"Curved Student-t ({n_data // 1000}k, d={dim})",
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": log_prob_batch,
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.095,
        "L_hmc": 14,
        "L_draft": 14,
        "disp_scale": 1.0,
        "is_main_target": True,
    }


def build_poisson_glmm_target(
    n_data: int = 100_000, n_groups: int = 32, n_fixed: int = 32, seed: int = 314
) -> dict[str, Any]:
    """Large-N Hierarchical Poisson-Log-Normal GLMM (N=100,000, d=64, ZERO clipping).

    Parameters: w = [beta (32 fixed), u_free (31 group effects), s = log(tau)] -> d=64.
    Uses exact unclipped log-density (no clipping on log_tau or eta).
    """
    dim = n_fixed + (n_groups - 1) + 1  # 32 + 31 + 1 = 64
    rng = np.random.default_rng(seed)
    X_fix_np = rng.standard_normal((n_data, n_fixed)).astype(np.float32) * 0.22
    grp_idx_np = rng.integers(0, n_groups, size=n_data)
    beta_true = rng.normal(0.0, 0.25, size=n_fixed).astype(np.float32)
    tau_true = 0.45
    u_true = rng.normal(0.0, tau_true, size=n_groups).astype(np.float32)
    u_true = u_true - u_true.mean()
    eta_true = 0.4 + X_fix_np @ beta_true + u_true[grp_idx_np]
    y_np = rng.poisson(np.exp(eta_true)).astype(np.float32)

    X_fix = jnp.asarray(X_fix_np)
    grp_idx = jnp.asarray(grp_idx_np)
    y = jnp.asarray(y_np)

    # Keep full N=100k observation-level Poisson likelihood realistic to tall-data GLMMs
    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        return poisson_glmm_log_prob(w, X_fix, grp_idx, y, n_fixed, n_groups)

    def log_prob_batch(W: jnp.ndarray) -> jnp.ndarray:
        dtype = W.dtype
        beta = W[:, :n_fixed]
        u_free = W[:, n_fixed : n_fixed + n_groups - 1]
        s = W[:, -1]
        u_full = jnp.concatenate([u_free, -jnp.sum(u_free, axis=1, keepdims=True)], axis=1)  # (B, G)
        beta_pad, B = _pad_batch_matrix(beta, align=8)
        lin_fix = (X_fix @ beta_pad.T)[:, :B]  # (N, B) single GEMM
        eta = jnp.asarray(0.4, dtype=dtype) + lin_fix + u_full[:, grp_idx].T  # (N, B)
        ll = jnp.sum(y[:, None] * eta - jnp.exp(eta), axis=0)
        prior_beta = -0.5 * jnp.sum(beta * beta, axis=1) / jnp.asarray(4.0, dtype=dtype)
        inv_tau_sq = jnp.exp(-2.0 * s)
        u_sq = jnp.sum(u_free * u_free, axis=1)
        quad_u = u_sq * inv_tau_sq
        prior_u = -0.5 * quad_u - jnp.asarray(float(n_groups - 1), dtype=dtype) * s
        prior_s = -0.5 * ((s + jnp.asarray(0.7, dtype=dtype)) ** 2)
        return ll + prior_beta + prior_u + prior_s

    @jax.jit
    def fit_laplace():
        vg = jax.value_and_grad(log_prob)
        w = jnp.zeros(dim, dtype=jnp.float32).at[-1].set(-0.7)
        m = jnp.zeros_like(w)
        v = jnp.zeros_like(w)

        def step(carry, t):
            wc, mc, vc = carry
            _, g = vg(wc)
            mc = 0.9 * mc + 0.1 * g
            vc = 0.999 * vc + 0.001 * (g * g)
            mh = mc / (1.0 - 0.9**t)
            vh = vc / (1.0 - 0.999**t)
            wc = wc + 0.03 * mh / (jnp.sqrt(vh) + 1e-8)
            return (wc, mc, vc), None

        (w_fin, _, _), _ = jax.lax.scan(step, (w, m, v), jnp.arange(1, 261, dtype=jnp.float32))
        lp_m, g_m = vg(w_fin)
        H_m = -jax.jacfwd(jax.grad(log_prob))(w_fin)
        eigvals, eigvecs = jnp.linalg.eigh(H_m)
        eigvals = jnp.maximum(eigvals, 0.5)
        H_m = (eigvecs * eigvals[None, :]) @ eigvecs.T
        return w_fin, lp_m, g_m, H_m

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.diag(H_map)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": f"poisson_glmm_{n_data // 1000}k_d{dim}",
        "label": f"Poisson GLMM ({n_data // 1000}k, d={dim})",
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": log_prob_batch,
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.14,
        "L_hmc": 16,
        "L_draft": 16,
        "disp_scale": 1.2,
        "is_main_target": True,
    }


def build_nonlinear_mlp_target(n_data: int = 50_000, n_in: int = 4, n_hid: int = 8, seed: int = 2025) -> dict[str, Any]:
    """Nonlinear Residual Bayesian MLP Regression (N=50,000, d=52): non-convex failure control."""
    dim = n_in + n_in * n_hid + n_hid + n_hid  # 4 + 32 + 8 + 8 = 52
    rng = np.random.default_rng(seed)
    X_np = rng.standard_normal((n_data, n_in)).astype(np.float32) * 0.7
    signs_np = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)
    w_true = rng.normal(0.0, 0.35, size=(dim,)).astype(np.float32)

    X = jnp.asarray(X_np)
    signs = jnp.asarray(signs_np)

    def forward(w: jnp.ndarray) -> jnp.ndarray:
        w_lin = w[:n_in]
        W1 = w[n_in : n_in + n_in * n_hid].reshape(n_in, n_hid)
        b1 = w[n_in + n_in * n_hid : n_in + n_in * n_hid + n_hid]
        a_raw = w[n_in + n_in * n_hid + n_hid :]
        a = signs * jax.nn.softplus(a_raw) * 0.35
        h = jnp.tanh(X @ W1 + b1[None, :])
        return X @ w_lin + h @ a

    y_clean = np.asarray(forward(jnp.asarray(w_true)))
    sigma = 0.6
    y_np = (y_clean + rng.normal(0.0, sigma, size=n_data)).astype(np.float32)
    y = jnp.asarray(y_np)

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        pred = forward(w)
        resid = (y - pred) / sigma
        ll = -0.5 * jnp.sum(resid * resid)
        prior = -0.5 * jnp.sum(w * w) / 0.25
        return ll + prior

    @jax.jit
    def fit_laplace():
        vg = jax.value_and_grad(log_prob)
        w = jnp.zeros(dim, dtype=jnp.float32)
        m = jnp.zeros_like(w)
        v = jnp.zeros_like(w)

        def step(carry, t):
            wc, mc, vc = carry
            _, g = vg(wc)
            mc = 0.9 * mc + 0.1 * g
            vc = 0.999 * vc + 0.001 * (g * g)
            mh = mc / (1.0 - 0.9**t)
            vh = vc / (1.0 - 0.999**t)
            wc = wc + 0.02 * mh / (jnp.sqrt(vh) + 1e-8)
            return (wc, mc, vc), None

        (w_fin, _, _), _ = jax.lax.scan(step, (w, m, v), jnp.arange(1, 201, dtype=jnp.float32))
        lp_m, g_m = vg(w_fin)
        H_m = -jax.jacfwd(jax.grad(log_prob))(w_fin)
        ev, evec = jnp.linalg.eigh(H_m)
        ev = jnp.maximum(ev, 4.0)
        H_m = (evec * ev[None, :]) @ evec.T
        return w_fin, lp_m, g_m, H_m

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.diag(H_map)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": f"nonlinear_mlp_{n_data // 1000}k_d{dim}",
        "label": f"Nonlinear MLP ({n_data // 1000}k, d={dim})",
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": jax.vmap(log_prob),
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.12,
        "L_hmc": 16,
        "L_draft": 16,
        "disp_scale": 1.0,
        "is_main_target": False,
    }


def build_eight_schools_ncp_target() -> dict[str, Any]:
    """Classic posteriordb Non-Centered 8-Schools Hierarchical Funnel (N=8, d=10, ZERO clipping)."""
    y = jnp.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=jnp.float32)
    sigma = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=jnp.float32)
    dim = 10

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        return eight_schools_ncp_log_prob(w, y=y, sigma=sigma)

    @jax.jit
    def fit_laplace():
        vg = jax.value_and_grad(log_prob)
        w = jnp.array([4.0, 1.2] + [0.0] * 8, dtype=jnp.float32)
        m = jnp.zeros_like(w)
        v = jnp.zeros_like(w)

        def step(carry, t):
            wc, mc, vc = carry
            _, g = vg(wc)
            mc = 0.9 * mc + 0.1 * g
            vc = 0.999 * vc + 0.001 * (g * g)
            mh = mc / (1.0 - 0.9**t)
            vh = vc / (1.0 - 0.999**t)
            wc = wc + 0.04 * mh / (jnp.sqrt(vh) + 1e-8)
            return (wc, mc, vc), None

        (w_fin, _, _), _ = jax.lax.scan(step, (w, m, v), jnp.arange(1, 251, dtype=jnp.float32))
        lp_m, g_m = vg(w_fin)
        H_m = -jax.jacfwd(jax.grad(log_prob))(w_fin)
        eigvals, eigvecs = jnp.linalg.eigh(H_m)
        eigvals = jnp.maximum(eigvals, 0.25)
        H_m = (eigvecs * eigvals[None, :]) @ eigvecs.T
        return w_fin, lp_m, g_m, H_m

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = _time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.diag(H_map)
    surr_lp, surr_grad = _make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    return {
        "name": "eight_schools_ncp",
        "label": "8-Schools NCP (N=8, d=10)",
        "n_data": 8,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": jax.vmap(log_prob),
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "eps": 0.22,
        "L_hmc": 12,
        "L_draft": 12,
        "disp_scale": 0.5,
        "nuts_target_accept": 0.90,
        "is_main_target": False,
    }


# =============================================================================
# Roofline Microbenchmark (Standalone Dispatch Reference)
# =============================================================================


def run_roofline(target: dict[str, Any], batch_sizes=(1, 3, 7, 15, 16, 31, 32, 63, 64, 127)) -> dict[str, Any]:
    dim = target["dim"]
    lp_fn = target["log_prob"]
    lp_batch_fn = target["log_prob_batch"]
    vg_fn = target["val_and_grad"]
    w0 = target["w_map"]
    out = {}
    for B in batch_sizes:
        W = w0[None, :] + 0.01 * jax.random.normal(jax.random.PRNGKey(B), (B, dim), dtype=jnp.float32)
        lp_b = jax.jit(lp_fn if B == 1 else lp_batch_fn)
        vg_b = jax.jit(jax.vmap(vg_fn))
        w_in = W[0] if B == 1 else W
        _ = lp_b(w_in).block_until_ready()
        lo, go = vg_b(W)
        go.block_until_ready()

        n_it = 40
        t0 = time.perf_counter()
        for _ in range(n_it):
            o = lp_b(w_in)
        o.block_until_ready()
        lp_ms = (time.perf_counter() - t0) * 1000.0 / n_it

        t0 = time.perf_counter()
        for _ in range(n_it):
            lo, go = vg_b(W)
        go.block_until_ready()
        vg_ms = (time.perf_counter() - t0) * 1000.0 / n_it

        out[str(B)] = {
            "B": B,
            "lp_ms": round(lp_ms, 5),
            "vg_ms": round(vg_ms, 5),
            "lp_us_per_eval": round(lp_ms * 1000.0 / B, 3),
            "vg_us_per_eval": round(vg_ms * 1000.0 / B, 3),
        }
    base_lp = out["1"]["lp_ms"]
    base_vg = out["1"]["vg_ms"]
    for B in batch_sizes:
        out[str(B)]["lp_efficiency"] = round((B * base_lp) / max(out[str(B)]["lp_ms"], 1e-9), 2)
        out[str(B)]["vg_efficiency"] = round((B * base_vg) / max(out[str(B)]["vg_ms"], 1e-9), 2)
    return out


# =============================================================================
# Multi-Chain Benchmark Runners (Dispersed Starts, In-Kernel PRNG, Fair Tuning)
# =============================================================================


def run_blackjax_nuts_multichain(
    target: dict[str, Any],
    init_states: list[jnp.ndarray],
    n_warmup: int,
    n_samples: int,
    seed_base: int = 100,
    max_num_doublings: int = 8,
) -> dict[str, Any]:
    """Preconditioned BlackJAX NUTS with timed dual-averaging tuning & full diagnostic logging."""
    import blackjax

    log_prob = target["log_prob"]
    w0 = target["w_map"]
    inv_mass = target["inv_mass_diag"]
    n_chains = len(init_states)
    n_total = n_warmup + n_samples

    target_accept = float(target.get("nuts_target_accept", 0.80))
    da_init, da_update, da_final = blackjax.adaptation.step_size.dual_averaging_adaptation(target=target_accept)

    @jax.jit
    def tune_step_size(key):
        da_st = da_init(jnp.asarray(target["eps"], dtype=jnp.float32))
        nuts_st = blackjax.nuts.init(w0, log_prob)
        keys = jax.random.split(key, 200)

        def step(carry, k):
            nst, dst = carry
            ss = jnp.exp(dst.log_step_size)
            kernel = blackjax.nuts.build_kernel()
            nst, info = kernel(k, nst, log_prob, ss, inv_mass, max_num_doublings=max_num_doublings)
            dst = da_update(dst, info.acceptance_rate)
            return (nst, dst), None

        (_, dst_fin), _ = jax.lax.scan(step, (nuts_st, da_st), keys)
        return da_final(dst_fin)

    t0 = time.perf_counter()
    ss_c = tune_step_size(jax.random.PRNGKey(seed_base))
    ss_c.block_until_ready()
    tune_cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ss_w = tune_step_size(jax.random.PRNGKey(seed_base))
    ss_w.block_until_ready()
    tune_warm_ms = (time.perf_counter() - t1) * 1000.0

    step_size = float(np.clip(float(ss_w), 0.01, 0.8))
    nuts = blackjax.nuts(
        log_prob,
        step_size=step_size,
        inverse_mass_matrix=inv_mass,
        max_num_doublings=max_num_doublings,
    )
    max_steps_cap = (1 << max_num_doublings) - 1

    @jax.jit
    def run_one(init_pos, key):
        st0 = nuts.init(init_pos)
        keys = jax.random.split(key, n_total)

        def step(st, k):
            st, info = nuts.step(k, st)
            return st, (st.position, info.acceptance_rate, info.num_integration_steps, info.is_divergent)

        _, (pos, acc, n_leap, divs) = jax.lax.scan(step, st0, keys)
        return (
            pos[n_warmup:],
            acc,
            n_leap,
            divs,
            jnp.mean(acc[n_warmup:]),
            jnp.sum(n_leap),
            jnp.sum(divs[n_warmup:]),
            jnp.mean((n_leap[n_warmup:] >= max_steps_cap).astype(jnp.float32)),
        )

    t_comp = time.perf_counter()
    p_c, _, _, _, _, _, _, _ = run_one(init_states[0], jax.random.PRNGKey(seed_base + 999))
    p_c.block_until_ready()
    compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0

    chains, times, accs, grads, divs_list, cap_list = [], [], [], [], [], []
    acc_full_list, div_full_list, leap_full_list = [], [], []
    for c in range(n_chains):
        k = jax.random.PRNGKey(seed_base + 10 + c)
        t0 = time.perf_counter()
        pos, acc_full, leap_full, div_full, acc, n_g, n_div, cap_frac = run_one(init_states[c], k)
        pos.block_until_ready()
        times.append(time.perf_counter() - t0)
        chains.append(np.asarray(pos, dtype=np.float32))
        acc_full_list.append(np.asarray(acc_full, dtype=np.float32))
        leap_full_list.append(np.asarray(leap_full, dtype=np.int16))
        div_full_list.append(np.asarray(div_full, dtype=np.bool_))
        accs.append(float(acc))
        grads.append(int(n_g))
        divs_list.append(int(n_div))
        cap_list.append(float(cap_frac))

    return {
        "chains": np.stack(chains, axis=0),
        "accept_probs_full": np.stack(acc_full_list, axis=0),
        "leapfrog_steps_full": np.stack(leap_full_list, axis=0),
        "divergences_full": np.stack(div_full_list, axis=0),
        "times_s": times,
        "accept_rates": accs,
        "accept_rate": float(np.mean(accs)),
        "exact_grads": float(np.mean(grads)),
        "exact_batches": float(np.mean(grads)),
        "steps_per_batch": 1.0,
        "tuned_step_size": round(step_size, 5),
        "tune_cold_ms": round(tune_cold_ms, 2),
        "tune_warm_ms": round(tune_warm_ms, 2),
        "compile_cold_ms": round(compile_cold_ms, 2),
        "n_divergences_total": int(sum(divs_list)),
        "max_treedepth_frac": round(float(np.mean(cap_list)), 4),
        "mean_leapfrog_steps": round(float(np.mean(grads)) / float(n_total), 2),
    }


def run_blackjax_hmc_multichain(
    target: dict[str, Any],
    init_states: list[jnp.ndarray],
    n_warmup: int,
    n_samples: int,
    seed_base: int = 200,
) -> dict[str, Any]:
    """Tuned BlackJAX Exact HMC (dual-averaging pilot at L=8, step-size clip [0.01, 0.55], heuristic L).

    Sets integration length via the heuristic rule L = clip(round(1.9 / step_size), 5, 24)
    to target integration time T ~ 1.9 (near pi/2) and avoid 2*pi harmonic resonance
    (Neal 2011), without an exhaustive (L, step_size) ESS/s grid search.
    """
    import blackjax

    log_prob = target["log_prob"]
    w0 = target["w_map"]
    inv_mass = target["inv_mass_diag"]
    L_pilot = 8
    n_chains = len(init_states)
    n_total = n_warmup + n_samples

    da_init, da_update, da_final = blackjax.adaptation.step_size.dual_averaging_adaptation(target=0.70)

    @jax.jit
    def tune_hmc(key):
        da_st = da_init(jnp.asarray(target["eps"], dtype=jnp.float32))
        hmc_st = blackjax.hmc.init(w0, log_prob)
        keys = jax.random.split(key, 150)

        def step(carry, k):
            hst, dst = carry
            ss = jnp.exp(dst.log_step_size)
            kernel = blackjax.hmc.build_kernel()
            hst, info = kernel(k, hst, log_prob, ss, inv_mass, num_integration_steps=L_pilot)
            dst = da_update(dst, info.acceptance_rate)
            return (hst, dst), None

        (_, dst_fin), _ = jax.lax.scan(step, (hmc_st, da_st), keys)
        return da_final(dst_fin)

    t0 = time.perf_counter()
    ss_c = tune_hmc(jax.random.PRNGKey(seed_base))
    ss_c.block_until_ready()
    tune_cold_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    ss_w = tune_hmc(jax.random.PRNGKey(seed_base))
    ss_w.block_until_ready()
    tune_warm_ms = (time.perf_counter() - t1) * 1000.0

    step_size = float(np.clip(float(ss_w), 0.01, 0.55))
    L = int(np.clip(round(1.9 / step_size), 5, 24))
    hmc_kernel = blackjax.hmc.build_kernel()
    ss_base = jnp.asarray(step_size, dtype=jnp.float32)

    @jax.jit
    def run_one(init_pos, key):
        st0 = blackjax.hmc.init(init_pos, log_prob)
        keys = jax.random.split(key, n_total)

        def step(st, k):
            k_jit, k_hmc = jax.random.split(k)
            # +/-15% step-size jitter eliminates pi / 2*pi harmonic resonance (Neal 2011)
            ss_t = ss_base * jax.random.uniform(k_jit, (), dtype=jnp.float32, minval=0.85, maxval=1.15)
            st, info = hmc_kernel(k_hmc, st, log_prob, ss_t, inv_mass, num_integration_steps=L)
            return st, (st.position, info.is_accepted, info.is_divergent)

        _, (pos, acc, divs) = jax.lax.scan(step, st0, keys)
        return pos[n_warmup:], acc, divs, jnp.mean(acc[n_warmup:]), jnp.sum(divs[n_warmup:])

    t_comp = time.perf_counter()
    p_c, _, _, _, _ = run_one(init_states[0], jax.random.PRNGKey(seed_base + 999))
    p_c.block_until_ready()
    compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0

    chains, times, accs, divs_list = [], [], [], []
    acc_full_list, div_full_list = [], []
    for c in range(n_chains):
        k = jax.random.PRNGKey(seed_base + 10 + c)
        t0 = time.perf_counter()
        pos, acc_full, div_full, acc, n_div = run_one(init_states[c], k)
        pos.block_until_ready()
        times.append(time.perf_counter() - t0)
        chains.append(np.asarray(pos, dtype=np.float32))
        acc_full_list.append(np.asarray(acc_full, dtype=np.bool_))
        div_full_list.append(np.asarray(div_full, dtype=np.bool_))
        accs.append(float(acc))
        divs_list.append(int(n_div))

    n_grad = n_total * L
    return {
        "chains": np.stack(chains, axis=0),
        "accept_flags_full": np.stack(acc_full_list, axis=0),
        "divergences_full": np.stack(div_full_list, axis=0),
        "times_s": times,
        "accept_rates": accs,
        "accept_rate": float(np.mean(accs)),
        "exact_grads": float(n_grad),
        "exact_batches": float(n_grad),
        "steps_per_batch": 1.0,
        "tuned_step_size": round(step_size, 5),
        "tune_cold_ms": round(tune_cold_ms, 2),
        "tune_warm_ms": round(tune_warm_ms, 2),
        "compile_cold_ms": round(compile_cold_ms, 2),
        "n_divergences_total": int(sum(divs_list)),
        "max_treedepth_frac": None,
        "mean_leapfrog_steps": float(L),
    }


def _compare_all_chains_vs_serial(
    ser_full: np.ndarray,
    ser_accs: np.ndarray,
    cand_full: np.ndarray,
    cand_accs: np.ndarray,
) -> dict[str, Any]:
    """Audit all chains across all steps (warmup + sampling) for position diffs and flag flips."""
    n_chains, n_total, _ = ser_full.shape
    abs_diffs = np.max(np.abs(ser_full - cand_full), axis=2).astype(np.float32)  # (C, T)
    flips = ser_accs != cand_accs  # (C, T)

    first_diff = []
    first_flip = []
    flips_per_chain = []
    for c in range(n_chains):
        d_idx = np.flatnonzero(abs_diffs[c] > 0.0)
        f_idx = np.flatnonzero(flips[c])
        first_diff.append(int(d_idx[0]) if d_idx.size > 0 else -1)
        first_flip.append(int(f_idx[0]) if f_idx.size > 0 else -1)
        flips_per_chain.append(int(f_idx.size))

    valid_diffs = [x for x in first_diff if x >= 0]
    valid_flips = [x for x in first_flip if x >= 0]
    return {
        "gpu_max_diff_vs_serial": float(np.max(abs_diffs)),
        "gpu_flag_flips_total": int(np.sum(flips)),
        "gpu_flag_flips_per_chain": flips_per_chain,
        "gpu_first_diff_step_per_chain": first_diff,
        "gpu_first_flip_step_per_chain": first_flip,
        "gpu_first_diff_step_min": int(min(valid_diffs)) if valid_diffs else -1,
        "gpu_first_flip_step_min": int(min(valid_flips)) if valid_flips else -1,
        "max_abs_diff_full": abs_diffs,
    }


def run_surrogate_family_multichain(
    target: dict[str, Any],
    init_states: list[jnp.ndarray],
    surr_lp: Callable,
    surr_grad: Callable,
    n_warmup: int,
    n_samples: int,
    K_linear: int = 8,
    D_tree: int = 5,
    seed_base: int = 300,
    run_serial: bool = True,
    run_da: bool = True,
    run_linear: bool = True,
    run_tree: bool = True,
) -> dict[str, Any]:
    """Run Serial Surrogate, DA-HMC, Linear-Lookahead, and Binary-Tree with in-kernel PRNG."""
    lp = target["log_prob"]
    lp_batch = target["log_prob_batch"]
    inv_m = target["inv_mass_diag"]
    eps = target["eps"]
    L_draft = target["L_draft"]
    n_chains = len(init_states)
    n_total = n_warmup + n_samples

    keys = [jax.random.PRNGKey(seed_base + c) for c in range(n_chains)]
    comp_key = jax.random.PRNGKey(seed_base + 999)
    results: dict[str, Any] = {}

    ser_full_list, ser_acc_list = [], []
    if run_serial:
        fn = make_serial_surrogate_hmc(lp, surr_grad, inv_m, eps, L_draft, n_total)
        t_comp = time.perf_counter()
        fn(init_states[0], comp_key)[0].block_until_ready()
        compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0
        chains, times, accs = [], [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac = fn(init_states[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            ch_np = np.asarray(ch, dtype=np.float32)
            ac_np = np.asarray(ac, dtype=np.bool_)
            ser_full_list.append(ch_np)
            ser_acc_list.append(ac_np)
            chains.append(ch_np[n_warmup:])
            accs.append(float(np.mean(ac_np[n_warmup:])))
        results["serial_surr_hmc"] = {
            "chains": np.stack(chains, axis=0),
            "accept_flags_full": np.stack(ser_acc_list, axis=0),
            "times_s": times,
            "accept_rates": accs,
            "accept_rate": float(np.mean(accs)),
            "exact_grads": 0.0,
            "exact_batches": float(n_total),
            "steps_per_batch": 1.0,
            "tuned_step_size": eps,
            "tune_cold_ms": 0.0,
            "tune_warm_ms": 0.0,
            "compile_cold_ms": round(compile_cold_ms, 2),
            "n_divergences_total": None,
            "max_treedepth_frac": None,
            "mean_leapfrog_steps": float(L_draft),
        }

    if run_da:
        fn = make_delayed_acceptance_hmc(lp, surr_lp, surr_grad, inv_m, eps, L_draft, n_total)
        t_comp = time.perf_counter()
        fn(init_states[0], comp_key)[0].block_until_ready()
        compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0
        chains, times, accs, s1s, acc_full_list = [], [], [], [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, s1 = fn(init_states[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            ac_np = np.asarray(ac, dtype=np.bool_)
            acc_full_list.append(ac_np)
            chains.append(np.asarray(ch[n_warmup:], dtype=np.float32))
            accs.append(float(np.mean(ac_np[n_warmup:])))
            s1s.append(float(jnp.sum(s1)))
        results["delayed_acc_hmc"] = {
            "chains": np.stack(chains, axis=0),
            "accept_flags_full": np.stack(acc_full_list, axis=0),
            "times_s": times,
            "accept_rates": accs,
            "accept_rate": float(np.mean(accs)),
            "exact_grads": 0.0,
            "exact_batches": float(np.mean(s1s)),
            "steps_per_batch": float(n_total) / max(float(np.mean(s1s)), 1.0),
            "tuned_step_size": eps,
            "tune_cold_ms": 0.0,
            "tune_warm_ms": 0.0,
            "compile_cold_ms": round(compile_cold_ms, 2),
            "n_divergences_total": None,
            "max_treedepth_frac": None,
            "mean_leapfrog_steps": float(L_draft),
        }

    if run_linear:
        fn = make_speculative_linear_hmc(
            lp, surr_lp, surr_grad, inv_m, eps, L_draft, K_linear, n_total, n_warmup=n_warmup, log_prob_batch=lp_batch
        )
        t_comp = time.perf_counter()
        fn(init_states[0], comp_key)[0].block_until_ready()
        compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0
        chains, times, accs, batches = [], [], [], []
        full_list, acc_full_list, match_full_list = [], [], []
        post_spb_list, q_all_list, q_full_list = [], [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, nb, st_tup = fn(init_states[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            ch_np = np.asarray(ch, dtype=np.float32)
            ac_np = np.asarray(ac, dtype=np.bool_)
            full_list.append(ch_np)
            acc_full_list.append(ac_np)
            chains.append(ch_np[n_warmup:])
            accs.append(float(np.mean(ac_np[n_warmup:])))
            batches.append(int(nb))
            pb, ps_sum, _, pm, pc, fpm, mh = [np.asarray(x) for x in st_tup]
            match_full_list.append(mh.astype(np.bool_))
            post_spb_list.append(float(ps_sum) / max(float(pb), 1.0))
            q_all_list.append(float(pm) / max(float(pc), 1.0))
            q_full_list.append(float(fpm) / max(float(ps_sum), 1.0))
        mb = float(np.mean(batches))
        entry = {
            "chains": np.stack(chains, axis=0),
            "accept_flags_full": np.stack(acc_full_list, axis=0),
            "match_flags_full": np.stack(match_full_list, axis=0),
            "times_s": times,
            "accept_rates": accs,
            "accept_rate": float(np.mean(accs)),
            "exact_grads": 0.0,
            "exact_batches": mb,
            "steps_per_batch": float(n_total) / max(mb, 1.0),
            "post_steps_per_batch_mean": float(np.mean(post_spb_list)),
            "post_steps_per_batch_sd": float(np.std(post_spb_list, ddof=1)) if n_chains > 1 else 0.0,
            "q_match_post": float(np.mean(q_all_list)),
            "q_match_full_window": float(np.mean(q_full_list)),
            "tuned_step_size": eps,
            "tune_cold_ms": 0.0,
            "tune_warm_ms": 0.0,
            "compile_cold_ms": round(compile_cold_ms, 2),
            "n_divergences_total": None,
            "max_treedepth_frac": None,
            "mean_leapfrog_steps": float(L_draft),
        }
        if run_serial:
            entry.update(
                _compare_all_chains_vs_serial(
                    np.stack(ser_full_list, axis=0),
                    np.stack(ser_acc_list, axis=0),
                    np.stack(full_list, axis=0),
                    np.stack(acc_full_list, axis=0),
                )
            )
        results[f"spec_linear_K{K_linear}"] = entry

    if run_tree:
        fn = make_speculative_binary_tree_hmc(
            lp, surr_grad, inv_m, eps, L_draft, D_tree, n_total, log_prob_batch=lp_batch
        )
        t_comp = time.perf_counter()
        fn(init_states[0], comp_key)[0].block_until_ready()
        compile_cold_ms = (time.perf_counter() - t_comp) * 1000.0
        chains, times, accs, batches = [], [], [], []
        full_list, acc_full_list = [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, nb = fn(init_states[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            ch_np = np.asarray(ch, dtype=np.float32)
            ac_np = np.asarray(ac, dtype=np.bool_)
            full_list.append(ch_np)
            acc_full_list.append(ac_np)
            chains.append(ch_np[n_warmup:])
            accs.append(float(np.mean(ac_np[n_warmup:])))
            batches.append(int(nb))
        mb = float(np.mean(batches))
        entry = {
            "chains": np.stack(chains, axis=0),
            "accept_flags_full": np.stack(acc_full_list, axis=0),
            "times_s": times,
            "accept_rates": accs,
            "accept_rate": float(np.mean(accs)),
            "exact_grads": 0.0,
            "exact_batches": mb,
            "steps_per_batch": float(n_total) / max(mb, 1.0),
            "tuned_step_size": eps,
            "tune_cold_ms": 0.0,
            "tune_warm_ms": 0.0,
            "compile_cold_ms": round(compile_cold_ms, 2),
            "n_divergences_total": None,
            "max_treedepth_frac": None,
            "mean_leapfrog_steps": float(L_draft),
        }
        if run_serial:
            entry.update(
                _compare_all_chains_vs_serial(
                    np.stack(ser_full_list, axis=0),
                    np.stack(ser_acc_list, axis=0),
                    np.stack(full_list, axis=0),
                    np.stack(acc_full_list, axis=0),
                )
            )
        results[f"spec_tree_D{D_tree}"] = entry

    return results


def summarize_method(
    raw: dict[str, Any],
    ref_stats: dict[str, Any] | None,
    hmc_wall: float,
    surr_wall: float,
    nuts_wall: float,
    phase1_warm_ms: float,
    phase1_cold_ms: float = 0.0,
) -> dict[str, Any]:
    st = compute_multichain_diagnostics(
        raw["chains"],
        ref_mean=ref_stats["mean"] if ref_stats is not None else None,
        ref_std=ref_stats["std"] if ref_stats is not None else None,
        ref_ess=ref_stats["mean_ess_dim"] if ref_stats is not None else None,
    )
    t_arr = np.asarray(raw["times_s"], dtype=np.float64)
    t_mean = float(np.mean(t_arr))
    t_sd = float(np.std(t_arr, ddof=1)) if len(t_arr) > 1 else 0.0
    total_chain_s = float(np.sum(t_arr))
    tune_warm_ms = float(raw.get("tune_warm_ms", 0.0))
    tune_cold_ms = float(raw.get("tune_cold_ms", 0.0))
    compile_cold_ms = float(raw.get("compile_cold_ms", 0.0))
    total_4chain_warm_s = (float(phase1_warm_ms) + tune_warm_ms) / 1000.0 + total_chain_s
    # Cold end-to-end total: cold Phase-1 + cold tuning + cold sampler compile call + remaining 3 warm chains
    # (note compile_cold_ms includes one full compiled execution, so add remaining 3 chains for an exact 4-chain cold total)
    rem_chains_s = float(np.sum(t_arr[1:])) if len(t_arr) > 1 else 0.0
    total_4chain_cold_s = (float(phase1_cold_ms) + tune_cold_ms + compile_cold_ms) / 1000.0 + rem_chains_s

    # Multi-chain bulk/tail ESS per second of total 4-chain sampling wall time
    bulk_ess_min_s = st["bulk_ess_min"] / max(total_chain_s, 1e-9)
    tail_ess_min_s = st["tail_ess_min"] / max(total_chain_s, 1e-9)
    bulk_ess_med_s = st["bulk_ess_median"] / max(total_chain_s, 1e-9)

    rhat_max_out = round(st["rhat_max"], 4) if np.isfinite(st["rhat_max"]) else 999.0
    rhat_med_out = round(st["rhat_median"], 4) if np.isfinite(st["rhat_median"]) else 999.0

    n_div = raw.get("n_divergences_total", None)
    max_td = raw.get("max_treedepth_frac", None)
    has_ref = ref_stats is not None

    return {
        "wall_time_s_mean": round(t_mean, 5),
        "wall_time_s_sd": round(t_sd, 5),
        "wall_times_per_chain_s": [round(float(x), 5) for x in t_arr],
        "total_4chain_warm_s": round(total_4chain_warm_s, 5),
        "total_4chain_cold_s": round(total_4chain_cold_s, 5),
        "tune_warm_ms": round(tune_warm_ms, 2),
        "tune_cold_ms": round(tune_cold_ms, 2),
        "compile_cold_ms": round(compile_cold_ms, 2),
        "tuned_step_size": round(float(raw.get("tuned_step_size", 0.0)), 5),
        "n_divergences_total": int(n_div) if n_div is not None else None,
        "max_treedepth_frac": round(float(max_td), 4) if max_td is not None else None,
        "mean_leapfrog_steps": round(float(raw.get("mean_leapfrog_steps", 0.0)), 2),
        "accept_rate": round(raw["accept_rate"], 4),
        "accept_rates_per_chain": [round(float(x), 4) for x in raw.get("accept_rates", [])],
        "exact_grads": round(raw["exact_grads"], 1),
        "exact_batches": round(raw["exact_batches"], 1),
        "steps_per_batch": round(raw["steps_per_batch"], 3),
        "bulk_ess_min": round(st["bulk_ess_min"], 1),
        "tail_ess_min": round(st["tail_ess_min"], 1),
        "bulk_ess_median": round(st["bulk_ess_median"], 1),
        "mean_ess_min": round(st["mean_ess_min"], 1),
        "bulk_ess_min_per_s": round(bulk_ess_min_s, 2),
        "tail_ess_min_per_s": round(tail_ess_min_s, 2),
        "bulk_ess_med_per_s": round(bulk_ess_med_s, 2),
        "rhat_max": rhat_max_out,
        "rhat_median": rhat_med_out,
        "converged": bool(st["converged"]),
        "ztest_max_abs_z": round(float(st["ztest_max_abs_z"]), 3) if has_ref else None,
        "ztest_mean_abs_z": round(float(st["ztest_mean_abs_z"]), 3) if has_ref else None,
        "ztest_frac_lt_2_5": round(float(st["ztest_frac_lt_2_5"]), 3) if has_ref else None,
        "median_rel_std_err": round(float(st["median_rel_std_err"]), 4) if has_ref else None,
        "ztest_pass": bool(st["ztest_pass"]) if has_ref else None,
        "wall_speedup_vs_hmc": round(hmc_wall / max(t_mean, 1e-9), 2),
        "wall_speedup_vs_surr": round(surr_wall / max(t_mean, 1e-9), 2),
        "wall_speedup_vs_nuts": round(nuts_wall / max(t_mean, 1e-9), 2),
        "gpu_max_diff_vs_serial": float(raw.get("gpu_max_diff_vs_serial", -1.0)),
        "gpu_flag_flips_total": int(raw.get("gpu_flag_flips_total", -1)),
        "gpu_flag_flips_per_chain": raw.get("gpu_flag_flips_per_chain", []),
        "gpu_first_diff_step_per_chain": raw.get("gpu_first_diff_step_per_chain", []),
        "gpu_first_flip_step_per_chain": raw.get("gpu_first_flip_step_per_chain", []),
        "gpu_first_diff_step_min": int(raw.get("gpu_first_diff_step_min", -1)),
        "gpu_first_flip_step_min": int(raw.get("gpu_first_flip_step_min", -1)),
    }


# =============================================================================
# Depth D & Linear K Scaling Study (With End-to-End Batch Latency)
# =============================================================================


def run_depth_and_k_scaling(
    target: dict[str, Any], n_warmup: int = 200, n_samples: int = 1000, n_chains: int = 3
) -> dict[str, Any]:
    lp = target["log_prob"]
    lp_batch = target["log_prob_batch"]
    slp = target["surr_lp"]
    sgr = target["surr_grad"]
    inv_m = target["inv_mass_diag"]
    eps = target["eps"]
    L_draft = target["L_draft"]
    n_total = n_warmup + n_samples

    inits = _make_dispersed_inits(target["w_map"], inv_m, n_chains, seed=810, scale=target["disp_scale"])
    keys = [jax.random.PRNGKey(800 + c) for c in range(n_chains)]
    comp_key = jax.random.PRNGKey(899)

    ser_fn = make_serial_surrogate_hmc(lp, sgr, inv_m, eps, L_draft, n_total)
    ser_fn(inits[0], comp_key)[0].block_until_ready()
    ser_times = []
    for c in range(n_chains):
        t0 = time.perf_counter()
        ch, _ = ser_fn(inits[c], keys[c])
        ch.block_until_ready()
        ser_times.append(time.perf_counter() - t0)
    ser_wall = float(np.mean(ser_times))

    tree_rows = []
    for D in [2, 3, 4, 5, 6, 7]:
        fn = make_speculative_binary_tree_hmc(lp, sgr, inv_m, eps, L_draft, D, n_total, log_prob_batch=lp_batch)
        fn(inits[0], comp_key)[0].block_until_ready()
        times, accs, chains, batches = [], [], [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, nb = fn(inits[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            accs.append(float(jnp.mean(ac[n_warmup:])))
            chains.append(np.asarray(ch[n_warmup:]))
            batches.append(int(nb))
        tm = float(np.mean(times))
        mb = float(np.mean(batches))
        st = compute_multichain_diagnostics(np.stack(chains, axis=0))
        rhat_out = round(st["rhat_max"], 4) if np.isfinite(st["rhat_max"]) else 999.0
        tree_rows.append({
            "family": "Binary-Tree",
            "param": D,
            "batch_size": (1 << D) - 1,
            "wall_time_s": round(tm, 5),
            "wall_time_sd": round(float(np.std(times, ddof=1)), 5),
            "batch_ms_e2e": round((tm * 1000.0) / max(mb, 1.0), 4),
            "steps_per_batch": round(n_total / max(mb, 1.0), 3),
            "steps_per_s": round(n_total / max(tm, 1e-9), 1),
            "speedup_vs_serial_surr": round(ser_wall / max(tm, 1e-9), 2),
            "accept_rate": round(float(np.mean(accs)), 4),
            "rhat_max": rhat_out,
            "bulk_ess_min": round(st["bulk_ess_min"], 1),
            "tail_ess_min": round(st["tail_ess_min"], 1),
            "converged": bool(st["converged"]),
            "bulk_ess_min_per_s": round(st["bulk_ess_min"] / max(float(np.sum(times)), 1e-9), 1),
        })

    lin_rows = []
    for K in [4, 8, 16, 32]:
        fn = make_speculative_linear_hmc(
            lp, slp, sgr, inv_m, eps, L_draft, K, n_total, n_warmup=n_warmup, log_prob_batch=lp_batch
        )
        fn(inits[0], comp_key)[0].block_until_ready()
        times, accs, batches, chains, q_all_list, q_full_list = [], [], [], [], [], []
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, nb, st_tup = fn(inits[c], keys[c])
            ch.block_until_ready()
            times.append(time.perf_counter() - t0)
            accs.append(float(jnp.mean(ac[n_warmup:])))
            batches.append(int(nb))
            chains.append(np.asarray(ch[n_warmup:]))
            _, ps_sum, _, pm, pc, fpm, _ = [np.asarray(x) for x in st_tup]
            q_all_list.append(float(pm) / max(float(pc), 1.0))
            q_full_list.append(float(fpm) / max(float(ps_sum), 1.0))
        tm = float(np.mean(times))
        mb = float(np.mean(batches))
        st = compute_multichain_diagnostics(np.stack(chains, axis=0))
        rhat_out = round(st["rhat_max"], 4) if np.isfinite(st["rhat_max"]) else 999.0
        lin_rows.append({
            "family": "Linear-Lookahead",
            "param": K,
            "batch_size": K,
            "wall_time_s": round(tm, 5),
            "wall_time_sd": round(float(np.std(times, ddof=1)), 5),
            "batch_ms_e2e": round((tm * 1000.0) / max(mb, 1.0), 4),
            "steps_per_batch": round(n_total / max(mb, 1.0), 3),
            "steps_per_s": round(n_total / max(tm, 1e-9), 1),
            "speedup_vs_serial_surr": round(ser_wall / max(tm, 1e-9), 2),
            "accept_rate": round(float(np.mean(accs)), 4),
            "q_match_post": round(float(np.mean(q_all_list)), 4),
            "q_match_full_window": round(float(np.mean(q_full_list)), 4),
            "rhat_max": rhat_out,
            "bulk_ess_min": round(st["bulk_ess_min"], 1),
            "tail_ess_min": round(st["tail_ess_min"], 1),
            "converged": bool(st["converged"]),
            "bulk_ess_min_per_s": round(st["bulk_ess_min"] / max(float(np.sum(times)), 1e-9), 1),
        })

    return {
        "serial_surr_wall_s": round(ser_wall, 5),
        "serial_step_ms_e2e": round((ser_wall * 1000.0) / n_total, 4),
        "binary_tree": tree_rows,
        "linear": lin_rows,
    }


# =============================================================================
# Surrogate-Quality Stress Test (Matched Prefix Survival + Held-Out Cost Model)
# =============================================================================


def run_surrogate_stress_test(
    target: dict[str, Any], n_warmup: int = 200, n_samples: int = 1000, n_chains: int = 3
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, np.ndarray]]:
    """Degrade surrogate across 8 perturbations bracketing the crossover tightly.

    Measures exact post-warmup prefix survival S_j and committed steps/batch
    using identical batch-weighted pooling sum_c X_c / sum_c B_c on both sides
    of Theorem 2(1)'s identity 1 + sum S_j, while also retaining unweighted
    per-chain mean +/- SD and exporting per-chain B_c, X_c, prefix counts, and
    compact acceptance/agreement flags. Validates baseline eta=0 batch-cost
    transfer conditional on measured held-out agreement.
    """
    lp = target["log_prob"]
    lp_batch = target["log_prob_batch"]
    inv_m = target["inv_mass_diag"]
    w_map = target["w_map"]
    lp_map = target["lp_map"]
    H_map = target["H_map"]
    dim = target["dim"]
    eps = target["eps"]
    L_draft = target["L_draft"]
    n_total = n_warmup + n_samples
    K_stress = 16

    rng = np.random.default_rng(2026)
    sym_noise = rng.standard_normal((dim, dim)).astype(np.float32)
    sym_noise = 0.5 * (sym_noise + sym_noise.T)
    sym_noise = sym_noise / np.linalg.norm(sym_noise, ord=2)
    H_scale = float(jnp.linalg.norm(H_map, ord=2))
    shift_dir = rng.standard_normal(dim).astype(np.float32)
    shift_dir = shift_dir / np.linalg.norm(shift_dir)
    post_sd = np.sqrt(np.asarray(inv_m))

    inits = _make_dispersed_inits(w_map, inv_m, n_chains, seed=1210, scale=1.0)
    keys = [jax.random.PRNGKey(1200 + c) for c in range(n_chains)]
    comp_key = jax.random.PRNGKey(1299)

    etas = [0.0, 0.025, 0.05, 0.08, 0.14, 0.24, 0.45, 0.80]
    rows = []
    stress_flags: dict[str, np.ndarray] = {}
    calib_t_lin_ms = None
    calib_t_tr5_ms = None
    calib_t_tr6_ms = None

    for eta_idx, eta in enumerate(etas):
        H_pert = H_map * (1.0 + 0.55 * eta) + jnp.asarray(0.45 * eta * H_scale * sym_noise)
        ev, evec = jnp.linalg.eigh(H_pert)
        ev = jnp.maximum(ev, 0.5)
        H_pert = (evec * ev[None, :]) @ evec.T
        w_pert = w_map + jnp.asarray(0.45 * eta * post_sd * shift_dir * np.sqrt(dim) * 0.25)

        def _make_pert(wp, Hp):
            def slp(w):
                dw = w - wp
                return lp_map - 0.5 * jnp.dot(dw, Hp @ dw)

            def sgr(w):
                return -Hp @ (w - wp)

            return slp, sgr

        slp_p, sgr_p = _make_pert(w_pert, H_pert)

        ser_fn = make_serial_surrogate_hmc(lp, sgr_p, inv_m, eps, L_draft, n_total)
        da_fn = make_delayed_acceptance_hmc(lp, slp_p, sgr_p, inv_m, eps, L_draft, n_total)
        lin_fn = make_speculative_linear_hmc(
            lp, slp_p, sgr_p, inv_m, eps, L_draft, K_stress, n_total, n_warmup=n_warmup, log_prob_batch=lp_batch
        )
        tr5_fn = make_speculative_binary_tree_hmc(lp, sgr_p, inv_m, eps, L_draft, 5, n_total, log_prob_batch=lp_batch)
        tr6_fn = make_speculative_binary_tree_hmc(lp, sgr_p, inv_m, eps, L_draft, 6, n_total, log_prob_batch=lp_batch)

        for fn in (ser_fn, da_fn, lin_fn, tr5_fn, tr6_fn):
            fn(inits[0], comp_key)[0].block_until_ready()

        def _time_simple(fn, mode):
            ts, accs, bs, acc_fulls = [], [], [], []
            for c in range(n_chains):
                t0 = time.perf_counter()
                if mode == "da":
                    ch, ac, s1 = fn(inits[c], keys[c])
                    ch.block_until_ready()
                    bs.append(float(jnp.sum(s1)))
                elif mode == "ser":
                    ch, ac = fn(inits[c], keys[c])
                    ch.block_until_ready()
                    bs.append(float(n_total))
                else:
                    ch, ac, nb = fn(inits[c], keys[c])
                    ch.block_until_ready()
                    bs.append(float(nb))
                ts.append(time.perf_counter() - t0)
                ac_np = np.asarray(ac, dtype=np.bool_)
                acc_fulls.append(ac_np)
                accs.append(float(np.mean(ac_np[n_warmup:])))
            return float(np.mean(ts)), float(np.mean(accs)), float(np.mean(bs)), np.stack(acc_fulls, axis=0)

        t_ser, acc_ser, _, ser_acc_f = _time_simple(ser_fn, "ser")
        t_da, acc_da, _, da_acc_f = _time_simple(da_fn, "da")
        t_tr5, _, b_tr5, tr5_acc_f = _time_simple(tr5_fn, "tr5")
        t_tr6, _, b_tr6, tr6_acc_f = _time_simple(tr6_fn, "tr6")

        # Run Linear K=16 and capture exact matched post-warmup prefix survival S_j
        lin_ts, lin_bs, post_spbs = [], [], []
        per_chain_B_c: list[int] = []
        per_chain_X_c: list[int] = []
        per_chain_prefix_counts: list[list[int]] = []
        lin_acc_list, lin_match_list = [], []
        surv_sum_all = np.zeros(K_stress, dtype=np.float64)
        pb_total = 0.0
        ps_sum_total = 0.0
        pm_all_total = 0.0
        pc_all_total = 0.0
        fpm_total = 0.0
        for c in range(n_chains):
            t0 = time.perf_counter()
            ch, ac, nb, st_tup = lin_fn(inits[c], keys[c])
            ch.block_until_ready()
            lin_ts.append(time.perf_counter() - t0)
            lin_bs.append(float(nb))
            lin_acc_list.append(np.asarray(ac, dtype=np.bool_))
            pb, ps_sum, psurv, pm, pc, fpm, mh = [np.asarray(x) for x in st_tup]
            lin_match_list.append(mh.astype(np.bool_))
            pb_f = float(pb)
            ps_f = float(ps_sum)
            psurv_f = psurv.astype(np.float64)
            per_chain_B_c.append(int(pb))
            per_chain_X_c.append(int(ps_sum))
            per_chain_prefix_counts.append([int(v) for v in psurv])
            post_spbs.append(ps_f / max(pb_f, 1.0))
            surv_sum_all += psurv_f
            pb_total += pb_f
            ps_sum_total += ps_f
            pm_all_total += float(pm)
            pc_all_total += float(pc)
            fpm_total += float(fpm)

        tag = f"eta_{eta_idx}"
        stress_flags[f"{tag}__serial_accept"] = ser_acc_f
        stress_flags[f"{tag}__da_accept"] = da_acc_f
        stress_flags[f"{tag}__tree_D5_accept"] = tr5_acc_f
        stress_flags[f"{tag}__tree_D6_accept"] = tr6_acc_f
        stress_flags[f"{tag}__linear_K16_accept"] = np.stack(lin_acc_list, axis=0)
        stress_flags[f"{tag}__linear_K16_match"] = np.stack(lin_match_list, axis=0)
        stress_flags[f"{tag}__B_c"] = np.asarray(per_chain_B_c, dtype=np.int32)
        stress_flags[f"{tag}__X_c"] = np.asarray(per_chain_X_c, dtype=np.int32)
        stress_flags[f"{tag}__prefix_counts"] = np.asarray(per_chain_prefix_counts, dtype=np.int32)

        t_lin = float(np.mean(lin_ts))
        b_lin = float(np.mean(lin_bs))
        # Batch-weighted pooled estimators (identical weights on both sides of 1 + sum S_j == sum X_c / sum B_c)
        S_vec = surv_sum_all / max(pb_total, 1.0)
        exact_surv_identity = float(1.0 + np.sum(S_vec[1:]))
        emp_post_spb_pooled = float(ps_sum_total / max(pb_total, 1.0))
        # Unweighted per-chain mean +/- SD retained alongside batch-weighted pooled mean
        emp_post_spb_chain_mean = float(np.mean(post_spbs))
        emp_post_spb_chain_sd = float(np.std(post_spbs, ddof=1)) if n_chains > 1 else 0.0
        # Distinct match-rate estimators: full post-warmup batches vs all post-warmup steps vs step-1 survival
        q_match_full_window = float(fpm_total / max(ps_sum_total, 1.0))
        q_match_post_all = float(pm_all_total / max(pc_all_total, 1.0))
        q_match_s1 = float(S_vec[1])
        geom_pred = expected_linear_steps(q_match_full_window, K_stress)
        geom_rel_err_pct = 100.0 * abs(emp_post_spb_pooled - geom_pred) / max(emp_post_spb_pooled, 1e-9)

        t_lin_batch_ms = (t_lin * 1000.0) / max(b_lin, 1.0)
        t_tr5_batch_ms = (t_tr5 * 1000.0) / max(b_tr5, 1.0)
        t_tr6_batch_ms = (t_tr6 * 1000.0) / max(b_tr6, 1.0)

        if calib_t_lin_ms is None:
            calib_t_lin_ms = t_lin_batch_ms
            calib_t_tr5_ms = t_tr5_batch_ms
            calib_t_tr6_ms = t_tr6_batch_ms

        pred_lin_sps = (geom_pred / max(calib_t_lin_ms, 1e-9)) * 1000.0
        pred_tr5_sps = (5.0 / max(calib_t_tr5_ms, 1e-9)) * 1000.0
        obs_lin_sps = n_total / max(t_lin, 1e-9)
        obs_tr5_sps = n_total / max(t_tr5, 1e-9)

        rows.append({
            "eta": eta,
            "accept_rate": round(acc_ser, 4),
            "da_accept_rate": round(acc_da, 4),
            "q_match_full_window": round(q_match_full_window, 4),
            "q_match_post_all": round(q_match_post_all, 4),
            "q_match_s1": round(q_match_s1, 4),
            "serial_wall_s": round(t_ser, 5),
            "da_wall_s": round(t_da, 5),
            "linear_K16_wall_s": round(t_lin, 5),
            "tree_D5_wall_s": round(t_tr5, 5),
            "tree_D6_wall_s": round(t_tr6, 5),
            "linear_batch_ms": round(t_lin_batch_ms, 4),
            "tree_D5_batch_ms": round(t_tr5_batch_ms, 4),
            "tree_D6_batch_ms": round(t_tr6_batch_ms, 4),
            "linear_steps_per_batch_post": round(emp_post_spb_pooled, 6),
            "exact_surv_identity": round(exact_surv_identity, 6),
            "linear_steps_per_batch_chain_mean": round(emp_post_spb_chain_mean, 4),
            "linear_steps_per_batch_post_sd": round(emp_post_spb_chain_sd, 4),
            "geom_pred_steps_per_batch": round(geom_pred, 4),
            "geom_rel_err_pct": round(geom_rel_err_pct, 2),
            "serial_steps_per_s": round(n_total / max(t_ser, 1e-9), 1),
            "da_steps_per_s": round(n_total / max(t_da, 1e-9), 1),
            "linear_K16_steps_per_s": round(obs_lin_sps, 1),
            "tree_D5_steps_per_s": round(obs_tr5_sps, 1),
            "tree_D6_steps_per_s": round(n_total / max(t_tr6, 1e-9), 1),
            "pred_linear_K16_sps_from_eta0": round(pred_lin_sps, 1),
            "pred_tree_D5_sps_from_eta0": round(pred_tr5_sps, 1),
            "per_chain_B_c": per_chain_B_c,
            "per_chain_X_c": per_chain_X_c,
            "per_chain_post_spb": [round(x, 6) for x in post_spbs],
            "per_chain_prefix_counts": per_chain_prefix_counts,
            "pooled_prefix_survival_S": [round(float(v), 6) for v in S_vec],
        })
        print(
            f"[stress] eta={eta:.3f} | acc={acc_ser:.3f} q_full={q_match_full_window:.3f} "
            f"(q_all={q_match_post_all:.3f}, DA={acc_da:.3f}) | "
            f"LinK16={obs_lin_sps:.0f} st/s (pred={pred_lin_sps:.0f}) | "
            f"tau_pool={emp_post_spb_pooled:.4f} (1+sumS={exact_surv_identity:.4f}, "
            f"ch={emp_post_spb_chain_mean:.3f}+/-{emp_post_spb_chain_sd:.3f}, geom={geom_pred:.3f}, err={geom_rel_err_pct:.1f}%) | "
            f"TreeD5={obs_tr5_sps:.0f} st/s",
            flush=True,
        )

    q_cross_d5 = predict_crossover_q(5, K_stress, calib_t_tr5_ms, calib_t_lin_ms)
    q_cross_d6 = predict_crossover_q(6, K_stress, calib_t_tr6_ms, calib_t_lin_ms)
    max_measured_q = max(r["q_match_full_window"] for r in rows)
    heldout_errs = [
        100.0 * abs(r["linear_K16_steps_per_s"] - r["pred_linear_K16_sps_from_eta0"]) / max(r["linear_K16_steps_per_s"], 1e-9)
        for r in rows[1:]
    ]
    validation = {
        "calib_eta0_linear_K16_batch_ms": round(calib_t_lin_ms, 4),
        "calib_eta0_tree_D5_batch_ms": round(calib_t_tr5_ms, 4),
        "calib_eta0_tree_D6_batch_ms": round(calib_t_tr6_ms, 4),
        "max_measured_q_full_window": round(max_measured_q, 4),
        "pred_crossover_q_D5_vs_K16": round(q_cross_d5, 4),
        "D5_crossover_is_extrapolation": bool(q_cross_d5 > max_measured_q),
        "pred_crossover_q_D6_vs_K16": round(q_cross_d6, 4),
        "D6_crossover_is_extrapolation": bool(q_cross_d6 > max_measured_q),
        "heldout_linear_sps_median_rel_err_pct": round(float(np.median(heldout_errs)), 2),
        "heldout_linear_sps_max_rel_err_pct": round(float(np.max(heldout_errs)), 2),
        "validation_scope": "baseline_eta0_batch_cost_transfer_conditional_on_measured_heldout_agreement",
    }
    return rows, validation, stress_flags


# =============================================================================
# Proposition 1 Demonstration (Frozen vs State-Dependent Surrogate)
# =============================================================================


def run_two_phase_ablation() -> dict[str, Any]:
    def log_prob(q):
        return -0.5 * jnp.sum(q * q)

    inv_mass = jnp.ones(1, dtype=jnp.float32)
    n_warmup, n_samples = 500, 12000
    n_total = n_warmup + n_samples
    key = jax.random.PRNGKey(909)
    q0 = jnp.zeros(1, dtype=jnp.float32)

    tree_fn = make_speculative_binary_tree_hmc(log_prob, lambda q: -(q - 0.6), inv_mass, 0.35, 4, 4, n_total)
    ch_f, acc_f, _ = tree_fn(q0, key)
    f = np.asarray(ch_f[n_warmup:, 0], dtype=np.float64)
    ess_f = compute_ess_1d(f)
    z_f = float(f.mean() / (f.std(ddof=1) / np.sqrt(ess_f)))

    @jax.jit
    def run_broken(q_init, run_key):
        lp0 = log_prob(q_init)
        ms = jnp.ones(1, dtype=jnp.float32)

        def step(carry, t):
            qc, lpc = carry
            p0, u = draw_step_rng(run_key, t, 1, ms, jnp.float32)
            stiff = 0.2 + 2.5 * jax.nn.sigmoid(2.0 * qc[0])
            qp, pe = surrogate_leapfrog(qc, p0, lambda q: -stiff * q, inv_mass, 0.35, 4)
            lpp = log_prob(qp)
            log_a = (lpp - 0.5 * jnp.sum(pe * pe)) - (lpc - 0.5 * jnp.sum(p0 * p0))
            acc = jnp.log(jnp.maximum(u, 1e-30)) < jnp.minimum(0.0, log_a)
            qn = jnp.where(acc, qp, qc)
            lpn = jnp.where(acc, lpp, lpc)
            return (qn, lpn), (qn, acc)

        _, (ch, ac) = jax.lax.scan(step, (q_init, lp0), jnp.arange(n_total, dtype=jnp.int32))
        return ch, ac

    ch_b, acc_b = run_broken(q0, key)
    b = np.asarray(ch_b[n_warmup:, 0], dtype=np.float64)
    ess_b = compute_ess_1d(b)
    z_b = float(b.mean() / (b.std(ddof=1) / np.sqrt(ess_b)))

    return {
        "frozen_shifted_surrogate": {
            "mean": round(float(f.mean()), 4),
            "std": round(float(f.std(ddof=1)), 4),
            "accept_rate": round(float(jnp.mean(acc_f[n_warmup:])), 4),
            "ess": round(ess_f, 1),
            "z_score": round(z_f, 2),
        },
        "online_state_dependent_surrogate": {
            "mean": round(float(b.mean()), 4),
            "std": round(float(b.std(ddof=1)), 4),
            "accept_rate": round(float(jnp.mean(acc_b[n_warmup:])), 4),
            "ess": round(ess_b, 1),
            "z_score": round(z_b, 2),
        },
    }


# =============================================================================
# Main Execution
# =============================================================================


def main() -> None:
    _ensure_dependencies()
    import blackjax

    devs = jax.devices()
    print(
        f"[env] JAX {jax.__version__} | BlackJAX {blackjax.__version__} | Device: {devs[0]} ({devs[0].device_kind})",
        flush=True,
    )

    n_warmup = 350
    n_samples = 1400
    n_chains = 4
    K_main = 8
    D_main = 5

    output: dict[str, Any] = {
        "environment": {
            "jax_version": jax.__version__,
            "blackjax_version": blackjax.__version__,
            "backend": jax.default_backend(),
            "device_str": str(devs[0]),
            "device_kind": str(devs[0].device_kind),
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "n_chains": n_chains,
            "K_main": K_main,
            "D_main": D_main,
        },
        "targets": {},
    }

    targets = [
        build_logreg_target(n_data=100_000, dim=128, seed=99),
        build_covtype_target(n_data=200_000, seed=77),
        build_curved_student_t_target(n_data=100_000, dim=32, seed=123),
        build_poisson_glmm_target(n_data=100_000, n_groups=32, n_fixed=32, seed=314),
        build_nonlinear_mlp_target(n_data=50_000, n_in=4, n_hid=8, seed=2025),
        build_eight_schools_ncp_target(),
    ]

    trace_export: dict[str, Any] = {}
    draws_dir = Path(os.environ.get("BENCH_DRAWS_DIR", "draws"))
    draws_dir.mkdir(parents=True, exist_ok=True)
    draws_manifest: list[dict[str, Any]] = []

    def _save_npz(fname: str, arrays: dict[str, np.ndarray]) -> None:
        fpath = draws_dir / fname
        np.savez_compressed(fpath, **arrays)
        h = hashlib.sha256(fpath.read_bytes()).hexdigest()
        draws_manifest.append({
            "file": fname,
            "size_bytes": int(fpath.stat().st_size),
            "sha256": h,
            "keys": sorted(arrays.keys()),
        })
        print(f"[draws] Saved {fpath} ({fpath.stat().st_size / (1024 * 1024):.2f} MB, {len(arrays)} arrays)", flush=True)

    for idx_t, tgt in enumerate(targets):
        name = tgt["name"]
        print(
            f"\n{'=' * 78}\nTARGET: {name} | N={tgt['n_data']} | d={tgt['dim']} | "
            f"Phase1 warm={tgt['phase1_warm_ms']:.1f} ms (cold={tgt['phase1_cold_ms']:.1f} ms)\n{'=' * 78}",
            flush=True,
        )

        roofline = run_roofline(tgt)
        print(
            f"[roofline] B=1 lp={roofline['1']['lp_ms']:.3f}ms | "
            f"B=16 lp={roofline['16']['lp_ms']:.3f}ms ({roofline['16']['lp_efficiency']}x) | "
            f"B=31 lp={roofline['31']['lp_ms']:.3f}ms ({roofline['31']['lp_efficiency']}x) | "
            f"B=63 lp={roofline['63']['lp_ms']:.3f}ms ({roofline['63']['lp_efficiency']}x)",
            flush=True,
        )

        # Shared dispersed starting states for all 6 benchmarked samplers
        inits = _make_dispersed_inits(
            tgt["w_map"], tgt["inv_mass_diag"], n_chains=n_chains, seed=400 + idx_t, scale=tgt["disp_scale"]
        )

        max_doub = 8 if name == "eight_schools_ncp" else (6 if name.startswith("nonlinear_mlp") else 7)

        # Timed benchmark runs on shared dispersed initial states
        nuts_raw = run_blackjax_nuts_multichain(
            tgt, inits, n_warmup=n_warmup, n_samples=n_samples, seed_base=100 + 30 * idx_t, max_num_doublings=max_doub
        )

        # Independent 4-chain BlackJAX NUTS reference on all targets where NUTS converges;
        # on nonlinear_mlp_50k_d52 (deliberate non-convex failure control), NUTS itself does not converge,
        # so we explicitly record no converged reference rather than reusing timed draws.
        if name.startswith("nonlinear_mlp"):
            ref_raw = None
            ref_stats = None
            has_converged_ref = False
            print("[ref-NUTS] Suppressed on nonlinear_mlp_50k_d52 (no converged reference available)", flush=True)
        else:
            ref_inits = _make_dispersed_inits(
                tgt["w_map"], tgt["inv_mass_diag"], n_chains=n_chains, seed=9000 + idx_t, scale=tgt["disp_scale"]
            )
            ref_raw = run_blackjax_nuts_multichain(
                tgt, ref_inits, n_warmup=350, n_samples=1500, seed_base=5000 + 50 * idx_t, max_num_doublings=max_doub
            )
            ref_stats = compute_multichain_diagnostics(ref_raw["chains"])
            has_converged_ref = bool(ref_stats["converged"])
            print(
                f"[ref-NUTS] Rhat={ref_stats['rhat_max']:.4f} | bulkESS_min={ref_stats['bulk_ess_min']:.1f} | "
                f"tailESS_min={ref_stats['tail_ess_min']:.1f} | divs={ref_raw['n_divergences_total']} | "
                f"eps={ref_raw['tuned_step_size']:.4f} | cap_frac={ref_raw['max_treedepth_frac']:.3f} | "
                f"conv={has_converged_ref}",
                flush=True,
            )

        hmc_raw = run_blackjax_hmc_multichain(
            tgt, inits, n_warmup=n_warmup, n_samples=n_samples, seed_base=200 + 30 * idx_t
        )
        surr_raws = run_surrogate_family_multichain(
            tgt,
            inits,
            tgt["surr_lp"],
            tgt["surr_grad"],
            n_warmup=n_warmup,
            n_samples=n_samples,
            K_linear=K_main,
            D_tree=D_main,
            seed_base=300 + 30 * idx_t,
        )

        # Save lossless chain-indexed float32 post-warmup draws + full-chain flags for independent audit
        target_arrays: dict[str, np.ndarray] = {
            "blackjax_nuts__chains": nuts_raw["chains"].astype(np.float32),
            "blackjax_nuts__accept_probs_full": nuts_raw["accept_probs_full"].astype(np.float32),
            "blackjax_nuts__leapfrog_steps_full": nuts_raw["leapfrog_steps_full"].astype(np.int16),
            "blackjax_nuts__divergences_full": nuts_raw["divergences_full"].astype(np.bool_),
            "blackjax_hmc__chains": hmc_raw["chains"].astype(np.float32),
            "blackjax_hmc__accept_flags_full": hmc_raw["accept_flags_full"].astype(np.bool_),
            "blackjax_hmc__divergences_full": hmc_raw["divergences_full"].astype(np.bool_),
        }
        if ref_raw is not None:
            target_arrays["ref_nuts__chains"] = ref_raw["chains"].astype(np.float32)
            target_arrays["ref_nuts__divergences_full"] = ref_raw["divergences_full"].astype(np.bool_)
        for mk, mv in surr_raws.items():
            target_arrays[f"{mk}__chains"] = mv["chains"].astype(np.float32)
            if "accept_flags_full" in mv:
                target_arrays[f"{mk}__accept_flags_full"] = mv["accept_flags_full"].astype(np.bool_)
            if "match_flags_full" in mv:
                target_arrays[f"{mk}__match_flags_full"] = mv["match_flags_full"].astype(np.bool_)
            if "max_abs_diff_full" in mv:
                target_arrays[f"{mk}__max_abs_diff_full"] = mv["max_abs_diff_full"].astype(np.float32)
        _save_npz(f"{name}.npz", target_arrays)

        nuts_wall = float(np.mean(nuts_raw["times_s"]))
        hmc_wall = float(np.mean(hmc_raw["times_s"]))
        surr_wall = float(np.mean(surr_raws["serial_surr_hmc"]["times_s"]))
        p1_warm = tgt["phase1_warm_ms"]
        p1_cold = tgt["phase1_cold_ms"]
        active_ref = ref_stats if has_converged_ref else None

        methods_summary = {
            "blackjax_nuts": summarize_method(nuts_raw, active_ref, hmc_wall, surr_wall, nuts_wall, p1_warm, p1_cold),
            "blackjax_hmc": summarize_method(hmc_raw, active_ref, hmc_wall, surr_wall, nuts_wall, p1_warm, p1_cold),
        }
        for mk, mv in surr_raws.items():
            methods_summary[mk] = summarize_method(mv, active_ref, hmc_wall, surr_wall, nuts_wall, p1_warm, p1_cold)

        for mk, mv in methods_summary.items():
            conv_tag = "OK" if mv["converged"] else "UNRESOLVED"
            z_str = f"{mv['ztest_max_abs_z']:.2f}" if mv["ztest_max_abs_z"] is not None else "n/a"
            div_str = str(mv["n_divergences_total"]) if mv["n_divergences_total"] is not None else "n/a"
            print(
                f"  {mk:18s} | {mv['wall_time_s_mean']:7.4f}s (vsHMC {mv['wall_speedup_vs_hmc']:5.2f}x, "
                f"vsSurr {mv['wall_speedup_vs_surr']:4.2f}x, vsNUTS {mv['wall_speedup_vs_nuts']:5.2f}x) | "
                f"acc={mv['accept_rate']:.3f} | bESS/s={mv['bulk_ess_min_per_s']:7.1f} | "
                f"Rhat={mv['rhat_max']:.4f} [{conv_tag}] | divs={div_str:3s} | max|z|={z_str:5s} | "
                f"flips={mv['gpu_flag_flips_total']} | diff={mv['gpu_max_diff_vs_serial']:.2e}",
                flush=True,
            )

        output["targets"][name] = {
            "name": name,
            "label": tgt["label"],
            "n_data": tgt["n_data"],
            "dim": tgt["dim"],
            "is_main_target": tgt["is_main_target"],
            "phase1_cold_ms": round(tgt["phase1_cold_ms"], 2),
            "phase1_warm_ms": round(tgt["phase1_warm_ms"], 2),
            "is_real_uci": tgt.get("is_real_uci", False),
            "has_converged_reference": has_converged_ref,
            "ref_nuts_rhat_max": round(ref_stats["rhat_max"], 4) if ref_stats is not None else None,
            "ref_nuts_bulk_ess_min": round(ref_stats["bulk_ess_min"], 1) if ref_stats is not None else None,
            "ref_nuts_tail_ess_min": round(ref_stats["tail_ess_min"], 1) if ref_stats is not None else None,
            "ref_nuts_divergences": int(ref_raw["n_divergences_total"]) if ref_raw is not None else None,
            "roofline": roofline,
            "methods": methods_summary,
        }

        # Export non-Gaussian marginal comparison for Figure 4 on curved_student_t
        if name.startswith("curved_student_t") and ref_stats is not None and ref_raw is not None:
            H_np = np.asarray(tgt["H_map"], dtype=np.float64)
            g_np = np.asarray(tgt["g_map"], dtype=np.float64)
            w_np = np.asarray(tgt["w_map"], dtype=np.float64)
            cov_lap = np.linalg.inv(H_np)
            # Exact Gaussian mean of retained quadratic surrogate: w_map + H^{-1} g_map
            mu_lap = w_np + np.linalg.solve(H_np, g_np)
            rng_lap = np.random.default_rng(777)
            lap_draws = rng_lap.multivariate_normal(mu_lap, cov_lap, size=6400)

            tree_key = f"spec_tree_D{D_main}"
            tree_chains = surr_raws[tree_key]["chains"]
            tree_diag = compute_multichain_diagnostics(tree_chains)

            # Warped paraboloid coordinate w[1] shows the clearest non-Gaussian shift
            best_coord = 1
            print(
                f"[fig4] Selected curved coord w[{best_coord}]: "
                f"Laplace mean={mu_lap[best_coord]:.4f} (sd={np.sqrt(cov_lap[best_coord, best_coord]):.4f}), "
                f"Tree mean={tree_diag['mean'][best_coord]:.4f}+/-{tree_diag['mcse_mean'][best_coord]:.4f} (sd={tree_diag['std'][best_coord]:.4f}), "
                f"RefNUTS mean={ref_stats['mean'][best_coord]:.4f}+/-{ref_stats['mcse_mean'][best_coord]:.4f} (sd={ref_stats['std'][best_coord]:.4f})",
                flush=True,
            )

            trace_export = {
                "target": name,
                "tree_method_label": f"Binary-Tree Spec. HMC (D={D_main})",
                "selected_coord": int(best_coord),
                "selected_laplace_mean": round(float(mu_lap[best_coord]), 5),
                "selected_laplace_sd": round(float(np.sqrt(cov_lap[best_coord, best_coord])), 5),
                "selected_tree_mean": round(float(tree_diag["mean"][best_coord]), 5),
                "selected_tree_mcse": round(float(tree_diag["mcse_mean"][best_coord]), 5),
                "selected_tree_sd": round(float(tree_diag["std"][best_coord]), 5),
                "selected_nuts_mean": round(float(ref_stats["mean"][best_coord]), 5),
                "selected_nuts_mcse": round(float(ref_stats["mcse_mean"][best_coord]), 5),
                "selected_nuts_sd": round(float(ref_stats["std"][best_coord]), 5),
                "tree_w_sample": [round(float(x), 5) for x in tree_chains[:, ::2, best_coord].reshape(-1)],
                "nuts_w_sample": [round(float(x), 5) for x in ref_raw["chains"][:, ::2, best_coord].reshape(-1)],
                "laplace_w_sample": [round(float(x), 5) for x in lap_draws[:3200, best_coord]],
                "tree_per_dim_means": [round(float(x), 5) for x in tree_diag["mean"]],
                "tree_per_dim_mcse": [round(float(x), 5) for x in tree_diag["mcse_mean"]],
                "nuts_per_dim_means": [round(float(x), 5) for x in ref_stats["mean"]],
                "nuts_per_dim_mcse": [round(float(x), 5) for x in ref_stats["mcse_mean"]],
                "laplace_per_dim_means": [round(float(x), 5) for x in mu_lap],
            }

    # Scaling studies on logreg_100k_d128 and curved_student_t_100k_d32
    print("\n" + "=" * 78 + "\nDEPTH D (2..7) & LINEAR K (4..32) SCALING\n" + "=" * 78, flush=True)
    output["scaling"] = {
        targets[0]["name"]: run_depth_and_k_scaling(targets[0]),
        targets[2]["name"]: run_depth_and_k_scaling(targets[2]),
    }

    # Surrogate-quality stress test + held-out cost-model validation on logreg_100k_d128
    print("\n" + "=" * 78 + "\nSURROGATE QUALITY STRESS TEST & COST-MODEL VALIDATION\n" + "=" * 78, flush=True)
    stress_rows, cost_validation, stress_flags = run_surrogate_stress_test(targets[0])
    _save_npz("stress_flags.npz", stress_flags)
    output["surrogate_stress"] = stress_rows
    output["cost_model_validation"] = cost_validation
    print(f"[cost-model] {json.dumps(cost_validation)}", flush=True)

    # Bundle all per-target lossless NPZ files into one tar archive for single-command Colab download
    tar_path = Path(os.environ.get("BENCH_DRAWS_TAR", "gpu_bench_draws.tar"))
    with tarfile.open(tar_path, "w") as tf:
        for entry in draws_manifest:
            tf.add(draws_dir / entry["file"], arcname=entry["file"])
    print(f"[draws] Bundled {len(draws_manifest)} archives into {tar_path} ({tar_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    output["draws_archive"] = {
        "tar_file": str(tar_path.name),
        "files": draws_manifest,
    }

    # Proposition 1 ablation + trace export
    output["two_phase_ablation"] = run_two_phase_ablation()
    output["trace_export"] = trace_export

    print("\n<<<JSON_START>>>", flush=True)
    print(json.dumps(output), flush=True)
    print("<<<JSON_END>>>", flush=True)


if __name__ == "__main__":
    main()
