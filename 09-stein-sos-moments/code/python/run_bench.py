"""Benchmark suite for Stein-Constrained Lasserre Moment-SOS Hierarchies.

Runs six experiments and saves RFC-8259 JSON + CSV artifacts in results/data/:
  1. exp1_convergence.csv: Certified interval convergence vs relaxation order r
     on 1D and 2D exact polynomial posteriors (Theorems 1-3).
  2. exp2_mcmc_comparison.csv: Multimodal trapping comparison against BlackJAX
     NUTS (local & diffuse init) and BlackJAX Adaptive SMC.
  3. exp3_nonpoly_transfer.csv: Interval-certified non-polynomial posterior
     transfer on 2D Bayesian logistic regression and 2D Student-t + trig
     (Theorem 5).
  4. exp4_chordal_scaling.csv: Correlative sparsity / chordal clique scaling
     in d = 2, 4, 6, 8, 10 against dense SDPs and exact transfer-matrix
     quadrature (Theorem 4).
  5. exp5_certified_logz.csv: Sampling-free certified log normalizing constants
     via Dual-SOS Thermodynamic Integration (Proposition 1).
  6. exp6_unbounded_student_t.csv: Zero-truncation unbounded R^d certification
     for heavy-tailed Student-t posteriors via boundary-weighted rational
     compactification (Proposition 2).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import time

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from scipy import integrate

from stein_sos import (
    Interval,
    Poly,
    certified_log_z0_uniform,
    certify_log_z_ti,
    certify_rational_unbounded_moment,
    certify_sup_norm_error,
    eval_poly,
    fit_chebyshev_poly,
    interval_logsumexp2,
    monomial_poly,
    solve_dense_stein_sos,
    solve_sparse_stein_sos,
    transfer_nonpoly_bound,
)
from test_stein_sos import (
    exact_1d_expectation,
    exact_2d_expectation,
    exact_chain_marginals,
    exact_log_z_1d,
    exact_log_z_2d,
)

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PAPER_DIR / "results" / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _split_rhat_and_mcse(chains: np.ndarray) -> tuple[float, float, float]:
    """Compute split-Rhat, split-ESS, and MCSE for chains of shape (n_chains, n_draws)."""
    m, n = chains.shape
    half = n // 2
    split = np.vstack([chains[:, :half], chains[:, half : 2 * half]])
    m2, n2 = split.shape
    chain_means = np.mean(split, axis=1)
    chain_vars = np.var(split, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n2 * np.var(chain_means, ddof=1))
    se_between = float(np.std(np.mean(chains, axis=1), ddof=1) / math.sqrt(m))
    if W <= 1e-15:
        rhat = 1.0 if B <= 1e-15 else float("inf")
        return rhat, float(m2), se_between
    var_hat = ((n2 - 1.0) / n2) * W + (1.0 / n2) * B
    rhat = math.sqrt(max(var_hat / W, 1.0))

    n_fft = 1 << (2 * n2 - 1).bit_length()
    centered = split - chain_means[:, None]
    fft_c = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(fft_c * np.conj(fft_c), n=n_fft, axis=1)[:, :n2] / n2
    mean_acov = np.mean(acov, axis=0)
    rho = 1.0 - (W - mean_acov) / var_hat

    tau = -1.0
    for k in range(n2 // 2):
        p_k = float(rho[2 * k] + rho[2 * k + 1])
        if p_k <= 0.0:
            break
        tau += 2.0 * p_k
    tau = max(tau, 1.0)
    ess = min(float(m2 * n2), float(m2 * n2) / tau)
    mcse_ess = math.sqrt(var_hat / max(ess, 1.0))
    return rhat, ess, max(mcse_ess, se_between)


# ---------------------------------------------------------------------------
# Experiment 1: Hierarchy convergence & a posteriori dual certification
# ---------------------------------------------------------------------------

def run_exp1_convergence() -> list[dict]:
    print("\n--- Experiment 1: Hierarchy Convergence & Dual SOS Certification ---")
    rows: list[dict] = []
    cert_archive: dict[str, np.ndarray] = {}

    def _archive_cert(key: str, b) -> None:
        for side, cd in [("lo", b.cert_lo_data), ("hi", b.cert_hi_data)]:
            if cd is None:
                continue
            prefix = f"{key}__{side}"
            cert_archive[f"{prefix}__gamma"] = np.array([cd.gamma], dtype=np.float64)
            cert_archive[f"{prefix}__lam"] = np.asarray(cd.lam, dtype=np.float64)
            for idx_g, B in enumerate(cd.gram_factors):
                cert_archive[f"{prefix}__B{idx_g}"] = np.asarray(B, dtype=np.float64)

    targets_1d = [
        ("1d_skewed_quartic", {(4,): -2.0, (3,): -1.5, (2,): 0.5, (1,): 1.2}, [2, 3, 4, 5, 6, 8, 10]),
        ("1d_bimodal_moderate", {(4,): -6.0, (2,): 6.5, (1,): 0.8}, [3, 4, 5, 6, 8, 10]),
        ("1d_bimodal_deep", {(4,): -36.0, (2,): 39.6, (1,): 0.5}, [3, 4, 5, 6, 8, 10]),
    ]

    for tname, V_poly, orders in targets_1d:
        V_fn = lambda x, V=V_poly: eval_poly(np.atleast_2d(x).T, V)
        obs_list = [
            ("E[x]", monomial_poly(1, {0: 1}), exact_1d_expectation(V_fn, lambda x: x)),
            ("E[x^2]", monomial_poly(1, {0: 2}), exact_1d_expectation(V_fn, lambda x: x**2)),
        ]
        for obs_name, f_poly, truth in obs_list:
            for r in orders:
                b = solve_dense_stein_sos(1, V_poly, f_poly, order=r)
                ok = b.contains(truth)
                assert ok, f"Violation on {tname} {obs_name} r={r}!"
                _archive_cert(f"{tname}_{obs_name}_r{r}", b)
                rows.append({
                    "target": tname,
                    "dim": 1,
                    "observable": obs_name,
                    "order": r,
                    "truth": truth,
                    "primal_lo": b.primal_lo,
                    "primal_hi": b.primal_hi,
                    "cert_lo": b.cert_lo,
                    "cert_hi": b.cert_hi,
                    "width": b.width,
                    "residual_l1": max(b.residual_l1_lo, b.residual_l1_hi),
                    "min_eig": min(b.min_eig_lo, b.min_eig_hi),
                    "solve_time_sec": b.solve_time_sec,
                    "n_moments": b.n_moments,
                    "n_stein_eqs": b.n_stein_eqs,
                    "max_block_size": b.max_block_size,
                    "contains_truth": ok,
                })
        print(f"  {tname}: max r={orders[-1]} E[x] width={rows[-2*len(orders)+len(orders)-1]['width']:.3e}")

    # 2D coupled quartic posterior
    V2: Poly = {
        (4, 0): -3.0, (2, 0): 2.5, (1, 0): 0.6,
        (0, 4): -3.0, (0, 2): 2.5, (0, 1): -0.5,
        (1, 1): 1.5,
    }
    V2_fn = lambda pts: eval_poly(pts, V2)
    obs_2d = [
        ("E[x1]", monomial_poly(2, {0: 1}), exact_2d_expectation(V2_fn, lambda pts: pts[:, 0])),
        ("E[x1^2]", monomial_poly(2, {0: 2}), exact_2d_expectation(V2_fn, lambda pts: pts[:, 0]**2)),
        ("E[x1*x2]", monomial_poly(2, {0: 1, 1: 1}), exact_2d_expectation(V2_fn, lambda pts: pts[:, 0] * pts[:, 1])),
    ]
    for obs_name, f_poly, truth in obs_2d:
        for r in [3, 4, 5, 6]:
            b = solve_dense_stein_sos(2, V2, f_poly, order=r)
            ok = b.contains(truth)
            assert ok, f"Violation on 2d_coupled_quartic {obs_name} r={r}!"
            _archive_cert(f"2d_coupled_quartic_{obs_name}_r{r}", b)
            rows.append({
                "target": "2d_coupled_quartic",
                "dim": 2,
                "observable": obs_name,
                "order": r,
                "truth": truth,
                "primal_lo": b.primal_lo,
                "primal_hi": b.primal_hi,
                "cert_lo": b.cert_lo,
                "cert_hi": b.cert_hi,
                "width": b.width,
                "residual_l1": max(b.residual_l1_lo, b.residual_l1_hi),
                "min_eig": min(b.min_eig_lo, b.min_eig_hi),
                "solve_time_sec": b.solve_time_sec,
                "n_moments": b.n_moments,
                "n_stein_eqs": b.n_stein_eqs,
                "max_block_size": b.max_block_size,
                "contains_truth": ok,
            })
        print(f"  2d_coupled_quartic {obs_name}: r=6 width={rows[-1]['width']:.3e}, t={rows[-1]['solve_time_sec']:.2f}s")

    np.savez_compressed(DATA_DIR / "certificates_exp1.npz", **cert_archive)
    _write_csv(DATA_DIR / "exp1_convergence.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 2: Multimodal trapping (Stein-SOS vs BlackJAX NUTS & SMC)
# ---------------------------------------------------------------------------

def _run_blackjax_nuts(
    logprob_u,
    dim: int,
    init_positions_x: np.ndarray,
    n_warmup: int = 800,
    n_samples: int = 1500,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Run multi-chain BlackJAX NUTS on unconstrained u = atanh(x)."""
    t0 = time.perf_counter()
    n_chains = init_positions_x.shape[0]
    init_u = np.arctanh(np.clip(init_positions_x, -0.99, 0.99))

    all_x = np.zeros((n_chains, n_samples, dim), dtype=np.float64)
    rng_key = jax.random.PRNGKey(seed)

    for c in range(n_chains):
        rng_key, k_warm, k_samp = jax.random.split(rng_key, 3)
        warmup = blackjax.window_adaptation(blackjax.nuts, logprob_u)
        (state, params), _ = warmup.run(k_warm, jnp.asarray(init_u[c]), num_steps=n_warmup)
        kernel = blackjax.nuts(logprob_u, **params).step

        def one_step(st, key):
            st, _ = kernel(key, st)
            return st, jnp.tanh(st.position)

        keys = jax.random.split(k_samp, n_samples)
        _, xs = jax.lax.scan(one_step, state, keys)
        all_x[c] = np.asarray(xs, dtype=np.float64)

    elapsed = time.perf_counter() - t0
    return all_x, elapsed


def _run_blackjax_smc_replicates(
    logprob_u,
    dim: int,
    n_particles: int = 512,
    n_runs: int = 8,
    base_seed: int = 123,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Run n_runs independent BlackJAX Adaptive Tempered SMC replicates (JIT-compiled once)."""
    t0 = time.perf_counter()

    def logprior_fn(u):
        return -0.5 * jnp.sum(u**2)

    def loglikelihood_fn(u):
        return logprob_u(u) - logprior_fn(u)

    hmc_kernel = blackjax.hmc.build_kernel()
    hmc_init = blackjax.hmc.init
    hmc_params = blackjax.smc.extend_params({
        "step_size": 0.15,
        "inverse_mass_matrix": jnp.ones(dim, dtype=jnp.float64),
        "num_integration_steps": 5,
    })

    smc = blackjax.adaptive_tempered_smc(
        logprior_fn=logprior_fn,
        loglikelihood_fn=loglikelihood_fn,
        mcmc_step_fn=hmc_kernel,
        mcmc_init_fn=hmc_init,
        mcmc_parameters=hmc_params,
        resampling_fn=blackjax.smc.resampling.systematic,
        target_ess=0.75,
        num_mcmc_steps=5,
    )

    def cond_fn(carry):
        st, _ = carry
        return st.tempering_param < 1.0

    def body_fn(carry):
        st, key = carry
        key, subkey = jax.random.split(key)
        st, _ = smc.step(subkey, st)
        return st, key

    @jax.jit
    def run_one(rng_key):
        k_init, k_smc = jax.random.split(rng_key)
        init_particles = jax.random.normal(k_init, shape=(n_particles, dim))
        state = smc.init(init_particles)
        final_state, _ = jax.lax.while_loop(cond_fn, body_fn, (state, k_smc))
        return jnp.tanh(final_state.particles), final_state.weights

    results: list[tuple[np.ndarray, np.ndarray]] = []
    for r_idx in range(n_runs):
        pts, w = run_one(jax.random.PRNGKey(base_seed + r_idx))
        pts_np = np.asarray(pts, dtype=np.float64)
        w_np = np.asarray(w, dtype=np.float64)
        w_np = w_np / np.sum(w_np)
        results.append((pts_np, w_np))

    elapsed = time.perf_counter() - t0
    return results, elapsed


def run_exp2_mcmc_comparison() -> list[dict]:
    print("\n--- Experiment 2: Multimodal Trapping (Stein-SOS vs NUTS & SMC) ---")
    rows: list[dict] = []

    # Define 3 multimodal targets
    V_mod_1d: Poly = {(4,): -6.0, (2,): 6.5, (1,): 0.8}
    V_deep_1d: Poly = {(4,): -36.0, (2,): 39.6, (1,): 0.5}
    # 2D deep double-well: -24(x1^2 - 0.55)^2 - 24(x2^2 - 0.55)^2 + 0.7 x1 - 0.5 x2 + 4.0 x1 x2
    V_deep_2d: Poly = {
        (4, 0): -24.0, (2, 0): 26.4, (1, 0): 0.7,
        (0, 4): -24.0, (0, 2): 26.4, (0, 1): -0.5,
        (1, 1): 4.0,
    }

    def _make_jax_logprob(V_poly: Poly, dim: int):
        terms = list(V_poly.items())
        def logprob_u(u):
            x = jnp.tanh(u)
            lp = 0.0
            for a, c in terms:
                term = c
                for j in range(dim):
                    if a[j] > 0:
                        term = term * (x[j] ** a[j])
                lp = lp + term
            # Exact, overflow-free log-Jacobian of x = tanh(u):
            # log(sech^2(u)) = 2 * (log(2) - |u| - log(1 + exp(-2*|u|)))
            abs_u = jnp.abs(u)
            jac = jnp.sum(2.0 * (jnp.log(2.0) - abs_u - jnp.log1p(jnp.exp(-2.0 * abs_u))))
            return lp + jac
        return logprob_u

    specs = [
        ("1d_bimodal_moderate", 1, V_mod_1d, 10, np.array([[-0.70], [-0.72], [-0.68], [-0.74]]), np.array([[-0.75], [-0.25], [0.25], [0.75]])),
        ("1d_bimodal_deep", 1, V_deep_1d, 10, np.array([[-0.73], [-0.75], [-0.71], [-0.74]]), np.array([[-0.75], [-0.25], [0.25], [0.75]])),
        ("2d_bimodal_deep", 2, V_deep_2d, 5, np.array([[-0.72, -0.72], [-0.75, -0.70], [-0.70, -0.75], [-0.74, -0.74]]), np.array([[-0.75, -0.75], [-0.75, 0.75], [0.75, -0.75], [0.75, 0.75]])),
    ]

    for tname, dim, V_poly, sos_order, init_local, init_diffuse in specs:
        if dim == 1:
            V_fn = lambda x, V=V_poly: eval_poly(np.atleast_2d(x).T, V)
            truth_m1 = exact_1d_expectation(V_fn, lambda x: x)
            truth_m2 = exact_1d_expectation(V_fn, lambda x: x**2)
        else:
            V_fn = lambda pts, V=V_poly: eval_poly(pts, V)
            truth_m1 = exact_2d_expectation(V_fn, lambda pts: pts[:, 0])
            truth_m2 = exact_2d_expectation(V_fn, lambda pts: pts[:, 0]**2)

        logprob_u = _make_jax_logprob(V_poly, dim)

        # 1. Stein-SOS (certified)
        b_m1 = solve_dense_stein_sos(dim, V_poly, monomial_poly(dim, {0: 1}), order=sos_order)
        b_m2 = solve_dense_stein_sos(dim, V_poly, monomial_poly(dim, {0: 2}), order=sos_order)
        assert b_m1.contains(truth_m1) and b_m2.contains(truth_m2)

        for obs_name, truth, b in [("E[x1]", truth_m1, b_m1), ("E[x1^2]", truth_m2, b_m2)]:
            rows.append({
                "target": tname,
                "dim": dim,
                "observable": obs_name,
                "method": "Stein-SOS",
                "truth": truth,
                "estimate": b.midpoint,
                "lo": b.cert_lo,
                "hi": b.cert_hi,
                "width": b.width,
                "abs_error": abs(b.midpoint - truth),
                "rhat": 1.0,
                "runtime_sec": b.solve_time_sec,
                "contains_truth": b.contains(truth),
            })

        # 2. NUTS (local init) and NUTS (diffuse init)
        for init_label, init_pts, seed in [
            ("NUTS (local init)", init_local, 42),
            ("NUTS (diffuse init)", init_diffuse, 43),
        ]:
            chains, elapsed = _run_blackjax_nuts(logprob_u, dim, init_pts, seed=seed)
            for obs_name, truth, fn in [
                ("E[x1]", truth_m1, lambda arr: arr[:, :, 0]),
                ("E[x1^2]", truth_m2, lambda arr: arr[:, :, 0]**2),
            ]:
                vals = fn(chains)
                est = float(np.mean(vals))
                rhat, ess, se = _split_rhat_and_mcse(vals)
                lo, hi = est - 1.96 * se, est + 1.96 * se
                rows.append({
                    "target": tname,
                    "dim": dim,
                    "observable": obs_name,
                    "method": init_label,
                    "truth": truth,
                    "estimate": est,
                    "lo": lo,
                    "hi": hi,
                    "width": hi - lo,
                    "abs_error": abs(est - truth),
                    "rhat": rhat,
                    "runtime_sec": elapsed,
                    "contains_truth": (lo <= truth <= hi),
                })

        # 3. Adaptive Tempered SMC (8 independent runs with normalized final weights)
        n_smc_runs = 8
        smc_runs, elapsed_smc = _run_blackjax_smc_replicates(
            logprob_u, dim, n_particles=512, n_runs=n_smc_runs, base_seed=123
        )
        for obs_name, truth, fn in [
            ("E[x1]", truth_m1, lambda arr: arr[:, 0]),
            ("E[x1^2]", truth_m2, lambda arr: arr[:, 0]**2),
        ]:
            run_ests = np.array(
                [float(np.sum(w * fn(pts))) for pts, w in smc_runs],
                dtype=np.float64,
            )
            est = float(np.mean(run_ests))
            se = float(np.std(run_ests, ddof=1) / math.sqrt(n_smc_runs))
            lo, hi = est - 1.96 * se, est + 1.96 * se
            rows.append({
                "target": tname,
                "dim": dim,
                "observable": obs_name,
                "method": "Adaptive SMC",
                "truth": truth,
                "estimate": est,
                "lo": lo,
                "hi": hi,
                "width": hi - lo,
                "abs_error": abs(est - truth),
                "rhat": 1.0,
                "runtime_sec": elapsed_smc,
                "contains_truth": (lo <= truth <= hi),
            })

        print(f"  {tname}: truth E[x1]={truth_m1:+.4f}, SOS=[{b_m1.cert_lo:+.4f}, {b_m1.cert_hi:+.4f}]")

    _write_csv(DATA_DIR / "exp2_mcmc_comparison.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: Certified non-polynomial potential transfer (Theorem 5)
# ---------------------------------------------------------------------------

def run_exp3_nonpoly_transfer() -> list[dict]:
    print("\n--- Experiment 3: Certified Non-Polynomial Transfer (Theorem 5) ---")
    rows: list[dict] = []

    # Target A: 2D Bayesian Logistic Regression
    W = np.array([
        [1.2, 0.5], [-0.8, 1.1], [0.9, -0.7], [-1.3, -0.4],
        [0.4, 1.4], [-0.6, -1.2], [1.5, -0.2], [-0.3, 0.9],
    ], dtype=np.float64)
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def V_log_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        out = -0.5 * (x1**2 + x2**2)
        for j in range(len(y)):
            eta = -y[j] * (W[j, 0] * x1 + W[j, 1] * x2)
            out = out - np.log1p(np.exp(eta))
        return out

    def V_log_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        out = -0.5 * (x1.pow_int(2) + x2.pow_int(2))
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            out = out - (1.0 + eta.exp()).log()
        return out

    def grad_log_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        g1, g2 = -1.0 * x1, -1.0 * x2
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            sig = 1.0 / (1.0 + (-eta).exp())
            g1 = g1 + (y[j] * W[j, 0]) * sig
            g2 = g2 + (y[j] * W[j, 1]) * sig
        return [g1, g2]

    # Target B: 2D Student-t + trigonometric potential
    def V_st_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        q = 1.0 + 1.5 * (x1 - 0.25)**2 + 1.5 * (x2 + 0.2)**2
        return -2.0 * np.log(q) + 0.8 * np.cos(1.5 * x1) - 0.6 * x1 * x2

    def V_st_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        c02 = Interval.from_fraction("0.2")
        c08 = Interval.from_fraction("0.8")
        c06 = Interval.from_fraction("0.6")
        q = 1.0 + 1.5 * (x1 - 0.25).pow_int(2) + 1.5 * (x2 + c02).pow_int(2)
        return -2.0 * q.log() + c08 * (1.5 * x1).cos() - c06 * (x1 * x2)

    def grad_st_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        c02 = Interval.from_fraction("0.2")
        c12 = Interval.from_fraction("1.2")
        c06 = Interval.from_fraction("0.6")
        q = 1.0 + 1.5 * (x1 - 0.25).pow_int(2) + 1.5 * (x2 + c02).pow_int(2)
        g1 = (-6.0 * (x1 - 0.25)) / q - c12 * (1.5 * x1).sin() - c06 * x2
        g2 = (-6.0 * (x2 + c02)) / q - c06 * x1
        return [g1, g2]

    nonpoly_targets = [
        ("2d_bayesian_logistic", V_log_np, V_log_iv, grad_log_iv),
        ("2d_student_t_trig", V_st_np, V_st_iv, grad_st_iv),
    ]

    for tname, V_np, V_iv, g_iv in nonpoly_targets:
        truth_x1 = exact_2d_expectation(V_np, lambda pts: pts[:, 0])
        truth_x2 = exact_2d_expectation(V_np, lambda pts: pts[:, 1])
        truth_x1sq = exact_2d_expectation(V_np, lambda pts: pts[:, 0]**2)

        for deg in [2, 4, 6]:
            t_cert0 = time.perf_counter()
            V_hat = fit_chebyshev_poly(V_np, dim=2, deg=deg)
            delta_v = certify_sup_norm_error(V_iv, g_iv, V_hat, dim=2, n_subdiv=64)
            t_cert = time.perf_counter() - t_cert0
            # Relaxation order must satisfy 2*r >= deg + 1 (we use r=5 for deg<=4, r=6 for deg=6)
            r = 5 if deg <= 4 else 6

            for obs_name, f_poly, osc, truth in [
                ("E[x1]", monomial_poly(2, {0: 1}), 2.0, truth_x1),
                ("E[x2]", monomial_poly(2, {1: 1}), 2.0, truth_x2),
                ("E[x1^2]", monomial_poly(2, {0: 2}), 1.0, truth_x1sq),
            ]:
                surr = solve_dense_stein_sos(2, V_hat, f_poly, order=r)
                cert = transfer_nonpoly_bound(surr, osc_f=osc, delta_v=delta_v)
                ok = cert.contains(truth)
                assert ok, f"Nonpoly violation on {tname} deg={deg} {obs_name}!"
                rows.append({
                    "target": tname,
                    "poly_deg": deg,
                    "order": r,
                    "observable": obs_name,
                    "truth": truth,
                    "delta_v": delta_v,
                    "transfer_shift": osc * math.tanh(0.5 * delta_v),
                    "surrogate_width": surr.width,
                    "cert_lo": cert.cert_lo,
                    "cert_hi": cert.cert_hi,
                    "cert_width": cert.width,
                    "cert_time_sec": t_cert,
                    "sdp_time_sec": surr.solve_time_sec,
                    "contains_truth": ok,
                })
            print(f"  {tname} deg={deg} (r={r}): delta_V={delta_v:.3e}, E[x1] cert_width={rows[-3]['cert_width']:.3e}")

    _write_csv(DATA_DIR / "exp3_nonpoly_transfer.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: Chordal clique sparsity scaling in d = 2, 4, 6, 8, 10
# ---------------------------------------------------------------------------

def run_exp4_chordal_scaling() -> list[dict]:
    print("\n--- Experiment 4: Chordal Clique Sparsity Scaling (Theorem 4) ---")
    rows: list[dict] = []

    for d in [2, 4, 6, 8, 10]:
        V_chain: Poly = {}
        for i in range(d):
            bias = 0.7 if i % 2 == 0 else -0.5
            V_chain[tuple(3 if j == i else 0 for j in range(d))] = -0.8
            V_chain[tuple(2 if j == i else 0 for j in range(d))] = -1.5
            V_chain[tuple(1 if j == i else 0 for j in range(d))] = bias
        for i in range(d - 1):
            idx = [0] * d
            idx[i] = 1
            idx[i + 1] = 1
            V_chain[tuple(idx)] = 0.8

        node_V = lambda i, x: -0.8 * x**3 - 1.5 * x**2 + (0.7 if i % 2 == 0 else -0.5) * x
        edge_V = lambda i, x, y: 0.8 * x * y
        true_means, _ = exact_chain_marginals(d, node_V, edge_V)
        coord = d // 2
        truth = float(true_means[coord])
        f_poly = monomial_poly(d, {coord: 1})

        for r in [3, 4]:
            dense_moments = math.comb(d + 2 * r, 2 * r)
            dense_max_blk = math.comb(d + r, r)

            b_sp = solve_sparse_stein_sos(d, V_chain, f_poly, order=r)
            assert b_sp.contains(truth), f"Sparse chain violation d={d}, r={r}!"
            rows.append({
                "dim": d,
                "order": r,
                "mode": "Chordal-Sparse",
                "coord": coord,
                "truth": truth,
                "cert_lo": b_sp.cert_lo,
                "cert_hi": b_sp.cert_hi,
                "width": b_sp.width,
                "residual_l1": max(b_sp.residual_l1_lo, b_sp.residual_l1_hi),
                "n_moments": b_sp.n_moments,
                "dense_moments": dense_moments,
                "max_block_size": b_sp.max_block_size,
                "dense_max_block_size": dense_max_blk,
                "n_psd_blocks": b_sp.n_psd_blocks,
                "solve_time_sec": b_sp.solve_time_sec,
                "contains_truth": True,
            })

            # Also run dense solver where tractable (d=2, or d=4 at r=3)
            if d == 2 or (d == 4 and r == 3):
                b_dn = solve_dense_stein_sos(d, V_chain, f_poly, order=r)
                assert b_dn.contains(truth), f"Dense chain violation d={d}, r={r}!"
                rows.append({
                    "dim": d,
                    "order": r,
                    "mode": "Dense",
                    "coord": coord,
                    "truth": truth,
                    "cert_lo": b_dn.cert_lo,
                    "cert_hi": b_dn.cert_hi,
                    "width": b_dn.width,
                    "residual_l1": max(b_dn.residual_l1_lo, b_dn.residual_l1_hi),
                    "n_moments": b_dn.n_moments,
                    "dense_moments": dense_moments,
                    "max_block_size": b_dn.max_block_size,
                    "dense_max_block_size": dense_max_blk,
                    "n_psd_blocks": b_dn.n_psd_blocks,
                    "solve_time_sec": b_dn.solve_time_sec,
                    "contains_truth": True,
                })

            print(
                f"  d={d:2d}, r={r}: sparse blk={b_sp.max_block_size} (dense={dense_max_blk}), "
                f"width={b_sp.width:.3e}, t={b_sp.solve_time_sec:.2f}s"
            )

    _write_csv(DATA_DIR / "exp4_chordal_scaling.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 5: Sampling-Free Certified log Z via Dual-SOS TI (Proposition 1)
# ---------------------------------------------------------------------------

def run_exp5_certified_logz() -> list[dict]:
    print("\n--- Experiment 5: Sampling-Free Certified log Z via Dual-SOS TI ---")
    rows: list[dict] = []

    def _record_ti(target: str, grid_label: str, res, truth: float, extra_time: float = 0.0) -> None:
        ok = res.contains(truth)
        assert ok, f"log Z violation on {target} {grid_label}: [{res.log_z_lo}, {res.log_z_hi}] vs {truth}"
        rows.append({
            "target": target,
            "dim": res.dim,
            "grid_type": grid_label,
            "n_grid": res.n_grid,
            "order": res.order,
            "log_z_lo": res.log_z_lo,
            "log_z_hi": res.log_z_hi,
            "log_z_true": truth,
            "width": res.width,
            "discretization_gap": res.discretization_gap,
            "sdp_gap": res.sdp_gap,
            "delta_v": res.delta_v,
            "max_res_l1": res.max_res_l1,
            "min_eig": res.min_eig,
            "total_time_sec": res.solve_time_sec + extra_time,
            "contains_truth": ok,
        })

    # 1. 1D Skewed Quartic
    V_skew_1d: Poly = {(4,): -2.0, (3,): -1.5, (2,): 0.5, (1,): 1.2}
    lz_skew = exact_log_z_1d(lambda x: eval_poly(np.atleast_2d(x).T, V_skew_1d))
    lz0_1d = certified_log_z0_uniform(1)
    lz0_2d = certified_log_z0_uniform(2)
    for M in [10, 20, 40]:
        res = certify_log_z_ti(
            dim=1, V0_poly={}, log_z0=lz0_1d, ell_poly=V_skew_1d,
            order=8, betas=list(np.linspace(0.0, 1.0, M + 1)),
        )
        _record_ti("1d_skewed_quartic", f"uniform(M={M})", res, lz_skew)
    res_ad = certify_log_z_ti(
        dim=1, V0_poly={}, log_z0=lz0_1d, ell_poly=V_skew_1d,
        order=8, betas=[0.0, 0.25, 0.5, 0.75, 1.0], adaptive_refine_steps=16,
    )
    _record_ti("1d_skewed_quartic", "adaptive(M=20)", res_ad, lz_skew)

    # 2. 1D Moderate Bimodal (barrier 1.8)
    V_bimod_1d: Poly = {(4,): -6.0, (2,): 6.5, (1,): 0.8}
    lz_bimod = exact_log_z_1d(lambda x: eval_poly(np.atleast_2d(x).T, V_bimod_1d))
    for M in [10, 20, 40]:
        res = certify_log_z_ti(
            dim=1, V0_poly={}, log_z0=lz0_1d, ell_poly=V_bimod_1d,
            order=10, betas=list(np.linspace(0.0, 1.0, M + 1)),
        )
        _record_ti("1d_bimodal_moderate", f"uniform(M={M})", res, lz_bimod)
    res_ad = certify_log_z_ti(
        dim=1, V0_poly={}, log_z0=lz0_1d, ell_poly=V_bimod_1d,
        order=10, betas=[0.0, 0.25, 0.5, 0.75, 1.0], adaptive_refine_steps=16,
    )
    _record_ti("1d_bimodal_moderate", "adaptive(M=20)", res_ad, lz_bimod)

    # 3. 1D Deep Bimodal (barrier 10.9)
    V_deep_1d: Poly = {(4,): -36.0, (2,): 39.6, (1,): 0.5}
    lz_deep = exact_log_z_1d(lambda x: eval_poly(np.atleast_2d(x).T, V_deep_1d))
    res_deep = certify_log_z_ti(
        dim=1, V0_poly={}, log_z0=lz0_1d, ell_poly=V_deep_1d,
        order=10, betas=[0.0, 0.1, 0.25, 0.5, 0.75, 1.0], adaptive_refine_steps=25,
    )
    _record_ti("1d_bimodal_deep", "adaptive(M=30)", res_deep, lz_deep)

    # 4. 2D Coupled Quartic
    V_2d: Poly = {
        (4, 0): -3.0, (2, 0): 2.5, (1, 0): 0.6,
        (0, 4): -3.0, (0, 2): 2.5, (0, 1): -0.5,
        (1, 1): 1.5,
    }
    lz_2d = exact_log_z_2d(lambda pts: eval_poly(pts, V_2d))
    res_2d_u = certify_log_z_ti(
        dim=2, V0_poly={}, log_z0=lz0_2d, ell_poly=V_2d,
        order=5, betas=list(np.linspace(0.0, 1.0, 11)),
    )
    _record_ti("2d_coupled_quartic", "uniform(M=10)", res_2d_u, lz_2d)
    res_2d_a = certify_log_z_ti(
        dim=2, V0_poly={}, log_z0=lz0_2d, ell_poly=V_2d,
        order=5, betas=[0.0, 0.25, 0.5, 0.75, 1.0], adaptive_refine_steps=12,
    )
    _record_ti("2d_coupled_quartic", "adaptive(M=16)", res_2d_a, lz_2d)

    # 5. 2D Non-Polynomial Bayesian Logistic Regression (exact Exp 3 dataset)
    W = np.array([
        [1.2, 0.5], [-0.8, 1.1], [0.9, -0.7], [-1.3, -0.4],
        [0.4, 1.4], [-0.6, -1.2], [1.5, -0.2], [-0.3, 0.9],
    ], dtype=np.float64)
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], dtype=np.float64)

    def V_log_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        out = -0.5 * (x1**2 + x2**2)
        for j in range(len(y)):
            eta = -y[j] * (W[j, 0] * x1 + W[j, 1] * x2)
            out = out - np.log1p(np.exp(eta))
        return out

    def V_log_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        out = -0.5 * (x1.pow_int(2) + x2.pow_int(2))
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            out = out - (1.0 + eta.exp()).log()
        return out

    def grad_log_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        g1, g2 = -1.0 * x1, -1.0 * x2
        for j in range(len(y)):
            eta = (-y[j] * W[j, 0]) * x1 + (-y[j] * W[j, 1]) * x2
            sig = 1.0 / (1.0 + (-eta).exp())
            g1 = g1 + (y[j] * W[j, 0]) * sig
            g2 = g2 + (y[j] * W[j, 1]) * sig
        return [g1, g2]

    lz_lr = exact_log_z_2d(V_log_np)
    for order_lr in [4, 5]:
        t_fit = time.perf_counter()
        V_hat = fit_chebyshev_poly(V_log_np, dim=2, deg=4)
        delta_v = certify_sup_norm_error(V_log_iv, grad_log_iv, V_hat, dim=2, n_subdiv=64)
        fit_sec = time.perf_counter() - t_fit
        res_lr = certify_log_z_ti(
            dim=2, V0_poly={}, log_z0=lz0_2d, ell_poly=V_hat,
            order=order_lr, betas=[0.0, 0.25, 0.5, 0.75, 1.0],
            delta_v=delta_v, adaptive_refine_steps=12,
        )
        _record_ti("2d_bayesian_logistic", f"adaptive(M=16)", res_lr, lz_lr, extra_time=fit_sec)

    for row in rows:
        print(
            f"  {row['target']:<22} {row['grid_type']:<15} r={row['order']:>2}: "
            f"[{row['log_z_lo']:+.5f}, {row['log_z_hi']:+.5f}] (true={row['log_z_true']:+.5f}, "
            f"w={row['width']:.4f}, t={row['total_time_sec']:.2f}s)"
        )

    _write_csv(DATA_DIR / "exp5_certified_logz.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Experiment 6: Zero-Truncation Unbounded R^d Rational Compactification (Prop. 2)
# ---------------------------------------------------------------------------

def run_exp6_unbounded_student_t() -> list[dict]:
    print("\n--- Experiment 6: Zero-Truncation Unbounded R^d Student-t Certification ---")
    rows: list[dict] = []

    def _record_unb(
        target: str,
        dim: int,
        observable: str,
        deg_surr: int,
        order: int,
        delta_w: float,
        cert_lo: float,
        cert_hi: float,
        truth: float,
        time_sec: float,
    ) -> None:
        ok = cert_lo <= truth <= cert_hi
        assert ok, f"Unbounded violation on {target} {observable}: [{cert_lo}, {cert_hi}] vs {truth}"
        rows.append({
            "target": target,
            "dim": dim,
            "observable": observable,
            "deg_surr": deg_surr,
            "order": order,
            "delta_w": delta_w,
            "cert_lo": cert_lo,
            "cert_hi": cert_hi,
            "truth": truth,
            "width": cert_hi - cert_lo,
            "time_sec": time_sec,
            "contains_truth": ok,
        })

    # Target 1: 1D Shifted Student-t3(0.7, 1.2) on all of R
    nu, mu, sigma, s = 3.0, 0.7, 1.2, 2.0
    inv_ns2 = 1.0 / (nu * sigma * sigma)

    def W_t1d_np(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        omx2 = 1.0 - x * x
        Q = omx2 * omx2 + inv_ns2 * (s * x - mu * omx2) ** 2
        return np.log(1.0 + x * x) - 0.5 * (nu + 1.0) * np.log(Q)

    mu_t1d_iv = Interval.from_fraction("0.7")
    sig_t1d_iv = Interval.from_fraction("1.2")
    inv_ns2_iv = Interval(1.0) / (Interval(nu) * sig_t1d_iv.pow_int(2))

    def W_t1d_iv(boxes: list[Interval]) -> Interval:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin = s * x - mu_t1d_iv * omx2
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        return (1.0 + x2).log() - (0.5 * (nu + 1.0)) * Q.log()

    def grad_W_t1d_iv(boxes: list[Interval]) -> list[Interval]:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin = s * x - mu_t1d_iv * omx2
        dlin = s + (2.0 * mu_t1d_iv) * x
        Q = omx2.pow_int(2) + inv_ns2_iv * lin.pow_int(2)
        dQ = (-4.0) * x * omx2 + (2.0 * inv_ns2_iv) * lin * dlin
        return [(2.0 * x) / (1.0 + x2) - (0.5 * (nu + 1.0)) * (dQ / Q)]

    Z_t1d, _ = integrate.quad(
        lambda x: ((1.0 - x * x) ** (nu - 1.0)) * math.exp(float(W_t1d_np(np.array([[x]]))[0])),
        -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
    )
    Ex_t1d, _ = integrate.quad(
        lambda x: x * ((1.0 - x * x) ** (nu - 1.0)) * math.exp(float(W_t1d_np(np.array([[x]]))[0])),
        -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
    )
    truth_x_t1d = Ex_t1d / Z_t1d
    truth_u_t1d = mu
    truth_u2_t1d = mu * mu + (nu / (nu - 2.0)) * sigma * sigma

    for deg_w, order in [(6, 8), (8, 10)]:
        t_fit = time.perf_counter()
        W_hat = fit_chebyshev_poly(W_t1d_np, dim=1, deg=deg_w)
        delta_w = certify_sup_norm_error(W_t1d_iv, grad_W_t1d_iv, W_hat, dim=1, n_subdiv=256)
        fit_sec = time.perf_counter() - t_fit

        b_x = transfer_nonpoly_bound(
            solve_dense_stein_sos(1, W_hat, {(1,): 1.0}, order=order, alphas_weight=[nu - 1.0]),
            osc_f=2.0, delta_v=delta_w,
        )
        _record_unb("1d_student_t3", 1, "E[X]", deg_w, order, delta_w, b_x.cert_lo, b_x.cert_hi, truth_x_t1d, fit_sec + b_x.solve_time_sec)

        u_lo, u_hi, dt_u = certify_rational_unbounded_moment(
            1, W_hat, [nu - 1.0], coord=0, power=1, scale=s, order=order, delta_w=delta_w
        )
        _record_unb("1d_student_t3", 1, "E[U] (raw)", deg_w, order, delta_w, u_lo, u_hi, truth_u_t1d, fit_sec + dt_u)

        if deg_w == 8:
            u2_lo, u2_hi, dt_u2 = certify_rational_unbounded_moment(
                1, W_hat, [nu - 1.0], coord=0, power=2, scale=s, order=order, delta_w=delta_w
            )
            _record_unb("1d_student_t3", 1, "E[U^2] (raw)", deg_w, order, delta_w, u2_lo, u2_hi, truth_u2_t1d, fit_sec + dt_u2)

    # Target 2: 1D Unbounded Bimodal Student-t3 Mixture on all of R
    w1, mu1, sig1 = 0.6, -2.0, 0.8
    w2, mu2, sig2 = 0.4, +2.5, 0.9
    nu_m, s_m = 3.0, 3.0
    lc1, lc2 = math.log(w1 / sig1), math.log(w2 / sig2)
    inv1, inv2 = 1.0 / (nu_m * sig1 * sig1), 1.0 / (nu_m * sig2 * sig2)

    def W_tmix_np(pts: np.ndarray) -> np.ndarray:
        x = pts[:, 0]
        omx2 = 1.0 - x * x
        Q1 = omx2 * omx2 + inv1 * (s_m * x - mu1 * omx2) ** 2
        Q2 = omx2 * omx2 + inv2 * (s_m * x - mu2 * omx2) ** 2
        return np.log(1.0 + x * x) + np.logaddexp(
            lc1 - 0.5 * (nu_m + 1.0) * np.log(Q1),
            lc2 - 0.5 * (nu_m + 1.0) * np.log(Q2),
        )

    w1_iv, sig1_iv = Interval.from_fraction("0.6"), Interval.from_fraction("0.8")
    w2_iv, sig2_iv = Interval.from_fraction("0.4"), Interval.from_fraction("0.9")
    lc1_iv, lc2_iv = (w1_iv / sig1_iv).log(), (w2_iv / sig2_iv).log()
    inv1_iv = Interval(1.0) / (Interval(nu_m) * sig1_iv.pow_int(2))
    inv2_iv = Interval(1.0) / (Interval(nu_m) * sig2_iv.pow_int(2))

    def W_tmix_iv(boxes: list[Interval]) -> Interval:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        Q1 = omx2.pow_int(2) + inv1_iv * (s_m * x - mu1 * omx2).pow_int(2)
        Q2 = omx2.pow_int(2) + inv2_iv * (s_m * x - mu2 * omx2).pow_int(2)
        return (1.0 + x2).log() + interval_logsumexp2(
            lc1_iv - (0.5 * (nu_m + 1.0)) * Q1.log(),
            lc2_iv - (0.5 * (nu_m + 1.0)) * Q2.log(),
        )

    def grad_W_tmix_iv(boxes: list[Interval]) -> list[Interval]:
        x = boxes[0]
        x2 = x.pow_int(2)
        omx2 = 1.0 - x2
        lin1, lin2 = s_m * x - mu1 * omx2, s_m * x - mu2 * omx2
        Q1 = omx2.pow_int(2) + inv1_iv * lin1.pow_int(2)
        Q2 = omx2.pow_int(2) + inv2_iv * lin2.pow_int(2)
        dQ1 = (-4.0) * x * omx2 + (2.0 * inv1_iv) * lin1 * (s_m + (2.0 * mu1) * x)
        dQ2 = (-4.0) * x * omx2 + (2.0 * inv2_iv) * lin2 * (s_m + (2.0 * mu2) * x)
        a1 = lc1_iv - (0.5 * (nu_m + 1.0)) * Q1.log()
        a2 = lc2_iv - (0.5 * (nu_m + 1.0)) * Q2.log()
        da1 = (-0.5 * (nu_m + 1.0)) * (dQ1 / Q1)
        da2 = (-0.5 * (nu_m + 1.0)) * (dQ2 / Q2)
        p1 = 1.0 / (1.0 + (a2 - a1).exp())
        p2 = 1.0 / (1.0 + (a1 - a2).exp())
        return [(2.0 * x) / (1.0 + x2) + p1 * da1 + p2 * da2]

    Z_tmix, _ = integrate.quad(
        lambda x: ((1.0 - x * x) ** (nu_m - 1.0)) * math.exp(float(W_tmix_np(np.array([[x]]))[0])),
        -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
    )
    Ex_tmix, _ = integrate.quad(
        lambda x: x * ((1.0 - x * x) ** (nu_m - 1.0)) * math.exp(float(W_tmix_np(np.array([[x]]))[0])),
        -1.0, 1.0, epsabs=1e-13, epsrel=1e-13, limit=200,
    )
    truth_x_tmix = Ex_tmix / Z_tmix
    truth_u_tmix = w1 * mu1 + w2 * mu2

    for deg_m, ord_m in [(10, 12), (14, 14)]:
        t_fit = time.perf_counter()
        W_hat_m = fit_chebyshev_poly(W_tmix_np, dim=1, deg=deg_m)
        delta_wm = certify_sup_norm_error(W_tmix_iv, grad_W_tmix_iv, W_hat_m, dim=1, n_subdiv=512)
        fit_sec = time.perf_counter() - t_fit

        b_xm = transfer_nonpoly_bound(
            solve_dense_stein_sos(1, W_hat_m, {(1,): 1.0}, order=ord_m, alphas_weight=[nu_m - 1.0]),
            osc_f=2.0, delta_v=delta_wm,
        )
        _record_unb("1d_bimodal_t3_mix", 1, "E[X]", deg_m, ord_m, delta_wm, b_xm.cert_lo, b_xm.cert_hi, truth_x_tmix, fit_sec + b_xm.solve_time_sec)

        um_lo, um_hi, dt_um = certify_rational_unbounded_moment(
            1, W_hat_m, [nu_m - 1.0], coord=0, power=1, scale=s_m, order=ord_m, delta_w=delta_wm
        )
        _record_unb("1d_bimodal_t3_mix", 1, "E[U] (raw)", deg_m, ord_m, delta_wm, um_lo, um_hi, truth_u_tmix, fit_sec + dt_um)

    # Target 3: 2D Coupled Unbounded Student-t3 Posterior on all of R^2
    nu2, s2, m1_2d, m2_2d, rho_c = 3.0, 2.0, 0.5, -0.4, 0.6

    def W_t2d_np(pts: np.ndarray) -> np.ndarray:
        x1, x2 = pts[:, 0], pts[:, 1]
        om1, om2 = 1.0 - x1 * x1, 1.0 - x2 * x2
        Q1 = om1 * om1 + (1.0 / nu2) * (s2 * x1 - m1_2d * om1) ** 2
        Q2 = om2 * om2 + (1.0 / nu2) * (s2 * x2 - m2_2d * om2) ** 2
        R1 = om1 * om1 + (s2 * x1) ** 2
        R2 = om2 * om2 + (s2 * x2) ** 2
        return (
            np.log(1.0 + x1 * x1) + np.log(1.0 + x2 * x2)
            - 0.5 * (nu2 + 1.0) * (np.log(Q1) + np.log(Q2))
            + rho_c * ((s2 * x1) / np.sqrt(R1)) * ((s2 * x2) / np.sqrt(R2))
        )

    inv_nu2_iv = Interval(1.0) / Interval(nu2)
    m2_2d_iv = Interval.from_fraction("-0.4")
    rho_c_iv = Interval.from_fraction("0.6")

    def W_t2d_iv(boxes: list[Interval]) -> Interval:
        x1, x2 = boxes[0], boxes[1]
        om1, om2 = 1.0 - x1.pow_int(2), 1.0 - x2.pow_int(2)
        Q1 = om1.pow_int(2) + inv_nu2_iv * (s2 * x1 - m1_2d * om1).pow_int(2)
        Q2 = om2.pow_int(2) + inv_nu2_iv * (s2 * x2 - m2_2d_iv * om2).pow_int(2)
        R1 = om1.pow_int(2) + (s2 * x1).pow_int(2)
        R2 = om2.pow_int(2) + (s2 * x2).pow_int(2)
        return (
            (1.0 + x1.pow_int(2)).log() + (1.0 + x2.pow_int(2)).log()
            - (0.5 * (nu2 + 1.0)) * (Q1.log() + Q2.log())
            + rho_c_iv * ((s2 * x1) / R1.sqrt()) * ((s2 * x2) / R2.sqrt())
        )

    def grad_W_t2d_iv(boxes: list[Interval]) -> list[Interval]:
        x1, x2 = boxes[0], boxes[1]
        om1, om2 = 1.0 - x1.pow_int(2), 1.0 - x2.pow_int(2)
        lin1, lin2 = s2 * x1 - m1_2d * om1, s2 * x2 - m2_2d_iv * om2
        Q1 = om1.pow_int(2) + inv_nu2_iv * lin1.pow_int(2)
        Q2 = om2.pow_int(2) + inv_nu2_iv * lin2.pow_int(2)
        dQ1 = (-4.0) * x1 * om1 + (2.0 * inv_nu2_iv) * lin1 * (s2 + (2.0 * m1_2d) * x1)
        dQ2 = (-4.0) * x2 * om2 + (2.0 * inv_nu2_iv) * lin2 * (s2 + (2.0 * m2_2d_iv) * x2)
        R1 = om1.pow_int(2) + (s2 * x1).pow_int(2)
        R2 = om2.pow_int(2) + (s2 * x2).pow_int(2)
        sR1, sR2 = R1.sqrt(), R2.sqrt()
        h1, h2 = (s2 * x1) / sR1, (s2 * x2) / sR2
        dh1 = s2 * (1.0 - x1.pow_int(4)) / (R1 * sR1)
        dh2 = s2 * (1.0 - x2.pow_int(4)) / (R2 * sR2)
        g1 = (2.0 * x1) / (1.0 + x1.pow_int(2)) - (0.5 * (nu2 + 1.0)) * (dQ1 / Q1) + rho_c_iv * dh1 * h2
        g2 = (2.0 * x2) / (1.0 + x2.pow_int(2)) - (0.5 * (nu2 + 1.0)) * (dQ2 / Q2) + rho_c_iv * h1 * dh2
        return [g1, g2]

    nodes, weights = np.polynomial.legendre.leggauss(80)
    g1, g2 = np.meshgrid(nodes, nodes, indexing="ij")
    pts2 = np.column_stack([g1.ravel(), g2.ravel()])
    w2_gl = np.outer(weights, weights).ravel()
    Wv = W_t2d_np(pts2)
    dens = (
        ((1.0 - pts2[:, 0] ** 2) ** (nu2 - 1.0))
        * ((1.0 - pts2[:, 1] ** 2) ** (nu2 - 1.0))
        * np.exp(Wv - np.max(Wv))
    )
    Z2 = float(np.sum(w2_gl * dens))
    truth_x1_2d = float(np.sum(w2_gl * pts2[:, 0] * dens)) / Z2
    truth_u1_2d = float(np.sum(w2_gl * (s2 * pts2[:, 0] / (1.0 - pts2[:, 0] ** 2)) * dens)) / Z2

    for deg_2d, ord_2d in [(6, 5), (8, 6)]:
        t_fit = time.perf_counter()
        W_hat_2d = fit_chebyshev_poly(W_t2d_np, dim=2, deg=deg_2d)
        delta_w2d = certify_sup_norm_error(W_t2d_iv, grad_W_t2d_iv, W_hat_2d, dim=2, n_subdiv=64)
        fit_sec = time.perf_counter() - t_fit

        bx = transfer_nonpoly_bound(
            solve_dense_stein_sos(2, W_hat_2d, {(1, 0): 1.0}, order=ord_2d, alphas_weight=[nu2 - 1.0, nu2 - 1.0]),
            osc_f=2.0, delta_v=delta_w2d,
        )
        _record_unb("2d_coupled_student_t3", 2, "E[X1]", deg_2d, ord_2d, delta_w2d, bx.cert_lo, bx.cert_hi, truth_x1_2d, fit_sec + bx.solve_time_sec)

        u1_lo, u1_hi, dt_u1 = certify_rational_unbounded_moment(
            2, W_hat_2d, [nu2 - 1.0, nu2 - 1.0], coord=0, power=1, scale=s2, order=ord_2d, delta_w=delta_w2d
        )
        _record_unb("2d_coupled_student_t3", 2, "E[U1] (raw)", deg_2d, ord_2d, delta_w2d, u1_lo, u1_hi, truth_u1_2d, fit_sec + dt_u1)

    for row in rows:
        print(
            f"  {row['target']:<22} {row['observable']:<13} d/r={row['deg_surr']:>2}/{row['order']:<2} "
            f"dW={row['delta_w']:.4f} [{row['cert_lo']:+.4f}, {row['cert_hi']:+.4f}] "
            f"(true={row['truth']:+.4f}, w={row['width']:.4f}, t={row['time_sec']:.2f}s)"
        )

    _write_csv(DATA_DIR / "exp6_unbounded_student_t.csv", rows)
    return rows


def main() -> None:
    t_start = time.perf_counter()
    exp1 = run_exp1_convergence()
    exp2 = run_exp2_mcmc_comparison()
    exp3 = run_exp3_nonpoly_transfer()
    exp4 = run_exp4_chordal_scaling()
    exp5 = run_exp5_certified_logz()
    exp6 = run_exp6_unbounded_student_t()

    # Count total Stein-SOS certified bounds and verify 0 violations
    sos_checks = (
        [r["contains_truth"] for r in exp1]
        + [r["contains_truth"] for r in exp2 if r["method"] == "Stein-SOS"]
        + [r["contains_truth"] for r in exp3]
        + [r["contains_truth"] for r in exp4]
        + [r["contains_truth"] for r in exp5]
        + [r["contains_truth"] for r in exp6]
    )
    n_total = len(sos_checks)
    n_violations = sum(1 for ok in sos_checks if not ok)
    assert n_violations == 0, f"Found {n_violations} containment violations!"

    summary = {
        "total_certified_bounds": n_total,
        "containment_violations": n_violations,
        "total_runtime_sec": time.perf_counter() - t_start,
        "exp1_rows": len(exp1),
        "exp2_rows": len(exp2),
        "exp3_rows": len(exp3),
        "exp4_rows": len(exp4),
        "exp5_rows": len(exp5),
        "exp6_rows": len(exp6),
    }
    with (DATA_DIR / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2, allow_nan=False)

    print(f"\n=== BENCHMARK COMPLETE: {n_total} certified bounds, {n_violations} violations, {summary['total_runtime_sec']:.1f}s ===")


if __name__ == "__main__":
    main()
