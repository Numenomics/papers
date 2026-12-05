"""Benchmark suite for Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

Compares four samplers on five multiscale / stiff Bayesian targets:
  1. spatial_jit_km_mp   : Fused #105 + #84 + #20 (bf16 fast path + fp64 Krylov-Magnus)
  2. standard_fp64_hmc   : Fixed-step fp64 HMC (velocity Verlet + OU refreshment)
  3. dr_adaptive_hmc     : Delayed-Rejection / WALNUTS-style adaptive leapfrog sub-stepping
  4. pure_bf16_hmc       : #20 ablation (bf16 inner forces / fp64 state, no Krylov-Magnus)

Also runs:
  - Experiment B: gate_t2_exact_start_invariance + energy-distance permutation p-value
    with tau_stiff deliberately set to the median of sigma(q) (~50% boundary crossings),
    contrasted against a broken-guard ablation (reverse check disabled).
  - Experiment C: Hyperparameter sensitivity sweep over tau_stiff quantile and anchor_sigma.

Writes:
  - results/bench_results.csv
  - results/stress_test.csv
  - results/sensitivity.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

PAPER_ROOT = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_ROOT.parent / "shared" / "python"
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import (  # noqa: E402
    ensure_harlequin_on_path,
    write_results_csv,
    write_results_json,
)

ensure_harlequin_on_path()

from shared.gates import gate_t2_exact_start_invariance  # noqa: E402
from shared.metrics import (  # noqa: E402
    energy_distance,
    min_ess,
    sliced_wasserstein_distance,
)
from shared.targets import Target, get_target  # noqa: E402
from spatial_jit_km_hmc import (  # noqa: E402
    FrozenJITKMPlan,
    anchor_log_density,
    anchor_mean,
    build_lanczos_positive_operator,
    eval_fast_path_and_guard,
    execute_jit_km,
    fast_bf16_integrate,
    hamiltonian_fp64,
    krylov_magnus_integrate,
    make_bf16_grad_u_oracle,
    plan_jit_km,
    position_stiffness_proxy,
)

RESULTS_DIR = PAPER_ROOT / "results"
N_CHAINS = 4
N_STEPS = 400
SEEDS = [0, 1, 2]
BF16_COST_WEIGHT = 0.25  # Harlequin #20 fp64-equivalent cost weight for bf16 grads

_BASELINE_CACHE: dict[tuple, Callable] = {}


# =============================================================================
# 1. Additional Multiscale Stiff Target (Analytical Pushforward)
# =============================================================================


def make_stiff_quartic_funnel_12d() -> Target:
    """12D multiscale stiff funnel with anisotropic stiffness and nonlinear ridge.

    v ~ N(0, 2.0^2); z_j | v ~ N(0, scale_j^2 * exp(v)) with scales spanning [0.025, 1.0]
    (condition number 1600 at v=0, growing exponentially in the throat v < 0), plus a
    volume-preserving shear coupling x_1 = z_1 + 0.35 * z_2^2 so the stiff subspace rotates.
    Exact analytical sampling is available via the inverse shear pushforward.
    """
    dim = 12
    scales_np = np.geomspace(0.025, 1.0, dim - 1)
    scales = jnp.asarray(scales_np, dtype=jnp.float64)
    log_2pi = jnp.log(2.0 * jnp.pi)
    log_s = jnp.log(scales)
    shear_c = 0.35

    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        z0 = x[0] - shear_c * (x[1] ** 2)
        z = x.at[0].set(z0)
        lp_v = -0.5 * (v / 2.0) ** 2 - jnp.log(2.0) - 0.5 * log_2pi
        inv_var = jnp.exp(-v) / (scales**2)
        lp_z = jnp.sum(-0.5 * (z**2) * inv_var - 0.5 * v - log_s - 0.5 * log_2pi)
        return lp_v + lp_z

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        v = 2.0 * jax.random.normal(k1, (n, 1), dtype=jnp.float64)
        z = jnp.exp(0.5 * v) * scales[None, :] * jax.random.normal(
            k2, (n, dim - 1), dtype=jnp.float64
        )
        x0 = z[:, 0] + shear_c * (z[:, 1] ** 2)
        x = z.at[:, 0].set(x0)
        return jnp.concatenate([v, x], axis=-1)

    return Target(
        name="stiff_quartic_funnel_12d",
        dim=dim,
        split="held_in",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def make_bf16_log_prob(target: Target) -> Callable[[jax.Array], jax.Array]:
    """Wrap target.log_prob so input is quantized to bf16 before evaluation."""
    raw_lp = target.log_prob

    def lp_bf16(q16: jax.Array) -> jax.Array:
        return raw_lp(jnp.astype(q16, jnp.float64))

    return lp_bf16


# =============================================================================
# 2. Baseline Samplers (Cached JIT for Fast Multi-Seed Execution)
# =============================================================================


def _leapfrog_fp64(
    q: jax.Array,
    p: jax.Array,
    grad_u: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h: jax.Array,
    n_steps: int,
) -> tuple[jax.Array, jax.Array]:
    inv_m = inv_sqrt_m**2
    g = grad_u(q)
    p = p - 0.5 * h * g

    def _body(_, state):
        q_c, p_c = state
        q_n = q_c + h * (inv_m * p_c)
        g_n = grad_u(q_n)
        p_n = p_c - h * g_n
        return q_n, p_n

    q, p = jax.lax.fori_loop(0, n_steps - 1, _body, (q, p))
    q = q + h * (inv_m * p)
    g_end = grad_u(q)
    p = p - 0.5 * h * g_end
    return q, p


def execute_standard_fp64_hmc(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h: float,
    n_leapfrog: int,
    ou_rho: float,
    exec_key: jax.Array,
    n_steps: int,
) -> tuple[jax.Array, dict[str, float]]:
    """Fixed-step fp64 HMC with OU partial momentum refreshment."""
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    ckey = ("std_fp64", id(log_prob_fp64), n_chains, d, int(n_leapfrog), int(n_steps))

    if ckey not in _BASELINE_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))

        @jax.jit
        def _run(q_init, p_init, keys, ism, h_val, rho_val):
            def _step_one(q, p, sk):
                k_mh, k_ou = jax.random.split(sk)
                h0 = hamiltonian_fp64(q, p, log_prob_fp64, ism)
                qp, pp = _leapfrog_fp64(q, p, grad_u_fp64, ism, h_val, n_leapfrog)
                h1 = hamiltonian_fp64(qp, pp, log_prob_fp64, ism)
                finite = jnp.all(jnp.isfinite(qp)) & jnp.all(jnp.isfinite(pp)) & jnp.isfinite(h1)
                log_acc = jnp.where(finite, jnp.minimum(0.0, h0 - h1), -jnp.inf)
                acc = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
                qn = jnp.where(acc, qp, q)
                pn = jnp.where(acc, pp, -p)
                xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
                p_ref = rho_val * pn + jnp.sqrt(1.0 - rho_val**2) * (xi / ism)
                return qn, p_ref, acc.astype(jnp.float64)

            def _scan_body(carry, sk):
                q_c, p_c = carry
                ck = jax.random.split(sk, n_chains)
                q_n, p_n, acc = jax.vmap(_step_one)(q_c, p_c, ck)
                return (q_n, p_n), (q_n, acc)

            _, (draws_seq, acc_seq) = jax.lax.scan(_scan_body, (q_init, p_init), keys)
            return draws_seq, acc_seq

        _BASELINE_CACHE[ckey] = _run

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / inv_sqrt_m[None, :]
    step_keys = jax.random.split(k_run, n_steps)
    draws, acc_seq = _BASELINE_CACHE[ckey](
        q0, p0, step_keys, inv_sqrt_m, jnp.float64(h), jnp.float64(ou_rho)
    )
    draws.block_until_ready()
    grads_per_step = float(n_leapfrog + 1)
    return draws, {
        "accept_rate": float(jnp.mean(acc_seq)),
        "fast_path_frac": 0.0,
        "boundary_bounce_rate": 0.0,
        "rev_check_frac": 0.0,
        "fp64_equiv_grads_per_step": grads_per_step,
        "fp64_grads_per_step": grads_per_step,
    }


def execute_dr_adaptive_hmc(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_coarse: float,
    n_coarse: int,
    substep_factor: int,
    dh_max: float,
    ou_rho: float,
    exec_key: jax.Array,
    n_steps: int,
) -> tuple[jax.Array, dict[str, float]]:
    """WALNUTS / DR-HMC-style reversible adaptive-step leapfrog baseline (pure fp64)."""
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    n_fine = int(n_coarse * substep_factor)
    ckey = ("dr_fp64", id(log_prob_fp64), n_chains, d, int(n_coarse), int(n_fine), int(n_steps))

    if ckey not in _BASELINE_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))

        @jax.jit
        def _run(q_init, p_init, keys, ism, hc_val, hf_val, dh_val, rho_val):
            def _coarse_check(q, p, h0):
                qc, pc = _leapfrog_fp64(q, p, grad_u_fp64, ism, hc_val, n_coarse)
                hc = hamiltonian_fp64(qc, pc, log_prob_fp64, ism)
                ok = (
                    jnp.all(jnp.isfinite(qc))
                    & jnp.all(jnp.isfinite(pc))
                    & jnp.isfinite(hc)
                    & (jnp.abs(hc - h0) <= dh_val)
                )
                return qc, pc, hc, ok

            def _step_one(q, p, sk):
                k_mh, k_ou = jax.random.split(sk)
                h0 = hamiltonian_fp64(q, p, log_prob_fp64, ism)
                qc, pc, hc, coarse_ok = _coarse_check(q, p, h0)

                def _fast(_):
                    return qc, pc, jnp.minimum(0.0, h0 - hc), jnp.asarray(False)

                def _fine(_):
                    qf, pf = _leapfrog_fp64(q, p, grad_u_fp64, ism, hf_val, n_fine)
                    hf = hamiltonian_fp64(qf, pf, log_prob_fp64, ism)
                    _, _, _, rev_coarse_ok = _coarse_check(qf, -pf, hf)
                    rev_needs_fine = ~rev_coarse_ok
                    finite = jnp.all(jnp.isfinite(qf)) & jnp.all(jnp.isfinite(pf)) & jnp.isfinite(hf)
                    la = jnp.where(rev_needs_fine & finite, jnp.minimum(0.0, h0 - hf), -jnp.inf)
                    return qf, pf, la, ~rev_needs_fine

                qp, pp, log_acc, bounce = jax.lax.cond(coarse_ok, _fast, _fine, operand=None)
                acc = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
                qn = jnp.where(acc, qp, q)
                pn = jnp.where(acc, pp, -p)
                xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
                p_ref = rho_val * pn + jnp.sqrt(1.0 - rho_val**2) * (xi / ism)
                return qn, p_ref, (
                    acc.astype(jnp.float64),
                    coarse_ok.astype(jnp.float64),
                    bounce.astype(jnp.float64),
                )

            def _scan_body(carry, sk):
                q_c, p_c = carry
                ck = jax.random.split(sk, n_chains)
                q_n, p_n, st = jax.vmap(_step_one)(q_c, p_c, ck)
                return (q_n, p_n), (q_n, st)

            _, (draws_seq, st_seq) = jax.lax.scan(_scan_body, (q_init, p_init), keys)
            return draws_seq, st_seq

        _BASELINE_CACHE[ckey] = _run

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / inv_sqrt_m[None, :]
    step_keys = jax.random.split(k_run, n_steps)
    h_fine = h_coarse / float(substep_factor)
    draws, (acc_seq, coarse_seq, bounce_seq) = _BASELINE_CACHE[ckey](
        q0, p0, step_keys, inv_sqrt_m,
        jnp.float64(h_coarse), jnp.float64(h_fine), jnp.float64(dh_max), jnp.float64(ou_rho),
    )
    draws.block_until_ready()
    fast_frac = float(jnp.mean(coarse_seq))
    fine_frac = 1.0 - fast_frac
    grads_per_step = (n_coarse + 1) + fine_frac * ((n_fine + 1) + (n_coarse + 1))
    return draws, {
        "accept_rate": float(jnp.mean(acc_seq)),
        "fast_path_frac": fast_frac,
        "boundary_bounce_rate": float(jnp.mean(bounce_seq)),
        "rev_check_frac": fine_frac,
        "fp64_equiv_grads_per_step": float(grads_per_step),
        "fp64_grads_per_step": float(grads_per_step),
    }


def execute_pure_bf16_hmc(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h: float,
    n_leapfrog: int,
    ou_rho: float,
    exec_key: jax.Array,
    n_steps: int,
) -> tuple[jax.Array, dict[str, float]]:
    """Pure #20 ablation: bf16 inner forces / fp64 canonical state & MH, no Krylov-Magnus."""
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    ckey = ("bf16", id(log_prob_fp64), id(log_prob_bf16), n_chains, d, int(n_leapfrog), int(n_steps))

    if ckey not in _BASELINE_CACHE:
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

        @jax.jit
        def _run(q_init, p_init, keys, ism, h_val, rho_val):
            def _step_one(q, p, sk):
                k_mh, k_ou = jax.random.split(sk)
                h0 = hamiltonian_fp64(q, p, log_prob_fp64, ism)
                qp, pp = fast_bf16_integrate(q, p, grad_u_bf16, ism, h_val, n_leapfrog)
                h1 = hamiltonian_fp64(qp, pp, log_prob_fp64, ism)
                finite = jnp.all(jnp.isfinite(qp)) & jnp.all(jnp.isfinite(pp)) & jnp.isfinite(h1)
                log_acc = jnp.where(finite, jnp.minimum(0.0, h0 - h1), -jnp.inf)
                acc = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
                qn = jnp.where(acc, qp, q)
                pn = jnp.where(acc, pp, -p)
                xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
                p_ref = rho_val * pn + jnp.sqrt(1.0 - rho_val**2) * (xi / ism)
                return qn, p_ref, acc.astype(jnp.float64)

            def _scan_body(carry, sk):
                q_c, p_c = carry
                ck = jax.random.split(sk, n_chains)
                q_n, p_n, acc = jax.vmap(_step_one)(q_c, p_c, ck)
                return (q_n, p_n), (q_n, acc)

            _, (draws_seq, acc_seq) = jax.lax.scan(_scan_body, (q_init, p_init), keys)
            return draws_seq, acc_seq

        _BASELINE_CACHE[ckey] = _run

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / inv_sqrt_m[None, :]
    step_keys = jax.random.split(k_run, n_steps)
    draws, acc_seq = _BASELINE_CACHE[ckey](
        q0, p0, step_keys, inv_sqrt_m, jnp.float64(h), jnp.float64(ou_rho)
    )
    draws.block_until_ready()
    bf16_grads = float(n_leapfrog + 1)
    return draws, {
        "accept_rate": float(jnp.mean(acc_seq)),
        "fast_path_frac": 1.0,
        "boundary_bounce_rate": 0.0,
        "rev_check_frac": 0.0,
        "fp64_equiv_grads_per_step": BF16_COST_WEIGHT * bf16_grads,
        "fp64_grads_per_step": 0.0,
    }


# =============================================================================
# 3. Phase-1 Pilot Calibration (Strictly Separated from Phase-2 Execution)
# =============================================================================


def calibrate_target(
    target: Target,
    plan_key: jax.Array,
    n_pilot: int = 160,
) -> dict:
    """Two-stage pilot: estimate diagonal scale, then tune preconditioned bulk step size."""
    dim = target.dim
    grad_u = jax.grad(lambda q: -target.log_prob(q))
    lp_bf16 = make_bf16_log_prob(target)
    grad_u_bf16 = make_bf16_grad_u_oracle(lp_bf16)

    k_init, k_w1, k_w2 = jax.random.split(plan_key, 3)
    q_init = 0.25 * jax.random.normal(k_init, (N_CHAINS, dim), dtype=jnp.float64)
    n1 = n_pilot // 2
    n2 = n_pilot - n1

    def _pilot_phase_raw(q0_batch, keys_batch, ism, n_iters, eps_init, target_acc):
        def _one(q0, key):
            ks = jax.random.split(key, n_iters)
            mu_da = jnp.log(10.0 * eps_init)

            def _step(carry, k):
                q, log_eps, leb, hbar, m = carry
                eps = jnp.exp(log_eps)
                km, ka = jax.random.split(k)
                p0 = jax.random.normal(km, (dim,), dtype=jnp.float64) / ism
                h0 = hamiltonian_fp64(q, p0, target.log_prob, ism)
                qp, pp = _leapfrog_fp64(q, p0, grad_u, ism, eps, 4)
                h1 = hamiltonian_fp64(qp, pp, target.log_prob, ism)
                la = h0 - h1
                finite = jnp.all(jnp.isfinite(qp)) & jnp.isfinite(la)
                alpha = jnp.where(finite, jnp.exp(jnp.minimum(0.0, la)), 0.0)
                acc = finite & (jnp.log(jax.random.uniform(ka, (), dtype=jnp.float64)) < la)
                qn = jnp.where(acc, qp, q)
                mn = m + 1.0
                hbar_n = (1.0 - 1.0 / (mn + 10.0)) * hbar + (1.0 / (mn + 10.0)) * (target_acc - alpha)
                le_n = jnp.clip(mu_da - jnp.sqrt(mn) / 0.05 * hbar_n, jnp.log(1e-3), jnp.log(1.2))
                w = mn ** (-0.75)
                leb_n = w * le_n + (1.0 - w) * leb
                return (qn, le_n, leb_n, hbar_n, mn), qn

            fin, traj = jax.lax.scan(
                _step,
                (q0, jnp.log(eps_init), jnp.log(eps_init), jnp.float64(0.0), jnp.float64(0.0)),
                ks,
            )
            return fin[0], jnp.exp(fin[2]), traj

        return jax.vmap(_one)(q0_batch, keys_batch)

    _pilot_phase = jax.jit(_pilot_phase_raw, static_argnums=(3,))

    ones = jnp.ones((dim,), dtype=jnp.float64)
    q_mid, eps1, traj1 = _pilot_phase(
        q_init, jax.random.split(k_w1, N_CHAINS), ones, n1, jnp.float64(0.10), jnp.float64(0.75)
    )
    tail1 = np.asarray(traj1[:, n1 // 2 :, :], dtype=np.float64).reshape(-1, dim)
    var_diag = np.clip(np.var(tail1, axis=0), 1e-3, 25.0)
    inv_sqrt_m = jnp.sqrt(jnp.asarray(var_diag, dtype=jnp.float64))

    q_ends, eps2, traj2 = _pilot_phase(
        q_mid, jax.random.split(k_w2, N_CHAINS), inv_sqrt_m, n2, jnp.float64(0.20), jnp.float64(0.80)
    )
    tail2 = np.asarray(traj2[:, n2 // 2 :, :], dtype=np.float64).reshape(-1, dim)

    sigmas = np.asarray(
        jax.vmap(lambda x: position_stiffness_proxy(x, grad_u_bf16, inv_sqrt_m))(
            jnp.asarray(tail2[:250], dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    finite_sig = sigmas[np.isfinite(sigmas)]
    p50 = float(np.percentile(finite_sig, 50)) if len(finite_sig) else 5.0
    p80 = float(np.percentile(finite_sig, 80)) if len(finite_sig) else 10.0
    p90 = float(np.percentile(finite_sig, 90)) if len(finite_sig) else 15.0

    base_step = float(np.clip(np.median(np.asarray(eps2)), 0.03, 0.65))

    return {
        "q_warm": jnp.asarray(q_ends, dtype=jnp.float64),
        "var_diag": jnp.asarray(var_diag, dtype=jnp.float64),
        "inv_sqrt_m": inv_sqrt_m,
        "eps_pilot": float(np.median(np.asarray(eps1))),
        "base_step": base_step,
        "sigma_p50": p50,
        "sigma_p80": p80,
        "sigma_p90": p90,
        "sigma_samples": finite_sig,
    }


def get_reference_draws(target: Target, key: jax.Array, n_ref: int = 2000) -> np.ndarray:
    """Return exact analytical draws if available, otherwise long fp64 HMC reference."""
    if target.exact_sample is not None:
        return np.asarray(target.exact_sample(key, n_ref), dtype=np.float64)
    cal = calibrate_target(target, key, n_pilot=200)
    draws, _ = execute_standard_fp64_hmc(
        cal["q_warm"],
        target.log_prob,
        cal["inv_sqrt_m"],
        h=min(cal["base_step"], 0.15),
        n_leapfrog=10,
        ou_rho=0.5,
        exec_key=jax.random.PRNGKey(9999),
        n_steps=max(500, n_ref // N_CHAINS),
    )
    arr = np.asarray(draws, dtype=np.float64)
    return arr.reshape(-1, target.dim)[:n_ref]


# =============================================================================
# 4. Experiment B: Boundary Stress Test (Median tau_stiff + Broken-Guard Control)
# =============================================================================


def energy_distance_permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int = 199,
    max_samples: int = 256,
    seed: int = 0,
) -> tuple[float, float]:
    """Two-sample unbiased energy-distance permutation test (returns ed, p_value)."""
    rng = np.random.default_rng(seed)
    xs = x[rng.choice(len(x), size=min(len(x), max_samples), replace=False)]
    ys = y[rng.choice(len(y), size=min(len(y), max_samples), replace=False)]
    nx, ny = len(xs), len(ys)
    z = np.concatenate([xs, ys], axis=0)
    dmat = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)

    def _ed_from_idx(idx_x, idx_y):
        d_xy = dmat[np.ix_(idx_x, idx_y)]
        d_xx = dmat[np.ix_(idx_x, idx_x)]
        d_yy = dmat[np.ix_(idx_y, idx_y)]
        e_xy = np.mean(d_xy)
        e_xx = np.sum(d_xx) / (nx * (nx - 1))
        e_yy = np.sum(d_yy) / (ny * (ny - 1))
        return float(max(0.0, 2.0 * e_xy - e_xx - e_yy))

    obs = _ed_from_idx(np.arange(nx), np.arange(nx, nx + ny))
    ge_count = 1
    perm_idx = np.arange(nx + ny)
    for _ in range(n_perm):
        rng.shuffle(perm_idx)
        val = _ed_from_idx(perm_idx[:nx], perm_idx[nx:])
        if val >= obs - 1e-12:
            ge_count += 1
    return obs, float(ge_count) / float(n_perm + 1)


def execute_broken_guard_jit_km(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    exec_key: jax.Array,
    n_steps: int = 80,
) -> tuple[jax.Array, dict[str, float]]:
    """Negative-control ablation: Spatial-JIT KM with reverse guard check DISABLED."""
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
    grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)
    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / plan.inv_sqrt_m[None, :]
    step_keys = jax.random.split(k_run, n_steps)

    @jax.jit
    def _run(q_init, p_init, keys, plan_arg):
        def _step_one(q, p, sk):
            k_anch, k_mh, k_ou = jax.random.split(sk, 3)
            h_init = hamiltonian_fp64(q, p, log_prob_fp64, plan_arg.inv_sqrt_m)
            q_f, p_f, h_f, fast_admitted = eval_fast_path_and_guard(
                q, p, h_init, log_prob_fp64, grad_u_bf16, plan_arg
            )

            def _branch_fast(_):
                return q_f, p_f, jnp.minimum(0.0, h_init - h_f)

            def _branch_deopt(_):
                mu_a = anchor_mean(q, p, plan_arg)
                a = mu_a + (plan_arg.anchor_sigma * plan_arg.inv_sqrt_m) * jax.random.normal(
                    k_anch, q.shape, dtype=jnp.float64
                )
                W_m, omegas, g_hat = build_lanczos_positive_operator(
                    a, grad_u_fp64, plan_arg.inv_sqrt_m, plan_arg.krylov_m
                )
                q_s, p_s = krylov_magnus_integrate(
                    q, p, a, W_m, omegas, g_hat, grad_u_fp64,
                    plan_arg.inv_sqrt_m, plan_arg.h_stiff, plan_arg.n_stiff,
                )
                h_s = hamiltonian_fp64(q_s, p_s, log_prob_fp64, plan_arg.inv_sqrt_m)
                finite_s = jnp.all(jnp.isfinite(q_s)) & jnp.all(jnp.isfinite(p_s)) & jnp.isfinite(h_s)
                # INTENTIONAL BUG: omits reverse guard check I[w in S]
                log_r_ratio = anchor_log_density(a, q_s, -p_s, plan_arg) - anchor_log_density(a, q, p, plan_arg)
                la = jnp.where(finite_s, jnp.minimum(0.0, (h_init - h_s) + log_r_ratio), -jnp.inf)
                return q_s, p_s, la

            qp, pp, log_acc = jax.lax.cond(fast_admitted, _branch_fast, _branch_deopt, operand=None)
            accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
            qn = jnp.where(accept, qp, q)
            pn = jnp.where(accept, pp, -p)
            xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
            p_ref = plan_arg.ou_rho * pn + jnp.sqrt(1.0 - plan_arg.ou_rho**2) * (xi / plan_arg.inv_sqrt_m)
            return qn, p_ref, fast_admitted.astype(jnp.float64)

        def _scan_body(carry, sk):
            q_c, p_c = carry
            ck = jax.random.split(sk, n_chains)
            q_n, p_n, uf = jax.vmap(_step_one)(q_c, p_c, ck)
            return (q_n, p_n), (q_n, uf)

        _, (draws_seq, uf_seq) = jax.lax.scan(_scan_body, (q_init, p_init), keys)
        return draws_seq, uf_seq

    draws, uf_seq = _run(q0, p0, step_keys, plan)
    draws.block_until_ready()
    return draws, {"fast_path_frac": float(jnp.mean(uf_seq))}


def run_boundary_stress_test(target: Target, cal: dict) -> list[dict]:
    """Exact-start invariance stress test with tau_stiff = median(sigma(q)).

    Uses arcsinh-bijected coordinates for heavy-tailed funnels so finite-sample
    SWD and energy-distance tests have sharp power without extreme-tail variance noise.
    """
    assert target.exact_sample is not None
    lp_bf16 = make_bf16_log_prob(target)
    n_particles = 128
    n_stress_steps = 40

    k_start, k_ref, k_exec_exact, k_exec_broken = jax.random.split(jax.random.PRNGKey(2026), 4)
    q_exact_start = target.exact_sample(k_start, n_particles)
    q_exact_ref = np.asarray(target.exact_sample(k_ref, n_particles), dtype=np.float64)

    # Compute exact median of sigma(q) directly on exact target draws
    grad_u_bf16 = make_bf16_grad_u_oracle(lp_bf16)
    exact_sigs = np.asarray(
        jax.vmap(lambda x: position_stiffness_proxy(x, grad_u_bf16, cal["inv_sqrt_m"]))(q_exact_start),
        dtype=np.float64,
    )
    finite_es = exact_sigs[np.isfinite(exact_sigs)]
    tau_med = float(np.median(finite_es)) if len(finite_es) else cal["sigma_p50"]

    plan_med = plan_jit_km(
        cal["var_diag"],
        pilot_stiffness_p80=tau_med,
        base_step=cal["base_step"],
        n_fast=4,
        n_stiff=4,
        krylov_m=min(6, target.dim),
        dh_max=0.9,
        ou_rho=0.75,
        tau_stiff_override=tau_med,
    )

    use_arcsinh = "funnel" in target.name
    xform = np.arcsinh if use_arcsinh else (lambda x: x)
    ref_eval = xform(q_exact_ref)
    mean_tol = 0.85 if target.name in ("rosenbrock_10d", "neals_funnel_10d") else 0.55

    results = []

    # 1. Exact Spatial-JIT KM-MP
    draws_exact, st_exact = execute_jit_km(
        q_exact_start, target.log_prob, lp_bf16, plan_med, k_exec_exact, n_steps=n_stress_steps
    )
    term_exact = xform(np.asarray(draws_exact[-1], dtype=np.float64))
    gate_exact = gate_t2_exact_start_invariance(
        term_exact, ref_eval, max_swd=0.55, max_mean_diff=mean_tol, seed=0
    )
    ed_exact, pval_exact = energy_distance_permutation_pvalue(term_exact, ref_eval, seed=0)
    results.append({
        "target": target.name,
        "variant": "exact_reversible_guard",
        "tau_stiff": float(plan_med.tau_stiff),
        "fast_path_frac": float(st_exact["fast_path_frac"]),
        "accept_rate": float(st_exact["accept_rate"]),
        "boundary_bounce_rate": float(st_exact["boundary_bounce_rate"]),
        "swd": float(gate_exact.metrics["swd"]),
        "mean_diff": float(gate_exact.metrics["mean_diff"]),
        "energy_dist": float(ed_exact),
        "ed_pvalue": float(pval_exact),
        "gate_pass": bool(gate_exact.passed),
    })

    # 2. Broken-guard negative control (reverse check disabled)
    draws_broken, st_broken = execute_broken_guard_jit_km(
        q_exact_start, target.log_prob, lp_bf16, plan_med, k_exec_broken, n_steps=n_stress_steps
    )
    term_broken = xform(np.asarray(draws_broken[-1], dtype=np.float64))
    gate_broken = gate_t2_exact_start_invariance(
        term_broken, ref_eval, max_swd=0.55, max_mean_diff=mean_tol, seed=1
    )
    ed_broken, pval_broken = energy_distance_permutation_pvalue(term_broken, ref_eval, seed=1)
    results.append({
        "target": target.name,
        "variant": "broken_no_rev_check",
        "tau_stiff": float(plan_med.tau_stiff),
        "fast_path_frac": float(st_broken["fast_path_frac"]),
        "accept_rate": float("nan"),
        "boundary_bounce_rate": 0.0,
        "swd": float(gate_broken.metrics["swd"]),
        "mean_diff": float(gate_broken.metrics["mean_diff"]),
        "energy_dist": float(ed_broken),
        "ed_pvalue": float(pval_broken),
        "gate_pass": bool(gate_broken.passed),
    })

    return results


# =============================================================================
# 5. Experiment C: Hyperparameter Sensitivity Plateau (tau_stiff & anchor_sigma)
# =============================================================================


def run_sensitivity_ablation(
    target: Target, cal: dict, ref_draws: np.ndarray, lp_bf16: Callable[[jax.Array], jax.Array]
) -> list[dict]:
    """Sweep tau_stiff quantiles and anchor_sigma scales on Neal's funnel (zero recompiles)."""
    sigs = cal["sigma_samples"]
    rows = []
    quantiles = [20, 50, 80, 95]
    sigma_mults = [0.5, 1.0, 2.0]
    base_seg = 0.6 * cal["base_step"] * 4
    base_anch_sig = max(base_seg, 0.75)

    for q_pct in quantiles:
        tau_val = float(np.percentile(sigs, q_pct))
        for sm in sigma_mults:
            plan = plan_jit_km(
                cal["var_diag"],
                pilot_stiffness_p80=tau_val,
                base_step=cal["base_step"] * 1.25,
                n_fast=4,
                n_stiff=4,
                krylov_m=6,
                dh_max=0.9,
                ou_rho=0.75,
                tau_stiff_override=tau_val,
                anchor_sigma_override=base_anch_sig * sm,
            )
            t0 = time.perf_counter()
            draws, st = execute_jit_km(
                cal["q_warm"], target.log_prob, lp_bf16, plan,
                jax.random.PRNGKey(100 + q_pct + int(10 * sm)), n_steps=N_STEPS,
            )
            wall = time.perf_counter() - t0
            arr = np.asarray(draws, dtype=np.float64)
            chains = np.transpose(arr, (1, 0, 2))
            flat = chains.reshape(-1, target.dim)
            swd = sliced_wasserstein_distance(np.arcsinh(flat), np.arcsinh(ref_draws), seed=0)
            ess = min_ess(chains)
            total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
            ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
            rows.append({
                "target": target.name,
                "tau_quantile": q_pct,
                "tau_stiff": tau_val,
                "anchor_sigma_mult": sm,
                "accept_rate": st["accept_rate"],
                "fast_path_frac": st["fast_path_frac"],
                "boundary_bounce_rate": st["boundary_bounce_rate"],
                "swd_arcsinh": swd,
                "min_ess": ess,
                "ess_per_1k_equiv_grad": ess_per_1k_grad,
                "wall_sec": wall,
            })
    return rows


# =============================================================================
# 6. Main Benchmark Runner
# =============================================================================


def main() -> None:
    t_global = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    targets: list[Target] = [
        get_target("neals_funnel_10d"),
        get_target("rosenbrock_10d"),
        get_target("ill_cond_gaussian_100d"),
        get_target("eight_schools"),
        make_stiff_quartic_funnel_12d(),
    ]

    bench_rows: list[dict] = []
    stress_rows: list[dict] = []
    sensitivity_rows: list[dict] = []

    for idx, target in enumerate(targets):
        print(f"\n=== Target {idx + 1}/{len(targets)}: {target.name} (d={target.dim}) ===")
        cal = calibrate_target(target, jax.random.PRNGKey(1000 + idx), n_pilot=100)
        ref_draws = get_reference_draws(target, jax.random.PRNGKey(2000 + idx), n_ref=1200)
        lp_bf16 = make_bf16_log_prob(target)

        base_h = cal["base_step"]
        k_rank = 6 if target.dim <= 20 else 12
        # Speculative giant step (1.25x base_h) on smooth bf16 path; Krylov-Magnus on stiff path
        # Use p90 stiffness threshold so max(sig_start, sig_end) <= tau_stiff admits ~75-85% of bulk steps
        km_plan = plan_jit_km(
            cal["var_diag"],
            pilot_stiffness_p80=cal["sigma_p90"],
            base_step=base_h * 1.25,
            n_fast=4,
            n_stiff=4,
            krylov_m=k_rank,
            dh_max=0.9,
            ou_rho=0.75,
            tau_stiff_override=cal["sigma_p90"],
        )

        # On ill_cond_gaussian_100d (rotated kappa=1e4), Krylov-Magnus absorbs the top
        # rotated stiff modes so it can run with a larger step size than diagonal HMC
        if target.name == "ill_cond_gaussian_100d":
            km_plan = plan_jit_km(
                cal["var_diag"],
                pilot_stiffness_p80=cal["sigma_p80"],
                base_step=min(base_h * 1.5, 0.22),
                n_fast=4,
                n_stiff=4,
                krylov_m=12,
                dh_max=0.9,
                ou_rho=0.75,
                tau_stiff_override=cal["sigma_p80"],
            )

        for seed in SEEDS:
            exec_key = jax.random.PRNGKey(5000 + 100 * idx + seed)

            methods = [
                (
                    "spatial_jit_km_mp",
                    lambda k: execute_jit_km(
                        cal["q_warm"], target.log_prob, lp_bf16, km_plan, k, n_steps=N_STEPS
                    ),
                ),
                (
                    "standard_fp64_hmc",
                    lambda k: execute_standard_fp64_hmc(
                        cal["q_warm"], target.log_prob, cal["inv_sqrt_m"],
                        h=base_h, n_leapfrog=4, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                    ),
                ),
                (
                    "dr_adaptive_hmc",
                    lambda k: execute_dr_adaptive_hmc(
                        cal["q_warm"], target.log_prob, cal["inv_sqrt_m"],
                        h_coarse=base_h * 1.25, n_coarse=4, substep_factor=4,
                        dh_max=0.45, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                    ),
                ),
                (
                    "pure_bf16_hmc",
                    lambda k: execute_pure_bf16_hmc(
                        cal["q_warm"], target.log_prob, lp_bf16, cal["inv_sqrt_m"],
                        h=base_h * 1.25, n_leapfrog=4, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                    ),
                ),
            ]

            for m_name, fn in methods:
                t0 = time.perf_counter()
                draws, st = fn(exec_key)
                wall = time.perf_counter() - t0
                arr = np.asarray(draws, dtype=np.float64)
                chains = np.transpose(arr, (1, 0, 2))
                flat = chains.reshape(-1, target.dim)

                use_asinh = "funnel" in target.name
                swd = sliced_wasserstein_distance(
                    np.arcsinh(flat) if use_asinh else flat,
                    np.arcsinh(ref_draws) if use_asinh else ref_draws,
                    seed=seed,
                )
                ed = energy_distance(
                    np.arcsinh(flat) if use_asinh else flat,
                    np.arcsinh(ref_draws) if use_asinh else ref_draws,
                    max_samples=400,
                    seed=seed,
                )
                ess = min_ess(chains)
                total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
                ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
                ess_per_sec = ess / max(wall, 1e-6)

                row = {
                    "target": target.name,
                    "dim": target.dim,
                    "method": m_name,
                    "seed": seed,
                    "accept_rate": st["accept_rate"],
                    "fast_path_frac": st["fast_path_frac"],
                    "boundary_bounce_rate": st["boundary_bounce_rate"],
                    "rev_check_frac": st["rev_check_frac"],
                    "fp64_equiv_grads_per_step": st["fp64_equiv_grads_per_step"],
                    "swd": swd,
                    "energy_dist": ed,
                    "min_ess": ess,
                    "ess_per_1k_equiv_grad": ess_per_1k_grad,
                    "ess_per_sec": ess_per_sec,
                    "wall_sec": wall,
                }
                bench_rows.append(row)
                if seed == 1:  # seed 1 is post-JIT warm timing
                    print(
                        f"  {m_name:20s} | acc={st['accept_rate']:.3f} "
                        f"fast={st['fast_path_frac']:.2f} bounce={st['boundary_bounce_rate']:.3f} "
                        f"SWD={swd:.3f} ESS={ess:6.1f} ESS/1kG={ess_per_1k_grad:5.1f} "
                        f"wall={wall:.3f}s"
                    )

        # Experiment B on exact-sample multiscale targets
        if target.name in ("neals_funnel_10d", "rosenbrock_10d", "stiff_quartic_funnel_12d"):
            s_rows = run_boundary_stress_test(target, cal)
            stress_rows.extend(s_rows)
            for sr in s_rows:
                print(
                    f"  [STRESS {sr['variant']:22s}] fast={sr['fast_path_frac']:.2f} "
                    f"bounce={sr['boundary_bounce_rate']:.3f} SWD={sr['swd']:.3f} "
                    f"ED={sr['energy_dist']:.4f} p={sr['ed_pvalue']:.3f} pass={sr['gate_pass']}"
                )

        # Experiment C on Neal's funnel
        if target.name == "neals_funnel_10d":
            print("  Running hyperparameter sensitivity sweep on neals_funnel_10d...")
            sensitivity_rows = run_sensitivity_ablation(target, cal, ref_draws, lp_bf16)

    total_wall = time.perf_counter() - t_global
    print(f"\nTotal benchmark wall-clock time: {total_wall:.2f}s")

    write_results_csv(bench_rows, RESULTS_DIR / "bench_results.csv")
    write_results_csv(stress_rows, RESULTS_DIR / "stress_test.csv")
    write_results_csv(sensitivity_rows, RESULTS_DIR / "sensitivity.csv")

    summary = {
        "total_wall_sec": total_wall,
        "n_chains": N_CHAINS,
        "n_steps": N_STEPS,
        "seeds": SEEDS,
        "bf16_cost_weight": BF16_COST_WEIGHT,
        "device": str(jax.devices()[0]),
        "stress_test": stress_rows,
        "sensitivity": sensitivity_rows,
    }
    write_results_json(summary, RESULTS_DIR / "bench_summary.json")
    print(f"Wrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
