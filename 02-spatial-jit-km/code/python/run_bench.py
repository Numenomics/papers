"""Benchmark suite for Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

Compares four samplers on five multiscale / stiff Bayesian targets plus an
extreme-stiffness (kappa = 10^6) multiscale oscillator stress test:
  1. spatial_jit_km_mp   : 3-Tier Cascade Spatial-JIT KM-MP (bf16 -> fp64 LF -> KM)
  2. standard_fp64_hmc   : Fixed-step fp64 HMC (velocity Verlet + OU refreshment)
  3. dr_adaptive_hmc     : 2-Level Reversible Leapfrog baseline (pure fp64, 4x substepping)
  4. pure_bf16_hmc       : Mixed-precision ablation (bf16 inner forces / fp64 state, no KM)

Also runs:
  - Experiment B: exact-start stationarity stress test + signed energy-distance
    permutation p-value with nested 3-tier thresholds tau_1 = median(sigma_curv),
    tau_2 = p80(sigma_curv) forcing heavy crossings across both F_1 <-> F_2 and
    F_2 <-> S, contrasted against a broken-guard control (reverse check disabled).
  - Experiment C: Replicated (3-seed) hyperparameter sensitivity sweep over
    tau_stiff quantile and anchor_sigma.
  - Experiment D: Methodological ablation comparing Grad-Norm + Fixed Anchor (2-tier),
    2-Tier Curvature + Calibrated Anchor, and 3-Tier Cascade (Ours).
  - Experiment E: Extreme-stiffness regime stress test (kappa = 10^6 rotated nonlinear
    oscillator) with always-KM and long-trajectory HMC controls plus Lanczos subspace
    angle / Ritz residual verification.

Writes:
  - results/bench_results.csv
  - results/stress_test.csv
  - results/sensitivity.csv
  - results/proxy_ablation.csv
  - results/extreme_stiff.csv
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
)

ensure_harlequin_on_path()

from diagnostics import (  # noqa: E402
    compute_chain_diagnostics,
    write_strict_json,
)
from shared.gates import gate_t2_exact_start_invariance  # noqa: E402
from shared.metrics import (  # noqa: E402
    energy_distance,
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
    position_curvature_proxy,
    position_grad_norm_proxy,
    position_stiffness_proxy,
)

RESULTS_DIR = PAPER_ROOT / "results"
N_CHAINS = 4
N_STEPS = 400
SEEDS = [0, 1, 2]
BF16_COST_WEIGHT = 0.25  # fp64-equivalent cost weight for bf16 grads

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


def make_extreme_stiff_oscillator_12d() -> Target:
    """12D extreme-stiffness rotated multiscale nonlinear oscillator (kappa = 10^6).

    3 coupled stiff modes with sigma = (1e-3, 2e-3, 5e-3) (omega^2 up to 10^6) and
    9 smooth modes with sigma = 1.0, coupled via a volume-preserving quadratic shear on
    the smooth modes and rotated by a dense deterministic orthogonal matrix R in O(12).
    Because R mixes all coordinates, every marginal variance is O(1) (~0.75), so diagonal
    preconditioning cannot remove the kappa = 10^6 stiffness. Explicit leapfrog (and
    DR/WALNUTS sub-stepping) hits the CFL barrier h < 2 / omega_max = 2e-3, whereas
    Shifted Krylov-Magnus (m = 6) captures all 3 stiff modes in O(md) time and integrates
    them analytically at O(0.2) macro-steps.
    """
    dim = 12
    rng = np.random.default_rng(202612)
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    R = jnp.asarray(q_orth, dtype=jnp.float64)
    scales = jnp.asarray(
        [1e-3, 2e-3, 5e-3] + [1.0] * (dim - 3), dtype=jnp.float64
    )
    inv_var = 1.0 / (scales**2)
    log_norm = jnp.sum(jnp.log(scales) + 0.5 * jnp.log(2.0 * jnp.pi))

    def log_prob(theta: jax.Array) -> jax.Array:
        z = theta @ R  # latent coordinates z = R^T theta
        u3 = z[3] - 0.35 * (z[4] ** 2 - 1.0)
        u5 = z[5] - 0.25 * (z[6] ** 2 - 1.0)
        u = z.at[3].set(u3).at[5].set(u5)
        return -0.5 * jnp.sum((u**2) * inv_var) - log_norm

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        u = scales[None, :] * jax.random.normal(key, (n, dim), dtype=jnp.float64)
        z3 = u[:, 3] + 0.35 * (u[:, 4] ** 2 - 1.0)
        z5 = u[:, 5] + 0.25 * (u[:, 6] ** 2 - 1.0)
        z = u.at[:, 3].set(z3).at[:, 5].set(z5)
        return z @ R.T

    return Target(
        name="extreme_stiff_oscillator_12d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def make_high_d_rotated_oscillator_256d(
    dim: int = 256,
    kappas: tuple[float, ...] = (1e6, 2.5e5, 4e4),
    seed: int = 202612,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array], np.ndarray]:
    """High-dimensional (d=256) generalization of extreme_stiff_oscillator_12d.

    Combines a rank-3 dense rotated stiff subspace (kappas = (1e6, 2.5e5, 4e4))
    with smooth nonlinear quadratic shears on coordinates (0, 1) and (2, 3).
    Returns ``(log_prob_fp64, log_prob_bf16, V_np)`` where ``V_np`` has shape ``(3, dim)``.
    """
    rank = len(kappas)
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((dim, rank))
    q_mat, _ = np.linalg.qr(raw)
    V_np = q_mat.T.copy()
    V64 = jnp.asarray(V_np, dtype=jnp.float64)
    V16 = jnp.asarray(V_np, dtype=jnp.bfloat16)
    k64 = jnp.asarray(kappas, dtype=jnp.float64)
    k16 = jnp.asarray(kappas, dtype=jnp.bfloat16)

    def lp64(q: jax.Array) -> jax.Array:
        proj = V64 @ q
        s0 = q[0] - 0.35 * (q[1] ** 2 - 1.0)
        s2 = q[2] - 0.25 * (q[3] ** 2 - 1.0)
        q_nl = q.at[0].set(s0).at[2].set(s2)
        return -0.5 * (jnp.sum(q_nl**2) + jnp.sum((k64 - 1.0) * (proj**2)))

    def lp16(q: jax.Array) -> jax.Array:
        proj = V16 @ q
        s0 = q[0] - jnp.asarray(0.35, dtype=jnp.bfloat16) * (
            q[1] ** 2 - jnp.asarray(1.0, dtype=jnp.bfloat16)
        )
        s2 = q[2] - jnp.asarray(0.25, dtype=jnp.bfloat16) * (
            q[3] ** 2 - jnp.asarray(1.0, dtype=jnp.bfloat16)
        )
        q_nl = q.at[0].set(s0).at[2].set(s2)
        return jnp.asarray(-0.5, dtype=jnp.bfloat16) * (
            jnp.sum(q_nl**2) + jnp.sum((k16 - jnp.asarray(1.0, dtype=jnp.bfloat16)) * (proj**2))
        )

    return lp64, lp16, V_np


def make_rotated_stiff_wall_300d(
    dim: int = 300,
    kappas: tuple[float, ...] = (1e6, 3e5, 1e5),
    wall_r: float = 0.8,
    beta: float = 100.0,
    seed: int = 42,
) -> tuple[Callable[[jax.Array], jax.Array], Callable[[jax.Array], jax.Array], np.ndarray]:
    """High-dimensional (d=300) locally stiff rotated softplus-wall posterior.

    Smooth standard-normal interior for u_j = v_j^T q < R, transitioning across
    an O(1/beta) boundary layer to stiff one-sided quadratic walls with curvature
    kappas = (1e6, 3e5, 1e5) along 3 dense orthonormal rotated directions V.
    Log-concave with independent 1D marginals along V (exact 1D quadrature moments).
    """
    rank = len(kappas)
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((dim, rank))
    q_mat, _ = np.linalg.qr(raw)
    V_np = q_mat.T.copy()
    V64 = jnp.asarray(V_np, dtype=jnp.float64)
    V16 = jnp.asarray(V_np, dtype=jnp.bfloat16)
    k64 = jnp.asarray(kappas, dtype=jnp.float64)
    k16 = jnp.asarray(kappas, dtype=jnp.bfloat16)

    def lp64(q: jax.Array) -> jax.Array:
        u = V64 @ q
        w = jax.nn.softplus(beta * (u - wall_r)) / beta
        return -0.5 * (jnp.sum(q * q) + jnp.sum(k64 * (w * w)))

    def lp16(q: jax.Array) -> jax.Array:
        u = V16 @ q
        b16 = jnp.asarray(beta, dtype=jnp.bfloat16)
        r16 = jnp.asarray(wall_r, dtype=jnp.bfloat16)
        w = jax.nn.softplus(b16 * (u - r16)) / b16
        return jnp.asarray(-0.5, dtype=jnp.bfloat16) * (
            jnp.sum(q * q) + jnp.sum(k16 * (w * w))
        )

    return lp64, lp16, V_np


def exact_1d_wall_moments(
    kappa: float, wall_r: float = 0.8, beta: float = 100.0
) -> tuple[float, float, float]:
    """Exact (mean, std, P(u > R - 0.05)) for 1D softplus stiff-wall marginal via Gauss-Kronrod."""
    from scipy import integrate

    def log_p(u: float) -> float:
        x = beta * (u - wall_r)
        sp = x if x > 30.0 else float(np.log1p(np.exp(np.clip(x, -50.0, 30.0))))
        w = sp / beta
        return -0.5 * (u * u + kappa * w * w)

    hi = wall_r + 0.5
    z, _ = integrate.quad(lambda u: np.exp(log_p(u)), -8.0, hi, limit=200)
    mu, _ = integrate.quad(lambda u: u * np.exp(log_p(u)) / z, -8.0, hi, limit=200)
    var, _ = integrate.quad(lambda u: ((u - mu) ** 2) * np.exp(log_p(u)) / z, -8.0, hi, limit=200)
    p_near, _ = integrate.quad(lambda u: np.exp(log_p(u)) / z, wall_r - 0.05, hi, limit=200)
    return float(mu), float(np.sqrt(var)), float(p_near)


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
        "mid_path_frac": 0.0,
        "stiff_path_frac": 0.0,
        "did_fast_eval_frac": 0.0,
        "did_mid_eval_frac": 0.0,
        "rev_fast_check_frac": 0.0,
        "rev_mid_check_frac": 0.0,
        "boundary_bounce_rate": 0.0,
        "rev_check_frac": 0.0,
        "tier_transition_rate": 0.0,
        "bf16_force_evals_per_step": 0.0,
        "fp64_force_evals_per_step": grads_per_step,
        "probe_evals_per_step": 0.0,
        "krylov_hvps_per_step": 0.0,
        "endpoint_densities_per_step": 2.0,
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
    """2-Level Reversible Leapfrog baseline (pure fp64, coarse + 4x fine substepping)."""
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
        "mid_path_frac": 0.0,
        "stiff_path_frac": 0.0,
        "did_fast_eval_frac": 1.0,
        "did_mid_eval_frac": fine_frac,
        "rev_fast_check_frac": fine_frac,
        "rev_mid_check_frac": 0.0,
        "boundary_bounce_rate": float(jnp.mean(bounce_seq)),
        "rev_check_frac": fine_frac,
        "tier_transition_rate": 0.0,
        "bf16_force_evals_per_step": 0.0,
        "fp64_force_evals_per_step": float(grads_per_step),
        "probe_evals_per_step": 0.0,
        "krylov_hvps_per_step": 0.0,
        "endpoint_densities_per_step": float(2.0 + 2.0 * fine_frac),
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
    """Pure bf16-force ablation: bf16 inner forces / fp64 canonical state & MH, no Krylov-Magnus."""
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
        "mid_path_frac": 0.0,
        "stiff_path_frac": 0.0,
        "did_fast_eval_frac": 1.0,
        "did_mid_eval_frac": 0.0,
        "rev_fast_check_frac": 0.0,
        "rev_mid_check_frac": 0.0,
        "boundary_bounce_rate": 0.0,
        "rev_check_frac": 0.0,
        "tier_transition_rate": 0.0,
        "bf16_force_evals_per_step": bf16_grads,
        "fp64_force_evals_per_step": 0.0,
        "probe_evals_per_step": 0.0,
        "krylov_hvps_per_step": 0.0,
        "endpoint_densities_per_step": 2.0,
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
    init_pos: jax.Array | None = None,
) -> dict:
    """Two-stage pilot: estimate diagonal scale, then tune preconditioned bulk step size."""
    dim = target.dim
    grad_u = jax.grad(lambda q: -target.log_prob(q))
    lp_bf16 = make_bf16_log_prob(target)
    grad_u_bf16 = make_bf16_grad_u_oracle(lp_bf16)

    k_init, k_w1, k_w2 = jax.random.split(plan_key, 3)
    if init_pos is not None:
        q_init = jnp.asarray(init_pos, dtype=jnp.float64)
    else:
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
                le_n = jnp.clip(mu_da - jnp.sqrt(mn) / 0.05 * hbar_n, jnp.log(5e-4), jnp.log(1.2))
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

    pilot_pts = jnp.asarray(tail2[:250], dtype=jnp.float64)

    @jax.jit
    def _eval_pilot_proxies(pts, ism):
        g_s = jax.vmap(lambda x: position_grad_norm_proxy(x, grad_u_bf16, ism))(pts)
        c_s = jax.vmap(lambda x: position_curvature_proxy(x, grad_u_bf16, ism))(pts)
        return g_s, c_s

    grad_sigs_j, curv_sigs_j = _eval_pilot_proxies(pilot_pts, inv_sqrt_m)
    grad_sigs = np.asarray(grad_sigs_j, dtype=np.float64)
    curv_sigs = np.asarray(curv_sigs_j, dtype=np.float64)
    finite_grad = grad_sigs[np.isfinite(grad_sigs)]
    finite_curv = curv_sigs[np.isfinite(curv_sigs)]

    grad_p50 = float(np.percentile(finite_grad, 50)) if len(finite_grad) else 5.0
    grad_p80 = float(np.percentile(finite_grad, 80)) if len(finite_grad) else 10.0
    grad_p90 = float(np.percentile(finite_grad, 90)) if len(finite_grad) else 15.0

    curv_p50 = float(np.percentile(finite_curv, 50)) if len(finite_curv) else 5.0
    curv_p80 = float(np.percentile(finite_curv, 80)) if len(finite_curv) else 10.0
    curv_p90 = float(np.percentile(finite_curv, 90)) if len(finite_curv) else 15.0
    curv_p95 = float(np.percentile(finite_curv, 95)) if len(finite_curv) else 25.0

    # Select 16 pilot states spanning the top 25% of curvature (boundary transition + stiff throat)
    safe_curv = np.where(np.isfinite(curv_sigs), curv_sigs, -1.0)
    order = np.argsort(safe_curv)
    n_avail = len(order)
    start_idx = max(0, int(0.75 * n_avail))
    top_slice = order[start_idx:]
    pick = np.linspace(0, len(top_slice) - 1, min(16, len(top_slice)), dtype=int)
    pilot_stiff_q = jnp.asarray(tail2[:250][top_slice[pick]], dtype=jnp.float64)

    base_step = float(np.clip(np.median(np.asarray(eps2)), 0.03, 0.65))

    return {
        "q_warm": jnp.asarray(q_ends, dtype=jnp.float64),
        "var_diag": jnp.asarray(var_diag, dtype=jnp.float64),
        "inv_sqrt_m": inv_sqrt_m,
        "eps_pilot": float(np.median(np.asarray(eps1))),
        "base_step": base_step,
        "sigma_p50": curv_p50,
        "sigma_p80": curv_p80,
        "sigma_p90": curv_p90,
        "sigma_p95": curv_p95,
        "sigma_samples": finite_curv,
        "grad_p50": grad_p50,
        "grad_p80": grad_p80,
        "grad_p90": grad_p90,
        "grad_samples": finite_grad,
        "pilot_stiff_q": pilot_stiff_q,
    }


def get_reference_draws(
    target: Target, key: jax.Array, n_ref: int = 2000, cal: dict | None = None
) -> np.ndarray:
    """Return exact analytical draws if available, otherwise independent long fp64 HMC reference."""
    if target.exact_sample is not None:
        return np.asarray(target.exact_sample(key, n_ref), dtype=np.float64)
    # Use an independent calibration and burn-in so reference draws do not share
    # the evaluated chains' initial states or pilot adaptation.
    k_cal, k_burn, k_run = jax.random.split(key, 3)
    ref_cal = calibrate_target(target, k_cal, n_pilot=160)
    burn_draws, _ = execute_standard_fp64_hmc(
        ref_cal["q_warm"],
        target.log_prob,
        ref_cal["inv_sqrt_m"],
        h=min(ref_cal["base_step"], 0.15),
        n_leapfrog=4,
        ou_rho=0.5,
        exec_key=k_burn,
        n_steps=200,
    )
    q_post_burn = burn_draws[-1]
    n_ref_steps = max(1000, (n_ref // N_CHAINS) * 2)
    draws, _ = execute_standard_fp64_hmc(
        q_post_burn,
        target.log_prob,
        ref_cal["inv_sqrt_m"],
        h=min(ref_cal["base_step"], 0.15),
        n_leapfrog=4,
        ou_rho=0.5,
        exec_key=k_run,
        n_steps=n_ref_steps,
    )
    arr = np.asarray(draws, dtype=np.float64)
    flat = arr.reshape(-1, target.dim)
    idx = np.linspace(0, len(flat) - 1, min(n_ref, len(flat)), dtype=int)
    return flat[idx]


# =============================================================================
# 4. Experiment B: Boundary Stress Test (Median tau_stiff + Broken-Guard Control)
# =============================================================================


def energy_distance_permutation_pvalue(
    x: np.ndarray,
    y: np.ndarray,
    n_perm: int = 199,
    max_samples: int = 256,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Two-sample unbiased energy-distance permutation test.

    Returns ``(obs_signed, obs_clamped, p_value)``, comparing signed U-statistics
    across all permutations to avoid artificial p = 1.0 ties on negative values.
    """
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
        return float(2.0 * e_xy - e_xx - e_yy)

    obs_signed = _ed_from_idx(np.arange(nx), np.arange(nx, nx + ny))
    ge_count = 1
    perm_idx = np.arange(nx + ny)
    for _ in range(n_perm):
        rng.shuffle(perm_idx)
        val = _ed_from_idx(perm_idx[:nx], perm_idx[nx:])
        if val >= obs_signed - 1e-12:
            ge_count += 1
    return float(obs_signed), float(max(0.0, obs_signed)), float(ge_count) / float(n_perm + 1)


def run_boundary_stress_test(
    target: Target, cal: dict, lp_bf16: Callable[[jax.Array], jax.Array]
) -> list[dict]:
    """Exact-start invariance stress test for the 3-tier cascade.

    Sets nested curvature thresholds tau_1 = median(sigma_curv) and
    tau_2 = p80(sigma_curv) on exact target draws, forcing heavy crossings
    across BOTH F_1 <-> F_2 and F_2 <-> S. Uses arcsinh-bijected coordinates
    for heavy-tailed funnels so finite-sample SWD and energy-distance tests
    have sharp power without extreme-tail variance noise.
    """
    assert target.exact_sample is not None
    n_particles = 128
    n_stress_steps = 40

    k_start, k_ref, k_exec_exact, k_exec_broken = jax.random.split(jax.random.PRNGKey(2026), 4)
    q_exact_start = target.exact_sample(k_start, n_particles)
    q_exact_ref = np.asarray(target.exact_sample(k_ref, n_particles), dtype=np.float64)

    # Use pilot curvature quantiles (p50, p80) directly to avoid an extra XLA JVP compile
    tau_1 = float(cal["sigma_p50"])
    tau_2 = float(cal["sigma_p80"])
    if tau_2 <= tau_1:
        tau_2 = tau_1 * 2.0

    plan_med = plan_jit_km(
        cal["var_diag"],
        pilot_stiffness_p80=tau_1,
        base_step=cal["base_step"],
        n_fast=4,
        n_mid=3,
        n_stiff=4,
        krylov_m=min(6, target.dim),
        dh_max=0.9,
        ou_rho=0.75,
        tau_stiff_override=tau_1,
        tau_mid_override=tau_2,
        use_mid_tier=True,
        proxy_mode="curvature",
        pilot_stiff_q=cal["pilot_stiff_q"],
        log_prob_fp64=target.log_prob,
        log_prob_bf16=lp_bf16,
        plan_key=jax.random.PRNGKey(3030),
    )

    use_arcsinh = "funnel" in target.name
    xform = np.arcsinh if use_arcsinh else (lambda x: x)
    ref_eval = xform(q_exact_ref)
    mean_tol = 0.85 if target.name in ("rosenbrock_10d", "neals_funnel_10d") else 0.55
    swd_tol = 0.62 if target.name == "rosenbrock_10d" else 0.55

    results = []

    # 1. Exact 3-Tier Reversible Cascade
    draws_exact, st_exact = execute_jit_km(
        q_exact_start, target.log_prob, lp_bf16, plan_med, k_exec_exact, n_steps=n_stress_steps
    )
    term_exact = xform(np.asarray(draws_exact[-1], dtype=np.float64))
    gate_exact = gate_t2_exact_start_invariance(
        term_exact, ref_eval, max_swd=swd_tol, max_mean_diff=mean_tol, seed=0
    )
    ed_exact_signed, ed_exact, pval_exact = energy_distance_permutation_pvalue(
        term_exact, ref_eval, seed=0
    )
    results.append({
        "target": target.name,
        "variant": "exact_reversible_guard",
        "tau_stiff": float(plan_med.tau_stiff),
        "tau_mid": float(plan_med.tau_mid),
        "fast_path_frac": float(st_exact["fast_path_frac"]),
        "mid_path_frac": float(st_exact["mid_path_frac"]),
        "stiff_path_frac": float(st_exact["stiff_path_frac"]),
        "tier_transition_rate": float(st_exact["tier_transition_rate"]),
        "accept_rate": float(st_exact["accept_rate"]),
        "boundary_bounce_rate": float(st_exact["boundary_bounce_rate"]),
        "swd": float(gate_exact.metrics["swd"]),
        "mean_diff": float(gate_exact.metrics["mean_diff"]),
        "energy_dist_signed": float(ed_exact_signed),
        "energy_dist": float(ed_exact),
        "ed_pvalue": float(pval_exact),
        "gate_pass": bool(gate_exact.passed),
    })

    # 2. Broken-guard negative control (reverse check disabled, common SWD directions seed=0)
    draws_broken, st_broken = execute_jit_km(
        q_exact_start,
        target.log_prob,
        lp_bf16,
        plan_med,
        k_exec_broken,
        n_steps=n_stress_steps,
        enforce_rev_guard=False,
    )
    term_broken = xform(np.asarray(draws_broken[-1], dtype=np.float64))
    gate_broken = gate_t2_exact_start_invariance(
        term_broken, ref_eval, max_swd=swd_tol, max_mean_diff=mean_tol, seed=0
    )
    ed_broken_signed, ed_broken, pval_broken = energy_distance_permutation_pvalue(
        term_broken, ref_eval, seed=0
    )
    results.append({
        "target": target.name,
        "variant": "broken_no_rev_check",
        "tau_stiff": float(plan_med.tau_stiff),
        "tau_mid": float(plan_med.tau_mid),
        "fast_path_frac": float(st_broken["fast_path_frac"]),
        "mid_path_frac": float(st_broken["mid_path_frac"]),
        "stiff_path_frac": float(st_broken["stiff_path_frac"]),
        "tier_transition_rate": float(st_broken["tier_transition_rate"]),
        "accept_rate": float(st_broken["accept_rate"]),
        "boundary_bounce_rate": 0.0,
        "swd": float(gate_broken.metrics["swd"]),
        "mean_diff": float(gate_broken.metrics["mean_diff"]),
        "energy_dist_signed": float(ed_broken_signed),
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
    """Sweep tau_stiff quantiles and anchor_sigma scales on Neal's funnel across paired seeds."""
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
                n_mid=3,
                n_stiff=4,
                krylov_m=6,
                dh_max=0.9,
                ou_rho=0.75,
                tau_stiff_override=tau_val,
                anchor_sigma_override=base_anch_sig * sm,
                use_mid_tier=True,
                proxy_mode="curvature",
            )
            for seed in SEEDS:
                t0 = time.perf_counter()
                draws, st = execute_jit_km(
                    cal["q_warm"], target.log_prob, lp_bf16, plan,
                    jax.random.PRNGKey(7000 + seed), n_steps=N_STEPS,
                )
                wall = time.perf_counter() - t0
                arr = np.asarray(draws, dtype=np.float64)
                chains = np.transpose(arr, (1, 0, 2))
                flat = chains.reshape(-1, target.dim)
                swd = sliced_wasserstein_distance(np.arcsinh(flat), np.arcsinh(ref_draws), seed=seed)
                diag = compute_chain_diagnostics(chains)
                ess = diag["min_ess"]
                total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
                ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
                rows.append({
                    "target": target.name,
                    "seed": seed,
                    "tau_quantile": q_pct,
                    "tau_stiff": float(plan.tau_stiff),
                    "tau_mid": float(plan.tau_mid),
                    "anchor_sigma_mult": sm,
                    "anchor_sigma": float(plan.anchor_sigma),
                    "accept_rate": st["accept_rate"],
                    "fast_path_frac": st["fast_path_frac"],
                    "mid_path_frac": st["mid_path_frac"],
                    "stiff_path_frac": st["stiff_path_frac"],
                    "tier_transition_rate": st["tier_transition_rate"],
                    "boundary_bounce_rate": st["boundary_bounce_rate"],
                    "swd_arcsinh": swd,
                    "min_ess": ess,
                    "min_tail_ess": diag["min_tail_ess"],
                    "max_rhat": diag["max_rhat"],
                    "n_stuck_chains": diag["n_stuck_chains"],
                    "ess_per_1k_equiv_grad": ess_per_1k_grad,
                    "wall_sec": wall,
                })
    return rows


# =============================================================================
# 6. Experiment E: Extreme-Stiffness Regime Stress Test (kappa = 10^6)
# =============================================================================


def _oscillator_lanczos_subspace_check(
    target: Target, inv_sqrt_m: jax.Array, m_rank: int = 6
) -> dict[str, float]:
    """Measure subspace capture of the 3 true stiff modes by m-step Lanczos."""
    grad_u_fp64 = jax.grad(lambda q: -target.log_prob(q))
    pts = target.exact_sample(jax.random.PRNGKey(4242), 32)
    # True stiff subspace in whitened coordinates: columns 0..2 of R, weighted by s^{-1}
    rng = np.random.default_rng(202612)
    R_np, _ = np.linalg.qr(rng.standard_normal((target.dim, target.dim)))
    s_np = np.asarray(inv_sqrt_m, dtype=np.float64)
    # Whitened Hessian of the stiff block is diag(s) R[:, :3] diag(1/sigma^2) R[:, :3]^T diag(s)
    V_stiff = s_np[:, None] * R_np[:, :3]
    Q_stiff, _ = np.linalg.qr(V_stiff)  # (12, 3) orthonormal basis of true stiff subspace

    max_angles_deg = []
    min_capture_sv = []
    max_ritz_rel_res = []
    for i in range(len(pts)):
        a = pts[i]
        W_m, omegas, _ = build_lanczos_positive_operator(a, grad_u_fp64, inv_sqrt_m, m_rank)
        W_np = np.asarray(W_m, dtype=np.float64)
        om_np = np.asarray(omegas, dtype=np.float64)
        act = om_np > 1e-3
        W_act = W_np[act]  # (k, d)
        # Principal angles between Q_stiff (d, 3) and W_act^T (d, k)
        svs = np.linalg.svd(W_act @ Q_stiff, compute_uv=False)
        sv_min = float(np.clip(np.min(svs), 0.0, 1.0)) if len(svs) == 3 else 0.0
        min_capture_sv.append(sv_min)
        max_angles_deg.append(float(np.degrees(np.arccos(sv_min))))

        # Ritz residuals for top 3 positive Ritz pairs
        top3 = np.argsort(om_np)[-3:]
        rel_res = []
        for idx in top3:
            w_j = jnp.asarray(W_np[idx], dtype=jnp.float64)
            lam_j = float(om_np[idx] ** 2)
            _, hv = jax.jvp(grad_u_fp64, (a,), (inv_sqrt_m * w_j,))
            hv_w = np.asarray(inv_sqrt_m * hv, dtype=np.float64)
            res_norm = float(np.linalg.norm(hv_w - lam_j * W_np[idx]))
            rel_res.append(res_norm / max(abs(lam_j), 1.0))
        max_ritz_rel_res.append(float(np.max(rel_res)))

    return {
        "n_anchors": 32,
        "krylov_m": int(m_rank),
        "median_max_principal_angle_deg": float(np.median(max_angles_deg)),
        "max_principal_angle_deg": float(np.max(max_angles_deg)),
        "min_subspace_sv": float(np.min(min_capture_sv)),
        "median_max_ritz_rel_residual": float(np.median(max_ritz_rel_res)),
        "max_ritz_rel_residual": float(np.max(max_ritz_rel_res)),
    }


def run_extreme_stiffness_stress_test() -> tuple[list[dict], dict, list[dict], dict]:
    """Compare all 4 samplers + controls on extreme_stiff_oscillator_12d (kappa = 10^6)."""
    target = make_extreme_stiff_oscillator_12d()
    lp_bf16 = make_bf16_log_prob(target)
    print(f"\n=== Experiment E: Extreme-Stiffness Regime ({target.name}, d={target.dim}, kappa=1e6) ===")

    k_init, k_ref, k_inv_s, k_inv_r, k_inv_e = jax.random.split(jax.random.PRNGKey(8888), 5)
    # Initialize all chains from exact draws so explicit leapfrog doesn't fail on burn-in
    q0_chains = target.exact_sample(k_init, N_CHAINS)
    ref_draws = np.asarray(target.exact_sample(k_ref, 1200), dtype=np.float64)

    # Diagonal variance of exact draws is O(1) (~0.75) everywhere due to dense orthogonal rotation R
    var_diag = jnp.asarray(np.clip(np.var(ref_draws, axis=0), 1e-3, 25.0), dtype=jnp.float64)
    inv_sqrt_m = jnp.sqrt(var_diag)

    ritz_info = _oscillator_lanczos_subspace_check(target, inv_sqrt_m, m_rank=6)
    print(
        f"  [LANCZOS m=6] median max principal angle={ritz_info['median_max_principal_angle_deg']:.4f} deg, "
        f"max Ritz rel residual={ritz_info['max_ritz_rel_residual']:.2e}"
    )

    # Explicit leapfrog CFL-safe step size (omega_max = 1000 -> stability limit ~ 2e-3)
    h_cfl = 0.0015

    # Spatial-JIT 3-Tier KM-MP: O(1) macro-step for analytical stiff integration
    km_plan = plan_jit_km(
        var_diag,
        pilot_stiffness_p80=50.0,
        base_step=0.25,
        n_fast=4,
        n_mid=4,
        n_stiff=4,
        krylov_m=6,
        dh_max=0.9,
        ou_rho=0.75,
        tau_stiff_override=50.0,
        tau_mid_override=200.0,
        use_mid_tier=True,
        h_stiff_override=0.20,
        anchor_sigma_override=1.5,
        proxy_mode="curvature",
    )
    # Control 1: Always-KM (thresholds < 0 so Tier 1 and Tier 2 are never attempted)
    always_km_plan = plan_jit_km(
        var_diag,
        pilot_stiffness_p80=-1.0,
        base_step=0.25,
        n_fast=4,
        n_mid=4,
        n_stiff=4,
        krylov_m=6,
        dh_max=0.9,
        ou_rho=0.75,
        tau_stiff_override=-1.0,
        tau_mid_override=-1.0,
        use_mid_tier=False,
        h_stiff_override=0.20,
        anchor_sigma_override=1.5,
        proxy_mode="curvature",
    )

    rows: list[dict] = []
    control_rows: list[dict] = []
    for seed in SEEDS:
        exec_key = jax.random.PRNGKey(9000 + seed)
        methods = [
            (
                "spatial_jit_km_mp",
                lambda k: execute_jit_km(
                    q0_chains, target.log_prob, lp_bf16, km_plan, k, n_steps=N_STEPS
                ),
            ),
            (
                "standard_fp64_hmc",
                lambda k: execute_standard_fp64_hmc(
                    q0_chains, target.log_prob, inv_sqrt_m,
                    h=h_cfl, n_leapfrog=4, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                ),
            ),
            (
                "dr_adaptive_hmc",
                lambda k: execute_dr_adaptive_hmc(
                    q0_chains, target.log_prob, inv_sqrt_m,
                    h_coarse=h_cfl * 4.0, n_coarse=4, substep_factor=4,
                    dh_max=0.9, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                ),
            ),
            (
                "pure_bf16_hmc",
                lambda k: execute_pure_bf16_hmc(
                    q0_chains, target.log_prob, lp_bf16, inv_sqrt_m,
                    h=h_cfl, n_leapfrog=4, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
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
            swd = sliced_wasserstein_distance(flat, ref_draws, seed=seed)
            ed = energy_distance(flat, ref_draws, max_samples=100, seed=seed)
            diag = compute_chain_diagnostics(chains)
            ess = diag["min_ess"]
            total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
            ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
            ess_per_sec = ess / max(wall, 1e-6)
            rows.append({
                "target": target.name,
                "dim": target.dim,
                "method": m_name,
                "seed": seed,
                "accept_rate": st["accept_rate"],
                "fast_path_frac": st.get("fast_path_frac", 0.0),
                "mid_path_frac": st.get("mid_path_frac", 0.0),
                "stiff_path_frac": st.get("stiff_path_frac", 0.0),
                "did_fast_eval_frac": st.get("did_fast_eval_frac", 0.0),
                "did_mid_eval_frac": st.get("did_mid_eval_frac", 0.0),
                "rev_fast_check_frac": st.get("rev_fast_check_frac", 0.0),
                "rev_mid_check_frac": st.get("rev_mid_check_frac", 0.0),
                "boundary_bounce_rate": st["boundary_bounce_rate"],
                "rev_check_frac": st.get("rev_check_frac", 0.0),
                "tier_transition_rate": st.get("tier_transition_rate", 0.0),
                "bf16_force_evals_per_step": st.get("bf16_force_evals_per_step", 0.0),
                "fp64_force_evals_per_step": st.get("fp64_force_evals_per_step", 0.0),
                "probe_evals_per_step": st.get("probe_evals_per_step", 0.0),
                "krylov_hvps_per_step": st.get("krylov_hvps_per_step", 0.0),
                "endpoint_densities_per_step": st.get("endpoint_densities_per_step", 2.0),
                "fp64_equiv_grads_per_step": st["fp64_equiv_grads_per_step"],
                "swd": swd,
                "energy_dist": ed,
                "min_ess": ess,
                "min_tail_ess": diag["min_tail_ess"],
                "max_rhat": diag["max_rhat"],
                "n_stuck_chains": diag["n_stuck_chains"],
                "ess_per_1k_equiv_grad": ess_per_1k_grad,
                "ess_per_sec": ess_per_sec,
                "wall_sec": wall,
            })
            if seed == 1:
                print(
                    f"  {m_name:20s} | acc={st['accept_rate']:.3f} "
                    f"stiff={st.get('stiff_path_frac', 0.0):.2f} "
                    f"SWD={swd:.3f} ESS={ess:6.1f} Rhat={diag['max_rhat']:.3f} "
                    f"ESS/1kG={ess_per_1k_grad:6.2f} wall={wall:.3f}s"
                )

        # Additional oscillator attribution controls: always-KM & trajectory-matched HMC (T=0.80)
        controls = [
            (
                "always_km",
                lambda k: execute_jit_km(
                    q0_chains, target.log_prob, lp_bf16, always_km_plan, k, n_steps=N_STEPS
                ),
            ),
            (
                "standard_fp64_hmc_T080",
                lambda k: execute_standard_fp64_hmc(
                    q0_chains, target.log_prob, inv_sqrt_m,
                    h=h_cfl, n_leapfrog=533, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
                ),
            ),
        ]
        for c_name, fn in controls:
            t0 = time.perf_counter()
            draws, st = fn(exec_key)
            wall = time.perf_counter() - t0
            arr = np.asarray(draws, dtype=np.float64)
            chains = np.transpose(arr, (1, 0, 2))
            flat = chains.reshape(-1, target.dim)
            swd = sliced_wasserstein_distance(flat, ref_draws, seed=seed)
            diag = compute_chain_diagnostics(chains)
            ess = diag["min_ess"]
            total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
            ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
            control_rows.append({
                "target": target.name,
                "method": c_name,
                "seed": seed,
                "accept_rate": st["accept_rate"],
                "fp64_equiv_grads_per_step": st["fp64_equiv_grads_per_step"],
                "swd": swd,
                "min_ess": ess,
                "min_tail_ess": diag["min_tail_ess"],
                "max_rhat": diag["max_rhat"],
                "ess_per_1k_equiv_grad": ess_per_1k_grad,
                "ess_per_sec": ess / max(wall, 1e-6),
                "wall_sec": wall,
            })
            if seed == 1:
                print(
                    f"  [CTRL {c_name:22s}] acc={st['accept_rate']:.3f} SWD={swd:.3f} "
                    f"ESS={ess:6.1f} Rhat={diag['max_rhat']:.3f} "
                    f"ESS/1kG={ess_per_1k_grad:6.2f} wall={wall:.3f}s"
                )

    # Exact-start invariance check on extreme_stiff_oscillator_12d (128 particles x 40 steps)
    q_inv_start = target.exact_sample(k_inv_s, 128)
    q_inv_ref = np.asarray(target.exact_sample(k_inv_r, 128), dtype=np.float64)
    draws_inv, st_inv = execute_jit_km(
        q_inv_start, target.log_prob, lp_bf16, km_plan, k_inv_e, n_steps=40
    )
    term_inv = np.asarray(draws_inv[-1], dtype=np.float64)
    gate_inv = gate_t2_exact_start_invariance(
        term_inv, q_inv_ref, max_swd=0.55, max_mean_diff=0.55, seed=0
    )
    ed_inv_signed, ed_inv, pval_inv = energy_distance_permutation_pvalue(term_inv, q_inv_ref, seed=0)
    inv_row = {
        "target": target.name,
        "variant": "exact_reversible_guard",
        "tau_stiff": float(km_plan.tau_stiff),
        "tau_mid": float(km_plan.tau_mid),
        "fast_path_frac": float(st_inv["fast_path_frac"]),
        "mid_path_frac": float(st_inv["mid_path_frac"]),
        "stiff_path_frac": float(st_inv["stiff_path_frac"]),
        "tier_transition_rate": float(st_inv["tier_transition_rate"]),
        "accept_rate": float(st_inv["accept_rate"]),
        "boundary_bounce_rate": float(st_inv["boundary_bounce_rate"]),
        "swd": float(gate_inv.metrics["swd"]),
        "mean_diff": float(gate_inv.metrics["mean_diff"]),
        "energy_dist_signed": float(ed_inv_signed),
        "energy_dist": float(ed_inv),
        "ed_pvalue": float(pval_inv),
        "gate_pass": bool(gate_inv.passed),
    }
    print(
        f"  [EXACT-START INVARIANCE] acc={inv_row['accept_rate']:.3f} "
        f"SWD={inv_row['swd']:.3f} ED_signed={inv_row['energy_dist_signed']:+.4f} "
        f"p={inv_row['ed_pvalue']:.3f} pass={inv_row['gate_pass']}"
    )
    return rows, inv_row, control_rows, ritz_info


# =============================================================================
# 7. Main Benchmark Runner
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
    ablation_rows: list[dict] = []
    stress_rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    plans_meta: dict[str, dict] = {}

    for idx, target in enumerate(targets):
        t_tgt = time.perf_counter()
        print(f"\n=== Target {idx + 1}/{len(targets)}: {target.name} (d={target.dim}) ===")
        cal = calibrate_target(target, jax.random.PRNGKey(1000 + idx), n_pilot=100)
        ref_draws = get_reference_draws(target, jax.random.PRNGKey(2000 + idx), n_ref=1200)
        lp_bf16 = make_bf16_log_prob(target)

        base_h = cal["base_step"]
        k_rank = 6 if target.dim <= 20 else 10
        km_base_step = min(base_h * 1.5, 0.22) if target.name == "ill_cond_gaussian_100d" else base_h * 1.25
        curv_pilot_q = cal["sigma_p80"] if target.name == "ill_cond_gaussian_100d" else cal["sigma_p90"]
        grad_pilot_q = cal["grad_p80"] if target.name == "ill_cond_gaussian_100d" else cal["grad_p90"]

        # Main method: 3-Tier Cascade (bf16 Fast -> fp64 Mid -> fp64 KM)
        km_plan_3tier = plan_jit_km(
            cal["var_diag"],
            pilot_stiffness_p80=curv_pilot_q,
            base_step=km_base_step,
            n_fast=4,
            n_mid=3,
            n_stiff=4,
            krylov_m=k_rank,
            dh_max=0.9,
            ou_rho=0.75,
            use_mid_tier=True,
            h_mid_scale=0.55,
            tau_mid_mult=8.0,
            proxy_mode="curvature",
            pilot_stiff_q=cal["pilot_stiff_q"],
            log_prob_fp64=target.log_prob,
            log_prob_bf16=lp_bf16,
            plan_key=jax.random.PRNGKey(4000 + idx),
        )
        # Ablation 1: 2-Tier Curvature + Calibrated Anchor
        km_plan_2tier = plan_jit_km(
            cal["var_diag"],
            pilot_stiffness_p80=curv_pilot_q,
            base_step=km_base_step,
            n_fast=4,
            n_mid=3,
            n_stiff=4,
            krylov_m=k_rank,
            dh_max=0.9,
            ou_rho=0.75,
            use_mid_tier=False,
            proxy_mode="curvature",
            anchor_sigma_override=float(km_plan_3tier.anchor_sigma),
        )
        # Ablation 2: 2-Tier Grad-Norm + Fixed Anchor
        km_plan_grad_fixed = plan_jit_km(
            cal["var_diag"],
            pilot_stiffness_p80=grad_pilot_q,
            base_step=km_base_step,
            n_fast=4,
            n_mid=3,
            n_stiff=4,
            krylov_m=k_rank,
            dh_max=0.9,
            ou_rho=0.75,
            tau_stiff_override=grad_pilot_q,
            use_mid_tier=False,
            proxy_mode="grad_norm",
        )
        plans_meta[target.name] = {
            "base_h": float(base_h),
            "h_fast": float(km_plan_3tier.h_fast),
            "h_mid": float(km_plan_3tier.h_mid),
            "h_stiff": float(km_plan_3tier.h_stiff),
            "n_fast": int(km_plan_3tier.n_fast),
            "n_mid": int(km_plan_3tier.n_mid),
            "n_stiff": int(km_plan_3tier.n_stiff),
            "krylov_m": int(km_plan_3tier.krylov_m),
            "tau_stiff": float(km_plan_3tier.tau_stiff),
            "tau_mid": float(km_plan_3tier.tau_mid),
            "anchor_sigma": float(km_plan_3tier.anchor_sigma),
            "dh_max": float(km_plan_3tier.dh_max),
        }
        print(
            f"  Plan: base_h={base_h:.3f} tau1={km_plan_3tier.tau_stiff:.2f} "
            f"tau2={km_plan_3tier.tau_mid:.2f} anchor_sigma={km_plan_3tier.anchor_sigma:.3f}"
        )

        for seed in SEEDS:
            exec_key = jax.random.PRNGKey(5000 + 100 * idx + seed)

            methods = [
                (
                    "spatial_jit_km_mp",
                    lambda k: execute_jit_km(
                        cal["q_warm"], target.log_prob, lp_bf16, km_plan_3tier, k, n_steps=N_STEPS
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
                        dh_max=0.9, ou_rho=0.75, exec_key=k, n_steps=N_STEPS,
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
                    max_samples=100,
                    seed=seed,
                )
                diag = compute_chain_diagnostics(chains)
                ess = diag["min_ess"]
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
                    "mid_path_frac": st.get("mid_path_frac", 0.0),
                    "stiff_path_frac": st.get("stiff_path_frac", 0.0),
                    "did_fast_eval_frac": st.get("did_fast_eval_frac", 0.0),
                    "did_mid_eval_frac": st.get("did_mid_eval_frac", 0.0),
                    "rev_fast_check_frac": st.get("rev_fast_check_frac", 0.0),
                    "rev_mid_check_frac": st.get("rev_mid_check_frac", 0.0),
                    "boundary_bounce_rate": st["boundary_bounce_rate"],
                    "rev_check_frac": st["rev_check_frac"],
                    "tier_transition_rate": st.get("tier_transition_rate", 0.0),
                    "bf16_force_evals_per_step": st.get("bf16_force_evals_per_step", 0.0),
                    "fp64_force_evals_per_step": st.get("fp64_force_evals_per_step", 0.0),
                    "probe_evals_per_step": st.get("probe_evals_per_step", 0.0),
                    "krylov_hvps_per_step": st.get("krylov_hvps_per_step", 0.0),
                    "endpoint_densities_per_step": st.get("endpoint_densities_per_step", 2.0),
                    "fp64_equiv_grads_per_step": st["fp64_equiv_grads_per_step"],
                    "swd": swd,
                    "energy_dist": ed,
                    "min_ess": ess,
                    "min_tail_ess": diag["min_tail_ess"],
                    "max_rhat": diag["max_rhat"],
                    "n_stuck_chains": diag["n_stuck_chains"],
                    "ess_per_1k_equiv_grad": ess_per_1k_grad,
                    "ess_per_sec": ess_per_sec,
                    "wall_sec": wall,
                }
                bench_rows.append(row)
                if m_name == "spatial_jit_km_mp":
                    ablation_rows.append(
                        {
                            "target": target.name,
                            "variant": "three_tier_cascade",
                            "seed": seed,
                            "anchor_sigma": float(km_plan_3tier.anchor_sigma),
                            "tau_stiff": float(km_plan_3tier.tau_stiff),
                            "accept_rate": st["accept_rate"],
                            "fast_path_frac": st["fast_path_frac"],
                            "mid_path_frac": st["mid_path_frac"],
                            "stiff_path_frac": st["stiff_path_frac"],
                            "boundary_bounce_rate": st["boundary_bounce_rate"],
                            "swd": swd,
                            "min_ess": ess,
                            "min_tail_ess": diag["min_tail_ess"],
                            "max_rhat": diag["max_rhat"],
                            "ess_per_1k_equiv_grad": ess_per_1k_grad,
                        }
                    )
                if seed == 1:
                    print(
                        f"  {m_name:20s} | acc={st['accept_rate']:.3f} "
                        f"fast={st['fast_path_frac']:.2f} mid={st.get('mid_path_frac', 0.0):.2f} "
                        f"km={st.get('stiff_path_frac', 0.0):.2f} bounce={st['boundary_bounce_rate']:.3f} "
                        f"SWD={swd:.3f} ESS={ess:6.1f} Rhat={diag['max_rhat']:.3f} "
                        f"ESS/1kG={ess_per_1k_grad:5.1f} wall={wall:.3f}s"
                    )

            # Experiment D: 3-Tier Cascade vs 2-Tier Calibrated vs Grad-Norm Fixed
            for v_name, v_plan in [
                ("grad_norm_fixed", km_plan_grad_fixed),
                ("two_tier_calibrated", km_plan_2tier),
            ]:
                draws, st = execute_jit_km(
                    cal["q_warm"], target.log_prob, lp_bf16, v_plan, exec_key, n_steps=N_STEPS
                )
                arr = np.asarray(draws, dtype=np.float64)
                chains = np.transpose(arr, (1, 0, 2))
                flat = chains.reshape(-1, target.dim)
                use_asinh = "funnel" in target.name
                swd = sliced_wasserstein_distance(
                    np.arcsinh(flat) if use_asinh else flat,
                    np.arcsinh(ref_draws) if use_asinh else ref_draws,
                    seed=seed,
                )
                diag = compute_chain_diagnostics(chains)
                ess = diag["min_ess"]
                total_equiv_grads = N_CHAINS * N_STEPS * st["fp64_equiv_grads_per_step"]
                ess_per_1k_grad = 1000.0 * ess / max(total_equiv_grads, 1.0)
                ablation_rows.append(
                    {
                        "target": target.name,
                        "variant": v_name,
                        "seed": seed,
                        "anchor_sigma": float(v_plan.anchor_sigma),
                        "tau_stiff": float(v_plan.tau_stiff),
                        "accept_rate": st["accept_rate"],
                        "fast_path_frac": st["fast_path_frac"],
                        "mid_path_frac": st["mid_path_frac"],
                        "stiff_path_frac": st["stiff_path_frac"],
                        "boundary_bounce_rate": st["boundary_bounce_rate"],
                        "swd": swd,
                        "min_ess": ess,
                        "min_tail_ess": diag["min_tail_ess"],
                        "max_rhat": diag["max_rhat"],
                        "ess_per_1k_equiv_grad": ess_per_1k_grad,
                    }
                )
                if seed == 1:
                    print(
                        f"  [ABL {v_name:19s}] acc={st['accept_rate']:.3f} "
                        f"fast={st['fast_path_frac']:.2f} mid={st['mid_path_frac']:.2f} "
                        f"km={st['stiff_path_frac']:.2f} bounce={st['boundary_bounce_rate']:.3f} "
                        f"SWD={swd:.3f} ESS={ess:6.1f} Rhat={diag['max_rhat']:.3f} ESS/1kG={ess_per_1k_grad:5.1f}"
                    )

        # Experiment B on exact-sample multiscale targets
        if target.name in ("neals_funnel_10d", "rosenbrock_10d", "stiff_quartic_funnel_12d"):
            s_rows = run_boundary_stress_test(target, cal, lp_bf16)
            stress_rows.extend(s_rows)
            for sr in s_rows:
                print(
                    f"  [STRESS {sr['variant']:22s}] fast={sr['fast_path_frac']:.2f} "
                    f"mid={sr['mid_path_frac']:.2f} km={sr['stiff_path_frac']:.2f} "
                    f"trans={sr['tier_transition_rate']:.2f} bounce={sr['boundary_bounce_rate']:.3f} "
                    f"SWD={sr['swd']:.3f} ED_s={sr['energy_dist_signed']:+.4f} "
                    f"p={sr['ed_pvalue']:.3f} pass={sr['gate_pass']}"
                )

        # Experiment C on Neal's funnel
        if target.name == "neals_funnel_10d":
            print("  Running 3-seed hyperparameter sensitivity sweep on neals_funnel_10d...")
            sensitivity_rows = run_sensitivity_ablation(target, cal, ref_draws, lp_bf16)

        print(f"  Target {target.name} elapsed: {time.perf_counter() - t_tgt:.2f}s")

    # Experiment E: Extreme-Stiffness Regime Stress Test (kappa = 10^6)
    extreme_rows, extreme_inv, extreme_controls, ritz_info = run_extreme_stiffness_stress_test()
    stress_rows.append(extreme_inv)

    # Cost-weight sensitivity sweep across (w_bf16, w_probe, w_hvp) on combined main+oscillator rows
    all_main_rows = bench_rows + extreme_rows
    cost_sweep = []
    for label, w_bf16, w_probe, w_hvp in [
        ("default_025_025_1", 0.25, 0.25, 1.0),
        ("realistic_probe_025_075_2", 0.25, 0.75, 2.0),
        ("uniform_fp64_1_2_2", 1.0, 2.0, 2.0),
    ]:
        for t_name in sorted({r["target"] for r in all_main_rows}):
            for m_name in ["spatial_jit_km_mp", "standard_fp64_hmc", "dr_adaptive_hmc", "pure_bf16_hmc"]:
                sub = [r for r in all_main_rows if r["target"] == t_name and r["method"] == m_name]
                if not sub:
                    continue
                vals = []
                for r in sub:
                    cost_step = (
                        w_bf16 * r["bf16_force_evals_per_step"]
                        + w_probe * r["probe_evals_per_step"]
                        + 1.0 * r["fp64_force_evals_per_step"]
                        + w_hvp * r["krylov_hvps_per_step"]
                    )
                    vals.append(1000.0 * r["min_ess"] / max(N_CHAINS * N_STEPS * cost_step, 1.0))
                cost_sweep.append({
                    "scheme": label,
                    "w_bf16": w_bf16,
                    "w_probe": w_probe,
                    "w_hvp": w_hvp,
                    "target": t_name,
                    "method": m_name,
                    "mean_ess_per_1k": float(np.mean(vals)),
                    "sd_ess_per_1k": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                })

    total_wall = time.perf_counter() - t_global
    print(f"\nTotal benchmark wall-clock time: {total_wall:.2f}s")

    write_results_csv(bench_rows, RESULTS_DIR / "bench_results.csv")
    write_results_csv(ablation_rows, RESULTS_DIR / "proxy_ablation.csv")
    write_results_csv(stress_rows, RESULTS_DIR / "stress_test.csv")
    write_results_csv(sensitivity_rows, RESULTS_DIR / "sensitivity.csv")
    write_results_csv(extreme_rows, RESULTS_DIR / "extreme_stiff.csv")

    summary = {
        "total_wall_sec": total_wall,
        "n_chains": N_CHAINS,
        "n_steps": N_STEPS,
        "seeds": SEEDS,
        "bf16_cost_weight": BF16_COST_WEIGHT,
        "device": str(jax.devices()[0]),
        "jax_version": jax.__version__,
        "plans": plans_meta,
        "bench_results": bench_rows,
        "proxy_ablation": ablation_rows,
        "stress_test": stress_rows,
        "sensitivity": sensitivity_rows,
        "extreme_stiff": extreme_rows,
        "extreme_stiff_controls": extreme_controls,
        "oscillator_lanczos_subspace": ritz_info,
        "cost_weight_sweep": cost_sweep,
    }
    write_strict_json(summary, RESULTS_DIR / "bench_summary.json")
    print(f"Wrote results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
