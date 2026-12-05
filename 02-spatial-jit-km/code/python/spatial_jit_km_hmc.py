"""Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

Fuses three exact geometric MCMC primitives into a single Tier-2 exact sampler:
  - Spatial-JIT Regime Switching with Reversible Deoptimization (Recursive Nested Closure)
  - Matrix-Free Auxiliary-Anchor Shifted Krylov-Magnus Exponential HMC
  - Exact Mixed-Precision bf16-Force / fp64-State Canonical Shears

Methodological improvements:
  - Position-only 1-HVP Rayleigh-Quotient curvature proxy in bf16
    (separates genuine local curvature from steep linear slopes while
    preserving Fast-Set Closure with zero reverse-check overhead on the fast path).
  - Phase-1 pilot calibration of the auxiliary anchor width ``anchor_sigma``
    over candidate scales to minimize boundary bounces and log-r variance
    before freezing the plan for Phase-2 exact sampling.
  - Recursive 3-Tier Cascade (bf16 Fast Leapfrog -> fp64 Mid Leapfrog ->
    fp64 Shifted Krylov-Magnus) governed by nested flip-symmetric guards A_1, A_2:
    states in F_1 take zero-reverse-check bf16 giant steps, states in F_2 <= F_1^c
    take cheap fp64 leapfrog steps (checking only w not in F_1, zero HVPs, zero
    anchor variance), and only genuinely stiff states in S = (F_1 U F_2)^c pay
    m Lanczos HVPs, O(m^2 d + m^3) basis assembly, and O(md) per modal application.

Requires ``jax_enable_x64=True`` for fp64 canonical states and Metropolis-Hastings
endpoint evaluations (exact reversibility holds in real arithmetic; IEEE-754 fp64
introduces machine-epsilon rounding).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

assert jax.config.jax_enable_x64, (
    "spatial_jit_km_hmc.py requires jax_enable_x64=True for fp64 canonical states."
)


# =============================================================================
# 1. Frozen Plan & Exact Mixed-Precision bf16 Force Wrapper
# =============================================================================


@dataclass(frozen=True)
class FrozenJITKMPlan:
    """Immutable Phase-1 plan frozen prior to Tier-2 Phase-2 execution."""

    inv_sqrt_m: jax.Array  # (d,) s = M^{-1/2} (frozen diagonal preconditioner)
    h_fast: float          # giant step size for Tier-1 smooth bf16 path
    n_fast: int            # number of Tier-1 fast leapfrog steps per macro-segment
    h_stiff: float         # step size for Tier-3 stiff fp64 Krylov-Magnus path
    n_stiff: int           # number of Tier-3 Krylov-Magnus steps per macro-segment
    krylov_m: int          # Lanczos subspace rank (e.g. 6-14)
    tau_stiff: float       # Tier-1 curvature threshold tau_1: sigma(q) <= tau_1
    dh_max: float          # Tier-1 energy error ceiling |dH| <= dh_max
    anchor_c: float        # midpoint targeting factor ~ 0.5 * n_stiff * h_stiff
    anchor_r: float        # smooth velocity saturation radius for midpoint targeting
    anchor_sigma: float    # whitened Gaussian width of auxiliary anchor r(a | q, p)
    ou_rho: float          # partial momentum refreshment persistence in [0, 0.9]
    proxy_mode: str = "curvature"  # "curvature" (1-HVP Rayleigh) or "grad_norm"
    # Tier-2 (fp64 Mid Leapfrog) parameters for Recursive 3-Tier Cascade
    use_mid_tier: bool = True      # True: 3-tier (bf16 -> fp64 LF -> KM); False: 2-tier ablation
    h_mid: float = 0.15            # step size for Tier-2 fp64 leapfrog
    n_mid: int = 3                 # number of Tier-2 fp64 leapfrog steps
    tau_mid: float = 100.0         # Tier-2 curvature threshold tau_2 >= tau_1
    dh_mid: float = 0.9            # Tier-2 energy error ceiling |dH| <= dh_mid
    use_curvature_proxy: bool = True  # dynamic bool leaf for zero-recompile ablation


jax.tree_util.register_pytree_node(
    FrozenJITKMPlan,
    lambda p: (
        (
            p.inv_sqrt_m,
            jnp.asarray(p.h_fast, dtype=jnp.float64),
            jnp.asarray(p.h_stiff, dtype=jnp.float64),
            jnp.asarray(p.tau_stiff, dtype=jnp.float64),
            jnp.asarray(p.dh_max, dtype=jnp.float64),
            jnp.asarray(p.anchor_c, dtype=jnp.float64),
            jnp.asarray(p.anchor_r, dtype=jnp.float64),
            jnp.asarray(p.anchor_sigma, dtype=jnp.float64),
            jnp.asarray(p.ou_rho, dtype=jnp.float64),
            jnp.asarray(p.use_mid_tier, dtype=jnp.bool_),
            jnp.asarray(p.h_mid, dtype=jnp.float64),
            jnp.asarray(p.tau_mid, dtype=jnp.float64),
            jnp.asarray(p.dh_mid, dtype=jnp.float64),
            jnp.asarray(p.use_curvature_proxy, dtype=jnp.bool_),
        ),
        (
            int(p.n_fast),
            int(p.n_stiff),
            int(p.krylov_m),
            int(p.n_mid),
        ),
    ),
    lambda aux, leaves: FrozenJITKMPlan(
        inv_sqrt_m=leaves[0],
        h_fast=leaves[1],
        n_fast=aux[0],
        h_stiff=leaves[2],
        n_stiff=aux[1],
        krylov_m=aux[2],
        tau_stiff=leaves[3],
        dh_max=leaves[4],
        anchor_c=leaves[5],
        anchor_r=leaves[6],
        anchor_sigma=leaves[7],
        ou_rho=leaves[8],
        proxy_mode="curvature",
        use_mid_tier=leaves[9],
        h_mid=leaves[10],
        n_mid=aux[3],
        tau_mid=leaves[11],
        dh_mid=leaves[12],
        use_curvature_proxy=leaves[13],
    ),
)


def make_bf16_grad_u_oracle(
    log_prob_bf16_fn: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
    """Wrap a bfloat16 log-density into a deterministic fp64->bf16->fp64 potential gradient.

    Computes ``g_bf16(q) = cast_fp64(cast_bf16(-grad log p_bf16(cast_bf16(q))))``.
    Because ``g_bf16`` depends ONLY on position ``q`` (independent of momentum ``p``),
    the fp64 momentum kicks ``p <- p - (h/2) * g_bf16(q)`` are unit-Jacobian
    F-reversible shears in exact real arithmetic.
    """
    raw_grad = jax.grad(lambda q16: -log_prob_bf16_fn(q16))

    def grad_u_bf16(q_fp64: jax.Array) -> jax.Array:
        q16 = jnp.astype(q_fp64, jnp.bfloat16)
        g16 = raw_grad(q16)
        return jnp.astype(jnp.astype(g16, jnp.bfloat16), jnp.float64)

    return grad_u_bf16


def hamiltonian_fp64(
    q: jax.Array,
    p: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
) -> jax.Array:
    """Exact fp64 canonical Hamiltonian H(q, p) = -log p(q) + 0.5 ||M^{-1/2} p||_2^2."""
    u = -log_prob_fp64(q)
    k = 0.5 * jnp.sum((inv_sqrt_m * p) ** 2)
    return u + k


# =============================================================================
# 2. Fast Path & Symmetric Reversible Guard
# =============================================================================


def fast_bf16_integrate(
    q: jax.Array,
    p: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_fast: float,
    n_fast: int,
) -> tuple[jax.Array, jax.Array]:
    """Exact fp64-state / bf16-force velocity-Verlet integrator (n_fast + 1 grad evals)."""
    inv_m = inv_sqrt_m**2
    g = grad_u_bf16(q)
    p = p - 0.5 * h_fast * g

    def _body(_, state):
        q_c, p_c = state
        q_n = q_c + h_fast * (inv_m * p_c)
        g_n = grad_u_bf16(q_n)
        p_n = p_c - h_fast * g_n
        return q_n, p_n

    q, p = jax.lax.fori_loop(0, n_fast - 1, _body, (q, p))
    q = q + h_fast * (inv_m * p)
    g_end = grad_u_bf16(q)
    p = p - 0.5 * h_fast * g_end
    return q, p


def fp64_leapfrog_integrate(
    q: jax.Array,
    p: jax.Array,
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_mid: float,
    n_mid: int,
) -> tuple[jax.Array, jax.Array]:
    """Exact fp64 velocity-Verlet integrator for Tier-2 Mid Set F_2 (n_mid + 1 fp64 grads)."""
    inv_m = inv_sqrt_m**2
    g = grad_u_fp64(q)
    p = p - 0.5 * h_mid * g

    def _body(_, state):
        q_c, p_c = state
        q_n = q_c + h_mid * (inv_m * p_c)
        g_n = grad_u_fp64(q_n)
        p_n = p_c - h_mid * g_n
        return q_n, p_n

    q, p = jax.lax.fori_loop(0, n_mid - 1, _body, (q, p))
    q = q + h_mid * (inv_m * p)
    g_end = grad_u_fp64(q)
    p = p - 0.5 * h_mid * g_end
    return q, p


def position_grad_norm_proxy(
    q: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
) -> jax.Array:
    """Legacy gradient-norm stiffness proxy sigma_grad(q) = ||M^{-1/2} g_bf16(q)||_2."""
    g = grad_u_bf16(q)
    norm = jnp.linalg.norm(inv_sqrt_m * g)
    return jnp.where(jnp.isfinite(norm), norm, jnp.inf)


def position_curvature_proxy(
    q: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    """Position-only 1-HVP Rayleigh-Quotient curvature proxy through bf16 oracle.

    Computes ``|u(q)^T (s * J_{g_bf16}(q)[s * u(q)])|`` via JAX forward-mode JVP
    of ``grad_u_bf16`` along the normalized whitened gradient
    ``u = g_white / sqrt(||g_white||_2^2 + eps)``, ``v = s * u``.
    Because the primal, tangent, and output pass through bf16 casts, this
    approximates (rather than equals) the unrounded smooth Rayleigh quotient;
    normalizing ``u`` (||u||_2 <= 1) mitigates tangent overflow, though extreme
    preconditioner entries ``s`` can still underflow or overflow bf16.
    Depends strictly on ``q`` (never ``p``), so Fast-Set Closure holds identically.
    """
    g = grad_u_bf16(q)
    g_white = inv_sqrt_m * g
    g_norm_sq = jnp.sum(g_white**2)
    inv_denom = jax.lax.rsqrt(g_norm_sq + eps)
    u = g_white * inv_denom
    v = inv_sqrt_m * u
    _, hv = jax.jvp(grad_u_bf16, (q,), (v,))
    hv_white = inv_sqrt_m * hv
    rayleigh = jnp.abs(jnp.dot(u, hv_white))
    valid = (
        jnp.all(jnp.isfinite(g))
        & jnp.all(jnp.isfinite(hv))
        & jnp.isfinite(rayleigh)
    )
    return jnp.where(valid, rayleigh, jnp.inf)


def position_stiffness_proxy(
    q: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    use_curvature_proxy: jax.Array | bool = True,
) -> jax.Array:
    """Dispatch position-only flip-invariant stiffness proxy sigma(q)."""
    return jax.lax.cond(
        jnp.asarray(use_curvature_proxy, dtype=jnp.bool_),
        lambda _: position_curvature_proxy(q, grad_u_bf16, inv_sqrt_m),
        lambda _: position_grad_norm_proxy(q, grad_u_bf16, inv_sqrt_m),
        operand=None,
    )


def eval_fast_path_and_guard(
    q: jax.Array,
    p: jax.Array,
    h_init: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    sig_start: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run Tier-1 speculative bf16 path and evaluate flip-symmetric guard A_1(z, z').

    Short-circuits bf16 integration whenever ``sig_start > tau_stiff`` (since
    ``max(sig_start, sig_end) > tau_stiff`` guarantees ``A_1 = 0`` identically).
    Returns ``(q_fast, p_fast, h_fast_end, admitted_bool, did_eval_float)``.
    By the Fast-Set Closure Theorem, ``admitted == True`` implies the time-reversed
    endpoint ``(q_fast, -p_fast)`` is also admitted to F_1, so zero reverse checks are needed.
    """
    if sig_start is None:
        sig_start = position_stiffness_proxy(
            q, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
        )

    def _run_fast(_):
        q_f, p_f = fast_bf16_integrate(
            q, p, grad_u_bf16, plan.inv_sqrt_m, plan.h_fast, plan.n_fast
        )
        sig_end = position_stiffness_proxy(
            q_f, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
        )
        h_end = hamiltonian_fp64(q_f, p_f, log_prob_fp64, plan.inv_sqrt_m)
        all_finite = (
            jnp.all(jnp.isfinite(q_f))
            & jnp.all(jnp.isfinite(p_f))
            & jnp.isfinite(h_end)
            & jnp.isfinite(h_init)
        )
        admitted = (
            all_finite
            & (sig_end <= plan.tau_stiff)
            & (jnp.abs(h_end - h_init) <= plan.dh_max)
        )
        return q_f, p_f, h_end, admitted, jnp.asarray(1.0)

    def _skip_fast(_):
        return q, p, h_init, jnp.asarray(False), jnp.asarray(0.0)

    return jax.lax.cond(
        sig_start <= plan.tau_stiff, _run_fast, _skip_fast, operand=None
    )


def eval_mid_path_and_guard(
    q: jax.Array,
    p: jax.Array,
    h_init: jax.Array,
    sig_start: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run Tier-2 fp64 mid leapfrog path and evaluate flip-symmetric guard A_2(z, z').

    Short-circuits whenever ``~plan.use_mid_tier`` or ``sig_start > plan.tau_mid``.
    Returns ``(q_mid, p_mid, h_mid_end, sig_end, admitted_bool, did_eval_float)``.
    By the Recursive Nested Closure Theorem, whenever ``z in F_2 = F_1^c cap {A_2 = 1}``,
    its time-reversed image ``w = (q_mid, -p_mid)`` automatically satisfies ``A_2(w, Phi_2(w)) = 1``,
    so membership ``w in F_2`` requires checking ONLY ``w not in F_1``.
    """
    can_try = plan.use_mid_tier & (sig_start <= plan.tau_mid)

    def _run_mid(_):
        q_m, p_m = fp64_leapfrog_integrate(
            q, p, grad_u_fp64, plan.inv_sqrt_m, plan.h_mid, plan.n_mid
        )
        sig_end = position_stiffness_proxy(
            q_m, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
        )
        h_end = hamiltonian_fp64(q_m, p_m, log_prob_fp64, plan.inv_sqrt_m)
        all_finite = (
            jnp.all(jnp.isfinite(q_m))
            & jnp.all(jnp.isfinite(p_m))
            & jnp.isfinite(h_end)
            & jnp.isfinite(h_init)
        )
        admitted = (
            all_finite
            & (sig_end <= plan.tau_mid)
            & (jnp.abs(h_end - h_init) <= plan.dh_mid)
        )
        return q_m, p_m, h_end, sig_end, admitted, jnp.asarray(1.0)

    def _skip_mid(_):
        return q, p, h_init, sig_start, jnp.asarray(False), jnp.asarray(0.0)

    return jax.lax.cond(can_try, _run_mid, _skip_mid, operand=None)


# =============================================================================
# 3. CGS-Lanczos (m HVPs, O(m^2 d + m^3) assembly) & Shifted Krylov-Magnus
# =============================================================================


def build_lanczos_positive_operator(
    anchor: jax.Array,
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    krylov_m: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build rank-m positive-curvature operator A_m^+(a) = W_m^T diag(w^2 1[w>1e-3]) W_m.

    Uses ``m = min(krylov_m, d)`` whitened Hessian-vector products (HVPs) with
    full Classical Gram-Schmidt (CGS) reorthogonalization, O(m^2 d + m^3) basis
    assembly, and O(md) per modal application. Pure deterministic function of
    ``anchor``; handles lucky breakdowns and non-finite tails cleanly.
    """
    d = anchor.shape[0]
    m = min(int(krylov_m), int(d))

    g0_raw = grad_u_fp64(anchor)
    g0_white = jnp.where(jnp.isfinite(g0_raw), inv_sqrt_m * g0_raw, 0.0)
    g0_norm = jnp.linalg.norm(g0_white)

    # Deterministic seed vector (falls back to e_0 if anchor sits at MAP or overflows)
    e0 = jnp.zeros((d,), dtype=jnp.float64).at[0].set(1.0)
    v0 = jnp.where(
        jnp.isfinite(g0_norm) & (g0_norm > 1e-12),
        g0_white / jnp.maximum(g0_norm, 1e-12),
        e0,
    )

    def whitened_hvp(v: jax.Array) -> jax.Array:
        _, hv = jax.jvp(grad_u_fp64, (anchor,), (inv_sqrt_m * v,))
        out = inv_sqrt_m * hv
        return jnp.where(jnp.isfinite(out), out, 0.0)

    Q = jnp.zeros((m, d), dtype=jnp.float64)
    alphas = jnp.zeros((m,), dtype=jnp.float64)
    betas = jnp.zeros((m,), dtype=jnp.float64)

    def _lanczos_step(carry, j):
        Q_c, alphas_c, betas_c, v_cur, v_prev, beta_prev, active = carry
        v_safe = jnp.where(active, v_cur, 0.0)
        Q_c = Q_c.at[j].set(v_safe)
        w = jnp.where(active, whitened_hvp(v_safe), 0.0)
        alpha_j = jnp.where(active, jnp.dot(v_safe, w), 0.0)
        w = w - alpha_j * v_safe - beta_prev * v_prev
        # Full Classical Gram-Schmidt (CGS) reorthogonalization against all prior basis vectors
        proj = Q_c @ w  # (m,)
        w = w - proj @ Q_c  # (d,)
        beta_j = jnp.where(active, jnp.linalg.norm(w), 0.0)
        next_active = active & (beta_j > 1e-10) & jnp.isfinite(beta_j)
        v_next = jnp.where(next_active, w / jnp.maximum(beta_j, 1e-12), 0.0)
        alphas_c = alphas_c.at[j].set(jnp.where(jnp.isfinite(alpha_j), alpha_j, 0.0))
        safe_beta_j = jnp.where(next_active, beta_j, 0.0)
        betas_c = betas_c.at[j].set(safe_beta_j)
        return (Q_c, alphas_c, betas_c, v_next, v_safe, safe_beta_j, next_active), None

    init = (
        Q,
        alphas,
        betas,
        v0,
        jnp.zeros((d,), dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(True),
    )
    (Q_mat, alphas, betas, _, _, _, _), _ = jax.lax.scan(
        _lanczos_step, init, jnp.arange(m)
    )

    # Assemble tiny m x m symmetric tridiagonal matrix and eigendecompose
    T_m = jnp.diag(alphas)
    if m > 1:
        off = jnp.diag(betas[:-1], k=1)
        T_m = T_m + off + off.T
    T_m = 0.5 * (T_m + T_m.T)
    eigvals, U_m = jnp.linalg.eigh(T_m)

    # Retain strictly positive stiff curvature modes; non-positive modes stay in residual
    omegas = jnp.sqrt(jnp.clip(eigvals, 0.0, 1e8))  # (m,)
    W_m = U_m.T @ Q_mat  # (m, d) orthonormal eigen-basis rows
    g_proj = W_m @ g0_white  # (m,)
    # Mask shift on near-zero frequencies to avoid dividing by omega^2 -> 0
    g_hat = jnp.where(omegas > 1e-3, g_proj, 0.0)  # (m,)
    return W_m, omegas, g_hat


def krylov_magnus_integrate(
    q: jax.Array,
    p: jax.Array,
    anchor: jax.Array,
    W_m: jax.Array,      # (m, d)
    omegas: jax.Array,   # (m,)
    g_hat: jax.Array,    # (m,)
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_stiff: float,
    n_stiff: int,
) -> tuple[jax.Array, jax.Array]:
    """Exact symplectic, F-reversible Shifted Krylov-Magnus Strang integrator.

    Zero Lanczos truncation bias: the identical rank-m operator A_m^+(a) and linear
    shift g_parallel appear in both the analytical harmonic flow and the subtracted
    nonlinear residual force.
    """
    s = inv_sqrt_m
    qt = (q - anchor) / s
    pt = s * p

    pos = omegas > 1e-3
    w2 = jnp.where(pos, omegas**2, 0.0)
    safe_w = jnp.where(pos, omegas, 1.0)
    shifts = jnp.where(pos, g_hat / (safe_w**2), 0.0)  # d_j = g_hat_j / w_j^2
    cos_wh = jnp.where(pos, jnp.cos(safe_w * h_stiff), 1.0)
    sinc_wh = jnp.where(pos, jnp.sin(safe_w * h_stiff) / safe_w, h_stiff)
    w_sin_wh = jnp.where(pos, safe_w * jnp.sin(safe_w * h_stiff), 0.0)

    def residual_force(qt_cur: jax.Array) -> jax.Array:
        q_cur = anchor + s * qt_cur
        g_white = s * grad_u_fp64(q_cur)
        cq = W_m @ qt_cur
        # f_R = -grad_qt U + A_m^+ qt + g_parallel
        return -g_white + (w2 * cq + g_hat) @ W_m

    def exact_shifted_osc(
        qt_cur: jax.Array, pt_cur: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        cq = W_m @ qt_cur
        cp = W_m @ pt_cur
        qt_perp = qt_cur - cq @ W_m
        pt_perp = pt_cur - cp @ W_m

        # Exact analytical rotation on shifted stiff modes + free drift on complement
        cq_s = cq + shifts
        cq_new = -shifts + cos_wh * cq_s + sinc_wh * cp
        cp_new = -w_sin_wh * cq_s + cos_wh * cp
        qt_perp_new = qt_perp + h_stiff * pt_perp
        return (cq_new @ W_m) + qt_perp_new, (cp_new @ W_m) + pt_perp

    # Strang composition: Half-Kick -> (ExpOsc -> Full-Kick)^(n-1) -> ExpOsc -> Half-Kick
    pt = pt + 0.5 * h_stiff * residual_force(qt)

    def _step(_, state):
        qt_c, pt_c = state
        qt_n, pt_n = exact_shifted_osc(qt_c, pt_c)
        pt_n = pt_n + h_stiff * residual_force(qt_n)
        return qt_n, pt_n

    qt, pt = jax.lax.fori_loop(0, n_stiff - 1, _step, (qt, pt))
    qt, pt = exact_shifted_osc(qt, pt)
    pt = pt + 0.5 * h_stiff * residual_force(qt)
    return anchor + s * qt, pt / s


# =============================================================================
# 4. Midpoint-Targeted Anchor Density & Single Reversible Spatial-JIT HMC Step
# =============================================================================


def anchor_mean(q: jax.Array, p: jax.Array, plan: FrozenJITKMPlan) -> jax.Array:
    """Flip-antisymmetric midpoint target: mu_a(q', -p') ~ mu_a(q, p) ~ q_mid."""
    p_white = plan.inv_sqrt_m * p
    scale = 1.0 / jnp.sqrt(1.0 + jnp.sum(p_white**2) / (plan.anchor_r**2))
    return q + (plan.anchor_c * scale) * ((plan.inv_sqrt_m**2) * p)


def anchor_log_density(
    a: jax.Array, q: jax.Array, p: jax.Array, plan: FrozenJITKMPlan
) -> jax.Array:
    """Unnormalized log-density log r(a | q, p) (cancels constant in ratio)."""
    diff_white = (a - anchor_mean(q, p, plan)) / plan.inv_sqrt_m
    return -0.5 * jnp.sum((diff_white / plan.anchor_sigma) ** 2)


def spatial_jit_km_hmc_step(
    q: jax.Array,
    p: jax.Array,
    step_key: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    enforce_rev_guard: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """One exact Tier-2 Spatial-JIT 3-Tier Cascade Krylov-Magnus Mixed-Precision HMC step.

    Implements the Recursive Nested Closure partition R^{2d} = F_1 U F_2 U S:
      - Tier 1 (F_1): bf16-force / fp64-state leapfrog, zero reverse check.
      - Tier 2 (F_2 <= F_1^c): fp64 mid leapfrog, checks only w not in F_1.
      - Tier 3 (S = (F_1 U F_2)^c): fp64 Shifted Krylov-Magnus, checks w in S.
    When ``plan.use_mid_tier == False``, F_2 = empty and this reduces identically
    to the 2-tier (bf16 -> KM) kernel.
    Preserves ``pi(q) * N(p | 0, M)`` in exact real arithmetic (stationarity via
    composition of the skew-reversible pre-refresh kernel F B with exact OU refresh).
    """
    k_anch, k_mh, k_ou = jax.random.split(step_key, 3)
    h_init = hamiltonian_fp64(q, p, log_prob_fp64, plan.inv_sqrt_m)
    sig_start = position_stiffness_proxy(
        q, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
    )

    # 1. Tier-1 speculative fast path (bf16 force / fp64 state) + flip-symmetric guard A_1
    q_f, p_f, h_f, fast_admitted, did_fast_eval = eval_fast_path_and_guard(
        q, p, h_init, log_prob_fp64, grad_u_bf16, plan, sig_start=sig_start
    )

    def _branch_fast(_):
        log_acc = jnp.minimum(0.0, h_init - h_f)
        return (
            q_f,
            p_f,
            log_acc,
            jnp.asarray(0.0),  # used_mid
            jnp.asarray(0.0),  # used_stiff
            jnp.asarray(0.0),  # did_mid_eval
            jnp.asarray(False),  # boundary_bounce
            jnp.asarray(0.0),  # did_rev_fast_check
            jnp.asarray(0.0),  # did_rev_mid_check
        )

    def _branch_not_fast(_):
        # 2. Tier-2 mid path (fp64 leapfrog) + flip-symmetric guard A_2
        q_m, p_m, h_m, sig_m_end, mid_admitted, did_mid_eval = eval_mid_path_and_guard(
            q, p, h_init, sig_start, log_prob_fp64, grad_u_fp64, grad_u_bf16, plan
        )

        def _prop_mid(_):
            return (
                q_m,
                p_m,
                h_m,
                sig_m_end,
                jnp.asarray(0.0),  # log_r_ratio = 0 for Tier 2
                jnp.asarray(True),  # finite_ok (already checked in A_2)
                jnp.asarray(1.0),  # used_mid
                jnp.asarray(0.0),  # used_stiff
            )

        def _prop_stiff(_):
            # 3. Tier-3 stiff path: midpoint-targeted anchor + O(md) Shifted Krylov-Magnus
            mu_a = anchor_mean(q, p, plan)
            a = mu_a + (plan.anchor_sigma * plan.inv_sqrt_m) * jax.random.normal(
                k_anch, q.shape, dtype=jnp.float64
            )
            W_m, omegas, g_hat = build_lanczos_positive_operator(
                a, grad_u_fp64, plan.inv_sqrt_m, plan.krylov_m
            )
            q_s, p_s = krylov_magnus_integrate(
                q,
                p,
                a,
                W_m,
                omegas,
                g_hat,
                grad_u_fp64,
                plan.inv_sqrt_m,
                plan.h_stiff,
                plan.n_stiff,
            )
            h_s = hamiltonian_fp64(q_s, p_s, log_prob_fp64, plan.inv_sqrt_m)
            sig_s_end = position_stiffness_proxy(
                q_s, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
            )
            finite_s = (
                jnp.all(jnp.isfinite(q_s))
                & jnp.all(jnp.isfinite(p_s))
                & jnp.isfinite(h_s)
            )
            log_r_ratio = anchor_log_density(a, q_s, -p_s, plan) - anchor_log_density(
                a, q, p, plan
            )
            return (
                q_s,
                p_s,
                h_s,
                sig_s_end,
                log_r_ratio,
                finite_s,
                jnp.asarray(0.0),  # used_mid
                jnp.asarray(1.0),  # used_stiff
            )

        (
            q_c,
            p_c,
            h_c,
            sig_c_end,
            log_r_ratio,
            finite_c,
            used_mid,
            used_stiff,
        ) = jax.lax.cond(mid_admitted, _prop_mid, _prop_stiff, operand=None)

        # 4. Shared reverse Tier-1 check w = (q_c, -p_c) not in F_1 (both Tier 2 and Tier 3 need it).
        # By Recursive Nested Closure, Tier 2 needs ONLY this check (A_2(w, Phi_2(w))=1 is automatic).
        _, _, _, rev_in_f1, did_rev_fast = eval_fast_path_and_guard(
            q_c, -p_c, h_c, log_prob_fp64, grad_u_bf16, plan, sig_start=sig_c_end
        )

        # Tier 3 additionally checks w not in F_2 when use_mid_tier=True and w not in F_1.
        def _check_rev_mid(_):
            _, _, _, _, rev_in_f2_loc, did_rev_mid_loc = eval_mid_path_and_guard(
                q_c,
                -p_c,
                h_c,
                sig_c_end,
                log_prob_fp64,
                grad_u_fp64,
                grad_u_bf16,
                plan,
            )
            return rev_in_f2_loc, did_rev_mid_loc

        rev_in_f2, did_rev_mid = jax.lax.cond(
            (~mid_admitted) & (~rev_in_f1) & plan.use_mid_tier,
            _check_rev_mid,
            lambda _: (jnp.asarray(False), jnp.asarray(0.0)),
            operand=None,
        )

        rev_ok = (~rev_in_f1) & (~rev_in_f2)
        rev_ok = jnp.where(enforce_rev_guard, rev_ok, jnp.asarray(True))

        raw_log_acc = (h_init - h_c) + log_r_ratio
        log_acc = jnp.where(rev_ok & finite_c, jnp.minimum(0.0, raw_log_acc), -jnp.inf)
        return (
            q_c,
            p_c,
            log_acc,
            used_mid,
            used_stiff,
            did_mid_eval,
            ~rev_ok,  # boundary_bounce
            did_rev_fast,
            did_rev_mid,
        )

    (
        q_prop,
        p_prop,
        log_acc,
        used_mid,
        used_stiff,
        did_mid_eval,
        boundary_bounce,
        did_rev_fast_check,
        did_rev_mid_check,
    ) = jax.lax.cond(fast_admitted, _branch_fast, _branch_not_fast, operand=None)

    # 6. Exact involutive MH + persistent flip (on reject, p -> -p)
    accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
    q_next = jnp.where(accept, q_prop, q)
    p_next = jnp.where(accept, p_prop, -p)

    # 7. Exact Ornstein-Uhlenbeck partial momentum refreshment
    xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
    p_refreshed = (
        plan.ou_rho * p_next
        + jnp.sqrt(1.0 - plan.ou_rho**2) * (xi / plan.inv_sqrt_m)
    )

    stats = {
        "accepted": accept.astype(jnp.float64),
        "used_fast": fast_admitted.astype(jnp.float64),
        "used_mid": used_mid,
        "used_stiff": used_stiff,
        "did_fast_eval": did_fast_eval,
        "did_mid_eval": did_mid_eval,
        "boundary_bounce": boundary_bounce.astype(jnp.float64),
        "did_rev_fast_check": did_rev_fast_check,
        "did_rev_mid_check": did_rev_mid_check,
        "did_rev_check": jnp.maximum(did_rev_fast_check, did_rev_mid_check),
        "accept_prob": jnp.exp(jnp.clip(log_acc, -50.0, 0.0)),
        "selected_tier": jnp.where(
            fast_admitted,
            jnp.asarray(1, dtype=jnp.int32),
            jnp.where(used_mid > 0.5, jnp.asarray(2, dtype=jnp.int32), jnp.asarray(3, dtype=jnp.int32)),
        ),
        "nonfinite_reject": (~jnp.isfinite(log_acc) & (~boundary_bounce)).astype(jnp.float64),
    }
    return q_next, p_refreshed, stats


# =============================================================================
# 5. Two-Phase Public API (Phase-1 Planning & Frozen Phase-2 Execution)
# =============================================================================

_ANCHOR_CAL_CACHE: dict[tuple, Callable] = {}


def calibrate_anchor_sigma(
    pilot_stiff_q: jax.Array,
    base_plan: FrozenJITKMPlan,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    plan_key: jax.Array,
    candidate_mults: tuple[float, ...] = (0.75, 1.0, 1.5, 2.25),
) -> tuple[float, list[dict[str, float]]]:
    """Phase-1 pilot calibration of ``anchor_sigma`` on stiff pilot states.

    Evaluates ``log_r_ratio`` variance, ``boundary_bounce_rate``, and stiff-path
    acceptance probability across candidate ``anchor_sigma`` scales using only
    Phase-1 pilot states and ``plan_key``. The winning ``anchor_sigma`` is then
    frozen prior to Phase-2 execution, preserving strict exactness.
    """
    q_batch = jnp.asarray(pilot_stiff_q, dtype=jnp.float64)
    if q_batch.ndim == 1:
        q_batch = q_batch[None, :]
    n_pilot, d = q_batch.shape

    ckey = (
        id(log_prob_fp64),
        id(log_prob_bf16),
        n_pilot,
        d,
        int(base_plan.n_fast),
        int(base_plan.n_mid),
        int(base_plan.n_stiff),
        int(base_plan.krylov_m),
        str(base_plan.proxy_mode),
    )

    if ckey not in _ANCHOR_CAL_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

        @jax.jit
        def _eval_candidate(q_states, p_states, anch_eps, plan_arg):
            def _one(q, p, eps):
                h_init = hamiltonian_fp64(q, p, log_prob_fp64, plan_arg.inv_sqrt_m)
                mu_a = anchor_mean(q, p, plan_arg)
                a = mu_a + (plan_arg.anchor_sigma * plan_arg.inv_sqrt_m) * eps
                W_m, omegas, g_hat = build_lanczos_positive_operator(
                    a, grad_u_fp64, plan_arg.inv_sqrt_m, plan_arg.krylov_m
                )
                q_s, p_s = krylov_magnus_integrate(
                    q,
                    p,
                    a,
                    W_m,
                    omegas,
                    g_hat,
                    grad_u_fp64,
                    plan_arg.inv_sqrt_m,
                    plan_arg.h_stiff,
                    plan_arg.n_stiff,
                )
                h_s = hamiltonian_fp64(q_s, p_s, log_prob_fp64, plan_arg.inv_sqrt_m)
                sig_end = position_stiffness_proxy(
                    q_s, grad_u_bf16, plan_arg.inv_sqrt_m, use_curvature_proxy=plan_arg.use_curvature_proxy
                )
                tau_thresh = jnp.where(
                    plan_arg.use_mid_tier, plan_arg.tau_mid, plan_arg.tau_stiff
                )
                rev_in_stiff = sig_end > tau_thresh
                finite_s = (
                    jnp.all(jnp.isfinite(q_s))
                    & jnp.all(jnp.isfinite(p_s))
                    & jnp.isfinite(h_s)
                )
                log_r_ratio = anchor_log_density(
                    a, q_s, -p_s, plan_arg
                ) - anchor_log_density(a, q, p, plan_arg)
                log_r_finite = jnp.isfinite(log_r_ratio)
                valid_s = finite_s & log_r_finite
                safe_log_r = jnp.where(log_r_finite, log_r_ratio, 0.0)
                raw_log_acc = (h_init - h_s) + safe_log_r
                log_acc = jnp.where(
                    rev_in_stiff & valid_s, jnp.minimum(0.0, raw_log_acc), -jnp.inf
                )
                acc_prob = jnp.where(valid_s & rev_in_stiff, jnp.exp(jnp.clip(log_acc, -50.0, 0.0)), 0.0)
                bounce = (~rev_in_stiff).astype(jnp.float64)
                invalid = (~valid_s).astype(jnp.float64)
                return acc_prob, bounce, safe_log_r, invalid

            return jax.vmap(_one)(q_states, p_states, anch_eps)

        _ANCHOR_CAL_CACHE[ckey] = _eval_candidate

    k_p, k_a = jax.random.split(plan_key)
    p_states = (
        jax.random.normal(k_p, (n_pilot, d), dtype=jnp.float64)
        / base_plan.inv_sqrt_m[None, :]
    )
    anch_eps = jax.random.normal(k_a, (n_pilot, d), dtype=jnp.float64)

    base_sigma = float(base_plan.anchor_sigma)
    best_sigma = base_sigma
    best_score = -float("inf")
    diagnostics: list[dict[str, float]] = []

    for mult in candidate_mults:
        cand_sigma = float(base_sigma * mult)
        cand_plan = FrozenJITKMPlan(
            inv_sqrt_m=base_plan.inv_sqrt_m,
            h_fast=base_plan.h_fast,
            n_fast=base_plan.n_fast,
            h_stiff=base_plan.h_stiff,
            n_stiff=base_plan.n_stiff,
            krylov_m=base_plan.krylov_m,
            tau_stiff=base_plan.tau_stiff,
            dh_max=base_plan.dh_max,
            anchor_c=base_plan.anchor_c,
            anchor_r=base_plan.anchor_r,
            anchor_sigma=cand_sigma,
            ou_rho=base_plan.ou_rho,
            proxy_mode=base_plan.proxy_mode,
            use_mid_tier=base_plan.use_mid_tier,
            h_mid=base_plan.h_mid,
            n_mid=base_plan.n_mid,
            tau_mid=base_plan.tau_mid,
            dh_mid=base_plan.dh_mid,
            use_curvature_proxy=base_plan.use_curvature_proxy,
        )
        acc_probs, bounces, log_rs, invalids = _ANCHOR_CAL_CACHE[ckey](
            q_batch, p_states, anch_eps, cand_plan
        )
        mean_acc = float(jnp.mean(acc_probs))
        bounce_rate = float(jnp.mean(bounces))
        invalid_rate = float(jnp.mean(invalids))
        log_r_var = float(jnp.var(jnp.clip(log_rs, -50.0, 50.0)))
        score = mean_acc - 1.0 * bounce_rate - 0.15 * (log_r_var**0.5)
        diagnostics.append(
            {
                "mult": float(mult),
                "anchor_sigma": cand_sigma,
                "mean_acc": mean_acc,
                "bounce_rate": bounce_rate,
                "invalid_rate": invalid_rate,
                "log_r_var": log_r_var,
                "score": score,
            }
        )
        if score > best_score:
            best_score = score
            best_sigma = cand_sigma

    return best_sigma, diagnostics


def plan_jit_km(
    init_cov_diag: jax.Array,    # (d,) frozen variance estimate from Stage 0/1 scouts
    pilot_stiffness_p80: float,  # high-quantile sigma(q) from Stage 1 pilot draws
    base_step: float = 0.25,
    n_fast: int = 4,
    n_stiff: int = 4,
    krylov_m: int = 14,
    dh_max: float = 0.35,
    ou_rho: float = 0.75,
    tau_stiff_override: float | None = None,
    anchor_sigma_override: float | None = None,
    proxy_mode: str = "curvature",
    pilot_stiff_q: jax.Array | None = None,
    log_prob_fp64: Callable[[jax.Array], jax.Array] | None = None,
    log_prob_bf16: Callable[[jax.Array], jax.Array] | None = None,
    plan_key: jax.Array | None = None,
    anchor_sigma_candidates: tuple[float, ...] = (0.75, 1.0, 1.5, 2.25),
    use_mid_tier: bool = True,
    h_mid_scale: float = 0.55,
    n_mid: int = 3,
    tau_mid_override: float | None = None,
    tau_mid_mult: float = 8.0,
    dh_mid: float | None = None,
    h_stiff_override: float | None = None,
) -> FrozenJITKMPlan:
    """Phase 1 (uses Stage-1 pilot stats ONLY): freeze all thresholds and step sizes."""
    inv_sqrt_m = jnp.sqrt(
        jnp.clip(jnp.asarray(init_cov_diag, dtype=jnp.float64), 1e-6, 1e6)
    )
    h_fast = float(base_step)
    h_mid = float(h_mid_scale * h_fast)
    h_stiff = float(h_stiff_override) if h_stiff_override is not None else 0.6 * h_fast
    seg_time = h_stiff * int(n_stiff)

    if tau_stiff_override is not None:
        tau_val = float(tau_stiff_override)
    elif proxy_mode == "curvature":
        # Verlet linear-stability curvature floor: h_fast^2 * omega^2 <= 2.0 (half the 4.0 limit)
        verlet_curv_floor = 2.0 / max(h_fast**2, 1e-6)
        tau_val = max(float(pilot_stiffness_p80), verlet_curv_floor)
    else:
        tau_val = max(float(pilot_stiffness_p80), 10.0)

    if tau_mid_override is not None:
        tau_mid_val = float(tau_mid_override)
    elif proxy_mode == "curvature":
        verlet_mid_floor = 2.5 / max(h_mid**2, 1e-6)
        tau_mid_val = max(float(tau_mid_mult) * tau_val, verlet_mid_floor)
    else:
        tau_mid_val = float(tau_mid_mult) * tau_val

    dh_mid_val = float(dh_mid) if dh_mid is not None else float(dh_max)

    base_anchor_sig = max(seg_time, 0.75)
    anchor_sig = (
        float(anchor_sigma_override)
        if anchor_sigma_override is not None
        else base_anchor_sig
    )

    plan = FrozenJITKMPlan(
        inv_sqrt_m=inv_sqrt_m,
        h_fast=h_fast,
        n_fast=int(n_fast),
        h_stiff=h_stiff,
        n_stiff=int(n_stiff),
        krylov_m=int(krylov_m),
        tau_stiff=tau_val,
        dh_max=float(dh_max),
        anchor_c=0.5 * seg_time,
        anchor_r=3.0 * float(jnp.sqrt(float(inv_sqrt_m.shape[0]))),
        anchor_sigma=anchor_sig,
        ou_rho=float(ou_rho),
        proxy_mode=str(proxy_mode),
        use_mid_tier=bool(use_mid_tier),
        h_mid=h_mid,
        n_mid=int(n_mid),
        tau_mid=tau_mid_val,
        dh_mid=dh_mid_val,
        use_curvature_proxy=(str(proxy_mode) == "curvature"),
    )

    if (
        anchor_sigma_override is None
        and pilot_stiff_q is not None
        and log_prob_fp64 is not None
        and log_prob_bf16 is not None
    ):
        key = plan_key if plan_key is not None else jax.random.PRNGKey(0)
        best_sig, _ = calibrate_anchor_sigma(
            pilot_stiff_q=pilot_stiff_q,
            base_plan=plan,
            log_prob_fp64=log_prob_fp64,
            log_prob_bf16=log_prob_bf16,
            plan_key=key,
            candidate_mults=anchor_sigma_candidates,
        )
        plan = FrozenJITKMPlan(
            inv_sqrt_m=plan.inv_sqrt_m,
            h_fast=plan.h_fast,
            n_fast=plan.n_fast,
            h_stiff=plan.h_stiff,
            n_stiff=plan.n_stiff,
            krylov_m=plan.krylov_m,
            tau_stiff=plan.tau_stiff,
            dh_max=plan.dh_max,
            anchor_c=plan.anchor_c,
            anchor_r=plan.anchor_r,
            anchor_sigma=best_sig,
            ou_rho=plan.ou_rho,
            proxy_mode=plan.proxy_mode,
            use_mid_tier=plan.use_mid_tier,
            h_mid=plan.h_mid,
            n_mid=plan.n_mid,
            tau_mid=plan.tau_mid,
            dh_mid=plan.dh_mid,
            use_curvature_proxy=plan.use_curvature_proxy,
        )

    return plan


_EXEC_JIT_CACHE: dict[tuple, Callable] = {}


def execute_jit_km(
    q0: jax.Array,  # (C, d) parallel chain initial states
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    exec_key: jax.Array,
    n_steps: int = 1000,
    enforce_rev_guard: bool = True,
) -> tuple[jax.Array, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier-2 exact sampling.

    Returns ``(draws, summary_stats)`` where ``draws`` has shape ``(n_steps, C, d)``.
    Caches the XLA-compiled kernel per ``(target, shape, static plan dims)`` so
    repeated seeds, 2-tier/3-tier ablations, and threshold sweeps avoid recompilation.
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    # Chunk into (4 chains x 40 steps) whenever divisible so both main runs (4 x 400)
    # and boundary stress tests (128 x 40) share a single compiled XLA kernel.
    chunk_c = 4 if (n_chains % 4 == 0) else n_chains
    chunk_t = 40 if (n_steps % 40 == 0) else n_steps
    cache_key = (
        id(log_prob_fp64),
        id(log_prob_bf16),
        chunk_c,
        d,
        int(plan.n_fast),
        int(plan.n_mid),
        int(plan.n_stiff),
        int(plan.krylov_m),
        int(chunk_t),
    )

    if cache_key not in _EXEC_JIT_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

        @jax.jit
        def _run_chunk(q_init, p_init, keys, plan_arg, rev_guard_flag):
            def _scan_body(carry, sk):
                q_c, p_c = carry
                ck = jax.random.split(sk, chunk_c)
                q_n, p_n, st = jax.vmap(
                    lambda qi, pi, ki: spatial_jit_km_hmc_step(
                        qi,
                        pi,
                        ki,
                        log_prob_fp64,
                        grad_u_fp64,
                        grad_u_bf16,
                        plan_arg,
                        enforce_rev_guard=rev_guard_flag,
                    )
                )(q_c, p_c, ck)
                return (q_n, p_n), (q_n, st)

            (q_fin, p_fin), (draws_seq, stats_seq) = jax.lax.scan(
                _scan_body, (q_init, p_init), keys
            )
            return q_fin, p_fin, draws_seq, stats_seq

        _EXEC_JIT_CACHE[cache_key] = _run_chunk

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / plan.inv_sqrt_m[None, :]
    n_c_chunks = n_chains // chunk_c
    n_t_chunks = n_steps // chunk_t
    c_keys = jax.random.split(k_run, n_c_chunks)
    rev_flag = jnp.asarray(enforce_rev_guard)
    runner = _EXEC_JIT_CACHE[cache_key]

    all_draws_c = []
    all_stats_c = []
    for ci in range(n_c_chunks):
        q_cur = q0[ci * chunk_c : (ci + 1) * chunk_c]
        p_cur = p0[ci * chunk_c : (ci + 1) * chunk_c]
        t_keys = jax.random.split(c_keys[ci], n_steps)
        draws_t = []
        stats_t = []
        for ti in range(n_t_chunks):
            tk = t_keys[ti * chunk_t : (ti + 1) * chunk_t]
            q_cur, p_cur, d_blk, s_blk = runner(q_cur, p_cur, tk, plan, rev_flag)
            draws_t.append(d_blk)
            stats_t.append(s_blk)
        all_draws_c.append(jnp.concatenate(draws_t, axis=0))
        all_stats_c.append(
            jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *stats_t)
        )

    draws = jnp.concatenate(all_draws_c, axis=1)
    stats_seq = jax.tree_util.tree_map(
        lambda *xs: jnp.concatenate(xs, axis=1), *all_stats_c
    )
    draws.block_until_ready()

    fast_frac = float(jnp.mean(stats_seq["used_fast"]))
    mid_frac = float(jnp.mean(stats_seq["used_mid"]))
    stiff_frac = float(jnp.mean(stats_seq["used_stiff"]))
    did_fast_eval = float(jnp.mean(stats_seq["did_fast_eval"]))
    did_mid_eval = float(jnp.mean(stats_seq["did_mid_eval"]))
    rev_fast_frac = float(jnp.mean(stats_seq["did_rev_fast_check"]))
    rev_mid_frac = float(jnp.mean(stats_seq["did_rev_mid_check"]))
    rev_check_frac = float(jnp.mean(stats_seq["did_rev_check"]))
    m_eff = min(plan.krylov_m, d)

    # Granular per-step logical work accounting (scalar branch work; under jax.vmap +
    # jax.lax.cond, batched execution may evaluate both branches when chains diverge):
    # - Curvature probes (each evaluates 1 bf16 gradient + 1 directional JVP):
    #   start probe (1) + fast end probe (did_fast_eval) + mid end probe (did_mid_eval)
    #   + stiff end probe (stiff_frac) + rev fast end probe (rev_fast_frac)
    #   + rev mid end probe (rev_mid_frac).
    # - Standalone bf16 force evaluations: (did_fast_eval + rev_fast_frac) * (n_fast + 1).
    # - Standalone fp64 force evaluations: (did_mid_eval + rev_mid_frac) * (n_mid + 1)
    #   + stiff_frac * (n_stiff + 2) [1 anchor grad + (n_stiff + 1) residual grads].
    # - Krylov fp64 HVPs: stiff_frac * m_eff.
    # - Endpoint fp64 log-density evaluations: 1 (init) + did_fast_eval + did_mid_eval
    #   + stiff_frac + rev_fast_frac + rev_mid_frac.
    is_curv = bool(plan.use_curvature_proxy)
    probe_evals_per_step = (
        1.0
        + did_fast_eval
        + did_mid_eval
        + stiff_frac
        + rev_fast_frac
        + rev_mid_frac
    )
    bf16_force_evals_per_step = (did_fast_eval + rev_fast_frac) * (plan.n_fast + 1)
    fp64_force_evals_per_step = (
        (did_mid_eval + rev_mid_frac) * (plan.n_mid + 1)
        + stiff_frac * (plan.n_stiff + 2)
    )
    krylov_hvps_per_step = stiff_frac * m_eff
    endpoint_densities_per_step = (
        1.0
        + did_fast_eval
        + did_mid_eval
        + stiff_frac
        + rev_fast_frac
        + rev_mid_frac
    )

    # Legacy modeled fp64-equivalent gradient cost (0.25x bf16 force/probe, 1.0x fp64 force/HVP)
    end_probe = 1.0 if is_curv else 0.0
    start_probe = 1.0 if is_curv else (1.0 - did_fast_eval)
    bf16_grads_per_step = (
        start_probe
        + did_fast_eval * (plan.n_fast + 1 + end_probe)
        + did_mid_eval * 1.0
        + stiff_frac * 1.0
        + rev_fast_frac * (plan.n_fast + 1 + end_probe)
        + rev_mid_frac * 1.0
    )
    fp64_grads_per_step = fp64_force_evals_per_step + krylov_hvps_per_step
    fp64_equiv_grads_per_step = 0.25 * bf16_grads_per_step + fp64_grads_per_step

    # Per-chain tier transition rate (fraction of consecutive steps changing selected tier)
    tiers_arr = stats_seq["selected_tier"]  # (n_steps, n_chains)
    if tiers_arr.shape[0] > 1:
        tier_transition_rate = float(jnp.mean(tiers_arr[1:] != tiers_arr[:-1]))
    else:
        tier_transition_rate = 0.0

    return draws, {
        "accept_rate": float(jnp.mean(stats_seq["accepted"])),
        "mean_accept_prob": float(jnp.mean(stats_seq["accept_prob"])),
        "fast_path_frac": fast_frac,
        "mid_path_frac": mid_frac,
        "stiff_path_frac": stiff_frac,
        "deopt_frac": 1.0 - fast_frac,
        "did_fast_eval_frac": did_fast_eval,
        "did_mid_eval_frac": did_mid_eval,
        "rev_fast_check_frac": rev_fast_frac,
        "rev_mid_check_frac": rev_mid_frac,
        "boundary_bounce_rate": float(jnp.mean(stats_seq["boundary_bounce"])),
        "rev_check_frac": rev_check_frac,
        "tier_transition_rate": tier_transition_rate,
        "nonfinite_reject_rate": float(jnp.mean(stats_seq["nonfinite_reject"])),
        "bf16_force_evals_per_step": float(bf16_force_evals_per_step),
        "fp64_force_evals_per_step": float(fp64_force_evals_per_step),
        "probe_evals_per_step": float(probe_evals_per_step),
        "krylov_hvps_per_step": float(krylov_hvps_per_step),
        "endpoint_densities_per_step": float(endpoint_densities_per_step),
        "bf16_grads_per_step": float(bf16_grads_per_step),
        "fp64_grads_per_step": float(fp64_grads_per_step),
        "fp64_equiv_grads_per_step": float(fp64_equiv_grads_per_step),
    }
