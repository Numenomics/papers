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
import numpy as np  # noqa: E402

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
    # Opt-in Tier-3 HANRA-v2 (Hessian-Aligned Newton-Damped Reversible Anchor) & FG-KM
    anchor_mode: str = "isotropic"  # "isotropic" (default) or "hessian_aligned" (HANRA-v2)
    hanra_c_h: float = 0.25         # Hessian-aligned precision scaling c_H for HANRA-v2
    use_fg_km: bool = False         # True: 4th-order Force-Gradient KM; False: 2nd-order Strang KM
    # IEEE-754 Rust hardening flags (backported from numenomics-gpu/src/spatial_jit_km.rs)
    strict_tier1_reverse_check: bool = False  # If True, verify w_1 in F_1 in IEEE-754 fp64
    strict_tier2_reverse_check: bool = True   # Verify w_2 in F_2 (not just w_2 not in F_1)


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
            jnp.asarray(p.hanra_c_h, dtype=jnp.float64),
        ),
        (
            int(p.n_fast),
            int(p.n_stiff),
            int(p.krylov_m),
            int(p.n_mid),
            str(p.anchor_mode),
            bool(p.use_fg_km),
            bool(p.strict_tier1_reverse_check),
            bool(p.strict_tier2_reverse_check),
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
        anchor_mode=aux[4],
        hanra_c_h=leaves[14],
        use_fg_km=aux[5],
        strict_tier1_reverse_check=aux[6],
        strict_tier2_reverse_check=aux[7],
    ),
)


def round_f64_to_bf16_single_rounded(x: np.ndarray | float) -> np.ndarray:
    """Bit-level IEEE-754 f64 -> bf16 round-to-nearest-even without f32 double rounding.

    Backported from ``numenomics-gpu/src/device.rs::f64_to_bf16_bits``.
    Avoids double rounding on midpoints like ``1 + 2^-8 - 2^-25`` where an
    intermediate ``f64 -> f32 -> bf16`` cast rounds up to ``1 + 2^-7`` instead
    of down to ``1.0``. Returns the exact ``float64`` representation of the
    single-rounded ``bfloat16`` value.
    """
    arr = np.asarray(x, dtype=np.float64)
    scalar = arr.ndim == 0
    flat = arr.reshape(-1)
    bits = flat.view(np.uint64)
    out_u16 = np.empty(flat.shape, dtype=np.uint16)

    for idx, b in enumerate(bits):
        b_int = int(b)
        sign = ((b_int >> 63) & 1) << 15
        exp64 = (b_int >> 52) & 0x7FF
        frac64 = b_int & 0x000F_FFFF_FFFF_FFFF
        if exp64 == 0x7FF:
            out_u16[idx] = sign | (0x7FC0 if frac64 != 0 else 0x7F80)
        elif exp64 == 0:
            out_u16[idx] = sign
        else:
            unbiased = exp64 - 1023
            if unbiased > 127:
                out_u16[idx] = sign | 0x7F80
            elif unbiased >= -126:
                bf16_exp = unbiased + 127
                top7 = frac64 >> 45
                rem = frac64 & ((1 << 45) - 1)
                half = 1 << 44
                round_up = 1 if (rem > half or (rem == half and (top7 & 1) == 1)) else 0
                out_u16[idx] = sign | (((bf16_exp << 7) | top7) + round_up)
            elif unbiased < -134:
                out_u16[idx] = sign
            else:
                sig = (1 << 52) | frac64
                shift = -81 - unbiased
                mant = sig >> shift
                half = 1 << (shift - 1)
                rem = sig & ((1 << shift) - 1)
                round_up = 1 if (rem > half or (rem == half and (mant & 1) == 1)) else 0
                out_u16[idx] = sign | (mant + round_up)

    f32_bits = out_u16.astype(np.uint32) << np.uint32(16)
    res = f32_bits.view(np.float32).astype(np.float64).reshape(arr.shape)
    return float(res) if scalar else res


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


def fast_bf16_integrate_with_g0(
    q: jax.Array,
    p: jax.Array,
    g0: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_fast: float,
    n_fast: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Exact fp64-state / bf16-force velocity-Verlet reusing g0 = grad_u_bf16(q).

    Returns ``(q_end, p_end, g_end)`` using only ``n_fast`` bf16 gradient calls
    instead of ``n_fast + 1``, with zero mathematical approximation.
    """
    inv_m = inv_sqrt_m**2
    p = p - 0.5 * h_fast * g0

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
    return q, p, g_end


def fast_bf16_integrate(
    q: jax.Array,
    p: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_fast: float,
    n_fast: int,
) -> tuple[jax.Array, jax.Array]:
    """Exact fp64-state / bf16-force velocity-Verlet integrator (n_fast + 1 grad evals)."""
    g0 = grad_u_bf16(q)
    q_end, p_end, _ = fast_bf16_integrate_with_g0(
        q, p, g0, grad_u_bf16, inv_sqrt_m, h_fast, n_fast
    )
    return q_end, p_end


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


def position_curvature_proxy_from_grad(
    q: jax.Array,
    g: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    eps: float = 1e-12,
) -> jax.Array:
    """Position-only 1-HVP Rayleigh-Quotient curvature proxy reusing ``g = grad_u_bf16(q)``.

    Includes the position-only near-mode/saddle ``e_0`` fallback (backported from
    ``numenomics-gpu/src/spatial_jit_km.rs``): when ``||s * g_bf16(q)||_2^2 <= 1e-24``,
    probing along ``e_0`` measures curvature instead of collapsing to zero.
    """
    g_white = inv_sqrt_m * g
    g_norm_sq = jnp.sum(g_white**2)
    inv_denom = jax.lax.rsqrt(g_norm_sq + eps)
    u_grad = g_white * inv_denom
    e0 = jnp.zeros_like(q).at[0].set(1.0)
    u = jnp.where(g_norm_sq <= 1e-24, e0, u_grad)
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
    Depends strictly on ``q`` (never ``p``), so Fast-Set Closure holds identically.
    """
    g = grad_u_bf16(q)
    return position_curvature_proxy_from_grad(q, g, grad_u_bf16, inv_sqrt_m, eps=eps)


def position_stiffness_proxy_from_grad(
    q: jax.Array,
    g: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    use_curvature_proxy: jax.Array | bool = True,
) -> jax.Array:
    """Dispatch position-only flip-invariant stiffness proxy reusing ``g = grad_u_bf16(q)``."""
    def _grad_norm(_):
        norm = jnp.linalg.norm(inv_sqrt_m * g)
        return jnp.where(jnp.isfinite(norm), norm, jnp.inf)

    return jax.lax.cond(
        jnp.asarray(use_curvature_proxy, dtype=jnp.bool_),
        lambda _: position_curvature_proxy_from_grad(q, g, grad_u_bf16, inv_sqrt_m),
        _grad_norm,
        operand=None,
    )


def position_stiffness_proxy(
    q: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    use_curvature_proxy: jax.Array | bool = True,
) -> jax.Array:
    """Dispatch position-only flip-invariant stiffness proxy sigma(q)."""
    g = grad_u_bf16(q)
    return position_stiffness_proxy_from_grad(
        q, g, grad_u_bf16, inv_sqrt_m, use_curvature_proxy=use_curvature_proxy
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
    restart_on_breakdown: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build rank-m positive-curvature operator A_m^+(a) = W_m^T diag(w^2 1[w>1e-3]) W_m.

    Uses ``m = min(krylov_m, d)`` whitened Hessian-vector products (HVPs) with
    full Classical Gram-Schmidt (CGS) reorthogonalization, O(m^2 d + m^3) basis
    assembly, and O(md) per modal application. Pure deterministic function of
    ``anchor``; handles lucky breakdowns and non-finite tails cleanly.
    When ``restart_on_breakdown=True``, lucky breakdown (``beta_j <= 1e-10``)
    deterministically restarts from ``e_{(j+1) % d}`` orthogonalized against prior
    basis rows so degenerate stiff eigenspaces are captured without randomness.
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
        breakdown = (beta_j <= 1e-10) | (~jnp.isfinite(beta_j))

        if restart_on_breakdown:
            e_r = jnp.zeros((d,), dtype=jnp.float64).at[(j + 1) % d].set(1.0)
            e_r = e_r - (Q_c @ e_r) @ Q_c
            er_n = jnp.linalg.norm(e_r)
            v_restart = jnp.where(er_n > 1e-12, e_r / jnp.maximum(er_n, 1e-12), 0.0)
            next_active = active & ((~breakdown) | (er_n > 1e-12))
            v_next = jnp.where(
                active,
                jnp.where(breakdown, v_restart, w / jnp.maximum(beta_j, 1e-12)),
                0.0,
            )
            safe_beta_j = jnp.where(active & (~breakdown), beta_j, 0.0)
        else:
            next_active = active & (~breakdown)
            v_next = jnp.where(next_active, w / jnp.maximum(beta_j, 1e-12), 0.0)
            safe_beta_j = jnp.where(next_active, beta_j, 0.0)

        alphas_c = alphas_c.at[j].set(jnp.where(jnp.isfinite(alpha_j), alpha_j, 0.0))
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


def krylov_magnus_fg_integrate(
    q: jax.Array,
    p: jax.Array,
    anchor: jax.Array,
    W_m: jax.Array,
    omegas: jax.Array,
    g_hat: jax.Array,
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    h_stiff: float,
    n_stiff: int,
) -> tuple[jax.Array, jax.Array]:
    """4th-order symplectic, F-reversible Force-Gradient Shifted Krylov-Magnus (Chin/Omelyan).

    Each step applies the palindromic 2-stage composition:
      Kick(h/6) -> ExpOsc(h/2) -> ForceGradKick(2h/3, h^3/36) -> ExpOsc(h/2) -> Kick(h/6)
    using one residual HVP per step. Preserves Lebesgue measure and F-reversibility
    identically at fixed anchor ``a``.
    """
    s = inv_sqrt_m
    qt = (q - anchor) / s
    pt = s * p

    pos = omegas > 1e-3
    w2 = jnp.where(pos, omegas**2, 0.0)
    safe_w = jnp.where(pos, omegas, 1.0)
    shifts = jnp.where(pos, g_hat / (safe_w**2), 0.0)

    hh = 0.5 * h_stiff
    cos_wh = jnp.where(pos, jnp.cos(safe_w * hh), 1.0)
    sinc_wh = jnp.where(pos, jnp.sin(safe_w * hh) / safe_w, hh)
    w_sin_wh = jnp.where(pos, safe_w * jnp.sin(safe_w * hh), 0.0)

    def residual_force(qt_cur: jax.Array) -> jax.Array:
        q_cur = anchor + s * qt_cur
        g_white = s * grad_u_fp64(q_cur)
        cq = W_m @ qt_cur
        return -g_white + (w2 * cq + g_hat) @ W_m

    def force_grad_kick(qt_cur: jax.Array) -> jax.Array:
        f0 = residual_force(qt_cur)
        f_r, jf_r = jax.jvp(residual_force, (qt_cur,), (f0,))
        return (2.0 / 3.0) * h_stiff * f_r + (h_stiff**3 / 36.0) * jf_r

    def exact_shifted_osc_half(
        qt_cur: jax.Array, pt_cur: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        cq = W_m @ qt_cur
        cp = W_m @ pt_cur
        qt_perp = qt_cur - cq @ W_m
        pt_perp = pt_cur - cp @ W_m
        cq_s = cq + shifts
        cq_new = -shifts + cos_wh * cq_s + sinc_wh * cp
        cp_new = -w_sin_wh * cq_s + cos_wh * cp
        qt_perp_new = qt_perp + hh * pt_perp
        return (cq_new @ W_m) + qt_perp_new, (cp_new @ W_m) + pt_perp

    def _step(_, state):
        qt_c, pt_c = state
        pt_c = pt_c + (h_stiff / 6.0) * residual_force(qt_c)
        qt_c, pt_c = exact_shifted_osc_half(qt_c, pt_c)
        pt_c = pt_c + force_grad_kick(qt_c)
        qt_c, pt_c = exact_shifted_osc_half(qt_c, pt_c)
        pt_c = pt_c + (h_stiff / 6.0) * residual_force(qt_c)
        return qt_c, pt_c

    qt, pt = jax.lax.fori_loop(0, n_stiff, _step, (qt, pt))
    return anchor + s * qt, pt / s


# =============================================================================
# 4. Midpoint-Targeted Anchor Densities (Isotropic & Opt-In HANRA-v2)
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


def hanra_v2_params(
    q: jax.Array,
    p: jax.Array,
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    krylov_k: int,
    anchor_c: float,
    anchor_r: float,
    anchor_sigma: float,
    c_H: float = 0.25,
    newton_eta: float = 1.0,
    newton_lam: float = 10.0,
    newton_rmax: float = 5.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """HANRA-v2 (Hessian-Aligned Newton-Damped Reversible Anchor) parameters.

    Deterministic function of ``(q, p)`` using CGS-Lanczos with deterministic
    orthogonal restart at ``q``, Newton centering along stiff modes, and
    quadratic velocity damping ``1 / (1 + (anchor_c * omega)^2)`` along stiff
    modes to eliminate off-manifold cross-derivative explosions on multiplicative
    rotated funnels while keeping exact closed-form Gaussian log-density.
    """
    s = inv_sqrt_m
    W_k, omegas, g_hat = build_lanczos_positive_operator(
        q, grad_u_fp64, s, krylov_k, restart_on_breakdown=True
    )
    pos = omegas > 1e-3
    w2 = jnp.where(pos, omegas**2, 0.0)
    safe_w2 = jnp.where(pos, omegas**2, 1.0)

    raw_step = jnp.where(pos, (w2 / (w2 + newton_lam)) * (g_hat / safe_w2), 0.0)
    damped_step = newton_rmax * jnp.tanh(raw_step / newton_rmax)
    newton_shift_white = newton_eta * (damped_step @ W_k)

    p_white = s * p
    scale = 1.0 / jnp.sqrt(1.0 + jnp.sum(p_white**2) / (anchor_r**2))
    cp = W_k @ p_white
    p_perp = p_white - cp @ W_k
    v_damp = jnp.where(pos, 1.0 / (1.0 + (anchor_c * omegas) ** 2), 1.0)
    vel_white = (anchor_c * scale) * (p_perp + (v_damp * cp) @ W_k)

    mu_a = q + s * (-newton_shift_white + vel_white)
    log_det = jnp.sum(jnp.log1p(c_H * (anchor_sigma**2) * w2))
    return mu_a, W_k, w2, log_det


def hanra_v2_sample(
    key: jax.Array,
    mu_a: jax.Array,
    W_k: jax.Array,
    w2: jax.Array,
    inv_sqrt_m: jax.Array,
    anchor_sigma: float,
    c_H: float = 0.25,
) -> jax.Array:
    """Sample ``a ~ N(mu_a, S Lambda(q)^{-1} S)`` in O(kd) time."""
    eps = jax.random.normal(key, mu_a.shape, dtype=jnp.float64)
    c_eps = W_k @ eps
    eps_perp = eps - c_eps @ W_k
    std_par = 1.0 / jnp.sqrt(1.0 / (anchor_sigma**2) + c_H * w2)
    delta_white = anchor_sigma * eps_perp + (std_par * c_eps) @ W_k
    return mu_a + inv_sqrt_m * delta_white


def hanra_v2_log_density(
    a: jax.Array,
    mu_a: jax.Array,
    W_k: jax.Array,
    w2: jax.Array,
    log_det: jax.Array,
    inv_sqrt_m: jax.Array,
    anchor_sigma: float,
    c_H: float = 0.25,
) -> jax.Array:
    """Exact log r(a | q, p) up to universal constant -0.5 * d * log(2*pi*sigma_a^2)."""
    delta_w = (a - mu_a) / inv_sqrt_m
    proj = W_k @ delta_w
    quad = jnp.sum(delta_w**2) / (anchor_sigma**2) + c_H * jnp.sum(w2 * (proj**2))
    return 0.5 * log_det - 0.5 * quad


def _eval_fast_fused(
    q: jax.Array,
    p: jax.Array,
    h_init: jax.Array,
    g_start: jax.Array,
    sig_start: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused Tier-1 speculative bf16 path reusing ``(g_start, sig_start)``.

    Returns ``(q_f, p_f, u_end, h_end, g_end, sig_end, admitted_bool, did_eval_float)``.
    """
    def _run_fast(_):
        q_f, p_f, g_f = fast_bf16_integrate_with_g0(
            q, p, g_start, grad_u_bf16, plan.inv_sqrt_m, plan.h_fast, plan.n_fast
        )
        sig_end = position_stiffness_proxy_from_grad(
            q_f, g_f, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
        )
        u_end = -log_prob_fp64(q_f)
        h_end = u_end + 0.5 * jnp.sum((plan.inv_sqrt_m * p_f) ** 2)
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
        return q_f, p_f, u_end, h_end, g_f, sig_end, admitted, jnp.asarray(1.0)

    def _skip_fast(_):
        return q, p, h_init, h_init, g_start, sig_start, jnp.asarray(False), jnp.asarray(0.0)

    return jax.lax.cond(
        sig_start <= plan.tau_stiff, _run_fast, _skip_fast, operand=None
    )


def _eval_mid_fused(
    q: jax.Array,
    p: jax.Array,
    h_init: jax.Array,
    sig_start: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fused Tier-2 fp64 mid leapfrog path returning ``(q_m, p_m, u_m, h_m, g_m, sig_m, admitted, did_eval)``."""
    can_try = plan.use_mid_tier & (sig_start <= plan.tau_mid)

    def _run_mid(_):
        q_m, p_m = fp64_leapfrog_integrate(
            q, p, grad_u_fp64, plan.inv_sqrt_m, plan.h_mid, plan.n_mid
        )
        g_m = grad_u_bf16(q_m)
        sig_end = position_stiffness_proxy_from_grad(
            q_m, g_m, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
        )
        u_end = -log_prob_fp64(q_m)
        h_end = u_end + 0.5 * jnp.sum((plan.inv_sqrt_m * p_m) ** 2)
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
        return q_m, p_m, u_end, h_end, g_m, sig_end, admitted, jnp.asarray(1.0)

    def _skip_mid(_):
        return q, p, h_init, h_init, jnp.zeros_like(q), sig_start, jnp.asarray(False), jnp.asarray(0.0)

    return jax.lax.cond(can_try, _run_mid, _skip_mid, operand=None)


def spatial_jit_km_prerefresh_step_fused(
    q: jax.Array,
    p: jax.Array,
    u_cur: jax.Array,
    g_cur: jax.Array,
    sig_cur: jax.Array,
    seg_key: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    enforce_rev_guard: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
    """State-carrying exact pre-refresh 3-Tier Cascade KM-MP macro-segment.

    Carries ``(u_cur, g_cur, sig_cur) = (-log_prob_fp64(q), grad_u_bf16(q), sigma(q))``
    across segments and OU refreshes with zero approximation, cutting Tier-1 work
    per segment by 50% in fp64 log-density and JVP probes and 43% in bf16 grads.
    Supports both isotropic (default) and opt-in HANRA-v2 (``anchor_mode="hessian_aligned"``)
    Tier-3 anchors, plus optional 4th-order Force-Gradient Krylov-Magnus (``use_fg_km=True``).
    """
    k_anch, k_mh = jax.random.split(seg_key, 2)
    h_init = u_cur + 0.5 * jnp.sum((plan.inv_sqrt_m * p) ** 2)

    # 1. Tier-1 speculative fast path (bf16 force / fp64 state) + flip-symmetric guard A_1
    q_f, p_f, u_f, h_f, g_f, sig_f, fast_admitted, did_fast_eval = _eval_fast_fused(
        q, p, h_init, g_cur, sig_cur, log_prob_fp64, grad_u_bf16, plan
    )

    def _branch_fast(_):
        if plan.strict_tier1_reverse_check:
            _, _, _, _, _, _, rev_in_f1, did_rev_fast = _eval_fast_fused(
                q_f, -p_f, h_f, g_f, sig_f, log_prob_fp64, grad_u_bf16, plan
            )
            rev_ok = jnp.where(enforce_rev_guard, rev_in_f1, jnp.asarray(True))
            log_acc = jnp.where(rev_ok, jnp.minimum(0.0, h_init - h_f), -jnp.inf)
            b_bounce = ~rev_ok
        else:
            log_acc = jnp.minimum(0.0, h_init - h_f)
            b_bounce = jnp.asarray(False)
            did_rev_fast = jnp.asarray(0.0)
        return (
            q_f,
            p_f,
            u_f,
            g_f,
            sig_f,
            log_acc,
            jnp.asarray(0.0),  # used_mid
            jnp.asarray(0.0),  # used_stiff
            jnp.asarray(0.0),  # did_mid_eval
            b_bounce,          # boundary_bounce
            did_rev_fast,      # did_rev_fast_check
            jnp.asarray(0.0),  # did_rev_mid_check
        )

    def _branch_not_fast(_):
        # 2. Tier-2 mid path (fp64 leapfrog) + flip-symmetric guard A_2
        q_m, p_m, u_m, h_m, g_m, sig_m_end, mid_admitted, did_mid_eval = _eval_mid_fused(
            q, p, h_init, sig_cur, log_prob_fp64, grad_u_fp64, grad_u_bf16, plan
        )

        def _prop_mid(_):
            return (
                q_m,
                p_m,
                u_m,
                h_m,
                g_m,
                sig_m_end,
                jnp.asarray(0.0),  # log_r_ratio = 0 for Tier 2
                jnp.asarray(True),  # finite_ok (already checked in A_2)
                jnp.asarray(1.0),  # used_mid
                jnp.asarray(0.0),  # used_stiff
            )

        def _prop_stiff(_):
            # 3. Tier-3 stiff path: isotropic (default) or opt-in HANRA-v2 anchor + KM / FG-KM
            km_integrator = (
                krylov_magnus_fg_integrate if plan.use_fg_km else krylov_magnus_integrate
            )
            if plan.anchor_mode == "hessian_aligned":
                mu_f, W_f, w2_f, ld_f = hanra_v2_params(
                    q,
                    p,
                    grad_u_fp64,
                    plan.inv_sqrt_m,
                    plan.krylov_m,
                    plan.anchor_c,
                    plan.anchor_r,
                    plan.anchor_sigma,
                    c_H=plan.hanra_c_h,
                )
                a = hanra_v2_sample(
                    k_anch,
                    mu_f,
                    W_f,
                    w2_f,
                    plan.inv_sqrt_m,
                    plan.anchor_sigma,
                    c_H=plan.hanra_c_h,
                )
                W_m, omegas, g_hat = build_lanczos_positive_operator(
                    a, grad_u_fp64, plan.inv_sqrt_m, plan.krylov_m, restart_on_breakdown=True
                )
                q_s, p_s = km_integrator(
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
                mu_b, W_b, w2_b, ld_b = hanra_v2_params(
                    q_s,
                    -p_s,
                    grad_u_fp64,
                    plan.inv_sqrt_m,
                    plan.krylov_m,
                    plan.anchor_c,
                    plan.anchor_r,
                    plan.anchor_sigma,
                    c_H=plan.hanra_c_h,
                )
                log_r_ratio = hanra_v2_log_density(
                    a, mu_b, W_b, w2_b, ld_b, plan.inv_sqrt_m, plan.anchor_sigma, c_H=plan.hanra_c_h
                ) - hanra_v2_log_density(
                    a, mu_f, W_f, w2_f, ld_f, plan.inv_sqrt_m, plan.anchor_sigma, c_H=plan.hanra_c_h
                )
            else:
                mu_a = anchor_mean(q, p, plan)
                a = mu_a + (plan.anchor_sigma * plan.inv_sqrt_m) * jax.random.normal(
                    k_anch, q.shape, dtype=jnp.float64
                )
                W_m, omegas, g_hat = build_lanczos_positive_operator(
                    a, grad_u_fp64, plan.inv_sqrt_m, plan.krylov_m, restart_on_breakdown=False
                )
                q_s, p_s = km_integrator(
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
                log_r_ratio = anchor_log_density(a, q_s, -p_s, plan) - anchor_log_density(
                    a, q, p, plan
                )

            u_s = -log_prob_fp64(q_s)
            h_s = u_s + 0.5 * jnp.sum((plan.inv_sqrt_m * p_s) ** 2)
            g_s = grad_u_bf16(q_s)
            sig_s_end = position_stiffness_proxy_from_grad(
                q_s, g_s, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
            )
            finite_s = (
                jnp.all(jnp.isfinite(q_s))
                & jnp.all(jnp.isfinite(p_s))
                & jnp.isfinite(h_s)
                & jnp.isfinite(log_r_ratio)
            )
            return (
                q_s,
                p_s,
                u_s,
                h_s,
                g_s,
                sig_s_end,
                log_r_ratio,
                finite_s,
                jnp.asarray(0.0),  # used_mid
                jnp.asarray(1.0),  # used_stiff
            )

        (
            q_c,
            p_c,
            u_c,
            h_c,
            g_c,
            sig_c_end,
            log_r_ratio,
            finite_c,
            used_mid,
            used_stiff,
        ) = jax.lax.cond(mid_admitted, _prop_mid, _prop_stiff, operand=None)

        # 4. Shared reverse Tier-1 check w = (q_c, -p_c) not in F_1 (reusing g_c, sig_c_end).
        _, _, _, _, _, _, rev_in_f1, did_rev_fast = _eval_fast_fused(
            q_c, -p_c, h_c, g_c, sig_c_end, log_prob_fp64, grad_u_bf16, plan
        )

        # Tier 3 additionally checks w not in F_2 when use_mid_tier=True and w not in F_1.
        def _check_rev_mid(_):
            _, _, _, _, _, _, rev_in_f2_loc, did_rev_mid_loc = _eval_mid_fused(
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

        # Tier 3 checks w not in F_2; when strict_tier2_reverse_check=True, Tier 2
        # also explicitly verifies w_2 in F_2 (closing IEEE-754 boundary escalations to Tier 3).
        need_rev_mid = (~rev_in_f1) & plan.use_mid_tier & (
            jnp.asarray(True) if plan.strict_tier2_reverse_check else (~mid_admitted)
        )
        rev_in_f2, did_rev_mid = jax.lax.cond(
            need_rev_mid,
            _check_rev_mid,
            lambda _: (jnp.asarray(False), jnp.asarray(0.0)),
            operand=None,
        )

        if plan.strict_tier2_reverse_check:
            rev_ok = jnp.where(
                mid_admitted,
                (~rev_in_f1) & rev_in_f2,
                (~rev_in_f1) & (~rev_in_f2),
            )
        else:
            rev_ok = (~rev_in_f1) & (~rev_in_f2)
        rev_ok = jnp.where(enforce_rev_guard, rev_ok, jnp.asarray(True))

        raw_log_acc = (h_init - h_c) + log_r_ratio
        log_acc = jnp.where(rev_ok & finite_c, jnp.minimum(0.0, raw_log_acc), -jnp.inf)
        return (
            q_c,
            p_c,
            u_c,
            g_c,
            sig_c_end,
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
        u_prop,
        g_prop,
        sig_prop,
        log_acc,
        used_mid,
        used_stiff,
        did_mid_eval,
        boundary_bounce,
        did_rev_fast_check,
        did_rev_mid_check,
    ) = jax.lax.cond(fast_admitted, _branch_fast, _branch_not_fast, operand=None)

    # 6. Exact involutive MH + persistent flip (on reject, p -> -p and cached q-state stays)
    accept = jnp.log(jax.random.uniform(k_mh, (), dtype=jnp.float64)) < log_acc
    q_next = jnp.where(accept, q_prop, q)
    p_next = jnp.where(accept, p_prop, -p)
    u_next = jnp.where(accept, u_prop, u_cur)
    g_next = jnp.where(accept, g_prop, g_cur)
    sig_next = jnp.where(accept, sig_prop, sig_cur)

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
    return q_next, p_next, u_next, g_next, sig_next, stats


def spatial_jit_km_prerefresh_step(
    q: jax.Array,
    p: jax.Array,
    seg_key: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    enforce_rev_guard: jax.Array | bool = True,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """One exact pre-refresh 3-Tier Cascade KM-MP macro-segment."""
    u_cur = -log_prob_fp64(q)
    g_cur = grad_u_bf16(q)
    sig_cur = position_stiffness_proxy_from_grad(
        q, g_cur, grad_u_bf16, plan.inv_sqrt_m, use_curvature_proxy=plan.use_curvature_proxy
    )
    q_next, p_next, _, _, _, stats = spatial_jit_km_prerefresh_step_fused(
        q,
        p,
        u_cur,
        g_cur,
        sig_cur,
        seg_key,
        log_prob_fp64,
        grad_u_fp64,
        grad_u_bf16,
        plan,
        enforce_rev_guard=enforce_rev_guard,
    )
    return q_next, p_next, stats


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

    Composes one skew-reversible pre-refresh 3-tier macro-segment with exact
    Ornstein-Uhlenbeck partial momentum refreshment.
    """
    k_seg, k_ou = jax.random.split(step_key, 2)
    q_next, p_next, stats = spatial_jit_km_prerefresh_step(
        q,
        p,
        k_seg,
        log_prob_fp64,
        grad_u_fp64,
        grad_u_bf16,
        plan,
        enforce_rev_guard=enforce_rev_guard,
    )
    xi = jax.random.normal(k_ou, p.shape, dtype=jnp.float64)
    p_refreshed = (
        plan.ou_rho * p_next
        + jnp.sqrt(jnp.maximum(0.0, 1.0 - plan.ou_rho**2)) * (xi / plan.inv_sqrt_m)
    )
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
    anchor_mode: str = "isotropic",
    hanra_c_h: float = 0.25,
    use_fg_km: bool = False,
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
        anchor_mode=str(anchor_mode),
        hanra_c_h=float(hanra_c_h),
        use_fg_km=bool(use_fg_km),
    )

    if (
        anchor_sigma_override is None
        and anchor_mode == "isotropic"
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
    use_vmap: bool = False,
) -> tuple[jax.Array, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier-2 exact sampling.

    Returns ``(draws, summary_stats)`` where ``draws`` has shape ``(n_steps, C, d)``.
    By default (``use_vmap=False``), runs a per-chain ``jax.lax.scan`` so XLA
    preserves true CPU runtime branching across ``jax.lax.cond`` tiers (2.5x-2.7x
    faster on CPU than ``jax.vmap`` over ``jax.lax.cond``, which lowers branches
    to predicated ``select`` evaluating all tiers in lockstep).
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    chunk_t = (40 if (n_steps % 40 == 0) else n_steps) if use_vmap else n_steps
    chunk_c = (4 if (n_chains % 4 == 0) else n_chains) if use_vmap else n_chains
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
        bool(use_vmap),
        str(plan.anchor_mode),
        bool(plan.use_fg_km),
    )

    if cache_key not in _EXEC_JIT_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

        if use_vmap:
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
        else:
            @jax.jit
            def _run_chunk(q0_b, p0_b, chain_keys, plan_arg, rev_guard_flag):
                def _run_one_chain(inp):
                    q_init, p_init, c_key = inp
                    u_init = -log_prob_fp64(q_init)
                    g_init = grad_u_bf16(q_init)
                    sig_init = position_stiffness_proxy_from_grad(
                        q_init,
                        g_init,
                        grad_u_bf16,
                        plan_arg.inv_sqrt_m,
                        use_curvature_proxy=plan_arg.use_curvature_proxy,
                    )
                    step_keys = jax.random.split(c_key, chunk_t)

                    def _scan_body(carry, sk):
                        q_c, p_c, u_c, g_c, sig_c = carry
                        k_seg, k_ou = jax.random.split(sk, 2)
                        q_n, p_n, u_n, g_n, sig_n, st = spatial_jit_km_prerefresh_step_fused(
                            q_c,
                            p_c,
                            u_c,
                            g_c,
                            sig_c,
                            k_seg,
                            log_prob_fp64,
                            grad_u_fp64,
                            grad_u_bf16,
                            plan_arg,
                            enforce_rev_guard=rev_guard_flag,
                        )
                        xi = jax.random.normal(k_ou, p_n.shape, dtype=jnp.float64)
                        p_ref = (
                            plan_arg.ou_rho * p_n
                            + jnp.sqrt(jnp.maximum(0.0, 1.0 - plan_arg.ou_rho**2))
                            * (xi / plan_arg.inv_sqrt_m)
                        )
                        return (q_n, p_ref, u_n, g_n, sig_n), (q_n, st)

                    _, (draws_c, stats_c) = jax.lax.scan(
                        _scan_body, (q_init, p_init, u_init, g_init, sig_init), step_keys
                    )
                    return draws_c, stats_c

                # Single-JIT jax.lax.map over chains: eliminates Python dispatch while
                # preserving true CPU runtime branching across jax.lax.cond tiers.
                draws_b, stats_b = jax.lax.map(_run_one_chain, (q0_b, p0_b, chain_keys))
                draws_tc = jnp.swapaxes(draws_b, 0, 1)
                stats_tc = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), stats_b)
                return draws_tc, stats_tc

        _EXEC_JIT_CACHE[cache_key] = _run_chunk

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / plan.inv_sqrt_m[None, :]
    n_t_chunks = n_steps // chunk_t
    rev_flag = jnp.asarray(enforce_rev_guard)
    runner = _EXEC_JIT_CACHE[cache_key]

    if use_vmap:
        n_c_chunks = n_chains // chunk_c
        c_keys = jax.random.split(k_run, n_c_chunks)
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
    else:
        c_keys = jax.random.split(k_run, n_chains)
        draws, stats_seq = runner(q0, p0, c_keys, plan, rev_flag)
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
    is_fused = not bool(use_vmap)
    lanczos_mult = 3.0 if plan.anchor_mode == "hessian_aligned" else 1.0
    fg_extra = float(plan.n_stiff) if plan.use_fg_km else 0.0
    end_probe = 1.0 if is_curv else 0.0

    fp64_force_evals_per_step = (
        (did_mid_eval + rev_mid_frac) * (plan.n_mid + 1)
        + stiff_frac * (plan.n_stiff + 2)
    )
    krylov_hvps_per_step = stiff_frac * (lanczos_mult * m_eff + fg_extra)

    if is_fused:
        # Fused state-carrying executor carries (u, g_bf16, sigma) across steps
        # (matching execute_dynamic_jit_km): zero per-step start probe/density and
        # n_fast new bf16 force evaluations per Tier-1 evaluation.
        probe_evals_per_step = (
            did_fast_eval
            + did_mid_eval
            + stiff_frac
            + rev_fast_frac
            + rev_mid_frac
        )
        bf16_force_evals_per_step = (did_fast_eval + rev_fast_frac) * plan.n_fast
        endpoint_densities_per_step = (
            did_fast_eval
            + did_mid_eval
            + stiff_frac
            + rev_fast_frac
            + rev_mid_frac
        )
        bf16_grads_per_step = (
            did_fast_eval * (plan.n_fast + end_probe)
            + did_mid_eval * 1.0
            + stiff_frac * 1.0
            + rev_fast_frac * (plan.n_fast + end_probe)
            + rev_mid_frac * 1.0
        )
    else:
        # Legacy unfused vmap executor evaluates start density/probe and n_fast + 1
        # bf16 force evaluations per Tier-1 step.
        probe_evals_per_step = (
            1.0
            + did_fast_eval
            + did_mid_eval
            + stiff_frac
            + rev_fast_frac
            + rev_mid_frac
        )
        bf16_force_evals_per_step = (did_fast_eval + rev_fast_frac) * (plan.n_fast + 1)
        endpoint_densities_per_step = (
            1.0
            + did_fast_eval
            + did_mid_eval
            + stiff_frac
            + rev_fast_frac
            + rev_mid_frac
        )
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


# =============================================================================
# 6. KM-ChEES-MultiSeg: Exact Halton-Jittered Multi-Segment Composition
# =============================================================================


def halton_sequence_np(n: int, start_idx: int = 1, base: int = 2) -> np.ndarray:
    """Generate ``n`` base-``base`` Van der Corput / Halton points in (0, 1)."""
    out = np.empty(n, dtype=np.float64)
    for k in range(n):
        idx = start_idx + k
        f = 1.0
        r = 0.0
        while idx > 0:
            f /= base
            r += f * (idx % base)
            idx //= base
        out[k] = r
    return out


@dataclass(frozen=True)
class DynamicTrajectoryPlan:
    """Immutable Phase-1 plan for KM-ChEES-MultiSeg.

    Each Phase-2 transition composes ``K_t in {k_min, ..., k_max}`` exact
    pre-refresh 3-tier KM-MP macro-segments (with ``K_t`` drawn independently
    of ``(q, p)`` via Cranley-Patterson randomized base-2 Halton jittering or
    i.i.d. uniform jittering), followed by exact OU momentum refreshment with
    persistence ``ou_rho_outer``.
    """

    base_plan: FrozenJITKMPlan
    k_max: int
    k_min: int = 1
    u_min: float = 0.25
    jitter_mode: str = "halton"
    ou_rho_outer: float = 0.0


_DYN_EXEC_CACHE: dict[tuple, Callable] = {}
_WARMUP_S1_CACHE: dict[tuple, Callable] = {}
_WARMUP_S2_CACHE: dict[tuple, Callable] = {}
_CURV_EVAL_CACHE: dict[tuple, Callable] = {}


def execute_dynamic_jit_km(
    q0: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    dyn_plan: DynamicTrajectoryPlan,
    exec_key: jax.Array,
    n_steps: int = 480,
    use_vmap: bool = False,
) -> tuple[jax.Array, dict[str, float]]:
    """Phase-2 strictly frozen exact sampling with multi-segment composition.

    Returns ``(draws, summary_stats)`` where ``draws`` has shape ``(n_steps, C, d)``.
    Defaults to true-branching per-chain ``jax.lax.scan`` (``use_vmap=False``).
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    plan = dyn_plan.base_plan
    m_eff = min(int(plan.krylov_m), int(d))

    cache_key = (
        id(log_prob_fp64),
        id(log_prob_bf16),
        n_chains,
        d,
        int(plan.n_fast),
        int(plan.n_mid),
        int(plan.n_stiff),
        m_eff,
        int(n_steps),
        bool(use_vmap),
        str(plan.anchor_mode),
        bool(plan.use_fg_km),
    )

    if cache_key not in _DYN_EXEC_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)
        lanczos_mult = 3.0 if plan.anchor_mode == "hessian_aligned" else 1.0
        fg_extra = float(plan.n_stiff) if plan.use_fg_km else 0.0

        def _one_chain_outer_step_fused(qi, pi, ui, gi, sigi, ki, k_seg, plan_arg, rho_outer):
            k_traj, k_ou = jax.random.split(ki, 2)
            nf = float(plan_arg.n_fast)
            nm = float(plan_arg.n_mid)
            ns = float(plan_arg.n_stiff)
            mf = float(m_eff)
            end_probe = jnp.where(plan_arg.use_curvature_proxy, 1.0, 0.0)

            def _seg_body(seg_idx, sc):
                qc, pc, uc, gc, sigc, acc_s, ap_s, uf_s, um_s, us_s, bb_s, nf_s, eq_s, fp_s = sc
                skey = jax.random.fold_in(k_traj, seg_idx)
                qn, pn, un, gn, sign, st = spatial_jit_km_prerefresh_step_fused(
                    qc,
                    pc,
                    uc,
                    gc,
                    sigc,
                    skey,
                    log_prob_fp64,
                    grad_u_fp64,
                    grad_u_bf16,
                    plan_arg,
                    enforce_rev_guard=True,
                )
                did_f = st["did_fast_eval"]
                did_m = st["did_mid_eval"]
                used_s = st["used_stiff"]
                rev_f = st["did_rev_fast_check"]
                rev_m = st["did_rev_mid_check"]
                bf16_g = (
                    did_f * (nf + end_probe)
                    + did_m * 1.0
                    + used_s * 1.0
                    + rev_f * (nf + end_probe)
                    + rev_m * 1.0
                )
                fp64_g = (did_m + rev_m) * (nm + 1.0) + used_s * (
                    ns + 2.0 + lanczos_mult * mf + fg_extra
                )
                equiv_g = 0.25 * bf16_g + fp64_g
                return (
                    qn,
                    pn,
                    un,
                    gn,
                    sign,
                    acc_s + st["accepted"],
                    ap_s + st["accept_prob"],
                    uf_s + st["used_fast"],
                    um_s + st["used_mid"],
                    us_s + used_s,
                    bb_s + st["boundary_bounce"],
                    nf_s + st["nonfinite_reject"],
                    eq_s + equiv_g,
                    fp_s + fp64_g,
                )

            init_sc = (
                qi,
                pi,
                ui,
                gi,
                sigi,
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
                jnp.float64(0.0),
            )
            (
                q_end,
                p_end,
                u_end,
                g_end,
                sig_end,
                acc_s,
                ap_s,
                uf_s,
                um_s,
                us_s,
                bb_s,
                nf_s,
                eq_s,
                fp_s,
            ) = jax.lax.fori_loop(0, k_seg, _seg_body, init_sc)

            xi = jax.random.normal(k_ou, pi.shape, dtype=jnp.float64)
            p_ref = (
                rho_outer * p_end
                + jnp.sqrt(jnp.maximum(0.0, 1.0 - rho_outer**2)) * (xi / plan_arg.inv_sqrt_m)
            )
            kf = k_seg.astype(jnp.float64)
            return q_end, p_ref, u_end, g_end, sig_end, {
                "accepted": acc_s / kf,
                "accept_prob": ap_s / kf,
                "used_fast": uf_s / kf,
                "used_mid": um_s / kf,
                "used_stiff": us_s / kf,
                "boundary_bounce": bb_s / kf,
                "nonfinite_reject": nf_s / kf,
                "equiv_grads": eq_s,
                "fp64_grads": fp_s,
                "k_seg": kf,
            }

        if use_vmap:
            @jax.jit
            def _run_multiseg(q_init, p_init, step_keys, k_seq, plan_arg, rho_outer):
                u_init = jax.vmap(lambda q: -log_prob_fp64(q))(q_init)
                g_init = jax.vmap(grad_u_bf16)(q_init)
                sig_init = jax.vmap(
                    lambda q, g: position_stiffness_proxy_from_grad(
                        q, g, grad_u_bf16, plan_arg.inv_sqrt_m, use_curvature_proxy=plan_arg.use_curvature_proxy
                    )
                )(q_init, g_init)

                def _outer(carry, inp):
                    q_c, p_c, u_c, g_c, sig_c = carry
                    sk, k_seg = inp
                    ck = jax.random.split(sk, n_chains)
                    q_n, p_n, u_n, g_n, sig_n, st_n = jax.vmap(
                        lambda qi, pi, ui, gi, sigi, ki: _one_chain_outer_step_fused(
                            qi, pi, ui, gi, sigi, ki, k_seg, plan_arg, rho_outer
                        )
                    )(q_c, p_c, u_c, g_c, sig_c, ck)
                    return (q_n, p_n, u_n, g_n, sig_n), (q_n, st_n)

                _, (draws_seq, stats_seq) = jax.lax.scan(
                    _outer, (q_init, p_init, u_init, g_init, sig_init), (step_keys, k_seq)
                )
                return draws_seq, stats_seq
        else:
            @jax.jit
            def _run_multiseg(q0_b, p0_b, chain_keys, k_seq, plan_arg, rho_outer):
                def _run_one_chain(inp):
                    q_init, p_init, c_key = inp
                    u_init = -log_prob_fp64(q_init)
                    g_init = grad_u_bf16(q_init)
                    sig_init = position_stiffness_proxy_from_grad(
                        q_init,
                        g_init,
                        grad_u_bf16,
                        plan_arg.inv_sqrt_m,
                        use_curvature_proxy=plan_arg.use_curvature_proxy,
                    )
                    step_keys = jax.random.split(c_key, k_seq.shape[0])

                    def _outer(carry, step_inp):
                        q_c, p_c, u_c, g_c, sig_c = carry
                        sk, k_seg = step_inp
                        q_n, p_n, u_n, g_n, sig_n, st_n = _one_chain_outer_step_fused(
                            q_c, p_c, u_c, g_c, sig_c, sk, k_seg, plan_arg, rho_outer
                        )
                        return (q_n, p_n, u_n, g_n, sig_n), (q_n, st_n)

                    _, (draws_c, stats_c) = jax.lax.scan(
                        _outer, (q_init, p_init, u_init, g_init, sig_init), (step_keys, k_seq)
                    )
                    return draws_c, stats_c

                # Single-JIT jax.lax.map over chains: eliminates Python dispatch while
                # preserving true CPU runtime branching across jax.lax.cond tiers.
                draws_b, stats_b = jax.lax.map(_run_one_chain, (q0_b, p0_b, chain_keys))
                draws_tc = jnp.swapaxes(draws_b, 0, 1)
                stats_tc = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), stats_b)
                return draws_tc, stats_tc

        _DYN_EXEC_CACHE[cache_key] = _run_multiseg

    k_p, k_jit, k_run = jax.random.split(exec_key, 3)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / plan.inv_sqrt_m[None, :]

    if dyn_plan.jitter_mode == "halton":
        shift = float(jax.random.uniform(k_jit, (), dtype=jnp.float64))
        raw_u = (halton_sequence_np(n_steps, start_idx=1, base=2) + shift) % 1.0
        u_seq = jnp.asarray(dyn_plan.u_min + (1.0 - dyn_plan.u_min) * raw_u, dtype=jnp.float64)
    else:
        u_seq = jax.random.uniform(
            k_jit, (n_steps,), minval=dyn_plan.u_min, maxval=1.0, dtype=jnp.float64
        )

    k_raw = jnp.ceil(u_seq * float(dyn_plan.k_max)).astype(jnp.int32)
    k_seq = jnp.clip(k_raw, int(dyn_plan.k_min), int(dyn_plan.k_max))
    runner = _DYN_EXEC_CACHE[cache_key]

    if use_vmap:
        step_keys = jax.random.split(k_run, n_steps)
        draws, stats_seq = runner(
            q0, p0, step_keys, k_seq, plan, jnp.float64(dyn_plan.ou_rho_outer)
        )
    else:
        c_keys = jax.random.split(k_run, n_chains)
        draws, stats_seq = runner(
            q0, p0, c_keys, k_seq, plan, jnp.float64(dyn_plan.ou_rho_outer)
        )
    draws.block_until_ready()

    return draws, {
        "accept_rate": float(jnp.mean(stats_seq["accepted"])),
        "mean_accept_prob": float(jnp.mean(stats_seq["accept_prob"])),
        "fast_path_frac": float(jnp.mean(stats_seq["used_fast"])),
        "mid_path_frac": float(jnp.mean(stats_seq["used_mid"])),
        "stiff_path_frac": float(jnp.mean(stats_seq["used_stiff"])),
        "boundary_bounce_rate": float(jnp.mean(stats_seq["boundary_bounce"])),
        "nonfinite_reject_rate": float(jnp.mean(stats_seq["nonfinite_reject"])),
        "fp64_equiv_grads_per_step": float(jnp.mean(stats_seq["equiv_grads"])),
        "fp64_grads_per_step": float(jnp.mean(stats_seq["fp64_grads"])),
        "mean_k_seg": float(jnp.mean(stats_seq["k_seg"])),
    }


def warmup_chees_jit_km(
    q_init: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    plan_key: jax.Array,
    *,
    n_stage1: int = 100,
    n_stage2: int = 120,
    target_seg_acc: float = 0.90,
    n_fast_seg: int = 4,
    n_mid_seg: int = 3,
    n_stiff_seg: int = 4,
    krylov_m: int = 6,
    k_cap: int = 8,
    u_min: float = 0.25,
    jitter_mode: str = "halton",
    ou_rho_outer: float = 0.0,
    is_extreme_stiff: bool = False,
) -> tuple[DynamicTrajectoryPlan, jax.Array, dict[str, float]]:
    """Two-stage Phase-1 warmup for KM-ChEES-MultiSeg.

    Stage 1 burns in and freezes the diagonal preconditioner ``inv_sqrt_m`` and
    initial curvature thresholds. Stage 2 jointly adapts ``h_fast`` via dual
    averaging (targeting ``target_seg_acc`` to suppress mid-trajectory momentum
    flips) and ``K_max in {1, ..., k_cap}`` via whitened ChEES (Hoffman et al.,
    2021) with ``inv_sqrt_m`` held fixed. All parameters are frozen before
    Phase-2 exact sampling begins.
    """
    q_init = jnp.asarray(q_init, dtype=jnp.float64)
    n_chains, dim = q_init.shape
    m_eff = min(int(krylov_m), int(dim))
    grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
    grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

    k_s1, k_s2, k_anch = jax.random.split(plan_key, 3)

    curv_ckey = (id(log_prob_bf16), dim)
    if curv_ckey not in _CURV_EVAL_CACHE:
        @jax.jit
        def _eval_curv_batch(pts, ism):
            return jax.vmap(lambda x: position_curvature_proxy(x, grad_u_bf16, ism))(pts)

        _CURV_EVAL_CACHE[curv_ckey] = _eval_curv_batch
    _eval_curv = _CURV_EVAL_CACHE[curv_ckey]

    if is_extreme_stiff:
        unit_var = jnp.ones((dim,), dtype=jnp.float64)
        base_s1 = FrozenJITKMPlan(
            inv_sqrt_m=unit_var,
            h_fast=0.25,
            n_fast=n_fast_seg,
            h_stiff=0.20,
            n_stiff=n_stiff_seg,
            krylov_m=m_eff,
            tau_stiff=50.0,
            dh_max=0.9,
            anchor_c=0.5 * 0.20 * n_stiff_seg,
            anchor_r=3.0 * float(np.sqrt(dim)),
            anchor_sigma=1.5,
            ou_rho=0.75,
            use_mid_tier=True,
            h_mid=0.1375,
            n_mid=n_mid_seg,
            tau_mid=200.0,
            dh_mid=0.9,
            use_curvature_proxy=True,
        )
        draws_s1, _ = execute_jit_km(
            q_init, log_prob_fp64, log_prob_bf16, base_s1, k_s1, n_steps=n_stage1
        )
        tail1 = np.asarray(draws_s1[n_stage1 // 2 :], dtype=np.float64).reshape(-1, dim)
        var_diag = jnp.asarray(np.clip(np.var(tail1, axis=0), 1e-3, 25.0), dtype=jnp.float64)
        inv_sqrt_m = jnp.sqrt(var_diag)
        q_mid = draws_s1[-1]
        h_init_s2 = 0.25
        tau1 = 50.0
        tau2 = 200.0
        h_stiff_ratio = 0.80
        anchor_sig_init = 1.5
    else:
        s1_ckey = (id(log_prob_fp64), n_chains, dim, int(n_stage1))
        if s1_ckey not in _WARMUP_S1_CACHE:
            @jax.jit
            def _stage1_pilot(q0_b, keys_b):
                def _one(q0_i, key):
                    ks = jax.random.split(key, n_stage1)
                    mu_da = jnp.log(10.0 * 0.10)
                    ones = jnp.ones((dim,), dtype=jnp.float64)

                    def _step(carry, k):
                        q, log_eps, leb, hbar, m = carry
                        eps = jnp.exp(log_eps)
                        km, ka = jax.random.split(k)
                        p0 = jax.random.normal(km, (dim,), dtype=jnp.float64)
                        h0 = hamiltonian_fp64(q, p0, log_prob_fp64, ones)
                        qp, pp = fp64_leapfrog_integrate(q, p0, grad_u_fp64, ones, eps, 4)
                        h1 = hamiltonian_fp64(qp, pp, log_prob_fp64, ones)
                        la = h0 - h1
                        finite = jnp.all(jnp.isfinite(qp)) & jnp.isfinite(la)
                        alpha = jnp.where(finite, jnp.exp(jnp.minimum(0.0, la)), 0.0)
                        acc = finite & (jnp.log(jax.random.uniform(ka, (), dtype=jnp.float64)) < la)
                        qn = jnp.where(acc, qp, q)
                        mn = m + 1.0
                        hbar_n = (1.0 - 1.0 / (mn + 10.0)) * hbar + (1.0 / (mn + 10.0)) * (
                            0.80 - alpha
                        )
                        le_n = jnp.clip(
                            mu_da - jnp.sqrt(mn) / 0.05 * hbar_n, jnp.log(5e-4), jnp.log(1.2)
                        )
                        w = mn ** (-0.75)
                        leb_n = w * le_n + (1.0 - w) * leb
                        return (qn, le_n, leb_n, hbar_n, mn), qn

                    fin, traj = jax.lax.scan(
                        _step,
                        (q0_i, jnp.log(0.10), jnp.log(0.10), jnp.float64(0.0), jnp.float64(0.0)),
                        ks,
                    )
                    return fin[0], jnp.exp(fin[2]), traj

                return jax.vmap(_one)(q0_b, keys_b)

            _WARMUP_S1_CACHE[s1_ckey] = _stage1_pilot

        q_mid, eps1, traj1 = _WARMUP_S1_CACHE[s1_ckey](q_init, jax.random.split(k_s1, n_chains))
        tail1 = np.asarray(traj1[:, n_stage1 // 2 :, :], dtype=np.float64).reshape(-1, dim)
        var_diag = jnp.asarray(np.clip(np.var(tail1, axis=0), 1e-3, 25.0), dtype=jnp.float64)
        inv_sqrt_m = jnp.sqrt(var_diag)

        pts = jnp.asarray(tail1[:200], dtype=jnp.float64)
        curvs = np.asarray(_eval_curv(pts, inv_sqrt_m), dtype=np.float64)
        fin_curvs = curvs[np.isfinite(curvs)]
        sigma_p90 = float(np.percentile(fin_curvs, 90)) if len(fin_curvs) else 15.0
        h_init_s2 = float(np.clip(np.median(np.asarray(eps1)), 0.02, 0.5))
        tau1 = max(sigma_p90, 2.0 / max(h_init_s2**2, 1e-6))
        tau2 = max(8.0 * tau1, 2.5 / max((0.55 * h_init_s2) ** 2, 1e-6))
        h_stiff_ratio = 0.60
        anchor_sig_init = max(0.60 * h_init_s2 * n_stiff_seg, 0.75)

    halton_s2 = jnp.asarray(
        u_min + (1.0 - u_min) * halton_sequence_np(n_stage2, start_idx=1, base=2),
        dtype=jnp.float64,
    )

    s2_ckey = (
        id(log_prob_fp64),
        id(log_prob_bf16),
        n_chains,
        dim,
        m_eff,
        int(n_stage2),
        int(n_fast_seg),
        int(n_mid_seg),
        int(n_stiff_seg),
        int(k_cap),
        bool(is_extreme_stiff),
    )
    if s2_ckey not in _WARMUP_S2_CACHE:
        @jax.jit
        def _stage2_chees(
            q0_b, ism, key_s2, h_start, tau1_v, tau2_v, anch_sig_v, u_seq_s2, tgt_acc_v, h_stiff_r
        ):
            q_mean_init = jnp.mean(q0_b / ism[None, :], axis=0)
            log_h0 = jnp.log(h_start)
            mu_da = jnp.log(10.0 * h_start)
            log_k0 = jnp.log(jnp.float64(3.0))
            k_upper = float(k_cap)

            def _s2_step(carry, inp):
                (
                    q_c,
                    log_h,
                    log_h_bar,
                    hbar,
                    log_k,
                    log_k_bar,
                    adam_m,
                    adam_v,
                    q_mean_w,
                    step_idx,
                ) = carry
                sk, u_val = inp
                h_cur = jnp.exp(log_h)
                h_mid_cur = 0.55 * h_cur
                h_stiff_cur = h_stiff_r * h_cur

                k_max_f = jnp.clip(jnp.exp(log_k), 1.0, k_upper)
                k_seg = jnp.clip(jnp.ceil(u_val * k_max_f).astype(jnp.int32), 1, int(k_cap))
                t_traj = k_seg.astype(jnp.float64) * h_cur * float(n_fast_seg)
                anch_c_cur = 0.5 * h_stiff_cur * float(n_stiff_seg)

                plan_cur = FrozenJITKMPlan(
                    inv_sqrt_m=ism,
                    h_fast=h_cur,
                    n_fast=n_fast_seg,
                    h_stiff=h_stiff_cur,
                    n_stiff=n_stiff_seg,
                    krylov_m=m_eff,
                    tau_stiff=tau1_v,
                    dh_max=0.9,
                    anchor_c=anch_c_cur,
                    anchor_r=3.0 * float(np.sqrt(dim)),
                    anchor_sigma=anch_sig_v,
                    ou_rho=0.0,
                    use_mid_tier=True,
                    h_mid=h_mid_cur,
                    n_mid=n_mid_seg,
                    tau_mid=tau2_v,
                    dh_mid=0.9,
                    use_curvature_proxy=True,
                )

                k_p, k_traj = jax.random.split(sk, 2)
                p_c = jax.random.normal(k_p, (n_chains, dim), dtype=jnp.float64) / ism[None, :]
                ck = jax.random.split(k_traj, n_chains)

                def _run_chain(qi, pi, ki):
                    def _seg_body(s_idx, sc):
                        qc, pc, ap_s = sc
                        qn, pn, st = spatial_jit_km_prerefresh_step(
                            qc,
                            pc,
                            jax.random.fold_in(ki, s_idx),
                            log_prob_fp64,
                            grad_u_fp64,
                            grad_u_bf16,
                            plan_cur,
                            enforce_rev_guard=True,
                        )
                        return qn, pn, ap_s + st["accept_prob"]

                    q_end, p_end, ap_s = jax.lax.fori_loop(
                        0, k_seg, _seg_body, (qi, pi, jnp.float64(0.0))
                    )
                    return q_end, p_end, ap_s / k_seg.astype(jnp.float64)

                q_end, p_end, mean_ap = jax.vmap(_run_chain)(q_c, p_c, ck)

                q_w_start = q_c / ism[None, :]
                q_w_end = q_end / ism[None, :]
                p_w_end = p_end * ism[None, :]
                q_mean_new = 0.90 * q_mean_w + 0.10 * jnp.mean(q_w_end, axis=0)

                d_start = jnp.sum((q_w_start - q_mean_new[None, :]) ** 2, axis=1)
                d_end = jnp.sum((q_w_end - q_mean_new[None, :]) ** 2, axis=1)
                delta_sq = d_end - d_start
                vel_proj = jnp.sum((q_w_end - q_mean_new[None, :]) * p_w_end, axis=1)
                raw_g = delta_sq * vel_proj * t_traj
                w_ap = jnp.maximum(mean_ap, 1e-3)
                g_chees = jnp.sum(w_ap * raw_g) / jnp.sum(w_ap)
                g_chees = jnp.where(jnp.isfinite(g_chees), g_chees, 0.0)
                g_scaled = jnp.tanh(g_chees / jnp.maximum(float(dim), 1.0))

                t_idx = step_idx + 1.0
                beta1, beta2, lr_k = 0.5, 0.9, 0.08
                m_new = beta1 * adam_m + (1.0 - beta1) * g_scaled
                v_new = beta2 * adam_v + (1.0 - beta2) * (g_scaled**2)
                m_hat = m_new / (1.0 - beta1**t_idx)
                v_hat = v_new / (1.0 - beta2**t_idx)
                log_k_new = jnp.clip(
                    log_k + lr_k * m_hat / (jnp.sqrt(v_hat) + 1e-6),
                    jnp.log(jnp.float64(1.0)),
                    jnp.log(jnp.float64(k_upper)),
                )
                w_k = jnp.where(
                    t_idx > (0.4 * n_stage2),
                    1.0 / jnp.maximum(t_idx - 0.4 * n_stage2, 1.0),
                    1.0,
                )
                log_k_bar_new = (1.0 - w_k) * log_k_bar + w_k * log_k_new

                alpha_mean = jnp.mean(mean_ap)
                hbar_new = (1.0 - 1.0 / (t_idx + 10.0)) * hbar + (1.0 / (t_idx + 10.0)) * (
                    tgt_acc_v - alpha_mean
                )
                log_h_da = jnp.clip(
                    mu_da - jnp.sqrt(t_idx) / 0.05 * hbar_new, jnp.log(5e-3), jnp.log(0.9)
                )
                w_h = t_idx ** (-0.75)
                log_h_bar_da = w_h * log_h_da + (1.0 - w_h) * log_h_bar
                if is_extreme_stiff:
                    log_h_new = log_h
                    log_h_bar_new = log_h_bar
                else:
                    log_h_new = log_h_da
                    log_h_bar_new = log_h_bar_da

                return (
                    q_end,
                    log_h_new,
                    log_h_bar_new,
                    hbar_new,
                    log_k_new,
                    log_k_bar_new,
                    m_new,
                    v_new,
                    q_mean_new,
                    t_idx,
                ), (q_end, alpha_mean, jnp.exp(log_k_new))

            init_carry = (
                q0_b,
                log_h0,
                log_h0,
                jnp.float64(0.0),
                log_k0,
                log_k0,
                jnp.float64(0.0),
                jnp.float64(0.0),
                q_mean_init,
                jnp.float64(0.0),
            )
            s2_keys = jax.random.split(key_s2, n_stage2)
            fin, (traj_s2, acc_hist, k_hist) = jax.lax.scan(
                _s2_step, init_carry, (s2_keys, u_seq_s2)
            )
            return fin[0], jnp.exp(fin[2]), jnp.exp(fin[5]), traj_s2, acc_hist, k_hist

        _WARMUP_S2_CACHE[s2_ckey] = _stage2_chees

    q_warm, h_final, k_final, traj_s2, acc_hist, _ = _WARMUP_S2_CACHE[s2_ckey](
        q_mid,
        inv_sqrt_m,
        k_s2,
        jnp.float64(h_init_s2),
        jnp.float64(tau1),
        jnp.float64(tau2),
        jnp.float64(anchor_sig_init),
        halton_s2,
        jnp.float64(target_seg_acc),
        jnp.float64(h_stiff_ratio),
    )

    inv_sqrt_m_final = inv_sqrt_m
    tail2 = np.asarray(traj_s2[n_stage2 // 2 :], dtype=np.float64).reshape(-1, dim)

    h_fast_val = float(h_final)
    h_mid_val = 0.55 * h_fast_val
    h_stiff_val = h_stiff_ratio * h_fast_val

    if not is_extreme_stiff:
        pts2 = jnp.asarray(tail2[:200], dtype=jnp.float64)
        curvs2 = np.asarray(_eval_curv(pts2, inv_sqrt_m_final), dtype=np.float64)
        fin_c2 = curvs2[np.isfinite(curvs2)]
        sig_p90_2 = float(np.percentile(fin_c2, 90)) if len(fin_c2) else 15.0
        tau1_final = max(sig_p90_2, 2.0 / max(h_fast_val**2, 1e-6))
        tau2_final = max(8.0 * tau1_final, 2.5 / max(h_mid_val**2, 1e-6))
    else:
        tau1_final = tau1
        tau2_final = tau2

    k_max_int = int(np.clip(np.rint(float(k_final)), 1, k_cap))
    anchor_sig_base = 1.5 if is_extreme_stiff else max(h_stiff_val * n_stiff_seg, 0.75)

    base_plan = FrozenJITKMPlan(
        inv_sqrt_m=inv_sqrt_m_final,
        h_fast=h_fast_val,
        n_fast=n_fast_seg,
        h_stiff=h_stiff_val,
        n_stiff=n_stiff_seg,
        krylov_m=m_eff,
        tau_stiff=tau1_final,
        dh_max=0.9,
        anchor_c=0.5 * h_stiff_val * n_stiff_seg,
        anchor_r=3.0 * float(np.sqrt(dim)),
        anchor_sigma=anchor_sig_base,
        ou_rho=ou_rho_outer,
        use_mid_tier=True,
        h_mid=h_mid_val,
        n_mid=n_mid_seg,
        tau_mid=tau2_final,
        dh_mid=0.9,
        use_curvature_proxy=True,
    )

    if not is_extreme_stiff and len(tail2) >= 16:
        idx_stiff = np.argsort(np.where(np.isfinite(curvs2), curvs2, -1.0))[-min(24, len(pts2)) :]
        pilot_stiff_q = pts2[idx_stiff]
        best_sig, _ = calibrate_anchor_sigma(
            pilot_stiff_q=pilot_stiff_q,
            base_plan=base_plan,
            log_prob_fp64=log_prob_fp64,
            log_prob_bf16=log_prob_bf16,
            plan_key=k_anch,
        )
        base_plan = FrozenJITKMPlan(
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
            anchor_sigma=best_sig,
            ou_rho=base_plan.ou_rho,
            use_mid_tier=base_plan.use_mid_tier,
            h_mid=base_plan.h_mid,
            n_mid=base_plan.n_mid,
            tau_mid=base_plan.tau_mid,
            dh_mid=base_plan.dh_mid,
            use_curvature_proxy=base_plan.use_curvature_proxy,
        )

    dyn_plan = DynamicTrajectoryPlan(
        base_plan=base_plan,
        k_max=k_max_int,
        k_min=1,
        u_min=u_min,
        jitter_mode=jitter_mode,
        ou_rho_outer=ou_rho_outer,
    )
    info = {
        "h_fast": h_fast_val,
        "k_final_float": float(k_final),
        "k_max": float(k_max_int),
        "s2_mean_acc": float(jnp.mean(acc_hist[n_stage2 // 2 :])),
    }
    return dyn_plan, q_warm, info
