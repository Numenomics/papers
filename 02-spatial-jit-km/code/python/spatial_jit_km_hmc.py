"""Reversible Spatial-JIT Krylov-Magnus Mixed-Precision HMC.

Fuses three Harlequin primitives into a single Tier-2 exact sampler:
  - #105 Spatial Tracing-JIT with Reversible Deoptimization (Fast-Set Closure)
  - #84  Matrix-Free Auxiliary-Anchor Shifted Krylov-Magnus Exponential HMC
  - #20  Exact Mixed-Precision bf16-Force / fp64-State Canonical Shears

Requires ``jax_enable_x64=True`` for exact fp64 state reversibility and
Metropolis-Hastings detailed balance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

assert jax.config.jax_enable_x64, (
    "spatial_jit_km_hmc.py requires jax_enable_x64=True for exact reversibility."
)


# =============================================================================
# 1. Frozen Plan & Exact Mixed-Precision bf16 Force Wrapper (#20)
# =============================================================================


@dataclass(frozen=True)
class FrozenJITKMPlan:
    """Immutable Phase-1 plan frozen prior to Tier-2 Phase-2 execution."""

    inv_sqrt_m: jax.Array  # (d,) s = M^{-1/2} (frozen diagonal preconditioner)
    h_fast: float          # giant step size for smooth bf16 path
    n_fast: int            # number of fast leapfrog steps per macro-segment
    h_stiff: float         # step size for stiff fp64 Krylov-Magnus path
    n_stiff: int           # number of Krylov-Magnus steps per macro-segment
    krylov_m: int          # Lanczos subspace rank (e.g. 6-14)
    tau_stiff: float       # position-only stiffness threshold sigma(q) > tau_stiff
    dh_max: float          # fast-path energy error ceiling |dH| <= dh_max
    anchor_c: float        # midpoint targeting factor ~ 0.5 * n_stiff * h_stiff
    anchor_r: float        # smooth velocity saturation radius for midpoint targeting
    anchor_sigma: float    # whitened Gaussian width of auxiliary anchor r(a | q, p)
    ou_rho: float          # partial momentum refreshment persistence in [0, 0.9]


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
        ),
        (int(p.n_fast), int(p.n_stiff), int(p.krylov_m)),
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
    ),
)


def make_bf16_grad_u_oracle(
    log_prob_bf16_fn: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array], jax.Array]:
    """Wrap a bfloat16 log-density into a deterministic fp64->bf16->fp64 potential gradient.

    Computes ``g_bf16(q) = cast_fp64(cast_bf16(-grad log p_bf16(cast_bf16(q))))``.
    Because ``g_bf16`` depends ONLY on position ``q`` (independent of momentum ``p``),
    the fp64 momentum kicks ``p <- p - (h/2) * g_bf16(q)`` are exact unit-Jacobian
    reversible shears.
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
# 2. Fast Path (#20) & Symmetric Reversible Guard (#105)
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


def position_stiffness_proxy(
    q: jax.Array,
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
) -> jax.Array:
    """Cheap flip-invariant stiffness indicator sigma(q) = ||M^{-1/2} g_bf16(q)||_2."""
    g = grad_u_bf16(q)
    norm = jnp.linalg.norm(inv_sqrt_m * g)
    return jnp.where(jnp.isfinite(norm), norm, jnp.inf)


def eval_fast_path_and_guard(
    q: jax.Array,
    p: jax.Array,
    h_init: jax.Array,
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    grad_u_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run speculative fast path and evaluate symmetric admission guard A(z, z').

    Returns ``(q_fast, p_fast, h_fast_end, admitted_bool)``.
    By the Fast-Set Closure Theorem, ``admitted == True`` implies the time-reversed
    endpoint ``(q_fast, -p_fast)`` is also admitted, so zero reverse checks are needed.
    """
    sig_start = position_stiffness_proxy(q, grad_u_bf16, plan.inv_sqrt_m)
    q_f, p_f = fast_bf16_integrate(
        q, p, grad_u_bf16, plan.inv_sqrt_m, plan.h_fast, plan.n_fast
    )
    sig_end = position_stiffness_proxy(q_f, grad_u_bf16, plan.inv_sqrt_m)
    h_end = hamiltonian_fp64(q_f, p_f, log_prob_fp64, plan.inv_sqrt_m)
    all_finite = (
        jnp.all(jnp.isfinite(q_f))
        & jnp.all(jnp.isfinite(p_f))
        & jnp.isfinite(h_end)
        & jnp.isfinite(h_init)
    )
    admitted = (
        all_finite
        & (jnp.maximum(sig_start, sig_end) <= plan.tau_stiff)
        & (jnp.abs(h_end - h_init) <= plan.dh_max)
    )
    return q_f, p_f, h_end, admitted


# =============================================================================
# 3. O(md) MGS-Lanczos & Exact Shifted Krylov-Magnus Integrator (#84)
# =============================================================================


def build_lanczos_positive_operator(
    anchor: jax.Array,
    grad_u_fp64: Callable[[jax.Array], jax.Array],
    inv_sqrt_m: jax.Array,
    krylov_m: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build exact rank-m positive-curvature operator A_m^+(a) = W_m^T diag(w^2) W_m.

    Uses only ``m = min(krylov_m, d)`` whitened Hessian-vector products (HVPs) with
    full Modified Gram-Schmidt reorthogonalization. Pure deterministic function of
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
        # Full Modified Gram-Schmidt reorthogonalization against all prior basis vectors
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

    w2 = omegas**2
    pos = omegas > 1e-3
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
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """One exact Tier-2 Spatial-JIT Krylov-Magnus Mixed-Precision HMC transition.

    Preserves ``pi(q) * N(p | 0, M)`` identically in fp64.
    """
    k_anch, k_mh, k_ou = jax.random.split(step_key, 3)
    h_init = hamiltonian_fp64(q, p, log_prob_fp64, plan.inv_sqrt_m)

    # 1. Speculative fast path (bf16 force / fp64 state) + symmetric guard check
    q_f, p_f, h_f, fast_admitted = eval_fast_path_and_guard(
        q, p, h_init, log_prob_fp64, grad_u_bf16, plan
    )

    def _branch_fast(_):
        log_acc = jnp.minimum(0.0, h_init - h_f)
        # Fast path: (n_fast + 1) bf16 grads + 2 bf16 guard proxies, 2 fp64 log_probs, 0 HVPs
        return q_f, p_f, log_acc, jnp.asarray(False), jnp.asarray(0.0)

    def _branch_deopt(_):
        # 2. Sample midpoint-targeted auxiliary anchor a ~ r(a | q, p)
        mu_a = anchor_mean(q, p, plan)
        a = mu_a + (plan.anchor_sigma * plan.inv_sqrt_m) * jax.random.normal(
            k_anch, q.shape, dtype=jnp.float64
        )
        # 3. Exact shifted Krylov-Magnus integration in fp64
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

        # 4. Reverse guard check on w = (q_s, -p_s): must ALSO lie in Stiff set S!
        # Shortcut: if sigma(q_s) > tau_stiff, w in S is guaranteed without bf16 integration.
        sig_end = position_stiffness_proxy(q_s, grad_u_bf16, plan.inv_sqrt_m)

        def _check_reverse_bf16(_):
            _, _, _, rev_fast_ok = eval_fast_path_and_guard(
                q_s, -p_s, h_s, log_prob_fp64, grad_u_bf16, plan
            )
            return ~rev_fast_ok, jnp.asarray(1.0)

        rev_in_stiff, did_rev_check = jax.lax.cond(
            sig_end > plan.tau_stiff,
            lambda _: (jnp.asarray(True), jnp.asarray(0.0)),
            _check_reverse_bf16,
            operand=None,
        )

        # 5. Extended-space MH ratio including anchor term log r(a | q_s, -p_s) - log r(a | q, p)
        finite_s = (
            jnp.all(jnp.isfinite(q_s))
            & jnp.all(jnp.isfinite(p_s))
            & jnp.isfinite(h_s)
        )
        log_r_ratio = anchor_log_density(a, q_s, -p_s, plan) - anchor_log_density(
            a, q, p, plan
        )
        raw_log_acc = (h_init - h_s) + log_r_ratio
        log_acc = jnp.where(
            rev_in_stiff & finite_s, jnp.minimum(0.0, raw_log_acc), -jnp.inf
        )
        return q_s, p_s, log_acc, ~rev_in_stiff, did_rev_check

    q_prop, p_prop, log_acc, boundary_bounce, did_rev_check = jax.lax.cond(
        fast_admitted, _branch_fast, _branch_deopt, operand=None
    )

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
        "boundary_bounce": boundary_bounce.astype(jnp.float64),
        "did_rev_check": did_rev_check.astype(jnp.float64),
        "accept_prob": jnp.exp(jnp.clip(log_acc, -50.0, 0.0)),
    }
    return q_next, p_refreshed, stats


# =============================================================================
# 5. Two-Phase Public API (Plugs into shared/gates.py & #102 BayesSort)
# =============================================================================


def plan_jit_km(
    init_cov_diag: jax.Array,    # (d,) frozen variance estimate from Stage 0/1 scouts
    pilot_stiffness_p80: float,  # 80th-percentile sigma(q) from Stage 1 pilot draws
    base_step: float = 0.25,
    n_fast: int = 4,
    n_stiff: int = 4,
    krylov_m: int = 14,
    dh_max: float = 0.35,
    ou_rho: float = 0.75,
    tau_stiff_override: float | None = None,
    anchor_sigma_override: float | None = None,
) -> FrozenJITKMPlan:
    """Phase 1 (uses Stage-1 pilot stats ONLY): freeze all thresholds and step sizes."""
    inv_sqrt_m = jnp.sqrt(jnp.clip(jnp.asarray(init_cov_diag, dtype=jnp.float64), 1e-6, 1e6))
    h_stiff = 0.6 * float(base_step)
    seg_time = h_stiff * int(n_stiff)
    tau_val = (
        float(tau_stiff_override)
        if tau_stiff_override is not None
        else max(float(pilot_stiffness_p80), 10.0)
    )
    anchor_sig = (
        float(anchor_sigma_override)
        if anchor_sigma_override is not None
        else max(seg_time, 0.75)
    )
    return FrozenJITKMPlan(
        inv_sqrt_m=inv_sqrt_m,
        h_fast=float(base_step),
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
    )


_EXEC_JIT_CACHE: dict[tuple, Callable] = {}


def execute_jit_km(
    q0: jax.Array,  # (C, d) parallel chain initial states
    log_prob_fp64: Callable[[jax.Array], jax.Array],
    log_prob_bf16: Callable[[jax.Array], jax.Array],
    plan: FrozenJITKMPlan,
    exec_key: jax.Array,
    n_steps: int = 1000,
) -> tuple[jax.Array, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier-2 exact sampling.

    Returns ``(draws, summary_stats)`` where ``draws`` has shape ``(n_steps, C, d)``.
    Caches the XLA-compiled kernel per ``(target, shape, static plan dims)`` so
    repeated seeds and threshold sweeps avoid recompilation.
    """
    q0 = jnp.asarray(q0, dtype=jnp.float64)
    n_chains, d = q0.shape
    cache_key = (
        id(log_prob_fp64),
        id(log_prob_bf16),
        n_chains,
        d,
        int(plan.n_fast),
        int(plan.n_stiff),
        int(plan.krylov_m),
        int(n_steps),
    )

    if cache_key not in _EXEC_JIT_CACHE:
        grad_u_fp64 = jax.grad(lambda q: -log_prob_fp64(q))
        grad_u_bf16 = make_bf16_grad_u_oracle(log_prob_bf16)

        @jax.jit
        def _run(q_init, p_init, keys, plan_arg):
            def _scan_body(carry, sk):
                q_c, p_c = carry
                ck = jax.random.split(sk, n_chains)
                q_n, p_n, st = jax.vmap(
                    lambda qi, pi, ki: spatial_jit_km_hmc_step(
                        qi, pi, ki, log_prob_fp64, grad_u_fp64, grad_u_bf16, plan_arg
                    )
                )(q_c, p_c, ck)
                return (q_n, p_n), (q_n, st)

            _, (draws_seq, stats_seq) = jax.lax.scan(_scan_body, (q_init, p_init), keys)
            return draws_seq, stats_seq

        _EXEC_JIT_CACHE[cache_key] = _run

    k_p, k_run = jax.random.split(exec_key)
    p0 = jax.random.normal(k_p, (n_chains, d), dtype=jnp.float64) / plan.inv_sqrt_m[None, :]
    step_keys = jax.random.split(k_run, n_steps)

    draws, stats_seq = _EXEC_JIT_CACHE[cache_key](q0, p0, step_keys, plan)
    draws.block_until_ready()

    fast_frac = float(jnp.mean(stats_seq["used_fast"]))
    deopt_frac = 1.0 - fast_frac
    rev_check_frac = float(jnp.mean(stats_seq["did_rev_check"]))
    m_eff = min(plan.krylov_m, d)

    # Exact per-step gradient-evaluation accounting:
    # - Speculative fast path always uses (n_fast + 1) bf16 grads (guard proxies reuse endpoints
    #   or at most +1 if uncached; we count the full uncached n_fast + 1 bf16 grads).
    # - Deoptimized steps add: (n_stiff + 1) fp64 grads + m_eff fp64 HVPs + 1 anchor fp64 grad,
    #   plus (n_fast + 1) bf16 grads when the reverse guard shortcut does not fire.
    bf16_grads_per_step = (plan.n_fast + 1) + rev_check_frac * (plan.n_fast + 1)
    fp64_grads_per_step = deopt_frac * (plan.n_stiff + 2 + m_eff)
    # fp64-equivalent gradient cost (using Harlequin #20 0.25x bf16 weight)
    fp64_equiv_grads_per_step = 0.25 * bf16_grads_per_step + fp64_grads_per_step

    return draws, {
        "accept_rate": float(jnp.mean(stats_seq["accepted"])),
        "mean_accept_prob": float(jnp.mean(stats_seq["accept_prob"])),
        "fast_path_frac": fast_frac,
        "deopt_frac": deopt_frac,
        "boundary_bounce_rate": float(jnp.mean(stats_seq["boundary_bounce"])),
        "rev_check_frac": rev_check_frac,
        "bf16_grads_per_step": float(bf16_grads_per_step),
        "fp64_grads_per_step": float(fp64_grads_per_step),
        "fp64_equiv_grads_per_step": float(fp64_equiv_grads_per_step),
    }
