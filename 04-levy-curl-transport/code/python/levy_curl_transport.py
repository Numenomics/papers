"""Focused HyperTransport: Lévy-Curl Transport with Unbiased Partial WFR Cloning.

Unifies:
- Heavy-Tailed Subordinated Lévy Bridges (Harlequin #98): Student-t base and
  exact Chambers-Mallows-Stuck positive (alpha/2)-stable subordinators.
- Low-Rank Skew-Symmetric Curl-Gauge Straightening (Harlequin #86):
  w_curl(x, t_k) = J_k s_tilde_k(x), J_k = U_k V_k^T - V_k U_k^T = -J_k^T.
- Strictly Unbiased Partial WFR Birth-Death Cloning (Harlequin #56):
  frozen schedule lambda_k in [0, 1] preserving E[Z_hat] = Z for every finite N.
- Anisotropic Matrix-SL Covariance Control (Harlequin #80):
  adapted bridge covariance controls C_k = L_k L_k^T with early eigen-boost.

Strict two-phase split (`plan_hypertransport` on `plan_key` -> `execute_hypertransport`
on `exec_key`) guarantees zero adaptive bias and exact finite-K Girsanov-Jarzynski
weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, logsumexp


# =============================================================================
# 1. Data Structures, Base Distributions & CMS Lévy Subordinator (#98)
# =============================================================================


@partial(
    jax.tree_util.register_dataclass,
    data_fields=[
        "mu0",
        "L0",
        "L0_inv",
        "log_det_L0",
        "betas",
        "dts",
        "Ls",
        "L_invs",
        "mus",
        "wfr_lambdas",
        "curl_scale",
        "ctrl_params",
    ],
    meta_fields=[
        "base_df",
        "use_gaussian_base",
        "levy_alpha",
        "tau_cap",
        "tame_kappa",
    ],
)
@dataclass(frozen=True)
class FrozenHyperTransport:
    """Frozen transport plan produced by Phase 1 (`plan_hypertransport`)."""

    mu0: jax.Array  # (d,) base location
    L0: jax.Array  # (d, d) base Cholesky scale
    L0_inv: jax.Array  # (d, d) precomputed L0^{-1}
    log_det_L0: jax.Array  # () log |det L0|
    base_df: float  # Student-t df (ignored if use_gaussian_base=True)
    use_gaussian_base: bool  # True -> Gaussian N(mu0, L0 L0^T); False -> Student-t
    levy_alpha: float  # alpha in (1.0, 2.0]; 2.0 recovers exact Brownian motion
    tau_cap: float  # subordinator upper cap for float64 safety
    tame_kappa: float  # score-taming strength
    betas: jax.Array  # (K+1,) annealing schedule 0 -> 1
    dts: jax.Array  # (K,) step sizes
    Ls: jax.Array  # (K, d, d) anisotropic Cholesky controls L_k
    L_invs: jax.Array  # (K, d, d) precomputed L_k^{-1}
    mus: jax.Array  # (K, d) bridge centering anchors
    wfr_lambdas: jax.Array  # (K,) frozen partial WFR birth-death strengths in [0, 1]
    curl_scale: jax.Array  # scalar 1.0 (enabled) or 0.0 (disabled) for shared XLA compilation
    ctrl_params: dict[str, jax.Array]  # frozen drift MLP + low-rank curl (U_k, V_k)


def student_t_log_prob(
    x: jax.Array,
    mu0: jax.Array,
    L0_inv: jax.Array,
    log_det_L0: jax.Array,
    df: float,
) -> jax.Array:
    """Exact log-density of Multivariate Student-t(mu0, L0 L0^T, df)."""
    d = x.shape[-1]
    z = (x - mu0) @ L0_inv.T
    quad = jnp.sum(z**2, axis=-1)
    c = (
        gammaln(0.5 * (df + d))
        - gammaln(0.5 * df)
        - 0.5 * d * jnp.log(df * jnp.pi)
        - log_det_L0
    )
    return c - 0.5 * (df + d) * jnp.log1p(quad / df)


def gaussian_log_prob(
    x: jax.Array,
    mu0: jax.Array,
    L0_inv: jax.Array,
    log_det_L0: jax.Array,
) -> jax.Array:
    """Exact log-density of Multivariate Normal(mu0, L0 L0^T)."""
    d = x.shape[-1]
    z = (x - mu0) @ L0_inv.T
    quad = jnp.sum(z**2, axis=-1)
    return -0.5 * quad - 0.5 * d * jnp.log(2.0 * jnp.pi) - log_det_L0


def sample_student_t(
    key: jax.Array,
    n: int,
    mu0: jax.Array,
    L0: jax.Array,
    df: float,
) -> jax.Array:
    """Draw n exact samples from Multivariate Student-t(mu0, L0 L0^T, df)."""
    k_g, k_c = jax.random.split(key)
    g = jax.random.normal(k_g, (n, mu0.shape[0]), dtype=mu0.dtype)
    chi2 = 2.0 * jax.random.gamma(k_c, 0.5 * df, shape=(n, 1), dtype=mu0.dtype)
    z = g / jnp.sqrt(chi2 / df)
    return mu0[None, :] + z @ L0.T


def sample_gaussian(
    key: jax.Array,
    n: int,
    mu0: jax.Array,
    L0: jax.Array,
) -> jax.Array:
    """Draw n exact samples from Multivariate Normal(mu0, L0 L0^T)."""
    g = jax.random.normal(key, (n, mu0.shape[0]), dtype=mu0.dtype)
    return mu0[None, :] + g @ L0.T


def sample_levy_subordinator(
    key: jax.Array,
    shape: tuple[int, ...],
    alpha: float,
    tau_cap: float,
    dtype: Any = jnp.float64,
) -> jax.Array:
    """Chambers-Mallows-Stuck positive (alpha/2)-stable subordinator.

    At alpha >= 1.999, returns identically 1.0 (exact Gaussian Brownian motion).
    """
    if alpha >= 1.999:
        return jnp.ones(shape, dtype=dtype)
    gamma = 0.5 * alpha
    k_u, k_e = jax.random.split(key)
    u = jax.random.uniform(k_u, shape, minval=1e-5, maxval=jnp.pi - 1e-5, dtype=dtype)
    e = jax.random.exponential(k_e, shape, dtype=dtype) + 1e-12
    term1 = jnp.sin(gamma * u) / (jnp.sin(u) ** (1.0 / gamma))
    term2 = (jnp.sin((1.0 - gamma) * u) / e) ** ((1.0 - gamma) / gamma)
    return jnp.clip(term1 * term2, 1e-4, tau_cap)


# =============================================================================
# 2. Compact Drift + Low-Rank Skew-Symmetric Curl-Gauge Field (#86)
# =============================================================================


def init_ctrl_params(
    key: jax.Array,
    k_steps: int,
    d: int,
    hidden: int = 24,
    curl_rank: int = 6,
    dtype: Any = jnp.float64,
) -> dict[str, jax.Array]:
    """Initialize whitened drift MLP and low-rank skew-symmetric curl parameters."""
    r = min(d, curl_rank)
    k1, k2 = jax.random.split(key, 2)
    return {
        "w1": jax.random.normal(k1, (d + 1, hidden), dtype=dtype) * (1.0 / jnp.sqrt(d + 1.0)),
        "b1": jnp.zeros((hidden,), dtype=dtype),
        "w2": jnp.zeros((hidden, d), dtype=dtype),  # zero-init -> starts at pure score bridge
        "b2": jnp.zeros((d,), dtype=dtype),
        "alpha_s": jnp.zeros((k_steps,), dtype=dtype),
        "U": jax.random.normal(k2, (k_steps, d, r), dtype=dtype) * (0.2 / jnp.sqrt(float(d))),
        "V": jnp.zeros((k_steps, d, r), dtype=dtype),  # zero-init -> J_k = U V^T - V U^T starts at 0
    }


def eval_velocity_and_curl(
    x: jax.Array,  # (N, d)
    score: jax.Array,  # (N, d)
    k_idx: jax.Array,  # scalar int
    t_norm: jax.Array,  # scalar in [0, 1]
    mu_k: jax.Array,  # (d,)
    L_k: jax.Array,  # (d, d)
    L_k_inv: jax.Array,  # (d, d)
    params: dict[str, jax.Array],
    curl_scale: jax.Array,
) -> jax.Array:
    """Compute v_grad(x, t_k) + J_tilde_k @ score(x) in O(N * (d*h + d*r)) time.

    The whitened skew-symmetric curl gauge uses
        J_tilde_k = L_k (U_k V_k^T - V_k U_k^T) L_k^T = -J_tilde_k^T
    so div(J_tilde_k s_k) = tr(J_tilde_k Hess log gamma_k) = 0 and
    (J_tilde_k s_k)^T s_k = 0 identically.
    """
    # 1. Whitened lightweight MLP for irrotational transport v_grad
    x_white = (x - mu_k[None, :]) @ L_k_inv.T
    x_white = jnp.clip(x_white, -20.0, 20.0)
    t_feat = jnp.broadcast_to(t_norm, (x.shape[0], 1))
    h = jnp.tanh(jnp.concatenate([x_white, t_feat], axis=-1) @ params["w1"] + params["b1"])
    v_white = h @ params["w2"] + params["b2"]
    g_white = score @ L_k  # (N, d)
    v_grad = v_white @ L_k.T + jnp.tanh(params["alpha_s"][k_idx]) * (g_white @ L_k.T)

    # 2. Exact whitened skew-symmetric low-rank curl gauge:
    #    w_curl = L_k (U_k V_k^T - V_k U_k^T) L_k^T score
    U_k = 0.5 * jnp.tanh(params["U"][k_idx])  # (d, r)
    V_k = 0.5 * jnp.tanh(params["V"][k_idx])  # (d, r)
    w_curl_white = (g_white @ V_k) @ U_k.T - (g_white @ U_k) @ V_k.T
    w_curl = curl_scale * (w_curl_white @ L_k.T)
    return v_grad + w_curl


def _tame_score(
    score: jax.Array,
    L_k: jax.Array,
    eta: jax.Array,
    dt: jax.Array,
    kappa: float,
) -> jax.Array:
    """Softly bound whitened score displacement during giant Lévy jumps or steep ridges."""
    g_white = score @ L_k  # (N, d)
    norm_g = jnp.linalg.norm(g_white, axis=-1, keepdims=True)
    return score / (1.0 + kappa * (eta[:, None] + dt) * norm_g)


# =============================================================================
# 3. Unbiased Partial WFR Birth-Death Cloning (#56)
# =============================================================================


def wfr_partial_clone(
    key: jax.Array,
    x: jax.Array,
    lpt: jax.Array,
    gt: jax.Array,
    lp0: jax.Array,
    g0: jax.Array,
    log_w: jax.Array,
    lam: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Strictly unbiased partial WFR birth-death cloning (lam in [0, 1]).

    When lam <= 1e-6, executes a zero-noise no-op.
    """

    def _do_clone(_):
        n = log_w.shape[0]
        log_a = lam * log_w
        delta_log_z = logsumexp(log_a) - jnp.log(float(n))
        probs = jax.nn.softmax(log_a)
        cdf = jnp.cumsum(probs)
        cdf = cdf / jnp.maximum(cdf[-1], 1e-30)
        u = (jax.random.uniform(key, dtype=log_w.dtype) + jnp.arange(n, dtype=log_w.dtype)) / float(n)
        anc = jnp.clip(jnp.searchsorted(cdf, u), 0, n - 1)
        return (
            x[anc],
            lpt[anc],
            gt[anc],
            lp0[anc],
            g0[anc],
            (1.0 - lam) * log_w[anc],
            delta_log_z,
        )

    def _no_op(_):
        return x, lpt, gt, lp0, g0, log_w, jnp.asarray(0.0, dtype=log_w.dtype)

    return jax.lax.cond(lam > 1e-6, _do_clone, _no_op, operand=None)


# =============================================================================
# 4. Core Fused Rollout (Single lax.scan, 1 Target Grad Call / Step)
# =============================================================================


@lru_cache(maxsize=32)
def _get_target_vg(target_log_prob: Callable[[jax.Array], jax.Array]):
    """Cache jax.value_and_grad(target_log_prob) so XLA compiles once per target."""
    return jax.value_and_grad(target_log_prob)


def _safe_target_vg(
    target_val_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    x: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate target value and gradient with float64 overflow protection."""
    lp, g = target_val_grad(x)
    lp_ok = jnp.isfinite(lp)
    lp_safe = jnp.where(lp_ok, jnp.clip(lp, -1e6, 1e6), -1e6)
    g_safe = jnp.where(lp_ok & jnp.all(jnp.isfinite(g)), jnp.clip(g, -1e4, 1e4), 0.0)
    return lp_safe, g_safe


def _run_bridge_scan(
    target_val_grad: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
    plan: FrozenHyperTransport,
    rng_key: jax.Array,
    n_particles: int,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Execute one full subordinated Lévy-Curl bridge via jax.lax.scan."""
    dtype = plan.mu0.dtype
    k_init, k_scan = jax.random.split(rng_key)
    k_steps = plan.dts.shape[0]

    if plan.use_gaussian_base:
        base_vg = jax.vmap(
            jax.value_and_grad(
                lambda z: gaussian_log_prob(z, plan.mu0, plan.L0_inv, plan.log_det_L0)
            )
        )
        x0 = sample_gaussian(k_init, n_particles, plan.mu0, plan.L0)
    else:
        base_vg = jax.vmap(
            jax.value_and_grad(
                lambda z: student_t_log_prob(
                    z, plan.mu0, plan.L0_inv, plan.log_det_L0, plan.base_df
                )
            )
        )
        x0 = sample_student_t(k_init, n_particles, plan.mu0, plan.L0, plan.base_df)

    tgt_vg = jax.vmap(lambda z: _safe_target_vg(target_val_grad, z))

    lp0_0, g0_0 = base_vg(x0)
    lpt_0, gt_0 = tgt_vg(x0)

    step_keys = jax.random.split(k_scan, k_steps)
    ts_norm = jnp.linspace(1.0 / k_steps, 1.0, k_steps, dtype=dtype)
    scan_inputs = (
        jnp.arange(k_steps),
        step_keys,
        ts_norm,
        plan.betas[:-1],
        plan.betas[1:],
        plan.dts,
        plan.Ls,
        plan.L_invs,
        plan.mus,
        plan.wfr_lambdas,
    )

    def _step(carry, inp):
        x_prev, lpt_prev, gt_prev, lp0_prev, g0_prev, log_w, log_z_acc = carry
        k_idx, sk, t_norm, b_prev, b_next, dt, L_k, L_k_inv, mu_k, lam_k = inp
        k_tau, k_eps, k_wfr = jax.random.split(sk, 3)

        # 1. Sample heavy-tailed subordinator tau_k and variance scale sigma_k^2
        tau_k = sample_levy_subordinator(
            k_tau, (n_particles,), plan.levy_alpha, plan.tau_cap, dtype=dtype
        )
        sigma2 = 2.0 * (dt ** (2.0 / plan.levy_alpha)) * tau_k  # (N,)
        eta = 0.5 * sigma2  # (N,)

        # 2. Forward controlled + curl-gauge transition M_k(x_next | x_prev, tau_k)
        s_prev = (1.0 - b_prev) * g0_prev + b_prev * gt_prev
        s_prev_t = _tame_score(s_prev, L_k, eta, dt, plan.tame_kappa)
        v_prev = eval_velocity_and_curl(
            x_prev,
            s_prev_t,
            k_idx,
            t_norm,
            mu_k,
            L_k,
            L_k_inv,
            plan.ctrl_params,
            plan.curl_scale,
        )
        dmu_fwd = eta[:, None] * ((s_prev_t @ L_k) @ L_k.T) + dt * v_prev

        eps = jax.random.normal(k_eps, x_prev.shape, dtype=dtype)
        noise = (jnp.sqrt(sigma2)[:, None] * eps) @ L_k.T
        x_next = x_prev + dmu_fwd + noise

        # 3. Single target evaluation per particle at x_next
        lp0_next, g0_next = base_vg(x_next)
        lpt_next, gt_next = tgt_vg(x_next)

        # 4. Backward reference drift & exact discrete Girsanov log-weight log G_k
        s_next = (1.0 - b_next) * g0_next + b_next * gt_next
        s_next_t = _tame_score(s_next, L_k, eta, dt, plan.tame_kappa)
        v_next = eval_velocity_and_curl(
            x_next,
            s_next_t,
            k_idx,
            t_norm,
            mu_k,
            L_k,
            L_k_inv,
            plan.ctrl_params,
            plan.curl_scale,
        )
        dmu_bwd = eta[:, None] * ((s_next_t @ L_k) @ L_k.T) - dt * v_next

        # Whitened residuals: r_fwd = noise (exact), r_bwd = x_prev - x_next - dmu_bwd
        sq_fwd = jnp.sum(eps**2, axis=-1) * sigma2  # ||L_k^{-1} r_fwd||^2
        r_bwd_w = (x_prev - x_next - dmu_bwd) @ L_k_inv.T
        sq_bwd = jnp.sum(r_bwd_w**2, axis=-1)

        log_gam_prev = (1.0 - b_prev) * lp0_prev + b_prev * lpt_prev
        log_gam_next = (1.0 - b_next) * lp0_next + b_next * lpt_next
        log_g = (log_gam_next - log_gam_prev) + (sq_fwd - sq_bwd) / (2.0 * sigma2)
        log_w = log_w + log_g

        # Pre-cloning ESS diagnostic and normalized weights
        w_norm = jax.nn.softmax(log_w)
        ess_frac = 1.0 / (float(n_particles) * jnp.sum(w_norm**2))
        log_w_pre = log_w - logsumexp(log_w)

        # 5. Unbiased partial WFR birth-death cloning (frozen schedule in exec)
        x_next_c, lpt_next_c, gt_next_c, lp0_next_c, g0_next_c, log_w_c, dz = (
            wfr_partial_clone(
                k_wfr, x_next, lpt_next, gt_next, lp0_next, g0_next, log_w, lam_k
            )
        )
        log_z_acc = log_z_acc + dz

        new_carry = (
            x_next_c,
            lpt_next_c,
            gt_next_c,
            lp0_next_c,
            g0_next_c,
            log_w_c,
            log_z_acc,
        )
        if record_trace:
            # Detached trace for zero-BPTT Log-Variance + Curvature optimization
            trace = (
                x_prev,
                x_next,
                s_prev,
                s_next,
                log_gam_prev,
                log_gam_next,
                tau_k,
                ess_frac,
                log_w_pre,
            )
        else:
            trace = ess_frac
        return new_carry, trace

    init_carry = (
        x0,
        lpt_0,
        gt_0,
        lp0_0,
        g0_0,
        jnp.zeros((n_particles,), dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    final_carry, aux = jax.lax.scan(_step, init_carry, scan_inputs)
    x_f, _, _, _, _, log_w_f, log_z_acc = final_carry
    log_z_hat = log_z_acc + logsumexp(log_w_f) - jnp.log(float(n_particles))
    log_w_norm = log_w_f - logsumexp(log_w_f)
    return {
        "draws": x_f,
        "log_w_norm": log_w_norm,
        "log_z_hat": log_z_hat,
        "aux": aux,
    }


_run_bridge_scan_jit = jax.jit(_run_bridge_scan, static_argnums=(0, 3, 4))


def _detached_lv_curv_loss(
    ctrl_params: dict[str, jax.Array],
    trace: tuple[jax.Array, ...],
    plan_cur: FrozenHyperTransport,
    k_steps: int,
    use_wfr: bool,
    lambda_curv: float,
) -> jax.Array:
    """Zero-BPTT detached Log-Variance + whitened trajectory curvature loss."""
    dtype = plan_cur.mu0.dtype
    x_prevs, x_nexts, s_prevs, s_nexts, lg_prevs, lg_nexts, taus, _, _ = trace
    ts_norm = jnp.linspace(1.0 / k_steps, 1.0, k_steps, dtype=dtype)

    def _eval_k(k_idx):
        dt = plan_cur.dts[k_idx]
        L_k = plan_cur.Ls[k_idx]
        L_k_inv = plan_cur.L_invs[k_idx]
        mu_k = plan_cur.mus[k_idx]
        sigma2 = 2.0 * (dt ** (2.0 / plan_cur.levy_alpha)) * taus[k_idx]
        eta = 0.5 * sigma2
        sp_t = _tame_score(s_prevs[k_idx], L_k, eta, dt, plan_cur.tame_kappa)
        sn_t = _tame_score(s_nexts[k_idx], L_k, eta, dt, plan_cur.tame_kappa)
        vp = eval_velocity_and_curl(
            x_prevs[k_idx],
            sp_t,
            k_idx,
            ts_norm[k_idx],
            mu_k,
            L_k,
            L_k_inv,
            ctrl_params,
            plan_cur.curl_scale,
        )
        vn = eval_velocity_and_curl(
            x_nexts[k_idx],
            sn_t,
            k_idx,
            ts_norm[k_idx],
            mu_k,
            L_k,
            L_k_inv,
            ctrl_params,
            plan_cur.curl_scale,
        )
        dmu_f = eta[:, None] * ((sp_t @ L_k) @ L_k.T) + dt * vp
        dmu_b = eta[:, None] * ((sn_t @ L_k) @ L_k.T) - dt * vn

        rf_w = (x_nexts[k_idx] - x_prevs[k_idx] - dmu_f) @ L_k_inv.T
        rb_w = (x_prevs[k_idx] - x_nexts[k_idx] - dmu_b) @ L_k_inv.T
        log_g = (lg_nexts[k_idx] - lg_prevs[k_idx]) + (
            jnp.sum(rf_w**2, axis=-1) - jnp.sum(rb_w**2, axis=-1)
        ) / (2.0 * sigma2)
        return log_g, dmu_f @ L_k_inv.T

    log_gs, dmu_ws = jax.vmap(_eval_k)(jnp.arange(k_steps))  # (K, N), (K, N, d)
    step_lv = jnp.sum(jnp.var(log_gs, axis=1))
    path_lv = jnp.var(jnp.sum(log_gs, axis=0))
    lv_loss = step_lv if use_wfr else (0.5 * path_lv + 0.5 * step_lv)
    curv_loss = jnp.mean(jnp.sum((dmu_ws[1:] - dmu_ws[:-1]) ** 2, axis=-1))
    reg_loss = 1e-4 * (
        jnp.sum(ctrl_params["w2"] ** 2)
        + jnp.sum(ctrl_params["U"] ** 2)
        + jnp.sum(ctrl_params["V"] ** 2)
    )
    return lv_loss + lambda_curv * curv_loss + reg_loss


_grad_lv_curv_loss_jit = jax.jit(
    jax.grad(_detached_lv_curv_loss), static_argnums=(3, 4, 5)
)


# =============================================================================
# 5. Two-Phase Public API: plan_hypertransport -> execute_hypertransport
# =============================================================================


@jax.jit
def _adapt_all_covs(
    x_nexts: jax.Array,  # (K, N, d)
    log_w_pres: jax.Array,  # (K, N)
    boosts: jax.Array,  # (K,)
    old_mus: jax.Array,  # (K, d)
    old_Ls: jax.Array,  # (K, d, d)
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Vectorized robust anisotropic Matrix SL control update across all K steps."""
    dtype = x_nexts.dtype
    d = x_nexts.shape[-1]
    eye = jnp.eye(d, dtype=dtype)
    reg = 1e-2

    def _one_step(x, lw, boost, old_mu, old_L):
        w = jax.nn.softmax(lw)
        # Robust center & Huber-damped covariance so heavy tails do not blow up L_k
        mu = jnp.sum(w[:, None] * x, axis=0)
        diff = x - mu[None, :]
        dist = jnp.linalg.norm(diff, axis=-1, keepdims=True)
        huber = jnp.minimum(1.0, 12.0 / jnp.maximum(dist, 1e-6))
        diff_r = diff * huber
        cov = jnp.einsum("n,ni,nj->ij", w, diff_r, diff_r)
        cov = 0.5 * (cov + cov.T) + reg * eye
        eigvals, eigvecs = jnp.linalg.eigh(cov)
        eigvals_boosted = jnp.clip(eigvals, reg, 12.0) ** boost
        C_k = (eigvecs * eigvals_boosted[None, :]) @ eigvecs.T
        C_k = 0.5 * (C_k + C_k.T) + 1e-5 * eye
        L_k = jnp.linalg.cholesky(C_k)
        mu_ema = 0.5 * old_mu + 0.5 * mu
        L_ema = 0.5 * old_L + 0.5 * L_k
        return mu_ema, L_ema, jnp.linalg.inv(L_ema)

    return jax.vmap(_one_step)(x_nexts, log_w_pres, boosts, old_mus, old_Ls)


def plan_hypertransport(
    target_log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    plan_key: jax.Array,
    k_steps: int = 16,
    n_plan_particles: int = 128,
    n_plan_iters: int = 8,
    base_df: float = 2.5,
    base_scale: float = 1.8,
    use_gaussian_base: bool = False,
    levy_alpha: float = 1.75,
    tau_cap: float = 15.0,
    tame_kappa: float = 0.35,
    use_curl: bool = True,
    use_wfr: bool = True,
    use_matrix_sl: bool = True,
    wfr_ess_thresh: float = 0.65,
    wfr_strength: float = 0.55,
    curl_rank: int = 6,
    hidden: int = 24,
    lr: float = 2e-2,
    lambda_curv: float = 1e-2,
) -> FrozenHyperTransport:
    """Phase 1 (uses plan_key ONLY): adapt controls and freeze the transport plan.

    Jointly adapts anisotropic Matrix SL controls C_k, trains drift + curl-gauge
    fields via detached zero-BPTT Log-Variance + Curvature loss with Adam, and
    freezes the partial WFR birth-death cloning schedule.
    """
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    k_p, k_loop = jax.random.split(plan_key)
    target_vg = _get_target_vg(target_log_prob)
    betas = jnp.linspace(0.0, 1.0, k_steps + 1, dtype=dtype) ** 1.5
    dts = jnp.full((k_steps,), 1.0 / k_steps, dtype=dtype)
    eye = jnp.eye(dim, dtype=dtype)

    params = init_ctrl_params(
        k_p, k_steps, dim, hidden=hidden, curl_rank=curl_rank, dtype=dtype
    )
    m_adam = jax.tree.map(jnp.zeros_like, params)
    v_adam = jax.tree.map(jnp.zeros_like, params)
    adam_step = 0

    plan = FrozenHyperTransport(
        mu0=jnp.zeros((dim,), dtype=dtype),
        L0=eye * base_scale,
        L0_inv=eye * (1.0 / base_scale),
        log_det_L0=jnp.asarray(dim * jnp.log(base_scale), dtype=dtype),
        base_df=base_df,
        use_gaussian_base=use_gaussian_base,
        levy_alpha=levy_alpha,
        tau_cap=tau_cap,
        tame_kappa=tame_kappa,
        betas=betas,
        dts=dts,
        Ls=jnp.broadcast_to(eye * base_scale, (k_steps, dim, dim)),
        L_invs=jnp.broadcast_to(eye * (1.0 / base_scale), (k_steps, dim, dim)),
        mus=jnp.zeros((k_steps, dim), dtype=dtype),
        wfr_lambdas=jnp.zeros((k_steps,), dtype=dtype),
        curl_scale=jnp.asarray(1.0 if use_curl else 0.0, dtype=dtype),
        ctrl_params=params,
    )

    boosts = jnp.linspace(1.12, 1.0, k_steps, dtype=dtype)
    iter_keys = jax.random.split(k_loop, n_plan_iters)

    for it in range(n_plan_iters):
        out = _run_bridge_scan_jit(target_vg, plan, iter_keys[it], n_plan_particles, True)
        trace = jax.lax.stop_gradient(out["aux"])
        x_nexts, ess_fracs, log_w_pres = trace[1], trace[7], trace[8]

        # 1. Update anisotropic Matrix SL controls C_k along the bridge
        if use_matrix_sl:
            mus_next, Ls_next, Linvs_next = _adapt_all_covs(
                x_nexts, log_w_pres, boosts, plan.mus, plan.Ls
            )
        else:
            mus_next, Ls_next, Linvs_next = plan.mus, plan.Ls, plan.L_invs

        # 2. Freeze partial WFR cloning wherever pilot ESS drops below threshold (never on last step)
        if use_wfr:
            wfr_lams = (
                jnp.where(ess_fracs < wfr_ess_thresh, wfr_strength, 0.0)
                .astype(dtype)
                .at[-1]
                .set(0.0)
            )
        else:
            wfr_lams = jnp.zeros((k_steps,), dtype=dtype)

        # 3. 4 cheap zero-BPTT Adam updates on drift + curl-gauge parameters
        params = plan.ctrl_params
        for _ in range(4):
            adam_step += 1
            grads = _grad_lv_curv_loss_jit(
                params, trace, plan, k_steps, use_wfr, lambda_curv
            )
            grads = jax.tree.map(
                lambda g: jnp.where(jnp.isfinite(g), jnp.clip(g, -5.0, 5.0), 0.0),
                grads,
            )
            m_adam = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m_adam, grads)
            v_adam = jax.tree.map(lambda v, g: 0.99 * v + 0.01 * (g * g), v_adam, grads)
            bc1 = 1.0 - 0.9**adam_step
            bc2 = 1.0 - 0.99**adam_step
            params = jax.tree.map(
                lambda p, m, v: p - lr * (m / bc1) / (jnp.sqrt(v / bc2) + 1e-8),
                params,
                m_adam,
                v_adam,
            )

        plan = FrozenHyperTransport(
            mu0=plan.mu0,
            L0=plan.L0,
            L0_inv=plan.L0_inv,
            log_det_L0=plan.log_det_L0,
            base_df=plan.base_df,
            use_gaussian_base=plan.use_gaussian_base,
            levy_alpha=plan.levy_alpha,
            tau_cap=plan.tau_cap,
            tame_kappa=plan.tame_kappa,
            betas=plan.betas,
            dts=plan.dts,
            Ls=Ls_next,
            L_invs=Linvs_next,
            mus=mus_next,
            wfr_lambdas=wfr_lams,
            curl_scale=plan.curl_scale,
            ctrl_params=params,
        )

    return plan


def execute_hypertransport(
    target_log_prob: Callable[[jax.Array], jax.Array],
    plan: FrozenHyperTransport,
    exec_key: jax.Array,
    n_particles: int = 1024,
) -> tuple[jax.Array, jax.Array, float, dict[str, float]]:
    """Phase 2 (uses exec_key ONLY): strictly frozen Tier 2 execution.

    Guarantees E[exp(log_z_hat)] == Z for every finite n_particles.
    """
    target_vg = _get_target_vg(target_log_prob)
    out = _run_bridge_scan_jit(target_vg, plan, exec_key, n_particles, False)
    log_w_norm = out["log_w_norm"]
    ess = float(1.0 / jnp.sum(jnp.exp(2.0 * log_w_norm)))
    return (
        out["draws"],
        log_w_norm,
        float(out["log_z_hat"]),
        {
            "ess": ess,
            "ess_ratio": ess / float(n_particles),
            "min_step_ess_ratio": float(jnp.min(out["aux"])),
            "n_wfr_clones": float(jnp.sum(plan.wfr_lambdas > 0.0)),
        },
    )
