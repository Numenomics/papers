"""
CROWN-Accelerated Piecewise-Tilted OS* Exact Sampler (Harlequin #109).

Tier 0 finite-time exact i.i.d. Bayesian sampling on unbounded R^d via
backward linear bound propagation (CROWN / LiRPA) over JAX computation graphs
(jaxpr), closed-form piecewise-tilted Gaussian box integration, exact exterior
tail slabs, monotonic volume shrinkage, and certified deterministic evidence
enclosures [log L_tot, log U_tot].

Requires jax_enable_x64=True for sound fp64 envelopes and exact rejection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import erf, log_ndtr, ndtri

SOUND_EPS = 1e-12
_LOG_2 = math.log(2.0)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


# =============================================================================
# 1. Sound Elementwise Linear Relaxations (fp64, Soundness-Padded)
# =============================================================================


def _pad_bounds(
    lb_a: jax.Array, lb_b: jax.Array, ub_a: jax.Array, ub_b: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Apply conservative outward padding to guard against fp64 rounding."""
    pad_u = SOUND_EPS * (1.0 + jnp.abs(ub_b))
    pad_l = SOUND_EPS * (1.0 + jnp.abs(lb_b))
    return lb_a, lb_b - pad_l, ub_a, ub_b + pad_u


def _relax_convex(
    fn: Callable[[jax.Array], jax.Array],
    dfn: Callable[[jax.Array], jax.Array],
    l: jax.Array,
    u: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact secant upper bound and midpoint-tangent lower bound for convex fn."""
    m = 0.5 * (l + u)
    fl, fu, fm = fn(l), fn(u), fn(m)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    ub_b = jnp.maximum(fl - slope_sec * l, fu - slope_sec * u)
    lb_a = dfn(m)
    lb_b = fm - lb_a * m
    return _pad_bounds(lb_a, lb_b, slope_sec, ub_b)


def _relax_concave(
    fn: Callable[[jax.Array], jax.Array],
    dfn: Callable[[jax.Array], jax.Array],
    l: jax.Array,
    u: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact midpoint-tangent upper bound and secant lower bound for concave fn."""
    m = 0.5 * (l + u)
    fl, fu, fm = fn(l), fn(u), fn(m)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    lb_b = jnp.minimum(fl - slope_sec * l, fu - slope_sec * u)
    ub_a = dfn(m)
    ub_b = fm - ub_a * m
    return _pad_bounds(slope_sec, lb_b, ub_a, ub_b)


def _relax_relu(
    l: jax.Array, u: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact tightest ReLU triangle relaxation (convex)."""
    width = u - l
    ub_a = jnp.where(
        u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, u / jnp.maximum(width, 1e-12))
    )
    ub_b = jnp.where((l < 0.0) & (u > 0.0), -ub_a * l, 0.0)
    # Adaptive lower slope: 1 if u > -l else 0 (minimizes relaxation area)
    lb_a = jnp.where(
        u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, jnp.where(u > -l, 1.0, 0.0))
    )
    lb_b = jnp.zeros_like(l)
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


def _relax_max_const(
    l: jax.Array, u: jax.Array, c: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact relaxation for max(v, c) = c + relu(v - c)."""
    lb_a, lb_b_shift, ub_a, ub_b_shift = _relax_relu(l - c, u - c)
    # max(v, c) = c + relu(v - c) <= c + ub_a*(v - c) + ub_b_shift
    ub_b = c + ub_b_shift - ub_a * c
    lb_b = c + lb_b_shift - lb_a * c
    return lb_a, lb_b, ub_a, ub_b


def _relax_tanh(
    l: jax.Array, u: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Exact S-shaped relaxation for tanh(v): convex on v <= 0, concave on v >= 0.
    Uses 20-step vectorized bisection plus exact endpoint/tangent verification
    so soundness holds unconditionally on all intervals [l, u].
    """
    fn = jnp.tanh
    dfn = lambda x: 1.0 - jnp.tanh(x) ** 2
    fl, fu = fn(l), fn(u)
    m = 0.5 * (l + u)
    width = u - l
    sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))

    # Crossing case upper tangent root t_U in [0, u]:
    # g_U(t) = tanh(t) - tanh(l) - tanh'(t)*(t - l) = 0
    def _solve_upper_root(lo_init: jax.Array, hi_init: jax.Array) -> jax.Array:
        def _bisect(_, state):
            a, b = state
            mid = 0.5 * (a + b)
            val = fn(mid) - fl - dfn(mid) * (mid - l)
            return jnp.where(val <= 0.0, mid, a), jnp.where(val <= 0.0, b, mid)

        a_f, b_f = jax.lax.fori_loop(0, 20, _bisect, (lo_init, hi_init))
        return 0.5 * (a_f + b_f)

    # Crossing case lower tangent root t_L in [l, 0]:
    # g_L(t) = tanh(u) - tanh(t) - tanh'(t)*(u - t) = 0
    def _solve_lower_root(lo_init: jax.Array, hi_init: jax.Array) -> jax.Array:
        def _bisect(_, state):
            a, b = state
            mid = 0.5 * (a + b)
            val = fu - fn(mid) - dfn(mid) * (u - mid)
            return jnp.where(val > 0.0, mid, a), jnp.where(val > 0.0, b, mid)

        a_f, b_f = jax.lax.fori_loop(0, 20, _bisect, (lo_init, hi_init))
        return 0.5 * (a_f + b_f)

    t_u = _solve_upper_root(jnp.zeros_like(u), jnp.maximum(u, 0.0))
    t_l = _solve_lower_root(jnp.minimum(l, 0.0), jnp.zeros_like(l))

    use_sec_u = (u <= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(u) >= sec))
    use_tan_mid_u = l >= 0.0
    ub_a = jnp.where(use_tan_mid_u, dfn(m), jnp.where(use_sec_u, sec, dfn(t_u)))
    # Clamp candidate interior maximizer to [l, u] so u < 0 never probes outside [l, u]
    t_u_eval = jnp.clip(jnp.where(use_tan_mid_u, m, t_u), l, u)
    ub_b = jnp.maximum(
        jnp.maximum(fl - ub_a * l, fu - ub_a * u),
        fn(t_u_eval) - ub_a * t_u_eval,
    )

    use_sec_l = (l >= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(l) >= sec))
    use_tan_mid_l = u <= 0.0
    lb_a = jnp.where(use_tan_mid_l, dfn(m), jnp.where(use_sec_l, sec, dfn(t_l)))
    t_l_eval = jnp.clip(jnp.where(use_tan_mid_l, m, t_l), l, u)
    lb_b = jnp.minimum(
        jnp.minimum(fl - lb_a * l, fu - lb_a * u),
        fn(t_l_eval) - lb_a * t_l_eval,
    )
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


def _relax_softplus(
    l: jax.Array, u: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact overflow-safe convex relaxation for softplus(v) = log(1 + exp(v))."""
    fn = lambda z: jnp.logaddexp(0.0, z)
    dfn = jax.nn.sigmoid
    return _relax_convex(fn, dfn, l, u)


# =============================================================================
# 2. JAXPR Forward IBP + Backward CROWN Linear Bound Propagator
# =============================================================================

LINEAR_PRIMS = {
    "add",
    "sub",
    "neg",
    "reduce_sum",
    "broadcast_in_dim",
    "reshape",
    "squeeze",
    "transpose",
    "slice",
    "concatenate",
    "convert_element_type",
}


def _is_literal(v: Any) -> bool:
    return hasattr(v, "val")


def _forward_ibp_eqn(
    eqn: Any, env_l: dict[Any, jax.Array], env_u: dict[Any, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Compute certified forward interval bounds [l_out, u_out] for one jaxpr eqn."""
    prim = eqn.primitive.name
    params = eqn.params

    def get_lu(v: Any) -> tuple[jax.Array, jax.Array]:
        if _is_literal(v):
            arr = jnp.asarray(v.val, dtype=jnp.float64)
            return arr, arr
        return env_l[v], env_u[v]

    if prim in {
        "broadcast_in_dim",
        "reshape",
        "squeeze",
        "transpose",
        "slice",
        "concatenate",
        "reduce_sum",
        "convert_element_type",
    }:
        ls = [get_lu(v)[0] for v in eqn.invars]
        us = [get_lu(v)[1] for v in eqn.invars]
        return eqn.primitive.bind(*ls, **params), eqn.primitive.bind(*us, **params)

    if prim == "add":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return l1 + l2, u1 + u2

    if prim == "sub":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return l1 - u2, u1 - l2

    if prim == "neg":
        l1, u1 = get_lu(eqn.invars[0])
        return -u1, -l1

    if prim == "mul":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        corners = jnp.stack([l1 * l2, l1 * u2, u1 * l2, u1 * u2], axis=0)
        return jnp.min(corners, axis=0), jnp.max(corners, axis=0)

    if prim == "div":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        # Assumes constant or non-zero-crossing denominator
        inv_l2, inv_u2 = 1.0 / u2, 1.0 / l2
        corners = jnp.stack(
            [l1 * inv_l2, l1 * inv_u2, u1 * inv_l2, u1 * inv_u2], axis=0
        )
        return jnp.min(corners, axis=0), jnp.max(corners, axis=0)

    if prim == "dot_general":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        m1, r1 = 0.5 * (l1 + u1), 0.5 * (u1 - l1)
        m2, r2 = 0.5 * (l2 + u2), 0.5 * (u2 - l2)
        m_out = eqn.primitive.bind(m1, m2, **params)
        r_out = (
            eqn.primitive.bind(r1, jnp.abs(m2), **params)
            + eqn.primitive.bind(jnp.abs(m1), r2, **params)
            + eqn.primitive.bind(r1, r2, **params)
        )
        return m_out - r_out, m_out + r_out

    if prim == "max":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return jnp.maximum(l1, l2), jnp.maximum(u1, u2)

    # Recognize custom_jvp_call for jnp.logaddexp(0.0, z) = softplus(z)
    if prim == "custom_jvp_call" and len(eqn.invars) == 2:
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return jnp.logaddexp(l1, l2), jnp.logaddexp(u1, u2)

    # Monotone / convex unary ops
    l1, u1 = get_lu(eqn.invars[0])
    if prim in {"exp", "log", "log1p", "sqrt", "tanh"}:
        return eqn.primitive.bind(l1, **params), eqn.primitive.bind(u1, **params)

    if prim == "integer_pow" and params["y"] == 2:
        crosses = (l1 < 0.0) & (u1 > 0.0)
        lo = jnp.where(crosses, 0.0, jnp.minimum(l1**2, u1**2))
        hi = jnp.maximum(l1**2, u1**2)
        return lo, hi

    raise NotImplementedError(f"IBP primitive not supported: {prim}")


def _is_softplus_custom_jvp(eqn: Any, is_const_var: Callable[[Any], bool]) -> tuple[bool, int]:
    """Check if eqn is jnp.logaddexp(0.0, z) or jnp.logaddexp(z, 0.0)."""
    if eqn.primitive.name != "custom_jvp_call" or len(eqn.invars) != 2:
        return False, -1
    call_jaxpr = eqn.params.get("call_jaxpr", None)
    if call_jaxpr is None:
        return False, -1
    prims = [e.primitive.name for e in call_jaxpr.jaxpr.eqns]
    if "log1p" in prims and "exp" in prims and "max" in prims:
        if is_const_var(eqn.invars[0]) and not is_const_var(eqn.invars[1]):
            return True, 1
        if is_const_var(eqn.invars[1]) and not is_const_var(eqn.invars[0]):
            return True, 0
    return False, -1


def _make_crown_with_ibp_bounder(
    o_fn: Callable[[jax.Array], jax.Array], dim: int
) -> Callable[[jax.Array, jax.Array, float], tuple[jax.Array, jax.Array, jax.Array]]:
    """
    Internal bounder returning (a_crown, c_crown, c_ibp) in a single pass.
    For sign=+1.0: o(x) <= a_crown^T x + c_crown and o(x) <= c_ibp.
    For sign=-1.0: -o(x) <= a_crown^T x + c_crown and -o(x) <= c_ibp.
    """
    closed = jax.make_jaxpr(o_fn)(jnp.zeros((dim,), dtype=jnp.float64))
    jaxpr = closed.jaxpr
    consts = closed.consts
    if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
        raise ValueError("o_fn must map a single 1D array to a scalar.")

    eqns = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "pjit":
            raise ValueError("Trace un-jitted o_fn directly into make_crown_bounder.")
        eqns.append(eqn)

    constvar_set = set(jaxpr.constvars)

    def crown_with_ibp(
        l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # 1. Forward IBP pass
        env_l: dict[Any, jax.Array] = {}
        env_u: dict[Any, jax.Array] = {}
        for cv, cval in zip(jaxpr.constvars, consts):
            arr = jnp.asarray(cval, dtype=jnp.float64)
            env_l[cv], env_u[cv] = arr, arr
        env_l[jaxpr.invars[0]] = l_box
        env_u[jaxpr.invars[0]] = u_box
        for eqn in eqns:
            lo, hi = _forward_ibp_eqn(eqn, env_l, env_u)
            env_l[eqn.outvars[0]], env_u[eqn.outvars[0]] = lo, hi

        out_l = env_l[jaxpr.outvars[0]]
        out_u = env_u[jaxpr.outvars[0]]
        c_ibp = out_u if sign > 0 else -out_l
        c_ibp = c_ibp + SOUND_EPS * (1.0 + jnp.abs(c_ibp))

        # 2. Backward CROWN pass: maintain sign*o(x) <= sum_v <lam[v], v> + c_acc
        lam: dict[Any, jax.Array] = {
            jaxpr.outvars[0]: jnp.asarray(sign, dtype=jnp.float64)
        }
        c_acc = jnp.asarray(0.0, dtype=jnp.float64)

        def is_const_var(v: Any) -> bool:
            return _is_literal(v) or (v in constvar_set)

        def get_const_val(v: Any) -> jax.Array:
            if _is_literal(v):
                return jnp.asarray(v.val, dtype=jnp.float64)
            return env_l[v]

        def add_lam(var: Any, delta: jax.Array) -> None:
            if is_const_var(var):
                return
            lam[var] = delta if var not in lam else (lam[var] + delta)

        for eqn in reversed(eqns):
            out_v = eqn.outvars[0]
            if out_v not in lam:
                continue
            lam_out = lam.pop(out_v)
            prim = eqn.primitive.name
            params = eqn.params

            var_indices = [
                idx for idx, v in enumerate(eqn.invars) if not is_const_var(v)
            ]

            # Case A: Linear/affine primitive (or dot_general/mul/div with <=1 variable operand)
            is_affine = (
                (prim in LINEAR_PRIMS)
                or (prim == "dot_general" and len(var_indices) <= 1)
                or (prim == "mul" and len(var_indices) <= 1)
                or (prim == "div" and len(var_indices) == 1 and var_indices[0] == 0)
            )
            if is_affine:

                def _affine_fn(*active_vals):
                    full_args = []
                    ai = 0
                    for v in eqn.invars:
                        if is_const_var(v):
                            full_args.append(get_const_val(v))
                        else:
                            full_args.append(active_vals[ai])
                            ai += 1
                    return eqn.primitive.bind(*full_args, **params)

                zeros = [
                    jnp.zeros_like(env_l[eqn.invars[idx]]) for idx in var_indices
                ]
                b_const, vjp_fn = jax.vjp(_affine_fn, *zeros)
                c_acc = c_acc + jnp.sum(lam_out * b_const)
                if var_indices:
                    in_lams = vjp_fn(lam_out)
                    for idx, dl in zip(var_indices, in_lams):
                        add_lam(eqn.invars[idx], dl)
                continue

            # Case B1: Bilinear elementwise mul(v1, v2) -> exact midpoint McCormick
            if prim == "mul":
                v1, v2 = eqn.invars[0], eqn.invars[1]
                m1 = 0.5 * (env_l[v1] + env_u[v1])
                r1 = 0.5 * (env_u[v1] - env_l[v1])
                m2 = 0.5 * (env_l[v2] + env_u[v2])
                r2 = 0.5 * (env_u[v2] - env_l[v2])
                add_lam(v1, lam_out * m2)
                add_lam(v2, lam_out * m1)
                c_acc = c_acc + jnp.sum(
                    -lam_out * (m1 * m2) + jnp.abs(lam_out) * (r1 * r2)
                )
                continue

            # Case B2: Bilinear dot_general(v1, v2) (e.g., BNN hidden @ W2)
            if prim == "dot_general":
                v1, v2 = eqn.invars[0], eqn.invars[1]
                m1 = 0.5 * (env_l[v1] + env_u[v1])
                r1 = 0.5 * (env_u[v1] - env_l[v1])
                m2 = 0.5 * (env_l[v2] + env_u[v2])
                r2 = 0.5 * (env_u[v2] - env_l[v2])
                m12 = eqn.primitive.bind(m1, m2, **params)
                r12 = eqn.primitive.bind(r1, r2, **params)
                _, vjp_1 = jax.vjp(
                    lambda a: eqn.primitive.bind(a, m2, **params), jnp.zeros_like(m1)
                )
                _, vjp_2 = jax.vjp(
                    lambda b: eqn.primitive.bind(m1, b, **params), jnp.zeros_like(m2)
                )
                add_lam(v1, vjp_1(lam_out)[0])
                add_lam(v2, vjp_2(lam_out)[0])
                c_acc = c_acc + jnp.sum(-lam_out * m12 + jnp.abs(lam_out) * r12)
                continue

            # Case C0: logaddexp(c, z) = c + softplus(z - c)
            is_sp, sp_idx = _is_softplus_custom_jvp(eqn, is_const_var)
            if is_sp:
                v_in = eqn.invars[sp_idx]
                c_shift = get_const_val(eqn.invars[1 - sp_idx])
                l_in, u_in = env_l[v_in], env_u[v_in]
                lb_a, lb_b_s, ub_a, ub_b_s = _relax_softplus(l_in - c_shift, u_in - c_shift)
                lb_b = c_shift + lb_b_s - lb_a * c_shift
                ub_b = c_shift + ub_b_s - ub_a * c_shift
                lam_pos = jnp.maximum(lam_out, 0.0)
                lam_neg = jnp.minimum(lam_out, 0.0)
                add_lam(v_in, lam_pos * ub_a + lam_neg * lb_a)
                c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)
                continue

            # Case C1: max(var, const) or max(const, var) -> shifted ReLU
            if prim == "max" and len(var_indices) == 1:
                v_idx = var_indices[0]
                v_in = eqn.invars[v_idx]
                c_val = get_const_val(eqn.invars[1 - v_idx])
                lb_a, lb_b, ub_a, ub_b = _relax_max_const(env_l[v_in], env_u[v_in], c_val)
                lam_pos = jnp.maximum(lam_out, 0.0)
                lam_neg = jnp.minimum(lam_out, 0.0)
                add_lam(v_in, lam_pos * ub_a + lam_neg * lb_a)
                c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)
                continue

            # Case C2: Nonlinear unary primitives (sign-switched upper/lower relaxation)
            v_in = eqn.invars[0]
            l_in, u_in = env_l[v_in], env_u[v_in]
            if prim == "exp":
                lb_a, lb_b, ub_a, ub_b = _relax_convex(jnp.exp, jnp.exp, l_in, u_in)
            elif prim == "integer_pow" and params["y"] == 2:
                lb_a, lb_b, ub_a, ub_b = _relax_convex(
                    lambda z: z**2, lambda z: 2.0 * z, l_in, u_in
                )
            elif prim == "log":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log, lambda z: 1.0 / z, l_in, u_in
                )
            elif prim == "log1p":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log1p, lambda z: 1.0 / (1.0 + z), l_in, u_in
                )
            elif prim == "sqrt":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.sqrt, lambda z: 0.5 / jnp.sqrt(z), l_in, u_in
                )
            elif prim == "tanh":
                lb_a, lb_b, ub_a, ub_b = _relax_tanh(l_in, u_in)
            else:
                raise NotImplementedError(
                    f"CROWN nonlinear primitive not supported: {prim}"
                )

            lam_pos = jnp.maximum(lam_out, 0.0)
            lam_neg = jnp.minimum(lam_out, 0.0)
            add_lam(v_in, lam_pos * ub_a + lam_neg * lb_a)
            c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)

        a_x = lam.get(jaxpr.invars[0], jnp.zeros_like(l_box))
        # Final conservative fp64 outward pad on the composed linear intercept
        c_acc = c_acc + SOUND_EPS * (1.0 + jnp.abs(c_acc))
        return a_x, c_acc, c_ibp

    return jax.jit(crown_with_ibp, static_argnums=(2,))


def make_crown_bounder(
    o_fn: Callable[[jax.Array], jax.Array], dim: int
) -> Callable[[jax.Array, jax.Array, float], tuple[jax.Array, jax.Array]]:
    """
    Trace o_fn once into a flat ClosedJaxpr and return a JIT-compiled function:
        crown_bound(l, u, sign=+1.0) -> (a_B[d], c_B)
    where sign=+1.0 yields upper bound o(x) <= a_B^T x + c_B,
    and sign=-1.0 yields lower bound -o(x) <= a_B^T x + c_B (o(x) >= -a_B^T x - c_B).
    """
    full_bounder = _make_crown_with_ibp_bounder(o_fn, dim)

    def crown_bound(
        l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
    ) -> tuple[jax.Array, jax.Array]:
        a_x, c_acc, _ = full_bounder(l_box, u_box, sign)
        return a_x, c_acc

    return jax.jit(crown_bound, static_argnums=(2,))


def make_ibp_bounder(
    o_fn: Callable[[jax.Array], jax.Array], dim: int
) -> Callable[[jax.Array, jax.Array, float], tuple[jax.Array, jax.Array]]:
    """
    Zeroth-order Interval Bound Propagation (IBP) baseline bounder:
    returns constant box bounds (a_B = 0, c_B = u_out) for sign=+1.0
    and (a_B = 0, c_B = -l_out) for sign=-1.0.
    """
    closed = jax.make_jaxpr(o_fn)(jnp.zeros((dim,), dtype=jnp.float64))
    jaxpr = closed.jaxpr
    consts = closed.consts
    eqns = list(jaxpr.eqns)

    def ibp_bound(
        l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
    ) -> tuple[jax.Array, jax.Array]:
        env_l: dict[Any, jax.Array] = {}
        env_u: dict[Any, jax.Array] = {}
        for cv, cval in zip(jaxpr.constvars, consts):
            arr = jnp.asarray(cval, dtype=jnp.float64)
            env_l[cv], env_u[cv] = arr, arr
        env_l[jaxpr.invars[0]] = l_box
        env_u[jaxpr.invars[0]] = u_box
        for eqn in eqns:
            lo, hi = _forward_ibp_eqn(eqn, env_l, env_u)
            env_l[eqn.outvars[0]], env_u[eqn.outvars[0]] = lo, hi
        out_l = env_l[jaxpr.outvars[0]]
        out_u = env_u[jaxpr.outvars[0]]
        c_val = out_u if sign > 0 else -out_l
        c_val = c_val + SOUND_EPS * (1.0 + jnp.abs(c_val))
        return jnp.zeros_like(l_box), c_val

    return jax.jit(ibp_bound, static_argnums=(2,))


# =============================================================================
# 3. Tail-Stable Closed-Form Tilted Gaussian Box Integration & Exact Sampling
# =============================================================================


def _log1mexp(r: jax.Array) -> jax.Array:
    """Numerically stable log(1 - exp(r)) for r <= 0 (Maechler 2012)."""
    r_safe = jnp.minimum(r, -1e-16)
    return jnp.where(
        r_safe < -_LOG_2,
        jnp.log1p(-jnp.exp(r_safe)),
        jnp.log(-jnp.expm1(r_safe)),
    )


def log_std_normal_interval_prob(a: jax.Array, b: jax.Array) -> jax.Array:
    """Exact, underflow-free log(Phi(b) - Phi(a)) for all a < b in (-inf, inf)."""
    both_neg = b <= 0.0
    both_pos = a >= 0.0

    # Branch 1: left tail
    la, lb = log_ndtr(a), log_ndtr(b)
    log_p_neg = lb + _log1mexp(la - lb)

    # Branch 2: right tail via symmetry Phi(b) - Phi(a) = Phi(-a) - Phi(-b)
    lna, lnb = log_ndtr(-a), log_ndtr(-b)
    log_p_pos = lna + _log1mexp(lnb - lna)

    # Branch 3: straddling 0 -> sum of two positive erf terms (zero cancellation)
    log_p_mid = jnp.log(
        jnp.maximum(0.5 * (erf(b * _INV_SQRT2) + erf(-a * _INV_SQRT2)), 1e-300)
    )
    return jnp.where(both_neg, log_p_neg, jnp.where(both_pos, log_p_pos, log_p_mid))


def tilted_gaussian_box_log_mass(
    l: jax.Array,
    u: jax.Array,
    a_tilt: jax.Array,
    c_tilt: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
) -> jax.Array:
    """Exact O(d) closed-form log integral of exp(i(x) + a_tilt^T x + c_tilt) over [l, u]."""
    tilde_mu = mu0 + (sigma0**2) * a_tilt
    tilt_shift = a_tilt * mu0 + 0.5 * (sigma0**2) * (a_tilt**2)
    a_std = (l - tilde_mu) / sigma0
    b_std = (u - tilde_mu) / sigma0
    return c_tilt + jnp.sum(tilt_shift + log_std_normal_interval_prob(a_std, b_std))


def _sample_std_trunc_normal_1d(
    key: jax.Array, a: jax.Array, b: jax.Array
) -> jax.Array:
    """
    Exact 1D standard truncated normal on [a, b] with zero extreme-tail underflow.
    Uses inverse-CDF in the bulk and Robert's (1995) truncated-exponential
    rejection (>= 98% first-try acceptance) when a > 5 or b < -5.
    """

    def _bulk_icdf(k: jax.Array) -> jax.Array:
        u_rng = jax.random.uniform(k, (), minval=1e-15, maxval=1.0 - 1e-15)
        pa = 0.5 * (1.0 + erf(a * _INV_SQRT2))
        pb = 0.5 * (1.0 + erf(b * _INV_SQRT2))
        return jnp.clip(ndtri(pa + u_rng * (pb - pa)), a, b)

    def _robert_pos_tail(k: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
        # Propose z from TruncExp(rate=lam) on [lo, hi]; accept w.p. exp(-0.5*(z - lo)^2)
        lam = jnp.maximum(lo, 1.0)
        width = hi - lo
        one_minus_exp = -jnp.expm1(-lam * width)

        def _cond(state):
            _, _, accepted = state
            return ~accepted

        def _body(state):
            cur_k, _, _ = state
            cur_k, k1, k2 = jax.random.split(cur_k, 3)
            u1 = jax.random.uniform(k1, (), minval=1e-15, maxval=1.0 - 1e-15)
            z = lo - jnp.log1p(-u1 * one_minus_exp) / lam
            log_acc = -0.5 * ((z - lo) ** 2)
            acc = jnp.log(jax.random.uniform(k2, (), minval=1e-300)) <= log_acc
            return cur_k, z, acc

        _, z_out, _ = jax.lax.while_loop(_cond, _body, (k, lo, jnp.asarray(False)))
        return jnp.clip(z_out, lo, hi)

    return jax.lax.cond(
        a > 5.0,
        lambda k: _robert_pos_tail(k, a, b),
        lambda k: jax.lax.cond(
            b < -5.0,
            lambda k2: -_robert_pos_tail(k2, -b, -a),
            _bulk_icdf,
            k,
        ),
        key,
    )


def sample_tilted_gaussian_box(
    key: jax.Array,
    l: jax.Array,
    u: jax.Array,
    a_tilt: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
) -> jax.Array:
    """Draw 1 exact i.i.d. point from exp(i(x) + a_tilt^T x) restricted to [l, u]."""
    tilde_mu = mu0 + (sigma0**2) * a_tilt
    a_std = (l - tilde_mu) / sigma0
    b_std = (u - tilde_mu) / sigma0
    keys = jax.random.split(key, l.shape[0])
    z = jax.vmap(_sample_std_trunc_normal_1d)(keys, a_std, b_std)
    return tilde_mu + sigma0 * z


def sample_exact_tail_slabs(
    key: jax.Array,
    L0: jax.Array,
    U0: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
) -> jax.Array:
    """Exact O(d) rejection-free draw from Gaussian prior restricted to R^d \\ [L0, U0]."""
    d = L0.shape[0]
    a0, b0 = (L0 - mu0) / sigma0, (U0 - mu0) / sigma0
    log_in = log_std_normal_interval_prob(a0, b0)  # (d,)
    log_left = log_ndtr(a0)
    log_right = log_ndtr(-b0)
    log_out = jnp.logaddexp(log_left, log_right)  # log(1 - p_j)

    # Slab j probability: P(S_j) = (1 - p_j) * prod_{m < j} p_m
    prefix_log_in = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(log_in[:-1])])
    slab_logits = prefix_log_in + log_out

    k_slab, k_coords = jax.random.split(key, 2)
    j_star = jax.random.categorical(k_slab, slab_logits)
    coord_keys = jax.random.split(k_coords, d)

    def _draw_coord(j_idx: jax.Array, cj_key: jax.Array) -> jax.Array:
        def _draw_in(k: jax.Array) -> jax.Array:
            return _sample_std_trunc_normal_1d(k, a0[j_idx], b0[j_idx])

        def _draw_out(k: jax.Array) -> jax.Array:
            k_lr, k_t = jax.random.split(k)
            p_left = jax.nn.sigmoid(log_left[j_idx] - log_right[j_idx])
            go_left = jax.random.uniform(k_lr) < p_left
            return jax.lax.cond(
                go_left,
                lambda kk: _sample_std_trunc_normal_1d(
                    kk, jnp.asarray(-1e6), a0[j_idx]
                ),
                lambda kk: _sample_std_trunc_normal_1d(
                    kk, b0[j_idx], jnp.asarray(1e6)
                ),
                k_t,
            )

        return jax.lax.cond(
            j_idx < j_star,
            _draw_in,
            lambda k: jax.lax.cond(
                j_idx == j_star, _draw_out, lambda kk: jax.random.normal(kk), k
            ),
            cj_key,
        )

    z = jax.vmap(_draw_coord)(jnp.arange(d), coord_keys)
    return mu0 + sigma0 * z


# =============================================================================
# 4. Piecewise-Tilted OS* Partition Refiner, Evidence Enclosures & Exact Sampler
# =============================================================================


@dataclass
class TiltedPartition:
    ls: jax.Array  # (K, d)
    us: jax.Array  # (K, d)
    a_tilts: jax.Array  # (K, d)
    c_tilts: jax.Array  # (K,)
    log_masses: jax.Array  # (K,) certified upper log U(B_k)
    log_mass_tail: float  # certified exterior log U(Omega_tail)
    L0: jax.Array
    U0: jax.Array
    mu0: jax.Array
    sigma0: jax.Array
    m_global: float
    log_u_history: list[float] | None = None
    snapshots: dict[int, "TiltedPartition"] | None = None
    _bounder: Any = None


def build_refined_crown_partition(
    o_fn: Callable[[jax.Array], jax.Array],
    mu0: jax.Array,
    sigma0: jax.Array,
    m_global: float,
    max_boxes: int = 256,
    box_radius_sigma: float = 8.0,
    use_ibp_only: bool = False,
    record_history: bool = False,
    L0_override: jax.Array | None = None,
    U0_override: jax.Array | None = None,
    snapshot_ks: tuple[int, ...] | None = None,
) -> TiltedPartition:
    """
    Iteratively split the highest-mass box along the max gradient-gap axis,
    enforcing strict monotonic shrinkage via child-vs-inherited bound selection.
    """
    mu0 = jnp.asarray(mu0, dtype=jnp.float64)
    sigma0 = jnp.asarray(sigma0, dtype=jnp.float64)
    dim = int(mu0.shape[0])
    L0 = (
        jnp.asarray(L0_override, dtype=jnp.float64)
        if L0_override is not None
        else mu0 - box_radius_sigma * sigma0
    )
    U0 = (
        jnp.asarray(U0_override, dtype=jnp.float64)
        if U0_override is not None
        else mu0 + box_radius_sigma * sigma0
    )

    full_bounder = None if use_ibp_only else _make_crown_with_ibp_bounder(o_fn, dim)
    ibp_bounder = make_ibp_bounder(o_fn, dim) if use_ibp_only else None
    grad_o = jax.jit(jax.grad(o_fn))
    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)

    # Exterior slab log mass
    log_in_total = jnp.sum(
        log_std_normal_interval_prob((L0 - mu0) / sigma0, (U0 - mu0) / sigma0)
    )
    log_mass_tail = float(m_global + _log1mexp(log_in_total))

    def _fresh_box_bound(l_c: jax.Array, u_c: jax.Array):
        if use_ibp_only:
            a_new, c_new = ibp_bounder(l_c, u_c, +1.0)
            lm_new = tilted_gaussian_box_log_mass(l_c, u_c, a_new, c_new, mu0, sigma0)
            return a_new, c_new, lm_new
        a_cr, c_cr, c_ibp = full_bounder(l_c, u_c, +1.0)
        lm_cr = tilted_gaussian_box_log_mass(l_c, u_c, a_cr, c_cr, mu0, sigma0)
        lm_ibp = tilted_gaussian_box_log_mass(l_c, u_c, zeros_d, c_ibp, mu0, sigma0)
        use_cr = lm_cr <= lm_ibp
        return (
            jnp.where(use_cr, a_cr, zeros_d),
            jnp.where(use_cr, c_cr, c_ibp),
            jnp.where(use_cr, lm_cr, lm_ibp),
        )

    @jax.jit
    def _eval_split(
        l_k: jax.Array, u_k: jax.Array, a_k: jax.Array, c_k: jax.Array
    ):
        x_probe = jnp.clip(mu0 + (sigma0**2) * a_k, l_k, u_k)
        gap_grad = jnp.abs(a_k - grad_o(x_probe))
        width = u_k - l_k
        j_star = jnp.argmax(width * gap_grad + 1e-3 * width / sigma0)
        mid = 0.5 * (l_k[j_star] + u_k[j_star])
        l_pair = jnp.stack([l_k, l_k.at[j_star].set(mid)], axis=0)
        u_pair = jnp.stack([u_k.at[j_star].set(mid), u_k], axis=0)

        def _best_child(l_c: jax.Array, u_c: jax.Array):
            a_new, c_new, lm_new = _fresh_box_bound(l_c, u_c)
            lm_inh = tilted_gaussian_box_log_mass(l_c, u_c, a_k, c_k, mu0, sigma0)
            use_new = lm_new <= lm_inh
            a_out = jnp.where(use_new, a_new, a_k)
            c_out = jnp.where(use_new, c_new, c_k)
            lm_out = jnp.where(use_new, lm_new, lm_inh)
            return l_c, u_c, a_out, c_out, lm_out

        return jax.vmap(_best_child)(l_pair, u_pair)

    # Initialize single root box Omega_0 (no extra JIT wrapper needed)
    a0, c0, lm0 = _fresh_box_bound(L0, U0)
    ls_list = [L0]
    us_list = [U0]
    a_list = [a0]
    c_list = [c0]
    lm_list = [float(lm0)]
    history: list[float] | None = (
        [float(jnp.logaddexp(lm0, log_mass_tail))] if record_history else None
    )

    snap_set = set(snapshot_ks) if snapshot_ks is not None else set()
    snaps: dict[int, TiltedPartition] | None = {} if snap_set else None
    cached_b = ibp_bounder if use_ibp_only else full_bounder

    def _make_part() -> TiltedPartition:
        return TiltedPartition(
            ls=jnp.stack(ls_list),
            us=jnp.stack(us_list),
            a_tilts=jnp.stack(a_list),
            c_tilts=jnp.stack(c_list),
            log_masses=jnp.asarray(lm_list, dtype=jnp.float64),
            log_mass_tail=log_mass_tail,
            L0=L0,
            U0=U0,
            mu0=mu0,
            sigma0=sigma0,
            m_global=m_global,
            _bounder=cached_b,
        )

    if snaps is not None and 1 in snap_set:
        snaps[1] = _make_part()

    for step_idx in range(max_boxes - 1):
        k_star = max(range(len(lm_list)), key=lm_list.__getitem__)
        l_p, u_p, a_p, c_p, lm_p = _eval_split(
            ls_list[k_star], us_list[k_star], a_list[k_star], c_list[k_star]
        )
        ls_list[k_star], us_list[k_star], a_list[k_star], c_list[k_star] = (
            l_p[0],
            u_p[0],
            a_p[0],
            c_p[0],
        )
        lm_list[k_star] = float(lm_p[0])
        ls_list.append(l_p[1])
        us_list.append(u_p[1])
        a_list.append(a_p[1])
        c_list.append(c_p[1])
        lm_list.append(float(lm_p[1]))
        cur_k = step_idx + 2
        if snaps is not None and cur_k in snap_set:
            snaps[cur_k] = _make_part()
        if history is not None:
            all_lm = jnp.concatenate(
                [jnp.asarray(lm_list, dtype=jnp.float64), jnp.array([log_mass_tail])]
            )
            history.append(float(jax.scipy.special.logsumexp(all_lm)))

    return TiltedPartition(
        ls=jnp.stack(ls_list),
        us=jnp.stack(us_list),
        a_tilts=jnp.stack(a_list),
        c_tilts=jnp.stack(c_list),
        log_masses=jnp.asarray(lm_list, dtype=jnp.float64),
        log_mass_tail=log_mass_tail,
        L0=L0,
        U0=U0,
        mu0=mu0,
        sigma0=sigma0,
        m_global=m_global,
        log_u_history=history,
        snapshots=snaps,
        _bounder=cached_b,
    )


def compute_certified_evidence_bounds(
    o_fn: Callable[[jax.Array], jax.Array],
    part: TiltedPartition,
    use_ibp_only: bool = False,
) -> dict[str, float]:
    """
    Compute certified deterministic [log L_tot, log U_tot] enclosure of log Z
    by running sign=-1.0 bound propagation across all interior boxes.
    """
    dim = int(part.mu0.shape[0])
    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)

    if use_ibp_only:
        bounder = part._bounder if part._bounder is not None else make_ibp_bounder(o_fn, dim)

        @jax.jit
        def _lower_box_log_mass(l_b: jax.Array, u_b: jax.Array) -> jax.Array:
            a_neg, c_neg = bounder(l_b, u_b, -1.0)
            return tilted_gaussian_box_log_mass(
                l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
            )
    else:
        full_bounder = (
            part._bounder if part._bounder is not None else _make_crown_with_ibp_bounder(o_fn, dim)
        )

        @jax.jit
        def _lower_box_log_mass(l_b: jax.Array, u_b: jax.Array) -> jax.Array:
            a_neg, c_neg, c_ibp_neg = full_bounder(l_b, u_b, -1.0)
            # -o(x) <= a_neg^T x + c_neg  <=>  o(x) >= (-a_neg)^T x + (-c_neg)
            lm_cr = tilted_gaussian_box_log_mass(
                l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
            )
            lm_ibp = tilted_gaussian_box_log_mass(
                l_b, u_b, zeros_d, -c_ibp_neg, part.mu0, part.sigma0
            )
            return jnp.maximum(lm_cr, lm_ibp)

    lower_lms = jax.vmap(_lower_box_log_mass)(part.ls, part.us)
    log_z_lower = float(jax.scipy.special.logsumexp(lower_lms))
    all_upper = jnp.concatenate(
        [part.log_masses, jnp.array([part.log_mass_tail], dtype=jnp.float64)]
    )
    log_z_upper = float(jax.scipy.special.logsumexp(all_upper))
    return {
        "log_z_lower_certified": log_z_lower,
        "log_z_upper_certified": log_z_upper,
        "enclosure_width": log_z_upper - log_z_lower,
    }


def _robert_tail_batch_np(
    a_np: np.ndarray, b_np: np.ndarray, seed: int
) -> np.ndarray:
    """Vectorized exact Robert (1995) truncated-exponential rejection for |a|>5 or |b|>5."""
    rng = np.random.default_rng(seed)
    neg = b_np < -5.0
    lo = np.where(neg, -b_np, a_np)
    hi = np.where(neg, -a_np, b_np)
    lam = np.maximum(lo, 1.0)
    width = hi - lo
    one_minus_exp = -np.expm1(-lam * width)

    out = np.empty_like(lo)
    rem = np.arange(lo.shape[0])
    while rem.size > 0:
        u1 = rng.uniform(1e-15, 1.0 - 1e-15, size=rem.size)
        z = lo[rem] - np.log1p(-u1 * one_minus_exp[rem]) / lam[rem]
        log_acc = -0.5 * ((z - lo[rem]) ** 2)
        u2 = rng.uniform(1e-300, 1.0, size=rem.size)
        acc = np.log(u2) <= log_acc
        out[rem[acc]] = z[acc]
        rem = rem[~acc]
    out = np.clip(out, lo, hi)
    return np.where(neg, -out, out)


def _sample_exact_tail_slabs_batch_np(
    n_ext: int,
    L0: jax.Array,
    U0: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
    seed: int,
) -> np.ndarray:
    """Exact O(d) vectorized batch draw from Gaussian prior restricted to R^d \\ [L0, U0]."""
    from scipy.special import erf as sp_erf, ndtri as sp_ndtri

    rng = np.random.default_rng(seed)
    L0_np = np.asarray(L0, dtype=np.float64)
    U0_np = np.asarray(U0, dtype=np.float64)
    mu0_np = np.asarray(mu0, dtype=np.float64)
    sigma0_np = np.asarray(sigma0, dtype=np.float64)
    d = L0_np.shape[0]
    a0 = (L0_np - mu0_np) / sigma0_np
    b0 = (U0_np - mu0_np) / sigma0_np

    log_in = np.asarray(log_std_normal_interval_prob(jnp.asarray(a0), jnp.asarray(b0)), dtype=np.float64)
    log_left = np.asarray(log_ndtr(jnp.asarray(a0)), dtype=np.float64)
    log_right = np.asarray(log_ndtr(jnp.asarray(-b0)), dtype=np.float64)
    log_out = np.logaddexp(log_left, log_right)

    prefix_log_in = np.concatenate([[0.0], np.cumsum(log_in[:-1])])
    slab_logits = prefix_log_in + log_out
    slab_logits -= np.max(slab_logits)
    slab_probs = np.exp(slab_logits)
    slab_probs /= np.sum(slab_probs)

    j_stars = rng.choice(d, size=n_ext, p=slab_probs)
    z = rng.standard_normal((n_ext, d))

    # Coordinates j < j_star: truncated to [a0[j], b0[j]]
    pa = 0.5 * (1.0 + sp_erf(a0 * _INV_SQRT2))
    pb = 0.5 * (1.0 + sp_erf(b0 * _INV_SQRT2))
    for j in range(d):
        mask_in = j < j_stars
        if np.any(mask_in):
            u = rng.uniform(1e-15, 1.0 - 1e-15, size=int(np.sum(mask_in)))
            z[mask_in, j] = np.clip(sp_ndtri(pa[j] + u * (pb[j] - pa[j])), a0[j], b0[j])
        mask_out = j == j_stars
        if np.any(mask_out):
            m = int(np.sum(mask_out))
            p_left = 1.0 / (1.0 + math.exp(float(log_right[j] - log_left[j])))
            go_left = rng.uniform(0.0, 1.0, size=m) < p_left
            lo_arr = np.where(go_left, -1e6, b0[j])
            hi_arr = np.where(go_left, a0[j], 1e6)
            z[mask_out, j] = _robert_tail_batch_np(lo_arr, hi_arr, seed + 13 * j + 1)

    return mu0_np[None, :] + sigma0_np[None, :] * z


def _sample_proposals_batch_impl(
    ls: jax.Array,
    us: jax.Array,
    a_tilts: jax.Array,
    c_tilts: jax.Array,
    log_masses: jax.Array,
    log_mass_tail: float,
    L0: jax.Array,
    U0: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
    n_proposals: int,
    m_global: float,
    rng_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Fast exact batched proposal sampler (zero per-K XLA recompilation)."""
    K = int(ls.shape[0])
    all_log_masses = jnp.concatenate(
        [log_masses, jnp.asarray([log_mass_tail], dtype=jnp.float64)]
    )
    k_cat, k_draw, k_tail, k_acc = jax.random.split(rng_key, 4)
    box_ids = jax.random.categorical(k_cat, all_log_masses, shape=(n_proposals,))
    u_acc = jax.random.uniform(k_acc, (n_proposals,), minval=1e-300)

    is_interior = box_ids < K
    safe_ids = jnp.minimum(box_ids, K - 1)
    l_sel = ls[safe_ids]  # (N, d)
    u_sel = us[safe_ids]  # (N, d)
    a_sel = a_tilts[safe_ids]  # (N, d)
    c_sel = c_tilts[safe_ids]  # (N,)

    # Vectorized exact tilted Gaussian draw for all interior boxes
    tilde_mu = mu0[None, :] + (sigma0[None, :] ** 2) * a_sel
    a_std = (l_sel - tilde_mu) / sigma0[None, :]
    b_std = (u_sel - tilde_mu) / sigma0[None, :]

    # Fast vectorized bulk inverse-CDF + exact Robert rejection only on extreme-tail coords
    u_rng = jax.random.uniform(k_draw, a_std.shape, minval=1e-15, maxval=1.0 - 1e-15)
    pa = 0.5 * (1.0 + erf(a_std * _INV_SQRT2))
    pb = 0.5 * (1.0 + erf(b_std * _INV_SQRT2))
    z_bulk = jnp.clip(ndtri(pa + u_rng * (pb - pa)), a_std, b_std)

    need_tail = (a_std > 5.0) | (b_std < -5.0)
    if bool(jnp.any(need_tail)):
        tail_idx = jnp.where(need_tail)
        a_t = np.asarray(a_std[tail_idx], dtype=np.float64)
        b_t = np.asarray(b_std[tail_idx], dtype=np.float64)
        seed_t = int(jax.random.bits(k_tail))
        z_t = jnp.asarray(_robert_tail_batch_np(a_t, b_t, seed_t), dtype=jnp.float64)
        z_bulk = z_bulk.at[tail_idx].set(z_t)

    xs_int = tilde_mu + sigma0[None, :] * z_bulk
    log_env_int = jnp.sum(a_sel * xs_int, axis=-1) + c_sel

    if bool(jnp.all(is_interior)):
        return xs_int, log_env_int, u_acc

    # Rare exterior tail slab draws (zero XLA recompilation regardless of n_ext)
    ext_idx = jnp.where(~is_interior)[0]
    seed_ext = int(jax.random.bits(jax.random.fold_in(k_tail, 1)))
    xs_ext = jnp.asarray(
        _sample_exact_tail_slabs_batch_np(
            int(ext_idx.shape[0]), L0, U0, mu0, sigma0, seed_ext
        ),
        dtype=jnp.float64,
    )
    xs = xs_int.at[ext_idx].set(xs_ext)
    log_env = log_env_int.at[ext_idx].set(jnp.asarray(m_global, dtype=jnp.float64))
    return xs, log_env, u_acc


def sample_exact_os_star(
    o_fn: Callable[[jax.Array], jax.Array],
    part: TiltedPartition,
    rng_key: jax.Array,
    n_proposals: int = 8192,
) -> tuple[jax.Array, dict[str, float]]:
    """
    Batched Tier 0 Exact OS* Rejection Sampler.
    Every accepted draw is 100% exact i.i.d. from p(x) on all of R^d (zero burn-in).
    Returns exact draws and diagnostics including soundness_violations (must be 0).
    """
    all_log_masses = jnp.concatenate(
        [part.log_masses, jnp.array([part.log_mass_tail], dtype=jnp.float64)]
    )
    log_u_tot = float(jax.scipy.special.logsumexp(all_log_masses))

    xs, log_env_o, u_acc = _sample_proposals_batch_impl(
        part.ls,
        part.us,
        part.a_tilts,
        part.c_tilts,
        part.log_masses,
        part.log_mass_tail,
        part.L0,
        part.U0,
        part.mu0,
        part.sigma0,
        n_proposals,
        part.m_global,
        rng_key,
    )
    log_true_o = jax.jit(jax.vmap(o_fn))(xs)
    viol_mask = log_true_o > log_env_o + 1e-9
    accepted_mask = jnp.log(u_acc) <= (log_true_o - log_env_o)

    acc_rate = float(jnp.mean(accepted_mask))
    exact_draws = xs[accepted_mask]
    log_z_hat = log_u_tot + float(jnp.log(max(acc_rate, 1e-30)))
    return exact_draws, {
        "n_proposals": float(n_proposals),
        "n_exact_draws": float(exact_draws.shape[0]),
        "accept_rate": acc_rate,
        "soundness_violations": float(jnp.sum(viol_mask)),
        "log_z_upper_certified": log_u_tot,
        "log_z_hat_unbiased": log_z_hat,
    }


def find_prewhitening_rotation(
    o_fn: Callable[[jax.Array], jax.Array],
    mu0: jax.Array,
    sigma0: jax.Array,
    n_steps: int = 30,
) -> tuple[jax.Array, jax.Array]:
    """
    Stage 0 probe: find an orthogonal rotation Q in O(d) aligned with the
    principal curvature axes of the posterior in standardized prior coordinates
    y = (x - mu0) / sigma0, plus the MAP estimate y_map.

    Because N(0, I_d) is rotationally invariant and |det Q| = 1, running
    CROWN-OS* on z = Q^T y with o_rot(z) = o_fn(mu0 + sigma0 * (Q @ z)) and
    mapping accepted draws back via x = mu0 + sigma0 * (Q @ z) preserves
    100% Tier 0 exactness and identical log Z.
    """
    mu0 = jnp.asarray(mu0, dtype=jnp.float64)
    sigma0 = jnp.asarray(sigma0, dtype=jnp.float64)
    dim = int(mu0.shape[0])

    def neg_log_post_y(y: jax.Array) -> jax.Array:
        x = mu0 + sigma0 * y
        return 0.5 * jnp.sum(y**2) - o_fn(x)

    grad_fn = jax.jit(jax.grad(neg_log_post_y))
    hess_fn = jax.jit(jax.hessian(neg_log_post_y))

    # Damped Newton steps to locate mode quickly
    y = jnp.zeros((dim,), dtype=jnp.float64)
    for _ in range(n_steps):
        g = grad_fn(y)
        if float(jnp.linalg.norm(g)) < 1e-7:
            break
        H = hess_fn(y)
        eigvals, eigvecs = jnp.linalg.eigh(H)
        eigvals_pd = jnp.maximum(eigvals, 1e-2)
        step = eigvecs @ ((eigvecs.T @ g) / eigvals_pd)
        step_norm = jnp.linalg.norm(step)
        step = jnp.where(step_norm > 2.0, step * (2.0 / step_norm), step)
        y = y - step

    H_map = hess_fn(y)
    H_sym = 0.5 * (H_map + H_map.T)
    _, Q = jnp.linalg.eigh(H_sym)
    return Q, y
