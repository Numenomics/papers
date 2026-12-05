"""
CROWN-Accelerated Piecewise-Tilted OS* Exact Sampler.

Tier 0 finite-time exact i.i.d. Bayesian sampling on unbounded R^d via
backward linear bound propagation (CROWN / alpha-CROWN) over JAX computation
graphs (jaxpr), closed-form piecewise-tilted Gaussian box integration, exact
exterior tail slabs, variance-weighted splitting, monotonic volume shrinkage,
and certified deterministic evidence enclosures [log L_tot, log U_tot].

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
    alpha: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact secant upper bound and sound tangent lower bound at d* in [l, u] for convex fn."""
    m = 0.5 * (l + u)
    d_star = m if alpha is None else (l + jax.nn.sigmoid(alpha) * (u - l))
    fl, fu, fd = fn(l), fn(u), fn(d_star)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    ub_b = jnp.maximum(fl - slope_sec * l, fu - slope_sec * u)
    lb_a = dfn(d_star)
    lb_b = fd - lb_a * d_star
    return _pad_bounds(lb_a, lb_b, slope_sec, ub_b)


def _relax_concave(
    fn: Callable[[jax.Array], jax.Array],
    dfn: Callable[[jax.Array], jax.Array],
    l: jax.Array,
    u: jax.Array,
    alpha: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact sound tangent upper bound at d* in [l, u] and secant lower bound for concave fn."""
    m = 0.5 * (l + u)
    d_star = m if alpha is None else (l + jax.nn.sigmoid(alpha) * (u - l))
    fl, fu, fd = fn(l), fn(u), fn(d_star)
    width = u - l
    slope_sec = jnp.where(width > 1e-12, (fu - fl) / jnp.maximum(width, 1e-12), dfn(m))
    lb_b = jnp.minimum(fl - slope_sec * l, fu - slope_sec * u)
    ub_a = dfn(d_star)
    ub_b = fd - ub_a * d_star
    return _pad_bounds(slope_sec, lb_b, ub_a, ub_b)


def _relax_relu(
    l: jax.Array, u: jax.Array, alpha: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact ReLU triangle relaxation (convex) with optional alpha-CROWN lower slope in [0, 1]."""
    width = u - l
    ub_a = jnp.where(
        u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, u / jnp.maximum(width, 1e-12))
    )
    ub_b = jnp.where((l < 0.0) & (u > 0.0), -ub_a * l, 0.0)
    # Sound lower slope in [0, 1] for crossing neurons
    cross_slope = jnp.where(u > -l, 1.0, 0.0) if alpha is None else jax.nn.sigmoid(alpha)
    lb_a = jnp.where(u <= 0.0, 0.0, jnp.where(l >= 0.0, 1.0, cross_slope))
    lb_b = jnp.zeros_like(l)
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


def _relax_max_const(
    l: jax.Array, u: jax.Array, c: jax.Array, alpha: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact relaxation for max(v, c) = c + relu(v - c)."""
    lb_a, lb_b_shift, ub_a, ub_b_shift = _relax_relu(l - c, u - c, alpha=alpha)
    # max(v, c) = c + relu(v - c) <= c + ub_a*(v - c) + ub_b_shift
    ub_b = c + ub_b_shift - ub_a * c
    lb_b = c + lb_b_shift - lb_a * c
    return lb_a, lb_b, ub_a, ub_b


def _relax_tanh(
    l: jax.Array, u: jax.Array, alpha: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Exact S-shaped relaxation for tanh(v): convex on v <= 0, concave on v >= 0.
    Uses 20-step vectorized bisection plus exact endpoint/tangent verification
    so soundness holds unconditionally on all intervals [l, u].
    When alpha is provided, parameterizes the tangent contact point d* in [l, u]
    on purely concave (l >= 0) or purely convex (u <= 0) intervals.
    """
    fn = jnp.tanh
    dfn = lambda x: 1.0 - jnp.tanh(x) ** 2
    fl, fu = fn(l), fn(u)
    m = 0.5 * (l + u)
    d_star = m if alpha is None else (l + jax.nn.sigmoid(alpha) * (u - l))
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
        return jax.lax.stop_gradient(0.5 * (a_f + b_f))

    # Crossing case lower tangent root t_L in [l, 0]:
    # g_L(t) = tanh(u) - tanh(t) - tanh'(t)*(u - t) = 0
    def _solve_lower_root(lo_init: jax.Array, hi_init: jax.Array) -> jax.Array:
        def _bisect(_, state):
            a, b = state
            mid = 0.5 * (a + b)
            val = fu - fn(mid) - dfn(mid) * (u - mid)
            return jnp.where(val > 0.0, mid, a), jnp.where(val > 0.0, b, mid)

        a_f, b_f = jax.lax.fori_loop(0, 20, _bisect, (lo_init, hi_init))
        return jax.lax.stop_gradient(0.5 * (a_f + b_f))

    t_u = _solve_upper_root(jnp.zeros_like(u), jnp.maximum(u, 0.0))
    t_l = _solve_lower_root(jnp.minimum(l, 0.0), jnp.zeros_like(l))

    use_sec_u = (u <= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(u) >= sec))
    use_tan_u = l >= 0.0
    ub_a = jnp.where(use_tan_u, dfn(d_star), jnp.where(use_sec_u, sec, dfn(t_u)))
    # Clamp candidate interior maximizer to [l, u] so u < 0 never probes outside [l, u]
    t_u_eval = jnp.clip(jnp.where(use_tan_u, d_star, t_u), l, u)
    ub_b = jnp.maximum(
        jnp.maximum(fl - ub_a * l, fu - ub_a * u),
        fn(t_u_eval) - ub_a * t_u_eval,
    )

    use_sec_l = (l >= 0.0) | ((l < 0.0) & (u > 0.0) & (dfn(l) >= sec))
    use_tan_l = u <= 0.0
    lb_a = jnp.where(use_tan_l, dfn(d_star), jnp.where(use_sec_l, sec, dfn(t_l)))
    t_l_eval = jnp.clip(jnp.where(use_tan_l, d_star, t_l), l, u)
    lb_b = jnp.minimum(
        jnp.minimum(fl - lb_a * l, fu - lb_a * u),
        fn(t_l_eval) - lb_a * t_l_eval,
    )
    return _pad_bounds(lb_a, lb_b, ub_a, ub_b)


def _relax_softplus(
    l: jax.Array, u: jax.Array, alpha: jax.Array | None = None
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact overflow-safe convex relaxation for softplus(v) = log(1 + exp(v))."""
    fn = lambda z: jnp.logaddexp(0.0, z)
    dfn = jax.nn.sigmoid
    return _relax_convex(fn, dfn, l, u, alpha=alpha)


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


def _make_alpha_crown_with_ibp_bounder(
    o_fn: Callable[[jax.Array], jax.Array], dim: int
) -> tuple[
    Callable[[jax.Array, jax.Array, jax.Array | None, float], tuple[jax.Array, jax.Array, jax.Array]],
    int,
]:
    """
    Trace o_fn once into a flat ClosedJaxpr and return (bounder, n_alpha):
      bounder(l_box, u_box, alpha_flat=None, sign=1.0) -> (a_crown, c_crown, c_ibp)
    When alpha_flat is None, uses standard midpoint tangents / adaptive ReLU slopes.
    When alpha_flat is a 1D array of shape (n_alpha,), parameterizes every convex,
    concave, ReLU, and non-crossing tanh tangent contact point via
      d* = l + sigmoid(alpha) * (u - l) in [l, u],
    preserving 100% mathematical soundness for every alpha_flat in R^{n_alpha}.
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

    def _is_const_static(v: Any) -> bool:
        return _is_literal(v) or (v in constvar_set)

    # Pre-index alpha slices for every parameterized nonlinear primitive
    alpha_slices: dict[int, tuple[int, int, tuple[int, ...]]] = {}
    offset = 0
    for idx_eqn, eqn in enumerate(eqns):
        prim = eqn.primitive.name
        params = eqn.params
        var_indices = [i for i, v in enumerate(eqn.invars) if not _is_const_static(v)]
        is_sp, sp_idx = _is_softplus_custom_jvp(eqn, _is_const_static)
        v_in = None
        if is_sp:
            v_in = eqn.invars[sp_idx]
        elif prim == "max" and len(var_indices) == 1:
            v_in = eqn.invars[var_indices[0]]
        elif prim in {"exp", "log", "log1p", "sqrt", "tanh"} or (
            prim == "integer_pow" and params["y"] == 2
        ):
            v_in = eqn.invars[0]
        if v_in is not None:
            shape = tuple(v_in.aval.shape)
            size = int(math.prod(shape)) if shape else 1
            alpha_slices[idx_eqn] = (offset, offset + size, shape)
            offset += size

    n_alpha = offset

    def crown_with_ibp(
        l_box: jax.Array,
        u_box: jax.Array,
        alpha_flat: jax.Array | None = None,
        sign: float = 1.0,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # 1. Forward IBP pass (with exact affine fusion for purely-affine subgraphs)
        env_l: dict[Any, jax.Array] = {}
        env_u: dict[Any, jax.Array] = {}
        env_aff: dict[Any, tuple[jax.Array, jax.Array]] = {}
        for cv, cval in zip(jaxpr.constvars, consts):
            arr = jnp.asarray(cval, dtype=jnp.float64)
            env_l[cv], env_u[cv] = arr, arr
        env_l[jaxpr.invars[0]] = l_box
        env_u[jaxpr.invars[0]] = u_box
        env_aff[jaxpr.invars[0]] = (
            jnp.eye(dim, dtype=jnp.float64),
            jnp.zeros((dim,), dtype=jnp.float64),
        )
        m_box = 0.5 * (l_box + u_box)
        r_box = 0.5 * (u_box - l_box)

        for eqn in eqns:
            prim = eqn.primitive.name
            params = eqn.params
            var_indices = [
                idx for idx, v in enumerate(eqn.invars) if not _is_const_static(v)
            ]
            is_affine = (
                (prim in LINEAR_PRIMS)
                or (prim == "dot_general" and len(var_indices) <= 1)
                or (prim == "mul" and len(var_indices) <= 1)
                or (prim == "div" and len(var_indices) == 1 and var_indices[0] == 0)
            )
            if is_affine and var_indices and all(
                eqn.invars[idx] in env_aff for idx in var_indices
            ):
                def _aff_fwd(*active_vals):
                    full_args = []
                    ai = 0
                    for v in eqn.invars:
                        if _is_const_static(v):
                            full_args.append(
                                jnp.asarray(v.val, dtype=jnp.float64)
                                if _is_literal(v)
                                else env_l[v]
                            )
                        else:
                            full_args.append(active_vals[ai])
                            ai += 1
                    return eqn.primitive.bind(*full_args, **params)

                b_ins = [env_aff[eqn.invars[idx]][1] for idx in var_indices]
                A_ins = [env_aff[eqn.invars[idx]][0] for idx in var_indices]
                b_out, lin_fn = jax.linearize(_aff_fwd, *b_ins)
                A_out = jax.vmap(lin_fn, in_axes=-1, out_axes=-1)(*A_ins)
                env_aff[eqn.outvars[0]] = (A_out, b_out)
                m_out = jnp.tensordot(A_out, m_box, axes=([-1], [0])) + b_out
                r_out = jnp.tensordot(jnp.abs(A_out), r_box, axes=([-1], [0]))
                pad = SOUND_EPS * (1.0 + jnp.abs(m_out) + r_out)
                env_l[eqn.outvars[0]] = m_out - r_out - pad
                env_u[eqn.outvars[0]] = m_out + r_out + pad
            else:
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

        def get_alpha(idx_eqn: int) -> jax.Array | None:
            if alpha_flat is None or idx_eqn not in alpha_slices:
                return None
            lo_i, hi_i, shape = alpha_slices[idx_eqn]
            return alpha_flat[lo_i:hi_i].reshape(shape)

        for idx_eqn in range(len(eqns) - 1, -1, -1):
            eqn = eqns[idx_eqn]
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

            a_eqn = get_alpha(idx_eqn)

            # Case C0: logaddexp(c, z) = c + softplus(z - c)
            is_sp, sp_idx = _is_softplus_custom_jvp(eqn, is_const_var)
            if is_sp:
                v_in = eqn.invars[sp_idx]
                c_shift = get_const_val(eqn.invars[1 - sp_idx])
                l_in, u_in = env_l[v_in], env_u[v_in]
                lb_a, lb_b_s, ub_a, ub_b_s = _relax_softplus(
                    l_in - c_shift, u_in - c_shift, alpha=a_eqn
                )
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
                lb_a, lb_b, ub_a, ub_b = _relax_max_const(
                    env_l[v_in], env_u[v_in], c_val, alpha=a_eqn
                )
                lam_pos = jnp.maximum(lam_out, 0.0)
                lam_neg = jnp.minimum(lam_out, 0.0)
                add_lam(v_in, lam_pos * ub_a + lam_neg * lb_a)
                c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)
                continue

            # Case C2: Nonlinear unary primitives (sign-switched upper/lower relaxation)
            v_in = eqn.invars[0]
            l_in, u_in = env_l[v_in], env_u[v_in]
            if prim == "exp":
                lb_a, lb_b, ub_a, ub_b = _relax_convex(
                    jnp.exp, jnp.exp, l_in, u_in, alpha=a_eqn
                )
            elif prim == "integer_pow" and params["y"] == 2:
                lb_a, lb_b, ub_a, ub_b = _relax_convex(
                    lambda z: z**2, lambda z: 2.0 * z, l_in, u_in, alpha=a_eqn
                )
            elif prim == "log":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log, lambda z: 1.0 / z, l_in, u_in, alpha=a_eqn
                )
            elif prim == "log1p":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log1p, lambda z: 1.0 / (1.0 + z), l_in, u_in, alpha=a_eqn
                )
            elif prim == "sqrt":
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.sqrt, lambda z: 0.5 / jnp.sqrt(z), l_in, u_in, alpha=a_eqn
                )
            elif prim == "tanh":
                lb_a, lb_b, ub_a, ub_b = _relax_tanh(l_in, u_in, alpha=a_eqn)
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

    return crown_with_ibp, n_alpha


def _make_crown_with_ibp_bounder(
    o_fn: Callable[[jax.Array], jax.Array], dim: int
) -> Callable[[jax.Array, jax.Array, float], tuple[jax.Array, jax.Array, jax.Array]]:
    """
    Internal bounder returning (a_crown, c_crown, c_ibp) in a single pass.
    For sign=+1.0: o(x) <= a_crown^T x + c_crown and o(x) <= c_ibp.
    For sign=-1.0: -o(x) <= a_crown^T x + c_crown and -o(x) <= c_ibp.
    """
    alpha_bounder, _ = _make_alpha_crown_with_ibp_bounder(o_fn, dim)

    def crown_with_ibp(
        l_box: jax.Array, u_box: jax.Array, sign: float = 1.0
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        return alpha_bounder(l_box, u_box, None, sign)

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


def tilted_gaussian_box_moments(
    l: jax.Array,
    u: jax.Array,
    a_tilt: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """
    Exact O(d) coordinatewise mean E_{q_k}[x_j] and variance Var_{q_k}(x_j)
    of the tilted truncated Gaussian N(mu0 + sigma0^2 * a_tilt, diag(sigma0^2)) |_[l, u].
    Computed in log-space with narrow-interval and extreme-tail guards.
    """
    tilde_mu = mu0 + (sigma0**2) * a_tilt
    a = (l - tilde_mu) / sigma0
    b = (u - tilde_mu) / sigma0
    w = jnp.maximum(b - a, 1e-15)

    log_p = log_std_normal_interval_prob(a, b)
    half_log_2pi = 0.5 * math.log(2.0 * math.pi)
    log_phi_a = -0.5 * (a**2) - half_log_2pi
    log_phi_b = -0.5 * (b**2) - half_log_2pi
    r_a = jnp.exp(jnp.clip(log_phi_a - log_p, -700.0, 50.0))
    r_b = jnp.exp(jnp.clip(log_phi_b - log_p, -700.0, 50.0))

    ez_raw = r_a - r_b
    varz_raw = 1.0 + a * r_a - b * r_b - ez_raw**2

    # Uniform fallback for ultra-narrow intervals (b - a < 1e-4)
    narrow = w < 1e-4
    ez = jnp.where(narrow, 0.5 * (a + b), jnp.clip(ez_raw, a, b))
    # Popoviciu + log-concavity cap: 0 <= Var(Z) <= min(1, w^2 / 4)
    var_cap = jnp.minimum(1.0, 0.25 * (w**2))
    varz = jnp.where(narrow, (w**2) / 12.0, jnp.clip(varz_raw, 0.0, var_cap))

    mean = jnp.clip(tilde_mu + sigma0 * ez, l, u)
    var = (sigma0**2) * varz
    return mean, var


def _sample_std_trunc_normal_1d(
    key: jax.Array, a: jax.Array, b: jax.Array
) -> jax.Array:
    """
    Exact 1D standard truncated normal on [a, b] with zero extreme-tail underflow.
    Uses inverse-CDF in the bulk and Robert's (1995) truncated-exponential
    rejection when a > 5 or b < -5.
    """

    def _bulk_icdf(k: jax.Array) -> jax.Array:
        u_rng = jax.random.uniform(k, (), minval=1e-15, maxval=1.0 - 1e-15)
        pa = 0.5 * (1.0 + erf(a * _INV_SQRT2))
        pb = 0.5 * (1.0 + erf(b * _INV_SQRT2))
        return jnp.clip(ndtri(pa + u_rng * (pb - pa)), a, b)

    def _robert_pos_tail(k: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
        # Propose z from TruncExp(rate=lam) on [lo, hi]; accept w.p. exp(-0.5*(z - lam)^2)
        lam = jnp.maximum(lo, 1.0)
        width = hi - lo
        one_minus_exp = jnp.where(jnp.isinf(hi), 1.0, -jnp.expm1(-lam * width))

        def _cond(state):
            _, _, accepted = state
            return ~accepted

        def _body(state):
            cur_k, _, _ = state
            cur_k, k1, k2 = jax.random.split(cur_k, 3)
            u1 = jax.random.uniform(k1, (), minval=1e-15, maxval=1.0 - 1e-15)
            z = lo - jnp.log1p(-u1 * one_minus_exp) / lam
            log_acc = -0.5 * ((z - lam) ** 2)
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
                    kk, jnp.asarray(-jnp.inf), a0[j_idx]
                ),
                lambda kk: _sample_std_trunc_normal_1d(
                    kk, b0[j_idx], jnp.asarray(jnp.inf)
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
    _alpha_bounder: Any = None
    _n_alpha: int = 0
    _eval_o_batch: Any = None
    _lower_vmap: Any = None
    _lower_opt_cache: dict[tuple[int, float], Any] | None = None


def _optimize_alpha_boxes_batch(
    alpha_bounder: Callable[
        [jax.Array, jax.Array, jax.Array | None, float],
        tuple[jax.Array, jax.Array, jax.Array],
    ],
    n_alpha: int,
    ls_top: jax.Array,
    us_top: jax.Array,
    a_cur_top: jax.Array,
    c_cur_top: jax.Array,
    lm_cur_top: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
    n_steps: int = 6,
    lr: float = 0.6,
    sign: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Sound alpha-CROWN tangent-point optimization via projected Adam on a batch of boxes.
    For sign=+1.0, minimizes upper tilted box log-mass; for sign=-1.0, maximizes lower
    tilted box log-mass. Always returns the tighter of existing vs. optimized bounds.
    """
    if n_alpha <= 0 or n_steps <= 0 or ls_top.shape[0] == 0:
        return a_cur_top, c_cur_top, lm_cur_top

    def _opt_single(
        l_b: jax.Array,
        u_b: jax.Array,
        a_init: jax.Array,
        c_init: jax.Array,
        lm_init: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def _obj(alpha_flat: jax.Array):
            a_cr, c_cr, _ = alpha_bounder(l_b, u_b, alpha_flat, sign)
            if sign > 0:
                lm = tilted_gaussian_box_log_mass(l_b, u_b, a_cr, c_cr, mu0, sigma0)
                return lm, (a_cr, c_cr, lm)
            else:
                lm = tilted_gaussian_box_log_mass(l_b, u_b, -a_cr, -c_cr, mu0, sigma0)
                return -lm, (-a_cr, -c_cr, lm)

        val_and_grad = jax.value_and_grad(_obj, has_aux=True)

        alpha0 = jnp.zeros((n_alpha,), dtype=jnp.float64)
        m0 = jnp.zeros((n_alpha,), dtype=jnp.float64)
        v0 = jnp.zeros((n_alpha,), dtype=jnp.float64)

        def _body(t: jax.Array, state):
            alpha, m_adam, v_adam, best_a, best_c, best_lm = state
            (_, (a_cur, c_cur, lm_cur)), grad = val_and_grad(alpha)
            grad = jnp.where(jnp.isfinite(grad), grad, 0.0)
            improved = jnp.isfinite(lm_cur) & (
                (lm_cur < best_lm) if sign > 0 else (lm_cur > best_lm)
            )
            best_a = jnp.where(improved, a_cur, best_a)
            best_c = jnp.where(improved, c_cur, best_c)
            best_lm = jnp.where(improved, lm_cur, best_lm)

            beta1, beta2, eps = 0.8, 0.99, 1e-8
            m_adam = beta1 * m_adam + (1.0 - beta1) * grad
            v_adam = beta2 * v_adam + (1.0 - beta2) * (grad**2)
            t1 = t + 1.0
            m_hat = m_adam / (1.0 - beta1**t1)
            v_hat = v_adam / (1.0 - beta2**t1)
            alpha_next = jnp.clip(
                alpha - lr * m_hat / (jnp.sqrt(v_hat) + eps), -6.0, 6.0
            )
            return alpha_next, m_adam, v_adam, best_a, best_c, best_lm

        alpha_f, _, _, best_a, best_c, best_lm = jax.lax.fori_loop(
            0, n_steps, _body, (alpha0, m0, v0, a_init, c_init, lm_init)
        )
        # Evaluate final projected point too
        _, (a_last, c_last, lm_last) = _obj(alpha_f)
        improved = jnp.isfinite(lm_last) & (
            (lm_last < best_lm) if sign > 0 else (lm_last > best_lm)
        )
        best_a = jnp.where(improved, a_last, best_a)
        best_c = jnp.where(improved, c_last, best_c)
        best_lm = jnp.where(improved, lm_last, best_lm)
        return best_a, best_c, best_lm

    return jax.vmap(_opt_single)(ls_top, us_top, a_cur_top, c_cur_top, lm_cur_top)


def optimize_alpha_crown_partition(
    part: TiltedPartition,
    o_fn: Callable[[jax.Array], jax.Array],
    top_m: int = 24,
    n_steps: int = 6,
    lr: float = 0.6,
) -> TiltedPartition:
    """
    Tighten the top-M highest-mass boxes in an existing TiltedPartition using
    sound alpha-CROWN tangent-point optimization. Guaranteed monotonic: every
    box keeps the tighter of its existing bound vs. the alpha-optimized bound.
    """
    K = int(part.ls.shape[0])
    m = min(K, int(top_m))
    if m <= 0 or n_steps <= 0:
        return part

    dim = int(part.mu0.shape[0])
    if part._alpha_bounder is not None and part._n_alpha > 0:
        alpha_bounder, n_alpha = part._alpha_bounder, part._n_alpha
    else:
        alpha_bounder, n_alpha = _make_alpha_crown_with_ibp_bounder(o_fn, dim)

    if n_alpha <= 0:
        return part

    lm_np = np.asarray(part.log_masses, dtype=np.float64)
    top_idx = jnp.asarray(np.argsort(lm_np)[-m:], dtype=jnp.int32)

    a_opt, c_opt, lm_opt = _optimize_alpha_boxes_batch(
        alpha_bounder,
        n_alpha,
        part.ls[top_idx],
        part.us[top_idx],
        part.a_tilts[top_idx],
        part.c_tilts[top_idx],
        part.log_masses[top_idx],
        part.mu0,
        part.sigma0,
        n_steps=n_steps,
        lr=lr,
        sign=1.0,
    )

    return TiltedPartition(
        ls=part.ls,
        us=part.us,
        a_tilts=part.a_tilts.at[top_idx].set(a_opt),
        c_tilts=part.c_tilts.at[top_idx].set(c_opt),
        log_masses=part.log_masses.at[top_idx].set(lm_opt),
        log_mass_tail=part.log_mass_tail,
        L0=part.L0,
        U0=part.U0,
        mu0=part.mu0,
        sigma0=part.sigma0,
        m_global=part.m_global,
        log_u_history=part.log_u_history,
        snapshots=part.snapshots,
        _bounder=part._bounder,
        _alpha_bounder=alpha_bounder,
        _n_alpha=n_alpha,
        _eval_o_batch=part._eval_o_batch,
    )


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
    split_rule: str = "gradient_gap",
    split_point: str = "midpoint",
    alpha_top_m: int = 0,
    alpha_steps: int = 6,
    alpha_lr: float = 0.6,
) -> TiltedPartition:
    """
    Iteratively split the highest-mass box, enforcing strict monotonic shrinkage
    via child-vs-inherited bound selection.

    Args:
        split_rule: "gradient_gap" (width * |a_k - grad o|) or
                    "variance" (Var_{q_k}(x_j) * |a_k - grad o(E_{q_k}[x])|).
        split_point: "midpoint" or "tilted_mean" (clamped to [0.2, 0.8] of box width).
        alpha_top_m: If > 0 (and not use_ibp_only), run sound alpha-CROWN tangent
                     optimization on the top-M highest-mass boxes.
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

    if use_ibp_only:
        alpha_bounder, n_alpha = None, 0
        full_bounder = None
        ibp_bounder = make_ibp_bounder(o_fn, dim)
        lower_vmap = jax.jit(
            jax.vmap(
                lambda l_b, u_b: (
                    lambda a_neg, c_neg: tilted_gaussian_box_log_mass(
                        l_b, u_b, -a_neg, -c_neg, mu0, sigma0
                    )
                )(*ibp_bounder(l_b, u_b, -1.0))
            )
        )
    else:
        alpha_bounder, n_alpha = _make_alpha_crown_with_ibp_bounder(o_fn, dim)
        full_bounder = lambda l_b, u_b, s=1.0: alpha_bounder(l_b, u_b, None, s)
        ibp_bounder = None

        def _lower_single(l_b: jax.Array, u_b: jax.Array):
            a_neg, c_neg, c_ibp_neg = alpha_bounder(l_b, u_b, None, -1.0)
            lm_cr = tilted_gaussian_box_log_mass(l_b, u_b, -a_neg, -c_neg, mu0, sigma0)
            lm_ibp = tilted_gaussian_box_log_mass(l_b, u_b, zeros_d, -c_ibp_neg, mu0, sigma0)
            use_cr = lm_cr >= lm_ibp
            return (
                jnp.where(use_cr, -a_neg, zeros_d),
                jnp.where(use_cr, -c_neg, -c_ibp_neg),
                jnp.where(use_cr, lm_cr, lm_ibp),
            )

        lower_vmap = jax.jit(jax.vmap(_lower_single))

    grad_o = jax.jit(jax.grad(o_fn))
    eval_o_batch = jax.jit(jax.vmap(o_fn))
    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)

    # Exterior slab log mass computed directly from disjoint log-slab probabilities
    # to avoid _log1mexp floor inflation when the core probability rounds near 1.
    a0_std = (L0 - mu0) / sigma0
    b0_std = (U0 - mu0) / sigma0
    log_in_vec = log_std_normal_interval_prob(a0_std, b0_std)
    log_out_vec = jnp.logaddexp(log_ndtr(a0_std), log_ndtr(-b0_std))
    prefix_log_in = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(log_in_vec[:-1])])
    log_mass_tail = float(m_global + jax.scipy.special.logsumexp(prefix_log_in + log_out_vec))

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

    use_variance_split = split_rule == "variance"
    use_tilted_mean_cut = split_point == "tilted_mean"
    use_adaptive_cut = split_point == "adaptive"

    @jax.jit
    def _eval_split(
        l_k: jax.Array, u_k: jax.Array, a_k: jax.Array, c_k: jax.Array
    ):
        width = u_k - l_k
        if use_variance_split:
            x_mean, x_var = tilted_gaussian_box_moments(l_k, u_k, a_k, mu0, sigma0)
            std = jnp.sqrt(jnp.maximum(x_var, 1e-12))
            x_plus = jnp.clip(x_mean + 0.5 * std, l_k, u_k)
            x_minus = jnp.clip(x_mean - 0.5 * std, l_k, u_k)
            gap_grad = 0.5 * (
                jnp.abs(a_k - grad_o(x_plus)) + jnp.abs(a_k - grad_o(x_minus))
            )
            wt = jnp.sqrt(jnp.maximum(x_var, 1e-12) * width)
            j_star = jnp.argmax(wt * gap_grad + 1e-3 * wt / sigma0)
        else:
            x_probe = jnp.clip(mu0 + (sigma0**2) * a_k, l_k, u_k)
            gap_grad = jnp.abs(a_k - grad_o(x_probe))
            j_star = jnp.argmax(width * gap_grad + 1e-3 * width / sigma0)
            x_mean = None

        cut_mid = 0.5 * (l_k[j_star] + u_k[j_star])

        def _best_child(l_c: jax.Array, u_c: jax.Array):
            a_new, c_new, lm_new = _fresh_box_bound(l_c, u_c)
            lm_inh = tilted_gaussian_box_log_mass(l_c, u_c, a_k, c_k, mu0, sigma0)
            use_new = lm_new <= lm_inh
            a_out = jnp.where(use_new, a_new, a_k)
            c_out = jnp.where(use_new, c_new, c_k)
            lm_out = jnp.where(use_new, lm_new, lm_inh)
            return l_c, u_c, a_out, c_out, lm_out

        if use_adaptive_cut:
            if x_mean is None:
                x_mean, _ = tilted_gaussian_box_moments(l_k, u_k, a_k, mu0, sigma0)
            cut_tm = jnp.clip(
                x_mean[j_star],
                l_k[j_star] + 0.25 * width[j_star],
                u_k[j_star] - 0.25 * width[j_star],
            )
            l_quad = jnp.stack(
                [l_k, l_k.at[j_star].set(cut_mid), l_k, l_k.at[j_star].set(cut_tm)],
                axis=0,
            )
            u_quad = jnp.stack(
                [u_k.at[j_star].set(cut_mid), u_k, u_k.at[j_star].set(cut_tm), u_k],
                axis=0,
            )
            l_q, u_q, a_q, c_q, lm_q = jax.vmap(_best_child)(l_quad, u_quad)
            tot_mid = jnp.logaddexp(lm_q[0], lm_q[1])
            tot_tm = jnp.logaddexp(lm_q[2], lm_q[3])
            # Prefer tilted-mean cut when it strictly reduces child log-mass by > 0.15 nats
            use_tm = tot_tm < (tot_mid - 0.15)
            return (
                jnp.where(use_tm, l_q[2:4], l_q[0:2]),
                jnp.where(use_tm, u_q[2:4], u_q[0:2]),
                jnp.where(use_tm, a_q[2:4], a_q[0:2]),
                jnp.where(use_tm, c_q[2:4], c_q[0:2]),
                jnp.where(use_tm, lm_q[2:4], lm_q[0:2]),
            )

        if use_tilted_mean_cut:
            if x_mean is None:
                x_mean, _ = tilted_gaussian_box_moments(l_k, u_k, a_k, mu0, sigma0)
            cut = jnp.clip(
                x_mean[j_star],
                l_k[j_star] + 0.2 * width[j_star],
                u_k[j_star] - 0.2 * width[j_star],
            )
        else:
            cut = cut_mid

        l_pair = jnp.stack([l_k, l_k.at[j_star].set(cut)], axis=0)
        u_pair = jnp.stack([u_k.at[j_star].set(cut), u_k], axis=0)
        return jax.vmap(_best_child)(l_pair, u_pair)

    # Pre-compile alpha optimizer once if enabled
    opt_batch_jit = None
    if not use_ibp_only and alpha_top_m > 0 and n_alpha > 0 and alpha_steps > 0:
        opt_batch_jit = jax.jit(
            lambda ls_t, us_t, a_t, c_t, lm_t: _optimize_alpha_boxes_batch(
                alpha_bounder,
                n_alpha,
                ls_t,
                us_t,
                a_t,
                c_t,
                lm_t,
                mu0,
                sigma0,
                n_steps=alpha_steps,
                lr=alpha_lr,
                sign=1.0,
            )
        )

    def _apply_alpha_if_enabled(part: TiltedPartition) -> TiltedPartition:
        if opt_batch_jit is None:
            return part
        K_cur = int(part.ls.shape[0])
        m = min(K_cur, int(alpha_top_m))
        lm_np = np.asarray(part.log_masses, dtype=np.float64)
        top_idx = jnp.asarray(np.argsort(lm_np)[-m:], dtype=jnp.int32)
        a_opt, c_opt, lm_opt = opt_batch_jit(
            part.ls[top_idx],
            part.us[top_idx],
            part.a_tilts[top_idx],
            part.c_tilts[top_idx],
            part.log_masses[top_idx],
        )
        return TiltedPartition(
            ls=part.ls,
            us=part.us,
            a_tilts=part.a_tilts.at[top_idx].set(a_opt),
            c_tilts=part.c_tilts.at[top_idx].set(c_opt),
            log_masses=part.log_masses.at[top_idx].set(lm_opt),
            log_mass_tail=part.log_mass_tail,
            L0=part.L0,
            U0=part.U0,
            mu0=part.mu0,
            sigma0=part.sigma0,
            m_global=part.m_global,
            log_u_history=part.log_u_history,
            snapshots=part.snapshots,
            _bounder=part._bounder,
            _alpha_bounder=part._alpha_bounder,
            _n_alpha=part._n_alpha,
            _eval_o_batch=part._eval_o_batch,
            _lower_vmap=part._lower_vmap,
            _lower_opt_cache=part._lower_opt_cache,
        )

    # Initialize single root box Omega_0
    a0, c0, lm0 = jax.jit(_fresh_box_bound)(L0, U0)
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
    lower_opt_cache: dict[tuple[int, float], Any] = {}

    def _make_part(apply_alpha: bool = False) -> TiltedPartition:
        p = TiltedPartition(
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
            _alpha_bounder=alpha_bounder,
            _n_alpha=n_alpha,
            _eval_o_batch=eval_o_batch,
            _lower_vmap=lower_vmap,
            _lower_opt_cache=lower_opt_cache,
        )
        return _apply_alpha_if_enabled(p) if apply_alpha else p

    if snaps is not None and 1 in snap_set:
        snaps[1] = _make_part(apply_alpha=(alpha_top_m > 0))

    # Dyadic checkpoints >= alpha_top_m for mid-refinement alpha-CROWN refresh
    # (constant batch size = alpha_top_m avoids extra XLA recompilation)
    refresh_ks: set[int] = set()
    if opt_batch_jit is not None:
        rk = max(16, int(alpha_top_m))
        while rk <= max_boxes:
            refresh_ks.add(rk)
            rk *= 2

    def _refresh_in_place(cur_k: int) -> None:
        if opt_batch_jit is None:
            return
        m = min(cur_k, int(alpha_top_m))
        top_i = sorted(range(cur_k), key=lm_list.__getitem__)[-m:]
        ao, co, lmo = opt_batch_jit(
            jnp.stack([ls_list[i] for i in top_i]),
            jnp.stack([us_list[i] for i in top_i]),
            jnp.stack([a_list[i] for i in top_i]),
            jnp.stack([c_list[i] for i in top_i]),
            jnp.asarray([lm_list[i] for i in top_i], dtype=jnp.float64),
        )
        for pos, bi in enumerate(top_i):
            a_list[bi] = ao[pos]
            c_list[bi] = co[pos]
            lm_list[bi] = float(lmo[pos])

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
        if cur_k in refresh_ks:
            _refresh_in_place(cur_k)
        if snaps is not None and cur_k in snap_set:
            snaps[cur_k] = _make_part(
                apply_alpha=(
                    alpha_top_m > 0
                    and cur_k >= alpha_top_m
                    and cur_k not in refresh_ks
                )
            )
        if history is not None:
            all_lm = jnp.concatenate(
                [jnp.asarray(lm_list, dtype=jnp.float64), jnp.array([log_mass_tail])]
            )
            history.append(float(jax.scipy.special.logsumexp(all_lm)))

    if opt_batch_jit is not None and max_boxes not in refresh_ks:
        _refresh_in_place(max_boxes)
    final_part = _make_part(apply_alpha=False)
    final_part.log_u_history = history
    final_part.snapshots = snaps
    return final_part


def compute_certified_evidence_bounds(
    o_fn: Callable[[jax.Array], jax.Array],
    part: TiltedPartition,
    use_ibp_only: bool = False,
    alpha_top_m: int = 0,
    alpha_steps: int = 6,
    alpha_lr: float = 0.6,
) -> dict[str, float]:
    """
    Compute certified deterministic [log L_tot, log U_tot] enclosure of log Z
    by running sign=-1.0 bound propagation across all interior boxes.
    Optionally tightens the lower bound on the top-M highest-mass boxes via
    sound alpha-CROWN tangent-point optimization.
    """
    dim = int(part.mu0.shape[0])
    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)

    if use_ibp_only:
        if part._lower_vmap is not None:
            lower_lms = part._lower_vmap(part.ls, part.us)
        else:
            bounder = part._bounder if part._bounder is not None else make_ibp_bounder(o_fn, dim)

            @jax.jit
            def _lower_box_log_mass(l_b: jax.Array, u_b: jax.Array) -> jax.Array:
                a_neg, c_neg = bounder(l_b, u_b, -1.0)
                return tilted_gaussian_box_log_mass(
                    l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
                )

            lower_lms = jax.vmap(_lower_box_log_mass)(part.ls, part.us)
    else:
        if part._lower_vmap is not None:
            lower_a, lower_c, lower_lms = part._lower_vmap(part.ls, part.us)
        else:
            full_bounder = (
                part._bounder if part._bounder is not None else _make_crown_with_ibp_bounder(o_fn, dim)
            )

            @jax.jit
            def _lower_box_log_mass(
                l_b: jax.Array, u_b: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                a_neg, c_neg, c_ibp_neg = full_bounder(l_b, u_b, -1.0)
                # -o(x) <= a_neg^T x + c_neg  <=>  o(x) >= (-a_neg)^T x + (-c_neg)
                lm_cr = tilted_gaussian_box_log_mass(
                    l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
                )
                lm_ibp = tilted_gaussian_box_log_mass(
                    l_b, u_b, zeros_d, -c_ibp_neg, part.mu0, part.sigma0
                )
                use_cr = lm_cr >= lm_ibp
                return (
                    jnp.where(use_cr, -a_neg, zeros_d),
                    jnp.where(use_cr, -c_neg, -c_ibp_neg),
                    jnp.where(use_cr, lm_cr, lm_ibp),
                )

            lower_a, lower_c, lower_lms = jax.vmap(_lower_box_log_mass)(part.ls, part.us)

        if alpha_top_m > 0 and alpha_steps > 0:
            if part._alpha_bounder is not None and part._n_alpha > 0:
                alpha_b, n_alpha = part._alpha_bounder, part._n_alpha
            else:
                alpha_b, n_alpha = _make_alpha_crown_with_ibp_bounder(o_fn, dim)
            if n_alpha > 0:
                m = min(int(part.ls.shape[0]), int(alpha_top_m))
                # Optimize lower bound on the top-M boxes by upper-envelope mass
                top_idx = jnp.asarray(
                    np.argsort(np.asarray(part.log_masses, dtype=np.float64))[-m:],
                    dtype=jnp.int32,
                )
                cache_key = (int(alpha_steps), float(alpha_lr))
                if part._lower_opt_cache is not None and cache_key in part._lower_opt_cache:
                    lower_opt_jit = part._lower_opt_cache[cache_key]
                else:
                    lower_opt_jit = jax.jit(
                        lambda ls_t, us_t, a_t, c_t, lm_t: _optimize_alpha_boxes_batch(
                            alpha_b,
                            n_alpha,
                            ls_t,
                            us_t,
                            a_t,
                            c_t,
                            lm_t,
                            part.mu0,
                            part.sigma0,
                            n_steps=alpha_steps,
                            lr=alpha_lr,
                            sign=-1.0,
                        )
                    )
                    if part._lower_opt_cache is not None:
                        part._lower_opt_cache[cache_key] = lower_opt_jit
                _, _, lm_opt = lower_opt_jit(
                    part.ls[top_idx],
                    part.us[top_idx],
                    lower_a[top_idx],
                    lower_c[top_idx],
                    lower_lms[top_idx],
                )
                lower_lms = lower_lms.at[top_idx].set(lm_opt)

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
    """Vectorized exact Robert (1995) truncated-exponential rejection for a > 5 or b < -5."""
    rng = np.random.default_rng(seed)
    neg = b_np < -5.0
    lo = np.where(neg, -b_np, a_np)
    hi = np.where(neg, -a_np, b_np)
    lam = np.maximum(lo, 1.0)
    width = hi - lo
    one_minus_exp = np.where(np.isinf(hi), 1.0, -np.expm1(-lam * width))

    out = np.empty_like(lo)
    rem = np.arange(lo.shape[0])
    while rem.size > 0:
        u1 = rng.uniform(1e-15, 1.0 - 1e-15, size=rem.size)
        z = lo[rem] - np.log1p(-u1 * one_minus_exp[rem]) / lam[rem]
        log_acc = -0.5 * ((z - lam[rem]) ** 2)
        u2 = rng.uniform(1e-300, 1.0, size=rem.size)
        acc = np.log(u2) <= log_acc
        out[rem[acc]] = z[acc]
        rem = rem[~acc]
    out = np.clip(out, lo, hi)
    return np.where(neg, -out, out)


def _sample_std_trunc_normal_batch_np(
    a_np: np.ndarray, b_np: np.ndarray, seed: int
) -> np.ndarray:
    """Exact 1D standard truncated normal on [a, b] (including half-lines)."""
    from scipy.special import erf as sp_erf, ndtri as sp_ndtri

    rng = np.random.default_rng(seed)
    out = np.empty_like(a_np, dtype=np.float64)
    tail_mask = (a_np > 5.0) | (b_np < -5.0)
    bulk_mask = ~tail_mask
    if np.any(bulk_mask):
        a_b = a_np[bulk_mask]
        b_b = b_np[bulk_mask]
        pa = np.where(np.isneginf(a_b), 0.0, 0.5 * (1.0 + sp_erf(a_b * _INV_SQRT2)))
        pb = np.where(np.isposinf(b_b), 1.0, 0.5 * (1.0 + sp_erf(b_b * _INV_SQRT2)))
        u = rng.uniform(1e-15, 1.0 - 1e-15, size=a_b.shape[0])
        out[bulk_mask] = np.clip(sp_ndtri(pa + u * (pb - pa)), a_b, b_b)
    if np.any(tail_mask):
        out[tail_mask] = _robert_tail_batch_np(
            a_np[tail_mask], b_np[tail_mask], seed + 7919
        )
    return out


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
            lo_arr = np.where(go_left, -np.inf, b0[j])
            hi_arr = np.where(go_left, a0[j], np.inf)
            z[mask_out, j] = _sample_std_trunc_normal_batch_np(
                lo_arr, hi_arr, seed + 13 * j + 1
            )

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
    eval_fn = part._eval_o_batch if part._eval_o_batch is not None else jax.jit(jax.vmap(o_fn))
    log_true_o = eval_fn(xs)
    viol_mask = (
        jnp.isnan(log_true_o)
        | jnp.isnan(log_env_o)
        | (log_true_o > log_env_o + 1e-9)
    )
    accepted_mask = jnp.log(u_acc) <= (log_true_o - log_env_o)

    acc_rate = float(jnp.mean(accepted_mask))
    exact_draws = xs[accepted_mask]
    # Note: Z_hat = U_tot * acc_rate is unbiased for Z; log(Z_hat) is a consistent
    # plug-in estimator of log Z (downward-biased at finite N by Jensen's inequality).
    log_z_hat = log_u_tot + float(jnp.log(max(acc_rate, 1e-30)))
    return exact_draws, {
        "n_proposals": float(n_proposals),
        "n_exact_draws": float(exact_draws.shape[0]),
        "accept_rate": acc_rate,
        "soundness_violations": float(jnp.sum(viol_mask)),
        "max_upper_gap": float(jnp.max(log_true_o - log_env_o)),
        "log_z_upper_certified": log_u_tot,
        "log_z_hat": log_z_hat,
        "log_z_hat_unbiased": log_z_hat,  # kept as legacy alias for Z_hat = U_tot * p_acc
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
