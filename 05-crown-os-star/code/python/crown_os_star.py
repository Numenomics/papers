"""
CROWN-Accelerated Piecewise-Tilted OS* Exact Sampler.

Finite-time exact i.i.d. Bayesian sampling on unbounded R^d via backward linear
bound propagation (CROWN / alpha-CROWN) over supported JAX computation graphs
(jaxpr), closed-form piecewise-tilted Gaussian box integration, exact exterior
tail slabs, variance-weighted splitting, monotonic volume shrinkage, and
float64 estimates of real-arithmetic evidence enclosures [log L_tot, log U_tot].

Requires jax_enable_x64=True for float64 envelopes and exact rejection.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import custom_derivatives
from jax.scipy.special import erf, erfcx, log_ndtr, ndtri

SOUND_EPS = 1e-12
_LOG_2 = math.log(2.0)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_HALF_PI = 0.5 * math.log(0.5 * math.pi)
_OPEN_U_MIN = float(np.finfo(np.float64).tiny)
_OPEN_U_MAX = float(1.0 - 0.5 * np.finfo(np.float64).eps)

# 16-point Gauss-Legendre nodes/weights on [0, 1] for narrow/low-decay integrals
_GL_NODES_NP, _GL_WEIGHTS_NP = np.polynomial.legendre.leggauss(16)
_GL_X = jnp.asarray(0.5 * (_GL_NODES_NP + 1.0), dtype=jnp.float64)
_GL_W = jnp.asarray(0.5 * _GL_WEIGHTS_NP, dtype=jnp.float64)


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

_STOCK_LINEAR_PRIM_IDS = frozenset(
    id(p)
    for p in (
        lax.add_p,
        lax.sub_p,
        lax.neg_p,
        lax.reduce_sum_p,
        lax.broadcast_in_dim_p,
        lax.reshape_p,
        lax.squeeze_p,
        lax.transpose_p,
        lax.slice_p,
        lax.concatenate_p,
        lax.convert_element_type_p,
    )
)
_STOCK_UNARY_NONLINEAR_PRIM_IDS = frozenset(
    id(p)
    for p in (
        lax.exp_p,
        lax.log_p,
        lax.log1p_p,
        lax.sqrt_p,
        lax.tanh_p,
    )
)
_STOCK_PLAIN_NO_PARAMS_PRIM_IDS = frozenset(
    id(p)
    for p in (
        lax.add_p,
        lax.sub_p,
        lax.neg_p,
        lax.mul_p,
        lax.div_p,
        lax.max_p,
    )
)
_LOGADDEXP_EXPECTED_PRIMS = (
    lax.max_p,
    lax.sub_p,
    lax.ne_p,
    lax.add_p,
    lax.abs_p,
    lax.neg_p,
    lax.exp_p,
    lax.log1p_p,
    lax.add_p,
    lax.select_n_p,
)


def _has_default_accuracy_only(params: dict[str, Any]) -> bool:
    """Verify unary transcendental primitive params only carry default accuracy."""
    return set(params.keys()) <= {"accuracy"} and params.get("accuracy") is None


def _is_literal(v: Any) -> bool:
    return hasattr(v, "val")


def _pad_interval(
    lo: jax.Array, hi: jax.Array, preserve_pos: bool = False
) -> tuple[jax.Array, jax.Array]:
    """Pad a non-affine intermediate interval outward in float64."""
    pad_l = SOUND_EPS * (jnp.abs(lo) if preserve_pos else (1.0 + jnp.abs(lo)))
    pad_u = SOUND_EPS * (1.0 + jnp.abs(hi))
    lo_p = lo - pad_l
    if preserve_pos:
        lo_p = jnp.where(lo > 0.0, jnp.maximum(lo_p, lo * (1.0 - SOUND_EPS)), lo_p)
    return lo_p, hi + pad_u


def _is_exact_logaddexp_custom_jvp(eqn: Any) -> bool:
    """
    Strictly verify that a custom_jvp_call eqn has the exact primal graph of
    jnp.logaddexp(a, b) with stock JAX primitive identities and supported params.
    """
    if eqn.primitive is not custom_derivatives.custom_jvp_call_p:
        return False
    if eqn.params.get("num_consts", 0) != 0:
        return False
    if len(eqn.invars) != 2 or len(eqn.outvars) != 1:
        return False
    call_jaxpr = eqn.params.get("call_jaxpr", None)
    if call_jaxpr is None:
        return False
    if len(call_jaxpr.consts) != 0:
        return False
    sub = call_jaxpr.jaxpr
    if len(sub.invars) != 2 or len(sub.outvars) != 1:
        return False
    if len(sub.eqns) != len(_LOGADDEXP_EXPECTED_PRIMS):
        return False

    if not all(
        e.primitive is expected_p
        for e, expected_p in zip(sub.eqns, _LOGADDEXP_EXPECTED_PRIMS)
    ):
        return False

    a_in, b_in = sub.invars
    e_max, e_sub, e_ne, e_add_ab, e_abs, e_neg, e_exp, e_log1p, e_add_res, e_sel = sub.eqns
    if list(e_max.invars) != [a_in, b_in]:
        return False
    if list(e_sub.invars) != [a_in, b_in]:
        return False
    v_max = e_max.outvars[0]
    v_sub = e_sub.outvars[0]
    if list(e_ne.invars) != [v_sub, v_sub]:
        return False
    if list(e_add_ab.invars) != [a_in, b_in]:
        return False
    if list(e_abs.invars) != [v_sub]:
        return False
    if list(e_neg.invars) != [e_abs.outvars[0]]:
        return False
    if list(e_exp.invars) != [e_neg.outvars[0]]:
        return False
    if list(e_log1p.invars) != [e_exp.outvars[0]]:
        return False
    if list(e_add_res.invars) != [v_max, e_log1p.outvars[0]]:
        return False
    if list(e_sel.invars) != [
        e_ne.outvars[0],
        e_add_res.outvars[0],
        e_add_ab.outvars[0],
    ]:
        return False
    if e_sel.outvars[0] != sub.outvars[0]:
        return False
    for e_plain in (e_max, e_sub, e_ne, e_add_ab, e_abs, e_neg, e_add_res, e_sel):
        if e_plain.params:
            return False
    if not (_has_default_accuracy_only(e_exp.params) and _has_default_accuracy_only(e_log1p.params)):
        return False
    return True


def _validate_jaxpr_eqns(
    eqns: list[Any],
    constvar_set: set[Any],
    const_map: dict[Any, jax.Array],
    allow_variable_div: bool = False,
) -> None:
    """Validate every traced jaxpr equation up front by stock primitive identity and params."""
    def _is_c(v: Any) -> bool:
        return _is_literal(v) or (v in constvar_set)

    def _c_val(v: Any) -> jax.Array:
        if _is_literal(v):
            return jnp.asarray(v.val, dtype=jnp.float64)
        return const_map[v]

    for eqn in eqns:
        prim_obj = eqn.primitive
        prim_id = id(prim_obj)
        prim = prim_obj.name
        params = eqn.params
        if prim == "pjit":
            raise ValueError("Trace un-jitted o_fn directly into make_crown_bounder.")
        if prim_obj is lax.convert_element_type_p:
            new_dtype = np.dtype(params["new_dtype"])
            if new_dtype != np.dtype(np.float64):
                raise NotImplementedError(
                    f"convert_element_type to {new_dtype} is not supported; "
                    "only affine-preserving float64 conversions are allowed."
                )
            continue
        if prim_obj is custom_derivatives.custom_jvp_call_p:
            if not _is_exact_logaddexp_custom_jvp(eqn):
                raise NotImplementedError(
                    "Unsupported custom_jvp_call: only exact jnp.logaddexp is recognized."
                )
            continue
        if prim_id in _STOCK_PLAIN_NO_PARAMS_PRIM_IDS:
            if not (
                set(params.keys()) <= {"out_dtype"}
                and (
                    params.get("out_dtype") is None
                    or np.dtype(params["out_dtype"]) == np.dtype(np.float64)
                )
            ):
                raise NotImplementedError(
                    f"Unsupported parameters on {prim}: {params}"
                )
            if prim_obj is lax.div_p:
                if _is_c(eqn.invars[1]):
                    denom = np.asarray(_c_val(eqn.invars[1]), dtype=np.float64)
                    if not np.all(np.isfinite(denom)) or np.any(denom == 0.0):
                        raise ValueError("Division by zero or non-finite constant divisor.")
                elif not allow_variable_div:
                    raise NotImplementedError(
                        "Variable denominator in div is not supported in CROWN."
                    )
            continue
        if prim_obj is lax.dot_general_p:
            pref = params.get("preferred_element_type", None)
            if pref is not None and np.dtype(pref) != np.dtype(np.float64):
                raise NotImplementedError(
                    f"dot_general preferred_element_type={pref} is not supported."
                )
            continue
        if prim_id in _STOCK_LINEAR_PRIM_IDS:
            continue
        if prim_id in _STOCK_UNARY_NONLINEAR_PRIM_IDS:
            if not _has_default_accuracy_only(params):
                raise NotImplementedError(
                    f"Unsupported parameters on {prim}: {params}"
                )
            continue
        if prim_obj is lax.integer_pow_p and params == {"y": 2}:
            continue
        raise NotImplementedError(f"Unsupported jaxpr primitive: {prim} ({prim_obj!r})")


def _reduce_cotangent(delta: jax.Array, target_shape: tuple[int, ...]) -> jax.Array:
    """Sum broadcasted cotangent axes back to target_shape."""
    if delta.shape == target_shape:
        return delta
    ndiff = delta.ndim - len(target_shape)
    if ndiff < 0:
        raise ValueError(f"Cannot reduce cotangent shape {delta.shape} to {target_shape}.")
    axes: list[int] = list(range(ndiff))
    for i, tdim in enumerate(target_shape):
        if tdim == 1 and delta.shape[ndiff + i] != 1:
            axes.append(ndiff + i)
    out = jnp.sum(delta, axis=tuple(axes)) if axes else delta
    return out.reshape(target_shape)


def _forward_ibp_eqn(
    eqn: Any, env_l: dict[Any, jax.Array], env_u: dict[Any, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    """Compute float64 forward interval bounds [l_out, u_out] for one jaxpr eqn."""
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
        "convert_element_type",
    }:
        ls = [get_lu(v)[0] for v in eqn.invars]
        us = [get_lu(v)[1] for v in eqn.invars]
        return eqn.primitive.bind(*ls, **params), eqn.primitive.bind(*us, **params)

    if prim == "reduce_sum":
        l1, u1 = get_lu(eqn.invars[0])
        return _pad_interval(
            eqn.primitive.bind(l1, **params), eqn.primitive.bind(u1, **params)
        )

    if prim == "add":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return _pad_interval(l1 + l2, u1 + u2, preserve_pos=bool(True))

    if prim == "sub":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return _pad_interval(l1 - u2, u1 - l2)

    if prim == "neg":
        l1, u1 = get_lu(eqn.invars[0])
        return -u1, -l1

    if prim == "mul":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        corners = jnp.stack([l1 * l2, l1 * u2, u1 * l2, u1 * u2], axis=0)
        return _pad_interval(jnp.min(corners, axis=0), jnp.max(corners, axis=0), preserve_pos=True)

    if prim == "div":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        valid = (l2 > 0.0) | (u2 < 0.0)
        safe_l2 = jnp.where(valid, l2, 1.0)
        safe_u2 = jnp.where(valid, u2, 1.0)
        inv_l2, inv_u2 = 1.0 / safe_u2, 1.0 / safe_l2
        corners = jnp.stack(
            [l1 * inv_l2, l1 * inv_u2, u1 * inv_l2, u1 * inv_u2], axis=0
        )
        lo, hi = _pad_interval(jnp.min(corners, axis=0), jnp.max(corners, axis=0))
        return jnp.where(valid, lo, jnp.nan), jnp.where(valid, hi, jnp.nan)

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
        return _pad_interval(m_out - r_out, m_out + r_out)

    if prim == "max":
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return jnp.maximum(l1, l2), jnp.maximum(u1, u2)

    if prim == "custom_jvp_call":
        if not _is_exact_logaddexp_custom_jvp(eqn):
            raise NotImplementedError(
                "Unsupported custom_jvp_call: only exact jnp.logaddexp is recognized."
            )
        (l1, u1), (l2, u2) = get_lu(eqn.invars[0]), get_lu(eqn.invars[1])
        return _pad_interval(jnp.logaddexp(l1, l2), jnp.logaddexp(u1, u2))

    # Monotone / convex unary ops with explicit domain enforcement
    l1, u1 = get_lu(eqn.invars[0])
    if prim == "exp":
        return _pad_interval(jnp.exp(l1), jnp.exp(u1), preserve_pos=True)
    if prim == "tanh":
        return _pad_interval(jnp.tanh(l1), jnp.tanh(u1))
    if prim == "log":
        valid = l1 > 0.0
        safe_l = jnp.where(valid, l1, 1.0)
        safe_u = jnp.where(valid, u1, 1.0)
        lo, hi = _pad_interval(jnp.log(safe_l), jnp.log(safe_u))
        return jnp.where(valid, lo, jnp.nan), jnp.where(valid, hi, jnp.nan)
    if prim == "log1p":
        valid = l1 > -1.0
        safe_l = jnp.where(valid, l1, 0.0)
        safe_u = jnp.where(valid, u1, 0.0)
        lo, hi = _pad_interval(jnp.log1p(safe_l), jnp.log1p(safe_u))
        return jnp.where(valid, lo, jnp.nan), jnp.where(valid, hi, jnp.nan)
    if prim == "sqrt":
        valid = l1 > 0.0
        safe_l = jnp.where(valid, l1, 1.0)
        safe_u = jnp.where(valid, u1, 1.0)
        lo, hi = _pad_interval(jnp.sqrt(safe_l), jnp.sqrt(safe_u), preserve_pos=True)
        return jnp.where(valid, lo, jnp.nan), jnp.where(valid, hi, jnp.nan)

    if prim == "integer_pow" and params["y"] == 2:
        crosses = (l1 < 0.0) & (u1 > 0.0)
        lo = jnp.where(crosses, 0.0, jnp.minimum(l1**2, u1**2))
        hi = jnp.maximum(l1**2, u1**2)
        return _pad_interval(lo, hi, preserve_pos=True)

    raise NotImplementedError(f"IBP primitive not supported: {prim}")


def _classify_logaddexp_eqn(
    eqn: Any, is_const_var: Callable[[Any], bool]
) -> tuple[bool, int]:
    """
    If eqn is exact jnp.logaddexp:
      returns (True, var_idx) when one operand is constant (var_idx in {0, 1}),
      returns (True, -1) when both operands are variable,
      returns (False, -1) otherwise.
    """
    if not _is_exact_logaddexp_custom_jvp(eqn):
        return False, -1
    c0, c1 = is_const_var(eqn.invars[0]), is_const_var(eqn.invars[1])
    if c0 and not c1:
        return True, 1
    if c1 and not c0:
        return True, 0
    if not c0 and not c1:
        return True, -1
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

    eqns = list(jaxpr.eqns)
    constvar_set = set(jaxpr.constvars)
    const_map = {
        cv: jnp.asarray(cval, dtype=jnp.float64)
        for cv, cval in zip(jaxpr.constvars, consts)
    }
    _validate_jaxpr_eqns(eqns, constvar_set, const_map, allow_variable_div=False)

    def _is_const_static(v: Any) -> bool:
        return _is_literal(v) or (v in constvar_set)

    # Pre-index alpha slices for every parameterized nonlinear primitive
    alpha_slices: dict[int, tuple[int, int, tuple[int, ...]]] = {}
    offset = 0
    for idx_eqn, eqn in enumerate(eqns):
        prim = eqn.primitive.name
        params = eqn.params
        var_indices = [i for i, v in enumerate(eqn.invars) if not _is_const_static(v)]
        is_lae, sp_idx = _classify_logaddexp_eqn(eqn, _is_const_static)
        out_shape = tuple(eqn.outvars[0].aval.shape)
        has_alpha = False
        if var_indices:
            if is_lae:
                has_alpha = True
            elif prim == "max" and len(var_indices) == 1:
                has_alpha = True
            elif prim in {"exp", "log", "log1p", "sqrt", "tanh"} or (
                prim == "integer_pow" and params["y"] == 2
            ):
                has_alpha = True
        if has_alpha:
            size = int(math.prod(out_shape)) if out_shape else 1
            alpha_slices[idx_eqn] = (offset, offset + size, out_shape)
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

        out_v0 = jaxpr.outvars[0]
        if _is_literal(out_v0):
            out_l = jnp.asarray(out_v0.val, dtype=jnp.float64)
            out_u = out_l
        else:
            out_l = env_l[out_v0]
            out_u = env_u[out_v0]
        c_ibp = out_u if sign > 0 else -out_l
        c_ibp = c_ibp + SOUND_EPS * (1.0 + jnp.abs(c_ibp))

        # 2. Backward CROWN pass: maintain sign*o(x) <= sum_v <lam[v], v> + c_acc
        lam: dict[Any, jax.Array] = {}
        c_acc = jnp.asarray(0.0, dtype=jnp.float64)

        def is_const_var(v: Any) -> bool:
            return _is_literal(v) or (v in constvar_set)

        def get_const_val(v: Any) -> jax.Array:
            if _is_literal(v):
                return jnp.asarray(v.val, dtype=jnp.float64)
            return env_l[v]

        def add_lam(var: Any, delta: jax.Array) -> None:
            nonlocal c_acc
            if is_const_var(var):
                c_acc = c_acc + jnp.sum(delta * get_const_val(var))
                return
            delta_red = _reduce_cotangent(delta, tuple(var.aval.shape))
            lam[var] = delta_red if var not in lam else (lam[var] + delta_red)

        add_lam(out_v0, jnp.asarray(sign, dtype=jnp.float64))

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

            # Constant-only expression: fold directly via sound forward IBP enclosure
            if not var_indices:
                lam_pos = jnp.maximum(lam_out, 0.0)
                lam_neg = jnp.minimum(lam_out, 0.0)
                c_acc = c_acc + jnp.sum(
                    lam_pos * env_u[out_v] + lam_neg * env_l[out_v]
                )
                continue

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

            # Case C0: exact jnp.logaddexp(a, b) (1-var shifted softplus or 2-var u + softplus(v - u))
            is_lae, sp_idx = _classify_logaddexp_eqn(eqn, is_const_var)
            if is_lae:
                lam_pos = jnp.maximum(lam_out, 0.0)
                lam_neg = jnp.minimum(lam_out, 0.0)
                if sp_idx >= 0:
                    v_in = eqn.invars[sp_idx]
                    c_shift = get_const_val(eqn.invars[1 - sp_idx])
                    l_in, u_in = env_l[v_in], env_u[v_in]
                    lb_a, lb_b_s, ub_a, ub_b_s = _relax_softplus(
                        l_in - c_shift, u_in - c_shift, alpha=a_eqn
                    )
                    lb_b = c_shift + lb_b_s - lb_a * c_shift
                    ub_b = c_shift + ub_b_s - ub_a * c_shift
                    add_lam(v_in, lam_pos * ub_a + lam_neg * lb_a)
                    c_acc = c_acc + jnp.sum(lam_pos * ub_b + lam_neg * lb_b)
                else:
                    v_u, v_v = eqn.invars[0], eqn.invars[1]
                    l_d = env_l[v_v] - env_u[v_u]
                    u_d = env_u[v_v] - env_l[v_u]
                    lb_a, lb_b, ub_a, ub_b = _relax_softplus(l_d, u_d, alpha=a_eqn)
                    add_lam(v_u, lam_pos * (1.0 - ub_a) + lam_neg * (1.0 - lb_a))
                    add_lam(v_v, lam_pos * ub_a + lam_neg * lb_a)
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
                valid = l_in > 0.0
                s_l = jnp.where(valid, l_in, 1.0)
                s_u = jnp.where(valid, u_in, 1.0)
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log, lambda z: 1.0 / z, s_l, s_u, alpha=a_eqn
                )
                lb_b = jnp.where(valid, lb_b, jnp.nan)
                ub_b = jnp.where(valid, ub_b, jnp.nan)
            elif prim == "log1p":
                valid = l_in > -1.0
                s_l = jnp.where(valid, l_in, 0.0)
                s_u = jnp.where(valid, u_in, 0.0)
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.log1p, lambda z: 1.0 / (1.0 + z), s_l, s_u, alpha=a_eqn
                )
                lb_b = jnp.where(valid, lb_b, jnp.nan)
                ub_b = jnp.where(valid, ub_b, jnp.nan)
            elif prim == "sqrt":
                valid = l_in > 0.0
                s_l = jnp.where(valid, l_in, 1.0)
                s_u = jnp.where(valid, u_in, 1.0)
                lb_a, lb_b, ub_a, ub_b = _relax_concave(
                    jnp.sqrt, lambda z: 0.5 / jnp.sqrt(z), s_l, s_u, alpha=a_eqn
                )
                lb_b = jnp.where(valid, lb_b, jnp.nan)
                ub_b = jnp.where(valid, ub_b, jnp.nan)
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
    if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 1:
        raise ValueError("o_fn must map a single 1D array to a scalar.")
    eqns = list(jaxpr.eqns)
    constvar_set = set(jaxpr.constvars)
    const_map = {
        cv: jnp.asarray(cval, dtype=jnp.float64)
        for cv, cval in zip(jaxpr.constvars, consts)
    }
    _validate_jaxpr_eqns(eqns, constvar_set, const_map, allow_variable_div=True)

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


def _log_int_exp_quad(lam: jax.Array, w: jax.Array) -> jax.Array:
    """
    Exact, cancellation-free log(integral_0^w exp(-lam*t - 0.5*t^2) dt)
    for lam >= 0 and w > 0 (including w = +inf and ultra-narrow w = 1e-20).
    Uses 16-point Gauss-Legendre when lam*w + 0.5*w^2 < 0.5 (integrand in [e^-0.5, 1])
    and exact scaled complementary error function erfcx otherwise.
    """
    is_pos_w = w > 0.0
    is_inf_w = jnp.isposinf(w)
    w_fin = jnp.where(is_inf_w, 1.0, jnp.maximum(w, _OPEN_U_MIN))
    decay = jnp.where(is_inf_w, jnp.inf, lam * w_fin + 0.5 * (w_fin**2))
    use_quad = (~is_inf_w) & (decay < 0.5)

    # Branch 1: 16-point Gauss-Legendre on [0, 1] with t = w * xi
    lam_q = jnp.where(use_quad, lam, 0.0)
    w_q = jnp.where(use_quad, w_fin, 1.0)
    t_nodes = w_q[..., None] * _GL_X
    integrand = jnp.exp(-lam_q[..., None] * t_nodes - 0.5 * (t_nodes**2))
    quad_val = jnp.sum(integrand * _GL_W, axis=-1)
    log_j_quad = jnp.log(w_q) + jnp.log(jnp.maximum(quad_val, _OPEN_U_MIN))

    # Branch 2: erfcx difference (decay >= 0.5 => exp(-decay) <= 0.6065, zero cancellation)
    lam_e = jnp.where(use_quad, 0.0, lam)
    w_e = jnp.where(use_quad, 1.0, w_fin)
    decay_e = jnp.where(use_quad, 1.0, decay)
    e1 = erfcx(lam_e * _INV_SQRT2)
    e2 = jnp.where(
        is_inf_w,
        0.0,
        jnp.exp(-jnp.minimum(decay_e, 745.0)) * erfcx((lam_e + w_e) * _INV_SQRT2),
    )
    diff = jnp.maximum(e1 - e2, _OPEN_U_MIN)
    log_j_erfcx = _HALF_LOG_HALF_PI + jnp.log(diff)

    res = jnp.where(use_quad, log_j_quad, log_j_erfcx)
    return jnp.where(is_pos_w, res, -jnp.inf)


def log_std_normal_interval_prob(a: jax.Array, b: jax.Array) -> jax.Array:
    """Exact, underflow- and cancellation-free log(Phi(b) - Phi(a)) for all a < b in [-inf, inf]."""
    valid = b > a
    both_pos = a >= 0.0
    both_neg = b <= 0.0

    # Right side (a >= 0): int_a^b phi(z) dz = exp(-a^2/2)/sqrt(2*pi) * J(a, b - a)
    a_r = jnp.where(both_pos, a, 0.0)
    w_r = jnp.where(both_pos, b - a, 1.0)
    log_p_pos = -0.5 * (a_r**2) - _HALF_LOG_2PI + _log_int_exp_quad(a_r, w_r)

    # Left side (b <= 0): symmetric via [-b, -a]
    b_l = jnp.where(both_neg, -b, 0.0)
    w_l = jnp.where(both_neg, b - a, 1.0)
    log_p_neg = -0.5 * (b_l**2) - _HALF_LOG_2PI + _log_int_exp_quad(b_l, w_l)

    # Straddling 0 (a < 0 < b): split at 0 -> [0, -a] + [0, b]
    w_m1 = jnp.where((~both_pos) & (~both_neg), -a, 1.0)
    w_m2 = jnp.where((~both_pos) & (~both_neg), b, 1.0)
    zeros = jnp.zeros_like(w_m1)
    log_p_mid = -_HALF_LOG_2PI + jnp.logaddexp(
        _log_int_exp_quad(zeros, w_m1), _log_int_exp_quad(zeros, w_m2)
    )

    out = jnp.where(both_pos, log_p_pos, jnp.where(both_neg, log_p_neg, log_p_mid))
    return jnp.where(valid, out, -jnp.inf)


def tilted_gaussian_box_log_mass(
    l: jax.Array,
    u: jax.Array,
    a_tilt: jax.Array,
    c_tilt: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
) -> jax.Array:
    """
    Exact O(d) closed-form log integral of exp(i(x) + a_tilt^T x + c_tilt) over [l, u],
    anchored at the local mode y* = clip(sigma0 * a_tilt, y_l, y_u) to prevent
    square-completion cancellation on narrow boxes or extreme tilts.
    Widths are computed before translation and peak+intercept are combined
    before adding the log integral.
    """
    yl = (l - mu0) / sigma0
    yu = (u - mu0) / sigma0
    w = (u - l) / sigma0
    g = sigma0 * a_tilt

    left_of_box = g <= yl
    right_of_box = g >= yu
    in_box = (~left_of_box) & (~right_of_box)

    y_star = jnp.clip(g, yl, yu)
    x_star = jnp.where(
        left_of_box,
        l,
        jnp.where(right_of_box, u, jnp.clip(mu0 + (sigma0**2) * a_tilt, l, u)),
    )

    lam_l = jnp.where(left_of_box, yl - g, 0.0)
    log_j_left = _log_int_exp_quad(lam_l, jnp.where(left_of_box, w, 1.0))

    lam_r = jnp.where(right_of_box, g - yu, 0.0)
    log_j_right = _log_int_exp_quad(lam_r, jnp.where(right_of_box, w, 1.0))

    # Straddling box (yl < g < yu): split at x* into [l, x*] and [x*, u]
    w1 = jnp.where(in_box, jnp.clip((x_star - l) / sigma0, 0.0, w), 1.0)
    w2 = jnp.where(in_box, jnp.clip((u - x_star) / sigma0, 0.0, w), 1.0)
    zeros = jnp.zeros_like(w1)
    log_j_mid = jnp.logaddexp(
        _log_int_exp_quad(zeros, w1), _log_int_exp_quad(zeros, w2)
    )

    log_j = jnp.where(left_of_box, log_j_left, jnp.where(right_of_box, log_j_right, log_j_mid))
    # Combine intercept + linear tilt, then subtract Gaussian peak BEFORE adding log integral
    peak_at_star = (c_tilt + jnp.sum(a_tilt * x_star)) - jnp.sum(0.5 * (y_star**2))
    return peak_at_star + jnp.sum(log_j - _HALF_LOG_2PI)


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
    w = jnp.maximum((u - l) / sigma0, 1e-15)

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


def _sample_local_exp_quad_1d(
    key: jax.Array, lam: jax.Array, w: jax.Array
) -> jax.Array:
    """
    Exact 1D draw of t in [0, w] with density proportional to exp(-lam*t - 0.5*t^2)
    for lam >= 0 and w in (0, +inf]. Safe under jax.vmap (inactive branches receive
    well-posed dummy parameters and terminate immediately).
    """
    # Sanitize inputs so inactive vmap lanes never loop infinitely
    lam_s = jnp.where(jnp.isfinite(lam) & (lam >= 0.0), lam, 1.0)
    w_s = jnp.where((w > 0.0) & (~jnp.isnan(w)), w, 1.0)
    is_inf_w = jnp.isposinf(w_s)
    lw = jnp.where(is_inf_w, jnp.inf, lam_s * w_s)

    use_icdf = (lam_s < 1.0) & (w_s > 1.0)
    use_unif = (~use_icdf) & ((lam_s < 1.0) | (lw < 1e-6))

    def _icdf_branch(k: jax.Array) -> jax.Array:
        la = jnp.where(use_icdf, lam_s, 0.0)
        wb = jnp.where(use_icdf, w_s, 2.0)
        u_rng = jax.random.uniform(k, (), minval=_OPEN_U_MIN, maxval=_OPEN_U_MAX)
        pa = 0.5 * (1.0 + erf(la * _INV_SQRT2))
        pb = jnp.where(jnp.isposinf(wb), 1.0, 0.5 * (1.0 + erf((la + wb) * _INV_SQRT2)))
        z = ndtri(jnp.clip(pa + u_rng * (pb - pa), _OPEN_U_MIN, _OPEN_U_MAX))
        return jnp.clip(z - la, 0.0, wb)

    def _unif_branch(k: jax.Array) -> jax.Array:
        la = jnp.where(use_unif, lam_s, 0.0)
        wb = jnp.where(use_unif, jnp.minimum(w_s, 1.0), 1.0)

        def _cond(state):
            return ~state[2]

        def _body(state):
            cur_k, _, _ = state
            cur_k, k1, k2 = jax.random.split(cur_k, 3)
            t = jax.random.uniform(k1, (), minval=0.0, maxval=wb)
            log_acc = -la * t - 0.5 * (t**2)
            u2 = jax.random.uniform(k2, (), minval=_OPEN_U_MIN, maxval=1.0)
            return cur_k, t, jnp.log(u2) <= log_acc

        _, t_out, _ = jax.lax.while_loop(_cond, _body, (k, jnp.asarray(0.0), jnp.asarray(False)))
        return jnp.clip(t_out, 0.0, wb)

    def _truncexp_branch(k: jax.Array) -> jax.Array:
        use_te = (~use_icdf) & (~use_unif)
        la = jnp.where(use_te, jnp.maximum(lam_s, 1.0), 5.0)
        wb = jnp.where(use_te, w_s, jnp.inf)
        one_minus_exp = jnp.where(
            jnp.isposinf(wb), 1.0, -jnp.expm1(-jnp.minimum(la * wb, 745.0))
        )
        one_minus_exp = jnp.maximum(one_minus_exp, _OPEN_U_MIN)

        def _cond(state):
            return ~state[2]

        def _body(state):
            cur_k, _, _ = state
            cur_k, k1, k2 = jax.random.split(cur_k, 3)
            u1 = jax.random.uniform(k1, (), minval=_OPEN_U_MIN, maxval=_OPEN_U_MAX)
            t = -jnp.log1p(-u1 * one_minus_exp) / la
            log_acc = -0.5 * (t**2)
            u2 = jax.random.uniform(k2, (), minval=_OPEN_U_MIN, maxval=1.0)
            return cur_k, t, jnp.log(u2) <= log_acc

        _, t_out, _ = jax.lax.while_loop(_cond, _body, (k, jnp.asarray(0.0), jnp.asarray(False)))
        return jnp.clip(t_out, 0.0, wb)

    return jax.lax.cond(
        use_icdf,
        _icdf_branch,
        lambda k: jax.lax.cond(use_unif, _unif_branch, _truncexp_branch, k),
        key,
    )


def _sample_std_trunc_normal_1d(
    key: jax.Array, a: jax.Array, b: jax.Array
) -> jax.Array:
    """
    Exact 1D standard truncated normal on [a, b] (including half-lines and narrow boxes)
    dispatched by interval geometry in local coordinates. Safe under jax.vmap.
    """
    both_pos = a >= 0.0
    both_neg = b <= 0.0
    straddle = (~both_pos) & (~both_neg)
    narrow_straddle = straddle & ((b - a) < 1e-3)

    def _draw_pos(k: jax.Array) -> jax.Array:
        a_s = jnp.where(both_pos, a, 0.0)
        w_s = jnp.where(both_pos, b - a, 1.0)
        return a_s + _sample_local_exp_quad_1d(k, a_s, w_s)

    def _draw_neg(k: jax.Array) -> jax.Array:
        b_s = jnp.where(both_neg, b, 0.0)
        w_s = jnp.where(both_neg, b - a, 1.0)
        return b_s - _sample_local_exp_quad_1d(k, -b_s, w_s)

    def _draw_straddle_narrow(k: jax.Array) -> jax.Array:
        a_s = jnp.where(narrow_straddle, a, -1e-4)
        b_s = jnp.where(narrow_straddle, b, 1e-4)

        def _cond(state):
            return ~state[2]

        def _body(state):
            cur_k, _, _ = state
            cur_k, k1, k2 = jax.random.split(cur_k, 3)
            z = jax.random.uniform(k1, (), minval=a_s, maxval=b_s)
            u2 = jax.random.uniform(k2, (), minval=_OPEN_U_MIN, maxval=1.0)
            return cur_k, z, jnp.log(u2) <= -0.5 * (z**2)

        _, z_out, _ = jax.lax.while_loop(_cond, _body, (k, jnp.asarray(0.0), jnp.asarray(False)))
        return jnp.clip(z_out, a_s, b_s)

    def _draw_straddle_wide(k: jax.Array) -> jax.Array:
        a_s = jnp.where(straddle & (~narrow_straddle), a, -1.0)
        b_s = jnp.where(straddle & (~narrow_straddle), b, 1.0)
        u_rng = jax.random.uniform(k, (), minval=_OPEN_U_MIN, maxval=_OPEN_U_MAX)
        pa = jnp.where(jnp.isneginf(a_s), 0.0, 0.5 * (1.0 + erf(a_s * _INV_SQRT2)))
        pb = jnp.where(jnp.isposinf(b_s), 1.0, 0.5 * (1.0 + erf(b_s * _INV_SQRT2)))
        return jnp.clip(
            ndtri(jnp.clip(pa + u_rng * (pb - pa), _OPEN_U_MIN, _OPEN_U_MAX)),
            a_s,
            b_s,
        )

    return jax.lax.cond(
        both_pos,
        _draw_pos,
        lambda k: jax.lax.cond(
            both_neg,
            _draw_neg,
            lambda k2: jax.lax.cond(
                narrow_straddle, _draw_straddle_narrow, _draw_straddle_wide, k2
            ),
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
    """
    Draw 1 exact i.i.d. point from exp(i(x) + a_tilt^T x) restricted to [l, u]
    in local coordinates (no cancellation on narrow boxes or extreme tilts).
    """
    yl = (l - mu0) / sigma0
    yu = (u - mu0) / sigma0
    w = (u - l) / sigma0
    g = sigma0 * a_tilt
    mu_tilde = jnp.clip(mu0 + (sigma0**2) * a_tilt, l, u)

    def _draw_coord(
        k: jax.Array,
        l_j: jax.Array,
        u_j: jax.Array,
        yl_j: jax.Array,
        yu_j: jax.Array,
        w_j: jax.Array,
        g_j: jax.Array,
        mt_j: jax.Array,
        s_j: jax.Array,
    ) -> jax.Array:
        left_of = g_j <= yl_j
        right_of = g_j >= yu_j

        def _from_left(kk: jax.Array) -> jax.Array:
            t = _sample_local_exp_quad_1d(kk, jnp.maximum(yl_j - g_j, 0.0), w_j)
            return jnp.clip(l_j + s_j * t, l_j, u_j)

        def _from_right(kk: jax.Array) -> jax.Array:
            t = _sample_local_exp_quad_1d(kk, jnp.maximum(g_j - yu_j, 0.0), w_j)
            return jnp.clip(u_j - s_j * t, l_j, u_j)

        def _straddle(kk: jax.Array) -> jax.Array:
            a_j = (l_j - mt_j) / s_j
            b_j = (u_j - mt_j) / s_j
            z = _sample_std_trunc_normal_1d(kk, a_j, b_j)
            return jnp.clip(mt_j + s_j * z, l_j, u_j)

        return jax.lax.cond(
            left_of,
            _from_left,
            lambda kk: jax.lax.cond(right_of, _from_right, _straddle, kk),
            k,
        )

    keys = jax.random.split(key, l.shape[0])
    return jax.vmap(_draw_coord)(keys, l, u, yl, yu, w, g, mu_tilde, sigma0)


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
    log_masses: jax.Array  # (K,) float64 upper log U(B_k)
    log_mass_tail: float  # float64 exterior log U(Omega_tail)
    L0: jax.Array
    U0: jax.Array
    mu0: jax.Array
    sigma0: jax.Array
    m_global: float
    use_ibp_only: bool = False
    log_u_history: list[float] | None = None
    snapshots: dict[int, "TiltedPartition"] | None = None
    snapshot_times: dict[int, float] | None = None
    build_time_s: float = float("nan")
    lower_a: jax.Array | None = None
    lower_c: jax.Array | None = None
    src_ls: jax.Array | None = None  # (K, d) ancestor box lower corner for winning upper plane
    src_us: jax.Array | None = None  # (K, d) ancestor box upper corner for winning upper plane
    _target_id: int | None = None
    _target_fn: Callable[[jax.Array], jax.Array] | None = None
    _bounder: Any = None
    _alpha_bounder: Any = None
    _n_alpha: int = 0
    _eval_o_batch: Any = None
    _lower_vmap: Any = None
    _lower_opt_cache: dict[tuple[int, float], Any] | None = None


def _validate_target_match(
    o_fn: Callable[[jax.Array], jax.Array], part: TiltedPartition
) -> None:
    """Reject a mismatched target function before reusing any partition bounds."""
    if part._target_fn is not None:
        if o_fn is not part._target_fn:
            raise ValueError(
                "Target function o_fn does not match the target used to build this TiltedPartition."
            )
    elif part._target_id is not None and id(o_fn) != part._target_id:
        raise ValueError(
            "Target function o_fn does not match the target used to build this TiltedPartition."
        )


def gaussian_tail_log_mass(
    L0: jax.Array | np.ndarray,
    U0: jax.Array | np.ndarray,
    mu0: jax.Array | np.ndarray,
    sigma0: jax.Array | np.ndarray,
    m_global: float = 0.0,
) -> float:
    """
    Exact float64 exterior tail log-mass m_global + log P(X not in [L0, U0])
    computed via disjoint log-slab probabilities (avoids catastrophic cancellation
    in log(-expm1(log_p_in)) at large radii such as R = 11.5 or 13.5).
    """
    a0_std = (jnp.asarray(L0, dtype=jnp.float64) - jnp.asarray(mu0, dtype=jnp.float64)) / jnp.asarray(
        sigma0, dtype=jnp.float64
    )
    b0_std = (jnp.asarray(U0, dtype=jnp.float64) - jnp.asarray(mu0, dtype=jnp.float64)) / jnp.asarray(
        sigma0, dtype=jnp.float64
    )
    log_in_vec = log_std_normal_interval_prob(a0_std, b0_std)
    log_out_vec = jnp.logaddexp(log_ndtr(a0_std), log_ndtr(-b0_std))
    prefix_log_in = jnp.concatenate([jnp.array([0.0], dtype=jnp.float64), jnp.cumsum(log_in_vec[:-1])])
    return float(float(m_global) + jax.scipy.special.logsumexp(prefix_log_in + log_out_vec))


def _verify_exact_partition_coverage(
    ls: np.ndarray, us: np.ndarray, L0: np.ndarray, U0: np.ndarray
) -> None:
    """
    Verify using exact float64 comparisons (zero volume tolerance) that boxes [ls_k, us_k]
    form a pairwise interior-disjoint, exact covering partition of [L0, U0].
    """
    K, d = ls.shape
    if K == 0:
        raise ValueError("Partition has zero boxes.")
    if np.any(ls < L0[None, :]) or np.any(us > U0[None, :]):
        raise ValueError("Partition boxes extend outside core [L0, U0].")

    # 1. Exact pairwise interior disjointness (chunked for O(K*d) memory)
    chunk = 64
    for i0 in range(0, K, chunk):
        i1 = min(K, i0 + chunk)
        li = ls[i0:i1, None, :]
        ui = us[i0:i1, None, :]
        lj = ls[None, i0:, :]
        uj = us[None, i0:, :]
        overlap = np.all((li < uj) & (lj < ui), axis=-1)
        for local_i in range(i1 - i0):
            overlap[local_i, : local_i + 1] = False
        if np.any(overlap):
            raise ValueError("Partition boxes have overlapping interiors.")

    # 2. Exact recursive guillotine-tree coverage check (zero float arithmetic)
    def _check_guillotine(idxs: np.ndarray, L: np.ndarray, U: np.ndarray) -> bool:
        m = idxs.size
        if m == 0:
            return False
        if m == 1:
            k = int(idxs[0])
            return bool(np.array_equal(ls[k], L) and np.array_equal(us[k], U))
        sub_l = ls[idxs]
        sub_u = us[idxs]
        for ax in range(d):
            order = np.argsort(sub_l[:, ax], kind="mergesort")
            sl_s = sub_l[order, ax]
            su_s = sub_u[order, ax]
            run_max_u = np.maximum.accumulate(su_s)
            cut_pos = np.where(run_max_u[:-1] == sl_s[1:])[0]
            if cut_pos.size > 0:
                p = int(cut_pos[0])
                c = float(sl_s[p + 1])
                left_idxs = idxs[order[: p + 1]]
                right_idxs = idxs[order[p + 1 :]]
                U_left = U.copy()
                U_left[ax] = c
                L_right = L.copy()
                L_right[ax] = c
                return _check_guillotine(left_idxs, L, U_left) and _check_guillotine(
                    right_idxs, L_right, U
                )
        return False

    if not _check_guillotine(np.arange(K, dtype=np.int64), L0, U0):
        raise ValueError(
            "Partition boxes do not form an exact disjoint guillotine covering of core [L0, U0]."
        )


def _validate_partition(part: TiltedPartition) -> None:
    """Validate partition geometry, base scales, finite bounds, and exact disjoint coverage."""
    mu0 = np.asarray(part.mu0, dtype=np.float64)
    sigma0 = np.asarray(part.sigma0, dtype=np.float64)
    L0 = np.asarray(part.L0, dtype=np.float64)
    U0 = np.asarray(part.U0, dtype=np.float64)
    ls = np.asarray(part.ls, dtype=np.float64)
    us = np.asarray(part.us, dtype=np.float64)
    a_tilts = np.asarray(part.a_tilts, dtype=np.float64)
    c_tilts = np.asarray(part.c_tilts, dtype=np.float64)
    log_masses = np.asarray(part.log_masses, dtype=np.float64)

    if not np.all(np.isfinite(mu0)):
        raise ValueError("Partition mu0 contains non-finite entries.")
    if not np.all(np.isfinite(sigma0)) or np.any(sigma0 <= 0.0):
        raise ValueError("Partition sigma0 must be finite and strictly positive.")
    if not (np.all(np.isfinite(L0)) and np.all(np.isfinite(U0))):
        raise ValueError("Partition core bounds L0, U0 must be finite.")
    if np.any(U0 <= L0):
        raise ValueError("Partition core bounds must satisfy L0 < U0 elementwise.")
    if not math.isfinite(float(part.m_global)):
        raise ValueError("Partition m_global must be finite.")
    if not (np.all(np.isfinite(ls)) and np.all(np.isfinite(us))):
        raise ValueError("Partition box bounds ls, us must be finite.")
    if np.any(us <= ls):
        raise ValueError("All partition boxes must satisfy ls < us elementwise.")
    if not (
        np.all(np.isfinite(a_tilts))
        and np.all(np.isfinite(c_tilts))
        and np.all(np.isfinite(log_masses))
    ):
        raise ValueError("Partition tilts or log_masses contain non-finite values.")
    if math.isnan(float(part.log_mass_tail)) or math.isinf(float(part.log_mass_tail)) and part.log_mass_tail > 0:
        raise ValueError("Partition log_mass_tail must be finite or -inf.")
    # Exact pairwise interior disjointness and exact guillotine covering of [L0, U0]
    _verify_exact_partition_coverage(ls, us, L0, U0)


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
    _validate_partition(part)
    _validate_target_match(o_fn, part)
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

    improved_mask = lm_opt < part.log_masses[top_idx]
    new_src_ls = part.src_ls
    new_src_us = part.src_us
    if new_src_ls is not None and new_src_us is not None:
        upd_sl = jnp.where(improved_mask[:, None], part.ls[top_idx], new_src_ls[top_idx])
        upd_su = jnp.where(improved_mask[:, None], part.us[top_idx], new_src_us[top_idx])
        new_src_ls = new_src_ls.at[top_idx].set(upd_sl)
        new_src_us = new_src_us.at[top_idx].set(upd_su)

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
        snapshot_times=part.snapshot_times,
        use_ibp_only=part.use_ibp_only,
        build_time_s=part.build_time_s,
        src_ls=new_src_ls,
        src_us=new_src_us,
        _target_id=part._target_id,
        _target_fn=part._target_fn,
        _bounder=part._bounder,
        _alpha_bounder=alpha_bounder,
        _n_alpha=n_alpha,
        _eval_o_batch=part._eval_o_batch,
        _lower_vmap=part._lower_vmap,
        _lower_opt_cache=part._lower_opt_cache,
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
    use_global_ceiling_interior: bool = True,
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
        use_global_ceiling_interior: Offer constant plane (0, m_global) as an
                     interior candidate for every method.
    """
    t_build_start = time.perf_counter()
    snap_overhead_s = 0.0

    mu0 = jnp.asarray(mu0, dtype=jnp.float64)
    sigma0 = jnp.asarray(sigma0, dtype=jnp.float64)
    if mu0.ndim != 1 or sigma0.shape != mu0.shape:
        raise ValueError("mu0 and sigma0 must be 1D arrays of identical shape.")
    if not (bool(jnp.all(jnp.isfinite(mu0))) and bool(jnp.all(jnp.isfinite(sigma0))) and bool(jnp.all(sigma0 > 0.0))):
        raise ValueError("mu0 must be finite and sigma0 must be finite and strictly positive.")
    if not math.isfinite(float(m_global)):
        raise ValueError("m_global must be finite.")
    if max_boxes < 1:
        raise ValueError("max_boxes must be >= 1.")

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
    if not (bool(jnp.all(jnp.isfinite(L0))) and bool(jnp.all(jnp.isfinite(U0))) and bool(jnp.all(U0 > L0))):
        raise ValueError("Core bounds L0, U0 must be finite and satisfy L0 < U0.")

    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)
    m_global_j = jnp.asarray(float(m_global), dtype=jnp.float64)

    if use_ibp_only:
        alpha_bounder, n_alpha = None, 0
        full_bounder = None
        ibp_bounder = make_ibp_bounder(o_fn, dim)

        def _lower_ibp_single(l_b: jax.Array, u_b: jax.Array):
            a_neg, c_neg = ibp_bounder(l_b, u_b, -1.0)
            lm = tilted_gaussian_box_log_mass(l_b, u_b, -a_neg, -c_neg, mu0, sigma0)
            return -a_neg, -c_neg, lm

        lower_vmap = jax.jit(jax.vmap(_lower_ibp_single))
    else:
        alpha_bounder, n_alpha = _make_alpha_crown_with_ibp_bounder(o_fn, dim)
        full_bounder = lambda l_b, u_b, s=1.0: alpha_bounder(l_b, u_b, None, s)
        ibp_bounder = None

        def _lower_single(l_b: jax.Array, u_b: jax.Array):
            a_neg, c_neg, c_ibp_neg = alpha_bounder(l_b, u_b, None, -1.0)
            lm_cr = tilted_gaussian_box_log_mass(l_b, u_b, -a_neg, -c_neg, mu0, sigma0)
            lm_ibp = tilted_gaussian_box_log_mass(l_b, u_b, zeros_d, -c_ibp_neg, mu0, sigma0)
            use_cr = jnp.isfinite(lm_cr) & (lm_cr >= lm_ibp)
            return (
                jnp.where(use_cr, -a_neg, zeros_d),
                jnp.where(use_cr, -c_neg, -c_ibp_neg),
                jnp.where(use_cr, lm_cr, lm_ibp),
            )

        lower_vmap = jax.jit(jax.vmap(_lower_single))

    grad_o = jax.jit(jax.grad(o_fn))
    eval_o_batch = jax.jit(jax.vmap(o_fn))

    # Exterior slab log mass computed directly from disjoint log-slab probabilities
    a0_std = (L0 - mu0) / sigma0
    b0_std = (U0 - mu0) / sigma0
    log_in_vec = log_std_normal_interval_prob(a0_std, b0_std)
    log_out_vec = jnp.logaddexp(log_ndtr(a0_std), log_ndtr(-b0_std))
    prefix_log_in = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(log_in_vec[:-1])])
    log_mass_tail = float(m_global + jax.scipy.special.logsumexp(prefix_log_in + log_out_vec))

    def _fresh_box_bound(l_c: jax.Array, u_c: jax.Array):
        if use_ibp_only:
            a_best, c_best = ibp_bounder(l_c, u_c, +1.0)
            lm_best = tilted_gaussian_box_log_mass(l_c, u_c, a_best, c_best, mu0, sigma0)
        else:
            a_cr, c_cr, c_ibp = full_bounder(l_c, u_c, +1.0)
            lm_cr = tilted_gaussian_box_log_mass(l_c, u_c, a_cr, c_cr, mu0, sigma0)
            lm_ibp = tilted_gaussian_box_log_mass(l_c, u_c, zeros_d, c_ibp, mu0, sigma0)
            use_cr = jnp.isfinite(lm_cr) & (lm_cr <= lm_ibp)
            a_best = jnp.where(use_cr, a_cr, zeros_d)
            c_best = jnp.where(use_cr, c_cr, c_ibp)
            lm_best = jnp.where(use_cr, lm_cr, lm_ibp)
        if use_global_ceiling_interior:
            lm_glob = tilted_gaussian_box_log_mass(l_c, u_c, zeros_d, m_global_j, mu0, sigma0)
            use_glob = (~jnp.isfinite(lm_best)) | (lm_glob < lm_best)
            a_best = jnp.where(use_glob, zeros_d, a_best)
            c_best = jnp.where(use_glob, m_global_j, c_best)
            lm_best = jnp.where(use_glob, lm_glob, lm_best)
        return a_best, c_best, lm_best

    use_variance_split = split_rule == "variance"
    use_tilted_mean_cut = split_point == "tilted_mean"
    use_adaptive_cut = split_point == "adaptive"

    @jax.jit
    def _eval_split(
        l_k: jax.Array,
        u_k: jax.Array,
        a_k: jax.Array,
        c_k: jax.Array,
        src_l_k: jax.Array,
        src_u_k: jax.Array,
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
            src_l_out = jnp.where(use_new, l_c, src_l_k)
            src_u_out = jnp.where(use_new, u_c, src_u_k)
            return l_c, u_c, a_out, c_out, lm_out, src_l_out, src_u_out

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
            l_q, u_q, a_q, c_q, lm_q, sl_q, su_q = jax.vmap(_best_child)(l_quad, u_quad)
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
                jnp.where(use_tm, sl_q[2:4], sl_q[0:2]),
                jnp.where(use_tm, su_q[2:4], su_q[0:2]),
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
        improved_mask = lm_opt < part.log_masses[top_idx]
        new_src_ls = part.src_ls
        new_src_us = part.src_us
        if new_src_ls is not None and new_src_us is not None:
            upd_sl = jnp.where(improved_mask[:, None], part.ls[top_idx], new_src_ls[top_idx])
            upd_su = jnp.where(improved_mask[:, None], part.us[top_idx], new_src_us[top_idx])
            new_src_ls = new_src_ls.at[top_idx].set(upd_sl)
            new_src_us = new_src_us.at[top_idx].set(upd_su)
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
            snapshot_times=part.snapshot_times,
            use_ibp_only=part.use_ibp_only,
            build_time_s=part.build_time_s,
            src_ls=new_src_ls,
            src_us=new_src_us,
            _target_id=part._target_id,
            _target_fn=part._target_fn,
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
    src_ls_list = [L0]
    src_us_list = [U0]
    a_list = [a0]
    c_list = [c0]
    lm_list = [float(lm0)]
    history: list[float] | None = (
        [float(jnp.logaddexp(lm0, log_mass_tail))] if record_history else None
    )

    snap_set = set(snapshot_ks) if snapshot_ks is not None else set()
    snaps: dict[int, TiltedPartition] | None = {} if snap_set else None
    snap_times: dict[int, float] = {}
    cached_b = ibp_bounder if use_ibp_only else full_bounder
    lower_opt_cache: dict[tuple[int, float], Any] = {}
    target_id = id(o_fn)

    def _make_part(apply_alpha: bool = False, elapsed_s: float = float("nan")) -> TiltedPartition:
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
            m_global=float(m_global),
            use_ibp_only=bool(use_ibp_only),
            build_time_s=float(elapsed_s),
            src_ls=jnp.stack(src_ls_list),
            src_us=jnp.stack(src_us_list),
            _target_id=target_id,
            _target_fn=o_fn,
            _bounder=cached_b,
            _alpha_bounder=alpha_bounder,
            _n_alpha=n_alpha,
            _eval_o_batch=eval_o_batch,
            _lower_vmap=lower_vmap,
            _lower_opt_cache=lower_opt_cache,
        )
        if apply_alpha:
            p = _apply_alpha_if_enabled(p)
            p.log_masses.block_until_ready()
            p.build_time_s = float(time.perf_counter() - t_build_start - snap_overhead_s)
        return p

    if snaps is not None and 1 in snap_set:
        t_s0 = time.perf_counter()
        snaps[1] = _make_part(
            apply_alpha=(alpha_top_m > 0),
            elapsed_s=t_s0 - t_build_start - snap_overhead_s,
        )
        snap_times[1] = snaps[1].build_time_s
        snap_overhead_s += time.perf_counter() - t_s0

    # Dyadic checkpoints >= alpha_top_m for mid-refinement alpha-CROWN refresh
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
        lmo.block_until_ready()
        for pos, bi in enumerate(top_i):
            new_lm = float(lmo[pos])
            if new_lm < lm_list[bi]:
                src_ls_list[bi] = ls_list[bi]
                src_us_list[bi] = us_list[bi]
            a_list[bi] = ao[pos]
            c_list[bi] = co[pos]
            lm_list[bi] = new_lm

    for step_idx in range(max_boxes - 1):
        k_star = max(range(len(lm_list)), key=lm_list.__getitem__)
        l_p, u_p, a_p, c_p, lm_p, sl_p, su_p = _eval_split(
            ls_list[k_star],
            us_list[k_star],
            a_list[k_star],
            c_list[k_star],
            src_ls_list[k_star],
            src_us_list[k_star],
        )
        ls_list[k_star], us_list[k_star], a_list[k_star], c_list[k_star] = (
            l_p[0],
            u_p[0],
            a_p[0],
            c_p[0],
        )
        src_ls_list[k_star], src_us_list[k_star] = sl_p[0], su_p[0]
        lm_list[k_star] = float(lm_p[0])
        ls_list.append(l_p[1])
        us_list.append(u_p[1])
        src_ls_list.append(sl_p[1])
        src_us_list.append(su_p[1])
        a_list.append(a_p[1])
        c_list.append(c_p[1])
        lm_list.append(float(lm_p[1]))
        cur_k = step_idx + 2
        if cur_k in refresh_ks:
            _refresh_in_place(cur_k)
        if snaps is not None and cur_k in snap_set:
            t_s0 = time.perf_counter()
            need_snap_alpha = (
                alpha_top_m > 0
                and cur_k >= alpha_top_m
                and cur_k not in refresh_ks
            )
            snaps[cur_k] = _make_part(
                apply_alpha=need_snap_alpha,
                elapsed_s=t_s0 - t_build_start - snap_overhead_s,
            )
            snap_times[cur_k] = snaps[cur_k].build_time_s
            snap_overhead_s += time.perf_counter() - t_s0
        if history is not None:
            all_lm = jnp.concatenate(
                [jnp.asarray(lm_list, dtype=jnp.float64), jnp.array([log_mass_tail])]
            )
            history.append(float(jax.scipy.special.logsumexp(all_lm)))

    if opt_batch_jit is not None and max_boxes not in refresh_ks:
        _refresh_in_place(max_boxes)
    total_build_s = float(time.perf_counter() - t_build_start - snap_overhead_s)
    snap_times[max_boxes] = total_build_s
    final_part = _make_part(apply_alpha=False, elapsed_s=total_build_s)
    final_part.log_u_history = history
    final_part.snapshots = snaps
    final_part.snapshot_times = snap_times
    _validate_partition(final_part)
    return final_part


def compute_certified_evidence_bounds(
    o_fn: Callable[[jax.Array], jax.Array],
    part: TiltedPartition,
    use_ibp_only: bool | None = None,
    alpha_top_m: int = 0,
    alpha_steps: int = 6,
    alpha_lr: float = 0.6,
) -> dict[str, float]:
    """
    Compute float64 estimates of the real-arithmetic [log L_tot, log U_tot]
    enclosure of log Z by running sign=-1.0 bound propagation across all interior
    boxes. Optionally tightens the lower bound on the top-M highest-mass boxes
    via sound alpha-CROWN tangent-point optimization.
    """
    _validate_partition(part)
    _validate_target_match(o_fn, part)
    if use_ibp_only is None:
        ibp_mode = bool(part.use_ibp_only)
    else:
        ibp_mode = bool(use_ibp_only)
        if ibp_mode != bool(part.use_ibp_only):
            raise ValueError(
                f"use_ibp_only={ibp_mode} does not match partition mode "
                f"part.use_ibp_only={part.use_ibp_only}."
            )

    same_target = True
    dim = int(part.mu0.shape[0])
    zeros_d = jnp.zeros((dim,), dtype=jnp.float64)

    if ibp_mode:
        if same_target and part._lower_vmap is not None:
            lower_a, lower_c, lower_lms = part._lower_vmap(part.ls, part.us)
        else:
            bounder = (
                part._bounder
                if (same_target and part._bounder is not None)
                else make_ibp_bounder(o_fn, dim)
            )

            @jax.jit
            def _lower_box_ibp(
                l_b: jax.Array, u_b: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                a_neg, c_neg = bounder(l_b, u_b, -1.0)
                lm = tilted_gaussian_box_log_mass(
                    l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
                )
                return -a_neg, -c_neg, lm

            lower_a, lower_c, lower_lms = jax.vmap(_lower_box_ibp)(part.ls, part.us)
    else:
        if same_target and part._lower_vmap is not None:
            lower_a, lower_c, lower_lms = part._lower_vmap(part.ls, part.us)
        else:
            full_bounder = (
                part._bounder
                if (same_target and part._bounder is not None)
                else _make_crown_with_ibp_bounder(o_fn, dim)
            )

            @jax.jit
            def _lower_box_log_mass(
                l_b: jax.Array, u_b: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                a_neg, c_neg, c_ibp_neg = full_bounder(l_b, u_b, -1.0)
                lm_cr = tilted_gaussian_box_log_mass(
                    l_b, u_b, -a_neg, -c_neg, part.mu0, part.sigma0
                )
                lm_ibp = tilted_gaussian_box_log_mass(
                    l_b, u_b, zeros_d, -c_ibp_neg, part.mu0, part.sigma0
                )
                use_cr = jnp.isfinite(lm_cr) & (lm_cr >= lm_ibp)
                return (
                    jnp.where(use_cr, -a_neg, zeros_d),
                    jnp.where(use_cr, -c_neg, -c_ibp_neg),
                    jnp.where(use_cr, lm_cr, lm_ibp),
                )

            lower_a, lower_c, lower_lms = jax.vmap(_lower_box_log_mass)(part.ls, part.us)

        if alpha_top_m > 0 and alpha_steps > 0:
            if same_target and part._alpha_bounder is not None and part._n_alpha > 0:
                alpha_b, n_alpha = part._alpha_bounder, part._n_alpha
            else:
                alpha_b, n_alpha = _make_alpha_crown_with_ibp_bounder(o_fn, dim)
            if n_alpha > 0:
                m = min(int(part.ls.shape[0]), int(alpha_top_m))
                top_idx = jnp.asarray(
                    np.argsort(np.asarray(part.log_masses, dtype=np.float64))[-m:],
                    dtype=jnp.int32,
                )
                cache_key = (int(alpha_steps), float(alpha_lr))
                if (
                    same_target
                    and part._lower_opt_cache is not None
                    and cache_key in part._lower_opt_cache
                ):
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
                    if same_target and part._lower_opt_cache is not None:
                        part._lower_opt_cache[cache_key] = lower_opt_jit
                a_opt, c_opt, lm_opt = lower_opt_jit(
                    part.ls[top_idx],
                    part.us[top_idx],
                    lower_a[top_idx],
                    lower_c[top_idx],
                    lower_lms[top_idx],
                )
                lower_a = lower_a.at[top_idx].set(a_opt)
                lower_c = lower_c.at[top_idx].set(c_opt)
                lower_lms = lower_lms.at[top_idx].set(lm_opt)

    lower_lms.block_until_ready()
    if not bool(jnp.all(jnp.isfinite(lower_lms))):
        raise RuntimeError("Non-finite lower box log-mass encountered during bound computation.")

    # Cache lower planes on partition for runtime lower-bound spot checks
    part.lower_a = lower_a
    part.lower_c = lower_c

    log_z_lower = float(jax.scipy.special.logsumexp(lower_lms))
    all_upper = jnp.concatenate(
        [part.log_masses, jnp.array([part.log_mass_tail], dtype=jnp.float64)]
    )
    log_z_upper = float(jax.scipy.special.logsumexp(all_upper))
    if not (math.isfinite(log_z_lower) and math.isfinite(log_z_upper)):
        raise RuntimeError(
            f"Non-finite evidence bounds: log_z_lower={log_z_lower}, log_z_upper={log_z_upper}"
        )
    if log_z_lower > log_z_upper + 1e-9:
        raise RuntimeError(
            f"Invalid enclosure order: log_z_lower ({log_z_lower}) > log_z_upper ({log_z_upper})"
        )
    return {
        "log_z_lower_certified": log_z_lower,
        "log_z_upper_certified": log_z_upper,
        "enclosure_width": log_z_upper - log_z_lower,
    }


def _sample_local_exp_quad_batch_np(
    lam: np.ndarray, w: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """
    Vectorized exact 1D draws of t in [0, w] from density proportional to
    exp(-lam*t - 0.5*t^2) for lam >= 0, w in (0, +inf].
    Dispatches by local interval geometry with open float64 uniforms.
    """
    from scipy.special import erf as sp_erf, ndtri as sp_ndtri

    n = lam.shape[0]
    out = np.empty(n, dtype=np.float64)
    is_inf = np.isposinf(w)
    lw = np.where(is_inf, np.inf, lam * w)

    icdf_mask = (lam < 1.0) & (w > 1.0)
    unif_mask = (~icdf_mask) & ((lam < 1.0) | (lw < 1e-6))
    te_mask = (~icdf_mask) & (~unif_mask)

    if np.any(icdf_mask):
        la = lam[icdf_mask]
        wb = w[icdf_mask]
        pa = 0.5 * (1.0 + sp_erf(la * _INV_SQRT2))
        pb = np.where(np.isposinf(wb), 1.0, 0.5 * (1.0 + sp_erf((la + wb) * _INV_SQRT2)))
        u = rng.uniform(_OPEN_U_MIN, _OPEN_U_MAX, size=la.shape[0])
        z = sp_ndtri(np.clip(pa + u * (pb - pa), _OPEN_U_MIN, _OPEN_U_MAX))
        out[icdf_mask] = np.clip(z - la, 0.0, wb)

    if np.any(unif_mask):
        idx = np.where(unif_mask)[0]
        la = lam[idx]
        wb = w[idx]
        rem = np.arange(idx.shape[0])
        res = np.empty(idx.shape[0], dtype=np.float64)
        while rem.size > 0:
            t = rng.uniform(0.0, wb[rem])
            log_acc = -la[rem] * t - 0.5 * (t**2)
            u2 = rng.uniform(_OPEN_U_MIN, 1.0, size=rem.size)
            acc = np.log(u2) <= log_acc
            res[rem[acc]] = t[acc]
            rem = rem[~acc]
        out[idx] = np.clip(res, 0.0, wb)

    if np.any(te_mask):
        idx = np.where(te_mask)[0]
        la = lam[idx]
        wb = w[idx]
        one_minus_exp = np.where(
            np.isposinf(wb), 1.0, -np.expm1(-np.minimum(la * wb, 745.0))
        )
        rem = np.arange(idx.shape[0])
        res = np.empty(idx.shape[0], dtype=np.float64)
        while rem.size > 0:
            u1 = rng.uniform(_OPEN_U_MIN, _OPEN_U_MAX, size=rem.size)
            t = -np.log1p(-u1 * one_minus_exp[rem]) / la[rem]
            log_acc = -0.5 * (t**2)
            u2 = rng.uniform(_OPEN_U_MIN, 1.0, size=rem.size)
            acc = np.log(u2) <= log_acc
            res[rem[acc]] = t[acc]
            rem = rem[~acc]
        out[idx] = np.clip(res, 0.0, wb)

    return out


def _sample_std_trunc_normal_batch_np(
    a_np: np.ndarray, b_np: np.ndarray, rng_or_seed: np.random.Generator | int
) -> np.ndarray:
    """Exact 1D standard truncated normal on [a, b] (including half-lines & narrow boxes)."""
    from scipy.special import erf as sp_erf, ndtri as sp_ndtri

    rng = (
        rng_or_seed
        if isinstance(rng_or_seed, np.random.Generator)
        else np.random.default_rng(rng_or_seed)
    )
    a_np = np.asarray(a_np, dtype=np.float64)
    b_np = np.asarray(b_np, dtype=np.float64)
    out = np.empty_like(a_np, dtype=np.float64)

    pos_mask = a_np >= 0.0
    neg_mask = b_np <= 0.0
    straddle = (~pos_mask) & (~neg_mask)
    narrow_s = straddle & ((b_np - a_np) < 1e-3)
    wide_s = straddle & (~narrow_s)

    if np.any(pos_mask):
        a_p = a_np[pos_mask]
        w_p = b_np[pos_mask] - a_p
        out[pos_mask] = a_p + _sample_local_exp_quad_batch_np(a_p, w_p, rng)

    if np.any(neg_mask):
        b_n = b_np[neg_mask]
        w_n = b_n - a_np[neg_mask]
        out[neg_mask] = b_n - _sample_local_exp_quad_batch_np(-b_n, w_n, rng)

    if np.any(narrow_s):
        idx = np.where(narrow_s)[0]
        a_n = a_np[idx]
        b_n = b_np[idx]
        rem = np.arange(idx.shape[0])
        res = np.empty(idx.shape[0], dtype=np.float64)
        while rem.size > 0:
            z = rng.uniform(a_n[rem], b_n[rem])
            u2 = rng.uniform(_OPEN_U_MIN, 1.0, size=rem.size)
            acc = np.log(u2) <= -0.5 * (z**2)
            res[rem[acc]] = z[acc]
            rem = rem[~acc]
        out[idx] = np.clip(res, a_n, b_n)

    if np.any(wide_s):
        a_w = a_np[wide_s]
        b_w = b_np[wide_s]
        pa = np.where(np.isneginf(a_w), 0.0, 0.5 * (1.0 + sp_erf(a_w * _INV_SQRT2)))
        pb = np.where(np.isposinf(b_w), 1.0, 0.5 * (1.0 + sp_erf(b_w * _INV_SQRT2)))
        u = rng.uniform(_OPEN_U_MIN, _OPEN_U_MAX, size=a_w.shape[0])
        out[wide_s] = np.clip(
            sp_ndtri(np.clip(pa + u * (pb - pa), _OPEN_U_MIN, _OPEN_U_MAX)),
            a_w,
            b_w,
        )

    return out


def _sample_tilted_boxes_batch_np(
    l_np: np.ndarray,
    u_np: np.ndarray,
    a_np: np.ndarray,
    mu0_np: np.ndarray,
    sigma0_np: np.ndarray,
    seed: int,
) -> np.ndarray:
    """
    Exact vectorized local-coordinate draws from tilted truncated Gaussians
    exp(i(x) + a^T x) |_[l, u] with zero cancellation on narrow boxes or extreme tilts.
    """
    rng = np.random.default_rng(seed)
    shape = l_np.shape
    l_f = l_np.reshape(-1)
    u_f = u_np.reshape(-1)
    a_f = a_np.reshape(-1)
    mu_f = np.broadcast_to(mu0_np[None, :], shape).reshape(-1)
    sig_f = np.broadcast_to(sigma0_np[None, :], shape).reshape(-1)

    yl = (l_f - mu_f) / sig_f
    yu = (u_f - mu_f) / sig_f
    w = (u_f - l_f) / sig_f
    g = sig_f * a_f

    out = np.empty_like(l_f)
    left_m = g <= yl
    right_m = g >= yu
    mid_m = (~left_m) & (~right_m)

    if np.any(left_m):
        t = _sample_local_exp_quad_batch_np(yl[left_m] - g[left_m], w[left_m], rng)
        out[left_m] = np.clip(l_f[left_m] + sig_f[left_m] * t, l_f[left_m], u_f[left_m])

    if np.any(right_m):
        t = _sample_local_exp_quad_batch_np(g[right_m] - yu[right_m], w[right_m], rng)
        out[right_m] = np.clip(u_f[right_m] - sig_f[right_m] * t, l_f[right_m], u_f[right_m])

    if np.any(mid_m):
        mt_m = np.clip(mu_f[mid_m] + (sig_f[mid_m] ** 2) * a_f[mid_m], l_f[mid_m], u_f[mid_m])
        a_m = (l_f[mid_m] - mt_m) / sig_f[mid_m]
        b_m = (u_f[mid_m] - mt_m) / sig_f[mid_m]
        z_m = _sample_std_trunc_normal_batch_np(a_m, b_m, rng)
        out[mid_m] = np.clip(
            mt_m + sig_f[mid_m] * z_m, l_f[mid_m], u_f[mid_m]
        )

    return out.reshape(shape)


def _sample_exact_tail_slabs_batch_np(
    n_ext: int,
    L0: jax.Array,
    U0: jax.Array,
    mu0: jax.Array,
    sigma0: jax.Array,
    seed: int,
) -> np.ndarray:
    """Exact O(d) vectorized batch draw from Gaussian prior restricted to R^d \\ [L0, U0]."""
    from scipy.special import expit as sp_expit

    rng = np.random.default_rng(seed)
    L0_np = np.asarray(L0, dtype=np.float64)
    U0_np = np.asarray(U0, dtype=np.float64)
    mu0_np = np.asarray(mu0, dtype=np.float64)
    sigma0_np = np.asarray(sigma0, dtype=np.float64)
    d = L0_np.shape[0]
    a0 = (L0_np - mu0_np) / sigma0_np
    b0 = (U0_np - mu0_np) / sigma0_np

    log_in = np.asarray(
        log_std_normal_interval_prob(jnp.asarray(a0), jnp.asarray(b0)), dtype=np.float64
    )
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

    # Dispatch EVERY truncated coordinate by interval geometry using the single advancing rng
    for j in range(d):
        mask_in = j < j_stars
        if np.any(mask_in):
            m_in = int(np.sum(mask_in))
            z[mask_in, j] = _sample_std_trunc_normal_batch_np(
                np.full(m_in, a0[j], dtype=np.float64),
                np.full(m_in, b0[j], dtype=np.float64),
                rng,
            )
        mask_out = j == j_stars
        if np.any(mask_out):
            m = int(np.sum(mask_out))
            p_left = float(sp_expit(float(log_left[j] - log_right[j])))
            go_left = rng.uniform(0.0, 1.0, size=m) < p_left
            lo_arr = np.where(go_left, -np.inf, b0[j])
            hi_arr = np.where(go_left, a0[j], np.inf)
            z[mask_out, j] = _sample_std_trunc_normal_batch_np(
                lo_arr, hi_arr, rng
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
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Fast exact batched proposal sampler in local coordinates (zero per-K XLA recompilation)."""
    K = int(ls.shape[0])
    all_log_masses = jnp.concatenate(
        [log_masses, jnp.asarray([log_mass_tail], dtype=jnp.float64)]
    )
    k_cat, k_draw, k_tail, k_acc = jax.random.split(rng_key, 4)
    box_ids = jax.random.categorical(k_cat, all_log_masses, shape=(n_proposals,))
    u_acc = jax.random.uniform(k_acc, (n_proposals,), minval=_OPEN_U_MIN, maxval=1.0)

    is_interior = box_ids < K
    safe_ids = jnp.minimum(box_ids, K - 1)
    l_sel = ls[safe_ids]  # (N, d)
    u_sel = us[safe_ids]  # (N, d)
    a_sel = a_tilts[safe_ids]  # (N, d)
    c_sel = c_tilts[safe_ids]  # (N,)

    seed_int = int(jax.random.bits(k_draw))
    xs_int_np = _sample_tilted_boxes_batch_np(
        np.asarray(l_sel, dtype=np.float64),
        np.asarray(u_sel, dtype=np.float64),
        np.asarray(a_sel, dtype=np.float64),
        np.asarray(mu0, dtype=np.float64),
        np.asarray(sigma0, dtype=np.float64),
        seed_int,
    )
    xs_int = jnp.asarray(xs_int_np, dtype=jnp.float64)
    log_env_int = jnp.sum(a_sel * xs_int, axis=-1) + c_sel

    if bool(jnp.all(is_interior)):
        return xs_int, log_env_int, u_acc, box_ids, is_interior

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
    return xs, log_env, u_acc, box_ids, is_interior


def sample_exact_os_star(
    o_fn: Callable[[jax.Array], jax.Array],
    part: TiltedPartition,
    rng_key: jax.Array,
    n_proposals: int = 8192,
    tol: float = 1e-9,
    fail_on_violation: bool = True,
) -> tuple[jax.Array, dict[str, float]]:
    """
    Batched Exact OS* Rejection Sampler (float64 implementation).
    Every accepted draw is i.i.d. from p(x) on all of R^d (zero burn-in).
    Validates partition, finite positions/envelopes, and upper/lower domination.
    Raises RuntimeError if soundness_violations > 0 and fail_on_violation=True.
    """
    _validate_partition(part)
    _validate_target_match(o_fn, part)
    all_log_masses = jnp.concatenate(
        [part.log_masses, jnp.array([part.log_mass_tail], dtype=jnp.float64)]
    )
    log_u_tot = float(jax.scipy.special.logsumexp(all_log_masses))

    xs, log_env_o, u_acc, box_ids, is_interior = _sample_proposals_batch_impl(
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
    eval_fn = (
        part._eval_o_batch
        if part._eval_o_batch is not None
        else jax.jit(jax.vmap(o_fn))
    )
    log_true_o = eval_fn(xs)

    # Genuine zero-density points (log_true_o == -inf) are valid and rejected;
    # non-finite xs, non-finite log_env_o, NaN or +inf log_true_o, or upper exceedance are violations.
    xs_finite = jnp.all(jnp.isfinite(xs), axis=-1)
    env_finite = jnp.isfinite(log_env_o)
    true_invalid = jnp.isnan(log_true_o) | jnp.isposinf(log_true_o)
    gap = log_true_o - log_env_o
    above_zero = (~true_invalid) & env_finite & (gap > 0.0)
    above_tol = (~true_invalid) & env_finite & (gap > tol)
    viol_mask = (~xs_finite) | (~env_finite) | true_invalid | above_tol

    n_viol = int(jnp.sum(viol_mask))
    n_above_zero = int(jnp.sum(above_zero))
    n_tail = int(jnp.sum(~is_interior))
    max_upper_gap = float(jnp.max(gap))

    # Spot-check lower planes on interior proposals if available on partition
    lower_violations = 0
    min_lower_gap = float("nan")
    if part.lower_a is not None and part.lower_c is not None and bool(jnp.any(is_interior)):
        int_idx = jnp.where(is_interior)[0]
        b_int = box_ids[int_idx]
        xs_i = xs[int_idx]
        log_low = jnp.sum(part.lower_a[b_int] * xs_i, axis=-1) + part.lower_c[b_int]
        low_gap = log_true_o[int_idx] - log_low
        lower_violations = int(jnp.sum((~jnp.isfinite(log_low)) | (low_gap < -tol)))
        min_lower_gap = float(jnp.min(low_gap))

    if fail_on_violation and (n_viol > 0 or lower_violations > 0):
        raise RuntimeError(
            f"Soundness verification failed: upper_violations={n_viol}, "
            f"lower_violations={lower_violations}, max_upper_gap={max_upper_gap:.3e}, "
            f"min_lower_gap={min_lower_gap:.3e}"
        )

    accepted_mask = (~viol_mask) & (jnp.log(u_acc) <= gap)
    exact_draws = xs[accepted_mask]
    n_acc = int(exact_draws.shape[0])
    acc_rate = float(n_acc / n_proposals)
    zero_accepts = n_acc == 0
    # Unfloored log plug-in estimator: -inf when n_acc == 0 (never silently floored)
    log_z_hat = float("-inf") if zero_accepts else float(log_u_tot + math.log(acc_rate))
    # Exact 95% Clopper-Pearson upper limit on log Z when n_acc == 0
    p_upper_95 = 1.0 - (0.05 ** (1.0 / n_proposals)) if zero_accepts else float("nan")
    log_z_upper_95 = (
        float(log_u_tot + math.log(p_upper_95)) if zero_accepts else float("nan")
    )
    return exact_draws, {
        "n_proposals": float(n_proposals),
        "n_exact_draws": float(n_acc),
        "accept_rate": acc_rate,
        "zero_accepts": float(1.0 if zero_accepts else 0.0),
        "soundness_violations": float(n_viol),
        "lower_violations": float(lower_violations),
        "n_above_zero": float(n_above_zero),
        "n_tail_draws": float(n_tail),
        "max_upper_gap": max_upper_gap,
        "min_lower_gap": min_lower_gap,
        "log_z_upper_certified": log_u_tot,
        "log_z_hat": log_z_hat,
        "log_z_upper_95": log_z_upper_95,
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
