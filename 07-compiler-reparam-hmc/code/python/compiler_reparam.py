"""White-Box Compiler-Pass Reparameterization & Local Flattening for HMC/NUTS.

Given an arbitrary JAX-traceable log-density ``log_prob(theta)`` on R^d, this module
executes a strictly frozen Phase-1 compiler pipeline that synthesizes a smooth,
surjective diffeomorphism

    theta = T(z) = (T_nc o T_flat o T_aff)(z),   T : R^d -> R^d,

with closed-form inverse T^{-1}(theta) and exact log-determinant Jacobian
log |det DT(z)| (conditionally permutation-equivariant when earlier passes have
unique-maximum, tie-free outputs and d <= 64 full axis probing):

  Pass 1 (T_nc): White-box jaxpr inspection + exact Hessian/third-derivative
      funnel detection. Identifies multiple hierarchical scale parents, location
      parents, and per-child optimal partial non-centering exponents
      lambda_i* = alpha_ik * A_ik exp(-2 alpha_ik c_k) / (A_ik exp(-2 alpha_ik c_k) + B_ik)
      balancing prior and likelihood precision.

  Pass 2a (T_flat): Score-nonlinearity gate + third-derivative directed ridge
      detection + reverse-topological peeling. Constructs a unit-Jacobian
      (log |det DT_flat| = 0) monotone triangular quadratic map that flattens
      curved ridges (e.g., Rosenbrock chains) in O(d) gradient evaluations.

  Pass 2b (T_aff): Regularized Laplace symmetric square-root whitening
      (w = w* + Sigma^{1/2} z), preserving conditional permutation equivariance.

  Pass 3 (Empirical Gate & Tiered Warmup): A 3-gradient, permutation-invariant
      score-discrepancy probe rho_aff at z = +/- 1/sqrt(d) disables Pass 2b
      (setting T_aff = Id) whenever rho_aff > 0.40 (empirical heuristic
      threshold), mitigating non-centered MAP-inflation regressions. When Pass
      2b is accepted with rho_aff <= 0.10 (empirical threshold), Phase 2 uses
      lightweight warmup (150 steps instead of 400).

All target evaluations (value, gradient, Hessian-vector products) during Phase 1
are metered honestly in gradient-evaluation equivalents so downstream MCMC
benchmarks can report strictly total-cost-accounted efficiency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Gradient-evaluation meter (total-cost accounting)
# ---------------------------------------------------------------------------


@dataclass
class GradCounter:
    """Honest accounting of target evaluations in gradient-evaluation equivalents.

    Weighted gradient-equivalent conventions:
      - 1 value_and_grad call    = 1 grad eval  (primitive: plain_grad)
      - 1 subgraph taint grad    = 1 grad eval  (primitive: subgraph_ad)
      - 1 nested directional AD  = 4 grad evals (primitive: directional_ad)
      - 1 full d x d Hessian     = 2 * d grad evals (primitive: hessian)
      - 1 grad(trace(Hessian))   = 2 * d grad evals (primitive: trace_hess_grad)

    Raw primitive counts are recorded alongside weighted gradient equivalents.
    """

    grad_evals: int = 0
    breakdown: dict[str, int] = field(default_factory=dict)
    primitive_counts: dict[str, int] = field(default_factory=dict)
    optimizer_runs: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        label: str,
        n: int,
        primitive: str = "plain_grad",
        prim_count: int | None = None,
    ) -> None:
        n_int = int(n)
        p_int = int(n if prim_count is None else prim_count)
        self.grad_evals += n_int
        self.breakdown[label] = self.breakdown.get(label, 0) + n_int
        self.primitive_counts[primitive] = self.primitive_counts.get(primitive, 0) + p_int


# ---------------------------------------------------------------------------
# White-box jaxpr inspection
# ---------------------------------------------------------------------------


SCALE_PRIMITIVES = {"exp", "exp2", "expm1", "pow"}


def _jaxpr_has_primitive(jaxpr: Any, names: set[str]) -> bool:
    """Recursively inspect a JAX Jaxpr (including sub-jaxprs) for primitive names."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name in names:
            return True
        for val in eqn.params.values():
            if hasattr(val, "eqns"):
                if _jaxpr_has_primitive(val, names):
                    return True
            elif hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns"):
                if _jaxpr_has_primitive(val.jaxpr, names):
                    return True
    return False


def _eqn_has_primitive(eqn: Any, names: set[str]) -> bool:
    """Check whether a top-level equation or any nested sub-jaxpr uses a target primitive."""
    if eqn.primitive.name in names:
        return True
    for val in eqn.params.values():
        if hasattr(val, "eqns") and _jaxpr_has_primitive(val, names):
            return True
        if hasattr(val, "jaxpr") and hasattr(val.jaxpr, "eqns") and _jaxpr_has_primitive(val.jaxpr, names):
            return True
    return False


def inspect_jaxpr_for_scale_ops(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    counter: GradCounter | None = None,
) -> dict[str, Any]:
    """Static white-box inspection + dataflow taint analysis on the traced jaxpr.

    Identifies (1) whether any scale primitive (`exp`, `exp2`, `expm1`, `pow`,
    including nested `jit`/`softplus` sub-jaxprs) exists in the traced
    computation graph, and (2) a probe-based estimate of the input coordinate indices
    `exp_coords` that flow into those primitives.
    """
    try:
        x0 = jnp.zeros((dim,), dtype=jnp.float64)
        closed = jax.make_jaxpr(log_prob_fn)(x0)
        has_exp = _jaxpr_has_primitive(closed.jaxpr, SCALE_PRIMITIVES)
        n_eqns = len(closed.jaxpr.eqns)
        if not has_exp:
            return {"has_exp": False, "n_eqns": int(n_eqns), "traced": True, "exp_coords": ()}

        exp_in_vars = []
        for eqn in closed.jaxpr.eqns:
            if _eqn_has_primitive(eqn, SCALE_PRIMITIVES):
                for v in eqn.invars:
                    if hasattr(v, "aval") and type(v).__name__ != "Literal":
                        exp_in_vars.append(v)

        exp_coords: tuple[int, ...] = tuple(range(dim))
        if exp_in_vars:
            from jax.extend.core import Jaxpr, ClosedJaxpr  # type: ignore

            seen_ids: set[int] = set()
            unique_vars = []
            for v in exp_in_vars:
                if hasattr(v, "aval") and id(v) not in seen_ids:
                    seen_ids.add(id(v))
                    unique_vars.append(v)

            if unique_vars:
                sub_jaxpr = Jaxpr(
                    constvars=closed.jaxpr.constvars,
                    invars=closed.jaxpr.invars,
                    outvars=unique_vars,
                    eqns=closed.jaxpr.eqns,
                )
                sub_closed = ClosedJaxpr(sub_jaxpr, closed.consts)

                def _sum_exp_inputs(x: jax.Array) -> jax.Array:
                    outs = jax.core.eval_jaxpr(sub_closed.jaxpr, sub_closed.consts, x)
                    total = jnp.asarray(0.0, dtype=jnp.float64)
                    for o in outs:
                        o_f = jnp.asarray(o, dtype=jnp.float64)
                        total = total + jnp.sum(o_f + 0.37 * (o_f ** 2))
                    return total

                x_probe = jnp.full((dim,), 0.13, dtype=jnp.float64)
                g_taint = np.asarray(jax.grad(_sum_exp_inputs)(x_probe), dtype=jnp.float64)
                if counter is not None:
                    counter.add("pass1_jaxpr_taint_subgraph_grad", 1, primitive="subgraph_ad", prim_count=1)
                if np.all(np.isfinite(g_taint)):
                    tainted = tuple(int(k) for k in range(dim) if abs(g_taint[k]) > 1e-12)
                    if tainted:
                        exp_coords = tainted

        return {
            "has_exp": True,
            "n_eqns": int(n_eqns),
            "traced": True,
            "exp_coords": exp_coords,
        }
    except Exception:
        return {"has_exp": True, "n_eqns": 0, "traced": False, "exp_coords": tuple(range(dim))}


# ---------------------------------------------------------------------------
# Layer specifications (frozen dataclasses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PartialNonCenterSpec:
    """Frozen Pass-1 multi-group partial non-centering specification.

    For each child i in child_indices (with scale parent k = scale_parent[i],
    exponent lam = lambdas[i], reference center c_k = parent_centers[i], and
    optional location parent m = loc_parent[i] with weight c_im = loc_weight[i]):

        theta_i = loc_weight_i * u_m + exp(lam_i * (u_k - c_k)) * u_i

    For all non-child indices j, theta_j = u_j.
    """

    dim: int
    active: bool
    child_indices: tuple[int, ...] = ()
    scale_parents: tuple[int, ...] = ()
    lambdas: tuple[float, ...] = ()
    parent_centers: tuple[float, ...] = ()
    loc_parents: tuple[int, ...] = ()  # -1 if none
    loc_weights: tuple[float, ...] = ()

    def forward_u_to_theta(self, u: jax.Array) -> jax.Array:
        if not self.active or not self.child_indices:
            return u
        idx = jnp.asarray(self.child_indices, dtype=jnp.int32)
        sp = jnp.asarray(self.scale_parents, dtype=jnp.int32)
        lam = jnp.asarray(self.lambdas, dtype=jnp.float64)
        ck = jnp.asarray(self.parent_centers, dtype=jnp.float64)
        lp = jnp.asarray(self.loc_parents, dtype=jnp.int32)
        lw = jnp.asarray(self.loc_weights, dtype=jnp.float64)

        has_loc = lp >= 0
        safe_lp = jnp.where(has_loc, lp, 0)
        loc_shift = jnp.where(has_loc, lw * u[safe_lp], 0.0)
        scale = jnp.exp(lam * (u[sp] - ck))
        new_vals = loc_shift + scale * u[idx]
        return u.at[idx].set(new_vals)

    def inverse_theta_to_u(self, theta: jax.Array) -> jax.Array:
        if not self.active or not self.child_indices:
            return theta
        idx = jnp.asarray(self.child_indices, dtype=jnp.int32)
        sp = jnp.asarray(self.scale_parents, dtype=jnp.int32)
        lam = jnp.asarray(self.lambdas, dtype=jnp.float64)
        ck = jnp.asarray(self.parent_centers, dtype=jnp.float64)
        lp = jnp.asarray(self.loc_parents, dtype=jnp.int32)
        lw = jnp.asarray(self.loc_weights, dtype=jnp.float64)

        has_loc = lp >= 0
        safe_lp = jnp.where(has_loc, lp, 0)
        loc_shift = jnp.where(has_loc, lw * theta[safe_lp], 0.0)
        inv_scale = jnp.exp(-lam * (theta[sp] - ck))
        new_vals = inv_scale * (theta[idx] - loc_shift)
        return theta.at[idx].set(new_vals)

    def log_abs_det_jac(self, u: jax.Array) -> jax.Array:
        if not self.active or not self.child_indices:
            return jnp.asarray(0.0, dtype=jnp.float64)
        sp = jnp.asarray(self.scale_parents, dtype=jnp.int32)
        lam = jnp.asarray(self.lambdas, dtype=jnp.float64)
        ck = jnp.asarray(self.parent_centers, dtype=jnp.float64)
        return jnp.sum(lam * (u[sp] - ck))


@dataclass(frozen=True)
class RidgeFlattenSpec:
    """Frozen Pass-2a unit-Jacobian monotone triangular quadratic ridge map.

    Edges are stored in topological order (parent before child):
        u[child] = w[child] + q * u[parent]^2
    Because the DAG is acyclic, DT_flat is unit triangular and log |det DT_flat| = 0.
    """

    dim: int
    active: bool
    edges: tuple[tuple[int, int, float], ...] = ()  # (parent, child, q) in topological order

    def forward_w_to_u(self, w: jax.Array) -> jax.Array:
        if not self.active or not self.edges:
            return w
        u = w
        for parent, child, q in self.edges:
            u = u.at[child].set(w[child] + q * (u[parent] ** 2))
        return u

    def inverse_u_to_w(self, u: jax.Array) -> jax.Array:
        if not self.active or not self.edges:
            return u
        w = u
        for parent, child, q in reversed(self.edges):
            w = w.at[child].set(u[child] - q * (u[parent] ** 2))
        return w

    def log_abs_det_jac(self, w: jax.Array) -> jax.Array:
        del w
        return jnp.asarray(0.0, dtype=jnp.float64)


@dataclass(frozen=True)
class AffineWhitenSpec:
    """Frozen Pass-2b permutation-equivariant symmetric square-root whitening.

        w = loc + S @ z,   S = Sigma^{1/2} = V diag(lambda^{-1/2}) V^T.
    """

    dim: int
    loc: np.ndarray
    S: np.ndarray
    S_inv: np.ndarray
    log_abs_det: float

    def forward_z_to_w(self, z: jax.Array) -> jax.Array:
        loc_j = jnp.asarray(self.loc, dtype=jnp.float64)
        S_j = jnp.asarray(self.S, dtype=jnp.float64)
        return loc_j + S_j @ z

    def inverse_w_to_z(self, w: jax.Array) -> jax.Array:
        loc_j = jnp.asarray(self.loc, dtype=jnp.float64)
        S_inv_j = jnp.asarray(self.S_inv, dtype=jnp.float64)
        return S_inv_j @ (w - loc_j)

    def log_abs_det_jac(self, z: jax.Array) -> jax.Array:
        del z
        return jnp.asarray(self.log_abs_det, dtype=jnp.float64)


@dataclass(frozen=True)
class CompiledReparameterization:
    """Complete frozen diffeomorphism T = T_nc o T_flat o T_aff : R^d -> R^d."""

    dim: int
    nc_spec: PartialNonCenterSpec
    flat_spec: RidgeFlattenSpec
    aff_spec: AffineWhitenSpec
    jaxpr_info: dict[str, Any]
    compile_grad_evals: int
    grad_breakdown: dict[str, int]
    primitive_counts: dict[str, int] = field(default_factory=dict)
    optimizer_runs: list[dict[str, Any]] = field(default_factory=list)
    aff_active: bool = True
    rho_aff: float = 0.0
    kappa_P: float = 1.0
    aff_gate_reason: str = "accepted"
    flat_gate_reason: str = "skipped"
    recommended_warmup: int = 400

    @property
    def is_identity(self) -> bool:
        """True when all three transformation passes are inactive (exact identity map)."""
        return (not self.nc_spec.active) and (not self.flat_spec.active) and (not self.aff_active)

    def forward(self, z: jax.Array) -> jax.Array:
        """Map whitened/flattened z -> target theta."""
        z = jnp.asarray(z, dtype=jnp.float64)
        w = self.aff_spec.forward_z_to_w(z)
        u = self.flat_spec.forward_w_to_u(w)
        theta = self.nc_spec.forward_u_to_theta(u)
        return theta

    def inverse(self, theta: jax.Array) -> jax.Array:
        """Exact closed-form inverse: target theta -> flattened z."""
        theta = jnp.asarray(theta, dtype=jnp.float64)
        u = self.nc_spec.inverse_theta_to_u(theta)
        w = self.flat_spec.inverse_u_to_w(u)
        z = self.aff_spec.inverse_w_to_z(w)
        return z

    def log_abs_det_jac(self, z: jax.Array) -> jax.Array:
        """Exact log |det DT(z)|."""
        z = jnp.asarray(z, dtype=jnp.float64)
        w = self.aff_spec.forward_z_to_w(z)
        u = self.flat_spec.forward_w_to_u(w)
        return (
            self.aff_spec.log_abs_det_jac(z)
            + self.flat_spec.log_abs_det_jac(w)
            + self.nc_spec.log_abs_det_jac(u)
        )

    def pullback_log_prob(
        self,
        log_prob_fn: Callable[[jax.Array], jax.Array],
    ) -> Callable[[jax.Array], jax.Array]:
        """Exact pullback density log p_z(z) = log p(T(z)) + log |det DT(z)|."""
        def _lp_z(z: jax.Array) -> jax.Array:
            theta = self.forward(z)
            return log_prob_fn(theta) + self.log_abs_det_jac(z)

        return _lp_z

    def summary(self) -> dict[str, Any]:
        """Serializable metadata summary (strictly finite floats/ints)."""
        return {
            "dim": int(self.dim),
            "is_identity": bool(self.is_identity),
            "jaxpr_has_exp": bool(self.jaxpr_info.get("has_exp", False)),
            "exp_coords": [int(k) for k in self.jaxpr_info.get("exp_coords", ())],
            "nc_active": bool(self.nc_spec.active),
            "nc_num_children": int(len(self.nc_spec.child_indices)),
            "nc_num_parents": int(len(set(self.nc_spec.scale_parents))),
            "nc_lambda_min": float(min(self.nc_spec.lambdas)) if self.nc_spec.lambdas else 0.0,
            "nc_lambda_max": float(max(self.nc_spec.lambdas)) if self.nc_spec.lambdas else 0.0,
            "nc_child_indices": [int(i) for i in self.nc_spec.child_indices],
            "nc_scale_parents": [int(p) for p in self.nc_spec.scale_parents],
            "nc_lambdas": [float(l) for l in self.nc_spec.lambdas],
            "nc_parent_centers": [float(c) for c in self.nc_spec.parent_centers],
            "nc_loc_parents": [int(m) for m in self.nc_spec.loc_parents],
            "nc_loc_weights": [float(w) for w in self.nc_spec.loc_weights],
            "flat_active": bool(self.flat_spec.active),
            "flat_num_edges": int(len(self.flat_spec.edges)),
            "flat_edges": [
                {"parent": int(p), "child": int(c), "q": float(q)}
                for p, c, q in self.flat_spec.edges
            ],
            "flat_gate_reason": str(self.flat_gate_reason),
            "aff_active": bool(self.aff_active),
            "aff_loc": [float(v) for v in self.aff_spec.loc],
            "rho_aff": float(self.rho_aff) if np.isfinite(self.rho_aff) else 999.0,
            "kappa_P": float(self.kappa_P) if np.isfinite(self.kappa_P) else 1.0,
            "aff_gate_reason": str(self.aff_gate_reason),
            "recommended_warmup": int(self.recommended_warmup),
            "compile_grad_evals": int(self.compile_grad_evals),
            "grad_breakdown": {k: int(v) for k, v in self.grad_breakdown.items()},
            "optimizer_runs": self.optimizer_runs,
            "primitive_counts": {k: int(v) for k, v in self.primitive_counts.items()},
        }


# ---------------------------------------------------------------------------
# Pass 1: White-box jaxpr + Hessian/3rd-derivative multi-group partial NC
# ---------------------------------------------------------------------------


def _quick_lbfgs_mode(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    counter: GradCounter,
    label: str,
    x0: np.ndarray | None = None,
    maxiter: int = 35,
) -> np.ndarray:
    """Short L-BFGS-B mode finder with honest gradient metering."""
    vag_fn = jax.jit(jax.value_and_grad(log_prob_fn))
    init = np.zeros(dim, dtype=np.float64) if x0 is None else np.asarray(x0, dtype=np.float64)

    def _obj(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        counter.add(label, 1)
        v, g = vag_fn(jnp.asarray(x_np, dtype=jnp.float64))
        vf = float(v)
        gnp = np.asarray(g, dtype=np.float64)
        if not (np.isfinite(vf) and np.all(np.isfinite(gnp))):
            return 1e12, np.zeros(dim, dtype=np.float64)
        return -vf, -gnp

    res = minimize(
        _obj,
        init,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-9},
    )
    counter.optimizer_runs.append({
        "stage": label, "success": bool(res.success), "status": int(res.status),
        "message": str(res.message), "iterations": int(res.nit), "evaluations": int(res.nfev),
    })
    x_star = np.asarray(res.x, dtype=np.float64)
    if not np.all(np.isfinite(x_star)):
        return init
    return x_star


def _detect_partial_noncentering(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    jaxpr_info: dict[str, Any],
    counter: GradCounter,
) -> tuple[PartialNonCenterSpec, Callable[[jax.Array], jax.Array] | None]:
    """Pass 1: Detect centered hierarchical scale parents and optimal lambda_i*.

    Returns ``(nc_spec, marg_vol_penalty_fn)``. When hierarchical children remain
    centered or partially centered (lambda_i < alpha_i), ``marg_vol_penalty_fn(u)``
    supplies the exact Laplace marginalization volume term for Phase-1 mode
    finding so Pass 2b anchors at the typical set instead of collapsing into a
    funnel neck. Phase-2 sampling always targets the exact pullback density.
    """
    if not jaxpr_info.get("has_exp", False):
        return PartialNonCenterSpec(dim=dim, active=False), None

    hess_fn = jax.jit(jax.hessian(log_prob_fn))
    x0 = jnp.zeros((dim,), dtype=jnp.float64)

    # Step 1: Permutation-equivariant 3rd-derivative screening via grad(trace(-H))
    # For d <= 64, compute exact grad(-trace(H)); for d > 64, use Rademacher probes.
    if dim <= 64:
        def _neg_trace_h(x: jax.Array) -> jax.Array:
            return -jnp.trace(jax.hessian(log_prob_fn)(x))

        screen_grad = np.asarray(jax.jit(jax.grad(_neg_trace_h))(x0), dtype=np.float64)
        counter.add("pass1_screen_trace_grad", 2 * dim, primitive="trace_hess_grad", prim_count=1)
    else:
        rng = np.random.default_rng(0)
        screen_grad = np.zeros(dim, dtype=np.float64)
        n_rad = 6
        for _ in range(n_rad):
            v = jnp.asarray(rng.choice([-1.0, 1.0], size=dim), dtype=jnp.float64)

            def _quad_h(x: jax.Array) -> jax.Array:
                _, hv = jax.jvp(jax.grad(log_prob_fn), (x,), (v,))
                return -jnp.dot(v, hv)

            screen_grad += np.asarray(jax.jit(jax.grad(_quad_h))(x0), dtype=np.float64)
            counter.add("pass1_screen_hutch_grad", 4, primitive="directional_ad", prim_count=1)
        screen_grad /= float(n_rad)

    if not np.all(np.isfinite(screen_grad)):
        return PartialNonCenterSpec(dim=dim, active=False), None

    # White-box jaxpr dataflow taint narrows candidates strictly to exp-tainted coords.
    exp_coords = list(jaxpr_info.get("exp_coords", range(dim)))
    if not exp_coords:
        return PartialNonCenterSpec(dim=dim, active=False), None
    if len(exp_coords) <= 8:
        cand_indices = exp_coords
    else:
        cand_indices = [k for k in exp_coords if screen_grad[k] < -0.25]
        if not cand_indices:
            return PartialNonCenterSpec(dim=dim, active=False), None
        cand_indices.sort(key=lambda k: float(screen_grad[k]))
        cand_indices = cand_indices[: min(8, len(cand_indices))]

    # Shared Hessian at origin
    H0 = np.asarray(hess_fn(x0), dtype=np.float64)
    counter.add("pass1_probe_hess", 2 * dim, primitive="hessian", prim_count=1)
    if not np.all(np.isfinite(H0)):
        return PartialNonCenterSpec(dim=dim, active=False), None
    P0 = -0.5 * (H0 + H0.T)

    # Probe each candidate parent k along t in {-2, -1, 0, +1}
    # For P_ii(t e_k) = A_i exp(-2 alpha t) + B_i:
    #   Delta(t) = P_ii(t) - P_ii(t+1) = A_i (1 - exp(-2 alpha)) exp(-2 alpha t)
    #   r = Delta(-2) / Delta(-1) = Delta(-1) / Delta(0) = exp(2 alpha)
    detected_children: dict[int, tuple[int, float, float, float, int, float]] = {}
    # child_i -> (parent_k, alpha, A_i, B_i, loc_parent_m, loc_weight)

    for k in cand_indices:
        e_k = np.zeros(dim, dtype=np.float64)
        e_k[k] = 1.0
        H_m2 = np.asarray(hess_fn(jnp.asarray(-2.0 * e_k, dtype=jnp.float64)), dtype=np.float64)
        H_m1 = np.asarray(hess_fn(jnp.asarray(-1.0 * e_k, dtype=jnp.float64)), dtype=np.float64)
        H_p1 = np.asarray(hess_fn(jnp.asarray(1.0 * e_k, dtype=jnp.float64)), dtype=np.float64)
        counter.add("pass1_probe_hess", 6 * dim, primitive="hessian", prim_count=3)

        if not (np.all(np.isfinite(H_m2)) and np.all(np.isfinite(H_m1)) and np.all(np.isfinite(H_p1))):
            continue

        Pm2 = -0.5 * (H_m2 + H_m2.T)
        Pm1 = -0.5 * (H_m1 + H_m1.T)
        Pp1 = -0.5 * (H_p1 + H_p1.T)

        dm2 = np.diag(Pm2) - np.diag(Pm1)
        dm1 = np.diag(Pm1) - np.diag(P0)
        d0 = np.diag(P0) - np.diag(Pp1)

        # Find all children i of parent k
        group_children: list[tuple[int, float, float, float]] = []
        for i in range(dim):
            if i == k:
                continue
            if not (dm2[i] > 1e-6 and dm1[i] > 1e-6 and d0[i] > 1e-6):
                continue
            r1 = dm2[i] / dm1[i]
            r2 = dm1[i] / d0[i]
            if r1 <= 1.15 or r2 <= 1.15:
                continue
            # Check exact exponential decay consistency, with a curvature-coupling
            # fallback for smooth sub-exponential scale links (e.g. softplus(v)).
            log_diff = abs(np.log(r1) - np.log(r2))
            if log_diff <= 0.05:
                alpha = 0.5 * 0.5 * (np.log(r1) + np.log(r2))
            elif r1 > 2.0 and r2 > 1.5 and r1 >= r2 and log_diff <= 0.35:
                # Sub-exponential neck (e.g. softplus): use conservative outer ratio r2
                # to relieve neck curvature without over-shrinking the positive tail.
                alpha = 0.5 * np.log(r2)
            else:
                continue
            if alpha < 0.15 or alpha > 3.0:
                continue
            # Snap clean half-integer/integer exponents (e.g. 0.5, 1.0)
            for target_a in (0.5, 1.0, 1.5, 2.0):
                if abs(alpha - target_a) < 1e-3:
                    alpha = target_a
                    break
            exp_2a = np.exp(2.0 * alpha)
            A_i = float(dm1[i] / (exp_2a - 1.0))
            B_i = float(max(P0[i, i] - A_i, 0.0))
            if A_i <= 1e-8:
                continue
            group_children.append((i, float(alpha), A_i, B_i))

        if not group_children:
            continue

        # Separate location-parent hub nodes (e.g., global mean mu in centered
        # hierarchical models where P_{mu,mu} = J * exp(-2*log_tau) + prior_prec)
        # from actual children: a hub has >= 2 strong negative off-diagonal
        # couplings in (Pm2 - Pm1) to other nodes in group_children and larger A.
        if len(group_children) >= 3:
            A_map = {c[0]: c[2] for c in group_children}
            med_A = float(np.median(list(A_map.values())))
            hub_nodes: set[int] = set()
            for idx_a, _, A_a, _ in group_children:
                neg_deg = 0
                for idx_b, _, _, _ in group_children:
                    if idx_a == idx_b:
                        continue
                    off_ab = Pm2[idx_a, idx_b] - Pm1[idx_a, idx_b]
                    if off_ab < -0.25 * dm2[idx_b]:
                        neg_deg += 1
                if neg_deg >= 2 and A_a >= 1.5 * med_A:
                    hub_nodes.add(idx_a)
            if hub_nodes:
                group_children = [c for c in group_children if c[0] not in hub_nodes]

        if not group_children:
            continue

        # Detect location parent(s) m for this group from off-diagonal precision difference
        child_set_k = {c[0] for c in group_children}
        for i, alpha, A_i, B_i in group_children:
            best_m = -1
            best_w = 0.0
            for m in range(dim):
                if m == k or m in child_set_k:
                    continue
                # c_im = -(P_im(-2) - P_im(-1)) / (P_ii(-2) - P_ii(-1))
                off_diff = Pm2[i, m] - Pm1[i, m]
                w_im = -off_diff / dm2[i]
                if abs(w_im) > 0.25 and abs(w_im) > abs(best_w):
                    # Verify consistency at t = -1 -> 0
                    off_diff_2 = Pm1[i, m] - P0[i, m]
                    w_im_2 = -off_diff_2 / dm1[i]
                    if abs(w_im - w_im_2) < 0.05:
                        w_clean = 0.5 * (w_im + w_im_2)
                        if abs(abs(w_clean) - 1.0) < 0.02:
                            w_clean = float(np.sign(w_clean))
                        best_m = m
                        best_w = float(w_clean)

            # Keep strongest parent if child already claimed
            if i not in detected_children or A_i > detected_children[i][2]:
                detected_children[i] = (k, alpha, A_i, B_i, best_m, best_w)

    if not detected_children:
        return PartialNonCenterSpec(dim=dim, active=False), None

    # Ensure acyclicity: no detected parent or location parent may also be a child
    parent_nodes = {v[0] for v in detected_children.values()} | {
        v[4] for v in detected_children.values() if v[4] >= 0
    }
    for p in list(parent_nodes):
        detected_children.pop(p, None)

    if not detected_children:
        return PartialNonCenterSpec(dim=dim, active=False), None

    # Step 2: Estimate typical scale c_k via exact Laplace-marginalized mode in
    # fully non-centered coordinates:
    #   log p_marg(u) = log p_full_nc(u) - 0.5 * sum_i log(A_i + B_i * exp(2 * alpha_i * u_{k(i)}))
    # Integrating out the children eliminates BOTH the centered neck singularity
    # (tau -> 0) and the non-centered joint-MAP inflation (tau -> infty).
    sorted_children = sorted(detected_children.keys())
    full_nc_spec = PartialNonCenterSpec(
        dim=dim,
        active=True,
        child_indices=tuple(sorted_children),
        scale_parents=tuple(detected_children[i][0] for i in sorted_children),
        lambdas=tuple(detected_children[i][1] for i in sorted_children),
        parent_centers=tuple(0.0 for _ in sorted_children),
        loc_parents=tuple(detected_children[i][4] for i in sorted_children),
        loc_weights=tuple(detected_children[i][5] for i in sorted_children),
    )
    sp_arr = jnp.asarray([detected_children[i][0] for i in sorted_children], dtype=jnp.int32)
    alpha_arr = jnp.asarray([detected_children[i][1] for i in sorted_children], dtype=jnp.float64)
    A_arr = jnp.asarray([detected_children[i][2] for i in sorted_children], dtype=jnp.float64)
    B_arr = jnp.asarray([detected_children[i][3] for i in sorted_children], dtype=jnp.float64)

    def _log_p_marg_nc(u: jax.Array) -> jax.Array:
        lp_nc = log_prob_fn(full_nc_spec.forward_u_to_theta(u)) + full_nc_spec.log_abs_det_jac(u)
        vol_pen = 0.5 * jnp.sum(jnp.log(A_arr + B_arr * jnp.exp(2.0 * alpha_arr * u[sp_arr])))
        return lp_nc - vol_pen

    u_pilot = _quick_lbfgs_mode(_log_p_marg_nc, dim, counter, "pass1_pilot_lbfgs", maxiter=60)

    # Estimate marginal scale-parent std sigma_k to gate out tightly-identified
    # likelihood scale parameters (e.g., residual log_sigma in linear regression
    # where sigma_k << 0.2 induces no funnel).
    H_pilot = np.asarray(
        jax.jit(jax.hessian(_log_p_marg_nc))(jnp.asarray(u_pilot, dtype=jnp.float64)),
        dtype=np.float64,
    )
    counter.add("pass1_pilot_hess", 2 * dim, primitive="hessian", prim_count=1)
    parent_sigma: dict[int, float] = {}
    if np.all(np.isfinite(H_pilot)):
        P_pilot = -0.5 * (H_pilot + H_pilot.T)
        ev_p, vec_p = np.linalg.eigh(P_pilot)
        ev_p = np.clip(ev_p, 1e-4, 1e8)
        cov_pilot = (vec_p * (1.0 / ev_p)) @ vec_p.T
        for k in set(detected_children[i][0] for i in sorted_children):
            parent_sigma[k] = float(np.sqrt(max(cov_pilot[k, k], 1e-12)))

    # Step 3: Compute optimal per-child partial non-centering exponent lambda_i*(c_k)
    #   lambda_i* = alpha_ik * (A_i * exp(-2 * alpha_ik * c_k)) / (A_i * exp(-2 * alpha_ik * c_k) + B_i)
    final_children: list[int] = []
    final_sp: list[int] = []
    final_lam: list[float] = []
    final_ck: list[float] = []
    final_lp: list[int] = []
    final_lw: list[float] = []

    for i in sorted_children:
        k, alpha, A_i, B_i, loc_m, loc_w = detected_children[i]
        # Gate by funnel strength alpha * sigma_k > 0.20
        if k in parent_sigma and (alpha * parent_sigma[k]) < 0.20:
            continue
        c_k = float(np.clip(u_pilot[k], -4.0, 4.0))
        prior_prec_at_ck = A_i * np.exp(-2.0 * alpha * c_k)
        frac_prior = prior_prec_at_ck / (prior_prec_at_ck + B_i + 1e-15)
        lam_i = float(alpha * frac_prior)

        # Threshold very small lambdas to 0 (data-rich child stays centered!)
        if frac_prior < 0.08:
            continue
        # Snap high lambdas to exact full non-centering (eliminates residual neck)
        if frac_prior > 0.80:
            lam_i = float(alpha)

        final_children.append(i)
        final_sp.append(k)
        final_lam.append(lam_i)
        final_ck.append(c_k)
        final_lp.append(loc_m)
        final_lw.append(loc_w)

    # Build exact Laplace marginalization penalty in u-space for all detected
    # hierarchical children so Pass 2b never collapses into a centered/partial neck.
    final_lam_map = dict(zip(final_children, final_lam))
    final_ck_map = dict(zip(final_children, final_ck))
    lam_all = jnp.asarray([final_lam_map.get(i, 0.0) for i in sorted_children], dtype=jnp.float64)
    ck_all = jnp.asarray([final_ck_map.get(i, 0.0) for i in sorted_children], dtype=jnp.float64)

    def _marg_vol_pen(u: jax.Array) -> jax.Array:
        u_sp = u[sp_arr]
        prior_u = A_arr * jnp.exp(2.0 * lam_all * (u_sp - ck_all) - 2.0 * alpha_arr * u_sp)
        lik_u = B_arr * jnp.exp(2.0 * lam_all * (u_sp - ck_all))
        return 0.5 * jnp.sum(jnp.log(prior_u + lik_u + 1e-15))

    if not final_children:
        return PartialNonCenterSpec(dim=dim, active=False), _marg_vol_pen

    return PartialNonCenterSpec(
        dim=dim,
        active=True,
        child_indices=tuple(final_children),
        scale_parents=tuple(final_sp),
        lambdas=tuple(final_lam),
        parent_centers=tuple(final_ck),
        loc_parents=tuple(final_lp),
        loc_weights=tuple(final_lw),
    ), _marg_vol_pen


# ---------------------------------------------------------------------------
# Pass 2a: Permutation-equivariant quadratic ridge detection & peeling
# ---------------------------------------------------------------------------


def _detect_ridge_flattening(
    log_p_u: Callable[[jax.Array], jax.Array],
    dim: int,
    u_star: np.ndarray,
    H_star: np.ndarray,
    counter: GradCounter,
    forbidden_parents: set[int] | None = None,
) -> RidgeFlattenSpec:
    """Pass 2a: Score-nonlinearity gate + 3rd-derivative DAG + reverse-topological peeling.

    Coordinates in ``forbidden_parents`` (Pass-1 detected scale parents) are
    excluded from acting as quadratic ridge parents so Pass 2a never fits a
    spurious shear from a hierarchical log-scale parameter.
    """
    if dim < 2 or dim > 40:
        return RidgeFlattenSpec(dim=dim, active=False)

    # Gate: check score nonlinearity at 4 deterministic symmetric probes around u_star
    # (permutation-equivariant: use scaled eigendirections or +/- ones & diagonal scales).
    P_star = -0.5 * (H_star + H_star.T)
    evals, evecs = np.linalg.eigh(P_star)
    max_ev = float(np.max(np.abs(evals))) if evals.size else 1.0
    floor = max(1e-4, 1e-6 * max_ev)
    evals_safe = np.clip(evals, floor, 1e8)
    S_probe = (evecs * (1.0 / np.sqrt(evals_safe))) @ evecs.T

    grad_fn = jax.jit(jax.grad(log_p_u))
    g0 = np.asarray(grad_fn(jnp.asarray(u_star, dtype=jnp.float64)), dtype=np.float64)
    counter.add("pass2a_gate_grad", 1)

    # 2 permutation-equivariant probes along +/- S_probe @ (1/sqrt(d))
    dir_ones = S_probe @ (np.ones(dim, dtype=np.float64) / np.sqrt(dim))
    num_res = 0.0
    den_res = 0.0
    for sgn in (-1.0, 1.0):
        du = sgn * dir_ones
        g_p = np.asarray(grad_fn(jnp.asarray(u_star + du, dtype=jnp.float64)), dtype=np.float64)
        counter.add("pass2a_gate_grad", 1)
        if not np.all(np.isfinite(g_p)):
            num_res = 1e6
            den_res = 1.0
            break
        g_lin = g0 + H_star @ du
        num_res += float(np.sum((g_p - g_lin) ** 2))
        den_res += float(np.sum((H_star @ du) ** 2)) + 1e-12

    rel_nonlin = np.sqrt(num_res / max(den_res, 1e-12))
    if rel_nonlin < 0.25:
        return RidgeFlattenSpec(dim=dim, active=False)

    # Compute exact 3rd-derivative slice T[i, j] = -d^3 log p_u / (du_j^2 du_i) at u_star
    # via central finite difference of grad(log_p_u) along each axis e_j (2*d grad evals).
    eps = 1e-4
    T_mat = np.zeros((dim, dim), dtype=np.float64)
    for j in range(dim):
        ej = np.zeros(dim, dtype=np.float64)
        ej[j] = eps
        gp = np.asarray(grad_fn(jnp.asarray(u_star + ej, dtype=jnp.float64)), dtype=np.float64)
        gm = np.asarray(grad_fn(jnp.asarray(u_star - ej, dtype=jnp.float64)), dtype=np.float64)
        counter.add("pass2a_third_deriv", 2)
        if np.all(np.isfinite(gp)) and np.all(np.isfinite(gm)):
            T_mat[:, j] = -(gp - 2.0 * g0 + gm) / (eps * eps)

    # Detect asymmetric directed quadratic ridge edges j -> i:
    # In a ridge b * (u_i - q * u_j^2)^2, |T[i, j]| = 4*b*|q| >> |T[j, i]| = 0.
    diag_P = np.maximum(np.diag(P_star), 1e-6)
    candidate_edges: list[tuple[int, int, float]] = []  # (parent j, child i, strength)
    for i in range(dim):
        best_j = -1
        best_score = 0.0
        for j in range(dim):
            if i == j or (forbidden_parents and j in forbidden_parents):
                continue
            t_ij = abs(T_mat[i, j])
            t_ji = abs(T_mat[j, i])
            # Strong asymmetry + meaningful curvature ratio
            if t_ij > 5.0 * (t_ji + 1e-3) and (t_ij / (2.0 * diag_P[i])) > 0.15:
                if t_ij > best_score:
                    best_score = t_ij
                    best_j = j
        if best_j >= 0:
            candidate_edges.append((best_j, i, best_score))

    if not candidate_edges:
        return RidgeFlattenSpec(dim=dim, active=False)

    # Depth-1 DAG selection: cap quadratic ridge chaining at depth 1 so the
    # polynomial degree stays <= 2 (prevents 2^L overflow on deep chains).
    parent_of: dict[int, int] = {}
    children_of: dict[int, list[int]] = {i: [] for i in range(dim)}
    for j, i, _ in sorted(candidate_edges, key=lambda x: -x[2]):
        if j in parent_of or children_of[i]:
            continue
        parent_of[i] = j
        children_of[j].append(i)

    # Compute topological order of nodes involved
    in_deg = {i: (1 if i in parent_of else 0) for i in range(dim)}
    queue = [i for i in range(dim) if in_deg[i] == 0]
    topo_order: list[int] = []
    while queue:
        node = queue.pop(0)
        topo_order.append(node)
        for ch in children_of[node]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                queue.append(ch)

    # Exact quadratic ridge coefficient extraction via 3rd/4th-order AD identity:
    # For a ridge b * (u_child - q * u_parent^2)^2:
    #   T_{c,p,p}   = -d^3 log p / (du_p^2 du_c) = -4 b q
    #   Q_{p,p,p,p} = -d^4 log p / du_p^4        = +24 b q^2
    # Hence q = -Q_{p,p,p,p} / (6 * T_{c,p,p}), independent of b and downstream terms!
    u_star_j = jnp.asarray(u_star, dtype=jnp.float64)

    def _d3_and_d4_along_axis(parent_idx: int) -> tuple[np.ndarray, float]:
        ep = jnp.zeros((dim,), dtype=jnp.float64).at[parent_idx].set(1.0)

        def _g1(u: jax.Array) -> jax.Array:
            _, j1 = jax.jvp(jax.grad(log_p_u), (u,), (ep,))
            return j1

        def _g2(u: jax.Array) -> jax.Array:
            _, j2 = jax.jvp(_g1, (u,), (ep,))
            return j2

        t_vec, q_vec = jax.jvp(_g2, (u_star_j,), (ep,))
        return -np.asarray(t_vec, dtype=jnp.float64), float(-q_vec[parent_idx])

    edges_topo: list[tuple[int, int, float]] = []
    for node in topo_order:
        if node not in parent_of:
            continue
        parent = parent_of[node]
        t_vec, q_pppp = _d3_and_d4_along_axis(parent)
        counter.add("pass2a_exact_ho_ad", 4, primitive="directional_ad", prim_count=1)
        t_cpp = float(t_vec[node])
        if abs(t_cpp) > 1e-6 and np.isfinite(q_pppp):
            # If parent has multiple children, split Q_pppp proportionally; for chains (1 child), exact!
            n_ch = max(len(children_of[parent]), 1)
            if n_ch == 1:
                q_val = float(-q_pppp / (6.0 * t_cpp))
            else:
                q_val = float(-q_pppp / (6.0 * n_ch * t_cpp))
            q_val = float(np.clip(q_val, -5.0, 5.0))
            if abs(q_val) > 0.15:
                edges_topo.append((parent, node, q_val))

    if not edges_topo:
        return RidgeFlattenSpec(dim=dim, active=False)

    return RidgeFlattenSpec(
        dim=dim,
        active=True,
        edges=tuple(edges_topo),
    )


def _multi_direction_score_discrepancy(
    lp_z_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    edges: tuple[tuple[int, int, float], ...],
    counter: GradCounter,
    label: str,
) -> float:
    """Permutation-equivariant multi-direction score discrepancy in whitened z-space.

    Evaluates ||grad log p_z(z) - grad log p_z(0) + z||_2 across +/- u_1 and
    typical-set probes +/- 1.5 e_p along each candidate ridge parent p.
    """
    grad_z_fn = jax.jit(jax.grad(lp_z_fn))
    g0 = np.asarray(grad_z_fn(jnp.zeros((dim,), dtype=jnp.float64)), dtype=np.float64)
    counter.add(label, 1)
    if not np.all(np.isfinite(g0)):
        return float("inf")

    u_ones = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
    probes: list[np.ndarray] = [u_ones, -u_ones]
    for p in sorted({e[0] for e in edges}):
        ep = np.zeros(dim, dtype=np.float64)
        ep[p] = 1.5
        probes.append(ep)
        probes.append(-ep)

    sq_sum = 0.0
    for z_p in probes:
        gp = np.asarray(grad_z_fn(jnp.asarray(z_p, dtype=jnp.float64)), dtype=np.float64)
        counter.add(label, 1)
        if not np.all(np.isfinite(gp)):
            return float("inf")
        res = (gp - g0) + z_p
        sq_sum += float(np.sum(res**2))
    return float(np.sqrt(sq_sum / float(len(probes))))


# ---------------------------------------------------------------------------
# Pass 2b: Permutation-equivariant Laplace symmetric square-root whitening
# ---------------------------------------------------------------------------


def _fit_symmetric_affine_whitening(
    log_p_w: Callable[[jax.Array], jax.Array],
    dim: int,
    counter: GradCounter,
    w_init: np.ndarray | None = None,
    maxiter: int = 100,
) -> tuple[AffineWhitenSpec, np.ndarray, np.ndarray]:
    """Fit w* and symmetric square-root whitening S = Sigma^{1/2}."""
    w_star = _quick_lbfgs_mode(log_p_w, dim, counter, "pass2b_lbfgs", x0=w_init, maxiter=maxiter)
    H = np.asarray(jax.jit(jax.hessian(log_p_w))(jnp.asarray(w_star, dtype=jnp.float64)), dtype=np.float64)
    counter.add("pass2b_hessian", 2 * dim, primitive="hessian", prim_count=1)

    if not np.all(np.isfinite(H)):
        eye = np.eye(dim, dtype=np.float64)
        return AffineWhitenSpec(dim=dim, loc=w_star, S=eye, S_inv=eye, log_abs_det=0.0), w_star, -eye

    P = -0.5 * (H + H.T)
    evals, evecs = np.linalg.eigh(P)
    max_ev = float(np.max(np.abs(evals))) if evals.size else 1.0
    floor = max(1e-4, 1e-6 * max_ev)
    evals_safe = np.clip(evals, floor, 1e8)

    # S = P^{-1/2} = V diag(lambda^{-1/2}) V^T (strictly permutation-equivariant!)
    inv_sqrt = 1.0 / np.sqrt(evals_safe)
    sqrt_ev = np.sqrt(evals_safe)
    S = (evecs * inv_sqrt) @ evecs.T
    S = 0.5 * (S + S.T)
    S_inv = (evecs * sqrt_ev) @ evecs.T
    S_inv = 0.5 * (S_inv + S_inv.T)
    log_det = float(-0.5 * np.sum(np.log(evals_safe)))

    spec = AffineWhitenSpec(dim=dim, loc=w_star, S=S, S_inv=S_inv, log_abs_det=log_det)
    return spec, w_star, H


# ---------------------------------------------------------------------------
# Public Compiler Entry Point
# ---------------------------------------------------------------------------


def compile_reparameterization(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    enable_nc: bool = True,
    enable_flat: bool = True,
    enable_aff: bool = True,
    enable_aff_gate: bool = True,
    rho_aff_max: float = 0.40,
    rho_aff_lw_max: float = 0.10,
    kappa_min: float = 2.0,
    warmup_default: int = 400,
    warmup_lightweight: int = 150,
) -> CompiledReparameterization:
    """Run the frozen Phase-1 white-box compiler pipeline on ``log_prob_fn``.

    Returns a ``CompiledReparameterization`` with exact forward, inverse,
    log_abs_det_jac, pullback_log_prob, metered compile_grad_evals, Pass-3
    Do-No-Harm gate diagnostics (aff_active, rho_aff, kappa_P), and tiered
    recommended_warmup.
    """
    counter = GradCounter()

    # Static white-box jaxpr inspection (skip when Pass 1 is disabled, e.g. laplace_nuts)
    if enable_nc:
        jaxpr_info = inspect_jaxpr_for_scale_ops(log_prob_fn, dim, counter=counter)
        nc_spec, marg_vol_pen = _detect_partial_noncentering(log_prob_fn, dim, jaxpr_info, counter)
    else:
        jaxpr_info = {"has_exp": False, "n_eqns": 0, "traced": False, "exp_coords": ()}
        nc_spec, marg_vol_pen = PartialNonCenterSpec(dim=dim, active=False), None

    def _log_p_u(u: jax.Array) -> jax.Array:
        return log_prob_fn(nc_spec.forward_u_to_theta(u)) + nc_spec.log_abs_det_jac(u)

    def _log_p_u_for_mode(u: jax.Array) -> jax.Array:
        lp = _log_p_u(u)
        if marg_vol_pen is not None:
            return lp - marg_vol_pen(u)
        return lp

    eye = np.eye(dim, dtype=np.float64)
    id_aff = AffineWhitenSpec(
        dim=dim, loc=np.zeros(dim, dtype=np.float64), S=eye, S_inv=eye, log_abs_det=0.0
    )

    # Mode + Hessian in u-space (uses marginalized objective when hierarchical
    # children remain centered/partially centered, preventing neck collapse!)
    if enable_flat or enable_aff:
        aff_u_spec, u_star, H_u = _fit_symmetric_affine_whitening(_log_p_u_for_mode, dim, counter)
    else:
        aff_u_spec = id_aff
        u_star = np.zeros(dim, dtype=np.float64)
        H_u = -eye

    # Pass 2a: Quadratic ridge flattening in u-space (forbidding Pass-1 scale parents)
    flat_gate_reason = "skipped"
    if enable_flat:
        nc_scale_parents = set(nc_spec.scale_parents)
        flat_spec = _detect_ridge_flattening(
            _log_p_u, dim, u_star, H_u, counter, forbidden_parents=nc_scale_parents
        )
    else:
        flat_spec = RidgeFlattenSpec(dim=dim, active=False)
        flat_gate_reason = "disabled"

    # Pass 2b + Pass 2a accept/reject gate + Pass 3: Affine whitening in w-space
    aff_active = False
    rho_aff = 0.0
    kappa_P = 1.0
    aff_gate_reason = "disabled"

    if enable_aff:
        if flat_spec.active:
            def _log_p_w_for_mode(w: jax.Array) -> jax.Array:
                u = flat_spec.forward_w_to_u(w)
                return _log_p_u_for_mode(u) + flat_spec.log_abs_det_jac(w)

            w0 = np.asarray(
                flat_spec.inverse_u_to_w(jnp.asarray(u_star, dtype=jnp.float64)),
                dtype=np.float64,
            )
            cand_aff, _, _ = _fit_symmetric_affine_whitening(
                _log_p_w_for_mode, dim, counter, w_init=w0
            )

            # Pass-2a accept/reject gate: require strict reduction in multi-direction
            # score discrepancy at typical-set probes (not just +/- u_1).
            comp_before = CompiledReparameterization(
                dim=dim,
                nc_spec=nc_spec,
                flat_spec=RidgeFlattenSpec(dim=dim, active=False),
                aff_spec=aff_u_spec,
                jaxpr_info=jaxpr_info,
                compile_grad_evals=counter.grad_evals,
                grad_breakdown=dict(counter.breakdown),
            )
            comp_after = CompiledReparameterization(
                dim=dim,
                nc_spec=nc_spec,
                flat_spec=flat_spec,
                aff_spec=cand_aff,
                jaxpr_info=jaxpr_info,
                compile_grad_evals=counter.grad_evals,
                grad_breakdown=dict(counter.breakdown),
            )
            rho_before = _multi_direction_score_discrepancy(
                comp_before.pullback_log_prob(log_prob_fn),
                dim,
                flat_spec.edges,
                counter,
                "pass2a_accept_gate_grad",
            )
            rho_after = _multi_direction_score_discrepancy(
                comp_after.pullback_log_prob(log_prob_fn),
                dim,
                flat_spec.edges,
                counter,
                "pass2a_accept_gate_grad",
            )
            if np.isfinite(rho_after) and rho_after < 0.95 * rho_before:
                flat_gate_reason = f"accepted(rho_multi:{rho_before:.3f}->{rho_after:.3f})"
            else:
                flat_spec = RidgeFlattenSpec(dim=dim, active=False)
                cand_aff = aff_u_spec
                flat_gate_reason = f"rejected(rho_multi:{rho_before:.3f}->{rho_after:.3f})"
        else:
            cand_aff = aff_u_spec

        P_cand = cand_aff.S_inv @ cand_aff.S_inv
        P_cand = 0.5 * (P_cand + P_cand.T)
        ev = np.linalg.eigvalsh(P_cand)
        kappa_P = float(ev[-1] / max(ev[0], 1e-15))

        if enable_aff_gate:
            # 3-grad permutation-equivariant score-model discrepancy in whitened z-space
            cand_comp = CompiledReparameterization(
                dim=dim,
                nc_spec=nc_spec,
                flat_spec=flat_spec,
                aff_spec=cand_aff,
                jaxpr_info=jaxpr_info,
                compile_grad_evals=counter.grad_evals,
                grad_breakdown=dict(counter.breakdown),
            )
            lp_z_cand = cand_comp.pullback_log_prob(log_prob_fn)
            grad_z_fn = jax.jit(jax.grad(lp_z_cand))

            u_ones = np.ones(dim, dtype=np.float64) / np.sqrt(dim)
            g0 = np.asarray(grad_z_fn(jnp.zeros((dim,), dtype=jnp.float64)), dtype=np.float64)
            gp = np.asarray(grad_z_fn(jnp.asarray(u_ones, dtype=jnp.float64)), dtype=np.float64)
            gm = np.asarray(grad_z_fn(jnp.asarray(-u_ones, dtype=jnp.float64)), dtype=np.float64)
            counter.add("pass3_gate_grad", 3)

            if np.all(np.isfinite(g0)) and np.all(np.isfinite(gp)) and np.all(np.isfinite(gm)):
                res_p = (gp - g0) + u_ones
                res_m = (gm - g0) - u_ones
                rho_aff = float(np.sqrt(0.5 * (np.sum(res_p**2) + np.sum(res_m**2))))
            else:
                rho_aff = float("inf")

            loc_rms = float(np.linalg.norm(cand_aff.loc) / np.sqrt(dim))
            if not np.isfinite(rho_aff) or rho_aff > rho_aff_max:
                aff_spec = id_aff
                aff_active = False
                aff_gate_reason = f"gated_curvature_mismatch(rho={rho_aff:.3f}>{rho_aff_max:.2f})"
            elif kappa_P < kappa_min and loc_rms < 0.5:
                aff_spec = id_aff
                aff_active = False
                aff_gate_reason = f"gated_mild_cond(kappa={kappa_P:.2f}<{kappa_min:.1f})"
            else:
                aff_spec = cand_aff
                aff_active = True
                aff_gate_reason = f"accepted(rho={rho_aff:.3f},kappa={kappa_P:.1f})"
        else:
            aff_spec = cand_aff
            aff_active = True
            aff_gate_reason = "ungated"
    else:
        aff_spec = id_aff

    recommended_warmup = (
        int(warmup_lightweight)
        if (enable_aff_gate and aff_active and np.isfinite(rho_aff) and rho_aff <= rho_aff_lw_max)
        else int(warmup_default)
    )

    return CompiledReparameterization(
        dim=dim,
        nc_spec=nc_spec,
        flat_spec=flat_spec,
        aff_spec=aff_spec,
        jaxpr_info=jaxpr_info,
        compile_grad_evals=counter.grad_evals,
        grad_breakdown=dict(counter.breakdown),
        primitive_counts=dict(counter.primitive_counts),
        optimizer_runs=counter.optimizer_runs,
        aff_active=aff_active,
        rho_aff=rho_aff,
        kappa_P=kappa_P,
        aff_gate_reason=aff_gate_reason,
        flat_gate_reason=flat_gate_reason,
        recommended_warmup=recommended_warmup,
    )
