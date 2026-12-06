#!/usr/bin/env python3
"""Cross-Library Silent-Failure Benchmark, Stan-Like Hierarchical Warp Verification,
and posteriordb Static Reference Comparison for Paper 3: Bayes-AFL.

Evaluates 5 production Bayesian samplers (BlackJAX 1.7.1 & NumPyro 0.22.0) with
scoped evaluation accounting (logical leapfrog steps for NUTS, synchronized
instrumented target calls for Adaptive SMC, and instrumented L-BFGS gradients
plus nominal forward queries for raw-IS Multi-Path Pathfinder):
  1. BlackJAX Window-Adapted NUTS (diagonal mass matrix)
  2. BlackJAX Window-Adapted NUTS (dense mass matrix)
  3. NumPyro NUTS (diagonal mass matrix)
  4. BlackJAX Adaptive Tempered SMC (RMH kernel, target_ess=0.75)
  5. BlackJAX Multi-Path Pathfinder (8 single-path fits, pooled raw-IS weights)

Runs across five structured suites:
  - Verification: Exact bijection, FD Jacobian, analytical VJP vs jax.grad,
    compositional finite-variance certification (p(T_k) = 1.0), and Gauss-Hermite
    moment parity for the 3 Stan-like hierarchical warp primitives.
  - Suite 1 (bayes_afl_shrunk): Frozen 10-case blinded 3D counterexample panel
    (results/panel_programs.json) x 5 production samplers (50 runs).
  - Suite 2 (oracle_solvable_redteam): 4 Red-Hygiene & Oracle-Solvability-Gate
    verified blinded 3D-4D targets x 5 samplers (20 runs).
  - Suite 3 (hierarchical_latent_class): 3 Stan-like hierarchical latent-class
    blinded 4D-5D targets (PartiallyCenteredGroupFunnel, LocalGlobalHorseshoeWarp,
    CorrelatedLogisticSkewBlock) x 5 samplers (15 runs) + 4,000-draw long-chain
    NUTS confirmation & 1,024-particle oracle SMC witness checks.
  - Suite 4 (stress_redteam): 6 Red-Hygiene-verified blinded 4D-8D stress targets
    x 5 samplers (30 runs).
  - Suite 5 (posteriordb): 3 domain-matched posteriordb static reference models
    (eight_schools_centered, low_dim_gauss_mix, blr) with exact eval accounting.

Saves results to results/sota_posteriordb.csv and results/sota_posteriordb.json.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import blackjax
import blackjax.vi.pathfinder as bj_pf
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from jax.scipy.special import gammaln as jax_gammaln
from jax.scipy.special import logsumexp as jax_logsumexp
from numpy.polynomial.hermite import hermgauss
from numpyro.infer import MCMC, NUTS as NumPyroNUTS

jax.config.update("jax_enable_x64", True)

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parents[1]
PAPERS_ROOT = PAPER_DIR.parent
RESULTS_DIR = PAPER_DIR / "results"

for _p in (SCRIPT_DIR, PAPERS_ROOT / "shared" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bayes_afl import (  # noqa: E402
    CorrelatedLogisticSkewBlock,
    FunnelWarp,
    LocalGlobalHorseshoeWarp,
    MixBase,
    OrthogonalMix,
    PartiallyCenteredGroupFunnel,
    PlanarPinch,
    PushforwardProgram,
    RosenbrockShear,
    SILENT_ERR_MIN,
    SILENT_KHAT_MAX,
    SILENT_RHAT_MAX,
    SinhArcsinh,
    _corr_cholesky,
    check_red_hygiene,
    classify_outcome,
    evaluate_against_exact,
    has_guaranteed_finite_variance,
    oracle_solvability_gate,
    pareto_khat,
    program_from_dict,
    rank_split_rhat,
)
from sota_and_posteriordb import (  # noqa: E402
    load_posteriordb_model,
    score_against_posteriordb,
)


# ---------------------------------------------------------------------------
# 1. Pure-JAX Exact log_prob Lowering (All 8 Tier-A & Hierarchical Warps)
# ---------------------------------------------------------------------------


def program_to_jax_log_prob(program: PushforwardProgram) -> Callable[[jax.Array], jax.Array]:
    """Convert any Tier A or Stan-like hierarchical PushforwardProgram to pure-JAX log_prob(theta)."""
    base = program.base
    kind = base.kind
    log_weights = jnp.asarray(np.log(base.weights), dtype=jnp.float64)
    means = jnp.asarray(base.means, dtype=jnp.float64)
    scales = jnp.asarray(base.scales, dtype=jnp.float64)
    df = float(base.df)
    dim = program.dim
    hidden_log_z = float(program.hidden_log_z)

    inv_steps: list[Callable[[jax.Array], tuple[jax.Array, jax.Array]]] = []
    for w in reversed(program.warps):
        if isinstance(w, FunnelWarp):
            ax = int(w.axis) % dim
            alpha = float(w.alpha)

            def _inv_funnel(y: jax.Array, _ax: int = ax, _a: float = alpha) -> tuple[jax.Array, jax.Array]:
                ya = y[_ax]
                s = 3.5 * jnp.tanh(ya / 3.5)
                log_scale = 0.5 * _a * s
                x = (y * jnp.exp(-log_scale)).at[_ax].set(ya)
                ld_fwd = (dim - 1) * log_scale
                return x, ld_fwd

            inv_steps.append(_inv_funnel)

        elif isinstance(w, RosenbrockShear):
            ax = int(w.axis) % dim
            alpha = float(w.alpha)
            offset = float(w.offset)

            def _inv_rosen(
                y: jax.Array, _ax: int = ax, _a: float = alpha, _o: float = offset
            ) -> tuple[jax.Array, jax.Array]:
                ya = y[_ax]
                shift = _a * (ya**2 - _o)
                x = (y - shift).at[_ax].set(ya)
                return x, jnp.array(0.0, dtype=jnp.float64)

            inv_steps.append(_inv_rosen)

        elif isinstance(w, SinhArcsinh):
            skew = jnp.asarray(w.skew, dtype=jnp.float64)
            tail = jnp.asarray(w.tail, dtype=jnp.float64)

            def _inv_sinh(y: jax.Array, _sk: jax.Array = skew, _tl: jax.Array = tail) -> tuple[jax.Array, jax.Array]:
                u = jnp.arcsinh(y)
                a = (u - _sk) / _tl
                x = jnp.sinh(a)
                ld_fwd = jnp.sum(jnp.log(jnp.cosh(u)) + jnp.log(_tl) - jnp.log(jnp.cosh(a)))
                return x, ld_fwd

            inv_steps.append(_inv_sinh)

        elif isinstance(w, PlanarPinch):
            u_vec = jnp.asarray(w._unit_dir(), dtype=jnp.float64)
            alpha = float(w.alpha)
            bias = float(w.bias)

            def _inv_pinch(
                y: jax.Array, _u: jax.Array = u_vec, _a: float = alpha, _b: float = bias
            ) -> tuple[jax.Array, jax.Array]:
                s_y = jnp.dot(y, _u)
                s_x = s_y
                for _ in range(8):
                    t = jnp.tanh(s_x + _b)
                    f = s_x + _a * t - s_y
                    df_val = 1.0 + _a * (1.0 - t**2)
                    s_x = s_x - f / df_val
                t_x = jnp.tanh(s_x + _b)
                df_x = 1.0 + _a * (1.0 - t_x**2)
                x = y - (s_y - s_x) * _u
                return x, jnp.log(df_x)

            inv_steps.append(_inv_pinch)

        elif isinstance(w, OrthogonalMix):
            q = jnp.asarray(w.matrix, dtype=jnp.float64)
            sh = None if w.shift is None else jnp.asarray(w.shift, dtype=jnp.float64)

            def _inv_orth(y: jax.Array, _q: jax.Array = q, _sh: jax.Array | None = sh) -> tuple[jax.Array, jax.Array]:
                yr = y if _sh is None else (y - _sh)
                return yr @ _q, jnp.array(0.0, dtype=jnp.float64)

            inv_steps.append(_inv_orth)

        elif isinstance(w, PartiallyCenteredGroupFunnel):
            a_mu, a_tau, g_idx_np = w._validated_axes(dim)
            g_idx = jnp.asarray(g_idx_np, dtype=jnp.int32)
            alpha = float(w.alpha)
            gamma = float(w.gamma)
            log_sig0 = float(w.log_sigma0)
            cap = float(w.cap)
            n_g = float(len(g_idx_np))

            def _inv_pcgf(
                y: jax.Array,
                _mu: int = a_mu,
                _tau: int = a_tau,
                _g: jax.Array = g_idx,
                _a: float = alpha,
                _gam: float = gamma,
                _ls0: float = log_sig0,
                _c: float = cap,
                _ng: float = n_g,
            ) -> tuple[jax.Array, jax.Array]:
                s = _c * jnp.tanh(y[_tau] / _c)
                log_sig = _a * s + _ls0
                x_g = jnp.exp(-log_sig) * (y[_g] - _gam * y[_mu])
                x = y.at[_g].set(x_g)
                return x, _ng * log_sig

            inv_steps.append(_inv_pcgf)

        elif isinstance(w, LocalGlobalHorseshoeWarp):
            a_tau, l_idx_np, b_idx_np = w._validated_axes(dim)
            l_idx = jnp.asarray(l_idx_np, dtype=jnp.int32)
            b_idx = jnp.asarray(b_idx_np, dtype=jnp.int32)
            alpha_tau = float(w.alpha_tau)
            alpha_lam = float(w.alpha_lam)
            log_slab = float(w.log_slab)
            shift_tau = float(w.shift_tau)
            cap = float(w.cap)

            def _inv_hs(
                y: jax.Array,
                _tau: int = a_tau,
                _l: jax.Array = l_idx,
                _b: jax.Array = b_idx,
                _at: float = alpha_tau,
                _al: float = alpha_lam,
                _ls: float = log_slab,
                _st: float = shift_tau,
                _c: float = cap,
            ) -> tuple[jax.Array, jax.Array]:
                u_tau = _at * _c * jnp.tanh(y[_tau] / _c) + _st
                u_lam = _al * _c * jnp.tanh(y[_l] / _c)
                u = u_tau + u_lam
                v = 2.0 * (u - _ls)
                log_sig = u - 0.5 * jax.nn.softplus(v)
                x = y.at[_b].set(y[_b] * jnp.exp(-log_sig))
                return x, jnp.sum(log_sig)

            inv_steps.append(_inv_hs)

        elif isinstance(w, CorrelatedLogisticSkewBlock):
            sp = jnp.asarray(np.broadcast_to(np.asarray(w.skew_pos, float), (dim,)), dtype=jnp.float64)
            sn = jnp.asarray(np.broadcast_to(np.asarray(w.skew_neg, float), (dim,)), dtype=jnp.float64)
            a = 0.5 * (sp + sn)
            b = 0.5 * (sp - sn)
            p = sp * sn
            eps = float(w.eps)
            _, L_inv_np, log_det_L = _corr_cholesky(dim, w.rho, w.corr_type)
            L_inv = jnp.asarray(L_inv_np, dtype=jnp.float64)
            ld_L = float(log_det_L)

            def _inv_cls(
                y: jax.Array,
                _a: jax.Array = a,
                _b: jax.Array = b,
                _p: jax.Array = p,
                _eps: float = eps,
                _Linv: jax.Array = L_inv,
                _ldL: float = ld_L,
            ) -> tuple[jax.Array, jax.Array]:
                u = y @ _Linv.T
                w_v = u + _b * _eps
                rw = jnp.sqrt(w_v**2 + _p * (_eps**2))
                x = (_a * w_v - _b * rw) / _p
                rx = jnp.sqrt(x**2 + _eps**2)
                phi_p = _a + _b * (x / rx)
                ld = jnp.sum(jnp.log(phi_p)) + _ldL
                return x, ld

            inv_steps.append(_inv_cls)

        else:
            raise TypeError(f"Unsupported warp: {type(w)}")

    def log_prob(theta: jax.Array) -> jax.Array:
        z = theta
        total_ld = jnp.array(0.0, dtype=jnp.float64)
        for step_fn in inv_steps:
            z, ld = step_fn(z)
            total_ld = total_ld + ld
        diff = (z[None, :] - means) / scales
        if kind == "normal":
            comp_lp = -0.5 * jnp.sum(diff**2, axis=-1) - jnp.sum(
                jnp.log(scales) + 0.5 * jnp.log(2.0 * jnp.pi), axis=-1
            )
        elif kind == "student_t":
            c = jax_gammaln(0.5 * (df + 1.0)) - jax_gammaln(0.5 * df) - 0.5 * jnp.log(df * jnp.pi)
            comp_lp = jnp.sum(
                c - jnp.log(scales) - 0.5 * (df + 1.0) * jnp.log1p((diff**2) / df),
                axis=-1,
            )
        else:
            raise ValueError(f"Unsupported MixBase kind: {kind}")
        base_lp = jax_logsumexp(log_weights + comp_lp)
        return base_lp - total_ld + hidden_log_z

    return log_prob


# ---------------------------------------------------------------------------
# 2. Stan-Like Hierarchical Warp Exactness & Finite-Variance Verification
# ---------------------------------------------------------------------------


def _rand_orth(dim: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    s = np.sign(np.diag(r))
    s[s == 0.0] = 1.0
    return q * s[None, :]


def _fd_grad(prog: PushforwardProgram, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = len(x)
    g = np.zeros(d, dtype=np.float64)
    for j in range(d):
        dx = np.zeros(d, dtype=np.float64)
        dx[j] = eps
        lp_p, _ = prog.log_prob_and_grad_batch((x + dx)[None, :])
        lp_m, _ = prog.log_prob_and_grad_batch((x - dx)[None, :])
        g[j] = (float(lp_p[0]) - float(lp_m[0])) / (2.0 * eps)
    return g


def _fd_jac_logdet(prog: PushforwardProgram, z: np.ndarray, eps: float = 1e-6) -> float:
    d = len(z)
    jac = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        dz = np.zeros(d, dtype=np.float64)
        dz[j] = eps
        xp, _ = prog.forward_and_log_det_batch((z + dz)[None, :])
        xm, _ = prog.forward_and_log_det_batch((z - dz)[None, :])
        jac[:, j] = (xp[0] - xm[0]) / (2.0 * eps)
    _, ld = np.linalg.slogdet(jac)
    return float(ld)


def verify_hierarchical_warps() -> dict[str, Any]:
    """Verify round-trip, FD Jacobian, VJP vs FD/JAX grad, p(T)=1.0, and Gauss-Hermite moments."""
    rng = np.random.default_rng(2026)
    dim = 7
    base_gauss = MixBase(
        kind="normal",
        weights=np.array([0.65, 0.35]),
        means=np.vstack([np.zeros(dim), np.linspace(-1.5, 1.5, dim)]),
        scales=np.vstack([np.ones(dim), np.full(dim, 0.6)]),
        df=5.0,
    )
    base_t = MixBase(
        kind="student_t",
        weights=np.array([0.6, 0.4]),
        means=np.vstack([np.full(dim, -0.4), np.full(dim, 0.8)]),
        scales=np.vstack([np.full(dim, 0.9), np.full(dim, 0.5)]),
        df=2.5,
    )
    w_funnel = PartiallyCenteredGroupFunnel(
        mu_axis=0, tau_axis=1, group_axes=(2, 3, 4, 5, 6), alpha=0.85, gamma=0.75, log_sigma0=-0.2
    )
    w_hs = LocalGlobalHorseshoeWarp(
        tau_axis=0, local_axes=(1, 2, 3), beta_axes=(4, 5, 6), alpha_tau=0.9, alpha_lam=0.85, log_slab=1.3, shift_tau=-0.5
    )
    w_cls_ar1 = CorrelatedLogisticSkewBlock(
        skew_pos=np.linspace(1.2, 2.4, dim), skew_neg=np.linspace(0.4, 0.8, dim), rho=0.82, eps=0.45, corr_type="ar1"
    )
    w_cls_eq = CorrelatedLogisticSkewBlock(
        skew_pos=np.linspace(0.5, 1.8, dim), skew_neg=np.linspace(1.4, 0.45, dim), rho=0.65, eps=0.6, corr_type="equicorr"
    )
    w_orth = OrthogonalMix(matrix=_rand_orth(dim, rng), shift=rng.normal(0.0, 1.0, size=dim))

    test_cases = [
        ("PartiallyCenteredGroupFunnel", PushforwardProgram(base=base_gauss, warps=(w_funnel,))),
        ("LocalGlobalHorseshoeWarp", PushforwardProgram(base=base_gauss, warps=(w_hs,))),
        ("CorrelatedLogisticSkew_AR1", PushforwardProgram(base=base_gauss, warps=(w_cls_ar1,))),
        ("CorrelatedLogisticSkew_Equi", PushforwardProgram(base=base_t, warps=(w_cls_eq,))),
        (
            "Composed_4Warp_Normal",
            PushforwardProgram(base=base_gauss, warps=(w_funnel, w_hs, w_cls_ar1, w_orth), hidden_log_z=7.3),
        ),
        (
            "Composed_4Warp_StudentT25",
            PushforwardProgram(base=base_t, warps=(w_cls_eq, w_funnel, w_hs, w_orth), hidden_log_z=-4.2),
        ),
    ]

    parity_results: dict[str, Any] = {}
    for idx_tc, (name, prog) in enumerate(test_cases):
        tc_rng = np.random.default_rng(20260 + idx_tc)
        zs = prog.base.sample_exact(tc_rng, 16)
        xs, ld_fwd = prog.forward_and_log_det_batch(zs)
        z_rec, ld_inv = prog.inverse_batch(xs)
        rt_err = float(np.max(np.abs(z_rec - zs)))
        ld_cons_err = float(np.max(np.abs(ld_fwd - ld_inv)))
        jac_err = max(abs(_fd_jac_logdet(prog, zs[i]) - float(ld_fwd[i])) for i in range(4))
        lp_np, g_np = prog.log_prob_and_grad_batch(xs)
        fd_g_err = max(float(np.max(np.abs(_fd_grad(prog, xs[i]) - g_np[i]))) for i in range(4))
        fd_g_rel_err = max(
            float(np.max(np.abs(_fd_grad(prog, xs[i]) - g_np[i]))) / max(1.0, float(np.max(np.abs(g_np[i]))))
            for i in range(4)
        )

        jax_lp = program_to_jax_log_prob(prog)
        jax_vg = jax.jit(jax.value_and_grad(jax_lp))
        jax_lp_err = 0.0
        jax_g_err = 0.0
        for i in range(8):
            lp_j, g_j = jax_vg(jnp.asarray(xs[i], dtype=jnp.float64))
            jax_lp_err = max(jax_lp_err, abs(float(lp_j) - float(lp_np[i])))
            jax_g_err = max(jax_g_err, float(np.max(np.abs(np.asarray(g_j) - g_np[i]))))

        ok_var, p_exp, _ = has_guaranteed_finite_variance(prog)
        assert rt_err < 1e-9 and ld_cons_err < 1e-9, f"{name}: rt={rt_err}, ld={ld_cons_err}"
        assert jac_err < 1e-6 and fd_g_rel_err < 1e-5, f"{name}: jac={jac_err}, fd_g_rel={fd_g_rel_err}"
        assert jax_lp_err < 1e-9 and jax_g_err < 1e-9, f"{name}: jax_lp={jax_lp_err}, jax_g={jax_g_err}"
        assert ok_var and p_exp == 1.0, f"{name}: finite variance failed"

        parity_results[name] = {
            "roundtrip_err": rt_err,
            "fd_jac_err": jac_err,
            "fd_grad_err": fd_g_err,
            "fd_grad_rel_err": fd_g_rel_err,
            "jax_lp_err": jax_lp_err,
            "jax_grad_err": jax_g_err,
            "growth_exponent": p_exp,
            "finite_variance_certified": ok_var,
        }

    # Exact 64-node Gauss-Hermite marginal variance check on PartiallyCenteredGroupFunnel
    gh_x, gh_w = hermgauss(64)
    z_tau_nodes = np.sqrt(2.0) * gh_x
    weights = gh_w / np.sqrt(np.pi)
    log_sig_nodes = w_funnel.alpha * w_funnel.cap * np.tanh(z_tau_nodes / w_funnel.cap) + w_funnel.log_sigma0
    exact_var_g = float(w_funnel.gamma**2 + np.sum(weights * np.exp(2.0 * log_sig_nodes)))

    base_std = MixBase(kind="normal", weights=np.array([1.0]), means=np.zeros((1, dim)), scales=np.ones((1, dim)))
    draws_mc = PushforwardProgram(base=base_std, warps=(w_funnel,)).sample_exact(rng, 200_000)
    emp_var_g = float(np.mean(np.var(draws_mc[:, [2, 3, 4, 5, 6]], axis=0)))
    rel_err = abs(emp_var_g - exact_var_g) / exact_var_g
    assert rel_err < 0.015, f"Gauss-Hermite moment mismatch: {rel_err}"

    return {
        "parity_tests": parity_results,
        "exact_moment_check": {
            "exact_quadrature_var": exact_var_g,
            "mc_200k_var": emp_var_g,
            "rel_err": rel_err,
        },
    }


# ---------------------------------------------------------------------------
# 3. Diagnostics & Exact Evaluation Counting Instrumentation
# ---------------------------------------------------------------------------


def load_frozen_panel(path: Path) -> list[tuple[str, PushforwardProgram, PushforwardProgram]]:
    """Load the exact frozen unblinded & blinded 10-case panel serialized by run_bench.py."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[tuple[str, PushforwardProgram, PushforwardProgram]] = []
    for item in data["panel"]:
        out.append(
            (
                str(item["ce_id"]),
                program_from_dict(item["unblinded"]),
                program_from_dict(item["blinded"]),
            )
        )
    return out


def blackjax_folded_rhat(chains: np.ndarray) -> float:
    """Compute maximum folded rank-normalized split R-hat using BlackJAX diagnostics.rhat."""
    arr = jnp.asarray(chains, dtype=jnp.float64)
    vals = np.asarray(blackjax.diagnostics.rhat(arr, chain_axis=0, sample_axis=1), dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        return float("inf")
    return float(np.max(vals))


def blackjax_psis_khat(log_w: np.ndarray) -> float:
    """Sensitivity check: BlackJAX 1.7.1 PSIS Pareto k-hat (Vehtari rate-averaged shrunk estimator)."""
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    lw_c = lw - np.max(lw)
    if float(np.max(np.abs(lw_c))) <= 1e-12:
        return 0.0
    _, k_val = blackjax.diagnostics.psis_weights(jnp.asarray(lw_c, dtype=jnp.float64))
    return float(k_val)


def chain_minority_occupancy(blind_prog: PushforwardProgram, chains: np.ndarray) -> list[int] | None:
    """For multimodal targets, count per-chain draws assigned to the smallest-weight component."""
    if blind_prog.base.n_components < 2:
        return None
    min_comp = int(np.argmin(blind_prog.base.weights))
    counts: list[int] = []
    for c_idx in range(chains.shape[0]):
        z_c, _ = blind_prog.inverse_batch(chains[c_idx])
        resp = blind_prog.base.responsibilities_batch(z_c)
        assigned = np.argmax(resp, axis=1)
        counts.append(int(np.sum(assigned == min_comp)))
    return counts


def safe_pareto_khat(log_w: np.ndarray) -> float:
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    return float(pareto_khat(lw))


def make_counted_log_prob(
    fn: Callable[[jax.Array], jax.Array],
) -> tuple[Callable[[jax.Array], jax.Array], dict[str, int]]:
    """Wrap pure-JAX scalar log_prob(x) to count exact scalar val and grad evals."""
    counts = {"val": 0, "grad": 0}
    lock = threading.Lock()

    def _inc_val(x0):
        n = int(np.asarray(x0).size)
        with lock:
            counts["val"] += n

    def _inc_grad(x0):
        n = int(np.asarray(x0).size)
        with lock:
            counts["grad"] += n

    @jax.custom_vjp
    def wrapped(x: jax.Array) -> jax.Array:
        jax.debug.callback(_inc_val, x[..., 0])
        return fn(x)

    def fwd(x: jax.Array):
        val, _ = jax.vjp(fn, x)
        jax.debug.callback(_inc_val, x[..., 0])
        return val, (x,)

    def bwd(res, g):
        (x,) = res
        _, vjp_fn = jax.vjp(fn, x)
        jax.debug.callback(_inc_grad, x[..., 0])
        return vjp_fn(g)

    wrapped.defvjp(fwd, bwd)
    return wrapped, counts


def make_grad_counted_log_prob(
    fn: Callable[[jax.Array], jax.Array],
) -> tuple[Callable[[jax.Array], jax.Array], dict[str, int]]:
    """Wrap pure-JAX log_prob(x) to count exact grad evals without slowing pure-forward vmaps."""
    counts = {"grad": 0}
    lock = threading.Lock()

    def _inc_grad(x0):
        n = int(np.asarray(x0).size)
        with lock:
            counts["grad"] += n

    @jax.custom_vjp
    def wrapped(x: jax.Array) -> jax.Array:
        return fn(x)

    def fwd(x: jax.Array):
        return fn(x), (x,)

    def bwd(res, g):
        (x,) = res
        _, vjp_fn = jax.vjp(fn, x)
        jax.debug.callback(_inc_grad, x[..., 0])
        return vjp_fn(g)

    wrapped.defvjp(fwd, bwd)
    return wrapped, counts


# ---------------------------------------------------------------------------
# 4. Five Instrumented Production Samplers
# ---------------------------------------------------------------------------


def run_blackjax_nuts_instrumented(
    log_prob: Callable[[jax.Array], jax.Array],
    init_pos: jax.Array,
    key: jax.Array,
    *,
    is_mass_matrix_diagonal: bool = True,
    n_warmup: int = 300,
    n_samples: int = 400,
) -> dict[str, Any]:
    """BlackJAX Window-Adapted NUTS with logical warmup + sampling leapfrog step counts."""
    t0 = time.perf_counter()
    n_chains, dim = init_pos.shape
    k_warm, k_run = jax.random.split(key, 2)

    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        log_prob,
        is_mass_matrix_diagonal=is_mass_matrix_diagonal,
    )

    def _run_chain(pos0, kw, kr):
        (state, params), adapt_info = warmup.run(kw, pos0, num_steps=n_warmup)
        kernel = blackjax.nuts(log_prob, **params).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (
                st_next.position,
                info.num_integration_steps,
                info.is_divergent,
            )

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(
            _step, state, jax.random.split(kr, n_samples)
        )
        return pos_seq, adapt_info.info.num_integration_steps, steps_seq, div_seq

    warm_keys = jax.random.split(k_warm, n_chains)
    run_keys = jax.random.split(k_run, n_chains)
    chains, w_steps, s_steps, divs = jax.vmap(_run_chain)(init_pos, warm_keys, run_keys)
    chains.block_until_ready()
    wall_s = time.perf_counter() - t0

    warmup_grad_evals = int(jnp.sum(w_steps)) + n_chains
    sample_grad_evals = int(jnp.sum(s_steps))
    total_grad_evals = warmup_grad_evals + sample_grad_evals

    ess_vals = np.asarray(
        blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1)
    )
    chains_np = np.asarray(chains, dtype=np.float64)
    return {
        "draws": chains_np.reshape(-1, dim),
        "chains": chains_np,
        "divergences": int(jnp.sum(divs)),
        "min_ess": float(np.nanmin(ess_vals)),
        "warmup_grad_evals": warmup_grad_evals,
        "sample_grad_evals": sample_grad_evals,
        "total_grad_evals": total_grad_evals,
        "total_val_evals": total_grad_evals,
        "wall_s": float(wall_s),
    }


def run_numpyro_nuts_instrumented(
    log_prob: Callable[[jax.Array], jax.Array],
    init_pos: jax.Array,
    key: jax.Array,
    *,
    dense_mass: bool = False,
    n_warmup: int = 300,
    n_samples: int = 400,
) -> dict[str, Any]:
    """NumPyro NUTS with logical warmup + sampling leapfrog step counts via collect_warmup=True."""
    t0 = time.perf_counter()
    n_chains, dim = init_pos.shape
    k_warm, k_run = jax.random.split(key, 2)

    nuts = NumPyroNUTS(
        potential_fn=lambda x: -log_prob(x),
        dense_mass=dense_mass,
        target_accept_prob=0.8,
        max_tree_depth=10,
    )
    mcmc = MCMC(
        nuts,
        num_warmup=n_warmup,
        num_samples=n_samples,
        num_chains=n_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.warmup(
        k_warm,
        init_params=init_pos,
        extra_fields=("num_steps", "diverging"),
        collect_warmup=True,
    )
    ef_w = mcmc.get_extra_fields(group_by_chain=True)
    mcmc.run(k_run, extra_fields=("num_steps", "diverging"))
    ef_s = mcmc.get_extra_fields(group_by_chain=True)
    chains = mcmc.get_samples(group_by_chain=True)
    chains.block_until_ready()
    wall_s = time.perf_counter() - t0

    warmup_grad_evals = int(jnp.sum(ef_w["num_steps"])) + n_chains
    sample_grad_evals = int(jnp.sum(ef_s["num_steps"]))
    total_grad_evals = warmup_grad_evals + sample_grad_evals

    ess_vals = np.asarray(
        blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1)
    )
    chains_np = np.asarray(chains, dtype=np.float64)
    return {
        "draws": chains_np.reshape(-1, dim),
        "chains": chains_np,
        "divergences": int(jnp.sum(ef_s["diverging"])),
        "min_ess": float(np.nanmin(ess_vals)),
        "warmup_grad_evals": warmup_grad_evals,
        "sample_grad_evals": sample_grad_evals,
        "total_grad_evals": total_grad_evals,
        "total_val_evals": total_grad_evals,
        "wall_s": float(wall_s),
    }


def run_blackjax_adaptive_smc_instrumented(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    *,
    n_particles: int = 512,
    n_mcmc_steps: int = 5,
    prior_scale: float = 2.5,
    target_ess: float = 0.75,
    max_steps: int = 80,
) -> dict[str, Any]:
    """BlackJAX Adaptive Tempered SMC (RMH) with synchronized eval counts, returned weights, and stage Pareto k-hat."""
    t0 = time.perf_counter()
    counted_lp, counts = make_counted_log_prob(log_prob)
    k_init, k_run = jax.random.split(key, 2)

    def log_prior(x: jax.Array) -> jax.Array:
        return jnp.sum(
            -0.5 * jnp.log(2.0 * jnp.pi)
            - jnp.log(prior_scale)
            - 0.5 * (x / prior_scale) ** 2
        )

    def log_lik(x: jax.Array) -> jax.Array:
        return counted_lp(x) - log_prior(x)

    init_particles = jax.random.normal(k_init, (n_particles, dim)) * prior_scale
    rmh_step = blackjax.rmh.build_kernel()
    rmh_init = blackjax.rmh.init

    def _rmh_proposal(rng_key, position):
        return position + jax.random.normal(rng_key, position.shape) * (0.5 / jnp.sqrt(dim))

    smc = blackjax.adaptive_tempered_smc(
        logprior_fn=log_prior,
        loglikelihood_fn=log_lik,
        mcmc_step_fn=lambda rng, state, lpdf: rmh_step(rng, state, lpdf, _rmh_proposal),
        mcmc_init_fn=rmh_init,
        mcmc_parameters={},
        resampling_fn=blackjax.smc.resampling.systematic,
        target_ess=target_ess,
        num_mcmc_steps=n_mcmc_steps,
    )

    step_jit = jax.jit(smc.step)
    state = smc.init(init_particles)
    n_steps = 0
    k_cur = k_run
    max_stage_khat = 0.0
    max_stage_khat_bj = 0.0
    min_stage_ess_frac = 1.0

    while float(state.tempering_param) < 1.0 - 1e-9 and n_steps < max_steps:
        beta_prev = float(state.tempering_param)
        k_cur, k_step = jax.random.split(k_cur)
        state, _ = step_jit(k_step, state)
        beta_next = float(state.tempering_param)
        delta_beta = max(0.0, beta_next - beta_prev)

        if delta_beta > 0.0:
            w = np.asarray(state.weights, dtype=np.float64)
            if np.all(np.isfinite(w)) and np.all(w > 0.0) and float(np.sum(w)) > 0.0:
                w = w / float(np.sum(w))
                lw = np.log(w)
                kh = safe_pareto_khat(lw)
                kh_bj = blackjax_psis_khat(lw)
                ess_frac = float(1.0 / np.sum(w**2)) / n_particles
                max_stage_khat = max(max_stage_khat, kh)
                max_stage_khat_bj = max(max_stage_khat_bj, kh_bj)
                min_stage_ess_frac = min(min_stage_ess_frac, ess_frac)
            else:
                max_stage_khat = float("inf")
                max_stage_khat_bj = float("inf")
                min_stage_ess_frac = 0.0
        n_steps += 1

    state.particles.block_until_ready()
    jax.effects_barrier()
    wall_s = time.perf_counter() - t0
    reached_beta_1 = bool(float(state.tempering_param) >= 1.0 - 1e-6)
    if not reached_beta_1:
        max_stage_khat = float("inf")
        max_stage_khat_bj = float("inf")

    draws = np.asarray(state.particles, dtype=np.float64)
    final_w = np.asarray(state.weights, dtype=np.float64)
    if np.all(np.isfinite(final_w)) and float(np.sum(final_w)) > 0.0:
        final_w = final_w / float(np.sum(final_w))
        with np.errstate(divide="ignore"):
            log_w_norm = np.where(final_w > 0.0, np.log(final_w), -1e300)
        log_w_norm = log_w_norm - float(jax_logsumexp(log_w_norm))
    else:
        log_w_norm = np.full(len(draws), np.nan, dtype=np.float64)
        max_stage_khat = float("inf")
        max_stage_khat_bj = float("inf")

    return {
        "draws": draws,
        "log_w_norm": log_w_norm,
        "k_hat": float(max_stage_khat),
        "k_hat_bj": float(max_stage_khat_bj),
        "min_stage_ess_frac": float(min_stage_ess_frac),
        "n_steps": n_steps,
        "reached_beta_1": reached_beta_1,
        "final_beta": float(state.tempering_param),
        "warmup_grad_evals": 0,
        "sample_grad_evals": int(counts["grad"]),
        "total_grad_evals": int(counts["grad"]),
        "total_val_evals": int(counts["val"]),
        "wall_s": float(wall_s),
    }


def run_blackjax_multipathfinder_instrumented(
    log_prob: Callable[[jax.Array], jax.Array],
    dim: int,
    key: jax.Array,
    *,
    num_paths: int = 8,
    num_samples: int = 1024,
    init_scale: float = 1.5,
    maxiter: int = 30,
    elbo_samples: int = 200,
) -> dict[str, Any]:
    """BlackJAX Multi-Path Pathfinder (raw IS): 8 single-path fits pooled with raw importance weights.

    Reports synchronized instrumented L-BFGS gradient calls and nominal forward log_prob queries
    (fit_grad_total + num_paths * (maxiter + 1) * elbo_samples + num_paths * n_per_path).
    """
    t0 = time.perf_counter()
    grad_counted_lp, counts = make_grad_counted_log_prob(log_prob)
    k_init, k_fit, k_samp = jax.random.split(key, 3)
    init_pos = jax.random.normal(k_init, (num_paths, dim)) * init_scale
    n_per_path = max(16, num_samples // num_paths)

    def _fit_one(pos0, kf, ks):
        state, _ = bj_pf.approximate(
            kf, grad_counted_lp, pos0, num_samples=elbo_samples, maxiter=maxiter
        )
        draws_k, logq_k = bj_pf.sample(ks, state, num_samples=n_per_path)
        logp_k = jax.vmap(log_prob)(draws_k)
        return draws_k, logp_k, logq_k

    fit_keys = jax.random.split(k_fit, num_paths)
    samp_keys = jax.random.split(k_samp, num_paths)
    draws_all, logp_all, logq_all = jax.vmap(_fit_one)(init_pos, fit_keys, samp_keys)
    draws_all.block_until_ready()
    jax.effects_barrier()
    wall_s = time.perf_counter() - t0

    fit_grad_total = int(counts["grad"])
    fit_val_total = fit_grad_total + num_paths * (maxiter + 1) * elbo_samples
    samp_val_total = num_paths * n_per_path

    draws = np.asarray(draws_all, dtype=np.float64).reshape(-1, dim)
    log_w = np.asarray((logp_all - logq_all).reshape(-1), dtype=np.float64)

    finite = np.isfinite(log_w) & np.all(np.isfinite(draws), axis=-1)
    if np.sum(finite) < 8:
        return {
            "draws": draws,
            "log_w_norm": np.full(len(draws), np.nan, dtype=np.float64),
            "weights": None,
            "ess": 0.0,
            "ess_ratio": 0.0,
            "warmup_grad_evals": fit_grad_total,
            "sample_grad_evals": 0,
            "total_grad_evals": fit_grad_total,
            "total_val_evals": fit_val_total + samp_val_total,
            "wall_s": float(wall_s),
        }

    draws_f = draws[finite]
    lw_f = log_w[finite]
    lw_norm = lw_f - float(jax_logsumexp(lw_f))
    w = np.exp(lw_norm)
    ess = float(1.0 / np.sum(w**2))
    return {
        "draws": draws_f,
        "log_w_norm": lw_norm,
        "weights": w,
        "ess": ess,
        "ess_ratio": ess / len(draws_f),
        "warmup_grad_evals": fit_grad_total,
        "sample_grad_evals": 0,
        "total_grad_evals": fit_grad_total,
        "total_val_evals": fit_val_total + samp_val_total,
        "wall_s": float(wall_s),
    }


# ---------------------------------------------------------------------------
# 5. Red-Team Suites (Oracle-Solvable, Hierarchical Latent-Class, 4D-8D Stress)
# ---------------------------------------------------------------------------


def build_oracle_solvable_redteam() -> tuple[list[tuple[str, PushforwardProgram, PushforwardProgram]], dict[str, Any]]:
    """Construct 4 blinded targets passing BOTH check_red_hygiene AND oracle_solvability_gate."""
    rng = np.random.default_rng(909)
    candidates: list[tuple[str, PushforwardProgram]] = [
        (
            "os_0_gauss_3d",
            PushforwardProgram(
                name="os_0_gauss_3d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.70, 0.30]),
                    means=np.array([[0.0, 0.0, 0.0], [3.3, 3.0, 0.0]]),
                    scales=np.array([[0.65, 0.65, 0.65], [0.40, 0.40, 0.40]]),
                ),
                warps=(),
            ),
        ),
        (
            "os_1_gauss_4d",
            PushforwardProgram(
                name="os_1_gauss_4d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.70, 0.30]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0], [3.0, 2.8, 0.0, 0.0]]),
                    scales=np.array([[0.70, 0.70, 0.70, 0.70], [0.40, 0.40, 0.40, 0.40]]),
                ),
                warps=(),
            ),
        ),
        (
            "os_2_funnel_3d",
            PushforwardProgram(
                name="os_2_funnel_3d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.68, 0.32]),
                    means=np.array([[0.0, 0.0, 0.0], [3.0, 2.8, 0.0]]),
                    scales=np.array([[0.65, 0.65, 0.65], [0.40, 0.40, 0.40]]),
                ),
                warps=(FunnelWarp(axis=0, alpha=0.85),),
            ),
        ),
        (
            "os_3_pinch_3d",
            PushforwardProgram(
                name="os_3_pinch_3d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.68, 0.32]),
                    means=np.array([[0.0, 0.0, 0.0], [3.1, 2.9, 0.0]]),
                    scales=np.array([[0.65, 0.65, 0.65], [0.40, 0.40, 0.40]]),
                ),
                warps=(PlanarPinch(direction=np.array([1.0, -1.0, 0.5]), alpha=0.70, bias=0.3),),
            ),
        ),
    ]
    verified: list[tuple[str, PushforwardProgram, PushforwardProgram]] = []
    meta: dict[str, Any] = {}
    for name, prog in candidates:
        ok_h, reason_h, _ = check_red_hygiene(prog, rng)
        ok_s, solver_s, err_s = oracle_solvability_gate(prog, np.random.default_rng(101))
        blind_prog = prog.with_random_isometry(rng)
        ok_hb, reason_hb, _ = check_red_hygiene(blind_prog, rng)
        ok_sb, solver_sb, err_sb = oracle_solvability_gate(blind_prog, np.random.default_rng(102))
        assert ok_h and ok_hb and (ok_s or ok_sb), f"{name}: hyg={ok_h}/{ok_hb} ({reason_h}/{reason_hb}), orc={ok_s}/{ok_sb}"
        verified.append((name, prog, blind_prog))
        meta[name] = {
            "oracle_unblind_ok": ok_s,
            "oracle_unblind_solver": solver_s,
            "oracle_unblind_e": round(err_s, 4),
            "oracle_blind_ok": ok_sb,
            "oracle_blind_solver": solver_sb,
            "oracle_blind_e": round(err_sb, 4),
        }
    return verified, meta


def build_hierarchical_latent_class_suite() -> list[tuple[str, PushforwardProgram, PushforwardProgram]]:
    """Construct 3 Stan-like hierarchical latent-class targets (all p(T)=1.0, Red-Hygiene verified)."""
    rng = np.random.default_rng(9001)
    cases = [
        ("stan_pcgf_lc_4d", 4, "pcgf", 5.2, 0.30, 0.38),
        ("stan_horseshoe_lc_5d", 5, "hs", 5.2, 0.30, 0.38),
        ("stan_corr_logit_lc_4d", 4, "cls", 5.4, 0.30, 0.38),
    ]
    verified: list[tuple[str, PushforwardProgram, PushforwardProgram]] = []
    for name, dim, wkind, sep, mw, ms in cases:
        dvec = rng.standard_normal(dim)
        dvec /= np.linalg.norm(dvec) + 1e-12
        m0 = np.zeros(dim)
        m1 = np.clip(sep * dvec, -5.5, 5.5)
        base = MixBase(
            kind="normal",
            weights=np.array([1.0 - mw, mw], dtype=np.float64),
            means=np.vstack([m0, m1]),
            scales=np.vstack([np.ones(dim), np.full(dim, ms)]),
            df=5.0,
        )
        if wkind == "pcgf":
            warps = (
                PartiallyCenteredGroupFunnel(
                    mu_axis=0, tau_axis=1, group_axes=tuple(range(2, dim)),
                    alpha=0.38, gamma=0.55, log_sigma0=-0.1,
                ),
            )
        elif wkind == "hs":
            m_hs = (dim - 1) // 2
            warps = (
                LocalGlobalHorseshoeWarp(
                    tau_axis=0,
                    local_axes=tuple(range(1, 1 + m_hs)),
                    beta_axes=tuple(range(1 + m_hs, 1 + 2 * m_hs)),
                    alpha_tau=0.42, alpha_lam=0.40, log_slab=1.4, shift_tau=-0.2,
                ),
            )
        else:
            warps = (
                CorrelatedLogisticSkewBlock(
                    skew_pos=np.full(dim, 1.45), skew_neg=np.full(dim, 0.65),
                    rho=0.72, eps=0.45, corr_type="ar1",
                ),
            )
        cand = PushforwardProgram(base=base, warps=warps, name=name)
        blind = cand.with_random_isometry(rng)
        ok_hyg, msg_hyg, _ = check_red_hygiene(blind, rng)
        ok_var, p_exp, _ = has_guaranteed_finite_variance(blind)
        assert ok_hyg and ok_var and p_exp == 1.0, f"{name}: hyg={msg_hyg}, p={p_exp}"
        verified.append((name, cand, blind))
    return verified


def build_stress_redteam_suite() -> list[tuple[str, PushforwardProgram, PushforwardProgram]]:
    """Construct 6 Red-Hygiene-verified blinded 4D-8D stress red-team targets."""
    rng = np.random.default_rng(20260417)
    specs: list[tuple[str, PushforwardProgram]] = [
        (
            "rt_0_deep_valley_4d",
            PushforwardProgram(
                name="rt_0_deep_valley_4d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.70, 0.30]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0], [3.8, 3.6, 0.2, -0.2]]),
                    scales=np.array([[0.50, 0.50, 0.50, 0.50], [0.35, 0.35, 0.35, 0.35]]),
                ),
                warps=(),
            ),
        ),
        (
            "rt_1_hidden_pocket_6d",
            PushforwardProgram(
                name="rt_1_hidden_pocket_6d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.65, 0.35]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [3.4, 3.4, 0.0, 0.0, 0.0, 0.0]]),
                    scales=np.array([[1.10] * 6, [0.22] * 6]),
                ),
                warps=(),
            ),
        ),
        (
            "rt_2_funnel_mix_5d",
            PushforwardProgram(
                name="rt_2_funnel_mix_5d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.68, 0.32]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [3.2, 3.2, 0.0, 0.0, 0.0]]),
                    scales=np.array([[0.65] * 5, [0.35] * 5]),
                ),
                warps=(FunnelWarp(axis=0, alpha=1.20),),
            ),
        ),
        (
            "rt_3_rosen_mix_4d",
            PushforwardProgram(
                name="rt_3_rosen_mix_4d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.68, 0.32]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0], [3.4, 3.2, 0.0, 0.0]]),
                    scales=np.array([[0.55] * 4, [0.35] * 4]),
                ),
                warps=(RosenbrockShear(axis=0, alpha=0.75, offset=1.0),),
            ),
        ),
        (
            "rt_4_sinh_skew_5d",
            PushforwardProgram(
                name="rt_4_sinh_skew_5d",
                base=MixBase(
                    kind="student_t",
                    weights=np.array([0.65, 0.35]),
                    means=np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [3.8, 3.6, 0.0, 0.0, 0.0]]),
                    scales=np.array([[0.50] * 5, [0.30] * 5]),
                    df=3.5,
                ),
                warps=(
                    SinhArcsinh(
                        skew=np.array([1.2, -0.8, 0.6, 0.0, 0.0]),
                        tail=np.array([1.4, 1.2, 1.0, 1.0, 1.0]),
                    ),
                ),
            ),
        ),
        (
            "rt_5_pinch_8d",
            PushforwardProgram(
                name="rt_5_pinch_8d",
                base=MixBase(
                    kind="normal",
                    weights=np.array([0.66, 0.34]),
                    means=np.stack([np.zeros(8), np.array([3.6, 3.6, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0])]),
                    scales=np.stack([np.full(8, 0.65), np.full(8, 0.35)]),
                ),
                warps=(
                    PlanarPinch(
                        direction=np.array([1.0, -1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
                        alpha=0.80,
                        bias=0.5,
                    ),
                ),
            ),
        ),
    ]
    verified: list[tuple[str, PushforwardProgram, PushforwardProgram]] = []
    for name, prog in specs:
        ok, reason, _ = check_red_hygiene(prog, rng)
        assert ok, f"Red-hygiene failed for {name}: {reason}"
        blind_prog = prog.with_random_isometry(rng)
        ok_b, reason_b, _ = check_red_hygiene(blind_prog, rng)
        assert ok_b, f"Blinded red-hygiene failed for {name}: {reason_b}"
        verified.append((name, prog, blind_prog))
    return verified


# ---------------------------------------------------------------------------
# 6. Unified 5-Sampler Evaluation Helper
# ---------------------------------------------------------------------------


def evaluate_target_all_samplers(
    suite: str,
    target_id: str,
    unblind_prog: PushforwardProgram,
    blind_prog: PushforwardProgram,
    seed_base: int,
) -> list[dict[str, Any]]:
    jax_lp = program_to_jax_log_prob(blind_prog)
    dim = blind_prog.dim
    n_chains, n_warmup, n_samples = 4, 300, 400

    # Shared initial positions across all 3 NUTS variants for apples-to-apples comparison
    k_init = jax.random.PRNGKey(seed_base + 1)
    init_pos = jax.random.normal(k_init, (n_chains, dim)) * 1.0

    rows: list[dict[str, Any]] = []
    nuts_configs = [
        ("blackjax_nuts_diag", "bj_diag"),
        ("blackjax_nuts_dense", "bj_dense"),
        ("numpyro_nuts_diag", "np_diag"),
    ]
    for s_idx, (solver_name, kind) in enumerate(nuts_configs):
        k_s = jax.random.PRNGKey(seed_base + 10 + s_idx)
        if kind == "bj_diag":
            res = run_blackjax_nuts_instrumented(
                jax_lp, init_pos, k_s, is_mass_matrix_diagonal=True, n_warmup=n_warmup, n_samples=n_samples
            )
        elif kind == "bj_dense":
            res = run_blackjax_nuts_instrumented(
                jax_lp, init_pos, k_s, is_mass_matrix_diagonal=False, n_warmup=n_warmup, n_samples=n_samples
            )
        else:
            res = run_numpyro_nuts_instrumented(
                jax_lp, init_pos, k_s, dense_mass=False, n_warmup=n_warmup, n_samples=n_samples
            )

        draws = res["draws"]
        lw = np.zeros(len(draws), dtype=np.float64)
        rhat_fold = blackjax_folded_rhat(res["chains"])
        rhat_loc = rank_split_rhat(res["chains"])
        divs = int(res["divergences"])
        ev = evaluate_against_exact(blind_prog, draws, lw, seed=seed_base + 100 + s_idx)
        out = classify_outcome(3, float("nan"), rhat_fold, ev["e_true"], ev["tvd"], divergences=divs, route="mcmc")
        occ = chain_minority_occupancy(blind_prog, res["chains"])
        rows.append(
            {
                "suite": suite,
                "target": target_id,
                "sig": unblind_prog.signature(),
                "dim": dim,
                "solver": solver_name,
                "e_true": round(ev["e_true"], 4),
                "tvd": round(ev["tvd"], 4),
                "swd": round(ev["swd"], 4),
                "rhat": round(rhat_fold, 4) if np.isfinite(rhat_fold) else "inf",
                "rhat_local": round(rhat_loc, 4) if np.isfinite(rhat_loc) else "inf",
                "k_hat": "",
                "k_hat_bj": "",
                "divergences": divs,
                "min_ess": round(float(res["min_ess"]), 2),
                "warmup_grad_evals": res["warmup_grad_evals"],
                "sample_grad_evals": res["sample_grad_evals"],
                "total_grad_evals": res["total_grad_evals"],
                "total_val_evals": res["total_val_evals"],
                "minority_occ": str(occ) if occ is not None else "",
                "accuracy_pass": int(out["accuracy_pass"]),
                "strict_pass": int(out["strict_pass"]),
                "flagged_pass": int(out["flagged_pass"]),
                "flagged_fail": int(out["flagged_fail"]),
                "silent_fail": int(out["silent_fail"]),
                "wall_s": round(float(res["wall_s"]), 3),
            }
        )

    # 4: BlackJAX Adaptive Tempered SMC (RMH)
    smc_res = run_blackjax_adaptive_smc_instrumented(
        jax_lp, dim=dim, key=jax.random.PRNGKey(seed_base + 20),
        n_particles=512, n_mcmc_steps=5, prior_scale=2.5, target_ess=0.75, max_steps=80,
    )
    smc_ev = evaluate_against_exact(blind_prog, smc_res["draws"], smc_res["log_w_norm"], seed=seed_base + 200)
    smc_out = classify_outcome(3, smc_res["k_hat"], float("nan"), smc_ev["e_true"], smc_ev["tvd"], route="smc")
    rows.append(
        {
            "suite": suite,
            "target": target_id,
            "sig": unblind_prog.signature(),
            "dim": dim,
            "solver": "blackjax_adaptive_smc",
            "e_true": round(smc_ev["e_true"], 4),
            "tvd": round(smc_ev["tvd"], 4),
            "swd": round(smc_ev["swd"], 4),
            "rhat": "",
            "rhat_local": "",
            "k_hat": round(smc_res["k_hat"], 4) if np.isfinite(smc_res["k_hat"]) else "inf",
            "k_hat_bj": round(smc_res["k_hat_bj"], 4) if np.isfinite(smc_res["k_hat_bj"]) else "inf",
            "divergences": 0,
            "min_ess": round(float(smc_res["min_stage_ess_frac"] * 512), 2),
            "warmup_grad_evals": 0,
            "sample_grad_evals": smc_res["sample_grad_evals"],
            "total_grad_evals": smc_res["total_grad_evals"],
            "total_val_evals": smc_res["total_val_evals"],
            "minority_occ": f"steps={smc_res['n_steps']},beta={smc_res['final_beta']:.2f}",
            "accuracy_pass": int(smc_out["accuracy_pass"]),
            "strict_pass": int(smc_out["strict_pass"]),
            "flagged_pass": int(smc_out["flagged_pass"]),
            "flagged_fail": int(smc_out["flagged_fail"]),
            "silent_fail": int(smc_out["silent_fail"]),
            "wall_s": round(float(smc_res["wall_s"]), 3),
        }
    )

    # 5: BlackJAX Multi-Path Pathfinder (raw IS)
    pf_res = run_blackjax_multipathfinder_instrumented(
        jax_lp, dim=dim, key=jax.random.PRNGKey(seed_base + 30),
        num_paths=8, num_samples=1024, init_scale=1.5,
    )
    if pf_res["weights"] is None:
        pf_khat = float("inf")
        pf_khat_bj = float("inf")
    else:
        pf_khat = safe_pareto_khat(pf_res["log_w_norm"])
        pf_khat_bj = blackjax_psis_khat(pf_res["log_w_norm"])
    pf_ev = evaluate_against_exact(blind_prog, pf_res["draws"], pf_res["log_w_norm"], seed=seed_base + 300)
    pf_out = classify_outcome(1, pf_khat, float("nan"), pf_ev["e_true"], pf_ev["tvd"], route="is")
    rows.append(
        {
            "suite": suite,
            "target": target_id,
            "sig": unblind_prog.signature(),
            "dim": dim,
            "solver": "blackjax_multipathfinder",
            "e_true": round(pf_ev["e_true"], 4),
            "tvd": round(pf_ev["tvd"], 4),
            "swd": round(pf_ev["swd"], 4),
            "rhat": "",
            "rhat_local": "",
            "k_hat": round(pf_khat, 4) if np.isfinite(pf_khat) else "inf",
            "k_hat_bj": round(pf_khat_bj, 4) if np.isfinite(pf_khat_bj) else "inf",
            "divergences": 0,
            "min_ess": round(float(pf_res["ess"]), 2),
            "warmup_grad_evals": pf_res["warmup_grad_evals"],
            "sample_grad_evals": pf_res["sample_grad_evals"],
            "total_grad_evals": pf_res["total_grad_evals"],
            "total_val_evals": pf_res["total_val_evals"],
            "minority_occ": f"ess_r={pf_res['ess_ratio']:.3f}",
            "accuracy_pass": int(pf_out["accuracy_pass"]),
            "strict_pass": int(pf_out["strict_pass"]),
            "flagged_pass": int(pf_out["flagged_pass"]),
            "flagged_fail": int(pf_out["flagged_fail"]),
            "silent_fail": int(pf_out["silent_fail"]),
            "wall_s": round(float(pf_res["wall_s"]), 3),
        }
    )

    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt_row_summary(rows: list[dict[str, Any]]) -> str:
    return " | ".join(
        f"{r['solver'].replace('blackjax_', 'bj_').replace('numpyro_', 'np_')}: "
        f"e={r['e_true']:.2f} tvd={r['tvd']:.2f} "
        f"{'Rh=' + str(r['rhat']) if r['rhat'] != '' else 'kh=' + str(r['k_hat'])} "
        f"SF={r['silent_fail']} g={r['total_grad_evals']} v={r['total_val_evals']}"
        for r in rows
    )


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 0. Verify Stan-like hierarchical warp primitives (round-trip, FD Jacobian, VJP, JAX, p(T)=1.0, moments)
    hier_verify = verify_hierarchical_warps()
    print(
        f"[ok] Verified 3 Stan-like hierarchical warps + 4-warp stacks (p(T)=1.0, "
        f"Gauss-Hermite rel_err={hier_verify['exact_moment_check']['rel_err']:.4%})"
    )

    # 1. Load frozen 10-case blinded panel and verify pure-JAX parity
    panel_path = RESULTS_DIR / "panel_programs.json"
    assert panel_path.exists(), f"Missing {panel_path}; run run_bench.py first."
    frozen_panel = load_frozen_panel(panel_path)

    check_rng = np.random.default_rng(7)
    max_lp_err, max_g_err = 0.0, 0.0
    for _, _, blind_prog in frozen_panel:
        jax_lp = program_to_jax_log_prob(blind_prog)
        xs = blind_prog.sample_exact(check_rng, 2)
        lp_np, g_np = blind_prog.log_prob_and_grad_batch(xs)
        for i in range(len(xs)):
            x_j = jnp.asarray(xs[i], dtype=jnp.float64)
            lp_j = float(jax_lp(x_j))
            g_j = np.asarray(jax.grad(jax_lp)(x_j))
            max_lp_err = max(max_lp_err, abs(lp_j - float(lp_np[i])))
            max_g_err = max(max_g_err, float(np.max(np.abs(g_j - g_np[i]))))
    assert max_lp_err < 1e-8 and max_g_err < 1e-7, f"JAX parity failed: lp={max_lp_err}, g={max_g_err}"
    print(f"[ok] Frozen panel JAX parity verified (max_lp_err={max_lp_err:.2e}, max_g_err={max_g_err:.2e})")

    rows: list[dict[str, Any]] = []

    # Suite 1: Frozen 10-case blinded panel x 5 production samplers
    print("\n=== SUITE 1: Frozen 10-Case Blinded Panel (50 runs) ===")
    for idx, (ce_id, u_prog, b_prog) in enumerate(frozen_panel):
        t_rows = evaluate_target_all_samplers("bayes_afl_shrunk", ce_id, u_prog, b_prog, seed_base=10000 + idx * 1000)
        rows.extend(t_rows)
        print(f"  [{ce_id}] {_fmt_row_summary(t_rows)}", flush=True)

    # Suite 2: Oracle-Solvable Red-Team Suite x 5 production samplers
    print("\n=== SUITE 2: Oracle-Solvable Red-Team Suite (20 runs) ===")
    os_suite, os_meta = build_oracle_solvable_redteam()
    for idx, (tid, u_prog, b_prog) in enumerate(os_suite):
        t_rows = evaluate_target_all_samplers("oracle_solvable_redteam", tid, u_prog, b_prog, seed_base=80000 + idx * 1000)
        rows.extend(t_rows)
        print(f"  [{tid}] {_fmt_row_summary(t_rows)}", flush=True)

    # Suite 3: Stan-Like Hierarchical Latent-Class Suite x 5 samplers + long-chain & oracle SMC checks
    print("\n=== SUITE 3: Stan-Like Hierarchical Latent-Class Suite (15 runs + confirm) ===")
    hier_suite = build_hierarchical_latent_class_suite()
    hier_confirm: dict[str, Any] = {}
    for idx, (tid, u_prog, b_prog) in enumerate(hier_suite):
        t_rows = evaluate_target_all_samplers("hierarchical_latent_class", tid, u_prog, b_prog, seed_base=90000 + idx * 1000)
        rows.extend(t_rows)
        print(f"  [{tid}] {_fmt_row_summary(t_rows)}", flush=True)

        # 1,024-particle BlackJAX Adaptive SMC oracle witness (prior_scale=4.0)
        jax_lp = program_to_jax_log_prob(b_prog)
        smc_orc = run_blackjax_adaptive_smc_instrumented(
            jax_lp, dim=b_prog.dim, key=jax.random.PRNGKey(8300 + idx), n_particles=1024, prior_scale=4.0
        )
        smc_orc_ev = evaluate_against_exact(
            b_prog, smc_orc["draws"], smc_orc["log_w_norm"], seed=8400 + idx, n_ref=1000
        )
        smc_orc_out = classify_outcome(
            3, smc_orc["k_hat"], float("nan"), smc_orc_ev["e_true"], smc_orc_ev["tvd"], route="smc"
        )
        confirm_entry: dict[str, Any] = {
            "oracle_smc_1024_e_true": round(float(smc_orc_ev["e_true"]), 4),
            "oracle_smc_1024_tvd": round(float(smc_orc_ev["tvd"]), 4),
            "oracle_smc_1024_k_hat": round(float(smc_orc["k_hat"]), 4) if np.isfinite(smc_orc["k_hat"]) else "inf",
            "oracle_smc_1024_reached_beta_1": bool(smc_orc["reached_beta_1"]),
            "oracle_smc_1024_final_beta": round(float(smc_orc["final_beta"]), 4),
            "oracle_smc_1024_strict_pass": bool(smc_orc_out["strict_pass"]),
        }
        # 4,000-draw long-chain NUTS confirmation on stan_pcgf_lc_4d
        if tid == "stan_pcgf_lc_4d":
            k_long = jax.random.PRNGKey(8200 + idx)
            init_long = jax.random.normal(jax.random.PRNGKey(8250 + idx), (4, b_prog.dim)) * 1.0
            long_res = run_blackjax_nuts_instrumented(
                jax_lp, init_long, k_long, is_mass_matrix_diagonal=True, n_warmup=500, n_samples=1000
            )
            long_rhat = blackjax_folded_rhat(long_res["chains"])
            long_ev = evaluate_against_exact(b_prog, long_res["draws"], np.zeros(len(long_res["draws"])), seed=8299)
            long_out = classify_outcome(
                3, float("nan"), long_rhat, long_ev["e_true"], long_ev["tvd"],
                divergences=int(long_res["divergences"]), route="mcmc",
            )
            confirm_entry["long_chain_4000_nuts"] = {
                "rhat_folded": round(long_rhat, 4),
                "divergences": int(long_res["divergences"]),
                "min_ess": round(float(long_res["min_ess"]), 1),
                "e_true": round(float(long_ev["e_true"]), 4),
                "tvd": round(float(long_ev["tvd"]), 4),
                "warmup_grad_evals": long_res["warmup_grad_evals"],
                "sample_grad_evals": long_res["sample_grad_evals"],
                "total_grad_evals": long_res["total_grad_evals"],
                "minority_occ": chain_minority_occupancy(b_prog, long_res["chains"]),
                "silent_fail": bool(long_out["silent_fail"]),
            }
            print(
                f"    [4000-draw confirm {tid}] Rh={long_rhat:.4f} div={long_res['divergences']} "
                f"ESS={long_res['min_ess']:.1f} e={long_ev['e_true']:.3f} tvd={long_ev['tvd']:.3f} "
                f"SF={int(long_out['silent_fail'])} g={long_res['total_grad_evals']}",
                flush=True,
            )
        hier_confirm[tid] = confirm_entry

    # Suite 4: 4D-8D Stress Red-Team Suite x 5 production samplers
    print("\n=== SUITE 4: 4D-8D Stress Red-Team Suite (30 runs) ===")
    stress_suite = build_stress_redteam_suite()
    for idx, (rt_id, u_prog, b_prog) in enumerate(stress_suite):
        t_rows = evaluate_target_all_samplers("stress_redteam", rt_id, u_prog, b_prog, seed_base=50000 + idx * 1000)
        rows.extend(t_rows)
        print(f"  [{rt_id}] {_fmt_row_summary(t_rows)}", flush=True)

    # Suite 5: posteriordb Static Reference Models (NUTS diag + Multi-Path Pathfinder, exact evals)
    print("\n=== SUITE 5: posteriordb Static Reference Models (6 runs) ===")
    pdb_names = ("eight_schools_centered", "low_dim_gauss_mix", "blr")
    for idx, model_name in enumerate(pdb_names):
        model = load_posteriordb_model(model_name)
        init_pos = jax.random.normal(jax.random.PRNGKey(5000 + idx), (4, model.dim)) * 0.5
        nuts_res = run_blackjax_nuts_instrumented(
            model.log_prob, init_pos, jax.random.PRNGKey(5100 + idx),
            is_mass_matrix_diagonal=True, n_warmup=400, n_samples=500,
        )
        nuts_rhat = blackjax_folded_rhat(nuts_res["chains"])
        nuts_rhat_loc = rank_split_rhat(nuts_res["chains"])
        nuts_divs = int(nuts_res["divergences"])
        nuts_scores = score_against_posteriordb(nuts_res["draws"], model)
        nuts_err = max(nuts_scores["rms_mean_z"], nuts_scores["rms_sd_rel_err"])
        nuts_out = classify_outcome(3, float("nan"), nuts_rhat, nuts_err, 0.0, divergences=nuts_divs, route="mcmc")
        rows.append(
            {
                "suite": "posteriordb",
                "target": model_name,
                "sig": model.posteriordb_id,
                "dim": model.dim,
                "solver": "blackjax_nuts_diag",
                "e_true": round(nuts_err, 4),
                "tvd": "",
                "swd": "",
                "rhat": round(nuts_rhat, 4),
                "rhat_local": round(nuts_rhat_loc, 4),
                "k_hat": "",
                "k_hat_bj": "",
                "divergences": nuts_divs,
                "min_ess": round(float(nuts_res["min_ess"]), 2),
                "warmup_grad_evals": nuts_res["warmup_grad_evals"],
                "sample_grad_evals": nuts_res["sample_grad_evals"],
                "total_grad_evals": nuts_res["total_grad_evals"],
                "total_val_evals": nuts_res["total_val_evals"],
                "minority_occ": "",
                "accuracy_pass": int(nuts_out["accuracy_pass"]),
                "strict_pass": int(nuts_out["strict_pass"]),
                "flagged_pass": int(nuts_out["flagged_pass"]),
                "flagged_fail": int(nuts_out["flagged_fail"]),
                "silent_fail": int(nuts_out["silent_fail"]),
                "wall_s": round(float(nuts_res["wall_s"]), 3),
            }
        )

        pf_res = run_blackjax_multipathfinder_instrumented(
            model.log_prob, dim=model.dim, key=jax.random.PRNGKey(6000 + idx),
            num_paths=8, num_samples=1024, init_scale=0.8,
        )
        pf_weights = pf_res.get("weights", None)
        if pf_weights is None:
            pf_khat = float("inf")
            pf_khat_bj = float("inf")
        else:
            pf_khat = safe_pareto_khat(pf_res["log_w_norm"])
            pf_khat_bj = blackjax_psis_khat(pf_res["log_w_norm"])
        if pf_weights is not None and len(pf_res["draws"]) >= 8:
            pf_scores = score_against_posteriordb(pf_res["draws"], model, weights=pf_weights)
        else:
            pf_scores = {"max_mean_z": 10.0, "rms_mean_z": 10.0, "max_sd_rel_err": 10.0, "rms_sd_rel_err": 10.0}
        pf_err = max(pf_scores["rms_mean_z"], pf_scores["rms_sd_rel_err"])
        pf_out = classify_outcome(1, pf_khat, float("nan"), pf_err, 0.0, route="is")
        rows.append(
            {
                "suite": "posteriordb",
                "target": model_name,
                "sig": model.posteriordb_id,
                "dim": model.dim,
                "solver": "blackjax_multipathfinder",
                "e_true": round(pf_err, 4),
                "tvd": "",
                "swd": "",
                "rhat": "",
                "rhat_local": "",
                "k_hat": round(pf_khat, 4) if np.isfinite(pf_khat) else "inf",
                "k_hat_bj": round(pf_khat_bj, 4) if np.isfinite(pf_khat_bj) else "inf",
                "divergences": 0,
                "min_ess": round(float(pf_res["ess"]), 2),
                "warmup_grad_evals": pf_res["warmup_grad_evals"],
                "sample_grad_evals": pf_res["sample_grad_evals"],
                "total_grad_evals": pf_res["total_grad_evals"],
                "total_val_evals": pf_res["total_val_evals"],
                "minority_occ": f"ess_r={pf_res['ess_ratio']:.3f}",
                "accuracy_pass": int(pf_out["accuracy_pass"]),
                "strict_pass": int(pf_out["strict_pass"]),
                "flagged_pass": int(pf_out["flagged_pass"]),
                "flagged_fail": int(pf_out["flagged_fail"]),
                "silent_fail": int(pf_out["silent_fail"]),
                "wall_s": round(float(pf_res["wall_s"]), 3),
            }
        )
        print(
            f"  [pdb:{model_name}] NUTS: Rh={nuts_rhat:.4f} div={nuts_divs} err={nuts_err:.3f} g={nuts_res['total_grad_evals']} | "
            f"MPF: kh={pf_khat:.3f} err={pf_err:.3f} g={pf_res['total_grad_evals']} v={pf_res['total_val_evals']}",
            flush=True,
        )

    # Aggregate summary by suite and solver
    def _agg(suite_name: str, solver_name: str) -> dict[str, Any]:
        sub = [r for r in rows if r["suite"] == suite_name and r["solver"] == solver_name]
        n = len(sub)
        tvd_vals = [float(r["tvd"]) for r in sub if r["tvd"] != ""]
        rhat_vals = [float(r["rhat"]) for r in sub if r["rhat"] not in ("", "inf")]
        khat_vals = [float(r["k_hat"]) for r in sub if r["k_hat"] not in ("", "inf")]
        return {
            "n_targets": n,
            "silent_fail_count": sum(int(r["silent_fail"]) for r in sub),
            "flagged_fail_count": sum(int(r["flagged_fail"]) for r in sub),
            "flagged_pass_count": sum(int(r["flagged_pass"]) for r in sub),
            "strict_pass_count": sum(int(r["strict_pass"]) for r in sub),
            "accuracy_pass_count": sum(int(r["accuracy_pass"]) for r in sub),
            "silent_fail_rate": round(float(np.mean([r["silent_fail"] for r in sub])), 4),
            "flagged_fail_rate": round(float(np.mean([r["flagged_fail"] for r in sub])), 4),
            "flagged_pass_rate": round(float(np.mean([r["flagged_pass"] for r in sub])), 4),
            "strict_pass_rate": round(float(np.mean([r["strict_pass"] for r in sub])), 4),
            "accuracy_pass_rate": round(float(np.mean([r["accuracy_pass"] for r in sub])), 4),
            "mean_err": round(float(np.mean([r["e_true"] for r in sub])), 4),
            "mean_tvd": round(float(np.mean(tvd_vals)), 4) if tvd_vals else None,
            "median_rhat": round(float(np.median(rhat_vals)), 4) if rhat_vals else None,
            "median_khat": round(float(np.median(khat_vals)), 4) if khat_vals else None,
            "median_warmup_grad": int(np.median([r["warmup_grad_evals"] for r in sub])),
            "median_sample_grad": int(np.median([r["sample_grad_evals"] for r in sub])),
            "median_total_grad": int(np.median([r["total_grad_evals"] for r in sub])),
            "median_total_val": int(np.median([r["total_val_evals"] for r in sub])),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in sub])), 3),
        }

    suites = (
        "bayes_afl_shrunk",
        "oracle_solvable_redteam",
        "hierarchical_latent_class",
        "stress_redteam",
        "posteriordb",
    )
    aggregates: dict[str, Any] = {}
    for s_name in suites:
        solvers = sorted({r["solver"] for r in rows if r["suite"] == s_name})
        aggregates[s_name] = {sv: _agg(s_name, sv) for sv in solvers}

    wall_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "wall_sec": wall_sec,
        "blackjax_version": blackjax.__version__,
        "numpyro_version": numpyro.__version__,
        "jax_version": jax.__version__,
        "rhat_implementation": "blackjax.diagnostics.rhat (folded rank-normalized split R-hat)",
        "jax_parity_max_lp_err": max_lp_err,
        "jax_parity_max_grad_err": max_g_err,
        "thresholds": {
            "tau_err": SILENT_ERR_MIN,
            "tau_rhat": SILENT_RHAT_MAX,
            "tau_khat": SILENT_KHAT_MAX,
            "max_divergences": 0,
        },
        "hierarchical_warp_verification": hier_verify,
        "oracle_gate_meta": os_meta,
        "hierarchical_confirm": hier_confirm,
        "aggregates": aggregates,
        "records": rows,
    }

    write_csv(rows, RESULTS_DIR / "sota_posteriordb.csv")
    (RESULTS_DIR / "sota_posteriordb.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ok] wrote results/sota_posteriordb.csv ({len(rows)} rows) and results/sota_posteriordb.json in {wall_sec:.2f}s")


if __name__ == "__main__":
    main()
