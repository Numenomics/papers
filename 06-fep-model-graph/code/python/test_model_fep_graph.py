"""Unit tests for centered BAR root finding and frozen-execution convergence guards."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PAPER_PY = Path(__file__).resolve().parent
if str(PAPER_PY) not in sys.path:
    sys.path.insert(0, str(PAPER_PY))

import model_fep_graph as mfg


def _make_simple_gaussian_model(name: str, mean: float, dim: int = 2) -> mfg.ModelSpec:
    mu = jnp.full((dim,), mean, dtype=jnp.float64)
    param_names = tuple(f"x{k}" for k in range(dim))

    def lp(theta: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((theta - mu) ** 2)

    def lp_batch(thetas: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((thetas - mu[None, :]) ** 2, axis=-1)

    return mfg.ModelSpec(name=name, param_names=param_names, log_prob=lp, log_prob_batch=lp_batch)


def _sample_gaussian(key: jax.Array, mean: float, n: int, dim: int = 2) -> jax.Array:
    return mean + jax.random.normal(key, (n, dim), dtype=jnp.float64)


def test_bar_shift_invariance_and_strict_tolerance() -> None:
    """Centered BAR solver reproduces exact shift invariance even at +1e8 offset."""
    rng = np.random.default_rng(0)
    l1_base = rng.normal(-5.0, 2.0, size=64)
    l2_base = rng.normal(2.0, 2.0, size=40)
    offset = 1e8

    r0, f1_0, f2_0, mf1_0, mf2_0, _, _, res0, conv0 = mfg.solve_meng_wong_np(
        l1_base, l2_base, max_iters=200, tol=1e-10
    )
    r1, f1_1, f2_1, mf1_1, mf2_1, _, _, res1, conv1 = mfg.solve_meng_wong_np(
        l1_base + offset, l2_base + offset, max_iters=200, tol=1e-10
    )

    assert conv0 and res0 <= 1e-10
    assert conv1 and res1 <= 1e-10
    assert abs((r1 - offset) - r0) < 1e-7
    np.testing.assert_allclose(f1_1, f1_0, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(f2_1, f2_0, rtol=1e-7, atol=1e-7)
    assert abs(0.5 * (mf1_1 + mf2_1) - 0.5 * (mf1_0 + mf2_0)) < 1e-7


def test_bar_fallback_enforces_requested_tolerance_and_nonfinite_fails() -> None:
    """Bracketed fallback rejects residuals above `tol` (never silently accepts 1e-8)."""
    rng = np.random.default_rng(1)
    l1 = rng.normal(-2.0, 1.0, size=32)
    l2 = rng.normal(2.0, 1.0, size=32)

    # Non-finite input must fail cleanly with converged=False
    l1_nan = l1.copy()
    l1_nan[0] = np.nan
    _, _, _, _, _, _, _, res_nan, conv_nan = mfg.solve_meng_wong_np(l1_nan, l2, tol=1e-10)
    assert not conv_nan
    assert not np.isfinite(res_nan)

    # Force fixed-point to skip (max_iters=0) and mock brentq to return a root with residual ~1e-9 > tol=1e-10
    r_true, _, _, _, _, _, _, _, conv_true = mfg.solve_meng_wong_np(l1, l2, max_iters=200, tol=1e-12)
    assert conv_true
    shift = float(0.5 * (np.median(l1) + np.median(l2)))
    bad_rc = (r_true - shift) + 1e-8  # residual will be ~O(1e-9), strictly > 1e-10 but < 1e-8
    with mock.patch.object(mfg.optimize, "brentq", return_value=bad_rc):
        _, _, _, _, _, _, _, res_fb, conv_fb = mfg.solve_meng_wong_np(l1, l2, max_iters=0, tol=1e-10)
    assert res_fb > 1e-10
    assert not conv_fb


def test_frozen_execution_and_attachment_raise_on_failed_bar() -> None:
    """Frozen execution and attachment raise RuntimeError before GLS if BAR fails, while planning escalates."""
    models = [
        _make_simple_gaussian_model("M0", 0.0, dim=2),
        _make_simple_gaussian_model("M1", 1.5, dim=2),
        _make_simple_gaussian_model("M2", 3.0, dim=2),
    ]
    k0, k1, k2, k_plan, k_exec, k_att_p, k_att_e = jax.random.split(jax.random.PRNGKey(42), 7)
    pilot_draws = [_sample_gaussian(k0, 0.0, 64), _sample_gaussian(k1, 1.5, 64), _sample_gaussian(k2, 3.0, 64)]
    exec_draws = [_sample_gaussian(k0, 0.0, 64), _sample_gaussian(k1, 1.5, 64), _sample_gaussian(k2, 3.0, 64)]

    # 1. Build a normal frozen plan that has at least one Tier B edge
    plan = mfg.plan_and_refine_fep_graph(models, pilot_draws, k_plan)
    tier_b_edges = [ep for ep in plan.edge_plans if ep.tier == "tier_b_bridge"]
    assert len(tier_b_edges) > 0, "Expected at least one Tier B edge in test plan"

    # 2. Execute cleanly first to get a valid state for attachment testing
    sol_ok, ests_ok = mfg.execute_frozen_fep_graph(models, exec_draws, plan, k_exec)
    state = mfg.FEPGraphState(
        models=models,
        pilot_draws=pilot_draws,
        exec_draws=exec_draws,
        plan=plan,
        estimates=ests_ok,
        solution=sol_ok,
    )

    orig_mw = mfg.estimate_edge_meng_wong

    def _failing_mw(*args, **kwargs):
        est = orig_mw(*args, **kwargs)
        return replace(est, bar_residual=1e-6, bar_converged=False)

    # 3. Frozen execution MUST raise RuntimeError before GLS reconciliation
    with mock.patch.object(mfg, "estimate_edge_meng_wong", side_effect=_failing_mw):
        with pytest.raises(RuntimeError, match="BAR failed to converge"):
            mfg.execute_frozen_fep_graph(models, exec_draws, plan, k_exec)

    # 4. Pilot planning MUST still escalate failed BAR edges to Tier C without crashing
    with mock.patch.object(mfg, "estimate_edge_meng_wong", side_effect=_failing_mw):
        plan_esc = mfg.plan_and_refine_fep_graph(models, pilot_draws, k_plan)
    assert all(ep.tier != "tier_b_bridge" for ep in plan_esc.edge_plans)

    # 5. Attachment Phase 2 execution MUST raise RuntimeError if BAR fails on a new edge
    m3 = _make_simple_gaussian_model("M3", 2.0, dim=3)  # extra private dim forces Tier B
    k3p, k3e = jax.random.split(jax.random.PRNGKey(99), 2)
    p3 = _sample_gaussian(k3p, 2.0, 64, dim=3)
    e3 = _sample_gaussian(k3e, 2.0, 64, dim=3)

    # Let Phase 1 pilot succeed, then fail BAR only during Phase 2 execution (calls after pilot routing)
    call_counter = {"n": 0}

    def _fail_on_phase2(*args, **kwargs):
        call_counter["n"] += 1
        est = orig_mw(*args, **kwargs)
        # First 2 calls are pilot routing for the k=2 new edges; 3rd+ call is Phase 2 execution
        if call_counter["n"] >= 3:
            return replace(est, bar_residual=1e-6, bar_converged=False)
        return est

    with mock.patch.object(mfg, "estimate_edge_meng_wong", side_effect=_fail_on_phase2):
        with pytest.raises(RuntimeError, match="BAR failed to converge"):
            mfg.attach_model_to_fep_graph(
                state, m3, p3, e3, plan_key=k_att_p, exec_key=k_att_e, k_neighbors=2
            )
