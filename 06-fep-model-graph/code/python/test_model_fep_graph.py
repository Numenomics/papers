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


def test_independent_warp3_exact_gaussian() -> None:
    """Independent Warp-III recovers exact 6D Gaussian log Z accurately."""
    rng = np.random.default_rng(42)
    d = 6
    true_log_z = -17.345
    mu_true = np.linspace(-2.0, 3.0, d)
    A = rng.normal(size=(d, d))
    cov_true = A @ A.T + np.eye(d)
    L_true = np.linalg.cholesky(cov_true)
    Li_true = np.linalg.inv(L_true)
    const = true_log_z - 0.5 * d * np.log(2.0 * np.pi) - np.sum(np.log(np.diag(L_true)))

    def lp(xs: np.ndarray) -> np.ndarray:
        z = (xs - mu_true[None, :]) @ Li_true.T
        return const - 0.5 * np.sum(z**2, axis=-1)

    pilot = mu_true[None, :] + rng.normal(size=(512, d)) @ L_true.T
    exec_d = mu_true[None, :] + rng.normal(size=(512, d)) @ L_true.T
    res = mfg.estimate_independent_warp3_single(lp, pilot, exec_d, rng, n_prop_draws=512)
    assert res["bar_converged"]
    assert res["n_evals"] == 2048
    assert abs(res["log_z"] - true_log_z) < 0.05


def test_two_sample_warp3_rescues_shifted_edge_and_adaptive_planner() -> None:
    """Two-sample Warp-III rescues a 5.6-sigma shifted edge and integrates into adaptive planner."""
    d = 5
    mu_i = np.zeros(d)
    mu_j = np.full(d, 2.5)
    true_delta = 3.14159

    def log_Pi(xs: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum((xs - jnp.asarray(mu_i)) ** 2, axis=-1)

    def log_Pj(xs: jax.Array) -> jax.Array:
        return true_delta - 0.5 * jnp.sum((xs - jnp.asarray(mu_j)) ** 2, axis=-1)

    errs_w3 = []
    for seed in range(6):
        r = np.random.default_rng(500 + seed)
        pi_p = mu_i + r.normal(size=(256, d))
        pj_p = mu_j + r.normal(size=(256, d))
        pi_e = jnp.asarray(mu_i + r.normal(size=(512, d)))
        pj_e = jnp.asarray(mu_j + r.normal(size=(512, d)))
        wt_i = mfg.fit_whitening_transform(pi_p)
        wt_j = mfg.fit_whitening_transform(pj_p)
        est_w3 = mfg.estimate_edge_warp3_bridge(log_Pi, log_Pj, pi_e, pj_e, wt_i, wt_j)
        assert est_w3.bar_converged
        assert est_w3.tier_used == "tier_b_warp3"
        errs_w3.append(est_w3.delta - true_delta)
    assert float(np.sqrt(np.mean(np.square(errs_w3)))) < 0.05

    # Verify adaptive planner selects tier_b_warp3 on shifted models and executes cleanly
    models = [
        _make_simple_gaussian_model("S0", 0.0, dim=4),
        _make_simple_gaussian_model("S1", 2.0, dim=4),
        _make_simple_gaussian_model("S2", 4.0, dim=4),
    ]
    keys = jax.random.split(jax.random.PRNGKey(123), 8)
    pilot = [_sample_gaussian(keys[0], 0.0, 128, 4), _sample_gaussian(keys[1], 2.0, 128, 4), _sample_gaussian(keys[2], 4.0, 128, 4)]
    exec_d = [_sample_gaussian(keys[3], 0.0, 128, 4), _sample_gaussian(keys[4], 2.0, 128, 4), _sample_gaussian(keys[5], 4.0, 128, 4)]
    plan_adapt = mfg.plan_and_refine_fep_graph(models, pilot, keys[6], tier_b_mode="warp3_adaptive")
    assert any(ep.tier == "tier_b_warp3" for ep in plan_adapt.edge_plans)
    sol_adapt, ests_adapt = mfg.execute_frozen_fep_graph(models, exec_d, plan_adapt, keys[7])
    assert np.all(np.isfinite(np.asarray(sol_adapt.log_z_hat)))
    assert all(e.bar_converged for e in ests_adapt if e.tier_used in {"tier_b_bridge", "tier_b_warp3"})


def test_tier_a_bidirectional_safety_blocks_silent_mode_drop() -> None:
    """Bidirectional Tier A check blocks silent mode-drop routing on equal-dim UNI -> BI edges."""
    d = 4
    sep = 3.2
    sigma = 0.45
    mu_pos = jnp.array([sep, 0.0, 0.0, 0.0], dtype=jnp.float64)
    mu_neg = jnp.array([-sep, 0.0, 0.0, 0.0], dtype=jnp.float64)
    w_pos = 0.25

    def _lgauss(x: jax.Array, mu: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(((x - mu) / sigma) ** 2, axis=-1) - d * (
            0.5 * jnp.log(2.0 * jnp.pi) + jnp.log(sigma)
        )

    def lp_uni_batch(xs: jax.Array) -> jax.Array:
        return _lgauss(xs, mu_pos)

    def lp_bi_batch(xs: jax.Array) -> jax.Array:
        return jnp.logaddexp(
            jnp.log(w_pos) + _lgauss(xs, mu_pos),
            jnp.log(1.0 - w_pos) + _lgauss(xs, mu_neg),
        )

    names = tuple(f"x{k}" for k in range(d))
    m_uni = mfg.ModelSpec("UNI", names, lambda x: lp_uni_batch(x[None, :])[0], lp_uni_batch)
    m_bi = mfg.ModelSpec("BI", names, lambda x: lp_bi_batch(x[None, :])[0], lp_bi_batch)

    rng = np.random.default_rng(7)
    n = 256
    draws_uni = jnp.asarray(np.asarray(mu_pos) + sigma * rng.normal(size=(n, d)), dtype=jnp.float64)
    n_pos = int(round(w_pos * n))
    draws_bi = jnp.asarray(
        np.vstack([
            np.asarray(mu_pos) + sigma * rng.normal(size=(n_pos, d)),
            np.asarray(mu_neg) + sigma * rng.normal(size=(n - n_pos, d)),
        ]),
        dtype=jnp.float64,
    )

    # With bidirectional verification (default), UNI -> BI must NOT stay in tier_a_is
    plan_safe = mfg.plan_and_refine_fep_graph(
        [m_uni, m_bi], [draws_uni, draws_bi], jax.random.PRNGKey(0), verify_tier_a_bidirectional=True
    )
    assert plan_safe.edge_plans[0].tier != "tier_a_is"

    # Without bidirectional verification, naive forward-only Tier A IS is fooled by UNI -> BI
    plan_naive = mfg.plan_and_refine_fep_graph(
        [m_uni, m_bi], [draws_uni, draws_bi], jax.random.PRNGKey(0), verify_tier_a_bidirectional=False
    )
    assert plan_naive.edge_plans[0].tier == "tier_a_is"


@pytest.mark.parametrize("tier_c_mode", ["adaptive_rmh", "adaptive_hmc"])
def test_ess_adaptive_bidirectional_tier_c_bridges_chasm(tier_c_mode: str) -> None:
    """Frozen Phase-1 ESS-adaptive bidirectional Tier C SMC bridges a 20x scale-contraction chasm."""
    d = 3
    mu0 = jnp.zeros((d,), dtype=jnp.float64)
    sig0 = 1.0
    mu1 = jnp.array([6.0, -4.0, 5.0], dtype=jnp.float64)
    sig1 = 0.05  # 20x scale contraction + >100-sigma shift relative to sig1
    true_delta = 12.345

    c0 = -0.5 * d * np.log(2.0 * np.pi) - d * np.log(sig0)
    c1 = true_delta - 0.5 * d * np.log(2.0 * np.pi) - d * np.log(sig1)

    def lp0(x: jax.Array) -> jax.Array:
        return c0 - 0.5 * jnp.sum(((x - mu0) / sig0) ** 2, axis=-1)

    def lp1(x: jax.Array) -> jax.Array:
        return c1 - 0.5 * jnp.sum(((x - mu1) / sig1) ** 2, axis=-1)

    names = tuple(f"x{k}" for k in range(d))
    m0 = mfg.ModelSpec("M0_wide", names, lp0, lp0)
    m1 = mfg.ModelSpec("M1_narrow", names, lp1, lp1)

    rng = np.random.default_rng(77)
    n = 256
    p0 = jnp.asarray(np.asarray(mu0) + sig0 * rng.normal(size=(n, d)), dtype=jnp.float64)
    p1 = jnp.asarray(np.asarray(mu1) + sig1 * rng.normal(size=(n, d)), dtype=jnp.float64)
    e0 = jnp.asarray(np.asarray(mu0) + sig0 * rng.normal(size=(n, d)), dtype=jnp.float64)
    e1 = jnp.asarray(np.asarray(mu1) + sig1 * rng.normal(size=(n, d)), dtype=jnp.float64)

    plan = mfg.plan_and_refine_fep_graph(
        [m0, m1],
        [p0, p1],
        jax.random.PRNGKey(101),
        tier_b_mode="standard",
        tier_c_mode=tier_c_mode,
        tier_c_target_ess=0.80,
        tier_c_rejuv=8 if tier_c_mode == "adaptive_rmh" else 3,
        max_refine_rounds=0,
    )
    ep = plan.edge_plans[0]
    assert ep.tier == "tier_c_smc"
    assert ep.adaptive_ladder is not None
    assert ep.adaptive_ladder.betas[0] == 0.0
    assert ep.adaptive_ladder.betas[-1] == 1.0
    assert np.all(np.diff(ep.adaptive_ladder.betas) > 0.0)
    assert len(ep.adaptive_ladder.betas) > 5
    if tier_c_mode == "adaptive_hmc":
        assert ep.adaptive_ladder.step_sizes is not None
        assert ep.adaptive_ladder.step_sizes.shape[0] == len(ep.adaptive_ladder.betas) - 1

    sol, ests = mfg.execute_frozen_fep_graph(
        [m0, m1], [e0, e1], plan, jax.random.PRNGKey(202), use_bidirectional_tier_c=True
    )
    est = ests[0]
    expected_tier = (
        "tier_c_adaptive_hmc_bi" if tier_c_mode == "adaptive_hmc" else "tier_c_adaptive_smc_bi"
    )
    assert est.tier_used == expected_tier
    assert np.isfinite(est.bi_discrepancy_z)
    assert abs(est.delta - true_delta) < 1.0
    assert abs(est.delta - true_delta) / np.sqrt(est.var) < 3.5
    assert abs(float(sol.log_z_hat[1] - sol.log_z_hat[0]) - true_delta) < 1.0


def test_whitening_transform_preserves_small_eigenvalues() -> None:
    """Fallback-only whitening ridge does not inflate small (~1e-7) SPD covariance eigenvalues."""
    rng = np.random.default_rng(1234)
    scales = np.array([1.0, 0.5, 4e-4], dtype=np.float64)  # smallest variance = 1.6e-7
    draws = rng.normal(size=(512, 3)) * scales[None, :]
    wt = mfg.fit_whitening_transform(draws)
    cov_emp = np.cov(draws, rowvar=False)
    cov_wt = wt.L @ wt.L.T
    np.testing.assert_allclose(cov_wt, cov_emp, rtol=1e-12, atol=1e-15)


def test_adaptive_ladder_cap_signals_exhaustion_and_actual_ess() -> None:
    """When max_steps binds before beta=1, exhaustion is signaled and actual ESS is recorded."""
    def lp0(x: jax.Array) -> jax.Array:
        return -0.5 * jnp.sum(x**2)

    def lp1(x: jax.Array) -> jax.Array:
        return 3.0 - 0.5 * jnp.sum((x - 8.0) ** 2)

    pts = jnp.linspace(-2.0, 2.0, 128, dtype=jnp.float64)[:, None]
    ladder, _, _ = mfg.discover_phase1_adaptive_tier_c_ladder(
        lp0, lp1, pts, jax.random.PRNGKey(0), kernel="rmh", target_ess=0.85, n_rejuv=2, max_steps=1
    )
    assert ladder.reached_target is False
    assert ladder.betas[0] == 0.0
    assert ladder.betas[-1] == 1.0
    assert len(ladder.betas) == 3  # 0.0, beta_1, 1.0 (explicit final jump)
    assert ladder.chols.shape[0] == len(ladder.betas) - 1
    assert ladder.min_ess_frac < 0.20  # actual low ESS of forced final jump, not 0.85


def test_bidirectional_tier_c_init_pools_span_all_chains() -> None:
    """Bidirectional Tier C init pool splitting spans all execution chains without slicing only chain 0."""
    n_per_chain = 256
    chain0 = jnp.zeros((n_per_chain, 2), dtype=jnp.float64)
    chain1 = jnp.ones((n_per_chain, 2), dtype=jnp.float64)
    draws = jnp.concatenate([chain0, chain1], axis=0)

    pools = mfg._split_bidirectional_init_pools(draws, n_reps=4, n_avail=2 * n_per_chain)
    assert pools.shape == (4, 64, 2)
    # Replicates 0, 1 come strictly from chain 0; replicates 2, 3 come strictly from chain 1.
    np.testing.assert_allclose(np.asarray(pools[:2]), 0.0)
    np.testing.assert_allclose(np.asarray(pools[2:]), 1.0)
