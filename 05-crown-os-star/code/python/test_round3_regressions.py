"""
Fast regression tests for all four Round 3 soundness counterexamples.
Run with:
    /path/to/python code/python/test_round3_regressions.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.extend import core as jcore
from jax.interpreters import mlir

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crown_os_star as cos


def test_1_exterior_rng_independence() -> None:
    """
    Counterexample 1: 11D standard-normal base, o(x) = 0 * sum(x), ceiling 0,
    one box, core [-9, 9]^10 x [9, 10], key 42.
    All 4,096 proposals are exterior; coordinates must be independent (zero duplicate columns).
    """
    dim = 11
    mu0 = jnp.zeros(dim, dtype=jnp.float64)
    sigma0 = jnp.ones(dim, dtype=jnp.float64)
    L0 = jnp.array([-9.0] * 10 + [9.0], dtype=jnp.float64)
    U0 = jnp.array([9.0] * 10 + [10.0], dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        return 0.0 * jnp.sum(x)

    part = cos.build_refined_crown_partition(
        o_fn, mu0, sigma0, m_global=0.0, max_boxes=1, L0_override=L0, U0_override=U0
    )
    draws, stats = cos.sample_exact_os_star(
        o_fn, part, jax.random.PRNGKey(42), n_proposals=4096
    )
    assert stats["soundness_violations"] == 0.0
    assert stats["lower_violations"] == 0.0
    assert stats["n_tail_draws"] == 4096.0
    assert draws.shape == (4096, dim)

    draws_np = np.asarray(draws, dtype=np.float64)
    # Verify no two distinct columns are identical or strongly correlated
    for i in range(dim):
        for j in range(i + 1, dim):
            assert not np.allclose(draws_np[:, i], draws_np[:, j], atol=1e-12), (
                f"Columns {i} and {j} are identical!"
            )
            corr = abs(float(np.corrcoef(draws_np[:, i], draws_np[:, j])[0, 1]))
            assert corr < 0.1, f"Spurious correlation {corr:.4f} between cols {i} and {j}"
    print("PASS test_1_exterior_rng_independence")


def test_2a_narrow_box_evidence_bounds() -> None:
    """
    Counterexample 2a: N(1, 1) base, h = 2^-54, s = h * 1e-8,
    o(x) = -0.5 * ((x/h - 1) / 1e-8)^2, ceiling 0, core [h - s, h + s], 1 box.
    Exact log Z = -56.35062849; both IBP and CROWN lower endpoints must be <= exact log Z.
    """
    h = 2.0 ** (-54)
    s = h * 1e-8
    exact_log_z = (
        math.log(s) - 0.5 * math.log(1.0 + s * s) - ((1.0 - h) ** 2) / (2.0 * (1.0 + s * s))
    )
    assert abs(exact_log_z - (-56.35062849)) < 1e-6

    mu0 = jnp.array([1.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)
    L0 = jnp.array([h - s], dtype=jnp.float64)
    U0 = jnp.array([h + s], dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        return -0.5 * (((x[0] / h) - 1.0) / 1e-8) ** 2

    for use_ibp in (True, False):
        part = cos.build_refined_crown_partition(
            o_fn, mu0, sigma0, m_global=0.0, max_boxes=1, L0_override=L0, U0_override=U0, use_ibp_only=use_ibp
        )
        enc = cos.compute_certified_evidence_bounds(o_fn, part)
        lo = enc["log_z_lower_certified"]
        hi = enc["log_z_upper_certified"]
        assert lo <= exact_log_z + 1e-9, (
            f"use_ibp={use_ibp}: lower bound {lo:.8f} > exact log Z {exact_log_z:.8f}"
        )
        assert hi >= exact_log_z - 1e-9, (
            f"use_ibp={use_ibp}: upper bound {hi:.8f} < exact log Z {exact_log_z:.8f}"
        )
    print(f"PASS test_2a_narrow_box_evidence_bounds (exact={exact_log_z:.8f})")


def test_2b_wide_box_sampling() -> None:
    """
    Counterexample 2b: standard-normal base, core [-1e20, 1e20], o(x) = -x^2 / 2.
    Target is N(0, 1/2); accepted draws must NOT collapse to zeros and must have variance ~ 0.5.
    """
    mu0 = jnp.array([0.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)
    L0 = jnp.array([-1e20], dtype=jnp.float64)
    U0 = jnp.array([1e20], dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        return -0.5 * (x[0] ** 2)

    part = cos.build_refined_crown_partition(
        o_fn, mu0, sigma0, m_global=0.0, max_boxes=1, L0_override=L0, U0_override=U0
    )
    draws, stats = cos.sample_exact_os_star(
        o_fn, part, jax.random.PRNGKey(42), n_proposals=4096
    )
    assert stats["soundness_violations"] == 0.0
    assert stats["lower_violations"] == 0.0
    draws_np = np.asarray(draws[:, 0], dtype=np.float64)
    assert draws_np.size > 2000
    assert not np.all(draws_np == 0.0), "Draws collapsed to identical zeros!"
    var_est = float(np.var(draws_np))
    assert 0.40 < var_est < 0.60, f"Unexpected sample variance {var_est:.4f} (expected ~0.5)"

    # Also test scalar JAX sampler on the same wide box
    scalar_draws = jax.vmap(
        lambda k: cos.sample_tilted_gaussian_box(
            k, L0, U0, jnp.array([0.0]), mu0, sigma0
        )
    )(jax.random.split(jax.random.PRNGKey(7), 2048))
    scalar_var = float(np.var(np.asarray(scalar_draws[:, 0])))
    assert 0.85 < scalar_var < 1.15, f"Scalar wide-box variance {scalar_var:.4f} (expected ~1.0)"
    print(f"PASS test_2b_wide_box_sampling (batch var={var_est:.4f}, scalar var={scalar_var:.4f})")


def test_2c_peak_intercept_cancellation() -> None:
    """
    Counterexample 2c: standalone mass routine on [1, 2], mu0=0, sigma0=1,
    slope a=-1e20, intercept c=1e20. Anchoring at 1 gives log mass -47.47064039.
    """
    lm = float(
        cos.tilted_gaussian_box_log_mass(
            jnp.array([1.0], dtype=jnp.float64),
            jnp.array([2.0], dtype=jnp.float64),
            jnp.array([-1e20], dtype=jnp.float64),
            jnp.asarray(1e20, dtype=jnp.float64),
            jnp.array([0.0], dtype=jnp.float64),
            jnp.array([1.0], dtype=jnp.float64),
        )
    )
    expected = -47.47064039
    assert abs(lm - expected) < 1e-6, f"Got {lm:.8f}, expected {expected:.8f}"
    print(f"PASS test_2c_peak_intercept_cancellation (lm={lm:.8f})")


def test_3a_captured_constant_crown() -> None:
    """
    Counterexample 3a: capture c = jnp.array(2.0), o(x) = -0.5*x[0]**2 + jnp.exp(c).
    Upper plane at 0 on [-1, 1] must be >= exp(2) = +7.38905610, and evidence bounds
    must bracket exact log Z = exp(2) - 0.5*log(2) = +7.04248251.
    """
    c = jnp.array(2.0, dtype=jnp.float64)

    def o_fn(x: jax.Array) -> jax.Array:
        return -0.5 * (x[0] ** 2) + jnp.exp(c)

    bounder = cos.make_crown_bounder(o_fn, 1)
    l_box = jnp.array([-1.0], dtype=jnp.float64)
    u_box = jnp.array([1.0], dtype=jnp.float64)
    a_u, c_u = bounder(l_box, u_box, 1.0)
    val_u_0 = float(c_u)
    target_0 = float(o_fn(jnp.array([0.0], dtype=jnp.float64)))
    assert val_u_0 >= target_0 - 1e-9, f"Upper plane at 0 is {val_u_0:.8f} < {target_0:.8f}"

    a_l, c_l = bounder(l_box, u_box, -1.0)
    # -o(x) <= a_l^T x + c_l => o(x) >= -a_l^T x - c_l
    val_l_0 = float(-c_l)
    assert val_l_0 <= target_0 + 1e-9, f"Lower plane at 0 is {val_l_0:.8f} > {target_0:.8f}"

    exact_log_z = math.exp(2.0) - 0.5 * math.log(2.0)
    mu0 = jnp.array([0.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)
    part = cos.build_refined_crown_partition(
        o_fn,
        mu0,
        sigma0,
        m_global=math.exp(2.0),
        max_boxes=1,
        L0_override=jnp.array([-6.0], dtype=jnp.float64),
        U0_override=jnp.array([6.0], dtype=jnp.float64),
    )
    enc = cos.compute_certified_evidence_bounds(o_fn, part)
    lo = enc["log_z_lower_certified"]
    hi = enc["log_z_upper_certified"]
    assert lo <= exact_log_z <= hi, (
        f"Enclosure [{lo:.6f}, {hi:.6f}] does not bracket exact {exact_log_z:.6f}"
    )
    print(f"PASS test_3a_captured_constant_crown ([{lo:.6f}, {hi:.6f}] brackets {exact_log_z:.6f})")


def test_3b_spoofed_logaddexp_rejected() -> None:
    """
    Counterexample 3b: custom_jvp with the exact 10-equation wiring of logaddexp
    but using a distinct custom Primitive named 'abs' that returns zero.
    Both IBP and CROWN must reject it with NotImplementedError.
    """
    fake_abs_p = jcore.Primitive("abs")
    fake_abs_p.def_impl(lambda x: jnp.zeros_like(x))
    fake_abs_p.def_abstract_eval(lambda x: x)
    mlir.register_lowering(fake_abs_p, mlir.lower_fun(lambda x: jnp.zeros_like(x), multiple_results=False))

    @jax.custom_jvp
    def fake_logaddexp(a: jax.Array, b: jax.Array) -> jax.Array:
        m = lax.max(a, b)
        d = lax.sub(a, b)
        is_nan = lax.ne(d, d)
        s = lax.add(a, b)
        ad = fake_abs_p.bind(d)
        nd = lax.neg(ad)
        ex = lax.exp(nd)
        lp = lax.log1p(ex)
        res = lax.add(m, lp)
        return lax.select_n(is_nan, res, s)

    @fake_logaddexp.defjvp
    def _jvp(primals, tangents):
        return fake_logaddexp(*primals), jnp.zeros_like(primals[0])

    def o_fake(x: jax.Array) -> jax.Array:
        return fake_logaddexp(jnp.asarray(0.0, dtype=jnp.float64), x[0])

    for name, fn in [("CROWN", cos.make_crown_bounder), ("IBP", cos.make_ibp_bounder)]:
        raised = False
        try:
            fn(o_fake, 1)
        except NotImplementedError:
            raised = True
        assert raised, f"{name} failed to reject spoofed 'abs' primitive inside custom_jvp!"

    # Also verify genuine jnp.logaddexp still works in both IBP and CROWN
    def o_real(x: jax.Array) -> jax.Array:
        return jnp.logaddexp(jnp.asarray(0.0, dtype=jnp.float64), x[0])

    for name, fn in [("CROWN", cos.make_crown_bounder), ("IBP", cos.make_ibp_bounder)]:
        b = fn(o_real, 1)
        a_u, c_u = b(jnp.array([-11.0]), jnp.array([-9.0]), 1.0)
        val_at_m10 = float(a_u[0] * (-10.0) + c_u)
        true_at_m10 = float(o_real(jnp.array([-10.0])))
        assert val_at_m10 >= true_at_m10 - 1e-12, f"{name} genuine logaddexp failed!"
    print("PASS test_3b_spoofed_logaddexp_rejected")


def test_4_mismatched_target_rejected() -> None:
    """
    Counterexample 4: build a radius-6 box for o0(x) = -10 - x^2/2, then pass
    o1(x) = -x^2/2 to evidence, sampling, and alpha-opt entry points.
    All must raise ValueError instead of reusing o0's upper bounds.
    """
    mu0 = jnp.array([0.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)

    def o0(x: jax.Array) -> jax.Array:
        return -10.0 - 0.5 * (x[0] ** 2)

    def o1(x: jax.Array) -> jax.Array:
        return -0.5 * (x[0] ** 2)

    part = cos.build_refined_crown_partition(
        o0,
        mu0,
        sigma0,
        m_global=0.0,
        max_boxes=1,
        L0_override=jnp.array([-6.0], dtype=jnp.float64),
        U0_override=jnp.array([6.0], dtype=jnp.float64),
    )

    for label, call in [
        ("evidence", lambda: cos.compute_certified_evidence_bounds(o1, part)),
        ("sampling", lambda: cos.sample_exact_os_star(o1, part, jax.random.PRNGKey(0), n_proposals=64)),
        ("alpha_opt", lambda: cos.optimize_alpha_crown_partition(part, o1)),
    ]:
        raised = False
        try:
            call()
        except ValueError:
            raised = True
        assert raised, f"{label} failed to reject mismatched target o1!"

    # Same target o0 must still succeed
    enc0 = cos.compute_certified_evidence_bounds(o0, part)
    exact0 = -10.0 - 0.5 * math.log(2.0)
    assert enc0["log_z_lower_certified"] <= exact0 <= enc0["log_z_upper_certified"]
    print("PASS test_4_mismatched_target_rejected")


def test_2d_large_m_tilted_box_mass() -> None:
    """
    Round 4 Counterexample 1: standard-normal base, M = 2**34, box [M, M+1],
    slope M, intercept -M^2/2 => exact log mass = log(Phi(1) - 0.5) = -1.074862327.
    Both eager and JIT must match within 1e-9.
    """
    M = float(2**34)
    l = jnp.array([M], dtype=jnp.float64)
    u = jnp.array([M + 1.0], dtype=jnp.float64)
    a = jnp.array([M], dtype=jnp.float64)
    c = jnp.asarray(-0.5 * (M**2), dtype=jnp.float64)
    mu0 = jnp.array([0.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)

    exact = math.log(0.5 * math.erf(1.0 / math.sqrt(2.0)))  # log(Phi(1) - 0.5)
    eager = float(cos.tilted_gaussian_box_log_mass(l, u, a, c, mu0, sigma0))
    jitted = float(jax.jit(cos.tilted_gaussian_box_log_mass)(l, u, a, c, mu0, sigma0))
    assert abs(eager - exact) < 1e-9, f"Eager log mass {eager:.12f} != exact {exact:.12f}"
    assert abs(jitted - exact) < 1e-9, f"JIT log mass {jitted:.12f} != exact {exact:.12f}"
    print(f"PASS test_2d_large_m_tilted_box_mass (eager={eager:.9f}, jit={jitted:.9f}, exact={exact:.9f})")


def test_3c_direct_captured_constant_output() -> None:
    """
    Round 4 Counterexample 2: target returns a captured constant c = jnp.array(2.0)
    directly (0 jaxpr equations). Evidence enclosure must bracket exact log Z = 2.0.
    """
    c_val = jnp.asarray(2.0, dtype=jnp.float64)

    def o_const(x: jax.Array) -> jax.Array:
        return c_val

    mu0 = jnp.array([0.0], dtype=jnp.float64)
    sigma0 = jnp.array([1.0], dtype=jnp.float64)
    part = cos.build_refined_crown_partition(
        o_const,
        mu0,
        sigma0,
        m_global=2.0,
        max_boxes=1,
        L0_override=jnp.array([-0.5], dtype=jnp.float64),
        U0_override=jnp.array([0.5], dtype=jnp.float64),
    )
    enc = cos.compute_certified_evidence_bounds(o_const, part)
    lo = enc["log_z_lower_certified"]
    hi = enc["log_z_upper_certified"]
    assert lo <= 2.0 <= hi, f"Enclosure [{lo:.6f}, {hi:.6f}] does not bracket exact 2.0"
    expected_core_lo = 2.0 + math.log(math.erf(0.5 / math.sqrt(2.0)))
    assert abs(lo - expected_core_lo) < 1e-6 and abs(hi - 2.0) < 1e-6, (
        f"Enclosure [{lo:.6f}, {hi:.6f}] does not match expected [{expected_core_lo:.6f}, 2.000000]"
    )
    print(f"PASS test_3c_direct_captured_constant_output ([{lo:.9f}, {hi:.9f}] brackets 2.0)")


if __name__ == "__main__":
    test_1_exterior_rng_independence()
    test_2a_narrow_box_evidence_bounds()
    test_2b_wide_box_sampling()
    test_2c_peak_intercept_cancellation()
    test_2d_large_m_tilted_box_mass()
    test_3a_captured_constant_crown()
    test_3b_spoofed_logaddexp_rejected()
    test_3c_direct_captured_constant_output()
    test_4_mismatched_target_rejected()
    print("ALL 9 ROUND-3/4 REGRESSION TESTS PASSED!")
