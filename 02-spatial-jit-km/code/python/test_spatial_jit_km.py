"""Regression tests for Spatial-JIT Krylov-Magnus HMC and diagnostics.

Covers:
  1. Validated split-chain ESS / R-hat on stuck chains, frozen-at-distinct-values
     chains, non-finite coordinates, and iid Gaussian draws.
  2. One-step Shifted Krylov-Magnus accuracy vs. dense augmented matrix exponential
     across early breakdown, indefinite Hessians, zero-gradient anchors, frequency
     cutoff boundary (0.99e-6, 1.00e-6, 1.01e-6), eigenvalue cap (1e10 -> 1e8),
     active basis orthogonality, and momentum-flip round-trip reversibility.
  3. Finite-precision reverse-admission boundary case and typical-draw disagreement
     rate measurement for the quantized-force guard.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from diagnostics import compute_chain_diagnostics  # noqa: E402
from spatial_jit_km_hmc import (  # noqa: E402
    FrozenJITKMPlan,
    build_lanczos_positive_operator,
    eval_fast_path_and_guard,
    hamiltonian_fp64,
    krylov_magnus_integrate,
    make_bf16_grad_u_oracle,
)


def _dense_aug_step(
    q: np.ndarray,
    p: np.ndarray,
    anchor: np.ndarray,
    W_m: np.ndarray,
    omegas: np.ndarray,
    g_hat: np.ndarray,
    grad_u_fn,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference one-step Strang split using dense augmented matrix exponential (s=1)."""
    d = len(q)
    pos = omegas > 1e-3
    w2 = np.where(pos, omegas**2, 0.0)
    A_pos = W_m.T @ (w2[:, None] * W_m)
    g_par = W_m.T @ g_hat

    def res_force(qt):
        q_cur = anchor + qt
        g = np.asarray(grad_u_fn(jnp.asarray(q_cur, dtype=jnp.float64)), dtype=np.float64)
        return -g + A_pos @ qt + g_par

    # Augmented linear ODE for [qt, pt, 1]:
    # d(qt)/dt = pt
    # d(pt)/dt = -A_pos qt - g_par
    # d(1)/dt  = 0
    M = np.zeros((2 * d + 1, 2 * d + 1), dtype=np.float64)
    M[:d, d : 2 * d] = np.eye(d)
    M[d : 2 * d, :d] = -A_pos
    M[d : 2 * d, 2 * d] = -g_par
    E = expm(h * M)

    qt = q - anchor
    pt = p.copy()
    pt = pt + 0.5 * h * res_force(qt)
    vec = np.concatenate([qt, pt, [1.0]])
    vec_new = E @ vec
    qt = vec_new[:d]
    pt = vec_new[d : 2 * d]
    pt = pt + 0.5 * h * res_force(qt)
    return anchor + qt, pt


def test_stuck_chain_diagnostics() -> None:
    # 1. Four chains frozen at four distinct values -> ESS must be 0, Rhat = inf
    distinct_frozen = np.zeros((4, 400, 3), dtype=np.float64)
    for c in range(4):
        distinct_frozen[c, :, 0] = float(c)
        distinct_frozen[c, :, 1:] = np.random.default_rng(c).standard_normal((400, 2))
    diag1 = compute_chain_diagnostics(distinct_frozen)
    assert diag1["min_ess"] == 0.0, f"Expected 0.0 ESS for frozen chains, got {diag1}"
    assert np.isinf(diag1["max_rhat"]), f"Expected inf Rhat, got {diag1}"
    assert diag1["n_stuck_chains"] == 4
    assert diag1["has_failure"] is True

    # 2. Four chains all frozen at identical constant 0.0 -> ESS must be 0
    all_zero = np.zeros((4, 400, 2), dtype=np.float64)
    diag2 = compute_chain_diagnostics(all_zero)
    assert diag2["min_ess"] == 0.0
    assert np.isinf(diag2["max_rhat"])
    assert diag2["has_failure"] is True

    # 3. Non-finite draw -> ESS must be 0, invalid coord flagged
    bad = np.random.default_rng(7).standard_normal((4, 200, 3))
    bad[2, 50, 1] = np.nan
    diag3 = compute_chain_diagnostics(bad)
    assert diag3["min_ess"] == 0.0
    assert diag3["n_invalid_coords"] >= 1
    assert diag3["has_failure"] is True

    # 4. Single frozen chain among 4 chains (3 healthy, 1 constant on 1 coordinate)
    one_frozen = np.random.default_rng(123).standard_normal((4, 480, 5))
    one_frozen[1, :, 2] = 0.42
    diag_one = compute_chain_diagnostics(one_frozen)
    assert diag_one["n_stuck_chains"] == 1, f"Expected 1 stuck chain, got {diag_one}"
    assert diag_one["min_ess"] == 0.0, f"Expected 0.0 min_ess with 1 frozen chain, got {diag_one}"
    assert diag_one["min_tail_ess"] == 0.0, f"Expected 0.0 min_tail_ess with 1 frozen chain, got {diag_one}"
    assert np.isinf(diag_one["max_rhat"]), f"Expected inf max_rhat with 1 frozen chain, got {diag_one}"
    assert diag_one["n_invalid_coords"] >= 1, f"Expected >=1 invalid coord, got {diag_one}"
    assert diag_one["has_failure"] is True, f"Expected has_failure=True with 1 frozen chain, got {diag_one}"

    # 5. Healthy iid Gaussian chains -> high ESS, Rhat near 1.0
    good = np.random.default_rng(42).standard_normal((4, 400, 5))
    diag4 = compute_chain_diagnostics(good)
    assert diag4["min_ess"] > 1000.0, f"Expected >1000 ESS for iid draws, got {diag4}"
    assert diag4["max_rhat"] < 1.03, f"Expected Rhat < 1.03, got {diag4}"
    assert diag4["n_stuck_chains"] == 0
    assert diag4["has_failure"] is False

    # 6. Scale invariance: multiplying healthy iid draws by 1e-16 preserves ESS and Rhat
    tiny_good = good * 1e-16
    diag5 = compute_chain_diagnostics(tiny_good)
    assert np.isclose(diag5["min_ess"], diag4["min_ess"], rtol=1e-12), (
        f"Expected scale-invariant ESS, got {diag5['min_ess']} vs {diag4['min_ess']}"
    )
    assert np.isclose(diag5["max_rhat"], diag4["max_rhat"], rtol=1e-12)
    assert diag5["n_stuck_chains"] == 0
    assert diag5["has_failure"] is False
    print("[PASS] test_stuck_chain_diagnostics")


def test_krylov_magnus_cutoff_and_reversibility() -> None:
    h = 0.24
    cases = [
        (
            "identity_early_breakdown",
            np.array([1.0, 1.0, 1.0, 1.0]),
            np.array([0.4, -0.7, 0.2, 0.9]),
            np.array([0.1, 0.2, -0.3, 0.4]),
            np.array([0.5, -0.4, 0.3, -0.2]),
            4,
        ),
        (
            "indefinite_diag",
            np.array([-2.0, 2.0, 3.0]),
            np.array([0.5, -0.3, 0.8]),
            np.array([0.2, -0.1, 0.4]),
            np.array([-0.6, 0.7, -0.2]),
            3,
        ),
        (
            "zero_grad_anchor",
            np.array([2.0, 3.0, 5.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.3, -0.4, 0.2]),
            np.array([0.5, 0.1, -0.7]),
            3,
        ),
        (
            "cutoff_boundary_exact_eq",
            np.array([0.99e-6, 1.00e-6, 1.01e-6]),
            np.array([0.3, 0.4, 0.5]),
            np.array([0.1, -0.2, 0.3]),
            np.array([-0.4, 0.5, -0.1]),
            3,
        ),
        (
            "large_freq_cap",
            np.array([1e10, 1e6, 1.0]),
            np.array([0.01, -0.02, 0.5]),
            np.array([0.0, 0.0, 0.2]),
            np.array([0.1, -0.2, 0.3]),
            3,
        ),
    ]

    for name, diag_vals, anchor_np, q_np, p_np, m_rank in cases:
        d_vec = jnp.asarray(diag_vals, dtype=jnp.float64)
        s = jnp.ones_like(d_vec)

        def log_prob(x, dv=d_vec):
            return -0.5 * jnp.sum(dv * (x**2))

        grad_u = jax.grad(lambda x: -log_prob(x))
        anchor = jnp.asarray(anchor_np, dtype=jnp.float64)
        q = jnp.asarray(q_np, dtype=jnp.float64)
        p = jnp.asarray(p_np, dtype=jnp.float64)

        W_m, omegas, g_hat = build_lanczos_positive_operator(anchor, grad_u, s, m_rank)

        # Verify eigenvalue cap
        assert float(jnp.max(omegas)) <= 1e4 + 1e-9, f"{name}: omega cap exceeded"

        # Verify active rows are orthonormal
        active_idx = np.where(np.asarray(omegas) > 1e-3)[0]
        if len(active_idx) > 0:
            W_act = np.asarray(W_m)[active_idx]
            gram = W_act @ W_act.T
            orth_err = float(np.max(np.abs(gram - np.eye(len(active_idx)))))
            assert orth_err < 1e-12, f"{name}: active orthogonality error {orth_err}"

        # Compare one KM step against dense augmented matrix exponential
        # (use smaller h for 1e8-capped mode so scipy.linalg.expm avoids Pade squaring loss)
        h_case = 1e-4 if name == "large_freq_cap" else h
        q1, p1 = krylov_magnus_integrate(q, p, anchor, W_m, omegas, g_hat, grad_u, s, h_case, 1)
        q_ref, p_ref = _dense_aug_step(
            q_np, p_np, anchor_np, np.asarray(W_m), np.asarray(omegas), np.asarray(g_hat), grad_u, h_case
        )
        max_err = max(
            float(np.max(np.abs(np.asarray(q1) - q_ref))),
            float(np.max(np.abs(np.asarray(p1) - p_ref))),
        )
        tol = 1e-9 if name == "large_freq_cap" else 1e-13
        assert max_err < tol, f"{name}: dense expm mismatch {max_err:.3e} >= {tol}"

        # Flip round-trip check
        q_rt, p_rt = krylov_magnus_integrate(q1, -p1, anchor, W_m, omegas, g_hat, grad_u, s, h_case, 1)
        rt_err = max(
            float(np.max(np.abs(np.asarray(q_rt) - q_np))),
            float(np.max(np.abs(np.asarray(-p_rt) - p_np))),
        )
        assert rt_err < tol, f"{name}: flip round-trip error {rt_err:.3e} >= {tol}"
        print(f"  [PASS] {name:26s} | expm_err={max_err:.2e} | rt_err={rt_err:.2e}")
    print("[PASS] test_krylov_magnus_cutoff_and_reversibility")


def test_finite_precision_guard_boundary() -> None:
    """Reproduce targeted fp64/bf16 boundary disagreement and measure typical rate."""

    def lp_fp64(q):
        return -0.5 * jnp.sum(q**2)

    def lp_bf16(q16):
        return lp_fp64(jnp.astype(q16, jnp.float64))

    grad_u_bf16 = make_bf16_grad_u_oracle(lp_bf16)
    s = jnp.ones((1,), dtype=jnp.float64)
    plan = FrozenJITKMPlan(
        inv_sqrt_m=s,
        h_fast=0.1,
        n_fast=1,
        h_stiff=0.1,
        n_stiff=1,
        krylov_m=1,
        tau_stiff=100.0,
        dh_max=0.06,
        anchor_c=0.05,
        anchor_r=3.0,
        anchor_sigma=1.0,
        ou_rho=0.0,
        use_mid_tier=False,
        use_curvature_proxy=True,
    )

    # Targeted boundary case where fp64 drift crosses a bf16 rounding boundary
    q0 = jnp.array([1.0 + 2.0**-8 + 2.0**-24], dtype=jnp.float64)
    p0 = jnp.array([-80.0], dtype=jnp.float64)
    h0 = hamiltonian_fp64(q0, p0, lp_fp64, s)
    qf, pf, hf, adm_fwd, _ = eval_fast_path_and_guard(q0, p0, h0, lp_fp64, grad_u_bf16, plan)
    qb, pb, hb, adm_rev, _ = eval_fast_path_and_guard(qf, -pf, hf, lp_fp64, grad_u_bf16, plan)
    dh_fwd = float(hf - h0)
    dh_rev = float(hb - hf)
    rt_q = float(jnp.max(jnp.abs(qb - q0)))
    rt_p = float(jnp.max(jnp.abs(-pb - p0)))
    assert bool(adm_fwd) is True and bool(adm_rev) is False, (
        f"Expected targeted boundary disagreement, got fwd={adm_fwd}, rev={adm_rev}"
    )
    print(
        f"  [BOUNDARY] dH_fwd={dh_fwd:+.6f} (adm={bool(adm_fwd)}), "
        f"dH_rev={dh_rev:+.6f} (adm={bool(adm_rev)}), "
        f"rt_q={rt_q:.2e}, rt_p={rt_p:.2e}"
    )

    # Measure typical reverse-admission disagreement rate on 2,000 standard-normal draws
    rng = np.random.default_rng(2026)
    qs = jnp.asarray(rng.standard_normal((2000, 1)), dtype=jnp.float64)
    ps = jnp.asarray(rng.standard_normal((2000, 1)), dtype=jnp.float64)

    @jax.jit
    def _check_batch(q_b, p_b):
        def _one(qi, pi):
            hi = hamiltonian_fp64(qi, pi, lp_fp64, s)
            qf1, pf1, hf1, af, _ = eval_fast_path_and_guard(qi, pi, hi, lp_fp64, grad_u_bf16, plan)
            _, _, _, ar, _ = eval_fast_path_and_guard(qf1, -pf1, hf1, lp_fp64, grad_u_bf16, plan)
            return af, ar

        return jax.vmap(_one)(q_b, p_b)

    af_b, ar_b = _check_batch(qs, ps)
    disagree = int(jnp.sum(af_b != ar_b))
    print(f"  [TYPICAL] 2000 standard-normal draws: forward/reverse guard disagreements = {disagree}/2000")
    print("[PASS] test_finite_precision_guard_boundary")


if __name__ == "__main__":
    test_stuck_chain_diagnostics()
    test_krylov_magnus_cutoff_and_reversibility()
    test_finite_precision_guard_boundary()
    print("\nAll regression tests passed.")
