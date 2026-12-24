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
    DynamicTrajectoryPlan,
    FrozenJITKMPlan,
    build_lanczos_positive_operator,
    eval_fast_path_and_guard,
    execute_dynamic_jit_km,
    execute_jit_km,
    fast_bf16_integrate,
    fast_bf16_integrate_with_g0,
    hamiltonian_fp64,
    krylov_magnus_fg_integrate,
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


def test_multiseg_exact_start_stationarity() -> None:
    """64-chain exact-start stationarity test for KM-ChEES-MultiSeg on stiff_quartic_funnel_12d.

    Exercises all three tiers (Tier 1 bf16, Tier 2 fp64 leapfrog, Tier 3 Krylov-Magnus),
    boundary bounces, and dynamic K_t in {1, ..., 6} under both Halton and uniform jittering.
    """
    shared_py = THIS_DIR.parents[2] / "shared" / "python"
    if str(shared_py) not in sys.path:
        sys.path.insert(0, str(shared_py))
    from bench_bridge import ensure_harlequin_on_path

    ensure_harlequin_on_path()
    from run_bench import make_bf16_log_prob, make_stiff_quartic_funnel_12d

    target = make_stiff_quartic_funnel_12d()
    lp_bf16 = make_bf16_log_prob(target)
    n_chains = 64
    n_steps = 40

    k_init, k1, k2 = jax.random.split(jax.random.PRNGKey(2026), 3)
    q0 = target.exact_sample(k_init, n_chains)
    ref = np.asarray(target.exact_sample(jax.random.PRNGKey(999), 20000), dtype=np.float64)
    ref_mean = np.mean(ref, axis=0)
    ref_std = np.std(ref, axis=0)

    base_plan = FrozenJITKMPlan(
        inv_sqrt_m=jnp.asarray(np.clip(ref_std, 0.05, 5.0), dtype=jnp.float64),
        h_fast=0.18,
        n_fast=4,
        h_stiff=0.11,
        n_stiff=4,
        krylov_m=6,
        tau_stiff=25.0,
        dh_max=0.9,
        anchor_c=0.5 * 0.11 * 4,
        anchor_r=3.0 * float(np.sqrt(target.dim)),
        anchor_sigma=1.0,
        ou_rho=0.0,
        use_mid_tier=True,
        h_mid=0.10,
        n_mid=3,
        tau_mid=150.0,
        dh_mid=0.9,
        use_curvature_proxy=True,
    )

    configs = [
        ("multiseg_halton", DynamicTrajectoryPlan(base_plan, k_max=6, k_min=1, u_min=0.25, jitter_mode="halton", ou_rho_outer=0.0), k1),
        ("multiseg_uniform", DynamicTrajectoryPlan(base_plan, k_max=6, k_min=1, u_min=0.25, jitter_mode="uniform", ou_rho_outer=0.25), k2),
    ]

    for name, dplan, key in configs:
        draws, st = execute_dynamic_jit_km(q0, target.log_prob, lp_bf16, dplan, key, n_steps=n_steps)
        final_q = np.asarray(draws[-1], dtype=np.float64)
        se_final = ref_std / np.sqrt(n_chains)
        max_z_final = float(np.max(np.abs(np.mean(final_q, axis=0) - ref_mean) / se_final))
        chain_means = np.mean(np.asarray(draws, dtype=np.float64), axis=0)
        se_all = np.std(chain_means, axis=0, ddof=1) / np.sqrt(n_chains)
        max_z_all = float(np.max(np.abs(np.mean(chain_means, axis=0) - ref_mean) / se_all))
        assert np.all(np.isfinite(final_q)), f"{name}: non-finite draws"
        assert max_z_final < 3.5, f"{name}: exact-start stationarity failed (max_z_final={max_z_final:.2f})"
        assert st["fast_path_frac"] > 0.10 and st["mid_path_frac"] > 0.10 and st["stiff_path_frac"] > 0.02, (
            f"{name}: expected all 3 tiers active, got {st}"
        )
        print(
            f"  [PASS] {name:18s} | max_z(final)={max_z_final:.2f} max_z(all)={max_z_all:.2f} "
            f"| tiers(F/M/S)={st['fast_path_frac']:.2f}/{st['mid_path_frac']:.2f}/{st['stiff_path_frac']:.2f} "
            f"| bounce={st['boundary_bounce_rate']:.3f} acc={st['accept_rate']:.3f}"
        )
    print("[PASS] test_multiseg_exact_start_stationarity")


def test_fused_fast_path_equivalence() -> None:
    """Verify fast_bf16_integrate_with_g0 matches fast_bf16_integrate identically."""
    def lp64(q):
        return -0.5 * jnp.sum(q**2) - 0.1 * jnp.sum(q**4)

    grad_u_bf16 = make_bf16_grad_u_oracle(lp64)
    q = jnp.array([0.4, -0.7, 0.2, 0.9, -0.3], dtype=jnp.float64)
    p = jnp.array([-0.5, 0.3, -0.8, 0.1, 0.6], dtype=jnp.float64)
    s = jnp.array([1.0, 0.8, 1.2, 0.9, 1.1], dtype=jnp.float64)

    q1, p1 = fast_bf16_integrate(q, p, grad_u_bf16, s, h_fast=0.2, n_fast=4)
    g0 = grad_u_bf16(q)
    q2, p2, g_end = fast_bf16_integrate_with_g0(q, p, g0, grad_u_bf16, s, h_fast=0.2, n_fast=4)
    assert float(jnp.max(jnp.abs(q1 - q2))) == 0.0
    assert float(jnp.max(jnp.abs(p1 - p2))) == 0.0
    assert float(jnp.max(jnp.abs(g_end - grad_u_bf16(q2)))) == 0.0
    print("[PASS] test_fused_fast_path_equivalence")


def test_hanra_v2_and_fg_km_exactness() -> None:
    """Verify Lanczos restart on degenerate eigenvalues, FG-KM reversibility, and HANRA-v2 stationarity."""
    # 1. Degenerate-eigenvalue Lanczos restart captures all 3 stiff modes
    dim = 16
    rng = np.random.default_rng(42)
    q_mat, _ = np.linalg.qr(rng.standard_normal((dim - 1, 3)))
    V_np = q_mat.T.copy()
    V64 = jnp.asarray(V_np, dtype=jnp.float64)
    k_degen = jnp.asarray([1e5, 1e5, 1e5], dtype=jnp.float64)

    def lp_degen(q):
        z, x = q[0], q[1:]
        taus = k_degen * jax.nn.sigmoid(4.0 * (z - 0.5))
        u = V64 @ x
        return -0.5 * z**2 - 0.5 * jnp.sum(x**2) - 0.5 * jnp.sum(taus * u**2) + 0.5 * jnp.sum(jnp.log1p(taus))

    grad_u_degen = jax.grad(lambda q: -lp_degen(q))
    s = jnp.ones((dim,), dtype=jnp.float64)
    anchor_d = jnp.zeros((dim,), dtype=jnp.float64).at[0].set(2.0).at[1:].set(0.01)
    _, omegas_restart, _ = build_lanczos_positive_operator(
        anchor_d, grad_u_degen, s, krylov_m=8, restart_on_breakdown=True
    )
    n_stiff_found = int(jnp.sum(omegas_restart > 100.0))
    assert n_stiff_found == 3, f"Expected 3 degenerate stiff modes captured, got {n_stiff_found}"

    # 2. 4th-order FG-KM flip round-trip reversibility
    W_m, omegas, g_hat = build_lanczos_positive_operator(
        anchor_d, grad_u_degen, s, krylov_m=8, restart_on_breakdown=True
    )
    q_t = anchor_d + jnp.asarray(rng.standard_normal(dim) * 1e-3, dtype=jnp.float64)
    p_t = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float64)
    q_f, p_f = krylov_magnus_fg_integrate(q_t, p_t, anchor_d, W_m, omegas, g_hat, grad_u_degen, s, 0.05, 2)
    q_rt, p_rt = krylov_magnus_fg_integrate(q_f, -p_f, anchor_d, W_m, omegas, g_hat, grad_u_degen, s, 0.05, 2)
    rt_err = max(float(jnp.max(jnp.abs(q_rt - q_t))), float(jnp.max(jnp.abs(-p_rt - p_t))))
    assert rt_err < 1e-11, f"FG-KM flip round-trip error too large: {rt_err:.3e}"

    # 3. Exact-start stationarity of 3-tier HANRA-v2 on d=16 multiplicative rotated funnel
    kappas = (1e4, 3e3, 1e3)
    k64 = jnp.asarray(kappas, dtype=jnp.float64)

    def lp_mult(q):
        z, x = q[0], q[1:]
        taus = k64 * jax.nn.sigmoid(4.0 * (z - 0.5))
        u = V64 @ x
        return -0.5 * z**2 - 0.5 * jnp.sum(x**2) - 0.5 * jnp.sum(taus * u**2) + 0.5 * jnp.sum(jnp.log1p(taus))

    k1, k2 = jax.random.split(jax.random.PRNGKey(2026))
    z0 = jax.random.normal(k1, (8,), dtype=jnp.float64)
    eps0 = jax.random.normal(k2, (8, dim - 1), dtype=jnp.float64)
    taus0 = k64[None, :] * jax.nn.sigmoid(4.0 * (z0[:, None] - 0.5))
    u_eps = eps0 @ V64.T
    x0 = (eps0 - u_eps @ V64) + (u_eps / jnp.sqrt(1.0 + taus0)) @ V64
    q0 = jnp.concatenate([z0[:, None], x0], axis=1)

    plan = FrozenJITKMPlan(
        inv_sqrt_m=s,
        h_fast=0.25,
        n_fast=4,
        h_stiff=0.05,
        n_stiff=2,
        krylov_m=8,
        tau_stiff=30.0,
        dh_max=0.9,
        anchor_c=0.05,
        anchor_r=3.0 * float(np.sqrt(dim)),
        anchor_sigma=0.25,
        ou_rho=0.5,
        use_mid_tier=True,
        h_mid=0.10,
        n_mid=3,
        tau_mid=250.0,
        dh_mid=0.9,
        use_curvature_proxy=True,
        anchor_mode="hessian_aligned",
        hanra_c_h=0.25,
        use_fg_km=False,
    )
    dplan = DynamicTrajectoryPlan(plan, k_max=3, k_min=3, u_min=1.0, jitter_mode="uniform", ou_rho_outer=0.5)
    draws, st = execute_dynamic_jit_km(q0, lp_mult, lp_mult, dplan, jax.random.PRNGKey(1), n_steps=400)
    draws_np = np.transpose(np.asarray(draws, dtype=np.float64), (1, 0, 2))
    z_arr = draws_np[:, :, 0]
    x_arr = draws_np[:, :, 1:]
    u_arr = np.einsum("rk,ctk->ctr", V_np, x_arr)
    taus_arr = np.asarray(kappas)[None, None, :] / (1.0 + np.exp(-4.0 * (z_arr[:, :, None] - 0.5)))
    whitened_u_sq = float(np.mean(np.sum((1.0 + taus_arr) * (u_arr**2), axis=-1)))
    assert abs(float(np.mean(z_arr))) < 0.45, f"HANRA-v2 z_mean drifted: {np.mean(z_arr)}"
    assert abs(whitened_u_sq - 3.0) < 0.45, f"HANRA-v2 whitened ||u||^2 drifted: {whitened_u_sq}"
    assert st["stiff_path_frac"] > 0.10, f"Expected Tier-3 active, got {st}"
    print(
        f"  [PASS] hanra_v2_stationarity | degen_modes={n_stiff_found} fg_rt={rt_err:.2e} "
        f"| z={np.mean(z_arr):+.3f}+/-{np.std(z_arr):.3f} E[(1+tau)||u||^2]={whitened_u_sq:.3f} "
        f"| T1/2/3={st['fast_path_frac']:.2f}/{st['mid_path_frac']:.2f}/{st['stiff_path_frac']:.2f}"
    )
    print("[PASS] test_hanra_v2_and_fg_km_exactness")


def test_rust_ieee754_hardening_backports() -> None:
    """Verify the three IEEE-754 hardening improvements backported from numenomics Rust."""
    from spatial_jit_km_hmc import (
        FrozenJITKMPlan,
        make_bf16_grad_u_oracle,
        position_curvature_proxy,
        round_f64_to_bf16_single_rounded,
        spatial_jit_km_prerefresh_step,
    )

    # 1. Direct bit-level f64 -> bf16 single-rounding avoids f32 double-rounding.
    # Witness: 1 + 2^-8 - 2^-25 is strictly below midpoint 1 + 2^-8, so true bf16 is 1.0,
    # whereas f64 -> f32 rounds up to 1 + 2^-8 and f32 -> bf16 rounds to even = 1 + 2^-7 (Wait:
    # 1.0 has LSB 0, 1 + 2^-7 has LSB 1; let's use 1 + 2^-7 + 2^-8 - 2^-25 where LSB is 1!).
    x_witness = 1.0 + 2.0 ** (-7) + 2.0 ** (-8) - 2.0 ** (-25)
    f32_double = float(jnp.asarray(np.float32(x_witness), dtype=jnp.bfloat16))
    single_rounded = round_f64_to_bf16_single_rounded(x_witness)
    expected_single = 1.0 + 2.0 ** (-7)
    assert single_rounded == expected_single, (
        f"Expected single-rounded {expected_single}, got {single_rounded}"
    )
    assert f32_double == 1.0 + 2.0 ** (-6), (
        f"Expected double-rounded f32->bf16 to overshoot to 1 + 2^-6, got {f32_double}"
    )

    # 2. Near-mode/saddle e_0 fallback in position_curvature_proxy when ||g_tilde||^2 <= 1e-24.
    def lp_stiff_quad(q):
        return -0.5 * (1000.0 * q[0] ** 2 + q[1] ** 2)

    grad_bf16 = make_bf16_grad_u_oracle(lp_stiff_quad)
    s = jnp.ones((2,), dtype=jnp.float64)
    sig_mode = float(position_curvature_proxy(jnp.zeros((2,), dtype=jnp.float64), grad_bf16, s))
    assert sig_mode > 900.0, f"Expected near-mode e_0 fallback curvature ~1000, got {sig_mode}"

    # 3. strict_tier1_reverse_check rejects the known bf16-boundary leak witness.
    def lp_std1d(q):
        return -0.5 * jnp.sum(q**2)

    grad_u_bf16_1d = make_bf16_grad_u_oracle(lp_std1d)
    grad_u_fp64_1d = jax.grad(lambda q: -lp_std1d(q))
    q_wit = jnp.array([1.0 + 2.0 ** (-8) + 2.0 ** (-24)], dtype=jnp.float64)
    p_wit = jnp.array([-80.0], dtype=jnp.float64)
    plan_strict = FrozenJITKMPlan(
        inv_sqrt_m=jnp.ones((1,), dtype=jnp.float64),
        h_fast=0.1,
        n_fast=1,
        h_stiff=0.05,
        n_stiff=1,
        krylov_m=1,
        tau_stiff=100.0,
        dh_max=0.06,
        anchor_c=0.025,
        anchor_r=3.0,
        anchor_sigma=1.0,
        ou_rho=0.0,
        use_mid_tier=True,
        h_mid=0.05,
        n_mid=2,
        tau_mid=200.0,
        dh_mid=0.5,
        strict_tier1_reverse_check=True,
        strict_tier2_reverse_check=True,
    )
    _, _, stats = spatial_jit_km_prerefresh_step(
        q_wit, p_wit, jax.random.PRNGKey(0), lp_std1d, grad_u_fp64_1d, grad_u_bf16_1d, plan_strict
    )
    assert float(stats["boundary_bounce"]) == 1.0 and float(stats["accepted"]) == 0.0, (
        f"Expected strict Tier-1 reverse check to bounce boundary witness, got {stats}"
    )
    print("[PASS] test_rust_ieee754_hardening_backports")


if __name__ == "__main__":
    test_stuck_chain_diagnostics()
    test_krylov_magnus_cutoff_and_reversibility()
    test_finite_precision_guard_boundary()
    test_multiseg_exact_start_stationarity()
    test_fused_fast_path_equivalence()
    test_hanra_v2_and_fg_km_exactness()
    test_rust_ieee754_hardening_backports()
    print("\nAll regression tests passed.")
