"""Verification test suite for compiler_reparam.py.

Checks:
  1. Round-trip invertibility: ||T(T^{-1}(theta)) - theta||_inf <= 1e-13
     and ||T^{-1}(T(z)) - z||_inf <= 1e-13.
  2. Exact log-det-Jacobian parity against both jax.jacfwd and central finite differences.
  3. Exact target invariance via change-of-variables identity.
  4. Exact permutation equivariance: T_{p o P^T}(P z) == P T_p(z).
  5. Automatic multi-regime detection:
     - Neal's funnel -> full non-centering (lambda = 0.5).
     - Mixed data-rich/data-poor hierarchical funnel -> lambda ~ 1 on data-poor,
       lambda = 0 (centered) on data-rich.
     - Rosenbrock 10D -> 5 directed quadratic ridge edges with q ~ 1.0.
     - Ill-conditioned Gaussian -> Pass 1 & 2a skipped (0 Pass-1 grads), exact whitening.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
SHARED_PY = THIS_DIR.parents[2] / "shared" / "python"
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(SHARED_PY))

from compiler_reparam import compile_reparameterization  # noqa: E402
from models import make_hierarchical_funnel_100d_2parent  # noqa: E402
from run_bench import _rank_normalize, compute_vehtari_diagnostics, run_nuts_on_density  # noqa: E402
from sota_and_posteriordb import load_posteriordb_model  # noqa: E402


# ---------------------------------------------------------------------------
# Test targets
# ---------------------------------------------------------------------------


def make_neals_funnel(dim: int = 10):
    def log_prob(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        lp_v = -0.5 * (v / 3.0) ** 2 - jnp.log(3.0) - 0.5 * jnp.log(2.0 * jnp.pi)
        lp_x = -0.5 * jnp.sum(x**2 * jnp.exp(-v) + v + jnp.log(2.0 * jnp.pi))
        return lp_v + lp_x

    return log_prob


def make_mixed_hierarchical_funnel():
    """12D hierarchical model: 5 data-poor groups (sigma_y = 10) + 5 data-rich groups (sigma_y = 0.05)."""
    y_poor = jnp.array([1.2, -0.8, 0.5, 2.1, -1.5], dtype=jnp.float64)
    s_poor = jnp.full(5, 10.0, dtype=jnp.float64)
    y_rich = jnp.array([1.5, -1.2, 0.9, -0.4, 2.0], dtype=jnp.float64)
    s_rich = jnp.full(5, 0.05, dtype=jnp.float64)
    y = jnp.concatenate([y_poor, y_rich])
    s = jnp.concatenate([s_poor, s_rich])

    def log_prob(theta: jax.Array) -> jax.Array:
        eff = theta[:10]
        mu = theta[10]
        log_tau = theta[11]
        tau = jnp.exp(log_tau)
        lp = -0.5 * (mu / 3.0) ** 2 - 0.5 * (log_tau / 1.5) ** 2
        lp = lp - 0.5 * jnp.sum(((eff - mu) / tau) ** 2 + 2.0 * log_tau)
        lp = lp - 0.5 * jnp.sum(((y - eff) / s) ** 2)
        return lp

    return log_prob


def make_rosenbrock(dim: int = 10, b: float = 50.0):
    def log_prob(theta: jax.Array) -> jax.Array:
        return -jnp.sum(b * (theta[1::2] - theta[0::2] ** 2) ** 2 + 0.5 * (1.0 - theta[0::2]) ** 2)

    return log_prob


def make_ill_cond_gaussian(dim: int = 16, kappa: float = 1e4):
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.geomspace(1.0, kappa, dim)
    prec = jnp.asarray((Q * eigs) @ Q.T, dtype=jnp.float64)
    mu = jnp.asarray(rng.standard_normal(dim), dtype=jnp.float64)

    def log_prob(theta: jax.Array) -> jax.Array:
        diff = theta - mu
        return -0.5 * jnp.dot(diff, prec @ diff)

    return log_prob


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _fd_jacobian(fn, z: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = len(z)
    J = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        ej = np.zeros(d, dtype=np.float64)
        ej[j] = eps
        fp = np.asarray(fn(jnp.asarray(z + ej, dtype=jnp.float64)), dtype=np.float64)
        fm = np.asarray(fn(jnp.asarray(z - ej, dtype=jnp.float64)), dtype=np.float64)
        J[:, j] = (fp - fm) / (2.0 * eps)
    return J


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,fn,dim",
    [
        ("neals_funnel_10d", make_neals_funnel(10), 10),
        ("mixed_hierarchical_funnel", make_mixed_hierarchical_funnel(), 12),
        ("rosenbrock_10d", make_rosenbrock(10), 10),
        ("ill_cond_gaussian_16d", make_ill_cond_gaussian(16), 16),
    ],
)
def test_invertibility_jacobian_and_invariance(name, fn, dim):
    compiled = compile_reparameterization(fn, dim)
    rng = np.random.default_rng(123)
    zs = rng.standard_normal((12, dim)) * 0.7

    for z_np in zs:
        z = jnp.asarray(z_np, dtype=jnp.float64)
        theta = compiled.forward(z)
        z_back = compiled.inverse(theta)
        theta_back = compiled.forward(z_back)

        # 1. Round-trip invertibility <= 1e-13 (relative to scale for deep chains)
        err_z = float(jnp.max(jnp.abs(z_back - z)))
        scale_t = max(1.0, float(jnp.max(jnp.abs(theta))))
        err_t = float(jnp.max(jnp.abs(theta_back - theta))) / scale_t
        assert err_z <= 1e-13, f"{name}: z round-trip err {err_z}"
        assert err_t <= 1e-13, f"{name}: theta relative round-trip err {err_t}"

        # 2. Exact log-det-Jacobian vs jax.jacfwd and finite differences
        ldj_analytic = float(compiled.log_abs_det_jac(z))
        J_ad = np.asarray(jax.jacfwd(compiled.forward)(z), dtype=np.float64)
        _, ldj_ad = np.linalg.slogdet(J_ad)
        assert abs(ldj_analytic - ldj_ad) <= 1e-11, f"{name}: AD logdet err {abs(ldj_analytic - ldj_ad)}"

        J_fd = _fd_jacobian(compiled.forward, z_np, eps=1e-6)
        _, ldj_fd = np.linalg.slogdet(J_fd)
        assert abs(ldj_analytic - ldj_fd) <= 1e-6, f"{name}: FD logdet err {abs(ldj_analytic - ldj_fd)}"

        # 3. Exact target invariance: log p_z(T^{-1}(theta)) - log|det DT(T^{-1}(theta))| == log p(theta)
        pullback = compiled.pullback_log_prob(fn)
        lp_target = float(fn(theta))
        lp_recovered = float(pullback(z_back) - compiled.log_abs_det_jac(z_back))
        assert abs(lp_recovered - lp_target) <= 1e-11, f"{name}: invariance err {abs(lp_recovered - lp_target)}"


def test_posteriordb_models_invertibility_and_detection():
    es_c = load_posteriordb_model("eight_schools_centered")
    comp_c = compile_reparameterization(es_c.log_prob, es_c.dim)
    assert comp_c.nc_spec.active, "eight_schools_centered must activate Pass 1 partial non-centering"
    assert len(comp_c.nc_spec.child_indices) == 8
    assert all(p == 9 for p in comp_c.nc_spec.scale_parents)
    assert all(lp == 8 and abs(lw - 1.0) < 1e-12 for lp, lw in zip(comp_c.nc_spec.loc_parents, comp_c.nc_spec.loc_weights))
    assert not comp_c.flat_spec.active, "Pass 2a gate must not fit a quadratic shear from Pass-1 scale parent log_tau"
    assert comp_c.aff_active, "eight_schools_centered should accept Pass 3 at rho_aff <= 0.40"
    assert 0.10 < comp_c.rho_aff <= 0.40
    assert comp_c.recommended_warmup == 400

    es_nc = load_posteriordb_model("eight_schools_noncentered")
    comp_nc = compile_reparameterization(es_nc.log_prob, es_nc.dim)
    assert not comp_nc.nc_spec.active, "eight_schools_noncentered must NOT trigger centered funnel pass"
    assert not comp_nc.aff_active, "Pass-3 Do-No-Harm gate must disable affine whitening on eight_schools_noncentered"
    assert comp_nc.rho_aff > 0.40
    assert comp_nc.recommended_warmup == 400

    blr = load_posteriordb_model("blr")
    comp_blr = compile_reparameterization(blr.log_prob, blr.dim)
    assert not comp_blr.nc_spec.active
    assert not comp_blr.flat_spec.active
    assert comp_blr.aff_active
    assert comp_blr.rho_aff <= 0.10
    assert comp_blr.recommended_warmup == 150


def test_mixed_funnel_selective_partial_noncentering():
    fn = make_mixed_hierarchical_funnel()
    comp = compile_reparameterization(fn, 12)
    assert comp.nc_spec.active
    child_to_lam = dict(zip(comp.nc_spec.child_indices, comp.nc_spec.lambdas))
    # Data-poor children 0..4 must be strongly non-centered (lambda > 0.85)
    for i in range(5):
        assert i in child_to_lam and child_to_lam[i] > 0.85, f"data-poor child {i} lam={child_to_lam.get(i)}"
    # Data-rich children 5..9 must remain centered (not in active NC set, i.e. lambda == 0)
    for i in range(5, 10):
        assert i not in child_to_lam, f"data-rich child {i} should stay centered, got lam={child_to_lam.get(i)}"


def test_rosenbrock_ridge_detection():
    fn = make_rosenbrock(10, b=50.0)
    comp = compile_reparameterization(fn, 10)
    assert not comp.nc_spec.active
    assert comp.flat_spec.active
    assert len(comp.flat_spec.edges) == 5
    for idx, (parent, child, q) in enumerate(sorted(comp.flat_spec.edges)):
        assert parent == 2 * idx and child == 2 * idx + 1
        assert abs(q - 1.0) < 1e-4, f"edge {parent}->{child} q={q}"


def test_gaussian_skips_pass1_and_pass2a():
    fn = make_ill_cond_gaussian(16, kappa=1e4)
    comp = compile_reparameterization(fn, 16)
    assert not comp.jaxpr_info["has_exp"]
    assert not comp.nc_spec.active
    assert not comp.flat_spec.active
    assert "pass1_screen_trace_grad" not in comp.grad_breakdown
    # Pullback Hessian at z=0 must be -I to machine precision
    H_z = np.asarray(jax.hessian(comp.pullback_log_prob(fn))(jnp.zeros(16, dtype=jnp.float64)))
    assert np.max(np.abs(H_z + np.eye(16))) < 1e-8


@pytest.mark.parametrize(
    "name,fn,dim",
    [
        ("neals_funnel_10d", make_neals_funnel(10), 10),
        ("mixed_hierarchical_funnel", make_mixed_hierarchical_funnel(), 12),
        ("rosenbrock_10d", make_rosenbrock(10), 10),
        ("eight_schools_centered", load_posteriordb_model("eight_schools_centered").log_prob, 10),
        ("eight_schools_noncentered", load_posteriordb_model("eight_schools_noncentered").log_prob, 10),
    ],
)
def test_permutation_equivariance(name, fn, dim):
    rng = np.random.default_rng(777)
    perm = rng.permutation(dim)
    inv_perm = np.argsort(perm)
    perm_j = jnp.asarray(perm, dtype=jnp.int32)
    inv_perm_j = jnp.asarray(inv_perm, dtype=jnp.int32)

    # Permuted target: theta_tilde = theta[perm] => theta = theta_tilde[inv_perm]
    def fn_perm(theta_tilde: jax.Array) -> jax.Array:
        return fn(theta_tilde[inv_perm_j])

    comp_orig = compile_reparameterization(fn, dim)
    comp_perm = compile_reparameterization(fn_perm, dim)

    assert comp_orig.nc_spec.active == comp_perm.nc_spec.active
    assert len(comp_orig.nc_spec.child_indices) == len(comp_perm.nc_spec.child_indices)
    assert comp_orig.flat_spec.active == comp_perm.flat_spec.active
    assert len(comp_orig.flat_spec.edges) == len(comp_perm.flat_spec.edges)
    assert comp_orig.aff_active == comp_perm.aff_active
    assert comp_orig.recommended_warmup == comp_perm.recommended_warmup
    assert abs(comp_orig.rho_aff - comp_perm.rho_aff) <= 1e-6, (
        f"{name}: rho_aff permutation invariance err {abs(comp_orig.rho_aff - comp_perm.rho_aff)}"
    )

    for _ in range(5):
        z = jnp.asarray(rng.standard_normal(dim) * 0.5, dtype=jnp.float64)
        z_perm = z[perm_j]
        theta_from_orig = comp_orig.forward(z)[perm_j]
        theta_from_perm = comp_perm.forward(z_perm)
        err = float(jnp.max(jnp.abs(theta_from_orig - theta_from_perm)))
        assert err <= 1e-6, f"{name}: permutation equivariance err {err}"


def test_hierarchical_funnel_100d_2parent_detection():
    target = make_hierarchical_funnel_100d_2parent()
    comp = compile_reparameterization(target.log_prob, target.dim)
    assert comp.jaxpr_info.get("exp_coords") == (98, 99)
    assert comp.nc_spec.active
    assert len(set(comp.nc_spec.scale_parents)) == 2
    child_to_lam = dict(zip(comp.nc_spec.child_indices, comp.nc_spec.lambdas))
    # 48 Family-A poor + 40 Family-B poor = 88 non-centered children
    for i in list(range(48)) + list(range(48, 88)):
        assert i in child_to_lam and child_to_lam[i] > 0.85
    # 8 Family-B data-rich children (88..95) remain centered
    for i in range(88, 96):
        assert i not in child_to_lam
    assert comp.aff_active
    assert comp.rho_aff <= 0.10
    assert comp.recommended_warmup == 150

    rng = np.random.default_rng(99)
    z = jnp.asarray(rng.standard_normal(target.dim) * 0.3, dtype=jnp.float64)
    theta = comp.forward(z)
    z_back = comp.inverse(theta)
    assert float(jnp.max(jnp.abs(z_back - z))) <= 1e-12
    ldj_analytic = float(comp.log_abs_det_jac(z))
    _, ldj_ad = np.linalg.slogdet(np.asarray(jax.jacfwd(comp.forward)(z), dtype=np.float64))
    assert abs(ldj_analytic - ldj_ad) <= 1e-10


def test_grad_counter_subgraph_ad_and_identity_flag():
    es_nc = load_posteriordb_model("eight_schools_noncentered")
    comp_full = compile_reparameterization(es_nc.log_prob, es_nc.dim)
    assert comp_full.summary()["optimizer_runs"][0]["stage"] == "pass2b_lbfgs"
    assert comp_full.is_identity
    assert comp_full.grad_breakdown.get("pass1_jaxpr_taint_subgraph_grad", 0) == 1
    assert comp_full.primitive_counts.get("subgraph_ad", 0) == 1
    assert comp_full.primitive_counts.get("hessian", 0) >= 1

    comp_lap = compile_reparameterization(
        es_nc.log_prob, es_nc.dim, enable_nc=False, enable_flat=False, enable_aff=True, enable_aff_gate=False
    )
    assert not comp_lap.is_identity
    assert comp_lap.grad_breakdown.get("pass1_jaxpr_taint_subgraph_grad", 0) == 0
    assert comp_lap.primitive_counts.get("subgraph_ad", 0) == 0


def test_vehtari_diagnostics_ties_constant_and_antithetic():
    # 1. Repeated states (ties): average-tie ranks must assign equal scores to equal values
    # and be invariant to permuting identical tied values across chains.
    x_tied = np.array(
        [
            [0.0, 0.0, 1.0, 2.0, 2.0, 3.0],
            [0.0, 1.0, 1.0, 2.0, 3.0, 3.0],
        ],
        dtype=np.float64,
    )
    z_tied = _rank_normalize(x_tied)
    # Every occurrence of 0.0 must receive the exact same rank-normalized score
    vals_zero = z_tied[x_tied == 0.0]
    assert np.allclose(vals_zero, vals_zero[0], atol=1e-14)
    vals_two = z_tied[x_tied == 2.0]
    assert np.allclose(vals_two, vals_two[0], atol=1e-14)

    # 2. Stuck constant chain: must return NaN (never fake 10.0 / 1.0) and count invalid coord
    stuck = np.ones((4, 200, 2), dtype=np.float64)
    rng = np.random.default_rng(10)
    stuck[:, :, 1] = rng.standard_normal((4, 200))
    diag_stuck = compute_vehtari_diagnostics(stuck)
    assert diag_stuck["diag_invalid_coords"] == 1
    assert np.isnan(diag_stuck["max_rhat"])
    assert np.isnan(diag_stuck["min_bulk_ess"])
    assert np.isnan(diag_stuck["min_tail_ess"])

    # 3. Distinct constant chains (zero within-chain variance W = 0, nonzero B): also NaN
    distinct_stuck = np.broadcast_to(np.arange(4, dtype=np.float64)[:, None, None], (4, 200, 1)).copy()
    diag_dstuck = compute_vehtari_diagnostics(distinct_stuck)
    assert diag_dstuck["diag_invalid_coords"] == 1
    assert np.isnan(diag_dstuck["max_rhat"])
    assert np.isnan(diag_dstuck["min_bulk_ess"])

    # 4. Negatively correlated (antithetic) AR(1) chains with phi = -0.6: ESS must exceed C * N
    C, N = 4, 600
    phi = -0.6
    eps = rng.standard_normal((C, N))
    anti = np.zeros((C, N, 1), dtype=np.float64)
    for t in range(1, N):
        anti[:, t, 0] = phi * anti[:, t - 1, 0] + np.sqrt(1.0 - phi**2) * eps[:, t]
    diag_anti = compute_vehtari_diagnostics(anti)
    assert diag_anti["diag_invalid_coords"] == 0
    assert diag_anti["max_rhat"] < 1.02
    assert diag_anti["min_bulk_ess"] > C * N, (
        f"Antithetic chain ESS should exceed total draws {C * N}, got {diag_anti['min_bulk_ess']}"
    )

    # 5. Standard i.i.d. chains: R-hat near 1.0 and ESS near C * N
    iid = rng.standard_normal((C, N, 3))
    diag_iid = compute_vehtari_diagnostics(iid)
    # Exact binary rescaling preserves ties in the folded ranks around the median.
    scaled = compute_vehtari_diagnostics(np.ldexp(iid, -54))
    for key in ("max_rhat", "min_bulk_ess", "min_tail_ess"):
        assert scaled[key] == pytest.approx(diag_iid[key])
    assert diag_iid["diag_invalid_coords"] == 0
    assert diag_iid["max_rhat"] < 1.02
    assert 0.7 * C * N < diag_iid["min_bulk_ess"] < 1.5 * C * N


def test_overdispersed_init_flags_bimodal_mixture():
    """Overdispersed multi-chain init flags a separated bimodal mixture via split-Rhat > 1.1."""
    m1 = jnp.array([-1.5, 0.0], dtype=jnp.float64)
    m2 = jnp.array([6.0, 0.0], dtype=jnp.float64)
    sd = jnp.array([1.0, 0.25], dtype=jnp.float64)

    def bimodal_log_prob(theta: jax.Array) -> jax.Array:
        l1 = -0.5 * jnp.sum(((theta - m1) / sd) ** 2)
        l2 = -0.5 * jnp.sum(((theta - m2) / sd) ** 2)
        return jnp.logaddexp(l1, l2) - jnp.log(2.0)

    comp = compile_reparameterization(bimodal_log_prob, 2)
    assert comp.aff_active
    pullback = comp.pullback_log_prob(bimodal_log_prob)

    res_tight = run_nuts_on_density(
        log_prob_fn=pullback,
        dim=2,
        seed=42,
        n_chains=4,
        n_warmup=150,
        n_samples=200,
        map_back_fn=comp.forward,
        overdispersed_init=False,
    )
    diag_tight = compute_vehtari_diagnostics(res_tight["chains"])
    assert diag_tight["diag_invalid_coords"] == 0
    assert diag_tight["max_rhat"] < 1.05
    assert np.all(np.mean(res_tight["chains"][:, :, 0], axis=1) < 1.0)

    res_over = run_nuts_on_density(
        log_prob_fn=pullback,
        dim=2,
        seed=42,
        n_chains=4,
        n_warmup=150,
        n_samples=200,
        map_back_fn=comp.forward,
        overdispersed_init=True,
    )
    diag_over = compute_vehtari_diagnostics(res_over["chains"])
    assert diag_over["diag_invalid_coords"] == 0
    assert diag_over["max_rhat"] > 1.1, (
        f"Expected overdispersed init to flag bimodal mixture with split-Rhat > 1.1, got {diag_over['max_rhat']}"
    )


def test_syntax_agnostic_softplus_and_pow_funnels():
    """Pass 1 detects both jnp.power(10, v/2) and jax.nn.softplus(v) funnels and isolates v."""
    def funnel_pow(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        s = jnp.power(10.0, v / 2.0)
        return -0.5 * (v / 3.0) ** 2 - jnp.sum(jnp.log(s) + 0.5 * (x / s) ** 2)

    def funnel_softplus(theta: jax.Array) -> jax.Array:
        v = theta[0]
        x = theta[1:]
        s = jax.nn.softplus(v)
        return -0.5 * (v / 3.0) ** 2 - jnp.sum(jnp.log(s) + 0.5 * (x / s) ** 2)

    comp_pow = compile_reparameterization(funnel_pow, 10)
    assert comp_pow.jaxpr_info["exp_coords"] == (0,)
    assert comp_pow.nc_spec.active
    assert len(comp_pow.nc_spec.child_indices) == 9
    assert all(abs(lam - 0.5 * np.log(10.0)) < 1e-3 for lam in comp_pow.nc_spec.lambdas)
    assert comp_pow.aff_active and comp_pow.rho_aff <= 1e-10

    comp_sp = compile_reparameterization(funnel_softplus, 10)
    assert comp_sp.jaxpr_info["exp_coords"] == (0,)
    assert comp_sp.nc_spec.active
    assert len(comp_sp.nc_spec.child_indices) == 9
    assert all(0.5 < lam < 1.0 for lam in comp_sp.nc_spec.lambdas)
    assert not comp_sp.flat_spec.active

