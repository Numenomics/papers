"""Comprehensive unit tests for Paper 14: PSIS Hurwitz-zeta concentration theory and algorithms."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np
import pytest
from scipy.special import logsumexp, zeta as sp_zeta
from scipy.stats import gamma as sp_gamma

from psis_theory import (
    _CHEB_COEFFS,
    _pareto_trunc_scaled_mean,
    _phi1_scalar,
    _quadrature_mean_Q_minus_1_over_k,
    direct_gpd_tail_mean_Z,
    expected_pareto_order_stat,
    finite_m_zero_offset,
    fit_chebyshev_delta_star,
    gpdfit_zhang_stephens,
    hurwitz_zero_offset,
    hurwitz_zero_offset_fast,
    hurwitz_zeta,
    hurwitz_zeta_half,
    hz_psis_gate_weight,
    hz_psis_gated_smooth,
    hz_psis_smooth,
    khat_second_order_diagnostic,
    oracle_conditional_mean_g,
    psis_smooth,
    psis_tail_length,
    quadrature_mean_Q,
    snis_integrand_split_estimate,
    theoretical_clipped_frechet_moments,
    theoretical_gpd_mle_second_order_bias_factor,
    theoretical_k_star_asymptotic,
    theoretical_k_star_exact_bias,
    theoretical_k_star_exact_rmse,
    theoretical_oracle_bias_exact,
    theoretical_oracle_bias_leading,
    theoretical_oracle_variance,
    theoretical_oracle_variance_asym,
    theoretical_plugin_variance_extra,
    theoretical_psis_extreme_tail_bound,
    theoretical_psis_lower_tail_bound,
    theoretical_psis_two_sided_bound,
    theoretical_psis_upper_tail_bound,
    tis_smooth,
)


def test_hurwitz_zeta_identities_and_pole_expansion():
    """Verify Euler-Maclaurin Hurwitz zeta and Theorem 3 near-pole expansion (M5)."""
    # Identity 1: zeta(0, a) = 1/2 - a
    for a in [0.1, 0.25, 0.5, 0.75, 1.0, 2.3]:
        assert abs(hurwitz_zeta(0.0, a) - (0.5 - a)) < 1e-13

    # Identity 2: matches scipy.special.zeta(s, a) for s > 1
    for s in [1.2, 1.5, 2.0, 3.5]:
        for a in [0.15, 0.5, 1.0, 1.7]:
            ref = float(sp_zeta(s, a))
            assert abs(hurwitz_zeta(s, a) - ref) <= 1e-14 * max(1.0, abs(ref))

    # Identity 3: functional recurrence zeta(s, a) = a^(-s) + zeta(s, a + 1)
    for s in [0.2, 0.5, 0.7, 0.85, 0.95]:
        for a in [0.1, 0.3, 0.5, 0.8]:
            lhs = hurwitz_zeta(s, a)
            rhs = a ** (-s) + hurwitz_zeta(s, a + 1.0)
            assert abs(lhs - rhs) < 1e-13

    # Identity 4: duplication zeta(s, 1/2) = (2^s - 1) * zeta(s, 1)
    for s in [0.1, 0.4, 0.7, 0.9]:
        assert abs(hurwitz_zeta_half(s) - (2.0 ** s - 1.0) * hurwitz_zeta(s, 1.0)) < 1e-13

    # Identity 5 (M5): h * (2^(1-h) - 1) * zeta(1-h) = -1 + (2*log(2) + gamma_E)*h + O(h^2)
    gamma_e = 0.5772156649015329
    for h in [1e-2, 1e-3, 1e-4]:
        val = h * float(hurwitz_zeta_half(1.0 - h))
        first_order = -1.0 + (2.0 * math.log(2.0) + gamma_e) * h
        assert abs(val - first_order) < 2.0 * h * h


def test_hurwitz_zero_offset_chebyshev_and_endpoints():
    """Verify delta*(k), precomputed Chebyshev tolerance <= 7.5e-5, and endpoint safety (M9, m2)."""
    fitted_coeffs, _ = fit_chebyshev_delta_star(deg=10)
    assert np.allclose(_CHEB_COEFFS, fitted_coeffs, rtol=1e-13, atol=1e-14)

    prev_d = 0.5
    for k in [0.02014, 0.05, 0.2, 0.4, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
        d = hurwitz_zero_offset(k)
        assert 0.0 < d < prev_d
        assert abs(hurwitz_zeta(k, d)) < 1e-12
        d_fast = hurwitz_zero_offset_fast(k)
        assert abs(d - d_fast) <= 7.5e-5
        prev_d = d

    # Dense grid check over [0, 0.995]
    ks = np.linspace(0.0, 0.995, 2001)
    max_err = max(abs(hurwitz_zero_offset(float(k)) - hurwitz_zero_offset_fast(float(k))) for k in ks)
    assert max_err <= 7.5e-5

    # Boundary limits and invalid input rejection
    assert abs(hurwitz_zero_offset(1e-8) - 0.5) < 1e-6
    assert abs(hurwitz_zero_offset(0.999) / (1.0 - 0.999) - 1.0) < 2e-2
    with pytest.raises(ValueError):
        hurwitz_zero_offset(1.0)
    with pytest.raises(ValueError):
        hurwitz_zero_offset_fast(1.0)


def test_finite_m_zero_offset_exact_unbiasedness():
    """Verify delta_M*(k) makes Uncapped Oracle PSIS bias identically zero including endpoints (B2)."""
    for k in [0.3, 0.5, 0.7, 0.85, 0.92, 0.995]:
        for S, M in [(500, 67), (2000, 134), (10000, 300)]:
            d_m = finite_m_zero_offset(k, M)
            Q_val = quadrature_mean_Q(k, M, delta=d_m)
            assert abs(Q_val - 1.0 / (1.0 - k)) < 1e-10 * (1.0 / (1.0 - k))
            bias = theoretical_oracle_bias_exact(k, S, M=M, delta=d_m)
            assert abs(bias) < 1e-10
    # Endpoint k -> 0+ check (B2): for M = 1, delta_1*(k) = (1 - k)^(1/k) -> exp(-1)
    assert abs(finite_m_zero_offset(0.0, 1) - math.exp(-1.0)) < 1e-14
    assert abs(finite_m_zero_offset(1e-13, 1) - math.exp(-1.0)) < 1e-11
    assert abs(finite_m_zero_offset(0.25, 1) - (0.75 ** 4.0)) < 1e-14
    # General M continuous limit as k -> 0+: -(1/M) sum log((m + d)/M) = 1
    for M in [2, 5, 20]:
        d0 = finite_m_zero_offset(0.0, M)
        d_tiny = finite_m_zero_offset(1e-13, M)
        assert abs(d_tiny - d0) < 1e-10
        lhs = -float(np.mean(np.log((np.arange(M, dtype=np.float64) + d0) / M)))
        assert abs(lhs - 1.0) < 1e-12
    with pytest.raises(ValueError):
        finite_m_zero_offset(1.0, 10)
    with pytest.raises(ValueError):
        finite_m_zero_offset(0.5, 0)


def test_theorem1_m_cancellation_and_scale_factor():
    """Verify leading Hurwitz-zeta bias is negative, M-invariant, and scales linearly (M1)."""
    S = 10000
    for k in [0.6, 0.7, 0.8, 0.9]:
        b_lead = theoretical_oracle_bias_leading(k, S, delta=0.5)
        assert b_lead < 0.0
        # Scale factor check: multiplying weights by a multiplies absolute bias by a
        assert abs(theoretical_oracle_bias_leading(k, S, delta=0.5, scale=3.7) - 3.7 * b_lead) < 1e-14
        for M in [100, 300, 1000, 2000]:
            b_ex = theoretical_oracle_bias_exact(k, S, M=M, delta=0.5)
            assert abs(b_ex / b_lead - 1.0) < 0.025


def test_theorem2_exact_beta_variance_counterexample_and_k_half():
    """Verify exact finite-sample spacing-moment oracle variance against analytic checks (A1, M2)."""
    # Exact check 1: S = 2, M = 1, k = 0.75 (n = 0)
    # Z_hat = ((1 + 2^k)/2) * min(W_1, W_2) = ((1 + 2^k)/2) * P^(-k), P ~ Beta(2, 1)
    k = 0.75
    analytic = ((1.0 + 2.0 ** k) / 2.0) ** 2 * (2.0 / (2.0 - 2.0 * k) - (2.0 / (2.0 - k)) ** 2)
    res = theoretical_oracle_variance(k, S=2, M=1, delta=0.5)
    assert res["v_body"] == 0.0
    assert abs(res["v_total"] - analytic) < 1e-12
    assert abs(res["v_total"] - 2.589124602873976) < 1e-12

    # Exact check 2 (A1): S = 3, M = 1 (n = 1) near the k -> 1 pole
    # Independent exponential spacings give Z_hat = A * (1 + (1 + 2^k) * B) / 3
    for k_pole, expected_approx in [(0.99, 283.77709579), (0.999, 2983.35823382)]:
        d = 1.0 + 2.0 ** k_pole
        exact_s3 = (
            (3.0 / (9.0 * (3.0 - 2.0 * k_pole)))
            * (1.0 + 4.0 * d / (2.0 - k_pole) + (d * d) / (1.0 - k_pole))
            - ((1.0 + 2.0 * d / (2.0 - k_pole)) / (3.0 - k_pole)) ** 2
        )
        res_s3 = theoretical_oracle_variance(k_pole, S=3, M=1, delta=0.5)
        assert res_s3["v_body"] > 0.0 and res_s3["v_thresh"] > 0.0
        assert abs(res_s3["v_body"] + res_s3["v_thresh"] - res_s3["v_total"]) < 1e-12
        assert abs(res_s3["v_total"] - exact_s3) < 1e-10
        assert abs(res_s3["v_total"] - expected_approx) < 1e-7

    # Cross-check exact variance against Monte Carlo at small finite S=12, M=3, k=0.70 (where delta method fails)
    rng = np.random.default_rng(777)
    S_sm, M_sm, k_sm = 12, 3, 0.70
    Q_sm = quadrature_mean_Q(k_sm, M_sm, delta=0.5)
    W = rng.random((80000, S_sm)) ** (-k_sm)
    W.sort(axis=1)
    u = W[:, S_sm - M_sm - 1]
    body = np.sum(W[:, :S_sm - M_sm], axis=1)
    z_ora = (body + M_sm * Q_sm * u) / S_sm
    mc_var = float(np.var(z_ora, ddof=1))
    ex_var = theoretical_oracle_variance(k_sm, S=S_sm, M=M_sm, delta=0.5)["v_total"]
    assert abs(mc_var / ex_var - 1.0) < 0.03

    # Verify k = 0.5 boundary: S * Var(Z_hat_oracle) - log(S / M) -> 0 (exact -4 / +4 cancellation)
    for S, tol in [(10000, 0.08), (100000, 0.05)]:
        M = psis_tail_length(S)
        v_ex = theoretical_oracle_variance(0.5, S=S, M=M)["v_total"]
        v_as = theoretical_oracle_variance_asym(0.5, S=S, M=M)
        assert abs(S * v_ex - math.log(S / M)) < tol
        assert abs(v_ex / v_as - 1.0) < 0.02

    # Continuity across k = 0.5
    S = 10000
    M = psis_tail_length(S)
    v_lo = theoretical_oracle_variance(0.4999, S, M)["v_total"]
    v_mid = theoretical_oracle_variance(0.5, S, M)["v_total"]
    v_hi = theoretical_oracle_variance(0.5001, S, M)["v_total"]
    assert abs(v_mid - 0.5 * (v_lo + v_hi)) / v_mid < 1e-3
    assert theoretical_plugin_variance_extra(0.8, S=50000, M=200) > 0.0


def test_m3_uncapped_vs_max_clipped_oracle_variance():
    """Verify sample-max clipping induces Theta(S^(2k-2)) variance via Frechet limit (M3)."""
    k, S, M = 0.80, 5000, 1000  # large M isolates S^(2k-2) clipping variance from S^(2k-2)*M^(1-2k)
    rng = np.random.default_rng(31415)
    R = 3000
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    q_mult = (1.0 - p_mid) ** (-k)
    Q_M = float(np.mean(q_mult))

    z_uncap = np.empty(R)
    z_cap = np.empty(R)
    for r in range(R):
        w = rng.random(S) ** (-k)
        idx = S - M - 1
        part = np.partition(w, idx)
        u = float(part[idx])
        body_sum = float(np.sum(part[:idx + 1]))
        w_max = float(np.max(part[idx + 1:]))
        z_uncap[r] = (body_sum + M * u * Q_M) / S
        z_cap[r] = (body_sum + float(np.sum(np.minimum(u * q_mult, w_max)))) / S

    frechet = theoretical_clipped_frechet_moments(k)
    clip_loss = z_uncap - z_cap
    loss_mean_emp = float(np.mean(clip_loss))
    loss_var_emp = float(np.var(clip_loss, ddof=1))
    loss_mean_pred = frechet["e_phi"] * (S ** (k - 1.0))
    loss_var_pred = frechet["var_phi"] * (S ** (2.0 * k - 2.0))

    # Clipping loss mean and variance match the exact Frechet(1/k) law
    assert abs(loss_mean_emp / loss_mean_pred - 1.0) < 0.08
    assert abs(loss_var_emp / loss_var_pred - 1.0) < 0.12
    # At M=1000, clipping variance alone dominates uncapped oracle variance
    assert float(np.var(z_cap, ddof=1)) > 2.0 * float(np.var(z_uncap, ddof=1))
    assert 0.90 < frechet["bias_sq_share_limit"] < 0.99


def test_m7_hall_bias_translation_invariance_and_sign_flip():
    """Verify shifted Pareto zero Hall bias (k - rho)/k = 0 and translation invariance of GPD fit (M4, M7)."""
    # Shifted Pareto: W = a + Y has rho = k -> exact zero Hall GPD MLE bias factor
    for k in [0.3, 0.5, 0.7, 0.9]:
        assert theoretical_gpd_mle_second_order_bias_factor(k, k) == 0.0
    # k > rho -> negative factor (downward bias when A(t) > 0)
    assert theoretical_gpd_mle_second_order_bias_factor(0.7, 0.2) < 0.0
    # rho > k -> positive factor (sign flip!)
    assert theoretical_gpd_mle_second_order_bias_factor(0.4, 0.8) > 0.0

    # Sample-by-sample translation invariance of fitted k_hat and sigma_hat on shifted Pareto
    rng = np.random.default_rng(1234)
    w = rng.random(5000) ** (-0.75)
    w_shifted = w + 100.0
    _, k1, s1 = psis_smooth(w, wip=False)
    _, k2, s2 = psis_smooth(w_shifted, wip=False)
    assert abs(k1 - k2) < 1e-12
    assert abs(s1 - s2) < 1e-10


def test_m15_scale_equivariance_extreme_multipliers():
    """Verify exact scale equivariance under 10^18 and 10^-18 multipliers (M15)."""
    w = np.random.default_rng(42).random(2000) ** (-0.7)
    ws0, k0, s0 = psis_smooth(w, truncate_max=True)
    wh0, kh0, sh0, d0 = hz_psis_smooth(w, mode="se_reg")
    wa0, ka0, sa0, _ = hz_psis_smooth(w, mode="analytic")
    zg0, kg0, sg0 = direct_gpd_tail_mean_Z(w)

    for scale in [1e-18, 1e-9, 1e9, 1e18]:
        w_sc = w * scale
        ws, k1, s1 = psis_smooth(w_sc, truncate_max=True)
        wh, kh1, sh1, d1 = hz_psis_smooth(w_sc, mode="se_reg")
        wa, ka1, sa1, _ = hz_psis_smooth(w_sc, mode="analytic")
        zg, kg1, sg1 = direct_gpd_tail_mean_Z(w_sc)

        assert abs(k1 - k0) < 1e-13
        assert abs(s1 / scale - s0) / s0 < 1e-12
        assert np.allclose(ws / scale, ws0, rtol=1e-12, atol=0.0)

        assert abs(kh1 - kh0) < 1e-13
        assert abs(sh1 / scale - sh0) / sh0 < 1e-12
        assert abs(d1 - d0) < 1e-13
        assert np.allclose(wh / scale, wh0, rtol=1e-12, atol=0.0)

        assert abs(ka1 - ka0) < 1e-13
        assert abs(sa1 / scale - sa0) / sa0 < 1e-12
        assert np.allclose(wa / scale, wa0, rtol=1e-12, atol=0.0)

        assert abs(kg1 - kg0) < 1e-13
        assert abs(zg / scale - zg0) / zg0 < 1e-12


def test_m6_concentration_bound_zero_violations_on_oracle_event():
    """Verify Theorem 3 bound dominates empirical Uncapped Oracle PSIS centered at g(u_0) (M6)."""
    rng = np.random.default_rng(2026)
    S, R = 2000, 4000
    M = psis_tail_length(S)
    for k in [0.70, 0.85]:
        Z_true = 1.0 / (1.0 - k)
        u0 = (S / M) ** k
        g0 = oracle_conditional_mean_g(u0, k, S, M=M, delta=0.5)
        Q_M = quadrature_mean_Q(k, M, delta=0.5)

        ora = np.empty(R)
        for r in range(R):
            w = rng.random(S) ** (-k)
            idx = S - M - 1
            part = np.partition(w, idx)
            u = float(part[idx])
            ora[r] = (float(np.sum(part[:idx + 1])) + M * Q_M * u) / S

        for t_rel in [0.05, 0.10, 0.20, 0.40, 0.80]:
            t_abs = t_rel * Z_true
            emp_p = float(np.mean(ora - g0 > t_abs))
            bound = theoretical_psis_upper_tail_bound(t_abs, k=k, S=S, M=M)
            assert emp_p <= bound + 1e-12

        # Verify extreme-tail sandwich bound decays strictly and monotonically
        e1 = theoretical_psis_extreme_tail_bound(2.0 * Z_true, k=k, S=S, M=M)
        e2 = theoretical_psis_extreme_tail_bound(5.0 * Z_true, k=k, S=S, M=M)
        assert 0.0 <= e2 < e1 <= 1.0


def test_m11_normalized_psis_loo_vs_harmonic_mean():
    """Verify standard normalized PSIS-LOO matches raw harmonic mean only before smoothing (M11)."""
    rng = np.random.default_rng(55)
    ll = -0.5 * (rng.standard_normal(2000) ** 2) * 3.0
    log_w = -ll
    c_sh = float(np.max(log_w))
    w_raw = np.exp(log_w - c_sh)

    # For raw weights w_raw = exp(-ll - c_sh), w_raw * exp(ll) = exp(-c_sh) = const!
    elpd_norm_raw = float(logsumexp(np.log(w_raw) + ll) - logsumexp(np.log(w_raw)))
    elpd_harm_raw = float(-c_sh - math.log(float(np.mean(w_raw))))
    assert abs(elpd_norm_raw - elpd_harm_raw) < 1e-12

    # After smoothing, w_smooth * exp(ll) is NO LONGER constant, so the two estimators differ!
    w_sm, _, _ = psis_smooth(w_raw, truncate_max=True)
    elpd_norm_sm = float(logsumexp(np.log(w_sm) + ll) - logsumexp(np.log(w_sm)))
    elpd_harm_sm = float(-c_sh - math.log(float(np.mean(w_sm))))
    assert abs(elpd_norm_sm - elpd_harm_sm) > 1e-4


def test_m2_m4_root_bracketing_and_edge_cases():
    """Verify root bracketing, n = 0 upper-tail bound, and edge cases (B2, m2, m4)."""
    assert abs(theoretical_k_star_asymptotic(100, 0.10) - 0.5) < 1e-12
    assert theoretical_k_star_exact_rmse(2000, 0.10) < theoretical_k_star_exact_bias(2000, 0.10)
    with pytest.raises(ValueError):
        theoretical_k_star_exact_bias(100, 1.5)

    # Tight small-eps root bracketing below old 1e-4 bracket (B2)
    kb = theoretical_k_star_exact_bias(100, eps=1e-9)
    assert 0.0 < kb < 1e-4
    rel_b = abs(theoretical_oracle_bias_exact(kb, 100, delta=0.5)) * (1.0 - kb)
    assert abs(rel_b - 1e-9) / 1e-9 < 1e-8

    kr = theoretical_k_star_exact_rmse(100, eps=1e-9)
    assert 0.0 < kr < 1e-4
    b_kr = theoretical_oracle_bias_exact(kr, 100, delta=0.5)
    v_kr = theoretical_oracle_variance(kr, 100, delta=0.5)["v_total"]
    rel_r = math.sqrt(b_kr * b_kr + v_kr) * (1.0 - kr)
    assert abs(rel_r - 1e-9) / 1e-9 < 1e-8

    # n = 0 (M = S - 1, p1 = 1) upper-tail bound must avoid 0 * log(0) domain error (B2)
    t_val, k_val, S_val, M_val = 0.1, 0.75, 2, 1
    b_n0 = theoretical_psis_upper_tail_bound(t_val, k_val, S_val, M=M_val, include_sandwich=True)
    b_n0_nosand = theoretical_psis_upper_tail_bound(t_val, k_val, S_val, M=M_val, include_sandwich=False)
    c_u = (1.0 + 2.0 ** k_val) / 2.0
    u_star = (2.0 ** k_val) + t_val / c_u
    exact_n0 = (u_star ** (-1.0 / k_val)) ** 2
    assert abs(b_n0 - exact_n0) < 1e-13
    assert abs(b_n0_nosand - exact_n0) < 1e-13

    # S < 5 must not divide by zero or fail
    for w_small in [np.array([1.0, 2.0, 3.0]), np.array([5.0] * 100), np.array([1.0] * 95 + [2.0] * 5)]:
        ws, ks, ss = psis_smooth(w_small)
        assert ws.shape == w_small.shape and np.all(np.isfinite(ws))
        wh, kh, sh, dh = hz_psis_smooth(w_small)
        assert wh.shape == w_small.shape and np.all(np.isfinite(wh))
        diag = khat_second_order_diagnostic(w_small)
        assert all(math.isfinite(v) for v in diag.values())

    # M <= 20 nested inner-tail fallback in Algorithm 2
    w_med = np.random.default_rng(7).random(60) ** (-0.6)  # M = 12 <= 20
    diag_med = khat_second_order_diagnostic(w_med)
    assert diag_med["k_inner"] == diag_med["k_raw"]
    assert diag_med["drift"] == 0.0
    assert diag_med["k_fisher"] >= diag_med["k_std"]


def test_summary_json_strict_standard_json():
    """Verify archived summary_metrics.json contains strictly valid RFC-8259 JSON without NaN/Inf (B6)."""
    summary_path = Path(__file__).resolve().parent.parent.parent / "results" / "summary_metrics.json"
    assert summary_path.exists()
    raw_text = summary_path.read_text(encoding="utf-8")

    def _reject_nonstandard(token: str):
        raise ValueError(f"Non-standard JSON token found: {token}")

    data = json.loads(raw_text, parse_constant=_reject_nonstandard)
    # Verify round-trip with allow_nan=False succeeds
    json.dumps(data, allow_nan=False)
    # Verify Radon inapplicable asymptotic cutoffs are encoded as JSON null (None)
    radon_rows = [r for r in data["exp4_real_bayesian"] if r["task"] == "Radon_Sim_Hierarchical_t4_Laplace"]
    assert len(radon_rows) == 16
    assert all(r["k0_asymptotic"] is None for r in radon_rows)


def test_r3_major1_concentration_bound_small_k_gamma_lower_bound():
    """Regression test (R3 Major 1): concentration bound must dominate the exact Gamma lower bound as k -> 0+."""
    def gamma_lower_bound(t: float, k: float, S: int, M: int, delta: float = 0.5) -> float:
        K = S - M
        n = K - 1
        x0 = math.log(S / float(M))
        q_m1_k = _quadrature_mean_Q_minus_1_over_k(k, M, delta=delta)
        Q_M = 1.0 + k * q_m1_k
        mu0_tilde = _pareto_trunc_scaled_mean(k, x0)
        g0_minus_C_over_k = (n * mu0_tilde + (1.0 + M * Q_M) * x0 * _phi1_scalar(k * x0)) / float(S)
        return float(sp_gamma.sf(S * (g0_minus_C_over_k + t / k), a=K))

    # Exact Astra R3 counterexample: S=10000, M=300, k=1e-11, t=2e-13
    lb = gamma_lower_bound(2e-13, 1e-11, 10000, 300)
    assert abs(lb - 0.0203550561) < 1e-9
    ub = theoretical_psis_upper_tail_bound(2e-13, 1e-11, 10000, M=300)
    assert ub >= lb
    assert 0.0203550561 <= ub <= 1.0

    # Sweep across tiny k values and deviations
    for k in [1e-15, 1e-11, 1e-8, 1e-5, 1e-3]:
        for t_over_k in [0.005, 0.02, 0.05, 0.2]:
            t_val = k * t_over_k
            lb_i = gamma_lower_bound(t_val, k, 10000, 300)
            ub_i = theoretical_psis_upper_tail_bound(t_val, k, 10000, M=300)
            assert ub_i >= lb_i - 1e-15
            assert 0.0 <= ub_i <= 1.0


def test_r3_major2_oracle_variance_n1_law_of_total_variance():
    """Regression test (R3 Major 2): n=1 variance decomposition avoids digamma cancellation and obeys LTV."""
    # Exact Astra R3 counterexample: S=200000, M=199998, k=0.002 (n=1)
    S, M, k = 200000, 199998, 0.002
    res = theoretical_oracle_variance(k, S=S, M=M, delta=0.5)
    vb, vt, tot = res["v_body"], res["v_thresh"], res["v_total"]
    # 90-digit reference value: 1.25000630e-27
    assert abs(vb - 1.25000630e-27) / 1.25000630e-27 < 1e-6
    # Elementary upper bound: v_body <= Var(W_(1)) / S^2
    var_w1 = (k / S) ** 2 / ((1.0 - k / S) ** 2 * (1.0 - 2.0 * k / S))
    assert 0.0 < vb <= var_w1 / (S * S)
    assert 0.0 <= vb <= tot
    assert 0.0 <= vt <= tot
    assert abs((vb + vt) - tot) <= 1e-15 * tot

    # Additional n=1 edge cases across scales and shapes
    for S_i, k_i in [(3, 1e-10), (3, 0.5), (3, 0.999), (1000, 1e-6), (200000, 1e-8), (200000, 0.9)]:
        r_i = theoretical_oracle_variance(k_i, S=S_i, M=S_i - 2, delta=0.5)
        assert 0.0 < r_i["v_body"] <= r_i["v_total"]
        assert 0.0 <= r_i["v_thresh"] <= r_i["v_total"]
        assert abs(r_i["v_body"] + r_i["v_thresh"] - r_i["v_total"]) <= 1e-14 * r_i["v_total"]


def test_r3_minor1_clipped_frechet_domain_and_archive():
    """Regression test (R3 Minor 1): limiting clipped squared-bias share is 0 for k <= 0.5."""
    for k in [0.10, 0.30, 0.50]:
        fm = theoretical_clipped_frechet_moments(k)
        assert fm["bias_sq_share_limit"] == 0.0
        assert fm["var_phi"] > 0.0
    for k in [0.60, 0.70, 0.80, 0.90]:
        fm = theoretical_clipped_frechet_moments(k)
        assert 0.85 < fm["bias_sq_share_limit"] < 1.0

    csv_path = Path(__file__).resolve().parent.parent.parent / "results" / "exp1_hurwitz_scaling.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    light_rows = [r for r in rows if float(r["k"]) <= 0.5 + 1e-12]
    assert len(light_rows) == 12
    assert all(float(r["th_cap_bias_sq_limit"]) == 0.0 for r in light_rows)


def test_r3_minor4_frontier_solvers_log_shape_scale():
    """Regression test (R3 Minor 4): log-shape frontier solvers handle representable ultra-small roots."""
    # Exact Astra R3 test case: S=100, eps=1e-20
    kb = theoretical_k_star_exact_bias(100, eps=1e-20)
    kr = theoretical_k_star_exact_rmse(100, eps=1e-20)
    assert abs(kb - 2.90283716e-18) / 2.90283716e-18 < 1e-6
    assert abs(kr - 1.11720565e-19) / 1.11720565e-19 < 1e-6

    rel_b = abs(theoretical_oracle_bias_exact(kb, 100, delta=0.5)) * (1.0 - kb)
    assert abs(rel_b - 1e-20) / 1e-20 < 1e-9
    b_r = theoretical_oracle_bias_exact(kr, 100, delta=0.5)
    v_r = theoretical_oracle_variance(kr, 100, delta=0.5)["v_total"]
    rel_r = math.sqrt(b_r * b_r + v_r) * (1.0 - kr)
    assert abs(rel_r - 1e-20) / 1e-20 < 1e-9

    # Also verify down to eps=1e-30
    kb30 = theoretical_k_star_exact_bias(100, eps=1e-30)
    kr30 = theoretical_k_star_exact_rmse(100, eps=1e-30)
    assert 0.0 < kr30 < kb30 < 1e-25


def test_r3_minor6_partial_only_preserves_typed_summary_schema(tmp_path: Path):
    """Regression test (R3 Minor 6): --only partial rerun preserves native JSON types, nulls, and Eight Schools."""
    import run_experiments

    orig_path = Path(__file__).resolve().parent.parent.parent / "results" / "summary_metrics.json"
    orig_data = json.loads(orig_path.read_text(encoding="utf-8"))

    # Copy archived summary into tmp_path and simulate `--only exp3` partial update
    tmp_summary = tmp_path / "summary_metrics.json"
    tmp_summary.write_text(orig_path.read_text(encoding="utf-8"), encoding="utf-8")

    merged = run_experiments.merge_and_write_summary(
        tmp_summary,
        run_set={"exp3"},
        updates={"exp3_rows": 999, "runtime_seconds": 1.23, "n_workers": 4},
        results_dir=orig_path.parent,
    )

    def _reject_nonstandard(token: str):
        raise ValueError(f"Non-standard JSON token found: {token}")

    reloaded = json.loads(tmp_summary.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)
    json.dumps(reloaded, allow_nan=False)

    # Updated exp3 key changed, skipped experiments preserved identically with native types
    assert reloaded["exp3_rows"] == 999
    assert merged["exp3_rows"] == 999
    assert reloaded["exp4_eight_schools_summary"] == orig_data["exp4_eight_schools_summary"]
    assert len(reloaded["exp4_eight_schools_summary"]) > 0
    assert reloaded["exp4_roc_summary"] == orig_data["exp4_roc_summary"]
    assert all(isinstance(r["fisher_fs"], float) and isinstance(r["n_boot"], int) for r in reloaded["exp4_roc_summary"])
    assert reloaded["exp4_real_bayesian"] == orig_data["exp4_real_bayesian"]
    radon_rows = [r for r in reloaded["exp4_real_bayesian"] if r["task"] == "Radon_Sim_Hierarchical_t4_Laplace"]
    assert len(radon_rows) >= 12
    assert all(r["k0_asymptotic"] is None for r in radon_rows)
    assert all(isinstance(r["logz_rmse"], float) and isinstance(r["S"], int) for r in reloaded["exp4_real_bayesian"])


def test_theorem3_two_sided_lower_tail_bound_and_edge_cases():
    """Verify Theorem 3 matching lower-tail and two-sided bounds (validity, support floor, n=0, small k)."""
    rng = np.random.default_rng(202612)
    S, R = 2000, 4000
    M = psis_tail_length(S)
    for k in [0.30, 0.50, 0.70, 0.85]:
        Z_true = 1.0 / (1.0 - k)
        u0 = (S / M) ** k
        g0 = oracle_conditional_mean_g(u0, k, S, M=M, delta=0.5)
        Q_M = quadrature_mean_Q(k, M, delta=0.5)
        g1 = (S - M + M * Q_M) / float(S)

        ora = np.empty(R)
        for r in range(R):
            w = rng.random(S) ** (-k)
            idx = S - M - 1
            part = np.partition(w, idx)
            ora[r] = (float(np.sum(part[:idx + 1])) + M * Q_M * float(part[idx])) / S

        for t_rel in [0.03, 0.06, 0.12, 0.25, 0.50]:
            t_abs = t_rel * Z_true
            emp_lo = float(np.mean(ora - g0 < -t_abs))
            emp_two = float(np.mean(np.abs(ora - g0) > t_abs))
            b_lo = theoretical_psis_lower_tail_bound(t_abs, k=k, S=S, M=M)
            b_two = theoretical_psis_two_sided_bound(t_abs, k=k, S=S, M=M)
            assert 0.0 <= b_lo <= 1.0
            assert 0.0 <= b_two <= 1.0
            assert emp_lo <= b_lo + 1e-12
            assert emp_two <= b_two + 1e-12

        # Exact deterministic support floor: t >= g(u_0) - g(1) yields 0.0
        assert theoretical_psis_lower_tail_bound(g0 - g1 + 1e-9, k=k, S=S, M=M) == 0.0

    # Exact n = 0 (S = 2, M = 1) closed-form check for lower tail
    k_val, S_val, M_val = 0.75, 2, 1
    c_u = (1.0 + 2.0 ** k_val) / 2.0
    u0_n0 = 2.0 ** k_val
    t_val = 0.15
    u_ex = u0_n0 - t_val / c_u
    exact_lo_n0 = 1.0 - (u_ex ** (-1.0 / k_val)) ** 2
    assert abs(theoretical_psis_lower_tail_bound(t_val, k_val, S_val, M=M_val) - exact_lo_n0) < 1e-13
    assert theoretical_psis_lower_tail_bound(c_u * (u0_n0 - 1.0) + 1e-6, k_val, S_val, M=M_val) == 0.0

    # Small-k cancellation-free soundness
    for k_small in [1e-11, 1e-8, 1e-5]:
        b_sm = theoretical_psis_lower_tail_bound(0.02 * k_small, k=k_small, S=10000, M=300)
        assert math.isfinite(b_sm) and 0.0 <= b_sm <= 1.0


def test_gated_hz_psis_tis_and_integrand_split():
    """Verify Gated HZ-PSIS, Ionides (2008) TIS, and Vehtari integrand-specific split."""
    rng = np.random.default_rng(42)
    w_light = rng.random(2000) ** (-0.35)
    w_heavy = rng.random(2000) ** (-0.85)

    # Smooth gate monotonicity and boundaries
    assert hz_psis_gate_weight(0.50, 300) == 0.0
    assert hz_psis_gate_weight(1.00, 300) == 0.0
    assert hz_psis_gate_weight(1.20, 300) == 0.0
    a1 = hz_psis_gate_weight(0.75, 300)
    a2 = hz_psis_gate_weight(0.85, 300)
    a3 = hz_psis_gate_weight(0.95, 300)
    assert 0.0 < a1 < a2 <= a3 <= 1.0

    # Light tail falls back identically to standard capped PSIS
    wp_l, kp_l, _ = psis_smooth(w_light, truncate_max=True)
    wg_l, kg_l, _, _, alpha_l = hz_psis_gated_smooth(w_light)
    assert alpha_l == 0.0
    assert abs(kp_l - kg_l) < 1e-14
    assert np.allclose(wg_l, wp_l, rtol=1e-14, atol=0.0)

    # Signed-integrand gate falls back identically to standard capped PSIS even on heavy tails
    wp_h, _, _ = psis_smooth(w_heavy, truncate_max=True)
    wg_hs, _, _, _, alpha_hs = hz_psis_gated_smooth(w_heavy, signed_integrand=True)
    assert alpha_hs == 0.0
    assert np.allclose(wg_hs, wp_h, rtol=1e-14, atol=0.0)

    # Scale equivariance of Gated HZ-PSIS and Ionides TIS under 10^+/-18
    wg0, kh0, sh0, _, a0 = hz_psis_gated_smooth(w_heavy)
    wt0 = tis_smooth(w_heavy)
    assert np.all(wt0 <= w_heavy + 1e-15)
    assert np.max(wt0) <= math.sqrt(len(w_heavy)) * float(np.mean(w_heavy)) * (1.0 + 1e-12)
    for scale in [1e-18, 1e18]:
        wg_sc, kh_sc, sh_sc, _, a_sc = hz_psis_gated_smooth(w_heavy * scale)
        wt_sc = tis_smooth(w_heavy * scale)
        assert abs(kh_sc - kh0) < 1e-13
        assert abs(a_sc - a0) < 1e-13
        assert np.allclose(wg_sc / scale, wg0, rtol=1e-12, atol=0.0)
        assert np.allclose(wt_sc / scale, wt0, rtol=1e-12, atol=0.0)

    # Integrand-specific split returns finite estimate on signed integrand
    h = np.tanh(rng.standard_normal(len(w_heavy)))
    est_p = snis_integrand_split_estimate(w_heavy, h, use_gated_hz=False)
    est_g = snis_integrand_split_estimate(w_heavy, h, use_gated_hz=True)
    assert math.isfinite(est_p) and math.isfinite(est_g)
    assert -1.5 < est_p < 1.5 and -1.5 < est_g < 1.5
