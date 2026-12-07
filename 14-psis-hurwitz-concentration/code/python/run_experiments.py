"""
Scaled-up numerical verification suite for Paper 14:
"Sharp Finite-Sample Concentration, Hurwitz-Zeta Phase Transitions,
and Second-Order Debiasing of Pareto-Smoothed Importance Sampling"

Experiments:
  Exp 1: Exact Hurwitz-zeta bias, exact Beta-integrated oracle variance,
         Frechet sample-maximum clipping variance (M3), uncapped vs capped fitted PSIS
         (S up to 200,000), and 20x M-cancellation sweep.
  Exp 2: Exact Beta-integrated k*(S; eps) phase boundary across eps in {0.05, 0.10, 0.20},
         non-asymptotic tail concentration on the exact Theorem 3 oracle event
         P(Z_hat_oracle - g(u_0) > t) with binomial 95% CIs (R = 5,000), and empirical
         fitted-PSIS 99.5th-percentile risk quantiles.
  Exp 3: Matched ablation head-to-head (Raw IS, Standard Capped PSIS, Uncapped Midpoint PSIS,
         HZ-PSIS Offset Uncapped, HZ-PSIS Offset Capped, HZ-PSIS Analytic, and Direct
         Integrated-GPD Tail Mean) across Exact Pareto, Shifted Gaussian (Z & SNIS with
         converged adaptive quadrature), and Student-t (Z & SNIS).
  Exp 4: Second-order diagnostic study (Algorithm 2 vs simple one-sided Fisher baseline
         at matched false-alarm rates) + Bayesian benchmarks:
         (a) Rubin (1981) Eight Schools STANDARD NORMALIZED PSIS-LOO (matching Stan loo)
             against exact 2D quadrature ground truth with paired SEs,
         (b) Simulated Bayesian Logistic Regression (diagonal inverse-Hessian and
             0.85^2 H^-1 Laplace proposals, with exact asymptotic k_0 and corrected ref SE),
         (c) Simulated Radon-style hierarchical multilevel t_4 model (d = 22, consistent
             unclipped target density, corrected ref SE, and paired SEs).

Outputs clean CSVs and summary_metrics.json in ../results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import t as student_t

from psis_theory import (
    direct_gpd_tail_mean_Z,
    finite_m_zero_offset,
    gpd_quantile,
    gpdfit_zhang_stephens,
    hurwitz_zero_offset_fast,
    hz_psis_gate_weight,
    hz_psis_gated_smooth,
    hz_psis_offset,
    hz_psis_smooth,
    khat_second_order_diagnostic,
    oracle_conditional_mean_g,
    psis_smooth,
    psis_tail_length,
    quadrature_mean_Q,
    snis_integrand_split_estimate,
    theoretical_clipped_frechet_moments,
    theoretical_k_star_asymptotic,
    theoretical_k_star_exact_bias,
    theoretical_k_star_exact_rmse,
    theoretical_nagaev_upper_tail,
    theoretical_oracle_bias_exact,
    theoretical_oracle_bias_leading,
    theoretical_oracle_variance,
    theoretical_plugin_variance_extra,
    theoretical_psis_lower_tail_bound,
    theoretical_psis_two_sided_bound,
    theoretical_psis_upper_tail_bound,
    tis_smooth,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
N_WORKERS = min(16, max(1, (os.cpu_count() or 4) - 2))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _wilson_ci(k_hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% binomial confidence interval for an empirical tail probability."""
    if n <= 0:
        return 0.0, 1.0
    p = k_hits / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def _empirical_logz_ref_se(w_norm: np.ndarray) -> float:
    """
    Proper empirical delta-method MC SE for log(mean(W)) from N normalized importance weights:
        SE = sqrt( (N / (N - 1)) * (sum(w_norm^2) - 1 / N) ).
    Returns 0 identically when all weights are equal (w_norm_i = 1/N).
    """
    n = len(w_norm)
    sum_w2 = float(np.sum(w_norm * w_norm))
    return math.sqrt(max(0.0, (n / (n - 1.0)) * (sum_w2 - 1.0 / n)))


def _sanitize_json(obj):
    """Recursively replace NaN/Inf floats with None so JSON output is strictly RFC-8259 valid (B6)."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _paired_rmse_diff_se(err_a: np.ndarray, err_b: np.ndarray) -> tuple[float, float]:
    """
    Delta-method paired SE for RMSE(A) - RMSE(B) on matched draws (conditional on reference):
      d_r = err_a[r]^2 - err_b[r]^2,  MSE_diff = mean(d),
      SE(RMSE_A - RMSE_B) via paired gradient of sqrt(mean(err_a^2)) - sqrt(mean(err_b^2)).
    """
    r = len(err_a)
    mse_a = float(np.mean(err_a * err_a))
    mse_b = float(np.mean(err_b * err_b))
    rmse_a = math.sqrt(max(mse_a, 1e-30))
    rmse_b = math.sqrt(max(mse_b, 1e-30))
    # Influence function of RMSE_A - RMSE_B per replicate
    infl = (err_a * err_a - mse_a) / (2.0 * rmse_a) - (err_b * err_b - mse_b) / (2.0 * rmse_b)
    se = float(np.std(infl, ddof=1) / math.sqrt(r))
    return float(rmse_a - rmse_b), se


def _paired_rmse_diff_se_with_ref(
    err_a: np.ndarray, err_b: np.ndarray, ref_se: float
) -> tuple[float, float, float, float]:
    """
    Propagate independent Monte Carlo reference uncertainty SE(z) into paired RMSE(A) - RMSE(B) (A7):
      D = d(R_A - R_B) / dz = -b_A / R_A + b_B / R_B,
      SE_combined = sqrt(SE_cond^2 + D^2 * SE(z)^2).
    Returns (diff, se_cond, se_ref_contrib, se_combined).
    """
    diff, se_cond = _paired_rmse_diff_se(err_a, err_b)
    b_a = float(np.mean(err_a))
    b_b = float(np.mean(err_b))
    r_a = math.sqrt(max(float(np.mean(err_a * err_a)), 1e-30))
    r_b = math.sqrt(max(float(np.mean(err_b * err_b)), 1e-30))
    deriv = -b_a / r_a + b_b / r_b
    se_ref_contrib = abs(deriv) * float(ref_se)
    se_combined = math.hypot(se_cond, se_ref_contrib)
    return diff, se_cond, se_ref_contrib, se_combined


# =============================================================================
# Experiment 1: Exact Hurwitz-Zeta Bias, Exact Beta Variance, Clipping & M-Cancel
# =============================================================================

def _exp1_worker(args: tuple[float, int, int, int]) -> dict:
    k, S, R, seed = args
    rng = np.random.default_rng(seed)
    M = psis_tail_length(S)
    Z_true = 1.0 / (1.0 - k)
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    j_idx = np.arange(1, M + 1, dtype=np.float64)
    q_ora_mult = (1.0 - p_mid) ** (-k)
    Q_ora_mid = float(np.mean(q_ora_mult))
    d_ora_fm = finite_m_zero_offset(k, M)
    Q_ora_hz = float(np.mean((1.0 - (j_idx - d_ora_fm) / M) ** (-k)))

    raw = np.empty(R)
    ora_mid = np.empty(R)
    ora_cap = np.empty(R)
    ora_hz = np.empty(R)
    psis_cap = np.empty(R)
    psis_uncap = np.empty(R)
    hz_reg = np.empty(R)
    khats = np.empty(R)

    for r in range(R):
        w = rng.random(S) ** (-k)
        raw[r] = float(np.mean(w))
        idx = S - M - 1
        part = np.partition(w, idx)
        u = float(part[idx])
        body_sum = float(np.sum(part[:idx + 1]))
        tail = np.sort(part[idx + 1:])
        w_max = float(tail[-1])

        ora_mid[r] = (body_sum + M * u * Q_ora_mid) / S
        ora_cap[r] = (body_sum + float(np.sum(np.minimum(u * q_ora_mult, w_max)))) / S
        ora_hz[r] = (body_sum + M * u * Q_ora_hz) / S

        k_hat, sigma_hat = gpdfit_zhang_stephens(tail - u, wip=True)
        khats[r] = k_hat
        q_mid = gpd_quantile(p_mid, k_hat, sigma_hat)
        psis_uncap[r] = (body_sum + float(np.sum(u + q_mid))) / S
        psis_cap[r] = (body_sum + float(np.sum(np.minimum(u + q_mid, w_max)))) / S

        if 0.0 < k_hat < 1.0:
            d_reg, k_eval = hz_psis_offset(k_hat, M)
            q_reg = gpd_quantile((j_idx - d_reg) / M, k_eval, sigma_hat)
            hz_reg[r] = (body_sum + float(np.sum(u + q_reg))) / S
        else:
            hz_reg[r] = psis_cap[r]

    th_bias_ex = theoretical_oracle_bias_exact(k, S, M=M, delta=0.5)
    th_bias_ld = theoretical_oracle_bias_leading(k, S, delta=0.5)
    th_v = theoretical_oracle_variance(k, S, M=M, delta=0.5)
    th_v_plug = theoretical_plugin_variance_extra(k, S, M=M)
    frechet = theoretical_clipped_frechet_moments(k)
    th_cap_bias_ld = frechet["bias_coeff_capped"] * (S ** (k - 1.0))
    # Clipping-loss variance component Var(L_{S,M}) ~ Var(Phi_k(Y)) * S^(2k-2);
    # leads total clipped variance for k in (1/2, 1) and is o(body variance) for k <= 1/2.
    th_cap_var_ld = frechet["var_phi"] * (S ** (2.0 * k - 2.0))

    ora_b = float(np.mean(ora_mid) - Z_true)
    ora_var = float(np.var(ora_mid, ddof=1))
    ora_mse = float(np.mean((ora_mid - Z_true) ** 2))

    ora_cap_b = float(np.mean(ora_cap) - Z_true)
    ora_cap_var = float(np.var(ora_cap, ddof=1))
    ora_cap_mse = float(np.mean((ora_cap - Z_true) ** 2))

    psis_b = float(np.mean(psis_cap) - Z_true)
    psis_var = float(np.var(psis_cap, ddof=1))
    psis_mse = float(np.mean((psis_cap - Z_true) ** 2))

    pu_b = float(np.mean(psis_uncap) - Z_true)
    pu_var = float(np.var(psis_uncap, ddof=1))
    pu_mse = float(np.mean((psis_uncap - Z_true) ** 2))

    hz_b = float(np.mean(hz_reg) - Z_true)
    hz_var = float(np.var(hz_reg, ddof=1))
    hz_mse = float(np.mean((hz_reg - Z_true) ** 2))

    return {
        "k": k,
        "S": S,
        "M": M,
        "R": R,
        "Z_true": Z_true,
        "th_bias_exact": th_bias_ex,
        "th_bias_lead": th_bias_ld,
        "th_var_oracle": th_v["v_total"],
        "th_v_body": th_v["v_body"],
        "th_v_thresh": th_v["v_thresh"],
        "th_v_plug": th_v_plug,
        "th_cap_bias_lead": th_cap_bias_ld,
        "th_cap_var_lead": th_cap_var_ld,
        "th_cap_bias_sq_limit": frechet["bias_sq_share_limit"],
        "oracle_bias": ora_b,
        "oracle_var": ora_var,
        "oracle_rmse": math.sqrt(ora_mse),
        "bias_ratio_to_exact": ora_b / th_bias_ex if abs(th_bias_ex) > 1e-12 else float("nan"),
        "bias_ratio_to_lead": ora_b / th_bias_ld if abs(th_bias_ld) > 1e-12 else float("nan"),
        "var_ratio": ora_var / th_v["v_total"],
        "oracle_bias_sq_frac": (ora_b * ora_b) / ora_mse if ora_mse > 0 else 0.0,
        "ora_cap_bias": ora_cap_b,
        "ora_cap_var": ora_cap_var,
        "ora_cap_rmse": math.sqrt(ora_cap_mse),
        "ora_cap_bias_sq_frac": (ora_cap_b * ora_cap_b) / ora_cap_mse if ora_cap_mse > 0 else 0.0,
        "psis_uncap_bias": pu_b,
        "psis_uncap_var": pu_var,
        "psis_uncap_rmse": math.sqrt(pu_mse),
        "psis_uncap_bias_sq_frac": (pu_b * pu_b) / pu_mse if pu_mse > 0 else 0.0,
        "psis_uncap_var_ratio": pu_var / (th_v["v_total"] + th_v_plug),
        "psis_bias": psis_b,
        "psis_var": psis_var,
        "psis_rmse": math.sqrt(psis_mse),
        "psis_mae": float(np.mean(np.abs(psis_cap - Z_true))),
        "psis_bias_sq_frac": (psis_b * psis_b) / psis_mse if psis_mse > 0 else 0.0,
        "raw_bias": float(np.mean(raw) - Z_true),
        "raw_rmse": float(np.sqrt(np.mean((raw - Z_true) ** 2))),
        "raw_mae": float(np.mean(np.abs(raw - Z_true))),
        "raw_medae": float(np.median(np.abs(raw - Z_true))),
        "raw_q90": float(np.quantile(np.abs(raw - Z_true), 0.90)),
        "hz_ora_bias": float(np.mean(ora_hz) - Z_true),
        "hz_ora_rmse": float(np.sqrt(np.mean((ora_hz - Z_true) ** 2))),
        "hz_bias": hz_b,
        "hz_var": hz_var,
        "hz_rmse": math.sqrt(hz_mse),
        "hz_mae": float(np.mean(np.abs(hz_reg - Z_true))),
        "khat_mean": float(np.mean(khats)),
        "khat_sd": float(np.std(khats, ddof=1)),
        "prob_khat_gt_1": float(np.mean(khats >= 1.0)),
    }


def _exp1_mcancel_worker(args: tuple[float, int, int, str, int, int]) -> dict:
    k, S, M, m_label, R, seed = args
    rng = np.random.default_rng(seed)
    Z_true = 1.0 / (1.0 - k)
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    j_idx = np.arange(1, M + 1, dtype=np.float64)
    q_ora_mult = (1.0 - p_mid) ** (-k)
    Q_ora_mid = float(np.mean(q_ora_mult))
    d_ora_fm = finite_m_zero_offset(k, M)
    Q_ora_hz = float(np.mean((1.0 - (j_idx - d_ora_fm) / M) ** (-k)))

    ora_mid = np.empty(R)
    ora_cap = np.empty(R)
    ora_hz = np.empty(R)
    psis = np.empty(R)
    hz_reg = np.empty(R)

    for r in range(R):
        w = rng.random(S) ** (-k)
        idx = S - M - 1
        part = np.partition(w, idx)
        u = float(part[idx])
        body_sum = float(np.sum(part[:idx + 1]))
        tail = np.sort(part[idx + 1:])
        w_max = float(tail[-1])

        ora_mid[r] = (body_sum + M * u * Q_ora_mid) / S
        ora_cap[r] = (body_sum + float(np.sum(np.minimum(u * q_ora_mult, w_max)))) / S
        ora_hz[r] = (body_sum + M * u * Q_ora_hz) / S

        k_hat, sigma_hat = gpdfit_zhang_stephens(tail - u, wip=True)
        q_mid = gpd_quantile(p_mid, k_hat, sigma_hat)
        psis[r] = (body_sum + float(np.sum(np.minimum(u + q_mid, w_max)))) / S
        if 0.0 < k_hat < 1.0:
            d_reg, k_eval = hz_psis_offset(k_hat, M)
            q_reg = gpd_quantile((j_idx - d_reg) / M, k_eval, sigma_hat)
            hz_reg[r] = (body_sum + float(np.sum(u + q_reg))) / S
        else:
            hz_reg[r] = psis[r]

    th_b_lead = theoretical_oracle_bias_leading(k, S, delta=0.5)
    th_b_ex = theoretical_oracle_bias_exact(k, S, M=M, delta=0.5)
    th_v = theoretical_oracle_variance(k, S, M=M, delta=0.5)["v_total"]
    emp_b = float(np.mean(ora_mid) - Z_true)
    emp_v = float(np.var(ora_mid, ddof=1))

    return {
        "k": k,
        "S": S,
        "M": M,
        "M_label": m_label,
        "R": R,
        "Z_true": Z_true,
        "th_bias_lead": th_b_lead,
        "th_bias_exact": th_b_ex,
        "emp_oracle_bias": emp_b,
        "bias_ratio_to_lead": emp_b / th_b_lead,
        "th_oracle_var": th_v,
        "emp_oracle_var": emp_v,
        "var_ratio": emp_v / th_v,
        "emp_oracle_rmse": float(np.sqrt(np.mean((ora_mid - Z_true) ** 2))),
        "emp_ora_cap_var": float(np.var(ora_cap, ddof=1)),
        "emp_ora_cap_rmse": float(np.sqrt(np.mean((ora_cap - Z_true) ** 2))),
        "emp_hz_ora_bias": float(np.mean(ora_hz) - Z_true),
        "emp_hz_ora_rmse": float(np.sqrt(np.mean((ora_hz - Z_true) ** 2))),
        "emp_psis_rmse": float(np.sqrt(np.mean((psis - Z_true) ** 2))),
        "emp_hz_rmse": float(np.sqrt(np.mean((hz_reg - Z_true) ** 2))),
    }


def run_exp1(executor: ProcessPoolExecutor) -> tuple[list[dict], list[dict]]:
    print("[Exp 1] Exact Hurwitz-zeta bias, exact Beta variance, clipping law & M-cancellation...")
    S_grid = [100, 500, 2000, 10000, 50000, 200000]
    R_map = {100: 2000, 500: 2000, 2000: 2000, 10000: 1000, 50000: 1000, 200000: 400}
    k_grid = [0.30, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]

    tasks = []
    seed = 10000
    for k in k_grid:
        for S in S_grid:
            seed += 1
            tasks.append((k, S, R_map[S], seed))

    rows_scaling = list(executor.map(_exp1_worker, tasks))
    write_csv(RESULTS_DIR / "exp1_hurwitz_scaling.csv", rows_scaling)

    S_mc = 10000
    m_specs = [(100, "sqrt(S)"), (300, "3*sqrt(S)"), (1000, "0.10*S"), (2000, "0.20*S")]
    mc_tasks = []
    for k in [0.60, 0.70, 0.80, 0.90]:
        for M, lbl in m_specs:
            seed += 1
            mc_tasks.append((k, S_mc, M, lbl, 1200, seed))
    rows_mc = list(executor.map(_exp1_mcancel_worker, mc_tasks))
    write_csv(RESULTS_DIR / "exp1_m_cancellation.csv", rows_mc)
    return rows_scaling, rows_mc


# =============================================================================
# Experiment 2: Phase Boundary k*(S; eps) & Exact-Event Oracle Tail Concentration
# =============================================================================

def _exp2_phase_worker(args: tuple[int, float, int, int]) -> tuple[int, float, float, float, float, float, float]:
    S, k, R, seed = args
    rng = np.random.default_rng(seed)
    M = psis_tail_length(S)
    Z_true = 1.0 / (1.0 - k)
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    j_idx = np.arange(1, M + 1, dtype=np.float64)
    Q_ora = float(np.mean((1.0 - p_mid) ** (-k)))

    ora = np.empty(R)
    psis_cap = np.empty(R)
    psis_uncap = np.empty(R)
    hz = np.empty(R)
    hz_gated = np.empty(R)
    for r in range(R):
        w = rng.random(S) ** (-k)
        idx = S - M - 1
        part = np.partition(w, idx)
        u = float(part[idx])
        body_sum = float(np.sum(part[:idx + 1]))
        tail = np.sort(part[idx + 1:])
        w_max = float(tail[-1])

        ora[r] = (body_sum + M * u * Q_ora) / S
        k_hat, sigma_hat = gpdfit_zhang_stephens(tail - u, wip=True)
        q_mid = gpd_quantile(p_mid, k_hat, sigma_hat)
        psis_uncap[r] = (body_sum + float(np.sum(u + q_mid))) / S
        psis_cap[r] = (body_sum + float(np.sum(np.minimum(u + q_mid, w_max)))) / S
        if 0.0 < k_hat < 1.0:
            d_reg, k_eval = hz_psis_offset(k_hat, M)
            q_reg = gpd_quantile((j_idx - d_reg) / M, k_eval, sigma_hat)
            hz[r] = (body_sum + float(np.sum(u + q_reg))) / S
        else:
            hz[r] = psis_cap[r]
        alpha_g = hz_psis_gate_weight(k_hat, M)
        hz_gated[r] = (1.0 - alpha_g) * psis_cap[r] + alpha_g * hz[r]

    r_ora = float(np.sqrt(np.mean((ora - Z_true) ** 2)) / Z_true)
    r_psis = float(np.sqrt(np.mean((psis_cap - Z_true) ** 2)) / Z_true)
    r_psis_u = float(np.sqrt(np.mean((psis_uncap - Z_true) ** 2)) / Z_true)
    r_hz = float(np.sqrt(np.mean((hz - Z_true) ** 2)) / Z_true)
    r_hz_g = float(np.sqrt(np.mean((hz_gated - Z_true) ** 2)) / Z_true)
    return S, k, r_ora, r_psis, r_psis_u, r_hz, r_hz_g


def _interp_crossing(ks: np.ndarray, errs: np.ndarray, eps: float) -> float:
    for i in range(len(ks) - 1):
        if errs[i] <= eps <= errs[i + 1]:
            w = (eps - errs[i]) / max(errs[i + 1] - errs[i], 1e-12)
            return float(ks[i] + w * (ks[i + 1] - ks[i]))
    return float("nan")


def _exp2_tail_worker(args: tuple[float, int, int, int]) -> tuple[dict, list[dict]]:
    k, S, R, seed = args
    rng = np.random.default_rng(seed)
    M = psis_tail_length(S)
    Z_true = 1.0 / (1.0 - k)
    u0 = (S / M) ** k
    g0 = oracle_conditional_mean_g(u0, k, S, M=M, delta=0.5)
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    j_idx = np.arange(1, M + 1, dtype=np.float64)
    Q_ora = float(np.mean((1.0 - p_mid) ** (-k)))

    raw = np.empty(R)
    ora = np.empty(R)
    psis = np.empty(R)
    hz = np.empty(R)
    for r in range(R):
        w = rng.random(S) ** (-k)
        raw[r] = float(np.mean(w))
        idx = S - M - 1
        part = np.partition(w, idx)
        u = float(part[idx])
        body_sum = float(np.sum(part[:idx + 1]))
        tail = np.sort(part[idx + 1:])
        w_max = float(tail[-1])

        ora[r] = (body_sum + M * u * Q_ora) / S
        k_hat, sigma_hat = gpdfit_zhang_stephens(tail - u, wip=True)
        q_mid = gpd_quantile(p_mid, k_hat, sigma_hat)
        psis[r] = (body_sum + float(np.sum(np.minimum(u + q_mid, w_max)))) / S
        if 0.0 < k_hat < 1.0:
            d_reg, k_eval = hz_psis_offset(k_hat, M)
            q_reg = gpd_quantile((j_idx - d_reg) / M, k_eval, sigma_hat)
            hz[r] = (body_sum + float(np.sum(u + q_reg))) / S
        else:
            hz[r] = psis[r]

    rel_raw = np.abs(raw - Z_true) / Z_true
    rel_ora = np.abs(ora - Z_true) / Z_true
    rel_psis = np.abs(psis - Z_true) / Z_true
    rel_hz = np.abs(hz - Z_true) / Z_true

    q_row = {
        "k": k,
        "S": S,
        "R": R,
        "raw_q90": float(np.quantile(rel_raw, 0.90)),
        "raw_q99": float(np.quantile(rel_raw, 0.99)),
        "raw_q995": float(np.quantile(rel_raw, 0.995)),
        "ora_q90": float(np.quantile(rel_ora, 0.90)),
        "ora_q99": float(np.quantile(rel_ora, 0.99)),
        "ora_q995": float(np.quantile(rel_ora, 0.995)),
        "psis_q90": float(np.quantile(rel_psis, 0.90)),
        "psis_q99": float(np.quantile(rel_psis, 0.99)),
        "psis_q995": float(np.quantile(rel_psis, 0.995)),
        "hz_q90": float(np.quantile(rel_hz, 0.90)),
        "hz_q99": float(np.quantile(rel_hz, 0.99)),
        "hz_q995": float(np.quantile(rel_hz, 0.995)),
        "q995_reduction_psis": float(np.quantile(rel_raw, 0.995) / np.quantile(rel_psis, 0.995)),
        "q995_reduction_hz": float(np.quantile(rel_raw, 0.995) / np.quantile(rel_hz, 0.995)),
    }

    # Exact Theorem 3 two-sided events around g(u_0): upper, lower, and two-sided
    ora_g0_rel = (ora - g0) / Z_true
    raw_z_rel = (raw - Z_true) / Z_true
    psis_mean_rel = (psis - np.mean(psis)) / Z_true
    t_grid = np.geomspace(0.015 if k <= 0.5 else 0.04, 1.5 if k >= 0.7 else 0.35, 30)
    curve_rows = []
    for t_rel in t_grid:
        t_abs = float(t_rel) * Z_true
        hits_ora = int(np.sum(ora_g0_rel > t_rel))
        ci_lo, ci_hi = _wilson_ci(hits_ora, R)
        hits_ora_lo = int(np.sum(ora_g0_rel < -t_rel))
        ci_lo_lo, ci_hi_lo = _wilson_ci(hits_ora_lo, R)
        hits_ora_two = int(np.sum(np.abs(ora_g0_rel) > t_rel))
        ci_lo_two, ci_hi_two = _wilson_ci(hits_ora_two, R)
        th_b = theoretical_psis_upper_tail_bound(t_abs, k, S, M=M)
        th_b_lo = theoretical_psis_lower_tail_bound(t_abs, k, S, M=M)
        th_b_two = theoretical_psis_two_sided_bound(t_abs, k, S, M=M)
        curve_rows.append({
            "k": k,
            "S": S,
            "R": R,
            "g0": g0,
            "t_rel": float(t_rel),
            "emp_raw_upper": float(np.mean(raw_z_rel > t_rel)),
            "emp_ora_g0_upper": hits_ora / R,
            "emp_ora_g0_ci_lo": ci_lo,
            "emp_ora_g0_ci_hi": ci_hi,
            "emp_ora_g0_lower": hits_ora_lo / R,
            "emp_ora_g0_lower_ci_lo": ci_lo_lo,
            "emp_ora_g0_lower_ci_hi": ci_hi_lo,
            "emp_ora_g0_two_sided": hits_ora_two / R,
            "emp_ora_g0_two_ci_lo": ci_lo_two,
            "emp_ora_g0_two_ci_hi": ci_hi_two,
            "emp_psis_upper": float(np.mean(psis_mean_rel > t_rel)),
            "th_psis_bound": th_b,
            "th_psis_lower_bound": th_b_lo,
            "th_psis_two_sided_bound": th_b_two,
            "th_nagaev": theoretical_nagaev_upper_tail(t_abs, k, S),
            "oracle_bound_violated": int((hits_ora / R) > th_b + 1e-12),
            "oracle_lower_bound_violated": int((hits_ora_lo / R) > th_b_lo + 1e-12),
            "oracle_two_sided_violated": int((hits_ora_two / R) > th_b_two + 1e-12),
        })
    return q_row, curve_rows


def run_exp2(executor: ProcessPoolExecutor) -> tuple[list[dict], list[dict], list[dict]]:
    print("[Exp 2] Exact Beta-variance phase boundary k*(S; eps) & exact-event oracle concentration...")
    S_grid = [100, 500, 2000, 10000, 50000, 100000]
    k_grid = np.round(np.linspace(0.30, 0.94, 33), 4)
    R_map = {100: 600, 500: 600, 2000: 600, 10000: 500, 50000: 350, 100000: 250}

    tasks = []
    seed = 20000
    for S in S_grid:
        for k in k_grid:
            seed += 1
            tasks.append((S, float(k), R_map[S], seed))
    raw_results = list(executor.map(_exp2_phase_worker, tasks))

    by_S: dict[int, list[tuple[float, float, float, float, float, float]]] = {S: [] for S in S_grid}
    for S, k, ro, rp, rpu, rh, rhg in raw_results:
        by_S[S].append((k, ro, rp, rpu, rh, rhg))

    phase_rows = []
    for eps in [0.05, 0.10, 0.20]:
        for S in S_grid:
            pts = sorted(by_S[S], key=lambda x: x[0])
            ks = np.array([x[0] for x in pts])
            e_ora = np.array([x[1] for x in pts])
            e_psis = np.array([x[2] for x in pts])
            e_psis_u = np.array([x[3] for x in pts])
            e_hz = np.array([x[4] for x in pts])
            e_hz_g = np.array([x[5] for x in pts])
            phase_rows.append({
                "eps": eps,
                "S": S,
                "k_star_asymptotic": theoretical_k_star_asymptotic(S, eps),
                "k_star_exact_bias": theoretical_k_star_exact_bias(S, eps),
                "k_star_exact_rmse": theoretical_k_star_exact_rmse(S, eps),
                "emp_oracle_rmse": _interp_crossing(ks, e_ora, eps),
                "emp_psis_rmse": _interp_crossing(ks, e_psis, eps),
                "emp_psis_uncap_rmse": _interp_crossing(ks, e_psis_u, eps),
                "emp_hz_rmse": _interp_crossing(ks, e_hz, eps),
                "emp_hz_gated_rmse": _interp_crossing(ks, e_hz_g, eps),
            })
    write_csv(RESULTS_DIR / "exp2_phase_boundary.csv", phase_rows)

    tail_tasks = [(k, 2000, 5000, 25000 + i) for i, k in enumerate([0.30, 0.50, 0.70, 0.85])]
    tail_out = list(executor.map(_exp2_tail_worker, tail_tasks))
    q_rows = [x[0] for x in tail_out]
    curve_rows = [row for x in tail_out for row in x[1]]
    n_viol = sum(r["oracle_bound_violated"] for r in curve_rows)
    n_viol_lo = sum(r["oracle_lower_bound_violated"] for r in curve_rows)
    n_viol_two = sum(r["oracle_two_sided_violated"] for r in curve_rows)
    print(f"        Theorem 3 oracle violations: upper={n_viol}/{len(curve_rows)}, lower={n_viol_lo}/{len(curve_rows)}, two-sided={n_viol_two}/{len(curve_rows)}")
    write_csv(RESULTS_DIR / "exp2_tail_quantiles.csv", q_rows)
    write_csv(RESULTS_DIR / "exp2_tail_concentration.csv", curve_rows)
    return phase_rows, q_rows, curve_rows


# =============================================================================
# Experiment 3: Matched Ablations (Cap vs Offset vs Analytic vs Direct GPD Mean)
# =============================================================================

def _exp3_worker(args: tuple[str, float, int, int, int]) -> list[dict]:
    family, k, S, R, seed = args
    rng = np.random.default_rng(seed)
    M = psis_tail_length(S)
    p_mid = (np.arange(1, M + 1, dtype=np.float64) - 0.5) / M
    j_idx = np.arange(1, M + 1, dtype=np.float64)

    if family == "Pareto":
        targets = {"Z": 1.0 / (1.0 - k)}
    elif family == "Gaussian":
        sig_p = 1.0 / math.sqrt(1.0 - k)
        mu_p = 0.5
        # Converged adaptive quadrature (m5 fix: < 1e-13 accuracy)
        e_tanh, _ = quad(
            lambda z: math.tanh(mu_p + sig_p * z) * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi),
            -np.inf,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )
        targets = {
            "Z": 1.0,
            "SNIS_theta2": sig_p * sig_p + mu_p * mu_p,
            "SNIS_tanh": float(e_tanh),
        }
    elif family == "StudentT":
        nu_g = 10.0
        nu_p = nu_g * (1.0 - k)
        targets = {
            "Z": 1.0,
            "SNIS_tail_prob": float(2.0 * student_t.sf(1.0, df=nu_p)),
        }
    else:
        raise ValueError(family)

    # Full matched ablation set + Ionides (2008) TIS + Regime-Gated HZ-PSIS
    weight_methods = [
        "Raw_IS",
        "TIS",                  # Ionides (2008) Truncated IS: min(w, sqrt(S) * mean(w))
        "PSIS",                 # Standard Vehtari capped midpoint
        "PSIS_Uncapped",        # Fitted uncapped midpoint (naive uncapping)
        "PSIS_Uncapped_Cap096", # Matched midpoint control: k_eval <= 0.96 + fallback outside (0, 1)
        "HZ_PSIS_Reg",          # Ungated SE-reg Hurwitz offset, uncapped
        "HZ_PSIS_Gated",        # Regime-Gated HZ-PSIS (SE-calibrated smooth gate; signed-integrand gate)
        "HZ_PSIS_Capped",       # SE-reg Hurwitz offset, max-capped (matched ablation)
        "HZ_PSIS_Analytic",     # SE-reg analytic exceedance rescaling, uncapped
    ]
    all_methods_Z = weight_methods + ["GPD_TailMean"]
    tanh_methods = weight_methods + ["PSIS_Split", "HZ_PSIS_Gated_Split"]
    store = {
        tname: {
            m: np.empty(R)
            for m in (all_methods_Z if tname == "Z" else (tanh_methods if tname == "SNIS_tanh" else weight_methods))
        }
        for tname in targets
    }

    for r in range(R):
        if family == "Pareto":
            w = rng.random(S) ** (-k)
            h_map = {}
        elif family == "Gaussian":
            th = rng.standard_normal(S)
            log_w = -0.5 * math.log(sig_p * sig_p) - 0.5 * ((th - mu_p) / sig_p) ** 2 + 0.5 * (th * th)
            w = np.exp(log_w)
            h_map = {"SNIS_theta2": th * th, "SNIS_tanh": np.tanh(th)}
        else:
            th = rng.standard_t(nu_g, size=S)
            w = np.exp(student_t.logpdf(th, df=nu_p) - student_t.logpdf(th, df=nu_g))
            h_map = {"SNIS_tail_prob": (np.abs(th) > 1.0).astype(np.float64)}

        idx = S - M - 1
        order = np.argpartition(w, idx)
        top_idx = order[idx:]
        top_vals = w[top_idx]
        sub_ord = np.argsort(top_vals, kind="mergesort")
        top_idx_sorted = top_idx[sub_ord]
        top_vals_sorted = top_vals[sub_ord]

        u = float(top_vals_sorted[0])
        tail = top_vals_sorted[1:]
        tail_idx = top_idx_sorted[1:]
        w_max = float(tail[-1])
        body_sum = float(np.sum(w) - np.sum(tail))

        k_hat, sigma_hat = gpdfit_zhang_stephens(tail - u, wip=True)

        q_mid = gpd_quantile(p_mid, k_hat, sigma_hat)
        w_tail_psis_uncap = u + q_mid
        w_tail_psis_cap = np.minimum(w_tail_psis_uncap, w_max)

        if 0.0 < k_hat < 1.0:
            d_reg, k_eval = hz_psis_offset(k_hat, M)
            q_ev = gpd_quantile(p_mid, k_eval, sigma_hat)
            w_tail_psis_uncap_m = u + q_ev
            w_tail_reg = u + gpd_quantile((j_idx - d_reg) / M, k_eval, sigma_hat)
            w_tail_reg_cap = np.minimum(w_tail_reg, w_max)

            se_k = (1.0 + k_hat) / math.sqrt(M)
            snr = max(1.0 - k_hat, 0.0) / (1.5 * se_k)
            lam = (snr * snr) / (1.0 + snr * snr)
            mean_q = float(np.mean(q_ev))
            target_mean = sigma_hat / (1.0 - k_eval)
            scale_f = 1.0 + lam * ((target_mean / mean_q) - 1.0) if mean_q > 0.0 else 1.0
            w_tail_ana = u + q_ev * scale_f

            z_gpd_mean = (body_sum + M * (u + target_mean)) / S
        else:
            w_tail_psis_uncap_m = w_tail_psis_cap
            w_tail_reg = w_tail_psis_cap
            w_tail_reg_cap = w_tail_psis_cap
            w_tail_ana = w_tail_psis_cap
            z_gpd_mean = (body_sum + float(np.sum(w_tail_psis_cap))) / S

        alpha_g = hz_psis_gate_weight(k_hat, M)
        w_tail_gated = (1.0 - alpha_g) * w_tail_psis_cap + alpha_g * w_tail_reg

        # Ionides (2008) TIS: truncate at tau = sqrt(S) * mean(w)
        w_tis = tis_smooth(w)

        tail_map = {
            "Raw_IS": tail,
            "PSIS": w_tail_psis_cap,
            "PSIS_Uncapped": w_tail_psis_uncap,
            "PSIS_Uncapped_Cap096": w_tail_psis_uncap_m,
            "HZ_PSIS_Reg": w_tail_reg,
            "HZ_PSIS_Gated": w_tail_gated,
            "HZ_PSIS_Capped": w_tail_reg_cap,
            "HZ_PSIS_Analytic": w_tail_ana,
        }

        for m, wt in tail_map.items():
            store["Z"][m][r] = (body_sum + float(np.sum(wt))) / S
        store["Z"]["TIS"][r] = float(np.mean(w_tis))
        store["Z"]["GPD_TailMean"][r] = z_gpd_mean

        if h_map:
            for tname, h in h_map.items():
                h_tail = h[tail_idx]
                wh_body = float(np.dot(w, h) - np.dot(tail, h_tail))
                is_signed = (tname == "SNIS_tanh")
                for m, wt in tail_map.items():
                    # Regime-Gated HZ-PSIS gates signed integrands to standard capped PSIS
                    wt_use = w_tail_psis_cap if (m == "HZ_PSIS_Gated" and is_signed) else wt
                    sum_w = body_sum + float(np.sum(wt_use))
                    sum_wh = wh_body + float(np.dot(wt_use, h_tail))
                    store[tname][m][r] = sum_wh / sum_w
                store[tname]["TIS"][r] = float(np.dot(w_tis, h) / np.sum(w_tis))
                if is_signed:
                    store[tname]["PSIS_Split"][r] = snis_integrand_split_estimate(w, h, M=M, use_gated_hz=False)
                    store[tname]["HZ_PSIS_Gated_Split"][r] = snis_integrand_split_estimate(w, h, M=M, use_gated_hz=True)

    rows = []
    for tname, truth in targets.items():
        err_psis = store[tname]["PSIS"] - truth
        psis_rmse = float(np.sqrt(np.mean(err_psis ** 2)))
        raw_rmse = float(np.sqrt(np.mean((store[tname]["Raw_IS"] - truth) ** 2)))
        for m in store[tname]:
            arr = store[tname][m]
            err = arr - truth
            bias = float(np.mean(err))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            q95 = float(np.quantile(np.abs(err), 0.95))
            diff_rmse, se_diff = _paired_rmse_diff_se(err, err_psis)
            rows.append({
                "family": family,
                "target": tname,
                "k": k,
                "S": S,
                "R": R,
                "method": m,
                "truth": truth,
                "bias": bias,
                "rel_bias": bias / abs(truth),
                "rmse": rmse,
                "rel_rmse": rmse / abs(truth),
                "mae": mae,
                "rel_mae": mae / abs(truth),
                "q95": q95,
                "rmse_ratio_vs_psis": rmse / psis_rmse if psis_rmse > 0 else float("nan"),
                "rmse_ratio_vs_raw": rmse / raw_rmse if raw_rmse > 0 else float("nan"),
                "paired_rmse_diff_vs_psis": diff_rmse,
                "paired_rmse_diff_se": se_diff,
            })
    return rows


def run_exp3(executor: ProcessPoolExecutor) -> list[dict]:
    print("[Exp 3] Matched ablations (Cap/Uncap/Offset/Analytic/GPD-Mean) across Pareto, Gaussian & Student-t...")
    k_grid = [0.30, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    S_grid = [500, 2000, 10000, 50000, 100000]
    R_map = {500: 1000, 2000: 1000, 10000: 800, 50000: 400, 100000: 250}

    tasks = []
    seed = 30000
    for fam in ["Pareto", "Gaussian", "StudentT"]:
        for k in k_grid:
            for S in S_grid:
                if fam != "Pareto" and S == 100000:
                    continue
                seed += 1
                tasks.append((fam, k, S, R_map[S], seed))

    nested = list(executor.map(_exp3_worker, tasks))
    rows = [r for sub in nested for r in sub]
    write_csv(RESULTS_DIR / "exp3_hz_psis_benchmark.csv", rows)
    return rows


# =============================================================================
# Experiment 4: Second-Order Diagnostics (+ Fisher ROC Baseline) & Bayesian Models
# =============================================================================

def _exp4_diag_worker(args: tuple[str, float, int, int, int]) -> tuple[list[dict], list[dict]]:
    family, k, S, R, seed = args
    rng = np.random.default_rng(seed)
    M = psis_tail_length(S)
    est_keys = ["k_std", "k_gmr", "k_2nd", "k_safe", "k_fisher"]
    vals = {ek: np.empty(R) for ek in est_keys}
    k_gmr_arr = np.empty(R)
    pos_drift_arr = np.empty(R)
    se_gmr_arr = np.empty(R)
    se_std_arr = np.empty(R)

    for r in range(R):
        if family == "Pareto":
            w = rng.random(S) ** (-k)
        elif family == "Gaussian":
            sig_p = 1.0 / math.sqrt(1.0 - k)
            th = rng.standard_normal(S)
            w = np.exp(-0.5 * math.log(sig_p * sig_p) - 0.5 * ((th - 0.5) / sig_p) ** 2 + 0.5 * (th * th))
        else:
            nu_g = 10.0
            nu_p = nu_g * (1.0 - k)
            th = rng.standard_t(nu_g, size=S)
            w = np.exp(student_t.logpdf(th, df=nu_p) - student_t.logpdf(th, df=nu_g))
        d = khat_second_order_diagnostic(w, M=M, z_alpha=1.0)
        for ek in est_keys:
            vals[ek][r] = d[ek]
        k_gmr_arr[r] = d["k_gmr"]
        pos_drift_arr[r] = max(0.0, 0.5 * d["drift"])
        se_gmr_arr[r] = d["se_fisher"]
        se_std_arr[r] = (1.0 + max(d["k_std"], 0.0)) / math.sqrt(M)

    rows = []
    for ek in est_keys:
        arr = vals[ek]
        bias = float(np.mean(arr) - k)
        sd = float(np.std(arr, ddof=1))
        rmse = float(np.sqrt(np.mean((arr - k) ** 2)))
        prob_lt_07 = float(np.mean(arr < 0.7))
        prob_ge_07 = float(np.mean(arr >= 0.7))
        rows.append({
            "family": family,
            "k_true": k,
            "S": S,
            "R": R,
            "diagnostic": ek,
            "mean": float(np.mean(arr)),
            "bias": bias,
            "sd": sd,
            "rmse": rmse,
            "false_safe_rate": prob_lt_07 if k >= 0.7 else float("nan"),
            "false_alarm_rate": prob_ge_07 if k <= 0.5 else float("nan"),
        })

    # ROC sweep over z for S=10000 and k in {0.50, 0.65, 0.70, 0.75, 0.80} (M10, A6)
    roc_rows = []
    roc_raw = None
    if S == 10000 and k in (0.50, 0.65, 0.70, 0.75, 0.80):
        z_grid = np.linspace(-2.0, 2.5, 46)
        for z in z_grid:
            ks_z = k_gmr_arr + pos_drift_arr + float(z) * se_gmr_arr
            kf_z = vals["k_std"] + float(z) * se_std_arr
            roc_rows.append({
                "family": family,
                "k_true": k,
                "S": S,
                "R": R,
                "z": float(z),
                "safe_flag_rate": float(np.mean(ks_z >= 0.7)),
                "fisher_flag_rate": float(np.mean(kf_z >= 0.7)),
            })
        roc_raw = (family, k, k_gmr_arr + pos_drift_arr, se_gmr_arr, vals["k_std"], se_std_arr)
    return rows, roc_rows, roc_raw


def _eight_schools_exact_and_sim(seed: int = 45001) -> tuple[list[dict], dict]:
    """
    Model 1: Rubin (1981) Eight Schools Hierarchical Model using STANDARD NORMALIZED PSIS-LOO
    (matching Stan's loo package: logsumexp(log(w_tilde) + ll_i) - logsumexp(log(w_tilde)), M11).
    """
    y_std = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    s_std = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

    y_inf = y_std.copy()
    s_inf = s_std.copy()
    y_inf[0] = 48.0
    s_inf[0] = 9.0

    def exact_loo_elpd(y: np.ndarray, s: np.ndarray):
        u_nodes, u_w = np.polynomial.legendre.leggauss(160)
        u = 0.25 * math.pi * (u_nodes + 1.0)
        du = 0.25 * math.pi * u_w
        tau = 5.0 * np.tan(u)
        mu_nodes, mu_w = np.polynomial.legendre.leggauss(200)
        mu = 10.0 + 40.0 * mu_nodes
        dmu = 40.0 * mu_w

        MU, TAU = np.meshgrid(mu, tau, indexing="ij")
        W2D = np.outer(dmu, (2.0 / math.pi) * du)
        lp_mu = -0.5 * np.log(2.0 * math.pi * 25.0) - 0.5 * (MU / 5.0) ** 2

        v = s[:, None, None] ** 2 + TAU[None, :, :] ** 2
        ll_schools = -0.5 * np.log(2.0 * math.pi * v) - 0.5 * ((y[:, None, None] - MU[None, :, :]) ** 2) / v
        ll_total = np.sum(ll_schools, axis=0)

        log_int_all = lp_mu + ll_total + np.log(W2D)
        log_z_all = float(logsumexp(log_int_all))

        elpd_exact = np.empty(len(y))
        for i in range(len(y)):
            log_int_minus_i = lp_mu + (ll_total - ll_schools[i]) + np.log(W2D)
            elpd_exact[i] = log_z_all - float(logsumexp(log_int_minus_i))

        post_probs = np.exp(log_int_all - log_z_all).ravel()
        post_probs /= np.sum(post_probs)
        return log_z_all, elpd_exact, (MU.ravel(), TAU.ravel(), post_probs)

    def normalized_loo(wt: np.ndarray, ll_i: np.ndarray) -> float:
        """Standard normalized PSIS-LOO matching Stan loo::E_loo / loo.R."""
        lw = np.log(np.maximum(wt, 1e-300))
        return float(logsumexp(lw + ll_i) - logsumexp(lw))

    rng = np.random.default_rng(seed)
    rows = []
    summary = {}
    methods = ["raw", "tis", "psis", "psis_uncap", "hz_uncap", "hz_gated", "hz_cap", "hz_ana"]

    for label, y, s in [("EightSchools_Standard", y_std, s_std), ("EightSchools_HighLeverage", y_inf, s_inf)]:
        _, elpd_ex, (mu_grid, tau_grid, post_probs) = exact_loo_elpd(y, s)
        cdf = np.cumsum(post_probs)
        cdf[-1] = 1.0
        n_grid = len(mu_grid)

        for S in [2000, 10000]:
            R = 300 if S == 2000 else 200
            errs = {m: np.empty((R, 8)) for m in methods}
            k_std_all = np.empty((R, 8))
            k_safe_all = np.empty((R, 8))
            M = psis_tail_length(S)

            for r in range(R):
                u_draw = rng.random(S)
                idx_g = np.minimum(np.searchsorted(cdf, u_draw), n_grid - 1)
                mu_s = mu_grid[idx_g]
                tau_s = tau_grid[idx_g]

                for i in range(8):
                    prec_post = 1.0 / (s[i] ** 2) + 1.0 / (tau_s ** 2)
                    v_post = 1.0 / prec_post
                    m_post = v_post * (y[i] / (s[i] ** 2) + mu_s / (tau_s ** 2))
                    theta_i = m_post + np.sqrt(v_post) * rng.standard_normal(S)

                    ll_i = -0.5 * math.log(2.0 * math.pi * s[i] * s[i]) - 0.5 * ((y[i] - theta_i) / s[i]) ** 2
                    log_w = -ll_i
                    c_shift = float(np.max(log_w))
                    w = np.exp(np.clip(log_w - c_shift, -700.0, 0.0))

                    w_tis = tis_smooth(w)
                    ws_cap, _, _ = psis_smooth(w, M=M, truncate_max=True)
                    ws_uncap, _, _ = psis_smooth(w, M=M, truncate_max=False)
                    ws_hz_uncap, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=False)
                    ws_hz_gated, _, _, _, _ = hz_psis_gated_smooth(w, M=M, mode="se_reg")
                    ws_hz_cap, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=True)
                    ws_hz_ana, _, _, _ = hz_psis_smooth(w, M=M, mode="analytic", truncate_max=False)

                    w_map = {
                        "raw": w,
                        "tis": w_tis,
                        "psis": ws_cap,
                        "psis_uncap": ws_uncap,
                        "hz_uncap": ws_hz_uncap,
                        "hz_gated": ws_hz_gated,
                        "hz_cap": ws_hz_cap,
                        "hz_ana": ws_hz_ana,
                    }
                    for m, wt in w_map.items():
                        errs[m][r, i] = normalized_loo(wt, ll_i) - elpd_ex[i]

                    diag = khat_second_order_diagnostic(w, M=M, z_alpha=1.0)
                    k_std_all[r, i] = diag["k_std"]
                    k_safe_all[r, i] = diag["k_safe"]

            def _make_row(school_lbl: str, elpd_val: float, e_dict: dict[str, np.ndarray], ks: np.ndarray, ksa: np.ndarray) -> dict:
                row = {
                    "model": label,
                    "school": school_lbl,
                    "S": S,
                    "R": R,
                    "elpd_exact": elpd_val,
                }
                for m in methods:
                    a = e_dict[m]
                    row[f"{m}_bias"] = float(np.mean(a))
                    row[f"{m}_bias_se"] = float(np.std(a, ddof=1) / math.sqrt(R))
                    row[f"{m}_rmse"] = float(np.sqrt(np.mean(a * a)))
                for m in ["tis", "psis_uncap", "hz_uncap", "hz_gated", "hz_cap", "hz_ana"]:
                    rdiff, rse = _paired_rmse_diff_se(e_dict[m], e_dict["psis"])
                    row[f"{m}_rmse_diff_vs_psis"] = rdiff
                    row[f"{m}_rmse_diff_se"] = rse
                row["k_std_mean"] = float(np.mean(ks))
                row["k_safe_mean"] = float(np.mean(ksa))
                row["prob_kstd_ge_07"] = float(np.mean(ks >= 0.7))
                row["prob_kstd_ge_10"] = float(np.mean(ks >= 1.0))
                row["prob_ksafe_ge_07"] = float(np.mean(ksa >= 0.7))
                return row

            for i in range(8):
                rows.append(_make_row(
                    f"School_{i+1}",
                    float(elpd_ex[i]),
                    {m: errs[m][:, i] for m in methods},
                    k_std_all[:, i],
                    k_safe_all[:, i],
                ))

            tot_dict = {m: np.sum(errs[m], axis=1) for m in methods}
            tot_row = _make_row(
                "TOTAL_ELPD",
                float(np.sum(elpd_ex)),
                tot_dict,
                np.max(k_std_all, axis=1),
                np.max(k_safe_all, axis=1),
            )
            rows.append(tot_row)
            summary[f"{label}_S{S}"] = {
                "school1_tis_rmse": float(np.sqrt(np.mean(errs["tis"][:, 0] ** 2))),
                "school1_psis_rmse": float(np.sqrt(np.mean(errs["psis"][:, 0] ** 2))),
                "school1_psis_uncap_rmse": float(np.sqrt(np.mean(errs["psis_uncap"][:, 0] ** 2))),
                "school1_hz_uncap_rmse": float(np.sqrt(np.mean(errs["hz_uncap"][:, 0] ** 2))),
                "school1_hz_gated_rmse": float(np.sqrt(np.mean(errs["hz_gated"][:, 0] ** 2))),
                "school1_hz_ana_rmse": float(np.sqrt(np.mean(errs["hz_ana"][:, 0] ** 2))),
                "school1_raw_rmse": float(np.sqrt(np.mean(errs["raw"][:, 0] ** 2))),
                "total_tis_rmse": tot_row["tis_rmse"],
                "total_psis_rmse": tot_row["psis_rmse"],
                "total_psis_uncap_rmse": tot_row["psis_uncap_rmse"],
                "total_hz_uncap_rmse": tot_row["hz_uncap_rmse"],
                "total_hz_gated_rmse": tot_row["hz_gated_rmse"],
                "total_hz_cap_rmse": tot_row["hz_cap_rmse"],
                "total_hz_ana_rmse": tot_row["hz_ana_rmse"],
                "total_raw_rmse": tot_row["raw_rmse"],
                "total_hz_uncap_diff_se": tot_row["hz_uncap_rmse_diff_se"],
                "total_hz_gated_diff_se": tot_row["hz_gated_rmse_diff_se"],
                "total_hz_ana_diff_se": tot_row["hz_ana_rmse_diff_se"],
            }
    return rows, summary


def _logistic_and_radon_polishing(seed: int = 45002) -> list[dict]:
    """
    Model 2: Simulated Bayesian Logistic Regression (d = 6, N = 80, N(0, 2.5^2 I) prior)
             polished from (a) Diagonal inverse-Hessian at MAP and (b) Under-dispersed
             Laplace proposal (covariance 0.85^2 H^-1). Reports both finite-threshold pilot
             k_hat and exact asymptotic moment-cutoff index k_0 = 1 - lambda_min(C) / v (M12).
    Model 3: Simulated Multilevel Radon-Style Hierarchical Model (J = 20 groups, d = 22:
             mu, log_tau, and 20 heavy-tailed t_4 county intercepts) with consistent unclipped
             target density (M12), proper empirical delta-method reference SE (M13), and paired SEs.
    """
    rng_data = np.random.default_rng(202612)
    results = []
    methods = ["Raw_IS", "TIS", "PSIS", "PSIS_Uncapped", "HZ_PSIS_Reg", "HZ_PSIS_Gated", "HZ_PSIS_Capped", "HZ_PSIS_Analytic"]

    # ---- Model 2: Simulated Bayesian Logistic Regression (d = 6, N = 80) ----
    N_lr, d_lr = 80, 6
    X = np.column_stack([np.ones(N_lr), rng_data.standard_normal((N_lr, d_lr - 1))])
    X[:, 2] = 0.75 * X[:, 1] + math.sqrt(1.0 - 0.75 ** 2) * X[:, 2]
    X[0, 1:] = [3.0, -2.5, 2.0, -1.5, 1.5]
    X[1, 1:] = [-2.8, 2.4, -1.8, 1.5, -1.5]
    beta_true = np.array([-0.3, 1.1, -0.9, 0.6, -0.4, 0.3])
    y_lr = (rng_data.random(N_lr) < expit(X @ beta_true)).astype(np.float64)
    y_lr[0] = 1.0 - y_lr[0]
    y_lr[1] = 1.0 - y_lr[1]
    prior_sd = 2.5
    prior_var = prior_sd * prior_sd

    def lr_log_post(beta: np.ndarray) -> np.ndarray:
        eta = beta @ X.T
        ll = np.sum(y_lr[None, :] * eta - np.logaddexp(0.0, eta), axis=1)
        lp = -0.5 * d_lr * math.log(2.0 * math.pi * prior_var) - 0.5 * np.sum(beta * beta, axis=1) / prior_var
        return ll + lp

    opt = minimize(lambda b: -float(lr_log_post(b[None, :])[0]), np.zeros(d_lr), method="BFGS")
    b_map = opt.x
    p_map = expit(X @ b_map)
    H_lr = X.T @ ((p_map * (1.0 - p_map))[:, None] * X) + np.eye(d_lr) / prior_var
    cov_lap = np.linalg.inv(H_lr)
    L_lap = np.linalg.cholesky(cov_lap)
    cov_diag = np.diag(1.0 / np.diag(H_lr))
    L_diag = np.linalg.cholesky(cov_diag)

    # High-budget defensive multivariate Student-t_3 reference (S_ref = 400,000)
    rng_ref = np.random.default_rng(seed + 100)
    S_ref = 400000
    nu_ref = 3.0
    scale_ref = 1.35 * L_lap
    logdet_ref = 2.0 * float(np.sum(np.log(np.diag(scale_ref))))
    chi2_draws = rng_ref.chisquare(nu_ref, size=S_ref)
    z_norm = rng_ref.standard_normal((S_ref, d_lr))
    b_ref = b_map[None, :] + (z_norm @ scale_ref.T) / np.sqrt(chi2_draws[:, None] / nu_ref)
    diff_ref = np.linalg.solve(scale_ref, (b_ref - b_map[None, :]).T)
    quad_ref = np.sum(diff_ref * diff_ref, axis=0)
    log_q_ref = (
        gammaln(0.5 * (nu_ref + d_lr)) - gammaln(0.5 * nu_ref)
        - 0.5 * d_lr * math.log(nu_ref * math.pi) - 0.5 * logdet_ref
        - 0.5 * (nu_ref + d_lr) * np.log1p(quad_ref / nu_ref)
    )
    log_w_ref = lr_log_post(b_ref) - log_q_ref
    log_z_lr_ref = float(logsumexp(log_w_ref) - math.log(S_ref))
    w_norm_ref = np.exp(log_w_ref - logsumexp(log_w_ref))
    beta1_lr_ref = float(np.dot(w_norm_ref, b_ref[:, 1]))
    se_logz_ref = _empirical_logz_ref_se(w_norm_ref)

    rng_sim = np.random.default_rng(seed + 200)
    for prop_name, cov_prop, L_prop in [
        ("LogReg_DiagHess_Polishing", cov_diag, L_diag),
        ("LogReg_Laplace_085sd", (0.85 ** 2) * cov_lap, 0.85 * L_lap),
    ]:
        # Exact theoretical asymptotic moment-cutoff index k_0 = 1 - lambda_min(C) / v (M12)
        lam_min = float(np.min(np.linalg.eigvalsh(cov_prop)))
        k0_asym = 1.0 - lam_min / prior_var

        logdet_p = 2.0 * float(np.sum(np.log(np.diag(L_prop))))
        # Finite-threshold pilot shape estimate on top 1,000 of 200,000 draws
        z_pil = rng_sim.standard_normal((200000, d_lr))
        b_pil = b_map[None, :] + z_pil @ L_prop.T
        log_q_pil = -0.5 * d_lr * math.log(2.0 * math.pi) - 0.5 * logdet_p - 0.5 * np.sum(z_pil * z_pil, axis=1)
        lw_pil = lr_log_post(b_pil) - log_q_pil
        lw_pil_s = np.sort(lw_pil)
        w_pil = np.exp(lw_pil_s - lw_pil_s[-1001])
        k_pilot, _ = gpdfit_zhang_stephens(w_pil[-1000:] - 1.0, wip=False)

        for S in [2000, 10000]:
            R = 300 if S == 2000 else 150
            M = psis_tail_length(S)
            e_lz = {m: np.empty(R) for m in methods}
            e_b1 = {m: np.empty(R) for m in methods}
            k_std_arr = np.empty(R)
            k_2nd_arr = np.empty(R)
            k_safe_arr = np.empty(R)

            for r in range(R):
                z = rng_sim.standard_normal((S, d_lr))
                b = b_map[None, :] + z @ L_prop.T
                log_q = -0.5 * d_lr * math.log(2.0 * math.pi) - 0.5 * logdet_p - 0.5 * np.sum(z * z, axis=1)
                lw = lr_log_post(b) - log_q
                c_sh = float(np.max(lw) - 30.0)
                w = np.exp(np.clip(lw - c_sh, -500.0, 500.0))

                w_tis = tis_smooth(w)
                ws_psis, _, _ = psis_smooth(w, M=M, truncate_max=True)
                ws_pu, _, _ = psis_smooth(w, M=M, truncate_max=False)
                ws_hz, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=False)
                ws_hzg, _, _, _, _ = hz_psis_gated_smooth(w, M=M, mode="se_reg")
                ws_hzc, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=True)
                ws_hza, _, _, _ = hz_psis_smooth(w, M=M, mode="analytic", truncate_max=False)

                diag = khat_second_order_diagnostic(w, M=M, z_alpha=1.0)
                k_std_arr[r] = diag["k_std"]
                k_2nd_arr[r] = diag["k_2nd"]
                k_safe_arr[r] = diag["k_safe"]

                w_map = {
                    "Raw_IS": w,
                    "TIS": w_tis,
                    "PSIS": ws_psis,
                    "PSIS_Uncapped": ws_pu,
                    "HZ_PSIS_Reg": ws_hz,
                    "HZ_PSIS_Gated": ws_hzg,
                    "HZ_PSIS_Capped": ws_hzc,
                    "HZ_PSIS_Analytic": ws_hza,
                }
                for m, ww in w_map.items():
                    e_lz[m][r] = (c_sh + math.log(float(np.mean(ww)))) - log_z_lr_ref
                    e_b1[m][r] = float(np.dot(ww, b[:, 1]) / np.sum(ww)) - beta1_lr_ref

            for m in methods:
                p_bias_diff = float(np.mean(e_lz[m] - e_lz["PSIS"]))
                p_bias_diff_se = float(np.std(e_lz[m] - e_lz["PSIS"], ddof=1) / math.sqrt(R))
                p_rmse_diff, p_rmse_se_cond, p_rmse_se_ref, p_rmse_se_comb = _paired_rmse_diff_se_with_ref(
                    e_lz[m], e_lz["PSIS"], se_logz_ref
                )
                results.append({
                    "task": prop_name,
                    "d": d_lr,
                    "S": S,
                    "R": R,
                    "method": m,
                    "k_ref_pilot": float(k_pilot),
                    "k0_asymptotic": float(k0_asym),
                    "ref_se_logz": se_logz_ref,
                    "logz_bias": float(np.mean(e_lz[m])),
                    "logz_bias_mc_se": float(np.std(e_lz[m], ddof=1) / math.sqrt(R)),
                    "logz_rmse": float(np.sqrt(np.mean(e_lz[m] ** 2))),
                    "paired_bias_diff_vs_psis": p_bias_diff,
                    "paired_bias_diff_se": p_bias_diff_se,
                    "paired_rmse_diff_vs_psis": p_rmse_diff,
                    "paired_rmse_diff_se_cond": p_rmse_se_cond,
                    "paired_rmse_diff_ref_se": p_rmse_se_ref,
                    "paired_rmse_diff_se": p_rmse_se_comb,
                    "param_bias": float(np.mean(e_b1[m])),
                    "param_rmse": float(np.sqrt(np.mean(e_b1[m] ** 2))),
                    "k_std_mean": float(np.mean(k_std_arr)),
                    "k_2nd_mean": float(np.mean(k_2nd_arr)),
                    "k_safe_mean": float(np.mean(k_safe_arr)),
                    "prob_kstd_ge_07": float(np.mean(k_std_arr >= 0.7)),
                    "prob_ksafe_ge_07": float(np.mean(k_safe_arr >= 0.7)),
                })

    # ---- Model 3: Simulated Multilevel Radon-Style Hierarchical Model (J = 20, d = 22) ----
    J = 20
    d_rad = J + 2
    n_j = rng_data.integers(2, 12, size=J)
    sigma_y = 0.75
    se_j = sigma_y / np.sqrt(n_j)
    alpha_true = 1.4 + 0.45 * rng_data.standard_t(4.0, size=J)
    alpha_true[0] = 2.95
    alpha_true[1] = 2.65
    y_bar = alpha_true + se_j * rng_data.standard_normal(J)
    nu_re = 4.0

    def radon_log_post(theta: np.ndarray) -> np.ndarray:
        """
        Exact unclipped hierarchical target density (M12 fix: no asymmetric clipping of log_tau).
        theta[:, 0] = mu, theta[:, 1] = log_tau, theta[:, 2:] = alpha (S, J).
        """
        mu = theta[:, 0]
        lt = theta[:, 1]
        alpha = theta[:, 2:]
        ll = np.sum(
            -0.5 * np.log(2.0 * math.pi * se_j[None, :] ** 2)
            - 0.5 * ((y_bar[None, :] - alpha) / se_j[None, :]) ** 2,
            axis=1,
        )
        # Compute log1p(((alpha - mu) * exp(-lt))^2 / nu_re) stably without clipping lt
        # Using log(1 + exp(2*(log|alpha-mu| - lt) - log(nu_re))) via logaddexp
        abs_diff = np.abs(alpha - mu[:, None])
        log_z2 = np.where(
            abs_diff > 0.0,
            2.0 * (np.log(np.maximum(abs_diff, 1e-300)) - lt[:, None]) - math.log(nu_re),
            -np.inf,
        )
        lp_a = np.sum(
            gammaln(0.5 * (nu_re + 1.0)) - gammaln(0.5 * nu_re)
            - 0.5 * math.log(nu_re * math.pi) - lt[:, None]
            - 0.5 * (nu_re + 1.0) * np.logaddexp(0.0, log_z2),
            axis=1,
        )
        lp_mu = -0.5 * math.log(2.0 * math.pi) - 0.5 * ((mu - 1.4) ** 2)
        lp_lt = -0.5 * math.log(2.0 * math.pi * 0.25) - 0.5 * ((lt + 0.3) / 0.5) ** 2
        return ll + lp_a + lp_mu + lp_lt

    x0 = np.concatenate([[float(np.mean(y_bar)), -0.3], y_bar])
    opt_r = minimize(lambda v: -float(radon_log_post(v[None, :])[0]), x0, method="BFGS")
    th_map = opt_r.x
    eps_h = 1e-4
    H_rad = np.zeros((d_rad, d_rad))
    f0 = -float(radon_log_post(th_map[None, :])[0])
    for i in range(d_rad):
        ei = np.zeros(d_rad); ei[i] = eps_h
        fp = -float(radon_log_post((th_map + ei)[None, :])[0])
        fm = -float(radon_log_post((th_map - ei)[None, :])[0])
        H_rad[i, i] = (fp - 2.0 * f0 + fm) / (eps_h * eps_h)
        for j in range(i + 1, d_rad):
            ej = np.zeros(d_rad); ej[j] = eps_h
            fpp = -float(radon_log_post((th_map + ei + ej)[None, :])[0])
            fpm = -float(radon_log_post((th_map + ei - ej)[None, :])[0])
            fmp = -float(radon_log_post((th_map - ei + ej)[None, :])[0])
            fmm = -float(radon_log_post((th_map - ei - ej)[None, :])[0])
            hij = (fpp - fpm - fmp + fmm) / (4.0 * eps_h * eps_h)
            H_rad[i, j] = hij
            H_rad[j, i] = hij
    eigvals, eigvecs = np.linalg.eigh(H_rad)
    eigvals = np.maximum(eigvals, 1e-3)
    cov_rad = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    L_rad = np.linalg.cholesky(cov_rad)

    # Exact reference via S_ref = 500,000 defensive multivariate Student-t_4 proposal
    S_ref_r = 500000
    nu_ref_r = 4.0
    scale_rad_ref = 1.25 * L_rad
    logdet_rad_ref = 2.0 * float(np.sum(np.log(np.diag(scale_rad_ref))))
    chi2_r = rng_ref.chisquare(nu_ref_r, size=S_ref_r)
    z_r = rng_ref.standard_normal((S_ref_r, d_rad))
    th_ref = th_map[None, :] + (z_r @ scale_rad_ref.T) / np.sqrt(chi2_r[:, None] / nu_ref_r)
    diff_r = np.linalg.solve(scale_rad_ref, (th_ref - th_map[None, :]).T)
    quad_r = np.sum(diff_r * diff_r, axis=0)
    log_q_rad_ref = (
        gammaln(0.5 * (nu_ref_r + d_rad)) - gammaln(0.5 * nu_ref_r)
        - 0.5 * d_rad * math.log(nu_ref_r * math.pi) - 0.5 * logdet_rad_ref
        - 0.5 * (nu_ref_r + d_rad) * np.log1p(quad_r / nu_ref_r)
    )
    lw_rad_ref = radon_log_post(th_ref) - log_q_rad_ref
    log_z_rad_ref = float(logsumexp(lw_rad_ref) - math.log(S_ref_r))
    w_rad_norm = np.exp(lw_rad_ref - logsumexp(lw_rad_ref))
    mu_rad_ref = float(np.dot(w_rad_norm, th_ref[:, 0]))
    se_logz_rad = _empirical_logz_ref_se(w_rad_norm)

    # Finite-threshold pilot shape for Laplace Gaussian proposal on simulated Radon t_4 model
    logdet_rad = 2.0 * float(np.sum(np.log(np.diag(L_rad))))
    z_pil = rng_sim.standard_normal((200000, d_rad))
    th_pil = th_map[None, :] + z_pil @ L_rad.T
    lq_pil = -0.5 * d_rad * math.log(2.0 * math.pi) - 0.5 * logdet_rad - 0.5 * np.sum(z_pil * z_pil, axis=1)
    lw_pil = radon_log_post(th_pil) - lq_pil
    lw_pil_s = np.sort(lw_pil)
    w_pil = np.exp(np.clip(lw_pil_s - lw_pil_s[-1001], -500.0, 500.0))
    k_rad_pilot, _ = gpdfit_zhang_stephens(w_pil[-1000:] - 1.0, wip=False)

    for S in [2000, 10000]:
        R = 300 if S == 2000 else 150
        M = psis_tail_length(S)
        e_lz = {m: np.empty(R) for m in methods}
        e_mu = {m: np.empty(R) for m in methods}
        k_std_arr = np.empty(R)
        k_2nd_arr = np.empty(R)
        k_safe_arr = np.empty(R)

        for r in range(R):
            z = rng_sim.standard_normal((S, d_rad))
            th = th_map[None, :] + z @ L_rad.T
            lq = -0.5 * d_rad * math.log(2.0 * math.pi) - 0.5 * logdet_rad - 0.5 * np.sum(z * z, axis=1)
            lw = radon_log_post(th) - lq
            c_sh = float(np.max(lw) - 30.0)
            w = np.exp(np.clip(lw - c_sh, -500.0, 500.0))

            w_tis = tis_smooth(w)
            ws_psis, _, _ = psis_smooth(w, M=M, truncate_max=True)
            ws_pu, _, _ = psis_smooth(w, M=M, truncate_max=False)
            ws_hz, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=False)
            ws_hzg, _, _, _, _ = hz_psis_gated_smooth(w, M=M, mode="se_reg")
            ws_hzc, _, _, _ = hz_psis_smooth(w, M=M, mode="se_reg", truncate_max=True)
            ws_hza, _, _, _ = hz_psis_smooth(w, M=M, mode="analytic", truncate_max=False)

            diag = khat_second_order_diagnostic(w, M=M, z_alpha=1.0)
            k_std_arr[r] = diag["k_std"]
            k_2nd_arr[r] = diag["k_2nd"]
            k_safe_arr[r] = diag["k_safe"]

            w_map = {
                "Raw_IS": w,
                "TIS": w_tis,
                "PSIS": ws_psis,
                "PSIS_Uncapped": ws_pu,
                "HZ_PSIS_Reg": ws_hz,
                "HZ_PSIS_Gated": ws_hzg,
                "HZ_PSIS_Capped": ws_hzc,
                "HZ_PSIS_Analytic": ws_hza,
            }
            for m, ww in w_map.items():
                e_lz[m][r] = (c_sh + math.log(float(np.mean(ww)))) - log_z_rad_ref
                e_mu[m][r] = float(np.dot(ww, th[:, 0]) / np.sum(ww)) - mu_rad_ref

        for m in methods:
            p_bias_diff = float(np.mean(e_lz[m] - e_lz["PSIS"]))
            p_bias_diff_se = float(np.std(e_lz[m] - e_lz["PSIS"], ddof=1) / math.sqrt(R))
            p_rmse_diff, p_rmse_se_cond, p_rmse_se_ref, p_rmse_se_comb = _paired_rmse_diff_se_with_ref(
                e_lz[m], e_lz["PSIS"], se_logz_rad
            )
            results.append({
                "task": "Radon_Sim_Hierarchical_t4_Laplace",
                "d": d_rad,
                "S": S,
                "R": R,
                "method": m,
                "k_ref_pilot": float(k_rad_pilot),
                "k0_asymptotic": float("nan"),  # Infinite asymptotic variance along mu tube (M12)
                "ref_se_logz": se_logz_rad,
                "logz_bias": float(np.mean(e_lz[m])),
                "logz_bias_mc_se": float(np.std(e_lz[m], ddof=1) / math.sqrt(R)),
                "logz_rmse": float(np.sqrt(np.mean(e_lz[m] ** 2))),
                "paired_bias_diff_vs_psis": p_bias_diff,
                "paired_bias_diff_se": p_bias_diff_se,
                "paired_rmse_diff_vs_psis": p_rmse_diff,
                "paired_rmse_diff_se_cond": p_rmse_se_cond,
                "paired_rmse_diff_ref_se": p_rmse_se_ref,
                "paired_rmse_diff_se": p_rmse_se_comb,
                "param_bias": float(np.mean(e_mu[m])),
                "param_rmse": float(np.sqrt(np.mean(e_mu[m] ** 2))),
                "k_std_mean": float(np.mean(k_std_arr)),
                "k_2nd_mean": float(np.mean(k_2nd_arr)),
                "k_safe_mean": float(np.mean(k_safe_arr)),
                "prob_kstd_ge_07": float(np.mean(k_std_arr >= 0.7)),
                "prob_ksafe_ge_07": float(np.mean(k_safe_arr >= 0.7)),
            })

    return results


def _compute_roc_bootstrap_summary(
    roc_raw_map: dict[tuple[str, float], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_boot: int = 2000,
    seed: int = 49001,
) -> list[dict]:
    """
    Paired bootstrap SEs for matched-false-alarm ROC differences (Fisher - Composite)
    including calibration-sample uncertainty and linear interpolation (A6).
    Covers both k=0.50 -> {0.70, 0.80} and near-boundary k=0.65 -> 0.75 at S=10,000.
    """
    z_grid = np.linspace(-2.0, 2.5, 46)
    rng = np.random.default_rng(seed)

    def _interp_fs(base_c: np.ndarray, se_c: np.ndarray, base_e: np.ndarray, se_e: np.ndarray, fa_t: float) -> float:
        fa = np.mean(base_c[:, None] + z_grid[None, :] * se_c[:, None] >= 0.7, axis=0)
        fs = 1.0 - np.mean(base_e[:, None] + z_grid[None, :] * se_e[:, None] >= 0.7, axis=0)
        order = np.argsort(fa)
        return float(np.interp(fa_t, fa[order], fs[order]))

    summary_rows = []
    specs = [
        (0.50, [0.70, 0.80], [0.01, 0.05, 0.10]),
        (0.65, [0.75], [0.05, 0.10]),
    ]
    for cal_k, ev_ks, fas in specs:
        for fam in ["Pareto", "Gaussian", "StudentT"]:
            cal_s, cal_ses, cal_f, cal_sef = roc_raw_map[(fam, cal_k)]
            R_c = len(cal_s)
            for ev_k in ev_ks:
                ev_s, ev_ses, ev_f, ev_sef = roc_raw_map[(fam, ev_k)]
                R_e = len(ev_s)
                for fa_t in fas:
                    fs_safe = _interp_fs(cal_s, cal_ses, ev_s, ev_ses, fa_t)
                    fs_fish = _interp_fs(cal_f, cal_sef, ev_f, ev_sef, fa_t)
                    diff = fs_fish - fs_safe
                    diffs_b = np.empty(n_boot)
                    for b in range(n_boot):
                        ic = rng.integers(0, R_c, size=R_c)
                        ie = rng.integers(0, R_e, size=R_e)
                        b_safe = _interp_fs(cal_s[ic], cal_ses[ic], ev_s[ie], ev_ses[ie], fa_t)
                        b_fish = _interp_fs(cal_f[ic], cal_sef[ic], ev_f[ie], ev_sef[ie], fa_t)
                        diffs_b[b] = b_fish - b_safe
                    se_b = float(np.std(diffs_b, ddof=1))
                    summary_rows.append({
                        "family": fam,
                        "k_cal": cal_k,
                        "k_eval": ev_k,
                        "target_fa": fa_t,
                        "fisher_fs": fs_fish,
                        "safe_fs": fs_safe,
                        "diff_fisher_minus_safe": diff,
                        "boot_se": se_b,
                        "n_boot": n_boot,
                    })
    return summary_rows


def run_exp4(executor: ProcessPoolExecutor) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict], dict]:
    print("[Exp 4] Second-order k_hat diagnostics (+ Fisher ROC bootstrap) & Bayesian benchmarks...")
    diag_tasks = []
    seed = 41000
    for fam in ["Pareto", "Gaussian", "StudentT"]:
        for k in [0.40, 0.50, 0.65, 0.70, 0.75, 0.80, 0.90]:
            for S in [2000, 10000, 50000]:
                if k in (0.65, 0.75) and S != 10000:
                    continue
                seed += 1
                R = 1000 if S <= 10000 else 500
                diag_tasks.append((fam, k, S, R, seed))
    nested = list(executor.map(_exp4_diag_worker, diag_tasks))
    diag_rows = [r for sub, _, _ in nested for r in sub]
    roc_rows = [r for _, sub, _ in nested for r in sub]
    roc_raw_map = {}
    for _, _, raw_item in nested:
        if raw_item is not None:
            fam, kv, ks_b, se_g, k_st, se_st = raw_item
            roc_raw_map[(fam, kv)] = (ks_b, se_g, k_st, se_st)
    roc_summary = _compute_roc_bootstrap_summary(roc_raw_map)
    write_csv(RESULTS_DIR / "exp4_second_order_diagnostics.csv", diag_rows)
    write_csv(RESULTS_DIR / "exp4_diag_roc.csv", roc_rows)
    write_csv(RESULTS_DIR / "exp4_diag_roc_summary.csv", roc_summary)

    es_rows, es_summary = _eight_schools_exact_and_sim(seed=45001)
    write_csv(RESULTS_DIR / "exp4_eight_schools_loo.csv", es_rows)

    bayes_rows = _logistic_and_radon_polishing(seed=45002)
    write_csv(RESULTS_DIR / "exp4_real_bayesian.csv", bayes_rows)
    return diag_rows, roc_rows, roc_summary, es_rows, bayes_rows, es_summary


def _read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _coerce_csv_value(val: str):
    """Best-effort typed coercion for CSV fallback when summary_metrics.json does not yet exist."""
    s = val.strip()
    if s == "" or s.lower() in ("nan", "inf", "-inf", "+inf", "none", "null"):
        return None
    try:
        iv = int(s)
        if str(iv) == s:
            return iv
    except ValueError:
        pass
    try:
        fv = float(s)
        return fv if math.isfinite(fv) else None
    except ValueError:
        return val


def _read_typed_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [{k: _coerce_csv_value(v) for k, v in r.items()} for r in _read_csv_rows(path)]


def _load_existing_summary(summary_path: Path) -> dict:
    """Load an existing summary_metrics.json strictly (preserving native JSON types and nulls)."""
    if not summary_path.exists():
        return {}
    def _reject_nonstandard(token: str):
        raise ValueError(f"Non-standard JSON token in {summary_path}: {token}")
    return json.loads(summary_path.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)


def merge_and_write_summary(
    summary_path: Path,
    run_set: set[str],
    updates: dict,
    results_dir: Path | None = None,
) -> dict:
    """
    Merge newly computed experiment summaries into existing summary_metrics.json so
    partial `--only` reruns preserve native JSON types, nulls, and nested summaries
    (such as `exp4_eight_schools_summary`) for every skipped experiment (Minor 6).
    """
    all_exps = {"exp1", "exp2", "exp3", "exp4"}
    if results_dir is None:
        results_dir = summary_path.parent

    base = _load_existing_summary(summary_path) if (run_set != all_exps and summary_path.exists()) else {}

    # Fallback only if summary_metrics.json did not previously exist for a skipped experiment
    if "exp1" not in run_set:
        if "exp1_rows" not in base:
            base["exp1_rows"] = len(_read_csv_rows(results_dir / "exp1_hurwitz_scaling.csv")) if (results_dir / "exp1_hurwitz_scaling.csv").exists() else 0
        if "exp1_mcancel_rows" not in base:
            base["exp1_mcancel_rows"] = len(_read_csv_rows(results_dir / "exp1_m_cancellation.csv")) if (results_dir / "exp1_m_cancellation.csv").exists() else 0
    if "exp2" not in run_set:
        if "exp2_phase_rows" not in base:
            base["exp2_phase_rows"] = len(_read_csv_rows(results_dir / "exp2_phase_boundary.csv")) if (results_dir / "exp2_phase_boundary.csv").exists() else 0
        if "exp2_oracle_concentration_points" not in base or "exp2_oracle_concentration_violations" not in base:
            e2_curve = _read_typed_csv_rows(results_dir / "exp2_tail_concentration.csv")
            base.setdefault("exp2_oracle_concentration_violations", sum(int(r["oracle_bound_violated"]) for r in e2_curve))
            base.setdefault("exp2_oracle_concentration_points", len(e2_curve))
        if "exp2_quantiles" not in base:
            base["exp2_quantiles"] = _read_typed_csv_rows(results_dir / "exp2_tail_quantiles.csv")
    if "exp3" not in run_set:
        if "exp3_rows" not in base:
            base["exp3_rows"] = len(_read_csv_rows(results_dir / "exp3_hz_psis_benchmark.csv")) if (results_dir / "exp3_hz_psis_benchmark.csv").exists() else 0
    if "exp4" not in run_set:
        if "exp4_diag_rows" not in base:
            base["exp4_diag_rows"] = len(_read_csv_rows(results_dir / "exp4_second_order_diagnostics.csv")) if (results_dir / "exp4_second_order_diagnostics.csv").exists() else 0
        if "exp4_roc_rows" not in base:
            base["exp4_roc_rows"] = len(_read_csv_rows(results_dir / "exp4_diag_roc.csv")) if (results_dir / "exp4_diag_roc.csv").exists() else 0
        if "exp4_roc_summary" not in base:
            base["exp4_roc_summary"] = _read_typed_csv_rows(results_dir / "exp4_diag_roc_summary.csv")
        if "exp4_eight_schools_summary" not in base:
            base["exp4_eight_schools_summary"] = {}
        if "exp4_real_bayesian" not in base:
            base["exp4_real_bayesian"] = _read_typed_csv_rows(results_dir / "exp4_real_bayesian.csv")

    base.update(updates)

    # Preserve canonical key ordering
    key_order = [
        "runtime_seconds",
        "n_workers",
        "exp1_rows",
        "exp1_mcancel_rows",
        "exp2_phase_rows",
        "exp2_oracle_concentration_violations",
        "exp2_oracle_concentration_points",
        "exp2_quantiles",
        "exp3_rows",
        "exp4_diag_rows",
        "exp4_roc_rows",
        "exp4_roc_summary",
        "exp4_eight_schools_summary",
        "exp4_real_bayesian",
    ]
    ordered = {k: base[k] for k in key_order if k in base}
    for k, v in base.items():
        if k not in ordered:
            ordered[k] = v

    sanitized = _sanitize_json(ordered)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(sanitized, f, indent=2, allow_nan=False)
    return sanitized


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paper 14 numerical verification suite.")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of {exp1,exp2,exp3,exp4} or 'all' (default).",
    )
    args = parser.parse_args()
    run_set = {"exp1", "exp2", "exp3", "exp4"} if args.only == "all" else {s.strip() for s in args.only.split(",")}

    t0 = time.perf_counter()
    print(f"Starting PSIS Hurwitz-zeta experiments ({sorted(run_set)}) using {N_WORKERS} workers...")
    updates: dict = {}
    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        if "exp1" in run_set:
            e1_scale, e1_mc = run_exp1(executor)
            updates["exp1_rows"] = len(e1_scale)
            updates["exp1_mcancel_rows"] = len(e1_mc)
        if "exp2" in run_set:
            e2_phase, e2_q, e2_curve = run_exp2(executor)
            updates["exp2_phase_rows"] = len(e2_phase)
            updates["exp2_oracle_concentration_violations"] = sum(int(r["oracle_bound_violated"]) for r in e2_curve)
            updates["exp2_oracle_lower_violations"] = sum(int(r["oracle_lower_bound_violated"]) for r in e2_curve)
            updates["exp2_oracle_two_sided_violations"] = sum(int(r["oracle_two_sided_violated"]) for r in e2_curve)
            updates["exp2_oracle_concentration_points"] = len(e2_curve)
            updates["exp2_quantiles"] = e2_q
        if "exp3" in run_set:
            e3_bench = run_exp3(executor)
            updates["exp3_rows"] = len(e3_bench)
        if "exp4" in run_set:
            e4_diag, e4_roc, e4_roc_sum, e4_es, e4_bayes, es_summary = run_exp4(executor)
            updates["exp4_diag_rows"] = len(e4_diag)
            updates["exp4_roc_rows"] = len(e4_roc)
            updates["exp4_roc_summary"] = e4_roc_sum
            updates["exp4_eight_schools_summary"] = es_summary
            updates["exp4_real_bayesian"] = e4_bayes

    elapsed = time.perf_counter() - t0
    updates["runtime_seconds"] = round(elapsed, 2)
    updates["n_workers"] = N_WORKERS
    merge_and_write_summary(RESULTS_DIR / "summary_metrics.json", run_set, updates, results_dir=RESULTS_DIR)
    print(f"All experiments completed cleanly in {elapsed:.1f}s! Outputs written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
