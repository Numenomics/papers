"""Diagnostics for Aegis-ABI: scale-equivariant PSIS, joint local (k-hat, ESS) certificates,
exact randomized discrete Global SBC, Summary-MMD, PSIS-LOO, and Kallioinen power-scaling.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.special import logsumexp
from scipy.stats import kstest, wasserstein_distance


def _gpdfit_zhang_stephens(x: np.ndarray) -> Tuple[float, float]:
    """Scale-equivariant Empirical Bayes GPD fit (Zhang & Stephens 2009; Vehtari et al. 2024).

    Assumes x are non-negative ascending tail exceedances above a cutoff.
    Normalizes x by x_max before fitting so the shape estimate k_hat is strictly
    scale-equivariant across arbitrary positive rescalings (e.g., 1e-14 to 1e14).

    Returns (k_hat, sigma_hat). If fewer than 5 strictly positive exceedances exist
    or the lower quartile exceedance is zero/non-finite, returns (inf, nan) to signal
    an indeterminate tail fit rather than silently returning k_hat = 0.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.size < 5 or not np.all(np.isfinite(x_arr)):
        return float("inf"), float("nan")

    x_sorted = np.sort(x_arr)
    x_max = float(x_sorted[-1])
    if not np.isfinite(x_max) or x_max <= 0.0:
        return float("inf"), float("nan")

    # Normalize by x_max -> dimensionless u in [0, 1] with u[-1] == 1.0
    u = x_sorted / x_max
    n = u.size

    # Require at least 5 strictly positive exceedances and positive lower quartile
    n_pos = int(np.sum(u > 0.0))
    q25_idx = max(0, int(n / 4 + 0.5) - 1)
    u_q25 = float(u[q25_idx])
    if n_pos < 5 or u_q25 <= 0.0:
        return float("inf"), float("nan")

    # All positive exceedances identical (degenerate constant positive tail)
    if float(u[-1] - u[0]) <= 1e-12:
        return float("inf"), float("nan")

    prior = 3.0
    m = 30 + int(np.sqrt(n))
    jj = np.arange(1, m + 1, dtype=np.float64)
    bs = 1.0 + (1.0 - np.sqrt(m / (jj - 0.5))) / (prior * u_q25)

    bu = np.outer(bs, u)
    valid = np.all(bu < 1.0 - 1e-12, axis=1) & (np.abs(bs) > 1e-12)
    if not np.any(valid):
        return float("inf"), float("nan")

    bs = bs[valid]
    bu = bu[valid]
    ks = np.mean(np.log1p(-bu), axis=1)
    safe_ks = np.where(np.abs(ks) < 1e-12, -1e-12, ks)
    ratio = -bs / safe_ks
    valid_r = (ratio > 0.0) & np.isfinite(ratio) & np.isfinite(ks)
    if not np.any(valid_r):
        return float("inf"), float("nan")

    bs = bs[valid_r]
    ks = ks[valid_r]
    ratio = ratio[valid_r]

    ll = n * (np.log(ratio) - ks - 1.0)
    w = np.exp(ll - logsumexp(ll))
    b_hat = float(np.sum(bs * w))
    if not np.isfinite(b_hat) or np.any(b_hat * u >= 1.0 - 1e-12):
        return float("inf"), float("nan")

    k_hat = float(np.mean(np.log1p(-b_hat * u)))
    sigma_u = float(-k_hat / b_hat) if abs(b_hat) > 1e-12 else float(np.mean(u))
    if not np.isfinite(k_hat) or not np.isfinite(sigma_u) or sigma_u <= 0.0:
        return float("inf"), float("nan")

    # Empirical Bayes shrinkage toward 0.5 (Vehtari et al. 2024)
    k_hat = (n * k_hat + 10.0 * 0.5) / (n + 10.0)
    sigma_hat = sigma_u * x_max
    return float(k_hat), float(sigma_hat)


def _gpd_icdf(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    """Inverse CDF of GPD(k, sigma)."""
    if abs(k) < 1e-8:
        return -sigma * np.log1p(-p)
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def psis_log_weights(log_weights: np.ndarray) -> Dict[str, Any]:
    """Compute shift-invariant, scale-equivariant PSIS diagnostics and weights.

    Handles every numerical edge case explicitly:
      - NaN or +inf log weights -> immediate status='nonfinite', k_hat=inf, ESS=0.
      - -inf log weights -> legitimate zero mass (w_m = 0), retained in the total
        proposal count M for log_z = logsumexp(lw_finite) - log(M) and ESS/M.
      - Fewer than 5 strictly positive tail exceedances (e.g., 4,095 zeros + one 20)
        -> status='indeterminate_sparse_tail', k_hat=inf, raw weights retained (no smoothing).
      - Extreme tail span (> 500 nats or lower-quartile relative excess <= 1e-200)
        -> status='extreme_tail_hill_fallback', Hill tail-index fallback, raw weights retained.
      - Always reports BOTH raw Kish ESS and smoothed ESS, plus max_raw_w and log_z.
    """
    lw = np.asarray(log_weights, dtype=np.float64).ravel()
    s_count = lw.size
    if s_count == 0:
        return {
            "status": "empty",
            "log_w_smooth": np.array([], dtype=np.float64),
            "w_smooth": np.array([], dtype=np.float64),
            "w_raw": np.array([], dtype=np.float64),
            "k_hat": float("inf"),
            "ess": 0.0,
            "ess_frac": 0.0,
            "ess_pct": 0.0,
            "raw_ess": 0.0,
            "raw_ess_frac": 0.0,
            "raw_ess_pct": 0.0,
            "max_raw_w": float("nan"),
            "log_z": float("-inf"),
            "n_finite": 0,
            "n_zero": 0,
        }

    # Distinguish NaN / +inf (invalid) from -inf (legitimate zero mass)
    has_nan = bool(np.any(np.isnan(lw)))
    has_posinf = bool(np.any(np.isposinf(lw)))
    if has_nan or has_posinf:
        return {
            "status": "nonfinite",
            "log_w_smooth": np.full(s_count, -np.inf, dtype=np.float64),
            "w_smooth": np.zeros(s_count, dtype=np.float64),
            "w_raw": np.zeros(s_count, dtype=np.float64),
            "k_hat": float("inf"),
            "ess": 0.0,
            "ess_frac": 0.0,
            "ess_pct": 0.0,
            "raw_ess": 0.0,
            "raw_ess_frac": 0.0,
            "raw_ess_pct": 0.0,
            "max_raw_w": float("nan"),
            "log_z": float("nan") if has_nan else float("inf"),
            "n_finite": int(np.sum(np.isfinite(lw))),
            "n_zero": int(np.sum(np.isneginf(lw))),
        }

    finite_mask = np.isfinite(lw)
    n_finite = int(np.sum(finite_mask))
    n_zero = s_count - n_finite

    if n_finite == 0:
        return {
            "status": "all_zero",
            "log_w_smooth": np.full(s_count, -np.inf, dtype=np.float64),
            "w_smooth": np.zeros(s_count, dtype=np.float64),
            "w_raw": np.zeros(s_count, dtype=np.float64),
            "k_hat": float("inf"),
            "ess": 0.0,
            "ess_frac": 0.0,
            "ess_pct": 0.0,
            "raw_ess": 0.0,
            "raw_ess_frac": 0.0,
            "raw_ess_pct": 0.0,
            "max_raw_w": 0.0,
            "log_z": float("-inf"),
            "n_finite": 0,
            "n_zero": s_count,
        }

    finite_idx = np.where(finite_mask)[0]
    lw_fin_orig = lw[finite_idx]
    lw_max = float(np.max(lw_fin_orig))
    lw_f = lw_fin_orig - lw_max

    # Exact raw log Z averaging over ALL s_count proposals (including -inf zero-mass draws)
    lse_f = float(logsumexp(lw_f))
    log_z = lw_max + lse_f - float(np.log(s_count))

    raw_log_w_f = lw_f - lse_f
    raw_w_f = np.exp(raw_log_w_f)
    raw_w = np.zeros(s_count, dtype=np.float64)
    raw_w[finite_idx] = raw_w_f
    raw_log_w = np.full(s_count, -np.inf, dtype=np.float64)
    raw_log_w[finite_idx] = raw_log_w_f
    raw_ess = float(1.0 / np.sum(raw_w_f**2))
    raw_ess_frac = raw_ess / float(s_count)
    max_raw_w = float(np.max(raw_w_f))

    def _pack(status: str, k_hat: float, lw_s_full: np.ndarray, w_s_full: np.ndarray, ess_s: float) -> Dict[str, Any]:
        return {
            "status": status,
            "log_w_smooth": lw_s_full,
            "w_smooth": w_s_full,
            "w_raw": raw_w,
            "k_hat": float(k_hat),
            "ess": float(ess_s),
            "ess_frac": float(ess_s) / float(s_count),
            "ess_pct": 100.0 * float(ess_s) / float(s_count),
            "raw_ess": raw_ess,
            "raw_ess_frac": raw_ess_frac,
            "raw_ess_pct": 100.0 * raw_ess_frac,
            "max_raw_w": max_raw_w,
            "log_z": float(log_z),
            "n_finite": n_finite,
            "n_zero": n_zero,
        }

    if n_finite < 10:
        return _pack("insufficient_finite", float("inf"), raw_log_w, raw_w, raw_ess)

    # All finite weights identical (constant positive importance weights)
    if float(np.max(lw_f) - np.min(lw_f)) <= 1e-12:
        st = "constant_weights" if n_zero == 0 else "constant_positive_weights"
        return _pack(st, 0.0, raw_log_w, raw_w, raw_ess)

    m = min(int(np.ceil(0.2 * n_finite)), int(np.ceil(3.0 * np.sqrt(n_finite))))
    m = max(min(m, n_finite - 1), 5)

    order = np.argsort(lw_f)
    lw_sorted = lw_f[order]
    cutoff_idx = n_finite - m
    cutoff = float(lw_sorted[cutoff_idx - 1])
    log_tail_diff = lw_sorted[cutoff_idx:] - cutoff

    n_pos_exc = int(np.sum(log_tail_diff > 1e-12))
    if n_pos_exc == 0:
        # Upper tail is flat (all top m+1 weights tied at the maximum)
        return _pack("flat_tail", 0.0, raw_log_w, raw_w, raw_ess)

    if n_pos_exc < 5:
        # Sparse positive exceedances (e.g., 4,095 zeros and 1 dominant weight of 20):
        # GPD fit is indeterminate; NEVER smooth away the dominant particle(s).
        return _pack("indeterminate_sparse_tail", float("inf"), raw_log_w, raw_w, raw_ess)

    max_ltd = float(np.max(log_tail_diff))
    # Compute overflow-free relative tail exceedances:
    # (exp(lw_j) - exp(cutoff)) / exp(lw_max) = -exp(lw_j) * expm1(cutoff - lw_j)
    # where lw_j <= 0 and lw_max == 0 after shift.
    tail_rel = -np.exp(lw_sorted[cutoff_idx:]) * np.expm1(cutoff - lw_sorted[cutoff_idx:])
    q25_idx = max(0, int(m / 4 + 0.5) - 1)

    if max_ltd > 500.0 or float(tail_rel[q25_idx]) <= 1e-200:
        # Extreme OOD log-weight collapse (> 500 nats or extreme dynamic range): Hill fallback
        pos_ltd = log_tail_diff[log_tail_diff > 0.0]
        k_hill = float(np.mean(pos_ltd)) if pos_ltd.size > 0 else float("inf")
        return _pack("extreme_tail_hill_fallback", max(k_hill, 1.0), raw_log_w, raw_w, raw_ess)

    k_hat, sigma_hat = _gpdfit_zhang_stephens(tail_rel)
    if not np.isfinite(k_hat) or not np.isfinite(sigma_hat) or sigma_hat <= 0.0:
        return _pack("indeterminate_gpd_fit", float("inf"), raw_log_w, raw_w, raw_ess)

    # Smooth the tail only when GPD fit succeeded and k_hat < 0.7 (Vehtari et al. 2024)
    lw_sorted_smooth = lw_sorted.copy()
    if k_hat < 0.7:
        probs = (np.arange(1, m + 1, dtype=np.float64) - 0.5) / float(m)
        q = _gpd_icdf(probs, k_hat, sigma_hat)
        # Reconstruct smoothed log weights in shifted frame (lw_max == 0)
        exp_cut = float(np.exp(cutoff))
        smoothed = np.log(np.maximum(q + exp_cut, 1e-300))
        smoothed = np.minimum(smoothed, lw_sorted[-1])
        lw_sorted_smooth[cutoff_idx:] = smoothed
    else:
        # For k_hat >= 0.7, PSIS smoothing is unreliable; retain raw weights
        return _pack("ok", float(k_hat), raw_log_w, raw_w, raw_ess)

    lw_smooth_f = np.empty_like(lw_f)
    lw_smooth_f[order] = lw_sorted_smooth
    lw_norm_f = lw_smooth_f - float(logsumexp(lw_smooth_f))
    w_smooth_f = np.exp(lw_norm_f)
    ess_smooth = float(1.0 / np.sum(w_smooth_f**2))

    w_smooth = np.zeros(s_count, dtype=np.float64)
    w_smooth[finite_idx] = w_smooth_f
    lw_norm = np.full(s_count, -np.inf, dtype=np.float64)
    lw_norm[finite_idx] = lw_norm_f
    return _pack("ok", float(k_hat), lw_norm, w_smooth, ess_smooth)


def compute_psis_khat(log_weights: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute shift-invariant, scale-equivariant PSIS Pareto shape k-hat and smoothed log weights."""
    res = psis_log_weights(log_weights)
    return float(res["k_hat"]), res["log_w_smooth"]


def joint_local_certificate(
    log_weights: np.ndarray,
    k_threshold: float = 0.5,
    ess_frac_threshold: float = 0.15,
    min_ess: float = 150.0,
) -> Dict[str, Any]:
    """Evaluate Aegis-ABI Layer 2 joint local certificate (k-hat, ESS/M).

    Gates Tier 1 on ALL of:
      1. Valid diagnostic status (no NaN/+inf, no indeterminate sparse tail).
      2. Finite Pareto shape k_hat < k_threshold.
      3. BOTH raw Kish ESS fraction and smoothed ESS fraction >= ess_frac_threshold,
         and min(raw_ess, smoothed_ess) >= min(min_ess, 0.5 * M).
    """
    res = psis_log_weights(log_weights)
    m = int(np.asarray(log_weights).size)
    k_hat = float(res["k_hat"])
    ess = float(res["ess"])
    ess_frac = float(res["ess_frac"])
    raw_ess = float(res["raw_ess"])
    raw_ess_frac = float(res["raw_ess_frac"])
    eff_ess = min(raw_ess, ess)
    eff_ess_frac = min(raw_ess_frac, ess_frac)

    neg_log_ess_frac = float(-np.log(max(eff_ess_frac, 1e-12)))
    if np.isfinite(k_hat):
        joint_risk = max(0.0, k_hat - k_threshold) * 2.0 + neg_log_ess_frac
    else:
        joint_risk = float("inf")

    valid_status = res["status"] in (
        "ok",
        "constant_weights",
        "constant_positive_weights",
        "flat_tail",
    )
    passes_k = np.isfinite(k_hat) and (k_hat < k_threshold)
    passes_ess = (
        (raw_ess_frac >= ess_frac_threshold)
        and (ess_frac >= ess_frac_threshold)
        and (eff_ess >= min(min_ess, 0.5 * m))
    )
    tier = 1 if (valid_status and passes_k and passes_ess) else 2

    return {
        "status": res["status"],
        "k_hat": k_hat,
        "ess": ess,
        "ess_frac": ess_frac,
        "ess_pct": 100.0 * ess_frac,
        "raw_ess": raw_ess,
        "raw_ess_frac": raw_ess_frac,
        "raw_ess_pct": 100.0 * raw_ess_frac,
        "max_raw_w": float(res["max_raw_w"]),
        "log_z": float(res["log_z"]),
        "neg_log_ess_frac": neg_log_ess_frac,
        "joint_risk": joint_risk,
        "tier": tier,
        "escalate": tier == 2,
        "log_w_smooth": res["log_w_smooth"],
        "w_smooth": res["w_smooth"],
        "w_raw": res["w_raw"],
    }


def snis_polish(
    samples: np.ndarray,
    log_weights: np.ndarray,
    use_psis_weights: bool = True,
    k_threshold: float = 0.5,
    ess_frac_threshold: float = 0.15,
    min_ess: float = 150.0,
) -> Dict[str, Any]:
    """Polish amortized draws via (P)SNIS and emit joint local certificate + raw log Z."""
    samples = np.asarray(samples, dtype=np.float64)
    lw = np.asarray(log_weights, dtype=np.float64)
    cert = joint_local_certificate(
        lw,
        k_threshold=k_threshold,
        ess_frac_threshold=ess_frac_threshold,
        min_ess=min_ess,
    )

    if use_psis_weights and cert["status"] == "ok" and np.isfinite(cert["k_hat"]) and cert["k_hat"] < 0.7:
        w = cert["w_smooth"]
    else:
        w = cert["w_raw"]

    pos = np.isfinite(w) & (w > 0.0)
    w_sum = float(np.sum(w[pos])) if np.any(pos) else 0.0
    if w_sum > 0.0 and np.isfinite(w_sum) and bool(np.all(np.isfinite(samples[pos]))):
        w_pos = w[pos] / w_sum
        pts_pos = samples[pos]
        mean = np.sum(w_pos[:, None] * pts_pos, axis=0)
        diff = pts_pos - mean[None, :]
        sd = np.sqrt(np.maximum(np.sum(w_pos[:, None] * (diff * diff), axis=0), 1e-12))
    else:
        mean = np.full(samples.shape[1], float("nan"), dtype=np.float64)
        sd = np.full(samples.shape[1], float("nan"), dtype=np.float64)

    return {
        "mean": mean,
        "sd": sd,
        "weights": w,
        **cert,
    }


def prepare_tier2_hmc_init(
    samples: np.ndarray,
    weights: np.ndarray,
    n_chains: int,
    rng: np.random.Generator,
    fallback_samples: np.ndarray | None = None,
    var_clip: Tuple[float, float] = (0.02, 2.0),
) -> Dict[str, Any]:
    """Safely initialize Tier-2 HMC start positions and diagonal inverse mass matrix.

    Never passes zero-sum or nonfinite probabilities to `rng.choice`:
      1. If `weights` are finite, non-negative, and sum to a positive value, draws
         weighted starts and computes clipped weighted coordinate variances.
      2. Otherwise, if valid finite `fallback_samples` (e.g., independent draws from
         the broad reference proposal or prior) are provided, draws starts uniformly
         from `fallback_samples` and returns `status="ok_fallback_starts"`.
      3. Otherwise returns an explicit `status="failed_zero_mass"` refusal.
    """
    pts = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).ravel()
    lo_v, hi_v = float(var_clip[0]), float(var_clip[1])

    w_valid = (
        pts.ndim == 2
        and pts.shape[0] > 0
        and w.size == pts.shape[0]
        and bool(np.all(np.isfinite(w)))
        and bool(np.all(w >= 0.0))
    )
    w_sum = float(np.sum(w)) if w_valid else 0.0

    if w_valid and w_sum > 0.0 and np.isfinite(w_sum):
        pos = w > 0.0
        if bool(np.any(pos)) and bool(np.all(np.isfinite(pts[pos]))):
            p_pos = w[pos] / float(np.sum(w[pos]))
            pts_pos = pts[pos]
            if bool(np.all(np.isfinite(p_pos))) and float(np.sum(p_pos)) > 0.0:
                p_pos = p_pos / float(np.sum(p_pos))
                idx = rng.choice(pts_pos.shape[0], size=int(n_chains), replace=True, p=p_pos)
                init_pos = pts_pos[idx]
                if bool(np.all(np.isfinite(init_pos))):
                    mu = np.sum(p_pos[:, None] * pts_pos, axis=0)
                    var = np.sum(p_pos[:, None] * (pts_pos - mu[None, :]) ** 2, axis=0)
                    inv_mass = np.clip(np.where(np.isfinite(var), var, 1.0), lo_v, hi_v)
                    return {
                        "status": "ok",
                        "source": "weighted_proposal",
                        "init_positions": init_pos,
                        "inv_mass": inv_mass,
                    }

    if fallback_samples is not None:
        fb = np.asarray(fallback_samples, dtype=np.float64)
        if fb.ndim == 2 and fb.shape[0] > 0 and bool(np.all(np.isfinite(fb))):
            replace = fb.shape[0] < int(n_chains)
            idx_fb = rng.choice(fb.shape[0], size=int(n_chains), replace=replace)
            init_pos = fb[idx_fb]
            var_fb = np.var(fb, axis=0) if fb.shape[0] > 1 else np.ones(fb.shape[1], dtype=np.float64)
            inv_mass = np.clip(np.where(np.isfinite(var_fb), var_fb, 1.0), lo_v, hi_v)
            return {
                "status": "ok_fallback_starts",
                "source": "fallback_proposal",
                "init_positions": init_pos,
                "inv_mass": inv_mass,
            }

    return {
        "status": "failed_zero_mass",
        "source": "none",
        "init_positions": None,
        "inv_mass": None,
    }


def run_tier2_hmc_or_refuse(
    samples: np.ndarray,
    weights: np.ndarray,
    n_chains: int,
    rng: np.random.Generator,
    hmc_runner: Any,
    fallback_samples: np.ndarray | None = None,
    var_clip: Tuple[float, float] = (0.02, 2.0),
) -> Dict[str, Any]:
    """Initialize Tier-2 HMC safely and propagate `failed_zero_mass` without invoking HMC.

    Calls `prepare_tier2_hmc_init`; when initialization fails (`status == "failed_zero_mass"`),
    returns an explicit refusal (`status="failed_zero_mass"`, `escalated=False`, `refused=True`,
    `hmc_output=None`) without passing invalid starts into `hmc_runner`. Otherwise invokes
    `hmc_runner(init_positions, inv_mass)` and returns its output with the init status.
    """
    hmc_init = prepare_tier2_hmc_init(
        samples,
        weights,
        n_chains,
        rng,
        fallback_samples=fallback_samples,
        var_clip=var_clip,
    )
    if hmc_init["status"] == "failed_zero_mass":
        return {
            "status": "failed_zero_mass",
            "init_status": "failed_zero_mass",
            "source": "none",
            "escalated": False,
            "refused": True,
            "hmc_output": None,
            "init_positions": None,
            "inv_mass": None,
        }
    hmc_output = hmc_runner(hmc_init["init_positions"], hmc_init["inv_mass"])
    return {
        "status": hmc_init["status"],
        "init_status": hmc_init["status"],
        "source": hmc_init["source"],
        "escalated": True,
        "refused": False,
        "hmc_output": hmc_output,
        "init_positions": hmc_init["init_positions"],
        "inv_mass": hmc_init["inv_mass"],
    }


def route_simulator_only(
    samples: np.ndarray,
    log_prior_ratio: np.ndarray,
    use_psis_weights: bool = True,
    k_threshold: float = 0.5,
    ess_frac_threshold: float = 0.15,
    min_ess: float = 150.0,
) -> Dict[str, Any]:
    """Simulator-only (intractable-likelihood) Layer-2 routing contract.

    Separates the simulator-only contract cleanly from the tractable-likelihood path:
      - Evaluates `joint_local_certificate` directly on raw prior-ratio log-weights
        `log p_new(theta) - log q_0(theta)` without masking NaN or +inf inputs.
      - Excludes zero-mass (w == 0 / -inf log weight) rows before computing weighted
        moments, and refuses (`status="nonfinite_samples"`, `accepted=False`,
        `mean=None`, `log_z_ratio=None`, `samples=None`) if any positive-weight
        sample contains NaN or inf.
      - Exposes `log_z_ratio` (approximate log(Z_new / Z_0), exact only when
        q_phi == p_{q_0}) ONLY when accepted, NEVER raw marginal `log_z`.
      - On ANY refusal (`not accepted`), sets certified outputs (`mean`, `sd`,
        `samples`, `weights`, `log_z_ratio`) strictly to `None` while retaining
        `ungated_weights` separately for diagnostic auditing.
    """
    pts = np.asarray(samples, dtype=np.float64)
    lw = np.asarray(log_prior_ratio, dtype=np.float64).ravel()
    cert = joint_local_certificate(
        lw,
        k_threshold=k_threshold,
        ess_frac_threshold=ess_frac_threshold,
        min_ess=min_ess,
    )

    if use_psis_weights and cert["status"] == "ok" and np.isfinite(cert["k_hat"]) and cert["k_hat"] < 0.7:
        w_diag = cert["w_smooth"]
    else:
        w_diag = cert["w_raw"]

    accepted = not bool(cert["escalate"])
    pos_mask = np.isfinite(w_diag) & (w_diag > 0.0)
    has_pos = bool(np.any(pos_mask))
    w_sum = float(np.sum(w_diag[pos_mask])) if has_pos else 0.0
    pos_samples_finite = bool(
        has_pos
        and pts.ndim == 2
        and pts.shape[0] == lw.size
        and np.all(np.isfinite(pts[pos_mask]))
    )

    if not accepted or not (w_sum > 0.0 and np.isfinite(w_sum)):
        accepted = False
        routing_status = "refused_tier2_no_likelihood"
        mean = None
        sd = None
        samples_out = None
        weights_out = None
        log_z_ratio_out = None
    elif not pos_samples_finite:
        accepted = False
        routing_status = "nonfinite_samples"
        mean = None
        sd = None
        samples_out = None
        weights_out = None
        log_z_ratio_out = None
    else:
        w_pos = w_diag[pos_mask] / w_sum
        pts_pos = pts[pos_mask]
        mean = np.sum(w_pos[:, None] * pts_pos, axis=0)
        diff = pts_pos - mean[None, :]
        sd = np.sqrt(np.maximum(np.sum(w_pos[:, None] * (diff * diff), axis=0), 1e-12))
        routing_status = "accepted_tier1"
        samples_out = pts_pos
        weights_out = w_pos
        log_z_ratio_out = float(cert["log_z"])

    return {
        "status": routing_status,
        "cert_status": cert["status"],
        "accepted": accepted,
        "refused": not accepted,
        "tier": 1 if accepted else 2,
        "k_hat": cert["k_hat"],
        "ess": cert["ess"],
        "ess_frac": cert["ess_frac"],
        "ess_pct": cert["ess_pct"],
        "raw_ess": cert["raw_ess"],
        "raw_ess_frac": cert["raw_ess_frac"],
        "raw_ess_pct": cert["raw_ess_pct"],
        "max_raw_w": cert["max_raw_w"],
        "log_z_ratio": log_z_ratio_out,
        "joint_risk": cert["joint_risk"],
        "mean": mean,
        "sd": sd,
        "samples": samples_out,
        "weights": weights_out,
        "ungated_weights": w_diag,
    }


def psis_loo(
    log_lik_matrix: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute PSIS-LOO (Vehtari, Gelman, Gabry 2017) with optional prior sample weights.

    Guards against zero total weight mass or nonfinite weights, returning
    `status="zero_mass"`, `elpd=None`, `se=None` cleanly without divide warnings or NaN SE.
    """
    ll = np.asarray(log_lik_matrix, dtype=np.float64)

    def _zero_mass_refusal() -> Dict[str, Any]:
        return {
            "status": "zero_mass",
            "elpd": None,
            "se": None,
            "elpd_loo": None,
            "se_elpd_loo": None,
            "p_loo": None,
            "max_k_hat": float("inf"),
            "mean_k_hat": float("inf"),
            "pointwise_elpd": None,
            "pointwise_k": None,
        }

    if ll.ndim != 2 or ll.shape[0] == 0 or ll.shape[1] == 0:
        return _zero_mass_refusal()

    s_count, n_obs = ll.shape
    if sample_weights is None:
        log_sw = np.full(s_count, -np.log(s_count), dtype=np.float64)
    else:
        sw = np.asarray(sample_weights, dtype=np.float64).ravel()
        valid_sw = (
            sw.size == s_count
            and bool(np.all(np.isfinite(sw)))
            and bool(np.all(sw >= 0.0))
        )
        sw_sum = float(np.sum(sw)) if valid_sw else 0.0
        if (not valid_sw) or (not np.isfinite(sw_sum)) or (sw_sum <= 0.0):
            return _zero_mass_refusal()
        sw_norm = sw / sw_sum
        log_sw = np.full(s_count, -np.inf, dtype=np.float64)
        pos_sw = sw_norm > 0.0
        log_sw[pos_sw] = np.log(sw_norm[pos_sw])

    pointwise_elpd = np.zeros(n_obs, dtype=np.float64)
    pointwise_lppd = np.zeros(n_obs, dtype=np.float64)
    pointwise_k = np.zeros(n_obs, dtype=np.float64)

    for i in range(n_obs):
        lppd_terms = log_sw + ll[:, i]
        if not bool(np.any(np.isfinite(lppd_terms))):
            return _zero_mass_refusal()
        pointwise_lppd[i] = float(logsumexp(lppd_terms))
        loo_lw = log_sw - ll[:, i]
        res = psis_log_weights(loo_lw)
        pointwise_k[i] = res["k_hat"]
        elpd_terms = res["log_w_smooth"] + ll[:, i]
        if not bool(np.any(np.isfinite(elpd_terms))):
            return _zero_mass_refusal()
        pointwise_elpd[i] = float(logsumexp(elpd_terms))

    elpd_loo = float(np.sum(pointwise_elpd))
    se_elpd_loo = (
        float(np.sqrt(n_obs * np.var(pointwise_elpd, ddof=1))) if n_obs > 1 else 0.0
    )
    p_loo = float(np.sum(pointwise_lppd) - elpd_loo)

    return {
        "status": "ok",
        "elpd": elpd_loo,
        "se": se_elpd_loo,
        "elpd_loo": elpd_loo,
        "se_elpd_loo": se_elpd_loo,
        "p_loo": p_loo,
        "max_k_hat": float(np.max(pointwise_k)),
        "mean_k_hat": float(np.mean(pointwise_k)),
        "pointwise_elpd": pointwise_elpd,
        "pointwise_k": pointwise_k,
    }


def kallioinen_power_scaling(
    samples: np.ndarray,
    log_prior_base: np.ndarray,
    base_log_weights: np.ndarray | None = None,
    alphas: Tuple[float, ...] = (0.5, 1.0, 2.0),
) -> Dict[str, Any]:
    """Compute Kallioinen et al. (2024) power-scaling prior sensitivity diagnostics."""
    samples = np.asarray(samples, dtype=np.float64)
    lp = np.asarray(log_prior_base, dtype=np.float64)
    base_lw = (
        np.zeros_like(lp)
        if base_log_weights is None
        else np.asarray(base_log_weights, dtype=np.float64)
    )

    means = {}
    sds = {}
    k_hats = {}
    for alpha in alphas:
        lw = base_lw + (alpha - 1.0) * lp
        res = psis_log_weights(lw)
        w = res["w_smooth"]
        mu = np.sum(w[:, None] * samples, axis=0)
        sd = np.sqrt(np.maximum(np.sum(w[:, None] * (samples - mu) ** 2, axis=0), 1e-12))
        means[alpha] = mu
        sds[alpha] = sd
        k_hats[alpha] = float(res["k_hat"])

    a_lo, a_mid, a_hi = min(alphas), 1.0, max(alphas)
    denom = np.maximum(sds[a_mid], 1e-6)
    mean_shift = np.linalg.norm((means[a_hi] - means[a_lo]) / denom)
    sensitivity_score = float(mean_shift / np.log(a_hi / a_lo))

    return {
        "sensitivity_score": sensitivity_score,
        "mean_shift_norm": float(mean_shift),
        "k_hats": k_hats,
        "means": {str(a): means[a].tolist() for a in alphas},
        "sds": {str(a): sds[a].tolist() for a in alphas},
    }


def global_sbc_audit(
    theta_true: np.ndarray,
    posterior_draws: np.ndarray,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute Global SBC with exact randomized discrete ranks and Bonferroni multi-coordinate calibration.

    Under exact discrete uniform ranks r in {0, ..., M}, the randomized PIT
    u = (r + V) / (M + 1) with V ~ Unif(0, 1) is exact continuous Unif(0, 1),
    eliminating discrete-vs-continuous KS mismatch. Computes exact two-sided KS
    statistics (including both left and right ECDF jump limits) and applies
    Bonferroni calibration across all D coordinates.

    Note: passing this audit indicates no detectable global uniformity violation
    at sample size N_trials; it cannot establish exact population calibration.
    """
    theta_true = np.asarray(theta_true, dtype=np.float64)
    draws = np.asarray(posterior_draws, dtype=np.float64)
    n_trials, m_draws, d_dim = draws.shape
    rng = np.random.default_rng(seed)

    less = np.sum(draws < theta_true[:, None, :], axis=1)
    equal = np.sum(draws == theta_true[:, None, :], axis=1)
    # Uniform tie-breaking for discrete ranks + exact randomization on [0, 1]
    tie_add = np.where(equal > 0, rng.integers(0, np.maximum(equal + 1, 1)), 0)
    ranks = less + tie_add
    u = (ranks + rng.uniform(0.0, 1.0, size=ranks.shape)) / float(m_draws + 1)

    ks_pvals = []
    ks_stats = []
    for j in range(d_dim):
        stat = kstest(u[:, j], "uniform")
        ks_pvals.append(float(stat.pvalue))
        # Exact two-sided KS including both right (i/N - u_i) and left (u_i - (i-1)/N) limits
        u_sorted = np.sort(u[:, j])
        i_grid = np.arange(1, n_trials + 1, dtype=np.float64)
        d_plus = float(np.max(i_grid / float(n_trials) - u_sorted))
        d_minus = float(np.max(u_sorted - (i_grid - 1.0) / float(n_trials)))
        ks_stats.append(max(d_plus, d_minus))

    # Bonferroni-calibrated multi-coordinate threshold at joint level 1 - alpha
    alpha_bonf = alpha / float(max(d_dim, 1))
    band_joint = float(np.sqrt(-0.5 * np.log(alpha_bonf / 2.0) / float(n_trials)))
    bonferroni_min_p = float(min(1.0, float(d_dim) * min(ks_pvals)))
    passes = (bonferroni_min_p > alpha) and (max(ks_stats) <= band_joint)

    return {
        "n_trials": n_trials,
        "m_draws": m_draws,
        "ks_pvals": ks_pvals,
        "ks_stats": ks_stats,
        "min_ks_p": float(min(ks_pvals)),
        "bonferroni_min_p": bonferroni_min_p,
        "max_ecdf_diff": float(max(ks_stats)),
        "band_95": band_joint,
        "passes_sbc": bool(passes),
        "ranks": ranks,
        "ranks_u": u,
    }


def summary_mmd_score(
    s_ref: np.ndarray,
    s_query: np.ndarray,
    bandwidths: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> np.ndarray:
    """Multi-scale RBF MMD^2 distance between each query summary vector and reference set."""
    s_ref = np.asarray(s_ref, dtype=np.float64)
    s_query = np.asarray(s_query, dtype=np.float64)

    mean = np.mean(s_ref, axis=0, keepdims=True)
    sd = np.std(s_ref, axis=0, keepdims=True) + 1e-6
    r = (s_ref - mean) / sd
    q = (s_query - mean) / sd

    r_sq = np.sum(r**2, axis=1, keepdims=True)
    q_sq = np.sum(q**2, axis=1, keepdims=True)

    d_rr = np.maximum(r_sq + r_sq.T - 2.0 * (r @ r.T), 0.0)
    d_qr = np.maximum(q_sq + r_sq.T - 2.0 * (q @ r.T), 0.0)

    med = float(np.median(d_rr))
    base_scale = max(med, 1e-3)

    mmd_scores = np.zeros(q.shape[0], dtype=np.float64)
    for mult in bandwidths:
        sigma2 = base_scale * mult
        k_rr = np.exp(-d_rr / (2.0 * sigma2))
        k_qr = np.exp(-d_qr / (2.0 * sigma2))
        term_rr = (np.sum(k_rr) - r.shape[0]) / max(r.shape[0] * (r.shape[0] - 1), 1)
        term_qr = np.mean(k_qr, axis=1)
        mmd_scores += 1.0 + term_rr - 2.0 * term_qr

    return mmd_scores / float(len(bandwidths))


def summary_mmd_loo_on_ref(
    s_ref: np.ndarray,
    bandwidths: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> np.ndarray:
    """Leave-one-out multi-scale RBF MMD^2 within s_ref using a fixed reference-fitted kernel.

    Omits the held-out row from the kernel sums while fitting standardization (mean, sd)
    and median-distance bandwidth on the full disjoint reference split s_ref (without
    leakage from the calibration or test splits).
    """
    s_ref = np.asarray(s_ref, dtype=np.float64)
    n = s_ref.shape[0]
    if n < 3:
        raise ValueError("s_ref must contain at least 3 rows for leave-one-out MMD.")

    mean = np.mean(s_ref, axis=0, keepdims=True)
    sd = np.std(s_ref, axis=0, keepdims=True) + 1e-6
    r = (s_ref - mean) / sd

    r_sq = np.sum(r**2, axis=1, keepdims=True)
    d_rr = np.maximum(r_sq + r_sq.T - 2.0 * (r @ r.T), 0.0)
    med = float(np.median(d_rr))
    base_scale = max(med, 1e-3)

    mmd_scores = np.zeros(n, dtype=np.float64)
    for mult in bandwidths:
        sigma2 = base_scale * mult
        k_rr = np.exp(-d_rr / (2.0 * sigma2))
        row_offdiag = np.sum(k_rr, axis=1) - 1.0
        total_offdiag = float(np.sum(k_rr)) - float(n)
        term_qr = row_offdiag / float(n - 1)
        term_rr = (total_offdiag - 2.0 * row_offdiag) / float((n - 1) * (n - 2))
        mmd_scores += 1.0 + term_rr - 2.0 * term_qr

    return mmd_scores / float(len(bandwidths))


def roc_auc_and_recall(
    labels: np.ndarray,
    scores: np.ndarray,
    fpr_target: float = 0.20,
) -> Dict[str, Any]:
    """Compute exact tie-aware ROC-AUC and Recall at FPR <= fpr_target."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 0.5, "recall_at_fpr": 0.0, "fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

    order = np.argsort(-s)
    y_sorted = y[order]
    s_sorted = s[order]

    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    valid = fpr <= fpr_target + 1e-12
    recall_at_fpr = float(np.max(tpr[valid])) if np.any(valid) else 0.0
    return {"roc_auc": auc, "recall_at_fpr": recall_at_fpr, "fpr": fpr.tolist(), "tpr": tpr.tolist()}


def marginal_w1(
    est_samples: np.ndarray,
    ref_samples: np.ndarray,
    est_weights: np.ndarray | None = None,
) -> float:
    """Mean marginal 1-Wasserstein distance across all parameter dimensions."""
    est = np.asarray(est_samples, dtype=np.float64)
    ref = np.asarray(ref_samples, dtype=np.float64)
    d = ref.shape[1]
    if est_weights is not None:
        w = np.asarray(est_weights, dtype=np.float64)
        w = w / np.sum(w)
        pos = w > 0
        return float(
            np.mean(
                [wasserstein_distance(est[pos, j], ref[:, j], u_weights=w[pos]) for j in range(d)]
            )
        )
    return float(np.mean([wasserstein_distance(est[:, j], ref[:, j]) for j in range(d)]))


def sliced_wasserstein_1(
    est_samples: np.ndarray,
    ref_samples: np.ndarray,
    est_weights: np.ndarray | None = None,
    n_proj: int = 64,
    seed: int = 0,
) -> float:
    """Sliced 1-Wasserstein distance over random unit projections."""
    rng = np.random.default_rng(seed)
    est = np.asarray(est_samples, dtype=np.float64)
    ref = np.asarray(ref_samples, dtype=np.float64)
    d = ref.shape[1]
    dirs = rng.normal(size=(n_proj, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12

    p_est = est @ dirs.T
    p_ref = ref @ dirs.T

    if est_weights is not None:
        w = np.asarray(est_weights, dtype=np.float64)
        w = w / np.sum(w)
        pos = w > 0
        return float(
            np.mean(
                [
                    wasserstein_distance(p_est[pos, k], p_ref[:, k], u_weights=w[pos])
                    for k in range(n_proj)
                ]
            )
        )
    return float(np.mean([wasserstein_distance(p_est[:, k], p_ref[:, k]) for k in range(n_proj)]))
