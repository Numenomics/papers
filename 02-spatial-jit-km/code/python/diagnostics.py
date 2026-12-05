"""Custom rank-normalized split-chain MCMC diagnostics and strict JSON helpers.

Implements a rank-normalized split R-hat, split bulk-ESS, and split tail-ESS
estimator based on Vehtari et al. (2021) using Geyer's initial positive
sequence with an autocorrelation-time floor ``tau = max(1.0, tau)`` (which caps
ESS at the total draw count ``M * N``, unlike ArviZ/BlackJAX's uncapped
antithetic estimator). Frozen or non-finite chains are explicitly detected in a
scale-invariant manner (zero range / non-finite draws on any chain): if ANY
chain is frozen in a coordinate, that coordinate is assigned ``ESS = 0.0``,
``tail_ESS = 0.0``, ``R-hat = inf``, and ``has_failure = True``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def _autocorr_fft(x: np.ndarray) -> np.ndarray:
    """Normalized autocorrelation along axis 0 via FFT for shape (N,)."""
    n = len(x)
    x_centered = x - np.mean(x)
    max_abs = float(np.max(np.abs(x_centered)))
    if not np.isfinite(max_abs) or max_abs == 0.0:
        return np.ones(n, dtype=np.float64)
    x_scaled = x_centered / max_abs
    n_fft = 1 << (2 * n - 1).bit_length()
    fft = np.fft.rfft(x_scaled, n=n_fft)
    acf = np.fft.irfft(fft * np.conj(fft), n=n_fft)[:n]
    if acf[0] <= 0.0 or not np.isfinite(acf[0]):
        return np.ones(n, dtype=np.float64)
    return acf / acf[0]


def _rank_normalize(split_j: np.ndarray) -> np.ndarray:
    """Apply Blom-offset inverse-normal rank transformation across all draws."""
    flat = split_j.ravel()
    s = flat.size
    ranks = rankdata(flat, method="average")
    u = (ranks - 0.375) / (s + 0.25)
    u = np.clip(u, 1e-12, 1.0 - 1e-12)
    return ndtri(u).reshape(split_j.shape)


def _split_rhat_and_ess_1d(split_j: np.ndarray) -> tuple[float, float, bool]:
    """Compute (rhat, ess, is_stuck) on a (M, N_half) split-chain matrix."""
    m, n = split_j.shape
    if not np.all(np.isfinite(split_j)):
        return float("inf"), 0.0, True

    chain_ptps = np.ptp(split_j, axis=1)
    chain_vars = np.var(split_j, axis=1, ddof=1)
    chain_means = np.mean(split_j, axis=1)
    w = float(np.mean(chain_vars))
    b_var = float(np.var(chain_means, ddof=1)) if m > 1 else 0.0

    # Explicitly catch frozen/constant chains BEFORE any division or shortcut
    # using a scale-invariant zero-range check (not an absolute variance floor).
    if not np.isfinite(w) or w <= 0.0 or bool(np.all(chain_ptps == 0.0)):
        return float("inf"), 0.0, True

    # Also detect if any individual half-chain is completely stuck while others move.
    any_stuck = bool(np.any(chain_ptps == 0.0) or np.any(chain_vars <= 0.0))

    b = n * b_var
    var_plus = ((n - 1.0) / n) * w + (b / n if m > 1 else 0.0)
    if not np.isfinite(var_plus) or var_plus <= 0.0:
        return float("inf"), 0.0, True

    rhat = float(np.sqrt(var_plus / w))

    # Geyer's initial positive sequence on combined split-chain autocorrelation
    acfs = np.array([_autocorr_fft(split_j[i]) for i in range(m)], dtype=np.float64)
    # Use unbiased autocovariance scaling consistent with Vehtari et al. (2021)
    mean_var_acf = np.mean(chain_vars[:, None] * acfs, axis=0)
    rho_hat = 1.0 - (w - mean_var_acf) / var_plus
    rho_hat[0] = 1.0

    # Initial positive sequence (monotone pair sums)
    tau = -1.0
    prev_pair = float("inf")
    t = 0
    while t + 1 < n:
        pair_sum = float(rho_hat[t] + rho_hat[t + 1])
        if not np.isfinite(pair_sum) or pair_sum <= 0.0:
            break
        pair_sum = min(pair_sum, prev_pair)
        tau += 2.0 * pair_sum
        prev_pair = pair_sum
        t += 2

    # Autocorrelation-time floor of 1.0 caps ESS at total draw count (M * N)
    tau = max(1.0, tau)
    ess = float((m * n) / tau)
    if not np.isfinite(ess):
        return float("inf"), 0.0, True
    return rhat, ess, any_stuck


def compute_chain_diagnostics(chains: np.ndarray) -> dict[str, Any]:
    """Compute rank-normalized split R-hat, bulk-ESS, tail-ESS, and failure flags.

    Parameters
    ----------
    chains : np.ndarray
        Array of shape ``(C, N, D)`` (or ``(N, D)`` for a single chain).

    Returns
    -------
    dict
        Keys:
        - ``min_ess``: worst-coordinate rank-normalized split bulk-ESS
        - ``median_ess``: median-coordinate rank-normalized split bulk-ESS
        - ``min_tail_ess``: worst-coordinate split tail-ESS (5%/95% quantile indicators)
        - ``max_rhat``: worst-coordinate rank-normalized split R-hat (max of bulk and folded)
        - ``n_stuck_chains``: count of chains with zero variance in at least one coordinate
        - ``n_invalid_coords``: count of coordinates with non-finite draws or zero ESS
        - ``has_failure``: True if any invalid coordinate or fully frozen coordinate occurred
    """
    arr = np.asarray(chains, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, N, D) or (N, D) array, got shape {arr.shape}")

    c, n, d = arr.shape
    half = n // 2
    if half < 4:
        return {
            "min_ess": 0.0,
            "median_ess": 0.0,
            "min_tail_ess": 0.0,
            "max_rhat": float("inf"),
            "n_stuck_chains": int(c),
            "n_invalid_coords": int(d),
            "has_failure": True,
        }

    # Detect chains that are completely constant (zero range) or non-finite in any coordinate
    arr_use = arr[:, : 2 * half, :]
    stuck_coord_mask = np.zeros((c, d), dtype=bool)
    for ci in range(c):
        for j in range(d):
            col = arr_use[ci, :, j]
            if (not np.all(np.isfinite(col))) or float(np.ptp(col)) == 0.0:
                stuck_coord_mask[ci, j] = True
    chain_stuck_mask = np.any(stuck_coord_mask, axis=1)
    n_stuck_chains = int(np.sum(chain_stuck_mask))

    # Split each chain in half -> (2*C, half, D)
    split = np.concatenate([arr_use[:, :half, :], arr_use[:, half : 2 * half, :]], axis=0)

    bulk_ess = np.empty(d, dtype=np.float64)
    tail_ess = np.empty(d, dtype=np.float64)
    rhats = np.empty(d, dtype=np.float64)
    n_invalid = 0

    for j in range(d):
        s_j = split[:, :, j]
        if (not np.all(np.isfinite(s_j))) or bool(np.any(stuck_coord_mask[:, j])):
            bulk_ess[j] = 0.0
            tail_ess[j] = 0.0
            rhats[j] = float("inf")
            n_invalid += 1
            continue

        # Check scale-invariant raw within-chain spread before rank transform
        if bool(np.all(np.ptp(s_j, axis=1) == 0.0)) or float(np.mean(np.var(s_j, axis=1, ddof=1))) <= 0.0:
            bulk_ess[j] = 0.0
            tail_ess[j] = 0.0
            rhats[j] = float("inf")
            n_invalid += 1
            continue

        # Bulk: rank-normalized split R-hat and ESS
        z_bulk = _rank_normalize(s_j)
        rhat_bulk, ess_bulk, _ = _split_rhat_and_ess_1d(z_bulk)

        # Folded rank-normalized split R-hat (detects scale/variance differences)
        med_j = float(np.median(s_j))
        z_fold = _rank_normalize(np.abs(s_j - med_j))
        rhat_fold, _, _ = _split_rhat_and_ess_1d(z_fold)

        # Tail-ESS: min of 5% and 95% quantile indicator ESS (Vehtari et al. 2021)
        q05 = float(np.quantile(s_j, 0.05))
        q95 = float(np.quantile(s_j, 0.95))
        ind_lo = (s_j <= q05).astype(np.float64)
        ind_hi = (s_j <= q95).astype(np.float64)
        _, ess_lo, _ = _split_rhat_and_ess_1d(ind_lo)
        _, ess_hi, _ = _split_rhat_and_ess_1d(ind_hi)
        ess_tail = min(ess_lo, ess_hi)

        bulk_ess[j] = ess_bulk
        tail_ess[j] = ess_tail
        rhats[j] = max(rhat_bulk, rhat_fold)
        if ess_bulk <= 0.0 or ess_tail <= 0.0 or not np.isfinite(rhats[j]):
            n_invalid += 1

    min_bulk = float(np.min(bulk_ess))
    min_tail = float(np.min(tail_ess))
    max_rhat = float(np.max(rhats))
    has_failure = bool(
        n_invalid > 0
        or n_stuck_chains > 0
        or min_bulk <= 0.0
        or min_tail <= 0.0
        or not np.isfinite(max_rhat)
    )

    return {
        "min_ess": min_bulk,
        "median_ess": float(np.median(bulk_ess)),
        "min_tail_ess": min_tail,
        "max_rhat": max_rhat,
        "n_stuck_chains": n_stuck_chains,
        "n_invalid_coords": n_invalid,
        "has_failure": has_failure,
    }


def sanitize_for_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats and numpy scalars with strict JSON types."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def write_strict_json(payload: dict[str, Any], out_path: Path) -> Path:
    """Write strict RFC-8259 JSON (no NaN/Infinity literals)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_for_json(payload)
    text = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False)
    out_path.write_text(text + "\n", encoding="utf-8")
    return out_path
