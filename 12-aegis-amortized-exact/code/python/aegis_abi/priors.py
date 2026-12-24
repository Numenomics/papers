"""Prior-disentangled broad heavy-tailed reference proposal and 12-prior sensitivity suite
for Aegis-ABI Layer 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.special import gammaln, log_ndtr, logsumexp


@dataclass(frozen=True)
class BroadReferencePrior:
    """Factorized heavy-tailed Student-t reference proposal q_0(theta)."""

    dim: int
    df: float = 3.5
    scale: float = 2.0

    def logpdf(self, theta: np.ndarray) -> np.ndarray:
        """Evaluate log q_0(theta) for theta of shape (..., dim)."""
        x = np.asarray(theta, dtype=np.float64)
        z = x / self.scale
        c = (
            gammaln(0.5 * (self.df + 1.0))
            - gammaln(0.5 * self.df)
            - 0.5 * np.log(self.df * np.pi)
            - np.log(self.scale)
        )
        return np.sum(c - 0.5 * (self.df + 1.0) * np.log1p((z * z) / self.df), axis=-1)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw n i.i.d. samples from q_0(theta)."""
        return self.scale * rng.standard_t(self.df, size=(n, self.dim))


@dataclass(frozen=True)
class TargetPriorSpec:
    """Specification of an unseen target prior evaluated at zero retraining cost."""

    name: str
    family: str
    params: Dict[str, float]


def evaluate_prior_logpdf(theta: np.ndarray, spec: TargetPriorSpec) -> np.ndarray:
    """Evaluate log p_new(theta) for a target prior specification."""
    x = np.asarray(theta, dtype=np.float64)
    p = spec.params
    fam = spec.family

    if fam == "normal":
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        return np.sum(
            -0.5 * np.log(2.0 * np.pi) - np.log(sd) - 0.5 * ((x - mu) / sd) ** 2,
            axis=-1,
        )
    if fam == "student_t":
        df = p.get("df", 2.0)
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        z = (x - mu) / sd
        c = (
            gammaln(0.5 * (df + 1.0))
            - gammaln(0.5 * df)
            - 0.5 * np.log(df * np.pi)
            - np.log(sd)
        )
        return np.sum(c - 0.5 * (df + 1.0) * np.log1p((z * z) / df), axis=-1)
    if fam == "cauchy":
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        z = (x - mu) / sd
        return np.sum(-np.log(np.pi * sd) - np.log1p(z * z), axis=-1)
    if fam == "skew_normal":
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        alpha = p.get("skew", 3.0)
        z = (x - mu) / sd
        log_phi = -0.5 * np.log(2.0 * np.pi) - 0.5 * z * z
        log_Phi = log_ndtr(alpha * z)
        return np.sum(np.log(2.0) - np.log(sd) + log_phi + log_Phi, axis=-1)
    if fam == "truncated_normal":
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        low = p.get("low", -0.3)
        in_support = np.all(x > low, axis=-1)
        log_z_norm = float(log_ndtr(-(low - mu) / sd))
        lp = np.sum(
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sd)
            - 0.5 * ((x - mu) / sd) ** 2
            - log_z_norm,
            axis=-1,
        )
        return np.where(in_support, lp, -np.inf)
    if fam == "bimodal_mixture":
        m1 = p.get("loc1", -0.8)
        m2 = p.get("loc2", 1.0)
        sd = p.get("scale", 0.55)
        lp1 = np.sum(
            -0.5 * np.log(2.0 * np.pi) - np.log(sd) - 0.5 * ((x - m1) / sd) ** 2,
            axis=-1,
        )
        lp2 = np.sum(
            -0.5 * np.log(2.0 * np.pi) - np.log(sd) - 0.5 * ((x - m2) / sd) ** 2,
            axis=-1,
        )
        return logsumexp(np.stack([lp1, lp2], axis=0), axis=0) - np.log(2.0)
    if fam == "laplace":
        mu = p.get("loc", 0.0)
        b = p.get("scale", 0.7)
        return np.sum(-np.log(2.0 * b) - np.abs(x - mu) / b, axis=-1)
    if fam == "power_scaled_normal":
        mu = p.get("loc", 0.0)
        sd = p.get("scale", 1.0)
        alpha = p.get("alpha", 1.0)
        sd_eff = sd / np.sqrt(alpha)
        return np.sum(
            -0.5 * np.log(2.0 * np.pi)
            - np.log(sd_eff)
            - 0.5 * ((x - mu) / sd_eff) ** 2,
            axis=-1,
        )
    raise ValueError(f"Unknown prior family: {fam}")


def build_twelve_prior_suite() -> List[TargetPriorSpec]:
    """Build the 12-prior zero-retrain sensitivity suite plus extreme OOS audit."""
    return [
        TargetPriorSpec("tight_normal", "normal", {"loc": 0.0, "scale": 0.5}),
        TargetPriorSpec("shifted_conflict", "normal", {"loc": -1.2, "scale": 0.6}),
        TargetPriorSpec("student_t2", "student_t", {"df": 2.0, "loc": 0.0, "scale": 1.0}),
        TargetPriorSpec("cauchy", "cauchy", {"loc": 0.0, "scale": 0.8}),
        TargetPriorSpec("skew_normal", "skew_normal", {"loc": 0.0, "scale": 1.0, "skew": 3.5}),
        TargetPriorSpec("truncated", "truncated_normal", {"loc": 0.2, "scale": 1.0, "low": -0.3}),
        TargetPriorSpec("bimodal", "bimodal_mixture", {"loc1": -0.8, "loc2": 1.0, "scale": 0.55}),
        TargetPriorSpec("laplace_sparse", "laplace", {"loc": 0.0, "scale": 0.7}),
        TargetPriorSpec("power_alpha_0p25", "power_scaled_normal", {"loc": 0.0, "scale": 1.0, "alpha": 0.25}),
        TargetPriorSpec("power_alpha_0p50", "power_scaled_normal", {"loc": 0.0, "scale": 1.0, "alpha": 0.50}),
        TargetPriorSpec("power_alpha_2p00", "power_scaled_normal", {"loc": 0.0, "scale": 1.0, "alpha": 2.00}),
        TargetPriorSpec("power_alpha_4p00", "power_scaled_normal", {"loc": 0.0, "scale": 1.0, "alpha": 4.00}),
    ]
