"""Transition curve F(r, s) and Lebedev-free bound U(r, s) for paper 22.

Computes the sharp worst-case transition F(r, s) of Theorem 4 and the direct
Lebedev-free upper bound U(r, s) = (sqrt(r^2 + 2 s^2) - r) / 2, checks the
inequality F(r, s) <= U(r, s) <= sqrt(e/2) F(r, s) and the monotonicity of
U/F in r/s, and writes results/transition.csv and results/transition_log.txt.

Usage (from the paper directory):
    uv run -q --with numpy --with scipy python code/python/transition.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
LOG: list[str] = []


def say(line: str) -> None:
    print(line)
    LOG.append(line)


def need(ok: bool, message: str) -> None:
    if not ok:
        say("FAIL " + message)
        sys.exit(1)
    say("PASS " + message)


def F_transition(r: float, s: float) -> float:
    """Sharp transition F(r, s) = max_{lam >= 0} exp(-lam) * (s*sqrt(2*lam) - r*lam)."""
    res = minimize_scalar(
        lambda lam: -math.exp(-lam) * (s * math.sqrt(2.0 * lam) - r * lam),
        bounds=(0.0, 0.5),
        method="bounded",
        options=dict(xatol=1e-14),
    )
    return -float(res.fun)


def U_transition(r: float, s: float) -> float:
    """Lebedev-free upper bound U(r, s) = (sqrt(r^2 + 2*s^2) - r) / 2."""
    return (math.sqrt(r * r + 2.0 * s * s) - r) / 2.0


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    ratios = np.logspace(-3, 3, 121)
    f_vals = [F_transition(float(rho), 1.0) for rho in ratios]
    u_vals = [U_transition(float(rho), 1.0) for rho in ratios]
    quot = [u / f for u, f in zip(u_vals, f_vals)]

    ok_bounds = all(
        f <= u * (1.0 + 1e-10) and u <= math.sqrt(math.e / 2.0) * f * (1.0 + 1e-10)
        for f, u in zip(f_vals, u_vals)
    )
    need(ok_bounds, "F(r, s) <= U(r, s) <= sqrt(e/2) F(r, s) on 121 ratios r/s in [1e-3, 1e3]")

    ok_mono = all(a >= b - 1e-9 for a, b in zip(quot, quot[1:]))
    need(ok_mono, "U(r, s) / F(r, s) decreases monotonically in r/s toward 1")
    say(
        f"     max U/F = {max(quot):.8f} (sqrt(e/2) = {math.sqrt(math.e / 2.0):.8f}), "
        f"min U/F = {min(quot):.8f}"
    )

    # Check both asymptotes: F(r, 1) -> 1/sqrt(e) as r -> 0, and 2*r*F(r, 1) -> 1 as r -> inf.
    f_small = F_transition(1e-4, 1.0)
    f_large = F_transition(1e3, 1.0)
    need(
        abs(f_small - math.exp(-0.5)) < 2e-4,
        f"small r/s limit: F(1e-4, 1) = {f_small:.8f} vs 1/sqrt(e) = {math.exp(-0.5):.8f}",
    )
    need(
        abs(2.0 * 1e3 * f_large - 1.0) < 2e-6,
        f"large r/s limit: 2 r F(r, 1) = {2.0 * 1e3 * f_large:.8f} at r/s = 1000",
    )

    with open(RESULTS / "transition.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ratio", "series", "value"])
        for rho in np.logspace(-2, 2, 121):
            w.writerow([f"{rho:.6g}", "F (sharp)", f"{F_transition(float(rho), 1.0):.10g}"])
            w.writerow([f"{rho:.6g}", "U (direct)", f"{U_transition(float(rho), 1.0):.10g}"])
            w.writerow([f"{rho:.6g}", "s/(2r)", f"{1.0 / (2.0 * float(rho)):.10g}"])
            w.writerow([f"{rho:.6g}", "1/sqrt(e)", f"{1.0 / math.sqrt(math.e):.10g}"])

    (RESULTS / "transition_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
