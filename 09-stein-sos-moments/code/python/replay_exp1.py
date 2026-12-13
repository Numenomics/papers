"""Replay the archived dense quartic certificates with NumPy and no conic solver."""

import csv
from pathlib import Path

import numpy as np

from stein_sos import DualCertificate, multi_indices, verify_dual_certificate

DATA = Path(__file__).resolve().parents[2] / "results" / "data"
POTENTIALS = {
    "1d_skewed_quartic": {(4,): -2, (3,): -1.5, (2,): 0.5, (1,): 1.2},
    "1d_bimodal_moderate": {(4,): -6, (2,): 6.5, (1,): 0.8},
    "1d_bimodal_deep": {(4,): -36, (2,): 39.6, (1,): 0.5},
    "2d_coupled_quartic": {
        (4, 0): -3, (2, 0): 2.5, (1, 0): 0.6,
        (0, 4): -3, (0, 2): 2.5, (0, 1): -0.5, (1, 1): 1.5,
    },
}
POWERS = {"E[x]": (1,), "E[x^2]": (2,), "E[x1]": (1, 0),
          "E[x1^2]": (2, 0), "E[x1*x2]": (1, 1)}


def replay() -> None:
    seen = set()
    with np.load(DATA / "certificates_exp1.npz") as archive, (DATA / "exp1_convergence.csv").open() as f:
        for row in csv.DictReader(f):
            dim, order = int(row["dim"]), int(row["order"])
            target, obs = row["target"], row["observable"]
            # Every partial derivative in this panel has degree three.
            tests = [(i, beta) for i in range(dim) for beta in multi_indices(dim, 2 * order - 5)]
            key = f"{target}_{obs}_r{order}"
            residuals = []
            for side, sign in (("lo", 1), ("hi", -1)):
                prefix = f"{key}__{side}__"
                cert = DualCertificate(
                    dim, order, [list(range(dim))], archive[prefix + "gamma"].item(),
                    tests, archive[prefix + "lam"],
                    [archive[f"{prefix}B{i}"] for i in range(dim + 1)], sign,
                )
                bound, residual = verify_dual_certificate(dim, POTENTIALS[target], {POWERS[obs]: 1}, cert)
                if sign * bound != float(row[f"cert_{side}"]):
                    raise ValueError(f"Endpoint mismatch for {key} {side}")
                residuals.append(residual)
            if max(residuals) != float(row["residual_l1"]):
                raise ValueError(f"Residual mismatch for {key}")
            seen.add(key)
    if len(seen) != 50:
        raise ValueError(f"Expected 50 distinct rows, found {len(seen)}")
    print("Replayed 100 endpoints and 50 residual norms.")


if __name__ == "__main__":
    replay()
