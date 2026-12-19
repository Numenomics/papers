r"""Bayesian logistic regression with Laplace approximation for paper 22.

Demonstrates projected log-weight deletion on a real statistical model:
2D Bayesian logistic regression (intercept and slope) with a N(0, 2^2 I_2)
prior and Laplace proposal Q = N(theta_MAP, H^{-1}), across sample sizes
N in {50, 200, 1000, 5000}.

Because d = 2, 2D Gauss-Hermite quadrature in Laplace-whitened coordinates
computes the exact normalizing constant log Z and exact reverse KL
D = KL(Q || P) (as well as forward KL(P || Q)) to better than 1e-11 accuracy,
verified by comparing order-45 and order-65 grids.

For batch size m = 16, we evaluate:
  - k = 1 spare (one group of n = 17): Monte Carlo estimate of whole-batch
    joint TV(Law(A), P^{\otimes m}) using the exact Rao-Blackwellized output
    density
        g_A(y_1, ..., y_m) = (m + 1) * E_{Y_0 ~ Q}[p_del(Y_0; Y_0, y_1, ..., y_m)]
    integrated against the 2D quadrature law of L(Y_0) and averaged over
    M_MC independent batches from Q^{\otimes m}.
  - k = 4 spares (four balanced groups of l = 4, n_j = 5): Monte Carlo estimate
    of pre-shuffle grouped joint TV from the exact product of group densities
    (which upper-bounds the shuffled TV by data processing) alongside the
    Theorem 1 grouped certificate.

Shows honestly both regimes:
  (a) Large N (N = 1000, 5000): m^2 D is small; projected deletion (and
      power-adjusted VAROPT) cut whole-batch TV sharply relative to raw Laplace
      draws, priority sampling, and unmodified VAROPT, and the Theorem 1 bound
      is nontrivial.
  (b) Small N (N = 50): D is too large for m^2 D << 1; the finite certificate
      exceeds 1 (vacuous) and raw/selected batches alike have substantial error,
      signaling that MCMC or a better proposal is needed.

Usage (from the paper directory):
    uv run -q --with numpy --with scipy python code/python/logistic_example.py
"""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize_scalar
from scipy.special import expit, logsumexp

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


# ---------------------------------------------- logistic model & Laplace fit

def log_post_unnorm(theta: np.ndarray, X: np.ndarray, y: np.ndarray, prior_sd: float) -> np.ndarray:
    """Unnormalized log posterior for theta of shape (..., 2)."""
    eta = np.einsum("...j,nj->...n", theta, X)
    # log(expit(eta)) = -log1p(exp(-eta)); y*eta - logaddexp(0, eta)
    ll = np.sum(y * eta - np.logaddexp(0.0, eta), axis=-1)
    lp = -0.5 * np.sum(theta * theta, axis=-1) / (prior_sd * prior_sd)
    return ll + lp


def fit_laplace(X: np.ndarray, y: np.ndarray, prior_sd: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Newton-Raphson MAP estimate, negative Hessian H, and Cholesky factor L of H^{-1}."""
    theta = np.zeros(X.shape[1], dtype=np.float64)
    inv_var = 1.0 / (prior_sd * prior_sd)
    for _ in range(50):
        eta = X @ theta
        p = expit(eta)
        grad = X.T @ (y - p) - inv_var * theta
        w = p * (1.0 - p)
        H = (X.T * w) @ X + inv_var * np.eye(X.shape[1])
        step = np.linalg.solve(H, grad)
        theta = theta + step
        if np.linalg.norm(step) < 1e-14 and np.linalg.norm(grad) < 1e-13:
            break
    eta = X @ theta
    p = expit(eta)
    w = p * (1.0 - p)
    H = (X.T * w) @ X + inv_var * np.eye(X.shape[1])
    cov = np.linalg.inv(H)
    L = np.linalg.cholesky(cov)
    return theta, H, L


def gauss_hermite_2d(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes Z of shape (order^2, 2) and weights W summing to 1 for N(0, I_2)."""
    x, w = hermgauss(order)
    z1 = math.sqrt(2.0) * x
    w1 = w / math.sqrt(math.pi)
    g1, g2 = np.meshgrid(z1, z1, indexing="ij")
    wg = np.outer(w1, w1)
    Z = np.column_stack([g1.ravel(), g2.ravel()])
    W = wg.ravel()
    return Z, W


def laplace_log_weight_raw(Z: np.ndarray, mu: np.ndarray, L: np.ndarray,
                           X: np.ndarray, y: np.ndarray, prior_sd: float) -> np.ndarray:
    """Unnormalized log(dP_tilde / dQ) at whitened coordinates Z ~ N(0, I_2)."""
    theta = mu + Z @ L.T
    # log q(theta) = -0.5 ||z||^2 + const (constants cancel in normalized log weight)
    return log_post_unnorm(theta, X, y, prior_sd) + 0.5 * np.sum(Z * Z, axis=-1)


def exact_quadrature_law(mu: np.ndarray, L: np.ndarray, X: np.ndarray, y: np.ndarray,
                         prior_sd: float, order: int = 45) -> dict:
    """Compute exact log Z, D = KL(Q||P), KL(P||Q), Var_Q(L), TV(Q,P), and sorted 1D law of L."""
    Z, W = gauss_hermite_2d(order)
    raw = laplace_log_weight_raw(Z, mu, L, X, y, prior_sd)
    log_norm = float(logsumexp(raw, b=W))
    ell = raw - log_norm  # normalized log(dP/dQ) with E_Q[exp(ell)] = 1

    D_rev = float(-np.sum(W * ell))
    P_w = W * np.exp(ell)
    D_fwd = float(np.sum(P_w * ell))
    var_L = float(np.sum(W * (ell + D_rev) ** 2))
    tv_1 = 0.5 * float(np.sum(W * np.abs(np.exp(ell) - 1.0)))

    # Prune negligible-weight quadrature tails (< 1e-14) and sort by ell for fast 1D integration.
    keep = W >= 1e-14
    ell_k = ell[keep]
    W_k = W[keep]
    W_k = W_k / W_k.sum()
    idx = np.argsort(ell_k)
    ell_s = ell_k[idx]
    W_s = W_k[idx]

    return dict(
        log_norm=log_norm,
        D_rev=D_rev,
        D_fwd=D_fwd,
        var_L=var_L,
        tv_1=tv_1,
        ell_s=ell_s,
        W_s=W_s,
        cdf_W=np.cumsum(W_s),
        cdf_WL=np.cumsum(W_s * ell_s),
    )


# -------------------------------------- exact Rao-Blackwellized deletion laws

def p_del_projected_exact(z_grid: np.ndarray, s_sorted: np.ndarray) -> np.ndarray:
    """Exact deletion prob p_0(z) = (t(z, s_1..s_l) - z)_+ for sorted s_1 <= ... <= s_l."""
    l = len(s_sorted)
    cs = np.cumsum(s_sorted)  # cs[r-1] = sum_{i=1}^r s_i
    # Cutpoints c_r = r * s_r - 1 - sum_{i=1}^{r-1} s_i for r = 1..l (strictly increasing).
    # For r = 0 (only z active): z <= c_1 = s_1 - 1, p_0(z) = 1.
    # For 1 <= r <= l: c_r < z <= c_{r+1}, t = (1 + z + cs[r-1]) / (r + 1),
    #   p_0(z) = max(0, (1 + cs[r-1] - r * z) / (r + 1)).
    prev_cs = np.concatenate(([0.0], cs[:-1]))
    r_idx = np.arange(1, l + 1, dtype=np.float64)
    cuts = r_idx * s_sorted - 1.0 - prev_cs  # length l: c_1 .. c_l
    r = np.searchsorted(cuts, z_grid, side="left")  # in 0..l
    out = np.empty_like(z_grid)
    m0 = r == 0
    out[m0] = 1.0
    mpos = ~m0
    rp = r[mpos]
    out[mpos] = np.maximum(0.0, (1.0 + cs[rp - 1] - rp * z_grid[mpos]) / (rp + 1.0))
    return out


def p_del_varopt_exact(w_grid: np.ndarray, w_sorted: np.ndarray) -> np.ndarray:
    """Exact VAROPT deletion prob p_0(w_0) = (1 - tau w_0)_+ for sorted w_1 <= ... <= w_l."""
    l = len(w_sorted)
    cs = np.cumsum(w_sorted)  # S_r = sum_{i=1}^r w_i
    r_idx = np.arange(1, l + 1, dtype=np.float64)
    # Active set {0, 1, ..., r} (r >= 1) iff b_r < w_0 <= b_{r+1}, where b_r = r * w_r - S_r.
    # Note b_1 = 0, so w_0 > 0 always lands in r >= 1.
    cuts = r_idx * w_sorted - cs  # cuts[0] = 0
    r = np.searchsorted(cuts, w_grid, side="left")  # in 1..l (for w_grid > 0)
    r = np.clip(r, 1, l)
    Sr = cs[r - 1]
    return np.maximum(0.0, (Sr - (r - 1.0) * w_grid) / (w_grid + Sr))


def p_del_priority_exact(w_grid: np.ndarray, w_sorted: np.ndarray) -> np.ndarray:
    """Exact priority-sampling deletion prob int_0^1 prod_{i=1}^l min(1, u * w_i / w_0) du."""
    l = len(w_sorted)
    # For fixed w_0, split sorted w_1 <= ... <= w_l into those <= w_0 (always < 1 on [0,1])
    # and those > w_0 (hit 1 at u_i = w_0 / w_i in (0, 1)).
    # Let k be the number of w_i <= w_0. Breakpoints in increasing order are:
    #   u_0 = 0 < u_1 = w_0 / w_l <= u_2 = w_0 / w_{l-1} <= ... <= u_{l-k} = w_0 / w_{k+1} < u_{l-k+1} = 1.
    # On [u_j, u_{j+1}] (0 <= j <= l - k), the first (l - j) items are below 1:
    #   product = (prod_{i=1}^{l-j} (w_i / w_0)) * u^{l - j},
    # whose integral is (prod_{i=1}^{l-j} (w_i / w_0)) * (u_{j+1}^{l-j+1} - u_j^{l-j+1}) / (l - j + 1).
    log_w = np.log(w_sorted)
    log_prod = np.concatenate(([0.0], np.cumsum(log_w)))  # log_prod[m] = sum_{i=1}^m log w_i
    log_w0 = np.log(w_grid)
    k_arr = np.searchsorted(w_sorted, w_grid, side="right")  # count of w_i <= w_0

    out = np.zeros_like(w_grid)
    # Vectorize across distinct k values (at most l + 1 distinct values).
    for k in range(l + 1):
        mask = k_arr == k
        if not np.any(mask):
            continue
        w0 = w_grid[mask]
        lw0 = log_w0[mask]
        m_hi = l - k
        if m_hi == 0:
            # All w_i <= w_0: integral_0^1 (prod w_i / w_0^l) u^l du
            out[mask] = np.exp(log_prod[l] - l * lw0) / (l + 1.0)
            continue
        # u_1 .. u_{m_hi} = w0 / w_l, ..., w0 / w_{k+1}
        # Shape: (n_mask, m_hi + 2) with 0 at left and 1 at right.
        u = np.empty((len(w0), m_hi + 2), dtype=np.float64)
        u[:, 0] = 0.0
        u[:, 1 : m_hi + 1] = w0[:, None] / w_sorted[l - 1 : k - 1 if k > 0 else None : -1][None, :]
        u[:, m_hi + 1] = 1.0
        acc = np.zeros(len(w0), dtype=np.float64)
        for j in range(m_hi + 1):
            deg = l - j
            coeff = np.exp(log_prod[deg] - deg * lw0)
            if deg == 0:
                acc += u[:, j + 1] - u[:, j]
            else:
                acc += coeff * (u[:, j + 1] ** (deg + 1) - u[:, j] ** (deg + 1)) / (deg + 1.0)
        out[mask] = acc
    return out


def verify_deletion_formulas() -> None:
    """Cross-check exact vectorized formulas against direct single-pool definitions."""
    rng = np.random.default_rng(12345)
    s = np.sort(rng.normal(scale=0.35, size=6))
    z_test = np.linspace(-1.5, 1.5, 41)

    # 1. Projected deletion direct check.
    p_fast = p_del_projected_exact(z_test, s)
    p_slow = []
    for z in z_test:
        row = np.sort(np.append(s, z))
        n = len(row)
        t = None
        for j in range(1, n + 1):
            tj = (1.0 + np.sum(row[:j])) / j
            if j == n or tj <= row[j]:
                t = tj
                break
        p_slow.append(max(0.0, t - z))
    err_proj = float(np.max(np.abs(p_fast - np.array(p_slow))))
    need(err_proj < 1e-13, f"projected deletion exact formula verified (max err {err_proj:.1e})")

    # 2. VAROPT direct check.
    w = np.exp(s)
    w_test = np.exp(z_test)
    p_fast = p_del_varopt_exact(w_test, w)
    p_slow = []
    for w0 in w_test:
        row = np.sort(np.append(w, w0))
        n = len(row)
        tau = None
        for j in range(2, n + 1):
            # j active items => sum_{i<j} (1 - tau row_i) = 1 => tau = (j-1)/sum(row[:j])
            tj = (j - 1.0) / np.sum(row[:j])
            if 1.0 - tj * row[j - 1] >= -1e-14 and (j == n or 1.0 - tj * row[j] <= 1e-14):
                tau = tj
                break
        p_slow.append(max(0.0, 1.0 - tau * w0))
    err_varopt = float(np.max(np.abs(p_fast - np.array(p_slow))))
    need(err_varopt < 1e-13, f"VAROPT exact formula verified (max err {err_varopt:.1e})")

    # 3. Priority sampling direct check via Gauss-Legendre numerical quadrature on [0, 1].
    p_fast = p_del_priority_exact(w_test, w)
    u_gl, w_gl = np.polynomial.legendre.leggauss(200)
    u_gl = 0.5 * (u_gl + 1.0)
    w_gl = 0.5 * w_gl
    p_slow = []
    for w0 in w_test:
        ratios = w / w0
        # Split integration at breakpoints for machine accuracy
        bps = sorted([0.0, 1.0] + [1.0 / r for r in ratios if r > 1.0])
        val = 0.0
        for a, b in zip(bps[:-1], bps[1:]):
            uu = a + (b - a) * u_gl
            ww = (b - a) * w_gl
            prod = np.prod(np.minimum(1.0, uu[:, None] * ratios[None, :]), axis=1)
            val += float(np.sum(ww * prod))
        p_slow.append(val)
    err_prio = float(np.max(np.abs(p_fast - np.array(p_slow))))
    need(err_prio < 1e-13, f"priority sampling exact formula verified (max err {err_prio:.1e})")


def one_sided_bound(m: int, quad: dict) -> float:
    """Auxiliary one-sided bound optimized over c in (0, 1) (logged in logistic_summary.csv)."""
    D = quad["D_rev"]
    var_L = quad["var_L"]
    X_s = quad["ell_s"] + D
    W_s = quad["W_s"]

    def obj(c: float) -> float:
        tail = float(np.sum(W_s * np.maximum(0.0, X_s - c / m)))
        lower_term = min(m * var_L / (4.0 * (1.0 - c)), m * D / (-math.expm1(-(1.0 - c))))
        return m * D + m * tail + lower_term

    res = minimize_scalar(obj, bounds=(1e-4, 1.0 - 1e-4), method="bounded")
    return float(res.fun)


def evaluate_selectors(quad: dict, ell_mc: np.ndarray,
                       m: int, k: int) -> dict:
    """Estimate whole-batch joint TV (k=1) or pre-shuffle grouped TV (k>1) via exact Rao-Blackwellized densities."""
    assert m % k == 0
    n_batches = ell_mc.shape[0]
    l = m // k
    n_grp = l + 1
    beta_pow = 1.0 / (1.0 - 1.0 / n_grp)

    ell_s = quad["ell_s"]
    W_s = quad["W_s"]
    w_s = np.exp(ell_s)
    wp_s = np.exp(ell_s * beta_pow)

    # Target density Z_batch = exp(sum_{i=1}^m ell_i).
    Z_batch = np.exp(np.sum(ell_mc, axis=1))

    # Group densities multiplied across the k independent groups of size l.
    g_proj = np.ones(n_batches, dtype=np.float64)
    g_pvar = np.ones(n_batches, dtype=np.float64)
    g_prio = np.ones(n_batches, dtype=np.float64)
    g_varo = np.ones(n_batches, dtype=np.float64)

    for g_idx in range(k):
        block = ell_mc[:, g_idx * l : (g_idx + 1) * l]
        for b in range(n_batches):
            s = np.sort(block[b])
            w = np.exp(s)
            wp = np.exp(s * beta_pow)
            g_proj[b] *= n_grp * float(np.dot(W_s, p_del_projected_exact(ell_s, s)))
            g_pvar[b] *= n_grp * float(np.dot(W_s, p_del_varopt_exact(wp_s, wp)))
            g_prio[b] *= n_grp * float(np.dot(W_s, p_del_priority_exact(w_s, w)))
            g_varo[b] *= n_grp * float(np.dot(W_s, p_del_varopt_exact(w_s, w)))

    def tv_est(g: np.ndarray) -> tuple[float, float, float]:
        # E[(g - Z)_+] = 0.5 * E[|g - Z|] when E[g] = E[Z] = 1.
        # Use 0.5 * |g - Z| and report MC SE plus mean(g) sanity check.
        vals = 0.5 * np.abs(g - Z_batch)
        return float(np.mean(vals)), float(np.std(vals, ddof=1) / math.sqrt(n_batches)), float(np.mean(g))

    out = {
        "Raw Laplace (k = 0)": tv_est(np.ones(n_batches)),
        "Projected deletion": tv_est(g_proj),
        "Power-adjusted VAROPT": tv_est(g_pvar),
        "Priority": tv_est(g_prio),
        "VAROPT": tv_est(g_varo),
    }
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    verify_deletion_formulas()

    prior_sd = 2.0
    theta_true = np.array([-0.6, 1.2], dtype=np.float64)
    N_list = [50, 200, 1000, 5000]
    m = 16
    k_list = [1, 4]
    n_batches = 4000

    # Generate one nested dataset of max(N_list) observations so N increases cleanly.
    rng_data = np.random.default_rng(20261219)
    N_max = max(N_list)
    x_all = rng_data.standard_normal(N_max)
    X_all = np.column_stack([np.ones(N_max), x_all])
    y_all = rng_data.binomial(1, expit(X_all @ theta_true)).astype(np.float64)

    summary_rows = []
    curve_rows = []

    for N in N_list:
        X = X_all[:N]
        y = y_all[:N]
        mu, H, L_chol = fit_laplace(X, y, prior_sd)
        quad45 = exact_quadrature_law(mu, L_chol, X, y, prior_sd, order=45)
        quad65 = exact_quadrature_law(mu, L_chol, X, y, prior_sd, order=65)
        q_err = max(
            abs(quad45["log_norm"] - quad65["log_norm"]),
            abs(quad45["D_rev"] - quad65["D_rev"]),
        )
        need(
            q_err < 1e-11,
            f"N = {N:4d}: 2D Gauss-Hermite (45 vs 65) agrees to {q_err:.1e}; "
            f"D = KL(Q||P) = {quad45['D_rev']:.6g}, KL(P||Q) = {quad45['D_fwd']:.6g}",
        )

        D = quad45["D_rev"]
        os_bnd = one_sided_bound(m, quad45)
        summary_rows.append(
            dict(
                N=N,
                beta0_map=mu[0],
                beta1_map=mu[1],
                D_rev=D,
                D_fwd=quad45["D_fwd"],
                tv_1=quad45["tv_1"],
                var_L=quad45["var_L"],
                bound_k1=(m + 1) * (m + 2) * D / 2.0,
                bound_k4=4 * (4 + 1) * (4 + 2) * D / 2.0,
                bound_onesided_k1=os_bnd,
            )
        )

        # Draw one shared set of n_batches fresh m-batches from Q^{\otimes m} at this N.
        rng_mc = np.random.default_rng(20261219 + 1000 * N)
        Z_mc = rng_mc.standard_normal((n_batches, m, 2))
        ell_mc = laplace_log_weight_raw(Z_mc, mu, L_chol, X, y, prior_sd) - quad45["log_norm"]

        for k in k_list:
            res = evaluate_selectors(quad45, ell_mc, m, k)
            # Check E[g_A] ~ 1 for every selector.
            for name, (tv_val, se_val, mean_g) in res.items():
                need(abs(mean_g - 1.0) < 0.04,
                     f"N = {N:5d}, k = {k}, {name}: mean(g) = {mean_g:.5f} close to 1")
                curve_rows.append(
                    dict(
                        N=N,
                        m=m,
                        k=k,
                        D_rev=D,
                        series=name,
                        tv=tv_val,
                        se=se_val,
                        mean_g=mean_g,
                    )
                )
            bnd = (m + 1) * (m + 2) * D / 2.0 if k == 1 else k * (m // k + 1) * (m // k + 2) * D / 2.0
            curve_rows.append(
                dict(N=N, m=m, k=k, D_rev=D, series="Theorem 1 bound", tv=bnd, se=0.0, mean_g=1.0)
            )
            say(
                f"     N = {N:5d}, m = {m}, k = {k}: "
                f"Raw = {res['Raw Laplace (k = 0)'][0]:.5f} (±{res['Raw Laplace (k = 0)'][1]:.5f}), "
                f"Proj = {res['Projected deletion'][0]:.5f} (±{res['Projected deletion'][1]:.5f}), "
                f"Prio = {res['Priority'][0]:.5f}, "
                f"VAROPT = {res['VAROPT'][0]:.5f}, "
                f"PowVAR = {res['Power-adjusted VAROPT'][0]:.5f}, "
                f"Thm1 = {bnd:.5f}"
            )
            # Sanity check: Projected deletion TV never exceeds Theorem 1 bound (modulo MC SE).
            proj_tv, proj_se, _ = res["Projected deletion"]
            need(
                proj_tv - 3.0 * proj_se <= bnd,
                f"N = {N:5d}, k = {k}: projected deletion TV ({proj_tv:.5f}) <= Theorem 1 bound ({bnd:.5f})",
            )

    with open(RESULTS / "logistic_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(RESULTS / "logistic_laplace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    (RESULTS / "logistic_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
