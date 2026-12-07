"""Upgrade 2: Loopy 3x3 Coupled Grid (d=9, treewidth 3) Sparse Stein-SOS
and Harlequin #51-style Validated Adaptive Taylor Quadrature Baseline across d=1, 2, 9.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import time
import numpy as np
from scipy import integrate

from stein_sos import (
    Interval,
    Poly,
    correlative_sparsity_graph,
    chordal_cliques_from_graph,
    eval_poly,
    eval_poly_interval,
    monomial_poly,
    poly_partial,
    solve_dense_stein_sos,
    solve_sparse_stein_sos,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "data"


# ---------------------------------------------------------------------------
# Harlequin #51-style Validated Adaptive First-Order Taylor Quadrature
# ---------------------------------------------------------------------------

def _log_f1(x: np.ndarray) -> np.ndarray:
    """log(expm1(x) / x) = log int_0^1 exp(x u) du."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1e-8
    big = x > 650.0
    gen = ~small & ~big
    xs = np.where(small | big, 1.0, x)
    with np.errstate(all="ignore"):
        r = np.expm1(xs) / xs
        out_gen = np.log(np.where(r > 0.0, r, 1.0))
    out_small = np.log1p(0.5 * np.where(small, x, 0.0))
    xb = np.where(big, x, 1.0)
    with np.errstate(all="ignore"):
        out_big = xb - np.log(xb)
    return np.where(small, out_small, np.where(gen, out_gen, out_big))


def _exp_clip(x: np.ndarray) -> np.ndarray:
    return np.exp(np.minimum(x, 690.0))


def _seg_int(g: np.ndarray, t1: np.ndarray, t2: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """Exact closed-form int_{t1}^{t2} (t + w)^k exp(g t) dt for k in {0, 1, 2}."""
    gs = np.where(np.abs(g) < 1e-13, np.where(g < 0, -1e-13, 1e-13), g)
    ell = t2 - t1
    x = gs * ell
    a = w + t1
    small = np.abs(x) < 1e-5
    F1 = 1.0 + x / 2.0 + x * x / 6.0
    F2 = 0.5 + x / 3.0 + x * x / 8.0
    F3 = 1.0 / 3.0 + x / 4.0 + x * x / 10.0
    ef = _exp_clip(gs * t1)
    J0s = ef * ell * F1
    J1s = ef * ell * (a * F1 + ell * F2)
    J2s = ef * ell * (a * a * F1 + 2.0 * a * ell * F2 + ell * ell * F3)

    eM = np.minimum(np.maximum(gs * t1, gs * t2), 700.0)
    E1 = np.exp(gs * t1 - eM)
    E2 = np.exp(gs * t2 - eM)
    em = _exp_clip(eM)
    J0g = (E2 - E1) / gs * em
    J1g = ((t2 + w) * E2 - (t1 + w) * E1) / gs * em - J0g / gs
    J2g = ((t2 + w) ** 2 * E2 - (t1 + w) ** 2 * E1) / gs * em - 2.0 * J1g / gs
    if k == 0:
        return np.where(small, J0s, J0g)
    if k == 1:
        return np.where(small, J1s, J1g)
    return np.where(small, J2s, J2g)


def _widen(lo: float, hi: float, safety: float = 3e-12) -> tuple[float, float]:
    return lo - safety * abs(lo) - 1e-15, hi + safety * abs(hi) + 1e-15


def validated_taylor_quadrature(
    dim: int,
    eval_point_fn,
    eval_grad_interval_fn,
    target_coord: int = 0,
    box_budget: int = 60000,
    max_time_sec: float = 10.0,
    width_target: float = 1e-10,
) -> dict:
    """Harlequin #51-style adaptive first-order mean-value Taylor quadrature on [-1, 1]^dim.

    Returns certified enclosures for E[x_{target_coord}] and log Z using adaptive
    worst-first branch-and-bound with exact 1D exponential surrogate integrals.
    """
    t0 = time.perf_counter()

    # Initial boxes: split along coordinate 0 at 0 (or full box if dim > 4 to avoid 2^d explosion)
    if dim <= 2:
        # 2^dim sign-pure octants
        grids = np.meshgrid(*[np.array([-1.0, 0.0])] * dim, indexing="ij")
        lo = np.column_stack([g.ravel() for g in grids])
        hi = lo + 1.0
    else:
        lo = np.full((1, dim), -1.0, dtype=np.float64)
        hi = np.full((1, dim), 1.0, dtype=np.float64)

    # Estimate log-shift from a few probe points
    rng = np.random.default_rng(42)
    probes = np.vstack([np.zeros((1, dim)), rng.uniform(-0.9, 0.9, size=(min(512, 32 * dim), dim))])
    shift = float(np.max(eval_point_fn(probes)))

    def eval_batch(b_lo: np.ndarray, b_hi: np.ndarray) -> dict:
        c = 0.5 * (b_lo + b_hi)
        h = 0.5 * (b_hi - b_lo)
        lp_c = eval_point_fn(c)
        g_lo, g_hi = eval_grad_interval_fn(b_lo, b_hi)
        lh = np.log(h)
        s_lo = g_lo * h
        s_hi = g_hi * h
        LI_lo = np.logaddexp(lh + _log_f1(s_lo), lh + _log_f1(-s_hi))
        LI_hi = np.logaddexp(lh + _log_f1(s_hi), lh + _log_f1(-s_lo))
        sc = lp_c - shift
        zs_lo = _exp_clip(sc + np.sum(LI_lo, axis=1))
        zs_hi = _exp_clip(sc + np.sum(LI_hi, axis=1))
        return {
            "lo": b_lo, "hi": b_hi, "c": c, "h": h,
            "LI_lo": LI_lo, "LI_hi": LI_hi,
            "g_lo": g_lo, "g_hi": g_hi,
            "sc": sc, "zs_lo": zs_lo, "zs_hi": zs_hi,
        }

    def assemble(b: dict) -> tuple[float, float, float, float]:
        # Re-shift safely for numerical stability
        z_lo_sum = float(np.sum(b["zs_lo"]))
        z_hi_sum = float(np.sum(b["zs_hi"]))
        z_lo_s, z_hi_s = _widen(z_lo_sum, z_hi_sum)
        if z_lo_s <= 0.0:
            logz_lo = -math.inf
        else:
            logz_lo = shift + math.log(z_lo_s)
        logz_hi = shift + math.log(max(z_hi_s, 1e-300))

        # Exact 1D surrogate moments along target_coord (m = 0)
        c, h = b["c"], b["h"]
        d = target_coord
        cd, hd = c[:, d], h[:, d]
        tm = np.clip(-cd, -hd, hd)
        s1 = np.minimum(tm, 0.0)
        s2 = np.maximum(tm, 0.0)
        t1 = np.stack([-hd, s1, s2], axis=-1)
        t2 = np.stack([s1, s2, hd], axis=-1)
        slope_lo = np.where(t1 >= 0.0, b["g_lo"][:, d : d + 1], b["g_hi"][:, d : d + 1])
        slope_hi = np.where(t1 >= 0.0, b["g_hi"][:, d : d + 1], b["g_lo"][:, d : d + 1])
        wn = cd[:, None]
        pos = t1 >= tm[:, None]
        J1L = _seg_int(slope_lo, t1, t2, wn, 1)
        J1U = _seg_int(slope_hi, t1, t2, wn, 1)
        N_L = np.sum(np.where(pos, J1L, J1U), axis=-1)
        N_U = np.sum(np.where(pos, J1U, J1L), axis=-1)

        # Product over all other coordinates j != d
        other_lo = np.sum(b["LI_lo"], axis=1) - b["LI_lo"][:, d]
        other_hi = np.sum(b["LI_hi"], axis=1) - b["LI_hi"][:, d]
        fac_lo = _exp_clip(b["sc"] + other_lo)
        fac_hi = _exp_clip(b["sc"] + other_hi)

        # Multiply [N_L, N_U] by positive [fac_lo, fac_hi]
        m1_lo = float(np.sum(np.where(N_L >= 0.0, N_L * fac_lo, N_L * fac_hi)))
        m1_hi = float(np.sum(np.where(N_U >= 0.0, N_U * fac_hi, N_U * fac_lo)))
        m1_lo_s, m1_hi_s = _widen(m1_lo, m1_hi)

        if z_lo_s <= 0.0:
            ex_lo, ex_hi = -1.0, 1.0
        else:
            cands = [m1_lo_s / z_lo_s, m1_lo_s / z_hi_s, m1_hi_s / z_lo_s, m1_hi_s / z_hi_s]
            ex_lo = max(-1.0, min(cands))
            ex_hi = min(1.0, max(cands))
        return ex_lo, ex_hi, logz_lo, logz_hi

    b = eval_batch(lo, hi)
    n_evals = len(lo)

    for _ in range(400):
        ex_lo, ex_hi, lz_lo, lz_hi = assemble(b)
        if (ex_hi - ex_lo) <= width_target and (lz_hi - lz_lo) <= width_target:
            break
        if n_evals >= box_budget or (time.perf_counter() - t0) >= max_time_sec:
            break

        # Priority: certified Z width per box
        err = b["zs_hi"] - b["zs_lo"]
        max_split = min(4000, max(1, (box_budget - n_evals) // 2))
        n_active = len(err)
        k_split = min(n_active, max_split)
        if k_split == n_active:
            sel = np.arange(n_active)
            keep = np.array([], dtype=int)
        else:
            part = np.argpartition(err, n_active - k_split)
            keep = part[: n_active - k_split]
            sel = part[n_active - k_split :]

        # Choose split coordinate maximizing LI_hi - LI_lo
        coord_err = b["LI_hi"][sel] - b["LI_lo"][sel]
        split_d = np.argmax(coord_err, axis=1)

        s_lo = b["lo"][sel]
        s_hi = b["hi"][sel]
        mid = 0.5 * (s_lo + s_hi)

        left_lo = s_lo.copy()
        left_hi = s_hi.copy()
        right_lo = s_lo.copy()
        right_hi = s_hi.copy()
        idx_arange = np.arange(len(sel))
        left_hi[idx_arange, split_d] = mid[idx_arange, split_d]
        right_lo[idx_arange, split_d] = mid[idx_arange, split_d]

        new_lo = np.vstack([left_lo, right_lo])
        new_hi = np.vstack([left_hi, right_hi])
        nb = eval_batch(new_lo, new_hi)
        n_evals += len(new_lo)

        if len(keep) > 0:
            b = {k: np.concatenate([b[k][keep], nb[k]], axis=0) for k in b}
        else:
            b = nb

    ex_lo, ex_hi, lz_lo, lz_hi = assemble(b)
    elapsed = time.perf_counter() - t0
    return {
        "ex_lo": ex_lo,
        "ex_hi": ex_hi,
        "ex_width": ex_hi - ex_lo,
        "logz_lo": lz_lo,
        "logz_hi": lz_hi,
        "logz_width": lz_hi - lz_lo,
        "n_boxes_eval": n_evals,
        "n_leaves": len(b["lo"]),
        "time_sec": elapsed,
    }


def make_poly_oracle(dim: int, V_poly: Poly):
    """Build (eval_point_fn, eval_grad_interval_fn) for any polynomial V_poly."""
    dV = [poly_partial(V_poly, i) for i in range(dim)]

    def eval_pt(pts: np.ndarray) -> np.ndarray:
        return eval_poly(pts, V_poly)

    def eval_grad_iv(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = [Interval(lo[:, i], hi[:, i]) for i in range(dim)]
        g_lo = np.zeros_like(lo)
        g_hi = np.zeros_like(hi)
        for i in range(dim):
            iv = eval_poly_interval(boxes, dV[i])
            g_lo[:, i] = iv.lo
            g_hi[:, i] = iv.hi
        return g_lo, g_hi

    return eval_pt, eval_grad_iv


# ---------------------------------------------------------------------------
# Loopy 3x3 Coupled Grid (d=9, treewidth 3)
# ---------------------------------------------------------------------------

def build_3x3_grid_poly(coupling: float = 0.6) -> tuple[Poly, list[tuple[int, int]]]:
    """Build V(x) on [-1, 1]^9 for a 3x3 coupled grid (12 edges, treewidth 3)."""
    dim = 9
    V: Poly = {}
    for i in range(dim):
        b_i = 0.7 if (i % 2 == 0) else -0.5
        a3 = [0] * dim; a3[i] = 3
        a2 = [0] * dim; a2[i] = 2
        a1 = [0] * dim; a1[i] = 1
        V[tuple(a3)] = -0.8
        V[tuple(a2)] = -1.5
        V[tuple(a1)] = b_i

    edges: list[tuple[int, int]] = []
    for r in range(3):
        for c in range(3):
            u = 3 * r + c
            if c + 1 < 3:
                edges.append((u, u + 1))
            if r + 1 < 3:
                edges.append((u, u + 3))

    for u, v in edges:
        a = [0] * dim
        a[u] = 1
        a[v] = 1
        V[tuple(a)] = coupling
    return V, edges


def exact_3x3_grid_reference(coupling: float = 0.6, n_gl: int = 20) -> tuple[float, float]:
    """Exact high-precision reference for E[x_4] and log Z on the 3x3 grid via
    row-by-row transfer-matrix / tensor-network contraction (treewidth 3).
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_gl)

    def v_unary(i: int, x: np.ndarray) -> np.ndarray:
        b_i = 0.7 if (i % 2 == 0) else -0.5
        return -0.8 * x**3 - 1.5 * x**2 + b_i * x

    # Edge kernel K(x, y) = exp(coupling * x * y)
    K = np.exp(coupling * np.outer(nodes, nodes))  # (n, n)

    # Row potentials: R_r(x0, x1, x2) = w0 w1 w2 exp(u0 + u1 + u2 + c*x0*x1 + c*x1*x2)
    def row_tensor(r: int, extra_center: np.ndarray | None = None) -> np.ndarray:
        i0, i1, i2 = 3 * r, 3 * r + 1, 3 * r + 2
        u0 = weights * np.exp(v_unary(i0, nodes))
        u1 = weights * np.exp(v_unary(i1, nodes))
        if extra_center is not None:
            u1 = u1 * extra_center
        u2 = weights * np.exp(v_unary(i2, nodes))
        # shape (n, n, n)
        return (
            u0[:, None, None]
            * u1[None, :, None]
            * u2[None, None, :]
            * K[:, :, None]
            * K[None, :, :]
        )

    # Contract row 0 -> row 1 via 3 separable 1D matrix-vector products along axes 0, 1, 2
    # Wait: vertical edges are (0,3), (1,4), (2,5), which is K x K x K!
    def apply_vertical(T: np.ndarray) -> np.ndarray:
        # T has shape (n, n, n); apply K along axis 0, then 1, then 2 -> O(n^4)!
        T1 = np.tensordot(K, T, axes=([1], [0]))          # (n, n, n)
        T2 = np.tensordot(K, T1, axes=([1], [1]))         # (n, n, n) -> transpose (1,0,2)
        T2 = np.transpose(T2, (1, 0, 2))
        T3 = np.tensordot(K, T2, axes=([1], [2]))         # (n, n, n) -> transpose (1,2,0)
        return np.transpose(T3, (1, 2, 0))

    R0 = row_tensor(0)
    R1 = row_tensor(1)
    R1_x4 = row_tensor(1, extra_center=nodes)
    R2 = row_tensor(2)

    msg_top = apply_vertical(R0)      # (n, n, n)
    msg_bot = apply_vertical(R2)      # (n, n, n)
    Z = float(np.sum(msg_top * R1 * msg_bot))
    num = float(np.sum(msg_top * R1_x4 * msg_bot))
    return num / Z, math.log(Z)


def run_exp_grid_and_quad():
    print("=" * 72)
    print("UPGRADE 2: Loopy 3x3 Coupled Grid (d=9) + #51 Validated Quadrature Baseline")
    print("=" * 72)

    # 2a. Verify 3x3 grid reference to machine precision (n_gl=16 vs 24)
    ex4_16, lz_16 = exact_3x3_grid_reference(coupling=0.6, n_gl=16)
    ex4_24, lz_24 = exact_3x3_grid_reference(coupling=0.6, n_gl=24)
    print(f"3x3 grid reference (n_gl=16): E[x_5]={ex4_16:.12f}, log Z={lz_16:.12f}")
    print(f"3x3 grid reference (n_gl=24): E[x_5]={ex4_24:.12f}, log Z={lz_24:.12f} (diff={abs(ex4_24-ex4_16):.2e})")
    assert abs(ex4_24 - ex4_16) < 1e-13

    V_grid, edges = build_3x3_grid_poly(coupling=0.6)
    f_center = monomial_poly(9, {4: 1}, coeff=1.0)

    # Cliques:
    # (a) Edge cliques (12 cliques of size 2)
    edge_cliques = [[u, v] for u, v in edges]
    # (b) 2x2 Plaquette cliques (4 overlapping cliques of size 4 covering all 12 edges and 4 cycles)
    plaquette_cliques = [
        [0, 1, 3, 4],
        [1, 2, 4, 5],
        [3, 4, 6, 7],
        [4, 5, 7, 8],
    ]
    # (c) Automatic chordal extension cliques
    adj = correlative_sparsity_graph(9, V_grid)
    auto_chordal = chordal_cliques_from_graph(9, adj)
    print(f"Auto chordal cliques (size {max(len(c) for c in auto_chordal)}): {auto_chordal}")

    grid_rows = []
    configs = [
        ("edge_cliques_size2", edge_cliques, 3),
        ("edge_cliques_size2", edge_cliques, 4),
        ("plaquette_cliques_size4", plaquette_cliques, 3),
        ("chordal_ext_size4", auto_chordal, 3),
    ]
    for name, cliques, order in configs:
        b = solve_sparse_stein_sos(9, V_grid, f_center, order=order, cliques=cliques)
        ok = b.contains(ex4_24)
        assert ok, f"Containment failure on {name} r={order}: [{b.cert_lo}, {b.cert_hi}] vs {ex4_24}"
        print(
            f"3x3 Grid {name:24s} r={order}: "
            f"E[x_5] in [{b.cert_lo:.5f}, {b.cert_hi:.5f}] (w={b.width:.5f}), "
            f"moms={b.n_moments}, stein={b.n_stein_eqs}, blks={b.n_psd_blocks}, max_blk={b.max_block_size}, "
            f"res={max(b.residual_l1_lo, b.residual_l1_hi):.2e}, time={b.solve_time_sec:.2f}s"
        )
        grid_rows.append({
            "config": name,
            "dim": 9,
            "order": order,
            "n_cliques": len(cliques),
            "max_clique_size": max(len(c) for c in cliques),
            "n_moments": b.n_moments,
            "n_stein_eqs": b.n_stein_eqs,
            "n_psd_blocks": b.n_psd_blocks,
            "max_block_size": b.max_block_size,
            "dense_moments": math.comb(9 + 2 * order, 2 * order),
            "dense_block_size": math.comb(9 + order, order),
            "cert_lo": b.cert_lo,
            "cert_hi": b.cert_hi,
            "truth": ex4_24,
            "width": b.width,
            "max_res_l1": max(b.residual_l1_lo, b.residual_l1_hi),
            "time_sec": b.solve_time_sec,
            "contains_truth": ok,
        })

    out_grid = RESULTS_DIR / "exp_tier1_3x3_grid.csv"
    with out_grid.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grid_rows[0].keys()))
        w.writeheader()
        w.writerows(grid_rows)
    print(f"Saved {out_grid}")

    # 2b. Validated Adaptive Taylor Quadrature (#51-style) Baseline across d=1, 2, 9
    print("\n--- Validated Adaptive Taylor Quadrature (#51-style) Crossover Benchmark ---")
    quad_rows = []

    # Targets:
    V_1d_skew: Poly = {(4,): -2.0, (3,): -1.5, (2,): 0.5, (1,): 1.2}
    V_1d_mod: Poly = {(4,): -6.0, (2,): 6.5, (1,): 0.8}
    V_1d_deep: Poly = {(4,): -36.0, (2,): 39.6, (1,): 0.5}
    V_2d_coupled: Poly = {
        (4, 0): -3.0, (2, 0): 2.5, (1, 0): 0.6,
        (0, 4): -3.0, (0, 2): 2.5, (0, 1): -0.5,
        (1, 1): 1.5,
    }

    # References for d=1, 2
    def ref_1d(V_p):
        xs = np.linspace(-1.0, 1.0, 2001)
        vmax = float(np.max(eval_poly(xs[:, None], V_p)))
        Z, _ = integrate.quad(lambda x: math.exp(float(eval_poly(np.array([[x]]), V_p)[0]) - vmax), -1, 1, epsabs=1e-13, epsrel=1e-13, limit=200)
        num, _ = integrate.quad(lambda x: x * math.exp(float(eval_poly(np.array([[x]]), V_p)[0]) - vmax), -1, 1, epsabs=1e-13, epsrel=1e-13, limit=200)
        return num / Z, vmax + math.log(Z)

    def ref_2d(V_p):
        nodes, weights = np.polynomial.legendre.leggauss(80)
        X, Y = np.meshgrid(nodes, nodes, indexing="ij")
        W = np.outer(weights, weights).ravel()
        pts = np.column_stack([X.ravel(), Y.ravel()])
        vv = eval_poly(pts, V_p)
        vm = float(np.max(vv))
        pu = np.exp(vv - vm) * W
        Z = float(np.sum(pu))
        return float(np.sum(pts[:, 0] * pu) / Z), vm + math.log(Z)

    targets = [
        ("1d_skewed_quartic", 1, V_1d_skew, 0, *ref_1d(V_1d_skew), 0.000031, 0.030),
        ("1d_bimodal_moderate", 1, V_1d_mod, 0, *ref_1d(V_1d_mod), 0.00662, 0.049),
        ("1d_bimodal_deep", 1, V_1d_deep, 0, *ref_1d(V_1d_deep), 0.03098, 2.55),  # basin-partitioned general TI M=100
        ("2d_coupled_quartic", 2, V_2d_coupled, 0, *ref_2d(V_2d_coupled), 0.11068, 1.54),
        ("9d_3x3_coupled_grid", 9, V_grid, 4, ex4_24, lz_24, grid_rows[2]["width"], grid_rows[2]["time_sec"]),
    ]

    for name, dim, V_p, coord, true_ex, true_lz, sos_w, sos_t in targets:
        ep, egi = make_poly_oracle(dim, V_p)
        res = validated_taylor_quadrature(
            dim, ep, egi, target_coord=coord, box_budget=60000, max_time_sec=10.0, width_target=1e-10
        )
        ok_ex = res["ex_lo"] <= true_ex <= res["ex_hi"]
        ok_lz = res["logz_lo"] <= true_lz <= res["logz_hi"]
        assert ok_ex, f"#51 E[x] violation on {name}: [{res['ex_lo']}, {res['ex_hi']}] vs {true_ex}"
        assert ok_lz, f"#51 log Z violation on {name}: [{res['logz_lo']}, {res['logz_hi']}] vs {true_lz}"
        print(
            f"#51 Quad {name:20s} (d={dim}): "
            f"E[x] width={res['ex_width']:.3e} (Stein-SOS={sos_w:.3e}), "
            f"log Z width={res['logz_width']:.3e}, evals={res['n_boxes_eval']}, time={res['time_sec']:.3f}s"
        )
        quad_rows.append({
            "target": name,
            "dim": dim,
            "quad_ex_lo": res["ex_lo"],
            "quad_ex_hi": res["ex_hi"],
            "quad_ex_width": res["ex_width"],
            "quad_logz_lo": res["logz_lo"],
            "quad_logz_hi": res["logz_hi"],
            "quad_logz_width": res["logz_width"],
            "quad_box_evals": res["n_boxes_eval"],
            "quad_time_sec": res["time_sec"],
            "stein_sos_ex_width": sos_w,
            "stein_sos_time_sec": sos_t,
            "truth_ex": true_ex,
            "truth_logz": true_lz,
            "contains_truth": ok_ex and ok_lz,
        })

    out_quad = RESULTS_DIR / "exp_tier1_quadrature_crossover.csv"
    with out_quad.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(quad_rows[0].keys()))
        w.writeheader()
        w.writerows(quad_rows)
    print(f"Saved {out_quad}")


if __name__ == "__main__":
    run_exp_grid_and_quad()
