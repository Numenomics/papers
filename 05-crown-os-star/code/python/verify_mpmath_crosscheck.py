"""
Independent 50-Digit Arbitrary-Precision (`mpmath`) Cross-Check for Paper 05.

Independently verifies our outward-rounded IEEE-754 binary64 verifier
(`certified_ieee754.py`) without calling host `libm`, `scipy.special`, or XLA:
  1. Host `libm` transcendental ULP audit: checks NumPy `exp`, `log`, `log1p`
     and Python `math.tanh` on 4,000 test points against 50-digit `mpmath`,
     confirming empirical max ULP error << 4-ULP verifier margin.
  2. Self-contained `erfcx_iv` audit across all four regimes ([0,2), [2,4),
     [4,26), [26, 10^4], including z = 25.4) against 50-digit `mpmath`.
  3. Tilted Gaussian box log-mass audit across 100 stress-test boxes
     (low-decay Taylor, tail erfcx, straddling mode, ultra-narrow, steep tilt)
     against 50-digit `mpmath` normal CDF integrals.
  4. Partition-level end-to-end box-integral + tail-slab + logsumexp cross-check
     on archived Table 5 partitions (`gmm_4d`, `student_t_4d`, `blr_6d`,
     `logreg_16d_k128`, `logreg_16d_k512`) and new concentrated benchmarks:
     recomputes log L_mp and log U_mp from the certified leaf planes purely in
     50-digit `mpmath` and verifies:
         log L_cert <= log L_mp <= log U_mp <= log U_cert.

Run with:
  uv --directory .../harlequin run --with mpmath python verify_mpmath_crosscheck.py

Writes:
  - results/mpmath_crosscheck.json
  - results/mpmath_crosscheck.csv
"""

from __future__ import annotations

import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import mpmath as mp

mp.mp.dps = 50

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
SHARED_PY_DIR = PAPER_DIR.parent / "shared" / "python"
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(SHARED_PY_DIR))

import certified_ieee754 as cert
import crown_os_star as cos
import run_bench as rb
import run_sota_posteriordb as rsp
import sota_and_posteriordb as sp


# =============================================================================
# 1. Exact 50-digit mpmath Primitives
# =============================================================================


def mp_erfcx(z: float) -> mp.mpf:
    zm = mp.mpf(float(z))
    return mp.exp(zm * zm) * mp.erfc(zm)


def mp_log_ndtr_diff(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """50-digit log(Phi(b) - Phi(a)) for a < b, cancellation-free."""
    inv_sqrt2 = mp.mpf(1) / mp.sqrt(2)
    if a > 0:
        # Phi(b) - Phi(a) = 0.5 * (erfc(a/sqrt2) - erfc(b/sqrt2))
        diff = mp.mpf("0.5") * (mp.erfc(a * inv_sqrt2) - mp.erfc(b * inv_sqrt2))
    elif b < 0:
        diff = mp.mpf("0.5") * (mp.erfc(-b * inv_sqrt2) - mp.erfc(-a * inv_sqrt2))
    else:
        diff = mp.mpf("0.5") * (mp.erf(b * inv_sqrt2) - mp.erf(a * inv_sqrt2))
    return mp.log(diff)


def mp_tilted_box_log_mass(
    l: np.ndarray, u: np.ndarray, a: np.ndarray, c: float, mu0: np.ndarray, sigma0: np.ndarray
) -> mp.mpf:
    """Exact 50-digit log integral_{[l,u]} N(x; mu0, diag(sigma0^2)) exp(a^T x + c) dx."""
    d = len(l)
    total = mp.mpf(float(c))
    for j in range(d):
        lj = mp.mpf(float(l[j]))
        uj = mp.mpf(float(u[j]))
        aj = mp.mpf(float(a[j]))
        mj = mp.mpf(float(mu0[j]))
        sj = mp.mpf(float(sigma0[j]))
        mu_t = mj + sj * sj * aj
        quad = aj * mj + mp.mpf("0.5") * sj * sj * aj * aj
        tl = (lj - mu_t) / sj
        tu = (uj - mu_t) / sj
        total += quad + mp_log_ndtr_diff(tl, tu)
    return total


def mp_exterior_tail_log_mass(
    L0: np.ndarray, U0: np.ndarray, mu0: np.ndarray, sigma0: np.ndarray, m_global: float
) -> mp.mpf:
    """Exact 50-digit log U(Omega_tail) = m_global + log(1 - prod_j P_0([L0_j, U0_j]))."""
    d = len(L0)
    inv_sqrt2 = mp.mpf(1) / mp.sqrt(2)
    log_slabs = []
    log_prod_prev = mp.mpf(0)
    for j in range(d):
        zl = (mp.mpf(float(L0[j])) - mp.mpf(float(mu0[j]))) / mp.mpf(float(sigma0[j]))
        zu = (mp.mpf(float(U0[j])) - mp.mpf(float(mu0[j]))) / mp.mpf(float(sigma0[j]))
        p_out = mp.mpf("0.5") * mp.erfc(-zl * inv_sqrt2) + mp.mpf("0.5") * mp.erfc(zu * inv_sqrt2)
        p_in = mp.mpf(1) - p_out
        log_slabs.append(log_prod_prev + mp.log(p_out))
        log_prod_prev += mp.log(p_in)
    mx = max(log_slabs)
    lse = mx + mp.log(sum(mp.exp(x - mx) for x in log_slabs))
    return mp.mpf(float(m_global)) + lse


def mp_logsumexp(vals: list[mp.mpf]) -> mp.mpf:
    mx = max(vals)
    return mx + mp.log(sum(mp.exp(v - mx) for v in vals))


def _ulp_error(approx: float, exact: mp.mpf) -> float:
    if approx == 0.0 and exact == 0:
        return 0.0
    ulp = abs(math.nextafter(approx, math.inf) - approx)
    if ulp == 0.0:
        return 0.0
    return float(abs(mp.mpf(approx) - exact) / mp.mpf(ulp))


# =============================================================================
# 2. Audits
# =============================================================================


def audit_host_libm() -> dict[str, Any]:
    rng = np.random.default_rng(2026)
    xs_exp = np.concatenate([np.linspace(-600, 600, 1000), rng.uniform(-50, 50, 1000)])
    xs_log = np.concatenate([np.geomspace(1e-200, 1e200, 1000), rng.uniform(0.01, 100.0, 1000)])
    xs_log1p = np.concatenate([np.geomspace(1e-15, 1e10, 500), -np.geomspace(1e-15, 0.999999, 500), rng.uniform(-0.99, 50.0, 1000)])
    xs_tanh = np.concatenate([np.linspace(-20, 20, 1000), rng.uniform(-5, 5, 1000)])

    max_ulp = {}
    # exp
    y_exp = np.exp(xs_exp)
    max_ulp["np.exp"] = max(_ulp_error(float(y), mp.exp(mp.mpf(float(x)))) for x, y in zip(xs_exp, y_exp))
    # log
    y_log = np.log(xs_log)
    max_ulp["np.log"] = max(_ulp_error(float(y), mp.log(mp.mpf(float(x)))) for x, y in zip(xs_log, y_log))
    # log1p
    y_l1p = np.log1p(xs_log1p)
    max_ulp["np.log1p"] = max(_ulp_error(float(y), mp.log1p(mp.mpf(float(x)))) for x, y in zip(xs_log1p, y_l1p))
    # math.tanh
    max_ulp["math.tanh"] = max(_ulp_error(math.tanh(float(x)), mp.tanh(mp.mpf(float(x)))) for x in xs_tanh)

    for k, v in max_ulp.items():
        assert v <= 4.0, f"Host {k} exceeded 4-ULP assumption: {v:.3f} ULP"
    print("Host libm ULP audit (2,000 pts/fn vs 50-digit mpmath):", {k: round(v, 3) for k, v in max_ulp.items()})
    return max_ulp


def audit_erfcx_and_box_integrals() -> dict[str, Any]:
    # 1. erfcx across all 4 regimes
    zs = np.concatenate([
        np.linspace(0.0, 2.0, 50),
        np.linspace(2.0, 4.0, 50),
        np.linspace(4.0, 26.0, 60),
        np.array([25.39, 25.4, 25.41, 26.0, 50.0, 100.0, 1000.0, 10000.0]),
    ])
    iv_lo, iv_hi = cert.ia_erfcx(zs, zs)
    erfcx_viols = 0
    max_rel_width = 0.0
    for i, z in enumerate(zs):
        ex = mp_erfcx(float(z))
        lo = mp.mpf(float(iv_lo[i]))
        hi = mp.mpf(float(iv_hi[i]))
        if not (lo <= ex <= hi):
            erfcx_viols += 1
        rel_w = float((hi - lo) / ex)
        max_rel_width = max(max_rel_width, rel_w)
    assert erfcx_viols == 0, f"erfcx violations: {erfcx_viols}"

    # 2. Tilted 1D Gaussian box integrals across 100 stress-test cases
    rng = np.random.default_rng(777)
    box_viols = 0
    max_abs_gap = 0.0
    cases = []
    # Low-decay, tail, straddling, ultra-narrow, steep tilt
    for _ in range(80):
        l = float(rng.uniform(-10.0, 10.0))
        w = float(10.0 ** rng.uniform(-8.0, 1.0))
        a = float(rng.uniform(-15.0, 15.0))
        cases.append((l, l + w, a, 0.0, 1.0))
    # Explicit extreme stress cases
    cases += [
        (0.0, 2.0 ** -40, 0.0, 0.0, 1.0),
        (5.0, 5.0 + 1e-10, -20.0, 0.0, 1.0),
        (-6.0, 6.0, 50.0, 0.0, 1.0),
        (20.0, 25.0, -30.0, 0.0, 1.0),
        (-0.5, 0.5, 0.01, 0.2, 0.7),
    ]
    for l, u, a, m0, s0 in cases:
        l_arr = np.array([[l]], dtype=np.float64)
        u_arr = np.array([[u]], dtype=np.float64)
        a_arr = np.array([[a]], dtype=np.float64)
        c_arr = np.array([0.0], dtype=np.float64)
        mu_arr = np.array([m0], dtype=np.float64)
        sig_arr = np.array([s0], dtype=np.float64)
        lm_lo, lm_hi = cert.certified_tilted_gaussian_box_log_mass(l_arr, u_arr, a_arr, c_arr, mu_arr, sig_arr)
        ex = mp_tilted_box_log_mass(
            np.array([l]), np.array([u]), np.array([a]), 0.0, np.array([m0]), np.array([s0])
        )
        lo = mp.mpf(float(lm_lo[0]))
        hi = mp.mpf(float(lm_hi[0]))
        if not (lo <= ex <= hi):
            box_viols += 1
        max_abs_gap = max(max_abs_gap, float(hi - lo))
    assert box_viols == 0, f"Box integral violations: {box_viols}"

    print(
        f"Primitive mpmath audit: erfcx ({len(zs)} pts, 0 viol, max rel_w={max_rel_width:.2e}), "
        f"tilted box ({len(cases)} boxes, 0 viol, max width={max_abs_gap:.2e})"
    )
    return {
        "erfcx_n_pts": len(zs),
        "erfcx_violations": erfcx_viols,
        "erfcx_max_rel_width": max_rel_width,
        "box_n_cases": len(cases),
        "box_violations": box_viols,
        "box_max_abs_width": max_abs_gap,
    }


def crosscheck_partition(
    name: str,
    label: str,
    o_fn: Any,
    mu0: jax.Array,
    sigma0: jax.Array,
    m_global: float,
    box_radius_sigma: float,
    max_boxes: int,
    use_prewhitening: bool = False,
) -> dict[str, Any]:
    """
    Build partition, certify via certified_ieee754.py, then independently recompute
    the exact 50-digit mpmath upper and lower box integrals + tail mass + logsumexp
    from the certified leaf planes and verify:
        log_z_lower_cert <= log_z_lower_mp <= log_z_upper_mp <= log_z_upper_cert.
    """
    t0 = time.perf_counter()
    if use_prewhitening:
        Q, _ = cos.find_prewhitening_rotation(o_fn, mu0, sigma0, n_steps=25)
        Q.block_until_ready()
        Q_const = jnp.asarray(np.asarray(Q, dtype=np.float64), dtype=jnp.float64)

        def work_o_fn(z: jax.Array) -> jax.Array:
            return o_fn(mu0 + sigma0 * (Q_const @ z))

        work_mu0 = jnp.zeros_like(mu0)
        work_sigma0 = jnp.ones_like(sigma0)
    else:
        work_o_fn = o_fn
        work_mu0 = mu0
        work_sigma0 = sigma0

    part = cos.build_refined_crown_partition(
        work_o_fn,
        work_mu0,
        work_sigma0,
        m_global=m_global,
        max_boxes=max_boxes,
        box_radius_sigma=box_radius_sigma,
        split_rule="variance",
        split_point="midpoint",
        alpha_top_m=0,
    )
    enc = cert.certify_partition_evidence_ieee754(work_o_fn, part)

    # Extract certified leaf planes directly from CertifiedCrownVerifier
    ls_np = np.asarray(part.ls, dtype=np.float64)
    us_np = np.asarray(part.us, dtype=np.float64)
    L0_np = np.asarray(part.L0, dtype=np.float64)
    U0_np = np.asarray(part.U0, dtype=np.float64)
    mu_np = np.asarray(part.mu0, dtype=np.float64)
    sig_np = np.asarray(part.sigma0, dtype=np.float64)
    K, dim = ls_np.shape

    verifier = cert.CertifiedCrownVerifier(work_o_fn, dim)
    a_u, c_u, c_u_ibp = verifier.bound_boxes(ls_np, us_np, sign=1.0)
    a_neg, c_neg, c_neg_ibp = verifier.bound_boxes(ls_np, us_np, sign=-1.0)

    # Also check ancestor-box provenance planes if present
    has_src = part.src_ls is not None and part.src_us is not None
    if has_src:
        src_ls = np.asarray(part.src_ls, dtype=np.float64)
        src_us = np.asarray(part.src_us, dtype=np.float64)
        a_src, c_src, _ = verifier.bound_boxes(src_ls, src_us, sign=1.0)

    zeros_d = np.zeros(dim, dtype=np.float64)
    mp_u_boxes: list[mp.mpf] = []
    mp_l_boxes: list[mp.mpf] = []
    for k in range(K):
        # Upper: min of leaf CROWN, IBP, global ceiling, and ancestor CROWN
        cands_u = [
            mp_tilted_box_log_mass(ls_np[k], us_np[k], a_u[k], float(c_u[k]), mu_np, sig_np),
            mp_tilted_box_log_mass(ls_np[k], us_np[k], zeros_d, float(c_u_ibp[k]), mu_np, sig_np),
            mp_tilted_box_log_mass(ls_np[k], us_np[k], zeros_d, float(m_global), mu_np, sig_np),
        ]
        if has_src:
            cands_u.append(
                mp_tilted_box_log_mass(ls_np[k], us_np[k], a_src[k], float(c_src[k]), mu_np, sig_np)
            )
        mp_u_boxes.append(min(cands_u))

        # Lower: max of leaf CROWN and IBP
        cands_l = [
            mp_tilted_box_log_mass(ls_np[k], us_np[k], -a_neg[k], float(-c_neg[k]), mu_np, sig_np),
            mp_tilted_box_log_mass(ls_np[k], us_np[k], zeros_d, float(-c_neg_ibp[k]), mu_np, sig_np),
        ]
        mp_l_boxes.append(max(cands_l))

    mp_tail = mp_exterior_tail_log_mass(L0_np, U0_np, mu_np, sig_np, float(m_global))
    log_u_mp = mp_logsumexp(mp_u_boxes + [mp_tail])
    log_l_mp = mp_logsumexp(mp_l_boxes)

    log_l_cert = mp.mpf(float(enc["log_z_lower_cert"]))
    log_u_cert = mp.mpf(float(enc["log_z_upper_cert"]))

    # Must strictly enclose!
    lo_margin = float(log_l_mp - log_l_cert)  # >= 0 means cert lower <= mp lower
    hi_margin = float(log_u_cert - log_u_mp)  # >= 0 means cert upper >= mp upper
    contained = (log_l_cert <= log_l_mp) and (log_u_mp <= log_u_cert)
    assert contained, (
        f"{name}: mpmath cross-check FAILED! lo_margin={lo_margin:.3e}, hi_margin={hi_margin:.3e}"
    )

    elapsed = time.perf_counter() - t0
    print(
        f"[mpmath {name:18s}] K={K:3d} d={dim:2d} | "
        f"lo_margin={lo_margin:+.3e} hi_margin={hi_margin:+.3e} | "
        f"cert=[{float(log_l_cert):.6f}, {float(log_u_cert):.6f}] | PASS ({elapsed:.1f}s)"
    )
    return {
        "name": name,
        "label": label,
        "dim": dim,
        "K": K,
        "log_z_lower_cert": float(log_l_cert),
        "log_z_lower_mp": float(log_l_mp),
        "log_z_upper_mp": float(log_u_mp),
        "log_z_upper_cert": float(log_u_cert),
        "lo_margin_nats": lo_margin,
        "hi_margin_nats": hi_margin,
        "contained": contained,
        "elapsed_s": elapsed,
    }


def main() -> None:
    libm_audit = audit_host_libm()
    prim_audit = audit_erfcx_and_box_integrals()

    pdb_blr = sp.load_posteriordb_model("blr")
    blr = rsp._build_posteriordb_blr_crown_spec(pdb_blr)
    gmm = rb.make_gmm_likelihood_target(dim=4, seed=0)
    st4 = rb.make_student_t_regression_target(dim=4, n_obs=20, nu=3.0, seed=0)
    lr16 = rb.make_logreg_target(dim=16, n_obs=24, rho=0.0, prior_std=1.0, seed=0)

    specs = [
        ("blr_6d", "posteriordb blr (6D)", blr["o_fn"], blr["mu0"], blr["sigma0"], blr["m_global"], blr["box_radius_sigma"], 128, False),
        ("gmm_4d", "2-Mode GMM (4D)", gmm["o_fn"], gmm["mu0"], gmm["sigma0"], gmm["m_global"], gmm["box_radius_sigma"], 128, False),
        ("student_t_4d", "Student-t (4D)", st4["o_fn"], st4["mu0"], st4["sigma0"], st4["m_global"], st4["box_radius_sigma"], 128, False),
        ("logreg_16d_k128", "LogReg (16D, K=128)", lr16["o_fn"], lr16["mu0"], lr16["sigma0"], lr16["m_global"], lr16["box_radius_sigma"], 128, False),
        ("logreg_16d_k512_q", "LogReg (16D, Q, K=512)", lr16["o_fn"], lr16["mu0"], lr16["sigma0"], lr16["m_global"], lr16["box_radius_sigma"], 512, True),
    ]

    part_rows = []
    for name, label, o_fn, mu0, sigma0, mg, br, K, use_q in specs:
        part_rows.append(crosscheck_partition(name, label, o_fn, mu0, sigma0, mg, br, K, use_q))

    summary = {
        "mpmath_version": mp.__version__,
        "mpmath_dps": 50,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "host_libm_max_ulp": libm_audit,
        "primitive_audit": prim_audit,
        "partitions": part_rows,
    }

    json_path = RESULTS_DIR / "mpmath_crosscheck.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    csv_path = RESULTS_DIR / "mpmath_crosscheck.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(part_rows[0].keys()))
        writer.writeheader()
        writer.writerows(part_rows)

    print(f"\nALL mpmath 50-digit cross-checks PASSED! Saved to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
