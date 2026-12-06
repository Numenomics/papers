"""Dedicated Wave-3 stress suite for Paper 4: Lévy-Curl Transport.

Isolates:
  - Frontier A (Heavy-Tailed & Separated-Mode Stress Targets):
      * cauchy_shifted_10d: 10D shifted anisotropic Multivariate Cauchy (nu=1.0)
      * student_t_far6_10d: 10D 4-mode widely separated Student-t(nu=1.5) mixture (centers at +-6)
  - Frontier B (Anisotropy & Curved-Ridge Curl-Gauge Isolation):
      * aniso_rot_gauss_10d: 10D strongly anisotropic rotated Gaussian (cond=400)
      * twisted_banana_10d: 10D Haario-style twisted banana

Evaluates 6 matched configurations across 4 seeds (K=24, N_exec=1024):
  1. adaptive_full_gauss_wfr: Adaptive Gaussian base + alpha=2.0 + Curl ON + Fisher-Rao + WFR
  2. adaptive_tbase_gauss_nocurl: Adaptive Student-t base + alpha=2.0 + Curl OFF + Fisher-Rao + WFR
  3. adaptive_tbase_gauss_curl: Adaptive Student-t base + alpha=2.0 + Curl ON + Fisher-Rao + WFR
  4. adaptive_levy_nocurl: Adaptive Student-t base + dynamic alpha_k < 2 + Curl OFF + Fisher-Rao + WFR
  5. adaptive_levy_curl: Adaptive Student-t base + dynamic alpha_k < 2 + Curl ON + Fisher-Rao + WFR
  6. blackjax_smc: Weighted BlackJAX Adaptive Tempered SMC (N=512, 5 RWMH steps/temp, target ESS=0.75)

Writes `results/stress_suite.csv` and `results/stress_suite.json`.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln, logsumexp

jax.config.update("jax_enable_x64", True)

PAPER_DIR = Path(__file__).resolve().parents[2]
SHARED_PY = PAPER_DIR.parent / "shared" / "python"
if str(SHARED_PY) not in sys.path:
    sys.path.insert(0, str(SHARED_PY))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_bridge import ensure_harlequin_on_path, write_results_csv, write_results_json

ensure_harlequin_on_path()

from levy_curl_transport import execute_hypertransport, plan_hypertransport
from local_metrics import (
    psis_pareto_khat,
    run_blackjax_adaptive_smc_weighted,
    sliced_w1_distance,
)
from shared.metrics import is_ess
from shared.targets import Target


def _fmt_opt(val: float | int | None, digits: int = 4) -> Any:
    if val is None:
        return ""
    if isinstance(val, int):
        return val
    if not math.isfinite(val):
        return ""
    return round(float(val), digits)


def make_cauchy_shifted_aniso_10d() -> Target:
    """10D shifted anisotropic Multivariate Cauchy (nu=1.0, exact log Z = 0)."""
    dim = 10
    nu = 1.0
    mu_np = np.array([3.5, -3.5, 2.5, -2.5, 1.5, -1.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    scales_np = np.array([0.5, 0.6, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0], dtype=np.float64)
    mu = jnp.asarray(mu_np)
    scales = jnp.asarray(scales_np)
    log_det = float(np.sum(np.log(scales_np)))
    log_c = float(
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * math.log(nu * math.pi)
        - log_det
    )

    def log_prob(x: jax.Array) -> jax.Array:
        z = (x - mu) / scales
        return log_c - 0.5 * (nu + dim) * jnp.log1p(jnp.sum(z**2) / nu)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2 = jax.random.split(key)
        g = jax.random.normal(k1, (n, dim), dtype=jnp.float64)
        u = 2.0 * jax.random.gamma(k2, 0.5 * nu, shape=(n, 1), dtype=jnp.float64)
        return mu[None, :] + (g / jnp.sqrt(u / nu)) * scales[None, :]

    return Target(
        name="cauchy_shifted_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def make_far_student_t_mix_10d(sep: float = 6.0, nu: float = 1.5, scale: float = 0.8) -> Target:
    """10D 4-mode widely separated Student-t(nu=1.5) mixture (exact log Z = 0)."""
    dim = 10
    centers_np = np.zeros((4, dim), dtype=np.float64)
    centers_np[:, :2] = np.array(
        [[-sep, -sep], [-sep, sep], [sep, -sep], [sep, sep]], dtype=np.float64
    )
    weights_np = np.array([0.15, 0.25, 0.35, 0.25], dtype=np.float64)
    centers = jnp.asarray(centers_np)
    log_w = jnp.log(jnp.asarray(weights_np))
    log_c = float(
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * math.log(nu * math.pi)
        - dim * math.log(scale)
    )

    def log_prob(x: jax.Array) -> jax.Array:
        diff = (x[None, :] - centers) / scale
        comp_lp = log_c - 0.5 * (nu + dim) * jnp.log1p(jnp.sum(diff**2, axis=-1) / nu)
        return jax.scipy.special.logsumexp(log_w + comp_lp)

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k1, k2, k3 = jax.random.split(key, 3)
        idx = jax.random.categorical(k1, log_w, shape=(n,))
        z = jax.random.normal(k2, (n, dim), dtype=jnp.float64)
        u = 2.0 * jax.random.gamma(k3, 0.5 * nu, shape=(n, 1), dtype=jnp.float64)
        return centers[idx] + scale * z / jnp.sqrt(u / nu)

    return Target(
        name="student_t_far6_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
        mode_centers=centers_np,
        true_weights=weights_np,
    )


def make_aniso_rot_gauss_10d(cond: float = 400.0) -> Target:
    """10D strongly anisotropic rotated Gaussian (cond=400, exact log Z = 0)."""
    dim = 10
    rng = np.random.default_rng(12345)
    q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    eigs = np.geomspace(1.0 / math.sqrt(cond), math.sqrt(cond), dim)
    L_np = q @ np.diag(np.sqrt(eigs))
    L_inv_np = np.diag(1.0 / np.sqrt(eigs)) @ q.T
    log_det = float(0.5 * np.sum(np.log(eigs)))
    L_j = jnp.asarray(L_np)
    L_inv_j = jnp.asarray(L_inv_np)

    def log_prob(x: jax.Array) -> jax.Array:
        z = L_inv_j @ x
        return -0.5 * jnp.sum(z**2) - 0.5 * dim * math.log(2.0 * math.pi) - log_det

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        g = jax.random.normal(key, (n, dim), dtype=jnp.float64)
        return g @ L_j.T

    return Target(
        name="aniso_rot_gauss_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def make_twisted_banana_10d(b: float = 0.08, s0: float = 4.0, s_rest: float = 0.5) -> Target:
    """10D Haario-style twisted banana (exact log Z = 0, exact sampler)."""
    dim = 10
    s1 = 0.35
    signs = jnp.asarray([(-1.0) ** j for j in range(2, dim)], dtype=jnp.float64)
    log_c = (
        -0.5 * math.log(2.0 * math.pi * s0**2)
        - 0.5 * math.log(2.0 * math.pi * s1**2)
        - 0.5 * (dim - 2) * math.log(2.0 * math.pi * s_rest**2)
    )

    def log_prob(x: jax.Array) -> jax.Array:
        x0 = x[0]
        shift = b * (x0**2 - s0**2)
        lp0 = -0.5 * (x0 / s0) ** 2
        lp1 = -0.5 * ((x[1] - shift) / s1) ** 2
        lp_rest = -0.5 * jnp.sum(((x[2:] - 0.5 * shift * signs) / s_rest) ** 2)
        return log_c + lp0 + lp1 + lp_rest

    def exact_sample(key: jax.Array, n: int) -> jax.Array:
        k0, k1, k2 = jax.random.split(key, 3)
        x0 = jax.random.normal(k0, (n,), dtype=jnp.float64) * s0
        shift = b * (x0**2 - s0**2)
        x1 = shift + jax.random.normal(k1, (n,), dtype=jnp.float64) * s1
        x_rest = (
            0.5 * shift[:, None] * signs[None, :]
            + jax.random.normal(k2, (n, dim - 2), dtype=jnp.float64) * s_rest
        )
        return jnp.concatenate([x0[:, None], x1[:, None], x_rest], axis=1)

    return Target(
        name="twisted_banana_10d",
        dim=dim,
        split="held_out",
        log_prob=log_prob,
        exact_sample=exact_sample,
    )


def _student_t_mix_tvd(samples: np.ndarray, tgt: Target, weights: np.ndarray, nu: float = 1.5, scale: float = 0.8) -> float:
    centers = tgt.mode_centers
    true_w = tgt.true_weights
    assert centers is not None and true_w is not None
    dim = samples.shape[1]
    diff = (samples[:, None, :] - centers[None, :, :]) / scale
    quad = np.sum(diff**2, axis=-1)
    log_c = (
        gammaln(0.5 * (nu + dim))
        - gammaln(0.5 * nu)
        - 0.5 * dim * math.log(nu * math.pi)
        - dim * math.log(scale)
    )
    comp_lp = log_c - 0.5 * (nu + dim) * np.log1p(quad / nu)
    log_joint = comp_lp + np.log(true_w)[None, :]
    resp = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    est_w = np.sum(weights[:, None] * resp, axis=0)
    return float(0.5 * np.sum(np.abs(est_w - true_w)))


ADAPTIVE_TBASE_COMMON: dict[str, Any] = dict(
    use_gaussian_base=False,
    base_df=2.5,
    use_adaptive_base=True,
    base_inflate=1.25,
    use_adaptive_beta=True,
    use_antithetic=True,
    use_proportional_wfr=True,
    wfr_ess_thresh=0.65,
    wfr_max_strength=0.75,
    use_wfr=True,
    use_matrix_sl=True,
)

BRIDGE_METHODS: list[tuple[str, str, dict[str, Any]]] = [
    (
        "adaptive_full_gauss_wfr",
        "Full-Gaussian + WFR",
        dict(
            use_gaussian_base=True,
            use_adaptive_base=False,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_adaptive_beta=True,
            use_antithetic=True,
            use_proportional_wfr=True,
            wfr_ess_thresh=0.65,
            wfr_max_strength=0.75,
            use_curl=True,
            use_wfr=True,
            use_matrix_sl=True,
        ),
    ),
    (
        "adaptive_tbase_gauss_nocurl",
        "t-Base Gauss (No Curl)",
        dict(
            **ADAPTIVE_TBASE_COMMON,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_curl=False,
        ),
    ),
    (
        "adaptive_tbase_gauss_curl",
        "t-Base Gauss + Curl",
        dict(
            **ADAPTIVE_TBASE_COMMON,
            levy_alpha=2.0,
            use_dynamic_alpha=False,
            use_curl=True,
        ),
    ),
    (
        "adaptive_levy_nocurl",
        "Adapt. Lévy (No Curl)",
        dict(
            **ADAPTIVE_TBASE_COMMON,
            use_dynamic_alpha=True,
            alpha_start=1.45,
            alpha_end_light=2.0,
            alpha_end_heavy=1.65,
            use_curl=False,
        ),
    ),
    (
        "adaptive_levy_curl",
        "Adaptive Lévy-Curl + WFR",
        dict(
            **ADAPTIVE_TBASE_COMMON,
            use_dynamic_alpha=True,
            alpha_start=1.45,
            alpha_end_light=2.0,
            alpha_end_heavy=1.65,
            use_curl=True,
        ),
    ),
]


def main() -> None:
    t_start = time.perf_counter()
    targets: list[Target] = [
        make_cauchy_shifted_aniso_10d(),
        make_far_student_t_mix_10d(sep=6.0, nu=1.5, scale=0.8),
        make_aniso_rot_gauss_10d(cond=400.0),
        make_twisted_banana_10d(),
    ]
    seeds = [0, 1, 2, 3]
    k_steps = 24
    n_plan_particles = 128
    n_plan_iters = 8
    n_exec_particles = 1024

    ref_samples: dict[str, np.ndarray] = {}
    exact_w1_baseline: dict[str, dict[str, float]] = {}
    for tgt in targets:
        assert tgt.exact_sample is not None
        ref = np.asarray(tgt.exact_sample(jax.random.PRNGKey(999), 1024), dtype=np.float64)
        ref_samples[tgt.name] = ref
        base_vals = []
        for s in seeds:
            indep = np.asarray(
                tgt.exact_sample(jax.random.PRNGKey(50000 + s), 1024), dtype=np.float64
            )
            base_vals.append(sliced_w1_distance(indep, ref, n_projections=64, seed=42 + s))
        exact_w1_baseline[tgt.name] = {
            "w1_mean": round(float(np.mean(base_vals)), 5),
            "w1_sd": round(float(np.std(base_vals, ddof=1)), 5),
        }

    rows: list[dict[str, Any]] = []

    for tgt in targets:
        print(
            f"\n=== Stress Target: {tgt.name} (d={tgt.dim}) | exact W1 = "
            f"{exact_w1_baseline[tgt.name]['w1_mean']:.3f} ± {exact_w1_baseline[tgt.name]['w1_sd']:.3f} ===",
            flush=True,
        )
        for method_id, method_label, cfg in BRIDGE_METHODS:
            for seed in seeds:
                pk = jax.random.PRNGKey(1000 * seed + 17)
                ek = jax.random.PRNGKey(2000 * seed + 53)
                t0 = time.perf_counter()
                plan = plan_hypertransport(
                    target_log_prob=tgt.log_prob,
                    dim=tgt.dim,
                    plan_key=pk,
                    k_steps=k_steps,
                    n_plan_particles=n_plan_particles,
                    n_plan_iters=n_plan_iters,
                    base_scale=1.6,
                    tau_cap=8.0,
                    tame_kappa=0.35,
                    curl_rank=6,
                    hidden=24,
                    lr=2e-2,
                    lambda_curv=1e-2,
                    **cfg,
                )
                draws_j, lw_j, lz, diag = execute_hypertransport(
                    target_log_prob=tgt.log_prob,
                    plan=plan,
                    exec_key=ek,
                    n_particles=n_exec_particles,
                )
                jax.block_until_ready(draws_j)
                wall_s = time.perf_counter() - t0

                draws = np.asarray(draws_j, dtype=np.float64)
                lw = np.asarray(lw_j, dtype=np.float64)
                w = np.exp(lw - np.max(lw))
                w /= np.sum(w)
                ess_ratio = float(is_ess(lw) / n_exec_particles)
                khat, khat_status = psis_pareto_khat(lw)
                sw1 = sliced_w1_distance(
                    draws, ref_samples[tgt.name], wx=w, n_projections=64, seed=42 + seed
                )
                tvd = (
                    _student_t_mix_tvd(draws, tgt, w, nu=1.5, scale=0.8)
                    if tgt.name == "student_t_far6_10d"
                    else float("nan")
                )
                rows.append(
                    {
                        "target": tgt.name,
                        "dim": tgt.dim,
                        "method": method_id,
                        "method_label": method_label,
                        "seed": seed,
                        "ess_ratio": round(ess_ratio, 5),
                        "ancestor_survival_frac": round(float(diag["ancestor_survival_frac"]), 5),
                        "n_nonfinite_lp": int(diag["n_nonfinite_lp"]),
                        "log_z_hat": round(float(lz), 5),
                        "log_z_err": round(float(lz - 0.0), 5),
                        "sw1": round(float(sw1), 5),
                        "mode_tvd": _fmt_opt(tvd, 5),
                        "pareto_khat": _fmt_opt(khat, 4),
                        "pareto_khat_status": khat_status,
                        "smc_steps": "",
                        "wall_time_s": round(float(wall_s), 4),
                    }
                )

        # BlackJAX Adaptive Tempered SMC (4 seeds)
        for seed in seeds:
            smc = run_blackjax_adaptive_smc_weighted(
                tgt.log_prob,
                tgt.dim,
                jax.random.PRNGKey(3000 + seed),
                n_particles=512,
                n_mcmc_steps=5,
                prior_scale=2.5,
            )
            assert smc["completed"], f"SMC did not reach beta=1 on {tgt.name}"
            sw1 = sliced_w1_distance(
                smc["draws"], ref_samples[tgt.name], wx=smc["weights"], n_projections=64, seed=42 + seed
            )
            tvd = (
                _student_t_mix_tvd(smc["draws"], tgt, smc["weights"], nu=1.5, scale=0.8)
                if tgt.name == "student_t_far6_10d"
                else float("nan")
            )
            rows.append(
                {
                    "target": tgt.name,
                    "dim": tgt.dim,
                    "method": "blackjax_smc",
                    "method_label": "BlackJAX Adaptive SMC",
                    "seed": seed,
                    "ess_ratio": round(float(smc["ess_ratio"]), 5),
                    "ancestor_survival_frac": "",
                    "n_nonfinite_lp": 0,
                    "log_z_hat": round(float(smc["log_z_hat"]), 5),
                    "log_z_err": round(float(smc["log_z_hat"] - 0.0), 5),
                    "sw1": round(float(sw1), 5),
                    "mode_tvd": _fmt_opt(tvd, 5),
                    "pareto_khat": "",
                    "pareto_khat_status": "",
                    "smc_steps": int(smc["n_steps"]),
                    "wall_time_s": round(float(smc["wall_s"]), 4),
                }
            )

        for m_id in [m[0] for m in BRIDGE_METHODS] + ["blackjax_smc"]:
            sub = [r for r in rows if r["target"] == tgt.name and r["method"] == m_id]
            lz_errs = np.array([r["log_z_err"] for r in sub], dtype=np.float64)
            sw1s = np.array([r["sw1"] for r in sub], dtype=np.float64)
            esss = np.array([r["ess_ratio"] * 100.0 for r in sub], dtype=np.float64)
            tvds = [float(r["mode_tvd"]) for r in sub if r["mode_tvd"] != ""]
            khs = [float(r["pareto_khat"]) for r in sub if r["pareto_khat"] != ""]
            tvd_s = f" | TVD={np.mean(tvds):.3f}" if tvds else ""
            kh_s = f" | khat={np.mean(khs):.2f}" if khs else ""
            print(
                f"  {m_id:28s} | logZ RMSE={np.sqrt(np.mean(lz_errs**2)):6.3f} "
                f"(bias={np.mean(lz_errs):+6.3f}) | SW1={np.mean(sw1s):5.2f}±{np.std(sw1s, ddof=1):4.2f}"
                f"{tvd_s} | ESS={np.mean(esss):5.1f}%{kh_s}",
                flush=True,
            )

    # Paired comparisons for curl isolation and noise isolation
    paired: list[dict[str, Any]] = []
    for tgt in targets:
        for ref_m, ctrl_m, label in [
            ("adaptive_tbase_gauss_curl", "adaptive_tbase_gauss_nocurl", "curl_under_gauss"),
            ("adaptive_levy_curl", "adaptive_levy_nocurl", "curl_under_levy"),
            ("adaptive_levy_nocurl", "adaptive_tbase_gauss_nocurl", "levy_vs_gauss_nocurl"),
            ("adaptive_levy_curl", "adaptive_tbase_gauss_curl", "levy_vs_gauss_curl"),
            ("adaptive_levy_curl", "adaptive_full_gauss_wfr", "levy_vs_full_gauss"),
            ("adaptive_levy_curl", "blackjax_smc", "levy_vs_smc"),
        ]:
            r_sub = {r["seed"]: r for r in rows if r["target"] == tgt.name and r["method"] == ref_m}
            c_sub = {r["seed"]: r for r in rows if r["target"] == tgt.name and r["method"] == ctrl_m}
            abs_diffs = np.array(
                [abs(r_sub[s]["log_z_err"]) - abs(c_sub[s]["log_z_err"]) for s in seeds],
                dtype=np.float64,
            )
            paired.append(
                {
                    "target": tgt.name,
                    "comparison": label,
                    "reference": ref_m,
                    "control": ctrl_m,
                    "wins_abs_log_z_err": int(np.sum(abs_diffs < 0.0)),
                    "n_seeds": len(seeds),
                    "mean_abs_err_diff": round(float(np.mean(abs_diffs)), 5),
                    "sd_abs_err_diff": round(float(np.std(abs_diffs, ddof=1)), 5),
                }
            )

    summary = {
        "config": {
            "k_steps": k_steps,
            "n_plan_particles": n_plan_particles,
            "n_plan_iters": n_plan_iters,
            "n_exec_particles": n_exec_particles,
            "seeds": seeds,
            "jax_version": jax.__version__,
            "device": str(jax.devices()[0]),
            "x64_enabled": bool(jax.config.jax_enable_x64),
            "total_wall_time_s": round(time.perf_counter() - t_start, 3),
        },
        "exact_w1_baseline": exact_w1_baseline,
        "paired_comparisons": paired,
    }

    csv_path = PAPER_DIR / "results" / "stress_suite.csv"
    json_path = PAPER_DIR / "results" / "stress_suite.json"
    write_results_csv(rows, csv_path)
    write_results_json(summary, json_path)
    print(f"\nWrote {csv_path} and {json_path} in {summary['config']['total_wall_time_s']:.2f}s.")


if __name__ == "__main__":
    main()
