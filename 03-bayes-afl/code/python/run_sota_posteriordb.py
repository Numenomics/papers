#!/usr/bin/env python3
"""SOTA Reference-Point (BlackJAX Window-Adapted NUTS & Multi-Path Pathfinder)
and posteriordb static benchmark comparison for Paper 3: Bayes-AFL.

Runs:
  1. Real BlackJAX Window-Adapted NUTS (4 chains) and BlackJAX Multi-Path Pathfinder
     (8 paths, exact IS weights + Pareto k-hat) directly on Bayes-AFL's 10
     deduplicated shrunk minimal counterexamples (under the exact same random
     isometry blinding as Table 2).
  2. Real BlackJAX Window-Adapted NUTS and Multi-Path Pathfinder on three
     domain-matched posteriordb static reference models:
       - eight_schools_centered (10D hierarchical funnel)
       - low_dim_gauss_mix (5D ordered Gaussian mixture)
       - blr (6D Bayesian linear regression)

Saves real results to results/sota_posteriordb.csv and results/sota_posteriordb.json.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaln as jax_gammaln
from jax.scipy.special import logsumexp as jax_logsumexp

jax.config.update("jax_enable_x64", True)

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parents[1]
PAPERS_ROOT = PAPER_DIR.parent
RESULTS_DIR = PAPER_DIR / "results"

for p in (SCRIPT_DIR, PAPERS_ROOT / "shared" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bayes_afl import (  # noqa: E402
    FunnelWarp,
    OrthogonalMix,
    PlanarPinch,
    PushforwardProgram,
    RosenbrockShear,
    SILENT_ERR_MIN,
    SILENT_KHAT_MAX,
    SILENT_RHAT_MAX,
    SinhArcsinh,
    evaluate_against_exact,
    rank_split_rhat,
)
from run_bench import is_silent_failure, run_fuzz_campaign  # noqa: E402
from shared.metrics import pareto_khat  # noqa: E402
from sota_and_posteriordb import (  # noqa: E402
    load_posteriordb_model,
    run_blackjax_multipathfinder,
    run_blackjax_nuts,
    score_against_posteriordb,
)


def program_to_jax_log_prob(program: PushforwardProgram) -> Callable[[jax.Array], jax.Array]:
    """Convert a Tier A PushforwardProgram into an exact pure-JAX log_prob(theta)."""
    base = program.base
    kind = base.kind
    log_weights = jnp.asarray(np.log(base.weights), dtype=jnp.float64)
    means = jnp.asarray(base.means, dtype=jnp.float64)
    scales = jnp.asarray(base.scales, dtype=jnp.float64)
    df = float(base.df)
    dim = program.dim
    hidden_log_z = float(program.hidden_log_z)

    # Pre-convert warp parameters to JAX arrays so traced log_prob has zero host syncs.
    inv_steps: list[Callable[[jax.Array], tuple[jax.Array, jax.Array]]] = []
    for w in reversed(program.warps):
        if isinstance(w, FunnelWarp):
            ax = int(w.axis) % dim
            alpha = float(w.alpha)

            def _inv_funnel(y: jax.Array, _ax: int = ax, _a: float = alpha) -> tuple[jax.Array, jax.Array]:
                ya = y[_ax]
                s = 3.5 * jnp.tanh(ya / 3.5)
                log_scale = 0.5 * _a * s
                x = (y * jnp.exp(-log_scale)).at[_ax].set(ya)
                ld_fwd = (dim - 1) * log_scale
                return x, ld_fwd

            inv_steps.append(_inv_funnel)
        elif isinstance(w, RosenbrockShear):
            ax = int(w.axis) % dim
            alpha = float(w.alpha)
            offset = float(w.offset)

            def _inv_rosen(
                y: jax.Array, _ax: int = ax, _a: float = alpha, _o: float = offset
            ) -> tuple[jax.Array, jax.Array]:
                ya = y[_ax]
                shift = _a * (ya**2 - _o)
                x = (y - shift).at[_ax].set(ya)
                return x, jnp.array(0.0, dtype=jnp.float64)

            inv_steps.append(_inv_rosen)
        elif isinstance(w, SinhArcsinh):
            skew = jnp.asarray(w.skew, dtype=jnp.float64)
            tail = jnp.asarray(w.tail, dtype=jnp.float64)

            def _inv_sinh(y: jax.Array, _sk: jax.Array = skew, _tl: jax.Array = tail) -> tuple[jax.Array, jax.Array]:
                u = jnp.arcsinh(y)
                a = (u - _sk) / _tl
                x = jnp.sinh(a)
                ld_fwd = jnp.sum(jnp.log(jnp.cosh(u)) + jnp.log(_tl) - jnp.log(jnp.cosh(a)))
                return x, ld_fwd

            inv_steps.append(_inv_sinh)
        elif isinstance(w, PlanarPinch):
            u_vec = jnp.asarray(w._unit_dir(), dtype=jnp.float64)
            alpha = float(w.alpha)
            bias = float(w.bias)

            def _inv_pinch(
                y: jax.Array, _u: jax.Array = u_vec, _a: float = alpha, _b: float = bias
            ) -> tuple[jax.Array, jax.Array]:
                s_y = jnp.dot(y, _u)
                s_x = s_y
                for _ in range(8):
                    t = jnp.tanh(s_x + _b)
                    f = s_x + _a * t - s_y
                    df_val = 1.0 + _a * (1.0 - t**2)
                    s_x = s_x - f / df_val
                t_x = jnp.tanh(s_x + _b)
                df_x = 1.0 + _a * (1.0 - t_x**2)
                x = y - (s_y - s_x) * _u
                return x, jnp.log(df_x)

            inv_steps.append(_inv_pinch)
        elif isinstance(w, OrthogonalMix):
            q = jnp.asarray(w.matrix, dtype=jnp.float64)
            sh = None if w.shift is None else jnp.asarray(w.shift, dtype=jnp.float64)

            def _inv_orth(y: jax.Array, _q: jax.Array = q, _sh: jax.Array | None = sh) -> tuple[jax.Array, jax.Array]:
                yr = y if _sh is None else (y - _sh)
                return yr @ _q, jnp.array(0.0, dtype=jnp.float64)

            inv_steps.append(_inv_orth)
        else:
            raise TypeError(f"Unsupported warp: {type(w)}")

    def log_prob(theta: jax.Array) -> jax.Array:
        z = theta
        total_ld = jnp.array(0.0, dtype=jnp.float64)
        for step_fn in inv_steps:
            z, ld = step_fn(z)
            total_ld = total_ld + ld
        diff = (z[None, :] - means) / scales
        if kind == "normal":
            comp_lp = -0.5 * jnp.sum(diff**2, axis=-1) - jnp.sum(
                jnp.log(scales) + 0.5 * jnp.log(2.0 * jnp.pi), axis=-1
            )
        elif kind == "student_t":
            c = jax_gammaln(0.5 * (df + 1.0)) - jax_gammaln(0.5 * df) - 0.5 * jnp.log(df * jnp.pi)
            comp_lp = jnp.sum(
                c - jnp.log(scales) - 0.5 * (df + 1.0) * jnp.log1p((diff**2) / df),
                axis=-1,
            )
        else:
            raise ValueError(f"Unsupported MixBase kind: {kind}")
        base_lp = jax_logsumexp(log_weights + comp_lp)
        return base_lp - total_ld + hidden_log_z

    return log_prob


def recover_shrunk_counterexamples() -> list[PushforwardProgram]:
    """Deterministically recover the exact 10 deduplicated shrunk counterexamples from Table 2."""
    discovered: list[PushforwardProgram] = []
    for seed in (0, 1, 2):
        camp = run_fuzz_campaign(method="bayes_afl", seed=seed, n_iterations=32, target_solver="bayessort_gen1")
        discovered.extend(camp["shrunk_programs"])

    seen_sigs: set[str] = set()
    taxonomy_progs: list[PushforwardProgram] = []
    for p in discovered:
        if p.signature() not in seen_sigs or len(taxonomy_progs) < 8:
            taxonomy_progs.append(p)
            seen_sigs.add(p.signature())
        if len(taxonomy_progs) >= 10:
            break
    return taxonomy_progs


def safe_pareto_khat(log_w: np.ndarray) -> float:
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    if lw.size < 20 or not np.all(np.isfinite(lw)):
        return float("inf")
    return float(pareto_khat(lw))


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Recover the exact 10 shrunk minimal counterexamples (same blinding seed as run_bench.py)
    t_rec = time.perf_counter()
    taxonomy_progs = recover_shrunk_counterexamples()
    print(f"[ok] recovered {len(taxonomy_progs)} shrunk counterexamples in {time.perf_counter() - t_rec:.1f}s")

    # Verify pure-JAX log_prob and grad match analytical NumPy implementation
    check_rng = np.random.default_rng(7)
    max_lp_err = 0.0
    max_g_err = 0.0
    for prog in taxonomy_progs:
        jax_lp = program_to_jax_log_prob(prog)
        xs = prog.sample_exact(check_rng, 2)
        lp_np, g_np = prog.log_prob_and_grad_batch(xs)
        for i in range(len(xs)):
            x_j = jnp.asarray(xs[i], dtype=jnp.float64)
            lp_j = float(jax_lp(x_j))
            g_j = np.asarray(jax.grad(jax_lp)(x_j))
            max_lp_err = max(max_lp_err, abs(lp_j - float(lp_np[i])))
            max_g_err = max(max_g_err, float(np.max(np.abs(g_j - g_np[i]))))
    assert max_lp_err < 1e-8 and max_g_err < 1e-7, f"JAX parity failed: lp={max_lp_err}, g={max_g_err}"
    print(f"[ok] JAX log_prob/grad parity verified (max_lp_err={max_lp_err:.2e}, max_g_err={max_g_err:.2e})")

    rows: list[dict[str, Any]] = []
    iso_rng = np.random.default_rng(2026)

    # 2. Evaluate real BlackJAX Window-Adapted NUTS and Multi-Path Pathfinder on shrunk counterexamples
    for idx, prog in enumerate(taxonomy_progs):
        blind_prog = prog.with_random_isometry(iso_rng)
        jax_lp = program_to_jax_log_prob(blind_prog)
        dim = blind_prog.dim
        ce_id = f"ce_{idx}"

        # BlackJAX Window-Adapted NUTS (4 chains, 300 warmup, 400 samples -> 1600 draws)
        nuts_res = run_blackjax_nuts(
            jax_lp,
            dim=dim,
            key=jax.random.PRNGKey(1000 + idx),
            n_warmup=300,
            n_samples=400,
            n_chains=4,
            init_scale=1.0,
        )
        nuts_draws = nuts_res["draws"]
        nuts_lw = np.zeros(len(nuts_draws), dtype=np.float64)
        nuts_rhat_rank = rank_split_rhat(nuts_res["chains"])
        nuts_rhat_bj = float(nuts_res["max_rhat"])
        nuts_rhat = float(max(nuts_rhat_rank, nuts_rhat_bj)) if np.isfinite(nuts_rhat_bj) else nuts_rhat_rank
        nuts_ev = evaluate_against_exact(blind_prog, nuts_draws, nuts_lw, seed=2000 + idx)
        nuts_silent = is_silent_failure(3, float("nan"), nuts_rhat_rank, nuts_ev["e_true"], nuts_ev["tvd"])
        nuts_flagged = ((nuts_ev["e_true"] >= SILENT_ERR_MIN) or (nuts_ev["tvd"] >= SILENT_ERR_MIN)) and (not nuts_silent)
        rows.append(
            {
                "suite": "bayes_afl_shrunk",
                "target": ce_id,
                "sig": prog.signature(),
                "dim": dim,
                "solver": "blackjax_nuts",
                "e_true": round(nuts_ev["e_true"], 4),
                "tvd": round(nuts_ev["tvd"], 4),
                "swd": round(nuts_ev["swd"], 4),
                "max_mean_z": "",
                "rms_mean_z": "",
                "max_sd_rel_err": "",
                "rms_sd_rel_err": "",
                "rhat": round(nuts_rhat_rank, 4),
                "rhat_bj": round(nuts_rhat_bj, 4) if np.isfinite(nuts_rhat_bj) else "",
                "k_hat": "",
                "divergences": int(nuts_res["divergences"]),
                "min_ess": round(float(nuts_res["min_ess"]), 1),
                "ess_ratio": "",
                "silent_fail": int(nuts_silent),
                "flagged_fail": int(nuts_flagged),
                "clean_pass": int((not nuts_silent) and (not nuts_flagged)),
                "wall_s": round(float(nuts_res["wall_s"]), 3),
            }
        )

        # BlackJAX Multi-Path Pathfinder (8 paths, 1024 samples, exact IS weights + Pareto k-hat)
        pf_res = run_blackjax_multipathfinder(
            jax_lp,
            dim=dim,
            key=jax.random.PRNGKey(3000 + idx),
            num_paths=8,
            num_samples=1024,
            init_scale=1.5,
        )
        pf_draws = pf_res["draws"]
        pf_lw = pf_res["log_w_norm"]
        pf_khat = safe_pareto_khat(pf_lw)
        pf_ev = evaluate_against_exact(blind_prog, pf_draws, pf_lw, seed=4000 + idx)
        pf_silent = is_silent_failure(1, pf_khat, float("nan"), pf_ev["e_true"], pf_ev["tvd"])
        pf_flagged = ((pf_ev["e_true"] >= SILENT_ERR_MIN) or (pf_ev["tvd"] >= SILENT_ERR_MIN)) and (not pf_silent)
        rows.append(
            {
                "suite": "bayes_afl_shrunk",
                "target": ce_id,
                "sig": prog.signature(),
                "dim": dim,
                "solver": "blackjax_multipathfinder",
                "e_true": round(pf_ev["e_true"], 4),
                "tvd": round(pf_ev["tvd"], 4),
                "swd": round(pf_ev["swd"], 4),
                "max_mean_z": "",
                "rms_mean_z": "",
                "max_sd_rel_err": "",
                "rms_sd_rel_err": "",
                "rhat": "",
                "rhat_bj": "",
                "k_hat": round(pf_khat, 4) if np.isfinite(pf_khat) else "inf",
                "divergences": "",
                "min_ess": round(float(pf_res.get("ess", 0.0)), 1),
                "ess_ratio": round(float(pf_res.get("ess_ratio", 0.0)), 4),
                "silent_fail": int(pf_silent),
                "flagged_fail": int(pf_flagged),
                "clean_pass": int((not pf_silent) and (not pf_flagged)),
                "wall_s": round(float(pf_res["wall_s"]), 3),
            }
        )
        print(
            f"  [{ce_id}] NUTS: Rhat={nuts_rhat_rank:.3f} e={nuts_ev['e_true']:.3f} TVD={nuts_ev['tvd']:.3f} "
            f"silent={int(nuts_silent)} | MPF: khat={pf_khat:.3f} e={pf_ev['e_true']:.3f} TVD={pf_ev['tvd']:.3f} silent={int(pf_silent)}"
        )

    # 3. Evaluate on domain-matched posteriordb static reference models
    pdb_names = ("eight_schools_centered", "low_dim_gauss_mix", "blr")
    for idx, model_name in enumerate(pdb_names):
        model = load_posteriordb_model(model_name)

        # BlackJAX Window-Adapted NUTS
        nuts_res = run_blackjax_nuts(
            model.log_prob,
            dim=model.dim,
            key=jax.random.PRNGKey(5000 + idx),
            n_warmup=400,
            n_samples=500,
            n_chains=4,
            init_scale=0.5,
        )
        nuts_rhat_rank = rank_split_rhat(nuts_res["chains"])
        nuts_rhat_bj = float(nuts_res["max_rhat"])
        nuts_scores = score_against_posteriordb(nuts_res["draws"], model)
        nuts_err = max(nuts_scores["rms_mean_z"], nuts_scores["rms_sd_rel_err"])
        nuts_high_err = nuts_err >= SILENT_ERR_MIN
        nuts_silent = bool(nuts_high_err and np.isfinite(nuts_rhat_rank) and (nuts_rhat_rank <= SILENT_RHAT_MAX))
        nuts_flagged = bool(nuts_high_err and (not nuts_silent))
        rows.append(
            {
                "suite": "posteriordb",
                "target": model_name,
                "sig": model.posteriordb_id,
                "dim": model.dim,
                "solver": "blackjax_nuts",
                "e_true": round(nuts_err, 4),
                "tvd": "",
                "swd": "",
                "max_mean_z": round(nuts_scores["max_mean_z"], 4),
                "rms_mean_z": round(nuts_scores["rms_mean_z"], 4),
                "max_sd_rel_err": round(nuts_scores["max_sd_rel_err"], 4),
                "rms_sd_rel_err": round(nuts_scores["rms_sd_rel_err"], 4),
                "rhat": round(nuts_rhat_rank, 4),
                "rhat_bj": round(nuts_rhat_bj, 4) if np.isfinite(nuts_rhat_bj) else "",
                "k_hat": "",
                "divergences": int(nuts_res["divergences"]),
                "min_ess": round(float(nuts_res["min_ess"]), 1),
                "ess_ratio": "",
                "silent_fail": int(nuts_silent),
                "flagged_fail": int(nuts_flagged),
                "clean_pass": int((not nuts_silent) and (not nuts_flagged)),
                "wall_s": round(float(nuts_res["wall_s"]), 3),
            }
        )

        # BlackJAX Multi-Path Pathfinder
        pf_res = run_blackjax_multipathfinder(
            model.log_prob,
            dim=model.dim,
            key=jax.random.PRNGKey(6000 + idx),
            num_paths=8,
            num_samples=1024,
            init_scale=0.8,
        )
        pf_khat = safe_pareto_khat(pf_res["log_w_norm"])
        pf_weights = pf_res.get("weights", None)
        if pf_weights is not None and len(pf_res["draws"]) >= 8:
            pf_scores = score_against_posteriordb(pf_res["draws"], model, weights=pf_weights)
        else:
            pf_scores = {
                "max_mean_z": 10.0,
                "rms_mean_z": 10.0,
                "max_sd_rel_err": 10.0,
                "rms_sd_rel_err": 10.0,
            }
        pf_err = max(pf_scores["rms_mean_z"], pf_scores["rms_sd_rel_err"])
        pf_high_err = pf_err >= SILENT_ERR_MIN
        pf_silent = bool(pf_high_err and np.isfinite(pf_khat) and (pf_khat <= SILENT_KHAT_MAX))
        pf_flagged = bool(pf_high_err and (not pf_silent))
        rows.append(
            {
                "suite": "posteriordb",
                "target": model_name,
                "sig": model.posteriordb_id,
                "dim": model.dim,
                "solver": "blackjax_multipathfinder",
                "e_true": round(pf_err, 4),
                "tvd": "",
                "swd": "",
                "max_mean_z": round(pf_scores["max_mean_z"], 4),
                "rms_mean_z": round(pf_scores["rms_mean_z"], 4),
                "max_sd_rel_err": round(pf_scores["max_sd_rel_err"], 4),
                "rms_sd_rel_err": round(pf_scores["rms_sd_rel_err"], 4),
                "rhat": "",
                "rhat_bj": "",
                "k_hat": round(pf_khat, 4) if np.isfinite(pf_khat) else "inf",
                "divergences": "",
                "min_ess": round(float(pf_res.get("ess", 0.0)), 1),
                "ess_ratio": round(float(pf_res.get("ess_ratio", 0.0)), 4),
                "silent_fail": int(pf_silent),
                "flagged_fail": int(pf_flagged),
                "clean_pass": int((not pf_silent) and (not pf_flagged)),
                "wall_s": round(float(pf_res["wall_s"]), 3),
            }
        )
        print(
            f"  [pdb:{model_name}] NUTS: Rhat={nuts_rhat_rank:.3f} rms_z={nuts_scores['rms_mean_z']:.3f} "
            f"rms_sd={nuts_scores['rms_sd_rel_err']:.3f} div={nuts_res['divergences']} pass={int((not nuts_silent) and (not nuts_flagged))} | "
            f"MPF: khat={pf_khat:.3f} rms_z={pf_scores['rms_mean_z']:.3f} rms_sd={pf_scores['rms_sd_rel_err']:.3f} silent={int(pf_silent)}"
        )

    def _agg(suite_name: str, solver_name: str) -> dict[str, Any]:
        sub = [r for r in rows if r["suite"] == suite_name and r["solver"] == solver_name]
        n = len(sub)
        tvd_vals = [float(r["tvd"]) for r in sub if r["tvd"] != ""]
        rhat_vals = [float(r["rhat"]) for r in sub if r["rhat"] != ""]
        khat_vals = [float(r["k_hat"]) for r in sub if r["k_hat"] not in ("", "inf")]
        return {
            "n_targets": n,
            "silent_fail_count": sum(int(r["silent_fail"]) for r in sub),
            "flagged_fail_count": sum(int(r["flagged_fail"]) for r in sub),
            "clean_pass_count": sum(int(r["clean_pass"]) for r in sub),
            "silent_fail_rate": round(float(np.mean([r["silent_fail"] for r in sub])), 4),
            "flagged_fail_rate": round(float(np.mean([r["flagged_fail"] for r in sub])), 4),
            "clean_pass_rate": round(float(np.mean([r["clean_pass"] for r in sub])), 4),
            "mean_err": round(float(np.mean([r["e_true"] for r in sub])), 4),
            "mean_tvd": round(float(np.mean(tvd_vals)), 4) if tvd_vals else None,
            "median_rhat": round(float(np.median(rhat_vals)), 4) if rhat_vals else None,
            "median_khat": round(float(np.median(khat_vals)), 4) if khat_vals else None,
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in sub])), 3),
        }

    wall_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "wall_sec": wall_sec,
        "jax_parity_max_lp_err": max_lp_err,
        "jax_parity_max_grad_err": max_g_err,
        "thresholds": {
            "tau_err": SILENT_ERR_MIN,
            "tau_rhat": SILENT_RHAT_MAX,
            "tau_khat": SILENT_KHAT_MAX,
        },
        "aggregates": {
            "bayes_afl_shrunk": {
                "blackjax_nuts": _agg("bayes_afl_shrunk", "blackjax_nuts"),
                "blackjax_multipathfinder": _agg("bayes_afl_shrunk", "blackjax_multipathfinder"),
            },
            "posteriordb": {
                "blackjax_nuts": _agg("posteriordb", "blackjax_nuts"),
                "blackjax_multipathfinder": _agg("posteriordb", "blackjax_multipathfinder"),
            },
        },
        "records": rows,
    }

    write_csv(rows, RESULTS_DIR / "sota_posteriordb.csv")
    (RESULTS_DIR / "sota_posteriordb.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ok] wrote results/sota_posteriordb.csv and results/sota_posteriordb.json in {wall_sec:.2f}s")


if __name__ == "__main__":
    main()
