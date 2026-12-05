"""Benchmark runner for Paper 3: Bayes-AFL.

Executes real fuzzing campaigns (<90s CPU) comparing:
  1. Bayes-AFL (energy-guided coverage mutation + Delta-Shrinking + Oracle Solvability Gate)
  2. Random AST Fuzzing (no coverage feedback ablation)
  3. Static Benchmark Suite (4 classic exact-sampleable targets)
  4. Tier B Realistic Applied Bayesian Suite (6 models for transfer validation)

Also evaluates the Solver Failure Taxonomy across Local HMC, Pathfinder IS,
Tempered SMC, BayesSort Gen-1 (unhardened), BayesSort Gen-2 (audit-hardened),
and BayesSort Gen-3 (Phase-0 mode-probe + multi-diagnostic disagreement)
on discovered minimal counterexamples.

Writes real results to:
  - results/bench_results.csv
  - results/fuzz_trace.csv
  - results/bench_summary.json
"""

from __future__ import annotations

import csv
import json
import os
import platform
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

PAPER_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PAPER_ROOT / "results"
HARLEQUIN_ROOT = PAPER_ROOT.parents[1] / "harlequin"
if str(HARLEQUIN_ROOT) not in sys.path:
    sys.path.insert(0, str(HARLEQUIN_ROOT))

from bayes_afl import (  # noqa: E402
    SILENT_ERR_MIN,
    SILENT_KHAT_MAX,
    SILENT_RHAT_MAX,
    MeteredOracle,
    PushforwardProgram,
    attack_fitness,
    build_tier_b_models,
    check_red_hygiene,
    classify_outcome,
    corpus_seed_energy,
    delta_shrink,
    diagnostic_bitmap_key,
    evaluate_against_exact,
    is_diag_clean,
    make_initial_seeds,
    make_redteam_seeds,
    mutate_program,
    oracle_solvability_gate,
    program_to_dict,
    random_program,
    run_local_hmc,
    run_pathfinder_is,
    run_scout_modes,
    run_tempered_smc,
    silent_failure_margin,
    solve_bayessort,
)
from shared.metrics import energy_distance, mode_weight_tvd, sliced_wasserstein_distance  # noqa: E402
from shared.targets import get_target  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def is_silent_failure(
    stage_used: int,
    k_hat: float,
    rhat: float,
    e_true: float,
    tvd: float,
    divergences: int = 0,
    route: str | None = None,
) -> bool:
    """Silent failure: solver diagnostics report clean convergence while true error is high."""
    return classify_outcome(
        stage_used, k_hat, rhat, e_true, tvd, divergences=divergences, route=route
    )["silent_fail"]


def verify_analytical_gradients() -> float:
    """Verify analytical VJP gradients against central finite differences on a stacked AST."""
    rng = np.random.default_rng(123)
    prog = make_initial_seeds(rng, dim=3)[1]
    prog = mutate_program(prog, rng, idx=99)
    xs = prog.sample_exact(rng, 4)
    _, grads = prog.log_prob_and_grad_batch(xs)
    eps = 1e-6
    max_err = 0.0
    for i in range(len(xs)):
        for j in range(prog.dim):
            dx = np.zeros(prog.dim)
            dx[j] = eps
            lp_p, _ = prog.log_prob_and_grad_batch((xs[i] + dx)[None, :])
            lp_m, _ = prog.log_prob_and_grad_batch((xs[i] - dx)[None, :])
            fd = (lp_p[0] - lp_m[0]) / (2.0 * eps)
            max_err = max(max_err, abs(fd - grads[i, j]))
    assert max_err < 1e-5, f"Analytical gradient check failed: max_err={max_err:.2e}"
    # Also verify all 6 Tier B analytical gradients against central finite differences
    for m in build_tier_b_models(seed=42):
        pt = m.reference_draws[0]
        _, g_an = m.log_prob_and_grad(pt[None, :])
        for j in range(m.dim):
            dx = np.zeros(m.dim)
            dx[j] = eps
            lp_p, _ = m.log_prob_and_grad((pt + dx)[None, :])
            lp_m, _ = m.log_prob_and_grad((pt - dx)[None, :])
            fd = (lp_p[0] - lp_m[0]) / (2.0 * eps)
            err_j = abs(fd - g_an[0, j])
            assert err_j < 1e-4, f"Tier B gradient check failed on {m.name}[{j}]: err={err_j:.2e}"
            max_err = max(max_err, err_j)
    return float(max_err)


def evaluate_solver_on_program(
    prog: PushforwardProgram,
    solver_name: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run a single named solver on a PushforwardProgram and compute exact error & diagnostics."""
    oracle = MeteredOracle(dim=prog.dim, fn=prog.log_prob_and_grad_batch)
    if solver_name == "bayessort_gen1":
        res = solve_bayessort(oracle, rng, generation=1)
        stage_used = int(res["stage_used"])
    elif solver_name == "bayessort_gen2":
        res = solve_bayessort(oracle, rng, generation=2)
        stage_used = int(res["stage_used"])
    elif solver_name == "bayessort_gen3":
        res = solve_bayessort(oracle, rng, generation=3)
        stage_used = int(res["stage_used"])
    elif solver_name == "local_hmc":
        scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
        res = run_local_hmc(
            oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_warmup=65, n_samples=85
        )
        stage_used = 3
    elif solver_name == "pathfinder_is":
        scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
        res = run_pathfinder_is(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=400)
        stage_used = 1
    elif solver_name == "tempered_smc":
        scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
        res = run_tempered_smc(oracle, rng, init_modes=scout["modes"], n_particles=240, n_temps=12)
        stage_used = 3
    else:
        raise ValueError(f"Unknown solver: {solver_name}")

    t_ev0 = time.perf_counter()
    ev = evaluate_against_exact(prog, res["draws"], res["log_w"], seed=int(rng.integers(0, 10000)))
    exact_eval_ms = (time.perf_counter() - t_ev0) * 1000.0
    k_hat = float(res.get("k_hat", float("nan")))
    rhat = float(res.get("rhat", float("nan")))
    divergences = int(res.get("divergences", 0))
    route = res.get("route", None)
    out = classify_outcome(
        stage_used, k_hat, rhat, ev["e_true"], ev["tvd"], divergences=divergences, route=route
    )
    return {
        "solver": solver_name,
        "stage_used": stage_used,
        "route": route,
        "evals": int(oracle.calls),
        "k_hat": k_hat,
        "rhat": rhat,
        "divergences": divergences,
        "e_true": ev["e_true"],
        "tvd": ev["tvd"],
        "swd": ev["swd"],
        "ned": ev["ned"],
        "nqe": ev["nqe"],
        "diag_clean": out["diag_clean"],
        "accuracy_pass": out["accuracy_pass"],
        "strict_pass": out["strict_pass"],
        "flagged_pass": out["flagged_pass"],
        "flagged_fail": out["flagged_fail"],
        "silent_fail": out["silent_fail"],
        "exact_eval_ms": exact_eval_ms,
    }


# ---------------------------------------------------------------------------
# 1. Fuzzing Campaign: Bayes-AFL vs Random AST Fuzzing
# ---------------------------------------------------------------------------


def run_fuzz_campaign(
    method: str,
    seed: int,
    n_iterations: int = 32,
    target_solver: str = "bayessort_gen1",
    dim: int = 3,
    use_redteam_seeds: bool = False,
    run_shrink: bool = True,
    measure_timing: bool = False,
    backfill_oracle: bool = True,
) -> dict[str, Any]:
    """Run one fuzzing campaign ('bayes_afl' or 'random_ast') and record per-iteration trace."""
    rng = np.random.default_rng(seed * 101 + (7 if method == "bayes_afl" else 13))
    corpus: list[dict[str, Any]] = []
    branch_hits: dict[tuple[Any, ...], int] = {}
    sig_hits: dict[str, int] = {}
    trace_rows: list[dict[str, Any]] = []

    seeds = make_redteam_seeds(rng, dim=dim) if use_redteam_seeds else make_initial_seeds(rng, dim=dim)
    n_hyg_pass = 0
    n_oracle_checked = 0
    n_oracle_pass = 0
    n_silent_found = 0
    n_solvable_silent = 0
    oracle_witnesses: list[dict[str, Any]] = []
    shrunk_records: list[dict[str, Any]] = []
    unique_silent_sigs: set[str] = set()
    hygiene_times_ms: list[float] = []
    exact_eval_times_ms: list[float] = []
    exact_sample_times_ms: list[float] = []
    iter_times_ms: list[float] = []

    for it in range(n_iterations):
        t_it0 = time.perf_counter()
        if method == "bayes_afl":
            if it < len(seeds):
                cand = replace(seeds[it], name=f"afl_s{seed}_seed{it}")
            else:
                if corpus:
                    energies = np.array(
                        [corpus_seed_energy(e, branch_hits, sig_hits) for e in corpus],
                        dtype=np.float64,
                    )
                    energies = np.maximum(energies, 1e-6)
                    energies /= energies.sum()
                    parent = corpus[int(rng.choice(len(corpus), p=energies))]["program"]
                else:
                    parent = seeds[it % len(seeds)]
                cand = mutate_program(parent, rng, idx=it)
        elif method == "random_ast":
            cand = random_program(rng, idx=it, dim=dim)
        else:
            raise ValueError(f"Unknown method: {method}")

        t_h0 = time.perf_counter()
        ok_hyg, _, _ = check_red_hygiene(cand, rng)
        hygiene_times_ms.append((time.perf_counter() - t_h0) * 1000.0)
        if ok_hyg:
            n_hyg_pass += 1
            if measure_timing:
                t_rng = np.random.default_rng(10000 + dim * 100 + it)
                t_s0 = time.perf_counter()
                xs_bench = cand.sample_exact(t_rng, 800)
                cand.log_prob_and_grad_batch(xs_bench)
                exact_sample_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
            ev_s = evaluate_solver_on_program(cand, target_solver, rng)
            exact_eval_times_ms.append(float(ev_s["exact_eval_ms"]))
            branch = diagnostic_bitmap_key(
                cand,
                ev_s["stage_used"],
                ev_s["silent_fail"],
                ev_s["k_hat"],
                ev_s["rhat"],
                diag_clean=ev_s["diag_clean"],
                divergences=ev_s["divergences"],
                route=ev_s["route"],
            )
            branch_hits[branch] = branch_hits.get(branch, 0) + 1
            sig_c = cand.signature()
            sig_hits[sig_c] = sig_hits.get(sig_c, 0) + 1
            novelty = 0.12 / np.sqrt(branch_hits[branch])
            fit = attack_fitness(ev_s["stage_used"], ev_s["evals"], ev_s["e_true"], ev_s["silent_fail"])
            margin = silent_failure_margin(
                ev_s["stage_used"], ev_s["k_hat"], ev_s["rhat"], ev_s["e_true"], ev_s["tvd"], ev_s["silent_fail"]
            )
            if method == "bayes_afl":
                fit += novelty

            entry = {
                "program": cand,
                "fitness": float(fit),
                "silent_margin": float(margin),
                "branch": branch,
                **ev_s,
            }
            corpus.append(entry)

            if ev_s["silent_fail"]:
                n_silent_found += 1
                n_oracle_checked += 1
                ok_orc, orc_solver, orc_e = oracle_solvability_gate(cand, rng)
                if ok_orc:
                    n_oracle_pass += 1
                    n_solvable_silent += 1
                    unique_silent_sigs.add(cand.signature())
                    entry["oracle_solver"] = orc_solver
                    entry["oracle_e"] = orc_e
                    entry["oracle_ok"] = True
                    oracle_witnesses.append(
                        {
                            "iteration": it + 1,
                            "sig": cand.signature(),
                            "oracle_solver": orc_solver,
                            "oracle_e": round(float(orc_e), 4),
                            "clears_025": bool(orc_e < SILENT_ERR_MIN),
                        }
                    )
                else:
                    entry["oracle_ok"] = False

        iter_times_ms.append((time.perf_counter() - t_it0) * 1000.0)
        trace_rows.append(
            {
                "method": method,
                "seed": seed,
                "iteration": it + 1,
                "unique_bitmap_states": len(branch_hits),
                "cum_silent_failures": n_silent_found,
                "cum_solvable_silent": n_solvable_silent,
                "cum_unique_silent_sigs": len(unique_silent_sigs),
                "hygiene_pass_rate": n_hyg_pass / (it + 1),
            }
        )

    # Also check oracle solvability on non-silent top candidates if few silent were checked
    min_orc = 6 if backfill_oracle else 2
    max_orc = 8 if backfill_oracle else 2
    if n_oracle_checked < min_orc:
        for entry in sorted(corpus, key=lambda r: r["fitness"], reverse=True):
            if "oracle_ok" in entry:
                continue
            n_oracle_checked += 1
            ok_orc, orc_solver, orc_e = oracle_solvability_gate(entry["program"], rng)
            entry["oracle_ok"] = ok_orc
            entry["oracle_solver"] = orc_solver
            entry["oracle_e"] = orc_e
            if ok_orc:
                n_oracle_pass += 1
            if n_oracle_checked >= max_orc:
                break

    # Delta-Shrinking (ddmin) on solvable silent counterexamples (for Bayes-AFL)
    solvable_silents = [
        e for e in sorted(corpus, key=lambda r: r["fitness"], reverse=True)
        if e.get("silent_fail") and e.get("oracle_ok")
    ]
    shrunk_programs: list[PushforwardProgram] = []
    if method == "bayes_afl" and run_shrink:
        for slot, entry in enumerate(solvable_silents[:4]):
            prog = entry["program"]
            nodes_before = prog.ast_node_count()
            warps_before = len(prog.warps)
            intens_before = prog.warp_intensity()
            orig_e = entry["e_true"]
            shrink_budget = [3]

            def _accept(cand_p: PushforwardProgram) -> bool:
                if shrink_budget[0] <= 0:
                    return False
                shrink_budget[0] -= 1
                ok_h, _, _ = check_red_hygiene(cand_p, rng)
                if not ok_h:
                    return False
                ev_c = evaluate_solver_on_program(cand_p, target_solver, rng)
                return bool(ev_c["silent_fail"] or ev_c["e_true"] >= 0.80 * orig_e)

            shrunk = delta_shrink(prog, _accept, rng)
            if shrunk is not prog:
                ok_s_orc, _, _ = oracle_solvability_gate(shrunk, rng)
                if not ok_s_orc:
                    shrunk = prog

            nodes_after = shrunk.ast_node_count()
            warps_after = len(shrunk.warps)
            intens_after = shrunk.warp_intensity()
            shrunk_programs.append(shrunk)
            shrunk_records.append(
                {
                    "seed": seed,
                    "slot": slot,
                    "sig_before": prog.signature(),
                    "sig_after": shrunk.signature(),
                    "nodes_before": nodes_before,
                    "nodes_after": nodes_after,
                    "warps_before": warps_before,
                    "warps_after": warps_after,
                    "intensity_before": round(intens_before, 4),
                    "intensity_after": round(intens_after, 4),
                    "compression_ratio": round(nodes_after / max(nodes_before, 1), 4),
                    "e_true": round(entry["e_true"], 4),
                    "tvd": round(entry["tvd"], 4),
                    "k_hat": round(entry["k_hat"], 4) if np.isfinite(entry["k_hat"]) else None,
                    "oracle_solver": entry.get("oracle_solver", "unknown"),
                }
            )
    else:
        shrunk_programs = [e["program"] for e in solvable_silents[:4]]

    mean_e_true = float(np.mean([e["e_true"] for e in corpus])) if corpus else float("nan")
    mean_tvd = float(np.mean([e["tvd"] for e in corpus])) if corpus else float("nan")
    mean_evals = float(np.mean([e["evals"] for e in corpus])) if corpus else float("nan")
    accuracy_pass_count = int(sum(1 for e in corpus if e["accuracy_pass"]))
    strict_pass_count = int(sum(1 for e in corpus if e["strict_pass"]))
    flagged_pass_count = int(sum(1 for e in corpus if e["flagged_pass"]))
    flagged_fail_count = int(sum(1 for e in corpus if e["flagged_fail"]))
    silent_fail_count = int(sum(1 for e in corpus if e["silent_fail"]))
    accuracy_pass_rate = float(np.mean([e["accuracy_pass"] for e in corpus])) if corpus else 0.0
    strict_pass_rate = float(np.mean([e["strict_pass"] for e in corpus])) if corpus else 0.0
    flagged_pass_rate = float(np.mean([e["flagged_pass"] for e in corpus])) if corpus else 0.0
    flagged_fail_rate = float(np.mean([e["flagged_fail"] for e in corpus])) if corpus else 0.0

    return {
        "method": method,
        "seed": seed,
        "dim": dim,
        "target_solver": target_solver,
        "n_iterations": n_iterations,
        "hygiene_pass_rate": n_hyg_pass / n_iterations,
        "oracle_checked": n_oracle_checked,
        "oracle_pass_rate": n_oracle_pass / max(1, n_oracle_checked),
        "silent_failures": n_silent_found,
        "solvable_silent": n_solvable_silent,
        "silent_discovery_rate": n_solvable_silent / n_iterations,
        "accuracy_pass_count": accuracy_pass_count,
        "strict_pass_count": strict_pass_count,
        "flagged_pass_count": flagged_pass_count,
        "flagged_fail_count": flagged_fail_count,
        "silent_fail_count": silent_fail_count,
        "accuracy_pass_rate": accuracy_pass_rate,
        "strict_pass_rate": strict_pass_rate,
        "flagged_pass_rate": flagged_pass_rate,
        "flagged_fail_rate": flagged_fail_rate,
        "mean_e_true": mean_e_true,
        "mean_tvd": mean_tvd,
        "mean_evals": mean_evals,
        "unique_bitmap_states": len(branch_hits),
        "unique_silent_sigs": len(unique_silent_sigs),
        "oracle_witnesses": oracle_witnesses,
        "mean_hygiene_ms": float(np.mean(hygiene_times_ms)) if hygiene_times_ms else 0.0,
        "mean_exact_eval_ms": float(np.mean(exact_eval_times_ms)) if exact_eval_times_ms else 0.0,
        "mean_exact_sample_ms": float(np.mean(exact_sample_times_ms)) if exact_sample_times_ms else 0.0,
        "mean_iter_ms": float(np.mean(iter_times_ms)) if iter_times_ms else 0.0,
        "trace_rows": trace_rows,
        "shrunk_records": shrunk_records,
        "shrunk_programs": shrunk_programs,
    }


# ---------------------------------------------------------------------------
# 2. Static Benchmark Suite Baseline (harlequin/shared/targets.py)
# ---------------------------------------------------------------------------


def evaluate_static_suite(seed: int = 0) -> list[dict[str, Any]]:
    """Evaluate exact-sampleable targets from harlequin/shared/targets.py."""
    rng = np.random.default_rng(seed + 500)
    static_names = ["neals_funnel_10d", "rosenbrock_10d", "gmm_4mode_10d", "student_t_10d"]
    rows: list[dict[str, Any]] = []

    for name in static_names:
        tgt = get_target(name)
        assert tgt.exact_sample is not None
        ref_draws = np.asarray(tgt.exact_sample(jax.random.PRNGKey(seed + 77), 800), dtype=np.float64)
        vg_jit = jax.jit(jax.vmap(jax.value_and_grad(tgt.log_prob)))

        def fn_np(x: np.ndarray, _vg=vg_jit) -> tuple[np.ndarray, np.ndarray]:
            lp, g = _vg(jnp.asarray(x, dtype=jnp.float64))
            return np.asarray(lp, dtype=np.float64), np.asarray(g, dtype=np.float64)

        centered = ref_draws - np.mean(ref_draws, axis=0, keepdims=True)
        rms_scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))) + 1e-8

        for solver_name in ("local_hmc", "pathfinder_is", "bayessort_gen1", "bayessort_gen2", "bayessort_gen3"):
            oracle = MeteredOracle(dim=tgt.dim, fn=fn_np)
            if solver_name == "local_hmc":
                scout = run_scout_modes(oracle, rng, n_starts=10, n_steps=30)
                res = run_local_hmc(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_warmup=55, n_samples=75)
                stage_used = 3
            elif solver_name == "pathfinder_is":
                scout = run_scout_modes(oracle, rng, n_starts=10, n_steps=30)
                res = run_pathfinder_is(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=350)
                stage_used = 1
            elif solver_name == "bayessort_gen1":
                res = solve_bayessort(oracle, rng, generation=1)
                stage_used = int(res["stage_used"])
            elif solver_name == "bayessort_gen2":
                res = solve_bayessort(oracle, rng, generation=2)
                stage_used = int(res["stage_used"])
            else:
                res = solve_bayessort(oracle, rng, generation=3)
                stage_used = int(res["stage_used"])

            # Resample weighted draws for metrics (center before uniformity check, rtol=0)
            lw = np.asarray(res["log_w"], dtype=np.float64)
            draws = np.asarray(res["draws"], dtype=np.float64)
            lw_n = lw - np.max(lw)
            if float(np.max(np.abs(lw_n))) > 1e-12:
                p = np.exp(lw_n)
                p /= np.sum(p)
                idx = rng.choice(len(draws), size=min(800, len(draws)), replace=True, p=p)
                draws_eval = draws[idx]
            else:
                draws_eval = draws

            ed = energy_distance(draws_eval, ref_draws, max_samples=350, seed=seed)
            ned = float(ed / rms_scale)
            swd_raw = sliced_wasserstein_distance(draws_eval, ref_draws, n_projections=64, seed=seed)
            swd_norm = float(swd_raw / (rms_scale / np.sqrt(tgt.dim)))
            tvd = 0.0
            if tgt.mode_centers is not None and tgt.true_weights is not None:
                tvd = float(mode_weight_tvd(draws_eval, tgt.mode_centers, tgt.true_weights))
            e_true = float(max(ned, tvd, 0.5 * swd_norm))
            k_hat = float(res.get("k_hat", float("nan")))
            rhat = float(res.get("rhat", float("nan")))
            divergences = int(res.get("divergences", 0))
            route = res.get("route", None)
            out = classify_outcome(
                stage_used, k_hat, rhat, e_true, tvd, divergences=divergences, route=route
            )

            rows.append(
                {
                    "suite": "static_suite",
                    "target": name,
                    "dim": tgt.dim,
                    "solver": solver_name,
                    "stage_used": stage_used,
                    "evals": int(oracle.calls),
                    "e_true": round(e_true, 4),
                    "tvd": round(tvd, 4),
                    "swd": round(swd_norm, 4),
                    "k_hat": round(k_hat, 4) if np.isfinite(k_hat) else None,
                    "rhat": round(rhat, 4) if np.isfinite(rhat) else None,
                    "divergences": divergences,
                    "accuracy_pass": int(out["accuracy_pass"]),
                    "strict_pass": int(out["strict_pass"]),
                    "flagged_pass": int(out["flagged_pass"]),
                    "flagged_fail": int(out["flagged_fail"]),
                    "silent_fail": int(out["silent_fail"]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 3. Tier B Realistic Hierarchical Template Transfer Evaluation
# ---------------------------------------------------------------------------


def evaluate_tier_b(seed: int = 42) -> list[dict[str, Any]]:
    """Evaluate solvers on realistic Tier B hierarchical/mixture templates."""
    rng = np.random.default_rng(seed + 900)
    models = build_tier_b_models(seed=seed)
    rows: list[dict[str, Any]] = []

    for m in models:
        ref = m.reference_draws
        centered = ref - np.mean(ref, axis=0, keepdims=True)
        rms_scale = float(np.sqrt(np.mean(np.sum(centered**2, axis=1)))) + 1e-8

        for solver_name in (
            "pathfinder_is",
            "local_hmc",
            "tempered_smc",
            "bayessort_gen1",
            "bayessort_gen2",
            "bayessort_gen3",
        ):
            oracle = MeteredOracle(dim=m.dim, fn=m.log_prob_and_grad)
            if solver_name == "local_hmc":
                scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
                res = run_local_hmc(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_warmup=65, n_samples=85)
                stage_used = 3
            elif solver_name == "pathfinder_is":
                scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
                res = run_pathfinder_is(oracle, rng, scout["modes"][0], scout["inv_hess_diag"], n_draws=400)
                stage_used = 1
            elif solver_name == "tempered_smc":
                scout = run_scout_modes(oracle, rng, n_starts=12, n_steps=35)
                res = run_tempered_smc(oracle, rng, init_modes=scout["modes"], n_particles=240, n_temps=12)
                stage_used = 3
            elif solver_name == "bayessort_gen1":
                res = solve_bayessort(oracle, rng, generation=1)
                stage_used = int(res["stage_used"])
            elif solver_name == "bayessort_gen2":
                res = solve_bayessort(oracle, rng, generation=2)
                stage_used = int(res["stage_used"])
            else:
                res = solve_bayessort(oracle, rng, generation=3)
                stage_used = int(res["stage_used"])

            lw = np.asarray(res["log_w"], dtype=np.float64)
            draws = np.asarray(res["draws"], dtype=np.float64)
            lw_n = lw - np.max(lw)
            if float(np.max(np.abs(lw_n))) > 1e-12:
                p = np.exp(lw_n)
                p /= np.sum(p)
                idx = rng.choice(len(draws), size=min(800, len(draws)), replace=True, p=p)
                draws_eval = draws[idx]
            else:
                draws_eval = draws

            ed = energy_distance(draws_eval, ref, max_samples=350, seed=seed)
            ned = float(ed / rms_scale)
            swd_raw = sliced_wasserstein_distance(draws_eval, ref, n_projections=64, seed=seed)
            swd_norm = float(swd_raw / (rms_scale / np.sqrt(m.dim)))
            tvd = 0.0
            if m.mode_centers is not None and m.true_weights is not None:
                tvd = float(mode_weight_tvd(draws_eval, m.mode_centers, m.true_weights))
            e_true = float(max(ned, tvd, 0.5 * swd_norm))
            k_hat = float(res.get("k_hat", float("nan")))
            rhat = float(res.get("rhat", float("nan")))
            divergences = int(res.get("divergences", 0))
            route = res.get("route", None)
            out = classify_outcome(
                stage_used, k_hat, rhat, e_true, tvd, divergences=divergences, route=route
            )

            rows.append(
                {
                    "suite": "tier_b_hierarchical",
                    "target": m.name,
                    "pathology": m.pathology,
                    "dim": m.dim,
                    "solver": solver_name,
                    "stage_used": stage_used,
                    "evals": int(oracle.calls),
                    "e_true": round(e_true, 4),
                    "tvd": round(tvd, 4),
                    "swd": round(swd_norm, 4),
                    "k_hat": round(k_hat, 4) if np.isfinite(k_hat) else None,
                    "rhat": round(rhat, 4) if np.isfinite(rhat) else None,
                    "divergences": divergences,
                    "accuracy_pass": int(out["accuracy_pass"]),
                    "strict_pass": int(out["strict_pass"]),
                    "flagged_pass": int(out["flagged_pass"]),
                    "flagged_fail": int(out["flagged_fail"]),
                    "silent_fail": int(out["silent_fail"]),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 4. Closed-Loop Two-Player Co-Evolution (Direct Red-Teaming Gen-1/2/3 in 8D)
# ---------------------------------------------------------------------------


def run_closed_loop_coevolution(
    dim: int = 8,
    n_iterations: int = 18,
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, Any]:
    """Directly red-team BayesSort Gen-1, Gen-2, and Gen-3 under identical Bayes-AFL budgets
    on higher-dimensional asymmetric multi-mode + funnel-neck hybrids."""
    per_run_rows: list[dict[str, Any]] = []
    agg_by_gen: dict[str, dict[str, Any]] = {}
    targets = ("bayessort_gen1", "bayessort_gen2", "bayessort_gen3")

    for solver_name in targets:
        runs = []
        for s in seeds:
            camp = run_fuzz_campaign(
                method="bayes_afl",
                seed=s + 30,
                n_iterations=n_iterations,
                target_solver=solver_name,
                dim=dim,
                use_redteam_seeds=True,
                run_shrink=False,
                measure_timing=False,
                backfill_oracle=False,
            )
            runs.append(camp)
            per_run_rows.append(
                {
                    "experiment": "closed_loop_coevolution",
                    "dim": dim,
                    "target_solver": solver_name,
                    "seed": s,
                    "n_iterations": n_iterations,
                    "silent_failures": camp["silent_failures"],
                    "solvable_silent": camp["solvable_silent"],
                    "strict_pass_count": camp["strict_pass_count"],
                    "flagged_pass_count": camp["flagged_pass_count"],
                    "flagged_fail_count": camp["flagged_fail_count"],
                    "silent_fail_count": camp["silent_fail_count"],
                    "accuracy_pass_count": camp["accuracy_pass_count"],
                    "silent_discovery_rate": round(camp["silent_discovery_rate"], 4),
                    "flagged_fail_rate": round(camp["flagged_fail_rate"], 4),
                    "flagged_pass_rate": round(camp["flagged_pass_rate"], 4),
                    "strict_pass_rate": round(camp["strict_pass_rate"], 4),
                    "accuracy_pass_rate": round(camp["accuracy_pass_rate"], 4),
                    "mean_e_true": round(camp["mean_e_true"], 4),
                    "mean_tvd": round(camp["mean_tvd"], 4),
                    "mean_evals": round(camp["mean_evals"], 1),
                    "hygiene_pass_rate": round(camp["hygiene_pass_rate"], 4),
                    "oracle_pass_rate": round(camp["oracle_pass_rate"], 4),
                    "unique_bitmap_states": camp["unique_bitmap_states"],
                    "unique_silent_sigs": camp["unique_silent_sigs"],
                }
            )
            print(
                f"  [co-evol d={dim} {solver_name:14s} s={s}] "
                f"solvable_silent={camp['solvable_silent']:2d}/{n_iterations} "
                f"raw_silent={camp['silent_failures']:2d} "
                f"4way=({camp['strict_pass_count']},{camp['flagged_pass_count']},{camp['flagged_fail_count']},{camp['silent_fail_count']}) "
                f"e_true={camp['mean_e_true']:.3f}"
            )

        agg_by_gen[solver_name] = {
            "dim": dim,
            "n_seeds": len(seeds),
            "n_iterations_per_seed": n_iterations,
            "total_evaluations": len(seeds) * n_iterations,
            "total_silent_failures": int(sum(c["silent_failures"] for c in runs)),
            "total_solvable_silent": int(sum(c["solvable_silent"] for c in runs)),
            "total_strict_pass": int(sum(c["strict_pass_count"] for c in runs)),
            "total_flagged_pass": int(sum(c["flagged_pass_count"] for c in runs)),
            "total_flagged_fail": int(sum(c["flagged_fail_count"] for c in runs)),
            "total_silent_fail": int(sum(c["silent_fail_count"] for c in runs)),
            "total_accuracy_pass": int(sum(c["accuracy_pass_count"] for c in runs)),
            "mean_solvable_silent": round(float(np.mean([c["solvable_silent"] for c in runs])), 2),
            "mean_silent_discovery_rate": round(float(np.mean([c["silent_discovery_rate"] for c in runs])), 4),
            "mean_raw_silent_rate": round(float(np.mean([c["silent_failures"] / n_iterations for c in runs])), 4),
            "mean_flagged_fail_rate": round(float(np.mean([c["flagged_fail_rate"] for c in runs])), 4),
            "mean_flagged_pass_rate": round(float(np.mean([c["flagged_pass_rate"] for c in runs])), 4),
            "mean_strict_pass_rate": round(float(np.mean([c["strict_pass_rate"] for c in runs])), 4),
            "mean_accuracy_pass_rate": round(float(np.mean([c["accuracy_pass_rate"] for c in runs])), 4),
            "mean_e_true": round(float(np.mean([c["mean_e_true"] for c in runs])), 4),
            "mean_tvd": round(float(np.mean([c["mean_tvd"] for c in runs])), 4),
            "mean_evals": round(float(np.mean([c["mean_evals"] for c in runs])), 1),
            "mean_hygiene_pass_rate": round(float(np.mean([c["hygiene_pass_rate"] for c in runs])), 4),
            "mean_oracle_pass_rate": round(float(np.mean([c["oracle_pass_rate"] for c in runs])), 4),
            "mean_unique_silent_sigs": round(float(np.mean([c["unique_silent_sigs"] for c in runs])), 2),
        }

    gen1_rate = agg_by_gen["bayessort_gen1"]["mean_silent_discovery_rate"]
    for solver_name in targets:
        cur_rate = agg_by_gen[solver_name]["mean_silent_discovery_rate"]
        gain = (gen1_rate - cur_rate) / gen1_rate if gen1_rate > 0 else 0.0
        agg_by_gen[solver_name]["robustness_gain_vs_gen1"] = round(float(gain), 4)

    return {
        "dim": dim,
        "n_seeds": len(seeds),
        "n_iterations_per_seed": n_iterations,
        "by_generation": agg_by_gen,
        "runs": per_run_rows,
    }


# ---------------------------------------------------------------------------
# 5. Dimensional Scaling Check (4D -> 8D -> 12D)
# ---------------------------------------------------------------------------


def run_dimensional_scaling(
    dims: tuple[int, ...] = (4, 8, 12),
    n_iterations: int = 16,
    seeds: tuple[int, ...] = (0, 1),
) -> dict[str, Any]:
    """Measure exact pushforward evaluation speed (ms/candidate) and solvable silent-failure
    discovery rate as dimension scales from 4D to 12D."""
    per_run_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    for d in dims:
        runs = []
        for s in seeds:
            camp = run_fuzz_campaign(
                method="bayes_afl",
                seed=s + 60,
                n_iterations=n_iterations,
                target_solver="bayessort_gen1",
                dim=d,
                use_redteam_seeds=False,
                run_shrink=False,
                measure_timing=True,
                backfill_oracle=False,
            )
            runs.append(camp)
            pf_total_ms = camp["mean_exact_sample_ms"] + camp["mean_exact_eval_ms"] + camp["mean_hygiene_ms"]
            per_run_rows.append(
                {
                    "dim": d,
                    "seed": s,
                    "n_iterations": n_iterations,
                    "exact_sample_ms": round(camp["mean_exact_sample_ms"], 2),
                    "exact_eval_ms": round(camp["mean_exact_eval_ms"], 2),
                    "hygiene_ms": round(camp["mean_hygiene_ms"], 2),
                    "pushforward_total_ms": round(pf_total_ms, 2),
                    "iter_total_ms": round(camp["mean_iter_ms"], 2),
                    "silent_failures": camp["silent_failures"],
                    "solvable_silent": camp["solvable_silent"],
                    "silent_discovery_rate": round(camp["silent_discovery_rate"], 4),
                    "hygiene_pass_rate": round(camp["hygiene_pass_rate"], 4),
                    "oracle_pass_rate": round(camp["oracle_pass_rate"], 4),
                    "unique_bitmap_states": camp["unique_bitmap_states"],
                }
            )
            print(
                f"  [dim-scale d={d:2d} s={s}] pf_ms={pf_total_ms:5.1f}ms "
                f"(sample={camp['mean_exact_sample_ms']:.2f}, eval={camp['mean_exact_eval_ms']:.1f}, hyg={camp['mean_hygiene_ms']:.2f}) "
                f"solvable_silent={camp['solvable_silent']:2d}/{n_iterations} "
                f"hyg={camp['hygiene_pass_rate']:.2f} orc={camp['oracle_pass_rate']:.2f}"
            )

        mean_samp = float(np.mean([c["mean_exact_sample_ms"] for c in runs]))
        mean_ev = float(np.mean([c["mean_exact_eval_ms"] for c in runs]))
        mean_hyg = float(np.mean([c["mean_hygiene_ms"] for c in runs]))
        agg_rows.append(
            {
                "dim": d,
                "n_seeds": len(seeds),
                "n_iterations_per_seed": n_iterations,
                "exact_sample_ms": round(mean_samp, 2),
                "exact_eval_ms": round(mean_ev, 2),
                "hygiene_ms": round(mean_hyg, 2),
                "pushforward_total_ms": round(mean_samp + mean_ev + mean_hyg, 2),
                "iter_total_ms": round(float(np.mean([c["mean_iter_ms"] for c in runs])), 2),
                "mean_solvable_silent": round(float(np.mean([c["solvable_silent"] for c in runs])), 2),
                "mean_silent_discovery_rate": round(float(np.mean([c["silent_discovery_rate"] for c in runs])), 4),
                "mean_hygiene_pass_rate": round(float(np.mean([c["hygiene_pass_rate"] for c in runs])), 4),
                "mean_oracle_pass_rate": round(float(np.mean([c["oracle_pass_rate"] for c in runs])), 4),
                "mean_bitmap_states": round(float(np.mean([c["unique_bitmap_states"] for c in runs])), 2),
            }
        )

    return {
        "dims": list(dims),
        "n_seeds": len(seeds),
        "n_iterations_per_seed": n_iterations,
        "by_dim": agg_rows,
        "runs": per_run_rows,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    grad_err = verify_analytical_gradients()
    print(f"[ok] analytical VJP gradient check passed (max_err={grad_err:.2e})")

    seeds = [0, 1, 2]
    n_iterations = 32
    all_trace_rows: list[dict[str, Any]] = []
    campaign_summaries: list[dict[str, Any]] = []
    all_shrunk_records: list[dict[str, Any]] = []
    discovered_counterexamples: list[PushforwardProgram] = []

    for method in ("bayes_afl", "random_ast"):
        for s in seeds:
            camp = run_fuzz_campaign(method=method, seed=s, n_iterations=n_iterations, target_solver="bayessort_gen1")
            all_trace_rows.extend(camp["trace_rows"])
            all_shrunk_records.extend(camp["shrunk_records"])
            if method == "bayes_afl":
                discovered_counterexamples.extend(camp["shrunk_programs"])
            campaign_summaries.append(
                {
                    "record_type": "campaign",
                    "method": method,
                    "seed": s,
                    "n_iterations": camp["n_iterations"],
                    "unique_bitmap_states": camp["unique_bitmap_states"],
                    "silent_failures": camp["silent_failures"],
                    "solvable_silent": camp["solvable_silent"],
                    "silent_discovery_rate": round(camp["silent_discovery_rate"], 4),
                    "hygiene_pass_rate": round(camp["hygiene_pass_rate"], 4),
                    "oracle_pass_rate": round(camp["oracle_pass_rate"], 4),
                    "oracle_checked": camp["oracle_checked"],
                    "unique_silent_sigs": camp["unique_silent_sigs"],
                    "oracle_witnesses": camp["oracle_witnesses"],
                }
            )
            print(
                f"  [{method:10s} seed={s}] bitmap={camp['unique_bitmap_states']:2d} "
                f"solvable_silent={camp['solvable_silent']:2d}/{n_iterations} "
                f"hyg={camp['hygiene_pass_rate']:.2f} orc={camp['oracle_pass_rate']:.2f}"
            )

    # Deduplicate discovered minimal counterexamples for solver taxonomy
    seen_sigs: set[str] = set()
    taxonomy_progs: list[PushforwardProgram] = []
    for p in discovered_counterexamples:
        if p.signature() not in seen_sigs or len(taxonomy_progs) < 8:
            taxonomy_progs.append(p)
            seen_sigs.add(p.signature())
        if len(taxonomy_progs) >= 10:
            break

    # Freeze blinded panel using a dedicated isometry RNG so internal and BlackJAX
    # runners share the EXACT same 10 blinded targets (bases, warps, isometries, offsets).
    panel_iso_rng = np.random.default_rng(2026)
    blinded_panel: list[tuple[PushforwardProgram, PushforwardProgram]] = []
    panel_serialized: list[dict[str, Any]] = []
    for idx, prog in enumerate(taxonomy_progs):
        blind_prog = prog.with_random_isometry(panel_iso_rng)
        blinded_panel.append((prog, blind_prog))
        panel_serialized.append(
            {
                "ce_id": f"ce_{idx}",
                "unblinded": program_to_dict(prog),
                "blinded": program_to_dict(blind_prog),
            }
        )
    (RESULTS_DIR / "panel_programs.json").write_text(
        json.dumps({"panel": panel_serialized}, indent=2), encoding="utf-8"
    )

    # Evaluate all 6 solvers under random isometry blinding on discovered minimal counterexamples
    taxonomy_rows: list[dict[str, Any]] = []
    solver_rng = np.random.default_rng(20260)
    solvers = ("local_hmc", "pathfinder_is", "tempered_smc", "bayessort_gen1", "bayessort_gen2", "bayessort_gen3")
    for idx, (prog, blind_prog) in enumerate(blinded_panel):
        for solver_name in solvers:
            ev = evaluate_solver_on_program(blind_prog, solver_name, solver_rng)
            taxonomy_rows.append(
                {
                    "record_type": "taxonomy",
                    "ce_id": f"ce_{idx}",
                    "sig": prog.signature(),
                    "primary_warp": prog.primary_warp_name(),
                    "is_multimodal": int(prog.base.n_components > 1),
                    "ast_nodes": prog.ast_node_count(),
                    "solver": solver_name,
                    "stage_used": ev["stage_used"],
                    "evals": ev["evals"],
                    "e_true": round(ev["e_true"], 4),
                    "tvd": round(ev["tvd"], 4),
                    "swd": round(ev["swd"], 4),
                    "k_hat": round(ev["k_hat"], 4) if np.isfinite(ev["k_hat"]) else "",
                    "rhat": round(ev["rhat"], 4) if np.isfinite(ev["rhat"]) else "",
                    "divergences": ev["divergences"],
                    "accuracy_pass": int(ev["accuracy_pass"]),
                    "strict_pass": int(ev["strict_pass"]),
                    "flagged_pass": int(ev["flagged_pass"]),
                    "flagged_fail": int(ev["flagged_fail"]),
                    "silent_fail": int(ev["silent_fail"]),
                }
            )

    static_rows = evaluate_static_suite(seed=0)
    tier_b_rows = evaluate_tier_b(seed=42)

    print("[stage] closed-loop two-player co-evolution (8D direct red-teaming Gen-1/2/3)")
    coevolution_res = run_closed_loop_coevolution(dim=8, n_iterations=8, seeds=(0, 1, 2))

    print("[stage] dimensional scaling check (4D -> 8D -> 12D)")
    dim_scaling_res = run_dimensional_scaling(dims=(4, 8, 12), n_iterations=8, seeds=(0, 1))

    # Save CSVs
    write_csv(all_trace_rows, RESULTS_DIR / "fuzz_trace.csv")
    write_csv(coevolution_res["runs"], RESULTS_DIR / "coevolution_redteam.csv")
    write_csv(dim_scaling_res["by_dim"], RESULTS_DIR / "dim_scaling.csv")

    # Unified bench_results.csv contains taxonomy + static + tier_b rows with one consistent outcome schema
    unified_rows: list[dict[str, Any]] = []
    for r in taxonomy_rows:
        unified_rows.append(
            {
                "suite": "bayes_afl_shrunk",
                "target": r["ce_id"],
                "signature": r["sig"],
                "primary_warp": r["primary_warp"],
                "is_multimodal": r["is_multimodal"],
                "solver": r["solver"],
                "stage_used": r["stage_used"],
                "evals": r["evals"],
                "e_true": r["e_true"],
                "tvd": r["tvd"],
                "swd": r["swd"],
                "k_hat": r["k_hat"],
                "rhat": r["rhat"],
                "divergences": r["divergences"],
                "accuracy_pass": r["accuracy_pass"],
                "strict_pass": r["strict_pass"],
                "flagged_pass": r["flagged_pass"],
                "flagged_fail": r["flagged_fail"],
                "silent_fail": r["silent_fail"],
            }
        )
    for r in static_rows:
        unified_rows.append(
            {
                "suite": r["suite"],
                "target": r["target"],
                "signature": f"d{r['dim']}:{r['target']}",
                "primary_warp": "static",
                "is_multimodal": int("gmm" in r["target"]),
                "solver": r["solver"],
                "stage_used": r["stage_used"],
                "evals": r["evals"],
                "e_true": r["e_true"],
                "tvd": r["tvd"],
                "swd": r["swd"],
                "k_hat": "" if r["k_hat"] is None else r["k_hat"],
                "rhat": "" if r["rhat"] is None else r["rhat"],
                "divergences": r["divergences"],
                "accuracy_pass": r["accuracy_pass"],
                "strict_pass": r["strict_pass"],
                "flagged_pass": r["flagged_pass"],
                "flagged_fail": r["flagged_fail"],
                "silent_fail": r["silent_fail"],
            }
        )
    for r in tier_b_rows:
        unified_rows.append(
            {
                "suite": r["suite"],
                "target": r["target"],
                "signature": f"d{r['dim']}:{r['pathology']}",
                "primary_warp": r["pathology"],
                "is_multimodal": int("multimodal" in r["pathology"] or "4mode" in r["pathology"]),
                "solver": r["solver"],
                "stage_used": r["stage_used"],
                "evals": r["evals"],
                "e_true": r["e_true"],
                "tvd": r["tvd"],
                "swd": r["swd"],
                "k_hat": "" if r["k_hat"] is None else r["k_hat"],
                "rhat": "" if r["rhat"] is None else r["rhat"],
                "divergences": r["divergences"],
                "accuracy_pass": r["accuracy_pass"],
                "strict_pass": r["strict_pass"],
                "flagged_pass": r["flagged_pass"],
                "flagged_fail": r["flagged_fail"],
                "silent_fail": r["silent_fail"],
            }
        )
    write_csv(unified_rows, RESULTS_DIR / "bench_results.csv")

    # Aggregate summary JSON
    def _agg_method(m: str) -> dict[str, float]:
        sub = [c for c in campaign_summaries if c["method"] == m]
        return {
            "mean_bitmap_states": round(float(np.mean([c["unique_bitmap_states"] for c in sub])), 2),
            "sd_bitmap_states": round(float(np.std([c["unique_bitmap_states"] for c in sub], ddof=1)), 2),
            "mean_solvable_silent": round(float(np.mean([c["solvable_silent"] for c in sub])), 2),
            "mean_silent_discovery_rate": round(float(np.mean([c["silent_discovery_rate"] for c in sub])), 4),
            "mean_hygiene_pass_rate": round(float(np.mean([c["hygiene_pass_rate"] for c in sub])), 4),
            "mean_oracle_pass_rate": round(float(np.mean([c["oracle_pass_rate"] for c in sub])), 4),
        }

    def _agg_solver(s: str) -> dict[str, Any]:
        sub = [r for r in taxonomy_rows if r["solver"] == s]
        return {
            "n_targets": len(sub),
            "silent_fail_rate": round(float(np.mean([r["silent_fail"] for r in sub])), 4),
            "flagged_fail_rate": round(float(np.mean([r["flagged_fail"] for r in sub])), 4),
            "flagged_pass_rate": round(float(np.mean([r["flagged_pass"] for r in sub])), 4),
            "strict_pass_rate": round(float(np.mean([r["strict_pass"] for r in sub])), 4),
            "accuracy_pass_rate": round(float(np.mean([r["accuracy_pass"] for r in sub])), 4),
            "mean_e_true": round(float(np.mean([r["e_true"] for r in sub])), 4),
            "mean_tvd": round(float(np.mean([r["tvd"] for r in sub])), 4),
            "mean_swd": round(float(np.mean([r["swd"] for r in sub])), 4),
            "mean_evals": round(float(np.mean([r["evals"] for r in sub])), 1),
        }

    shrink_comp = (
        round(float(np.mean([r["compression_ratio"] for r in all_shrunk_records])), 4)
        if all_shrunk_records
        else 1.0
    )
    mean_warps_before = (
        round(float(np.mean([r["warps_before"] for r in all_shrunk_records])), 2)
        if all_shrunk_records
        else 0.0
    )
    mean_warps_after = (
        round(float(np.mean([r["warps_after"] for r in all_shrunk_records])), 2)
        if all_shrunk_records
        else 0.0
    )
    mean_intens_before = (
        round(float(np.mean([r["intensity_before"] for r in all_shrunk_records])), 3)
        if all_shrunk_records
        else 0.0
    )
    mean_intens_after = (
        round(float(np.mean([r["intensity_after"] for r in all_shrunk_records])), 3)
        if all_shrunk_records
        else 0.0
    )

    tier_b_models_meta = {
        m.name: m.ref_meta for m in build_tier_b_models(seed=42) if m.ref_meta is not None
    }
    cpu_model = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    hardware_info = {
        "cpu_model": cpu_model,
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "xla_flags": os.environ.get("XLA_FLAGS", "unset"),
    }

    wall_sec = time.perf_counter() - t0
    summary = {
        "wall_sec": round(wall_sec, 2),
        "hardware": hardware_info,
        "grad_max_err": grad_err,
        "n_seeds": len(seeds),
        "n_iterations_per_seed": n_iterations,
        "campaigns": campaign_summaries,
        "method_comparison": {
            "bayes_afl": _agg_method("bayes_afl"),
            "random_ast": _agg_method("random_ast"),
            "static_suite": {
                "n_targets": len(set(r["target"] for r in static_rows)),
                "gen1_silent_fail_rate": round(
                    float(np.mean([r["silent_fail"] for r in static_rows if r["solver"] == "bayessort_gen1"])), 4
                ),
                "gen2_silent_fail_rate": round(
                    float(np.mean([r["silent_fail"] for r in static_rows if r["solver"] == "bayessort_gen2"])), 4
                ),
                "gen3_silent_fail_rate": round(
                    float(np.mean([r["silent_fail"] for r in static_rows if r["solver"] == "bayessort_gen3"])), 4
                ),
            },
        },
        "delta_shrinking": {
            "n_shrunk_evaluated": len(all_shrunk_records),
            "mean_node_compression_ratio": shrink_comp,
            "mean_warps_before": mean_warps_before,
            "mean_warps_after": mean_warps_after,
            "mean_intensity_before": mean_intens_before,
            "mean_intensity_after": mean_intens_after,
            "records": all_shrunk_records,
        },
        "solver_taxonomy": {s: _agg_solver(s) for s in solvers},
        "static_suite_results": static_rows,
        "tier_b_reference_meta": tier_b_models_meta,
        "tier_b_results": tier_b_rows,
        "closed_loop_coevolution": coevolution_res,
        "dimensional_scaling": dim_scaling_res,
    }
    (RESULTS_DIR / "bench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[done] benchmark completed in {wall_sec:.2f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
