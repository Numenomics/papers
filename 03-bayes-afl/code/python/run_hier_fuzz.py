#!/usr/bin/env python3
"""Automated 4D-5D Stan-Like Hierarchical AST Fuzzing & Delta-Shrinking Campaign for Paper 3.

Exercises all three q=1 Stan-like hierarchical primitives (PartiallyCenteredGroupFunnel,
LocalGlobalHorseshoeWarp, CorrelatedLogisticSkewBlock) directly inside Bayes-AFL's
coverage-guided AST mutator and budgeted Delta-Shrinking (ddmin), verifying:
  1. 100% compositional finite-variance certification (q = 1.0) and Red Hygiene pass rate.
  2. Autonomous discovery and ddmin structural/intensity compression of minimal Stan-like
     hierarchical silent failures without hand-crafting.
  3. Cross-library verification of the autonomously discovered & shrunk minimal counterexamples
     (under random isometry blinding) against BayesSort Gen-1, calibrated BayesSort Gen-3,
     and production BlackJAX Window-Adapted NUTS (diagonal mass matrix).

Writes:
  - results/hier_fuzz.csv
  - results/hier_fuzz.json
"""

from __future__ import annotations

import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_ROOT = SCRIPT_DIR.parents[1]
RESULTS_DIR = PAPER_ROOT / "results"
HARLEQUIN_ROOT = PAPER_ROOT.parents[1] / "harlequin"
for _p in (SCRIPT_DIR, HARLEQUIN_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bayes_afl import (  # noqa: E402
    MeteredOracle,
    PushforwardProgram,
    attack_fitness,
    check_red_hygiene,
    classify_outcome,
    corpus_seed_energy,
    delta_shrink,
    diagnostic_bitmap_key,
    evaluate_against_exact,
    has_guaranteed_finite_variance,
    has_hierarchical_warp,
    make_hierarchical_seeds,
    mutate_program,
    oracle_solvability_gate,
    program_to_dict,
    silent_failure_margin,
    solve_bayessort,
)
from run_sota_posteriordb import (  # noqa: E402
    blackjax_folded_rhat,
    chain_minority_occupancy,
    program_to_jax_log_prob,
    run_blackjax_nuts_instrumented,
)


def run_hier_seed_campaign(
    seed: int,
    dim: int,
    n_iterations: int = 24,
) -> dict[str, Any]:
    """Run one automated 4D/5D hierarchical Bayes-AFL campaign targeting BayesSort Gen-1."""
    rng = np.random.default_rng(700 + seed * 37)
    seeds = make_hierarchical_seeds(rng, dim=dim)
    corpus: list[dict[str, Any]] = []
    branch_hits: dict[tuple[Any, ...], int] = {}
    sig_hits: dict[str, int] = {}

    n_q1_certified = 0
    n_hyg_pass = 0
    n_silent = 0
    n_solvable_silent = 0
    n_hier_solvable_silent = 0
    primitives_seen: set[str] = set()

    for it in range(n_iterations):
        if it < len(seeds):
            cand = replace(seeds[it], name=f"hf_s{seed}_d{dim}_seed{it}")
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
            cand = mutate_program(
                parent, rng, idx=it, include_hierarchical=True, hierarchical_only=True
            )

        ok_var, p_exp, _ = has_guaranteed_finite_variance(cand)
        if ok_var and abs(p_exp - 1.0) < 1e-12:
            n_q1_certified += 1

        ok_hyg, _, _ = check_red_hygiene(cand, rng)
        if not ok_hyg:
            continue
        n_hyg_pass += 1

        for w in cand.warps:
            wname = type(w).__name__
            if wname in (
                "PartiallyCenteredGroupFunnel",
                "LocalGlobalHorseshoeWarp",
                "CorrelatedLogisticSkewBlock",
            ):
                primitives_seen.add(wname)

        oracle = MeteredOracle(dim=cand.dim, fn=cand.log_prob_and_grad_batch)
        res = solve_bayessort(oracle, rng, generation=1)
        ev = evaluate_against_exact(cand, res["draws"], res["log_w"], seed=int(rng.integers(0, 10000)))
        out = classify_outcome(
            res["stage_used"],
            res["k_hat"],
            res["rhat"],
            ev["e_true"],
            ev["tvd"],
            divergences=res["divergences"],
            route=res["route"],
        )
        branch = diagnostic_bitmap_key(
            cand,
            res["stage_used"],
            out["silent_fail"],
            res["k_hat"],
            res["rhat"],
            diag_clean=out["diag_clean"],
            divergences=res["divergences"],
            route=res["route"],
        )
        branch_hits[branch] = branch_hits.get(branch, 0) + 1
        sig = cand.signature()
        sig_hits[sig] = sig_hits.get(sig, 0) + 1
        fit = attack_fitness(res["stage_used"], oracle.calls, ev["e_true"], out["silent_fail"]) + 0.12 / np.sqrt(
            branch_hits[branch]
        )
        marg = silent_failure_margin(
            res["stage_used"], res["k_hat"], res["rhat"], ev["e_true"], ev["tvd"], out["silent_fail"]
        )
        entry: dict[str, Any] = {
            "program": cand,
            "fitness": float(fit),
            "silent_margin": float(marg),
            "branch": branch,
            "stage_used": int(res["stage_used"]),
            "evals": int(oracle.calls),
            "k_hat": float(res["k_hat"]),
            "rhat": float(res["rhat"]),
            **ev,
            **out,
        }
        if out["silent_fail"]:
            n_silent += 1
            ok_orc, orc_sv, orc_e = oracle_solvability_gate(cand, rng)
            entry["oracle_ok"] = ok_orc
            entry["oracle_solver"] = orc_sv
            entry["oracle_e"] = float(orc_e)
            if ok_orc:
                n_solvable_silent += 1
                if has_hierarchical_warp(cand):
                    n_hier_solvable_silent += 1
        corpus.append(entry)

    # Budgeted Delta-Shrinking (ddmin, 4-check cap) on top promoted hierarchical solvable silent failures
    hier_solv = [
        e
        for e in sorted(corpus, key=lambda r: r["fitness"], reverse=True)
        if e.get("silent_fail") and e.get("oracle_ok") and has_hierarchical_warp(e["program"])
    ]
    shrunk_records: list[dict[str, Any]] = []
    shrunk_programs: list[tuple[PushforwardProgram, dict[str, Any]]] = []

    for slot, entry in enumerate(hier_solv[:2]):
        p0 = entry["program"]
        nodes_before = p0.ast_node_count()
        warps_before = len(p0.warps)
        intens_before = p0.warp_intensity()
        orig_e = float(entry["e_true"])
        budget = [4]

        def _accept(cand_p: PushforwardProgram) -> bool:
            if budget[0] <= 0 or (not has_hierarchical_warp(cand_p)):
                return False
            budget[0] -= 1
            ok_h, _, _ = check_red_hygiene(cand_p, rng)
            if not ok_h:
                return False
            orc = MeteredOracle(dim=cand_p.dim, fn=cand_p.log_prob_and_grad_batch)
            r_c = solve_bayessort(orc, rng, generation=1)
            ev_c = evaluate_against_exact(cand_p, r_c["draws"], r_c["log_w"], seed=int(rng.integers(0, 10000)))
            out_c = classify_outcome(
                r_c["stage_used"],
                r_c["k_hat"],
                r_c["rhat"],
                ev_c["e_true"],
                ev_c["tvd"],
                divergences=r_c["divergences"],
                route=r_c["route"],
            )
            return bool(out_c["silent_fail"] or ev_c["e_true"] >= 0.80 * orig_e)

        p_shrunk = delta_shrink(p0, _accept, rng)
        if p_shrunk is not p0:
            ok_s_orc, _, _ = oracle_solvability_gate(p_shrunk, rng)
            if not ok_s_orc:
                p_shrunk = p0

        ok_sv, p_exp_s, _ = has_guaranteed_finite_variance(p_shrunk)
        assert ok_sv and abs(p_exp_s - 1.0) < 1e-12

        rec = {
            "seed": seed,
            "dim": dim,
            "slot": slot,
            "sig_before": p0.signature(),
            "sig_after": p_shrunk.signature(),
            "primary_warp_after": p_shrunk.primary_warp_name(),
            "n_components": p_shrunk.base.n_components,
            "nodes_before": nodes_before,
            "nodes_after": p_shrunk.ast_node_count(),
            "warps_before": warps_before,
            "warps_after": len(p_shrunk.warps),
            "intensity_before": round(intens_before, 4),
            "intensity_after": round(p_shrunk.warp_intensity(), 4),
            "node_compression_ratio": round(p_shrunk.ast_node_count() / max(nodes_before, 1), 4),
            "pre_shrink_gen1_e_true": round(orig_e, 4),
            "pre_shrink_gen1_tvd": round(float(entry["tvd"]), 4),
            "oracle_solver": entry.get("oracle_solver", "unknown"),
            "oracle_e": round(float(entry.get("oracle_e", float("nan"))), 4),
            "q_exponent": p_exp_s,
        }
        shrunk_records.append(rec)
        shrunk_programs.append((p_shrunk, rec))

    return {
        "seed": seed,
        "dim": dim,
        "n_iterations": n_iterations,
        "q1_certified": n_q1_certified,
        "hygiene_pass": n_hyg_pass,
        "raw_silent": n_silent,
        "solvable_silent": n_solvable_silent,
        "hier_solvable_silent": n_hier_solvable_silent,
        "unique_bitmap_states": len(branch_hits),
        "primitives_seen": sorted(primitives_seen),
        "shrunk_records": shrunk_records,
        "shrunk_programs": shrunk_programs,
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    configs = [(0, 4), (1, 4), (2, 5)]
    n_iterations = 24
    campaign_summaries: list[dict[str, Any]] = []
    all_shrunk_records: list[dict[str, Any]] = []
    all_shrunk_progs: list[tuple[PushforwardProgram, dict[str, Any]]] = []

    print("[stage] Automated 4D-5D Stan-like hierarchical AST fuzzing (3 seeds x 24 iters)")
    for seed, dim in configs:
        c = run_hier_seed_campaign(seed=seed, dim=dim, n_iterations=n_iterations)
        campaign_summaries.append({k: v for k, v in c.items() if k not in ("shrunk_programs", "shrunk_records")})
        all_shrunk_records.extend(c["shrunk_records"])
        all_shrunk_progs.extend(c["shrunk_programs"])
        print(
            f"  [seed={seed} d={dim}] q1={c['q1_certified']}/{n_iterations} "
            f"hyg={c['hygiene_pass']}/{n_iterations} raw_silent={c['raw_silent']} "
            f"solv_silent={c['solvable_silent']} hier_solv={c['hier_solvable_silent']} "
            f"bitmap={c['unique_bitmap_states']}"
        )
        for rec in c["shrunk_records"]:
            print(
                f"    ddmin: {rec['sig_before']} (n={rec['nodes_before']}, w={rec['warps_before']}, I={rec['intensity_before']:.2f}) "
                f"-> {rec['sig_after']} (n={rec['nodes_after']}, w={rec['warps_after']}, I={rec['intensity_after']:.2f})"
            )

    # Cross-library verification of autonomously shrunk hierarchical counterexamples under random isometry blinding
    print(f"\n[stage] Cross-library verification on {len(all_shrunk_progs)} autonomously shrunk hierarchical targets")
    iso_rng = np.random.default_rng(20263)
    solver_rng = np.random.default_rng(20264)
    verify_rows: list[dict[str, Any]] = []
    serialized_targets: list[dict[str, Any]] = []

    for idx, (prog, rec) in enumerate(all_shrunk_progs):
        hce_id = f"hce_{idx}"
        blind_prog = prog.with_random_isometry(iso_rng)
        serialized_targets.append(
            {
                "hce_id": hce_id,
                "shrink_record": rec,
                "unblinded": program_to_dict(prog),
                "blinded": program_to_dict(blind_prog),
            }
        )

        # 1. Internal BayesSort Gen-1 and calibrated Gen-3
        for sv_name, gen in (("bayessort_gen1", 1), ("bayessort_gen3", 3)):
            oracle = MeteredOracle(dim=blind_prog.dim, fn=blind_prog.log_prob_and_grad_batch)
            res = solve_bayessort(oracle, solver_rng, generation=gen)
            ev = evaluate_against_exact(blind_prog, res["draws"], res["log_w"], seed=idx * 10 + gen)
            out = classify_outcome(
                res["stage_used"],
                res["k_hat"],
                res["rhat"],
                ev["e_true"],
                ev["tvd"],
                divergences=res["divergences"],
                route=res["route"],
            )
            verify_rows.append(
                {
                    "hce_id": hce_id,
                    "seed": rec["seed"],
                    "dim": blind_prog.dim,
                    "sig_before": rec["sig_before"],
                    "sig_after": rec["sig_after"],
                    "primary_warp": rec["primary_warp_after"],
                    "nodes_before": rec["nodes_before"],
                    "nodes_after": rec["nodes_after"],
                    "warps_before": rec["warps_before"],
                    "warps_after": rec["warps_after"],
                    "intensity_before": rec["intensity_before"],
                    "intensity_after": rec["intensity_after"],
                    "solver": sv_name,
                    "stage_used": int(res["stage_used"]),
                    "evals": int(oracle.calls),
                    "e_true": round(float(ev["e_true"]), 4),
                    "tvd": round(float(ev["tvd"]), 4),
                    "k_hat": round(float(res["k_hat"]), 4) if np.isfinite(res["k_hat"]) else "",
                    "rhat": round(float(res["rhat"]), 4) if np.isfinite(res["rhat"]) else "",
                    "divergences": int(res["divergences"]),
                    "minority_occ": "",
                    "accuracy_pass": int(out["accuracy_pass"]),
                    "strict_pass": int(out["strict_pass"]),
                    "flagged_fail": int(out["flagged_fail"]),
                    "silent_fail": int(out["silent_fail"]),
                }
            )
            print(
                f"  {hce_id} [{sv_name:18s}] stg={res['stage_used']} evals={oracle.calls:6d} "
                f"e={ev['e_true']:.3f} tvd={ev['tvd']:.3f} k={res['k_hat']:.3f} silent={int(out['silent_fail'])} strict={int(out['strict_pass'])}"
            )

        # 2. Production BlackJAX Window-Adapted NUTS (diag)
        jax_lp = program_to_jax_log_prob(blind_prog)
        key = jax.random.PRNGKey(3000 + idx)
        k_init, k_run = jax.random.split(key)
        init_pos = jax.random.normal(k_init, (4, blind_prog.dim), dtype=jnp.float64)
        res_bj = run_blackjax_nuts_instrumented(
            jax_lp, init_pos, k_run, is_mass_matrix_diagonal=True, n_warmup=250, n_samples=350
        )
        rhat_bj = blackjax_folded_rhat(res_bj["chains"])
        ev_bj = evaluate_against_exact(
            blind_prog, res_bj["draws"], np.zeros(len(res_bj["draws"]), dtype=np.float64), seed=idx
        )
        out_bj = classify_outcome(
            3, float("nan"), rhat_bj, ev_bj["e_true"], ev_bj["tvd"], divergences=res_bj["divergences"], route="mcmc"
        )
        occ_bj = chain_minority_occupancy(blind_prog, res_bj["chains"])
        verify_rows.append(
            {
                "hce_id": hce_id,
                "seed": rec["seed"],
                "dim": blind_prog.dim,
                "sig_before": rec["sig_before"],
                "sig_after": rec["sig_after"],
                "primary_warp": rec["primary_warp_after"],
                "nodes_before": rec["nodes_before"],
                "nodes_after": rec["nodes_after"],
                "warps_before": rec["warps_before"],
                "warps_after": rec["warps_after"],
                "intensity_before": rec["intensity_before"],
                "intensity_after": rec["intensity_after"],
                "solver": "blackjax_nuts_diag",
                "stage_used": 3,
                "evals": int(res_bj["total_grad_evals"]),
                "e_true": round(float(ev_bj["e_true"]), 4),
                "tvd": round(float(ev_bj["tvd"]), 4),
                "k_hat": "",
                "rhat": round(float(rhat_bj), 4) if np.isfinite(rhat_bj) else "",
                "divergences": int(res_bj["divergences"]),
                "minority_occ": "" if occ_bj is None else json.dumps(occ_bj),
                "accuracy_pass": int(out_bj["accuracy_pass"]),
                "strict_pass": int(out_bj["strict_pass"]),
                "flagged_fail": int(out_bj["flagged_fail"]),
                "silent_fail": int(out_bj["silent_fail"]),
            }
        )
        print(
            f"  {hce_id} [{'blackjax_nuts_diag':18s}] evals={res_bj['total_grad_evals']:6d} "
            f"e={ev_bj['e_true']:.3f} tvd={ev_bj['tvd']:.3f} Rhat={rhat_bj:.3f} div={res_bj['divergences']} "
            f"occ={occ_bj} silent={int(out_bj['silent_fail'])} strict={int(out_bj['strict_pass'])}"
        )

    # Save CSV
    csv_path = RESULTS_DIR / "hier_fuzz.csv"
    if verify_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(verify_rows[0].keys()))
            writer.writeheader()
            writer.writerows(verify_rows)

    # Save JSON summary
    wall_sec = round(time.perf_counter() - t0, 2)
    total_evals = len(configs) * n_iterations
    summary = {
        "wall_sec": wall_sec,
        "n_seeds": len(configs),
        "n_iterations_per_seed": n_iterations,
        "total_campaign_evals": total_evals,
        "total_q1_certified": int(sum(c["q1_certified"] for c in campaign_summaries)),
        "total_hygiene_pass": int(sum(c["hygiene_pass"] for c in campaign_summaries)),
        "total_raw_silent": int(sum(c["raw_silent"] for c in campaign_summaries)),
        "total_solvable_silent": int(sum(c["solvable_silent"] for c in campaign_summaries)),
        "total_hier_solvable_silent": int(sum(c["hier_solvable_silent"] for c in campaign_summaries)),
        "mean_node_compression_ratio": round(
            float(np.mean([r["node_compression_ratio"] for r in all_shrunk_records])), 4
        )
        if all_shrunk_records
        else 1.0,
        "agg_warps_before": int(sum(r["warps_before"] for r in all_shrunk_records)),
        "agg_warps_after": int(sum(r["warps_after"] for r in all_shrunk_records)),
        "agg_intensity_before": round(float(sum(r["intensity_before"] for r in all_shrunk_records)), 4),
        "agg_intensity_after": round(float(sum(r["intensity_after"] for r in all_shrunk_records)), 4),
        "campaigns": campaign_summaries,
        "shrunk_records": all_shrunk_records,
        "verification_rows": verify_rows,
        "targets": serialized_targets,
    }
    (RESULTS_DIR / "hier_fuzz.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[done] Automated hierarchical fuzzing completed in {wall_sec:.2f}s -> {csv_path}")


if __name__ == "__main__":
    main()
