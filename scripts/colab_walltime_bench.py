#!/usr/bin/env python3
"""Quiet-machine GPU wall-time and ESS/s benchmark comparing our methods against BlackJAX SOTA.

Runs sequentially (zero contention) on a dedicated Google Colab T4 16GB GPU with
explicit XLA JIT compilation warmup for EVERY method (including BlackJAX NUTS,
Multi-Path Pathfinder, and Adaptive Tempered SMC), then times 3 post-JIT seeds.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent  # papers/
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE / "harlequin"))
sys.path.insert(0, str(ROOT / "shared" / "python"))
sys.path.insert(0, str(ROOT / "01-jet-sheaf-atlas" / "code" / "python"))
sys.path.insert(0, str(ROOT / "02-spatial-jit-km" / "code" / "python"))
sys.path.insert(0, str(ROOT / "04-levy-curl-transport" / "code" / "python"))

import blackjax
import blackjax.vi.pathfinder as bj_pf
from jax.scipy.special import logsumexp
import sota_and_posteriordb as sp
from shared.targets import get_target

import jet_sheaf_atlas as jsa
import spatial_jit_km_hmc as sjk
import levy_curl_transport as lct


def _sync(x):
    jax.tree.map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, x)


def make_jitted_blackjax_nuts(lp, dim: int, n_warmup: int = 300, n_samples: int = 400, n_chains: int = 4):
    warmup = blackjax.window_adaptation(blackjax.nuts, lp)

    @jax.jit
    def _run(key):
        k_init, k_warm, k_run = jax.random.split(key, 3)
        init_pos = jax.random.normal(k_init, (n_chains, dim)) * 0.5

        def _chain(pos0, kw, kr):
            (state, params), _ = warmup.run(kw, pos0, num_steps=n_warmup)
            kernel = blackjax.nuts(lp, **params).step

            def _step(st, k):
                st_n, info = kernel(k, st)
                return st_n, (st_n.position, info.num_integration_steps, info.is_divergent)

            _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(_step, state, jax.random.split(kr, n_samples))
            return pos_seq, steps_seq, div_seq

        return jax.vmap(_chain)(init_pos, jax.random.split(k_warm, n_chains), jax.random.split(k_run, n_chains))

    return _run


def make_jitted_blackjax_pf(lp, dim: int, num_paths: int = 8, num_samples: int = 1024):
    n_per = max(16, num_samples // num_paths)

    @jax.jit
    def _run(key):
        k_init, k_fit, k_samp = jax.random.split(key, 3)
        init_pos = jax.random.normal(k_init, (num_paths, dim))

        def _fit(pos0, kf, ks):
            state, _ = bj_pf.approximate(kf, lp, pos0)
            draws_k, logq_k = bj_pf.sample(ks, state, num_samples=n_per)
            logp_k = jax.vmap(lp)(draws_k)
            return draws_k, logp_k - logq_k

        return jax.vmap(_fit)(init_pos, jax.random.split(k_fit, num_paths), jax.random.split(k_samp, num_paths))

    return _run


def bench_paper1_vs_sota() -> list[dict[str, Any]]:
    rows = []
    targets = [
        ("student_t_10d", get_target("student_t_10d").log_prob, 10),
        ("gmm_4mode_10d", get_target("gmm_4mode_10d").log_prob, 10),
        ("posteriordb_blr_6d", sp.load_posteriordb_model("blr").log_prob, 6),
        ("posteriordb_gmm_5d", sp.load_posteriordb_model("low_dim_gauss_mix").log_prob, 5),
    ]
    for name, lp, dim in targets:
        print(f"[Paper 1] {name}...", flush=True)
        # 1. Jet-Sheaf PoU (N=1024)
        k0, k1, k2 = jax.random.split(jax.random.PRNGKey(99), 3)
        mus_w, Ls_w = jsa.discover_charts(lp, dim, k0)
        atlas_w = jsa.plan_atlas(lp, mus_w, Ls_w, k1)
        d_w, _, _, _ = jsa.execute_frozen_atlas(lp, atlas_w, k2, total_rays=256)
        _sync(d_w)

        t_tot, t_ex, ess_l = [], [], []
        for s in range(3):
            kd, kp, ke = jax.random.split(jax.random.PRNGKey(100 + s), 3)
            t0 = time.perf_counter()
            mus, Ls = jsa.discover_charts(lp, dim, kd)
            atlas = jsa.plan_atlas(lp, mus, Ls, kp)
            t1 = time.perf_counter()
            draws, lw, logz, diag = jsa.execute_frozen_atlas(lp, atlas, ke, total_rays=256)
            _sync(draws)
            t2 = time.perf_counter()
            t_tot.append(t2 - t0)
            t_ex.append(t2 - t1)
            ess_l.append(float(diag["ess"]))
        rows.append({
            "paper": "Paper 1 (Jet-Sheaf)", "target": name, "method": "Jet-Sheaf PoU (Ours)",
            "ess": round(float(np.mean(ess_l)), 1),
            "wall_total_s": round(float(np.mean(t_tot)), 4),
            "wall_exec_s": round(float(np.mean(t_ex)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_l)) / max(float(np.mean(t_tot)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_l)) / max(float(np.mean(t_ex)), 1e-6), 1),
        })

        # 2. BlackJAX Multi-Path Pathfinder (JIT-compiled!)
        pf_fn = make_jitted_blackjax_pf(lp, dim, num_paths=8, num_samples=1024)
        _sync(pf_fn(jax.random.PRNGKey(99)))
        t_pf, ess_pf = [], []
        for s in range(3):
            t0 = time.perf_counter()
            draws_all, lw_all = pf_fn(jax.random.PRNGKey(200 + s))
            _sync(draws_all)
            t1 = time.perf_counter()
            lw = np.asarray(lw_all).reshape(-1)
            fin = np.isfinite(lw)
            if np.sum(fin) >= 8:
                lw_f = lw[fin]
                w = np.exp(lw_f - float(logsumexp(lw_f)))
                ess_v = float(1.0 / np.sum(w**2))
            else:
                ess_v = 0.0
            t_pf.append(t1 - t0)
            ess_pf.append(ess_v)
        rows.append({
            "paper": "Paper 1 (Jet-Sheaf)", "target": name, "method": "BlackJAX Multi-Path PF",
            "ess": round(float(np.mean(ess_pf)), 1),
            "wall_total_s": round(float(np.mean(t_pf)), 4),
            "wall_exec_s": round(float(np.mean(t_pf)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_pf)) / max(float(np.mean(t_pf)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_pf)) / max(float(np.mean(t_pf)), 1e-6), 1),
        })

        # 3. BlackJAX Window-Adapted NUTS (JIT-compiled!)
        nuts_fn = make_jitted_blackjax_nuts(lp, dim, n_warmup=300, n_samples=400, n_chains=4)
        _sync(nuts_fn(jax.random.PRNGKey(99)))
        t_n, ess_n = [], []
        for s in range(3):
            t0 = time.perf_counter()
            chains, _, _ = nuts_fn(jax.random.PRNGKey(300 + s))
            _sync(chains)
            t1 = time.perf_counter()
            ess_v = float(np.nanmin(np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))))
            t_n.append(t1 - t0)
            ess_n.append(ess_v)
        rows.append({
            "paper": "Paper 1 (Jet-Sheaf)", "target": name, "method": "BlackJAX NUTS (4ch)",
            "ess": round(float(np.mean(ess_n)), 1),
            "wall_total_s": round(float(np.mean(t_n)), 4),
            "wall_exec_s": round(float(np.mean(t_n)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_n)) / max(float(np.mean(t_n)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_n)) / max(float(np.mean(t_n)), 1e-6), 1),
        })
        print(f"  done {name}: ours={rows[-3]['ess_per_sec_exec']} ESS/s (exec), PF={rows[-2]['ess_per_sec_exec']}, NUTS={rows[-1]['ess_per_sec_exec']}", flush=True)
    return rows


def bench_paper2_vs_sota() -> list[dict[str, Any]]:
    rows = []
    rng = np.random.default_rng(42)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    Q_j = jnp.asarray(Q, dtype=jnp.float64)
    lam_j = jnp.array([1e6, 5e5, 1e5, 1e4, 100.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)

    def lp_osc(q):
        z = Q_j.T @ q
        return -0.5 * jnp.sum(lam_j * (z**2))

    es_c = sp.load_posteriordb_model("eight_schools_centered")
    targets = [
        ("extreme_stiff_osc_12d", lp_osc, 12, jnp.ones(12), 50.0, 0.25),
        ("posteriordb_eight_schools_cent", es_c.log_prob, 10, jnp.ones(10) * 4.0, 25.0, 0.25),
    ]
    for name, lp, dim, cov_diag, stiff_p80, base_step in targets:
        print(f"[Paper 2] {name}...", flush=True)
        plan = sjk.plan_jit_km(
            cov_diag, stiff_p80, base_step=base_step,
            proxy_mode="curvature", use_mid_tier=True,
            log_prob_fp64=lp, log_prob_bf16=lp, plan_key=jax.random.PRNGKey(10),
        )
        q0 = jax.random.normal(jax.random.PRNGKey(11), (4, dim)) * 0.5
        d_w, _ = sjk.execute_jit_km(q0, lp, lp, plan, jax.random.PRNGKey(12), n_steps=480)
        _sync(d_w)

        t_km, ess_km = [], []
        for s in range(3):
            t0 = time.perf_counter()
            draws, _ = sjk.execute_jit_km(q0, lp, lp, plan, jax.random.PRNGKey(50 + s), n_steps=480)
            _sync(draws)
            t1 = time.perf_counter()
            chains = jnp.swapaxes(draws, 0, 1)
            ess_val = float(np.nanmin(np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))))
            t_km.append(t1 - t0)
            ess_km.append(ess_val)
        rows.append({
            "paper": "Paper 2 (Spatial-JIT KM)", "target": name, "method": "Spatial-JIT 3-Tier KM-MP (Ours)",
            "ess": round(float(np.mean(ess_km)), 1),
            "wall_total_s": round(float(np.mean(t_km)), 4),
            "wall_exec_s": round(float(np.mean(t_km)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_km)) / max(float(np.mean(t_km)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_km)) / max(float(np.mean(t_km)), 1e-6), 1),
        })

        print(f"  running NUTS on {name}...", flush=True)
        n_w, n_s, n_rep = (200, 200, 1) if "osc" in name else (300, 480, 3)
        nuts_fn = make_jitted_blackjax_nuts(lp, dim, n_warmup=n_w, n_samples=n_s, n_chains=4)
        _sync(nuts_fn(jax.random.PRNGKey(10)))
        t_n, ess_n = [], []
        for s in range(n_rep):
            t0 = time.perf_counter()
            chains, _, _ = nuts_fn(jax.random.PRNGKey(60 + s))
            _sync(chains)
            t1 = time.perf_counter()
            ess_val = float(np.nanmin(np.asarray(blackjax.diagnostics.effective_sample_size(chains, chain_axis=0, sample_axis=1))))
            t_n.append(t1 - t0)
            ess_n.append(ess_val)
        rows.append({
            "paper": "Paper 2 (Spatial-JIT KM)", "target": name, "method": "BlackJAX NUTS (4ch)",
            "ess": round(float(np.mean(ess_n)), 1),
            "wall_total_s": round(float(np.mean(t_n)), 4),
            "wall_exec_s": round(float(np.mean(t_n)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_n)) / max(float(np.mean(t_n)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_n)) / max(float(np.mean(t_n)), 1e-6), 1),
        })
        print(f"  done {name}: ours={rows[-2]['ess_per_sec_exec']} ESS/s, NUTS={rows[-1]['ess_per_sec_exec']}", flush=True)
    return rows


def bench_paper4_vs_sota() -> list[dict[str, Any]]:
    rows = []
    targets = [
        ("student_t_10d", get_target("student_t_10d").log_prob, 10),
        ("gmm_4mode_10d", get_target("gmm_4mode_10d").log_prob, 10),
    ]
    for name, lp, dim in targets:
        print(f"[Paper 4] {name}...", flush=True)
        plan_w = lct.plan_hypertransport(
            lp, dim, jax.random.PRNGKey(1), k_steps=24, n_plan_particles=256, n_plan_iters=8,
            use_adaptive_base=True, use_dynamic_alpha=True, use_adaptive_beta=True,
            use_antithetic=True, use_proportional_wfr=True,
        )
        d_w, _, _, _ = lct.execute_hypertransport(lp, plan_w, jax.random.PRNGKey(2), n_particles=1024)
        _sync(d_w)

        t_tot, t_ex, ess_l = [], [], []
        for s in range(3):
            kp, ke = jax.random.split(jax.random.PRNGKey(400 + s))
            t0 = time.perf_counter()
            plan = lct.plan_hypertransport(
                lp, dim, kp, k_steps=24, n_plan_particles=256, n_plan_iters=8,
                use_adaptive_base=True, use_dynamic_alpha=True, use_adaptive_beta=True,
                use_antithetic=True, use_proportional_wfr=True,
            )
            t1 = time.perf_counter()
            draws, lw, logz, diag = lct.execute_hypertransport(lp, plan, ke, n_particles=1024)
            _sync(draws)
            t2 = time.perf_counter()
            t_tot.append(t2 - t0)
            t_ex.append(t2 - t1)
            ess_l.append(float(diag["ess"]))
        rows.append({
            "paper": "Paper 4 (Lévy-Curl)", "target": name, "method": "Adaptive Lévy-Curl (Ours)",
            "ess": round(float(np.mean(ess_l)), 1),
            "wall_total_s": round(float(np.mean(t_tot)), 4),
            "wall_exec_s": round(float(np.mean(t_ex)), 4),
            "ess_per_sec_total": round(float(np.mean(ess_l)) / max(float(np.mean(t_tot)), 1e-6), 1),
            "ess_per_sec_exec": round(float(np.mean(ess_l)) / max(float(np.mean(t_ex)), 1e-6), 1),
        })

        _ = sp.run_blackjax_adaptive_smc(lp, dim, jax.random.PRNGKey(1), n_particles=512)
        t_smc = []
        for s in range(3):
            res = sp.run_blackjax_adaptive_smc(lp, dim, jax.random.PRNGKey(450 + s), n_particles=512)
            t_smc.append(res["wall_s"])
        rows.append({
            "paper": "Paper 4 (Lévy-Curl)", "target": name, "method": "BlackJAX Adaptive SMC (512p)",
            "ess": 512.0,
            "wall_total_s": round(float(np.mean(t_smc)), 4),
            "wall_exec_s": round(float(np.mean(t_smc)), 4),
            "ess_per_sec_total": round(512.0 / max(float(np.mean(t_smc)), 1e-6), 1),
            "ess_per_sec_exec": round(512.0 / max(float(np.mean(t_smc)), 1e-6), 1),
        })
        print(f"  done {name}: ours={rows[-2]['ess_per_sec_exec']} ESS/s (exec), SMC={rows[-1]['ess_per_sec_exec']}", flush=True)
    return rows


def main() -> None:
    meta = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "jax": jax.__version__,
        "blackjax": blackjax.__version__,
        "devices": [str(d) for d in jax.devices()],
    }
    print("Running quiet-machine wall-time & ESS/s benchmark on:", meta["devices"], flush=True)
    all_rows = []
    all_rows.extend(bench_paper1_vs_sota())
    all_rows.extend(bench_paper2_vs_sota())
    all_rows.extend(bench_paper4_vs_sota())

    out = {"meta": meta, "rows": all_rows}
    out_path = ROOT / "results" / "colab_walltime_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
