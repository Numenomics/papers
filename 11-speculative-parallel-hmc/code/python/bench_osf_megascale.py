#!/usr/bin/env python3
"""Colab T4 GPU Mega-Scale Real-World Benchmark for Paper 11:
Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo.

Dataset: Maximilian Scholz & Paul-Christian Buerkner OSF node `xgkzv`,
`double_bounded_simulation/full_sim_result.RDS` (N = 1,152,000 rows, 68 cols).
All raw data downloads and GPU benchmarks run strictly on Google Colab T4.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# Allow importing Paper 11's canonical GPU kernels whether run in repo or /content on Colab
_cands = ["/content"]
if "__file__" in globals():
    _cands.append(str(Path(__file__).resolve().parent))
for cand in _cands:
    if cand not in sys.path:
        sys.path.insert(0, cand)

import bench_colab_gpu as p11

OSF_NODE = "xgkzv"
OSF_FILE = "double_bounded_simulation/full_sim_result.RDS"
OSF_URL = "https://osf.io/download/a4tf5/"
DATA_DIR = Path("/tmp/osf_data")


def prepare_osf_dataset() -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Download OSF RDS to /tmp on Colab and extract full N=1,152,000 design matrix."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rds_path = DATA_DIR / "double_bounded_full_sim_result.RDS"
    if not rds_path.exists() or rds_path.stat().st_size < 200_000_000:
        print(f"[data] Downloading OSF {OSF_NODE}/{OSF_FILE} to {rds_path}...", flush=True)
        t0 = time.perf_counter()
        subprocess.check_call(["curl", "-L", "-s", "-o", str(rds_path), OSF_URL])
        print(f"[data] Downloaded {rds_path.stat().st_size:,} bytes in {time.perf_counter() - t0:.1f}s", flush=True)

    x_bin = DATA_DIR / "X_helmert_f32.bin"
    y_bin = DATA_DIR / "y_helmert_f32.bin"
    shape_txt = DATA_DIR / "shape_helmert.txt"
    cols_txt = DATA_DIR / "colnames_helmert.txt"

    if not (x_bin.exists() and y_bin.exists() and shape_txt.exists() and cols_txt.exists()):
        r_prep = r"""
options(contrasts = c("contr.helmert", "contr.poly"))
df <- readRDS('/tmp/osf_data/double_bounded_full_sim_result.RDS')
N <- nrow(df)

# Response: 95% credible-interval coverage of true causal effect x_y_coef
y <- as.numeric(df$pq_0.025 <= df$x_y_coef & df$x_y_coef <= df$pq_0.975)

# Relative delta_elpd_loo within (dataset_seed, formula), clipped to [-100, 0]
grp <- interaction(df$dataset_seed, df$formula, drop=TRUE)
max_elpd <- ave(df$elpd_loo, grp, FUN=max)
rel_elpd <- pmax(df$elpd_loo - max_elpd, -100.0)
rel_elpd[!is.finite(rel_elpd)] <- -100.0

# Continuous and binary predictors
log_pk <- log1p(pmax(df$pareto_k, 0))
log_div <- log1p(pmax(df$divergents, 0))
x_nonzero <- as.numeric(df$x_y_coef > 0)
fam_match <- as.numeric(df$fit_family == df$data_family)
lnk_match <- as.numeric(df$fit_link == df$data_link)

f_formula <- relevel(factor(df$formula), ref='y ~ x + z1 + z2')
f_fit <- relevel(factor(paste(df$fit_family, df$fit_link, sep=':')), ref='beta:logit')
f_data <- relevel(factor(paste(df$data_family, df$data_link, sep=':')), ref='beta:logit')
f_shape <- relevel(factor(df$shape), ref='symmetric')

dat <- data.frame(
  f_formula = f_formula,
  f_fit = f_fit,
  f_data = f_data,
  f_shape = f_shape,
  x_nonzero = x_nonzero,
  fam_match = fam_match,
  lnk_match = lnk_match,
  rel_elpd = as.numeric(scale(rel_elpd)),
  log_pk = as.numeric(scale(log_pk)),
  log_div = as.numeric(scale(log_div))
)

X_raw <- model.matrix(
  ~ f_formula + f_fit + f_data + f_shape + x_nonzero + fam_match + lnk_match +
    rel_elpd + log_pk + log_div +
    f_formula:f_shape + f_formula:x_nonzero + f_formula:rel_elpd +
    f_shape:x_nonzero + f_shape:rel_elpd + x_nonzero:rel_elpd,
  data = dat
)

# Standardize all non-intercept columns to zero mean and unit SD
X_std <- X_raw
for (j in 2:ncol(X_std)) {
  mu <- mean(X_std[, j])
  sdv <- sd(X_std[, j])
  X_std[, j] <- (X_std[, j] - mu) / sdv
}

conX <- file('/tmp/osf_data/X_helmert_f32.bin', 'wb')
writeBin(as.numeric(t(X_std)), conX, size=4)
close(conX)
conY <- file('/tmp/osf_data/y_helmert_f32.bin', 'wb')
writeBin(as.numeric(y), conY, size=4)
close(conY)
writeLines(as.character(c(nrow(X_std), ncol(X_std))), '/tmp/osf_data/shape_helmert.txt')
writeLines(colnames(X_std), '/tmp/osf_data/colnames_helmert.txt')
"""
        r_path = DATA_DIR / "prep.R"
        r_path.write_text(r_prep)
        print("[data] Running Rscript feature extraction on full 1,152,000 rows...", flush=True)
        t0 = time.perf_counter()
        subprocess.check_call(["Rscript", str(r_path)])
        print(f"[data] Rscript extraction finished in {time.perf_counter() - t0:.2f}s", flush=True)

    N, d = [int(x.strip()) for x in shape_txt.read_text().splitlines()]
    colnames = [x.strip() for x in cols_txt.read_text().splitlines() if x.strip()]
    X_np = np.fromfile(x_bin, dtype=np.float32).reshape(N, d)
    y_np = np.fromfile(y_bin, dtype=np.float32)

    XtX = (X_np.astype(np.float64).T @ X_np.astype(np.float64)) / float(N)
    eigs = np.linalg.eigvalsh(XtX)
    cond_x = float(np.sqrt(eigs[-1] / max(eigs[0], 1e-12)))
    meta = {
        "osf_node": OSF_NODE,
        "osf_file": OSF_FILE,
        "osf_url": f"https://osf.io/{OSF_NODE}/",
        "n_data": N,
        "dim": d,
        "response": "95% CI coverage of true causal effect x_y_coef (pq_0.025 <= x_y_coef <= pq_0.975)",
        "pos_rate": round(float(np.mean(y_np)), 5),
        "cond_X": round(cond_x, 3),
        "min_eig_XtX_over_N": round(float(eigs[0]), 5),
        "prior": "N(0, I_d)",
        "precision": "float32 GPU kernels, float64 diagnostics",
        "colnames": colnames,
    }
    print(
        f"[data] OSF {OSF_NODE}: N={N:,}, d={d}, pos_rate={meta['pos_rate']:.4f}, cond(X)={cond_x:.2f}",
        flush=True,
    )
    return X_np, y_np, colnames, meta


def build_osf_target(X_np: np.ndarray, y_np: np.ndarray) -> dict[str, Any]:
    n_data, dim = X_np.shape
    X = jnp.asarray(X_np)
    y = jnp.asarray(y_np)
    inv_var = jnp.asarray(1.0, dtype=jnp.float32)

    def log_prob(w: jnp.ndarray) -> jnp.ndarray:
        logits = X @ w
        ll = jnp.sum(y * logits - jax.nn.softplus(logits))
        prior = -0.5 * inv_var * jnp.sum(w * w)
        return ll + prior

    def log_prob_batch(W: jnp.ndarray) -> jnp.ndarray:
        W_pad, B = p11._pad_batch_matrix(W, align=8)
        logits = X @ W_pad.T
        ll = jnp.sum(y[:, None] * logits - jax.nn.softplus(logits), axis=0)[:B]
        prior = -0.5 * inv_var * jnp.sum(W * W, axis=1)
        return ll + prior

    @jax.jit
    def fit_laplace():
        eye = jnp.eye(dim, dtype=jnp.float32)

        def newton_step(w, _):
            logits = X @ w
            p = jax.nn.sigmoid(logits)
            grad = X.T @ (y - p) - inv_var * w
            wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
            H = (X.T * wt[None, :]) @ X + inv_var * eye
            w_next = (w + jnp.linalg.solve(H + jnp.asarray(1e-3, dtype=jnp.float32) * eye, grad)).astype(jnp.float32)
            return w_next, None

        w_fin, _ = jax.lax.scan(newton_step, jnp.zeros(dim, dtype=jnp.float32), None, length=10)
        logits = X @ w_fin
        p = jax.nn.sigmoid(logits)
        wt = p * (jnp.asarray(1.0, dtype=jnp.float32) - p)
        H_fin = (X.T * wt[None, :]) @ X + inv_var * eye
        lp_m, g_m = jax.value_and_grad(log_prob)(w_fin)
        eigvals, eigvecs = jnp.linalg.eigh(H_fin)
        eigvals = jnp.maximum(eigvals, 1.0)
        H_spd = (eigvecs * eigvals[None, :]) @ eigvecs.T
        return w_fin, lp_m, g_m, H_spd

    (w_map, lp_map, g_map, H_map), p1_cold, p1_warm = p11._time_phase1(fit_laplace)
    inv_mass_diag = 1.0 / jnp.maximum(jnp.diag(H_map), 1.0)
    surr_lp, surr_grad = p11._make_laplace_surrogate(w_map, lp_map, g_map, H_map)

    H_np = np.asarray(H_map, dtype=np.float64)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(np.diag(H_np), 1.0))
    H_corr = (H_np * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    eigs_corr = np.linalg.eigvalsh(H_corr)
    cond_precond = float(eigs_corr[-1] / max(eigs_corr[0], 1e-12))
    print(
        f"[phase1] Laplace: cold={p1_cold:.1f} ms, warm={p1_warm:.1f} ms, "
        f"||g_map||={float(jnp.linalg.norm(g_map)):.3e}, cond(D^-1/2 H D^-1/2)={cond_precond:.2f}",
        flush=True,
    )

    return {
        "name": "osf_xgkzv_1152k",
        "label": f"OSF Meta-Regression (1.15M, d={dim})",
        "n_data": n_data,
        "dim": dim,
        "log_prob": log_prob,
        "log_prob_batch": log_prob_batch,
        "val_and_grad": jax.value_and_grad(log_prob),
        "w_map": w_map,
        "lp_map": lp_map,
        "g_map": g_map,
        "H_map": H_map,
        "inv_mass_diag": inv_mass_diag,
        "surr_lp": surr_lp,
        "surr_grad": surr_grad,
        "phase1_cold_ms": p1_cold,
        "phase1_warm_ms": p1_warm,
        "cond_precond_H": round(cond_precond, 3),
        "eps": 0.14,
        "L_hmc": 16,
        "L_draft": 16,
        "disp_scale": 1.2,
        "is_main_target": True,
    }


def main() -> None:
    p11._ensure_dependencies()
    print(f"[env] JAX {jax.__version__} | devices={jax.devices()}", flush=True)
    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    ).decode().strip()
    print(f"[env] GPU: {gpu_name}", flush=True)

    X_np, y_np, colnames, data_meta = prepare_osf_dataset()
    tgt = build_osf_target(X_np, y_np)

    # Roofline across batch sizes B = 1, 7, 8, 15, 31 (log_prob_batch only + B=1 val_and_grad, avoiding OOM on vmap(vg) at large B)
    print("[roofline] Measuring batched log_prob latency on N=1,152,000...", flush=True)
    roofline: dict[str, Any] = {}
    lp_b1_fn = jax.jit(tgt["log_prob"])
    lp_bm_fn = jax.jit(tgt["log_prob_batch"])
    vg_b1_fn = jax.jit(tgt["val_and_grad"])
    _ = vg_b1_fn(tgt["w_map"])[1].block_until_ready()
    t0 = time.perf_counter()
    for _ in range(30):
        _, g_out = vg_b1_fn(tgt["w_map"])
    g_out.block_until_ready()
    vg_b1_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"  B= 1: val_and_grad={vg_b1_ms:.3f} ms", flush=True)

    for B in (1, 7, 8, 15, 31):
        W = tgt["w_map"][None, :] + 0.001 * jax.random.normal(jax.random.PRNGKey(B), (B, tgt["dim"]), dtype=jnp.float32)
        fn = lp_b1_fn if B == 1 else lp_bm_fn
        w_in = W[0] if B == 1 else W
        _ = fn(w_in).block_until_ready()
        t0 = time.perf_counter()
        for _ in range(30):
            o = fn(w_in)
        o.block_until_ready()
        lp_ms = (time.perf_counter() - t0) * 1000.0 / 30.0
        roofline[str(B)] = {
            "B": B,
            "lp_ms": round(lp_ms, 5),
            "lp_us_per_eval": round(lp_ms * 1000.0 / B, 3),
        }
    base_lp = roofline["1"]["lp_ms"]
    roofline["vg_b1_ms"] = round(vg_b1_ms, 5)
    for B in (1, 7, 8, 15, 31):
        row = roofline[str(B)]
        row["lp_efficiency"] = round((B * base_lp) / max(row["lp_ms"], 1e-9), 2)
        print(
            f"  B={row['B']:2d}: lp={row['lp_ms']:.3f} ms (eff={row['lp_efficiency']:.2f}x, {row['lp_us_per_eval']:.1f} us/eval)",
            flush=True,
        )

    n_chains = 4
    n_warmup = 350
    n_samples = 1400
    K_linear = 8
    D_tree = 5

    inits = p11._make_dispersed_inits(
        tgt["w_map"], tgt["inv_mass_diag"], n_chains=n_chains, seed=411, scale=tgt["disp_scale"]
    )

    print(f"\n[bench] Running Surrogate family (n_chains={n_chains}, warmup={n_warmup}, samples={n_samples})...", flush=True)
    surr_raws = p11.run_surrogate_family_multichain(
        tgt,
        inits,
        tgt["surr_lp"],
        tgt["surr_grad"],
        n_warmup=n_warmup,
        n_samples=n_samples,
        K_linear=K_linear,
        D_tree=D_tree,
        seed_base=311,
        run_da=False,
    )
    for mk, mv in surr_raws.items():
        print(
            f"  {mk:18s}: 1-ch={np.mean(mv['times_s']):.3f}s +/- {np.std(mv['times_s'], ddof=1):.3f}s | "
            f"acc={mv['accept_rate']:.4f} | spb={mv['steps_per_batch']:.2f}",
            flush=True,
        )

    print("\n[bench] Running BlackJAX Tuned Exact HMC...", flush=True)
    hmc_raw = p11.run_blackjax_hmc_multichain(
        tgt, inits, n_warmup=n_warmup, n_samples=n_samples, seed_base=211
    )
    print(
        f"  {'blackjax_hmc':18s}: 1-ch={np.mean(hmc_raw['times_s']):.3f}s +/- {np.std(hmc_raw['times_s'], ddof=1):.3f}s | "
        f"acc={hmc_raw['accept_rate']:.4f} | eps={hmc_raw['tuned_step_size']:.4f} | divs={hmc_raw['n_divergences_total']}",
        flush=True,
    )

    print("\n[bench] Running BlackJAX NUTS (reference + timed baseline)...", flush=True)
    nuts_raw = p11.run_blackjax_nuts_multichain(
        tgt, inits, n_warmup=n_warmup, n_samples=n_samples, seed_base=111, max_num_doublings=7
    )
    print(
        f"  {'blackjax_nuts':18s}: 1-ch={np.mean(nuts_raw['times_s']):.3f}s +/- {np.std(nuts_raw['times_s'], ddof=1):.3f}s | "
        f"acc={nuts_raw['accept_rate']:.4f} | eps={nuts_raw['tuned_step_size']:.4f} | divs={nuts_raw['n_divergences_total']} | "
        f"mean_L={nuts_raw['mean_leapfrog_steps']:.1f}",
        flush=True,
    )

    ref_stats = p11.compute_multichain_diagnostics(nuts_raw["chains"])
    hmc_wall = float(np.mean(hmc_raw["times_s"]))
    surr_wall = float(np.mean(surr_raws["serial_surr_hmc"]["times_s"]))
    nuts_wall = float(np.mean(nuts_raw["times_s"]))

    all_raws = {
        f"spec_tree_D{D_tree}": surr_raws[f"spec_tree_D{D_tree}"],
        f"spec_linear_K{K_linear}": surr_raws[f"spec_linear_K{K_linear}"],
        "serial_surr_hmc": surr_raws["serial_surr_hmc"],
        "blackjax_hmc": hmc_raw,
        "blackjax_nuts": nuts_raw,
    }

    method_labels = {
        f"spec_tree_D{D_tree}": f"Binary-Tree Spec. HMC (D={D_tree})",
        f"spec_linear_K{K_linear}": f"Linear-Lookahead Spec. HMC (K={K_linear})",
        "serial_surr_hmc": "Serial Surrogate HMC",
        "blackjax_hmc": "BlackJAX Tuned HMC",
        "blackjax_nuts": "BlackJAX NUTS",
    }

    methods_summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for mk, raw in all_raws.items():
        p1_w = tgt["phase1_warm_ms"] if mk != "blackjax_hmc" and mk != "blackjax_nuts" else 0.0
        p1_c = tgt["phase1_cold_ms"] if mk != "blackjax_hmc" and mk != "blackjax_nuts" else 0.0
        # Use NUTS as reference for posterior moment agreement of non-NUTS methods
        ref_for_m = ref_stats if mk != "blackjax_nuts" else None
        sm = p11.summarize_method(raw, ref_for_m, hmc_wall, surr_wall, nuts_wall, p1_w, p1_c)
        sm["method_label"] = method_labels[mk]
        if mk == f"spec_linear_K{K_linear}":
            sm["q_match_post"] = round(float(raw.get("q_match_post", 0.0)), 4)
            sm["post_steps_per_batch_mean"] = round(float(raw.get("post_steps_per_batch_mean", 0.0)), 3)
        methods_summary[mk] = sm
        csv_rows.append(
            {
                "method_key": mk,
                "method_label": method_labels[mk],
                "n_data": tgt["n_data"],
                "dim": tgt["dim"],
                "phase1_warm_ms": round(p1_w, 2),
                "wall_time_s_mean": sm["wall_time_s_mean"],
                "wall_time_s_sd": sm["wall_time_s_sd"],
                "total_4chain_warm_s": sm["total_4chain_warm_s"],
                "wall_speedup_vs_surr": sm["wall_speedup_vs_surr"],
                "wall_speedup_vs_hmc": sm["wall_speedup_vs_hmc"],
                "wall_speedup_vs_nuts": sm["wall_speedup_vs_nuts"],
                "accept_rate": sm["accept_rate"],
                "steps_per_batch": sm["steps_per_batch"],
                "bulk_ess_min": sm["bulk_ess_min"],
                "bulk_ess_min_per_s": sm["bulk_ess_min_per_s"],
                "bulk_ess_med_per_s": sm["bulk_ess_med_per_s"],
                "rhat_max": sm["rhat_max"],
                "n_divergences_total": sm["n_divergences_total"] if sm["n_divergences_total"] is not None else "--",
                "ztest_max_abs_z": sm["ztest_max_abs_z"] if sm["ztest_max_abs_z"] is not None else "--",
                "median_rel_std_err": sm["median_rel_std_err"] if sm["median_rel_std_err"] is not None else "--",
                "gpu_flag_flips_total": sm["gpu_flag_flips_total"],
            }
        )

    out_payload = {
        "hardware": gpu_name,
        "jax_version": jax.__version__,
        "protocol": {
            "n_chains": n_chains,
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "eps_surr": tgt["eps"],
            "L_hmc": tgt["L_hmc"],
            "L_draft": tgt["L_draft"],
            "K_linear": K_linear,
            "D_tree": D_tree,
        },
        "dataset": data_meta,
        "phase1": {
            "cold_ms": round(tgt["phase1_cold_ms"], 2),
            "warm_ms": round(tgt["phase1_warm_ms"], 2),
            "cond_precond_H": tgt["cond_precond_H"],
            "grad_norm_map": float(jnp.linalg.norm(tgt["g_map"])),
        },
        "roofline": roofline,
        "methods": methods_summary,
    }

    out_json = Path("/tmp/osf_megascale_bench.json")
    out_csv = Path("/tmp/osf_megascale_bench.csv")
    out_json.write_text(json.dumps(out_payload, indent=2))
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print("\n=== SUMMARY TABLE ===", flush=True)
    for r in csv_rows:
        print(
            f"{r['method_label']:34s} | 1-ch={r['wall_time_s_mean']:7.3f}s | 4-ch={r['total_4chain_warm_s']:7.2f}s | "
            f"vsSurr={r['wall_speedup_vs_surr']:5.2f}x | vsHMC={r['wall_speedup_vs_hmc']:6.2f}x | "
            f"vsNUTS={r['wall_speedup_vs_nuts']:6.2f}x | BulkESS/s={r['bulk_ess_min_per_s']:7.1f} | "
            f"Rhat={r['rhat_max']:.4f} | max|z|={r['ztest_max_abs_z']} | div={r['n_divergences_total']}",
            flush=True,
        )

    print("<<<JSON_START>>>")
    print(json.dumps(out_payload))
    print("<<<JSON_END>>>", flush=True)


if __name__ == "__main__":
    main()
