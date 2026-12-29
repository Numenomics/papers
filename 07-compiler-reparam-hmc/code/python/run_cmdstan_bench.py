"""Head-to-head CmdStan 2.40.0 C++ NUTS benchmark for Paper 7.

Compares compiled C++ CmdStan 2.40.0 NUTS (metric="diag_e", 4 parallel chains,
3 seeds, iter_warmup=400, iter_sampling=600, adapt_delta=0.8) against the
archived BlackJAX NUTS and Compiler-Reparam HMC results on 6 key targets:
  1. neals_funnel_20d (d=20)
  2. rosenbrock_10d (d=10)
  3. eight_schools_centered (d=10)
  4. eight_schools_noncentered (d=10)
  5. bodyfat_gamma (d=15)
  6. linespots_beta_glmm (d=47)

Run via:
  uv run --with cmdstanpy --with numpy --with scipy python papers/07-compiler-reparam-hmc/code/python/run_cmdstan_bench.py

Outputs:
  - results/cmdstan_sota_bench.json
  - results/cmdstan_sota_bench.csv
"""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import cmdstanpy
import numpy as np
import scipy
from scipy.stats import norm, rankdata

CMDSTAN_PATH = os.environ.get("CMDSTAN") or str(Path.home() / ".cmdstan" / "cmdstan-2.40.0")
if Path(CMDSTAN_PATH).exists():
    cmdstanpy.set_cmdstan_path(CMDSTAN_PATH)

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
WORKSPACE_ROOT = PAPER_DIR.parents[1]
DATA_DIR = THIS_DIR / "data"
STAN_DIR = PAPER_DIR / "code" / "stan"
RESULTS_DIR = PAPER_DIR / "results"
APIN_DATA_DIR = WORKSPACE_ROOT / "apin" / "data"


# ---------------------------------------------------------------------------
# Exact tie-aware Vehtari et al. (2021) diagnostics (identical to run_bench.py)
# ---------------------------------------------------------------------------


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Blom's rank-based inverse normal transformation with average-tie ranks."""
    shape = x.shape
    flat = x.reshape(-1)
    S = flat.size
    ranks = rankdata(flat, method="average")
    u = (ranks - 0.375) / (S + 0.25)
    return norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12)).reshape(shape)


def _split_chains(chains_1d: np.ndarray) -> np.ndarray:
    """Split (C, N) into (2C, N//2)."""
    C, N = chains_1d.shape
    half = N // 2
    return np.concatenate([chains_1d[:, :half], chains_1d[:, half : 2 * half]], axis=0)


def _split_rhat_1d(chains_1d: np.ndarray) -> float:
    if not np.all(np.isfinite(chains_1d)):
        return float("nan")
    sc = _split_chains(chains_1d)
    M, N = sc.shape
    if N < 2 or M < 2:
        return float("nan")
    chain_means = np.mean(sc, axis=1)
    chain_vars = np.var(sc, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(N * np.var(chain_means, ddof=1))
    if not (np.isfinite(W) and np.isfinite(B)) or W <= 1e-15:
        return float("nan")
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    return float(np.sqrt(max(var_plus / W, 1.0)))


def _split_ess_1d(chains_1d: np.ndarray) -> float:
    if not np.all(np.isfinite(chains_1d)):
        return float("nan")
    sc = _split_chains(chains_1d)
    M, N = sc.shape
    if N < 4 or M < 2:
        return float("nan")
    chain_means = np.mean(sc, axis=1)
    chain_vars = np.var(sc, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(N * np.var(chain_means, ddof=1))
    if not (np.isfinite(W) and np.isfinite(B)) or W <= 1e-15:
        return float("nan")
    var_plus = ((N - 1.0) / N) * W + (1.0 / N) * B
    if var_plus <= 1e-15:
        return float("nan")

    n_fft = 1 << int(np.ceil(np.log2(2 * N)))
    centered = sc - chain_means[:, None]
    f = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :N] / N
    mean_acov = np.mean(acov, axis=0)

    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    tau = -1.0
    prev_pair = np.inf
    for k in range(0, (N - 1) // 2):
        pair = float(rho[2 * k] + rho[2 * k + 1])
        if pair <= 0.0:
            break
        pair = min(pair, prev_pair)
        prev_pair = pair
        tau += 2.0 * pair

    S_total = float(M * N)
    tau = max(tau, 0.1)
    ess = S_total / tau
    return float(np.clip(ess, 1.0, 10.0 * S_total))


def compute_vehtari_diagnostics(chains: np.ndarray) -> dict[str, Any]:
    """Compute Vehtari et al. (2021) folded rank-normalized split-Rhat, bulk-ESS, tail-ESS."""
    C, N, D = chains.shape
    rhats = np.full(D, np.nan, dtype=np.float64)
    bulk_ess = np.full(D, np.nan, dtype=np.float64)
    tail_ess = np.full(D, np.nan, dtype=np.float64)
    invalid_coords = 0

    for j in range(D):
        x = chains[:, :, j]
        if not np.all(np.isfinite(x)) or float(np.ptp(x)) == 0.0:
            invalid_coords += 1
            continue

        z_bulk = _rank_normalize(x)
        med = float(np.median(x))
        z_fold = _rank_normalize(np.abs(x - med))

        rhat_bulk = _split_rhat_1d(z_bulk)
        rhat_fold = _split_rhat_1d(z_fold)
        if np.isfinite(rhat_bulk) and np.isfinite(rhat_fold):
            rhats[j] = max(rhat_bulk, rhat_fold)

        bulk_ess[j] = _split_ess_1d(z_bulk)

        q05 = float(np.quantile(x, 0.05))
        q95 = float(np.quantile(x, 0.95))
        i05 = (x <= q05).astype(np.float64)
        i95 = (x <= q95).astype(np.float64)
        ess_05 = _split_ess_1d(i05)
        ess_95 = _split_ess_1d(i95)
        if np.isfinite(ess_05) and np.isfinite(ess_95):
            tail_ess[j] = min(ess_05, ess_95)

        if not (np.isfinite(rhats[j]) and np.isfinite(bulk_ess[j]) and np.isfinite(tail_ess[j])):
            invalid_coords += 1

    return {
        "max_rhat": float(np.max(rhats)),
        "min_bulk_ess": float(np.min(bulk_ess)),
        "median_bulk_ess": float(np.median(bulk_ess)),
        "min_tail_ess": float(np.min(tail_ess)),
        "median_tail_ess": float(np.median(tail_ess)),
        "diag_invalid_coords": int(invalid_coords),
    }


# ---------------------------------------------------------------------------
# Exact Stan model definitions (matching models.py & sota_and_posteriordb.py)
# ---------------------------------------------------------------------------

STAN_MODELS: dict[str, str] = {
    "neals_funnel_20d": """
parameters {
  real v;
  vector[19] x;
}
model {
  v ~ normal(0, 3);
  x ~ normal(0, exp(v / 2));
}
""",
    "rosenbrock_10d": """
parameters {
  vector[10] theta;
}
model {
  for (k in 1:5) {
    real x_e = theta[2 * k - 1];
    real x_o = theta[2 * k];
    target += -50.0 * square(x_o - square(x_e)) - 0.5 * square(1.0 - x_e);
  }
}
""",
    "eight_schools_centered": """
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  vector[J] theta;
  real mu;
  real<lower=0> tau;
}
model {
  mu ~ normal(0, 5);
  tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
""",
    "eight_schools_noncentered": """
data {
  int<lower=0> J;
  vector[J] y;
  vector<lower=0>[J] sigma;
}
parameters {
  vector[J] theta_trans;
  real mu;
  real<lower=0> tau;
}
transformed parameters {
  vector[J] theta = mu + tau * theta_trans;
}
model {
  theta_trans ~ std_normal();
  mu ~ normal(0, 5);
  tau ~ cauchy(0, 5);
  y ~ normal(theta, sigma);
}
""",
    "bodyfat_gamma": """
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector<lower=0>[N] y;
}
parameters {
  real b0;
  vector[K] beta;
  real<lower=0> alpha;
}
model {
  b0 ~ normal(3.0, 1.0);
  beta ~ normal(0.0, 1.0);
  alpha ~ gamma(2.0, 0.1);
  vector[N] rate = alpha * exp(-(b0 + X * beta));
  y ~ gamma(alpha, rate);
}
""",
    "linespots_beta_glmm": """
data {
  int<lower=1> N;
  int<lower=1> J_proj;
  int<lower=1> J_lang;
  vector<lower=0, upper=1>[N] y;
  vector[N] alg;
  vector[N] loc_z;
  vector[N] fix_z;
  array[N] int<lower=1, upper=J_proj> proj_idx;
  array[N] int<lower=1, upper=J_lang> lang_idx;
}
parameters {
  real b0;
  real b_alg;
  real b_loc;
  real b_fix;
  vector[J_proj] u_proj;
  vector[J_lang] u_lang;
  real<lower=0> sp;
  real<lower=0> sl;
  real<lower=0> phi;
}
model {
  b0 ~ normal(-2.0, 1.0);
  b_alg ~ normal(0.0, 0.25);
  b_loc ~ normal(0.0, 0.25);
  b_fix ~ normal(0.0, 0.25);
  sp ~ weibull(2.0, 1.0);
  sl ~ weibull(2.0, 1.0);
  phi ~ gamma(6.25, 0.125);
  u_proj ~ normal(0.0, sp);
  u_lang ~ normal(0.0, sl);

  vector[N] eta = b0 + b_alg * alg + b_loc * loc_z + b_fix * fix_z
                  + u_proj[proj_idx] + u_lang[lang_idx];
  vector[N] mu = fmin(fmax(inv_logit(eta), 1e-7), 1.0 - 1e-7);
  y ~ beta(mu * phi, (1.0 - mu) * phi);
}
""",
}


def load_target_specs() -> list[dict[str, Any]]:
    """Build exact data dictionaries and parameter extraction metadata for all 6 targets."""
    # Eight Schools data
    es_data = json.loads((APIN_DATA_DIR / "eight_schools.json").read_text(encoding="utf-8"))

    # Bodyfat data (exact same filtering and standardization as models.py)
    pred_cols = [
        "age", "weight", "height", "neck", "chest", "abdomen",
        "hip", "thigh", "knee", "ankle", "biceps", "forearm", "wrist",
    ]
    bf_rows = []
    with (DATA_DIR / "bodyfat.txt").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter=";"):
            if float(r["siri"]) > 1.0:
                bf_rows.append(r)
    bf_y = np.array([float(r["siri"]) for r in bf_rows], dtype=np.float64)
    bf_X_raw = np.array([[float(r[c]) for c in pred_cols] for r in bf_rows], dtype=np.float64)
    bf_X_z = (bf_X_raw - bf_X_raw.mean(axis=0)) / (bf_X_raw.std(axis=0) + 1e-12)

    # Linespots data (exact same filtering and standardization as models.py)
    ls_rows = []
    with (DATA_DIR / "full_evaluation.csv").open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if float(r["FixCount"]) > 0.0:
                ls_rows.append(r)
    ls_y = np.clip(np.array([float(r["AUROC"]) for r in ls_rows], dtype=np.float64), 1e-5, 1.0 - 1e-5)
    ls_alg = np.array([1.0 if r["Algorithm"] == "Linespots" else 0.0 for r in ls_rows], dtype=np.float64)
    ls_loc_raw = np.array([float(r["LOC"]) for r in ls_rows], dtype=np.float64)
    ls_fix_raw = np.array([float(r["FixCount"]) for r in ls_rows], dtype=np.float64)
    ls_loc_z = (ls_loc_raw - ls_loc_raw.mean()) / (ls_loc_raw.std() + 1e-12)
    ls_fix_z = (ls_fix_raw - ls_fix_raw.mean()) / (ls_fix_raw.std() + 1e-12)
    projects = sorted({r["Project"] for r in ls_rows})
    languages = sorted({r["language"] for r in ls_rows})
    proj_map = {p: i + 1 for i, p in enumerate(projects)}
    lang_map = {l: i + 1 for i, l in enumerate(languages)}
    proj_idx = [proj_map[r["Project"]] for r in ls_rows]
    lang_idx = [lang_map[r["language"]] for r in ls_rows]

    return [
        {
            "name": "neals_funnel_20d",
            "category": "synthetic",
            "dim": 20,
            "data": None,
            "param_cols": ["v"] + [f"x[{i}]" for i in range(1, 20)],
            "log_cols": set(),
        },
        {
            "name": "rosenbrock_10d",
            "category": "synthetic",
            "dim": 10,
            "data": None,
            "param_cols": [f"theta[{i}]" for i in range(1, 11)],
            "log_cols": set(),
        },
        {
            "name": "eight_schools_centered",
            "category": "posteriordb",
            "dim": 10,
            "data": {"J": int(es_data["J"]), "y": es_data["y"], "sigma": es_data["sigma"]},
            "param_cols": [f"theta[{i}]" for i in range(1, 9)] + ["mu", "tau"],
            "log_cols": {"tau"},
        },
        {
            "name": "eight_schools_noncentered",
            "category": "posteriordb",
            "dim": 10,
            "data": {"J": int(es_data["J"]), "y": es_data["y"], "sigma": es_data["sigma"]},
            "param_cols": [f"theta_trans[{i}]" for i in range(1, 9)] + ["mu", "tau"],
            "log_cols": {"tau"},
        },
        {
            "name": "bodyfat_gamma",
            "category": "real_world",
            "dim": 15,
            "data": {
                "N": int(len(bf_rows)),
                "K": int(bf_X_z.shape[1]),
                "X": bf_X_z.tolist(),
                "y": bf_y.tolist(),
            },
            "param_cols": ["b0"] + [f"beta[{i}]" for i in range(1, 14)] + ["alpha"],
            "log_cols": {"alpha"},
        },
        {
            "name": "linespots_beta_glmm",
            "category": "real_world",
            "dim": 47,
            "data": {
                "N": int(len(ls_rows)),
                "J_proj": int(len(projects)),
                "J_lang": int(len(languages)),
                "y": ls_y.tolist(),
                "alg": ls_alg.tolist(),
                "loc_z": ls_loc_z.tolist(),
                "fix_z": ls_fix_z.tolist(),
                "proj_idx": proj_idx,
                "lang_idx": lang_idx,
            },
            "param_cols": (
                ["b0", "b_alg", "b_loc", "b_fix"]
                + [f"u_proj[{i}]" for i in range(1, len(projects) + 1)]
                + [f"u_lang[{i}]" for i in range(1, len(languages) + 1)]
                + ["sp", "sl", "phi"]
            ),
            "log_cols": {"sp", "sl", "phi"},
        },
    ]


def _safe_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def run_cmdstan_benchmarks(
    seeds: tuple[int, ...] = (0, 1, 2),
    n_chains: int = 4,
    n_warmup: int = 400,
    n_samples: int = 600,
    adapt_delta: float = 0.8,
) -> dict[str, Any]:
    STAN_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    specs = load_target_specs()
    records: list[dict[str, Any]] = []
    compile_times: dict[str, float] = {}
    sample_probes: dict[str, list[dict[str, Any]]] = {}

    with tempfile.TemporaryDirectory(prefix="cmdstan_paper7_") as tmpdir:
        tmp_path = Path(tmpdir)
        for spec in specs:
            name = spec["name"]
            stan_code = STAN_MODELS[name].strip() + "\n"
            # Save clean .stan source in code/stan/ for reproducibility
            (STAN_DIR / f"{name}.stan").write_text(stan_code, encoding="utf-8")
            # Compile inside temporary build directory so no C++ binaries pollute git
            build_stan = tmp_path / f"{name}.stan"
            build_stan.write_text(stan_code, encoding="utf-8")

            print(f"\n=== CmdStan 2.40.0 Target: {name} (d={spec['dim']}, {spec['category']}) ===", flush=True)
            t_c0 = time.perf_counter()
            model = cmdstanpy.CmdStanModel(stan_file=str(build_stan))
            compile_s = time.perf_counter() - t_c0
            compile_times[name] = float(compile_s)
            print(f"  [C++ compile] {compile_s:.2f}s", flush=True)

            target_records = []
            for seed in seeds:
                stan_seed = 100 * seed + 7
                out_dir = tmp_path / f"{name}_s{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)

                t0 = time.perf_counter()
                fit = model.sample(
                    data=spec["data"],
                    chains=n_chains,
                    parallel_chains=n_chains,
                    iter_warmup=n_warmup,
                    iter_sampling=n_samples,
                    adapt_delta=adapt_delta,
                    metric="diag_e",
                    seed=stan_seed,
                    save_warmup=True,
                    output_dir=str(out_dir),
                    show_progress=False,
                    show_console=False,
                )
                wall_s = time.perf_counter() - t0

                draws_all = fit.draws(inc_warmup=True)  # shape: (W + S, C, num_cols)
                col_names = list(fit.column_names)
                col_idx = {c: i for i, c in enumerate(col_names)}

                leap_idx = col_idx["n_leapfrog__"]
                div_idx = col_idx["divergent__"]
                lp_idx = col_idx["lp__"]

                # Exact warmup + sampling leapfrog gradient counts
                warmup_grads = int(np.sum(draws_all[:n_warmup, :, leap_idx])) + int(n_chains)
                sampling_grads = int(np.sum(draws_all[n_warmup:, :, leap_idx]))
                total_grads = int(warmup_grads + sampling_grads)
                divergences = int(np.sum(draws_all[n_warmup:, :, div_idx]))

                # Extract sampling draws in unconstrained target coordinates (C, S, D)
                param_indices = [col_idx[c] for c in spec["param_cols"]]
                chains = np.transpose(draws_all[n_warmup:, :, param_indices], (1, 0, 2)).astype(np.float64)
                for j, cname in enumerate(spec["param_cols"]):
                    if cname in spec["log_cols"]:
                        chains[:, :, j] = np.log(chains[:, :, j])

                # Save 2 probe points on seed 0 for exact log-density parity verification against JAX
                if seed == 0:
                    sample_probes[name] = [
                        {
                            "theta": chains[0, 10, :].tolist(),
                            "stan_lp": float(draws_all[n_warmup + 10, 0, lp_idx]),
                        },
                        {
                            "theta": chains[1, 50, :].tolist(),
                            "stan_lp": float(draws_all[n_warmup + 50, 1, lp_idx]),
                        },
                    ]

                diag = compute_vehtari_diagnostics(chains)
                min_bulk = diag["min_bulk_ess"]
                min_tail = diag["min_tail_ess"]
                bulk_per_1k = (
                    float(min_bulk / max(total_grads / 1000.0, 1e-9)) if np.isfinite(min_bulk) else float("nan")
                )
                tail_per_1k = (
                    float(min_tail / max(total_grads / 1000.0, 1e-9)) if np.isfinite(min_tail) else float("nan")
                )
                bulk_per_sec = (
                    float(min_bulk / max(wall_s, 1e-9)) if np.isfinite(min_bulk) else float("nan")
                )

                rec = {
                    "target": name,
                    "category": spec["category"],
                    "dim": int(spec["dim"]),
                    "method": "cmdstan_nuts_diag",
                    "seed": int(seed),
                    "n_warmup": int(n_warmup),
                    "compile_wall_s": _safe_float(compile_s),
                    "warmup_grad_evals": warmup_grads,
                    "sampling_grad_evals": sampling_grads,
                    "total_grad_evals": total_grads,
                    "divergences": divergences,
                    "diag_invalid_coords": int(diag["diag_invalid_coords"]),
                    "max_rhat": _safe_float(diag["max_rhat"]),
                    "min_bulk_ess": _safe_float(min_bulk),
                    "median_bulk_ess": _safe_float(diag["median_bulk_ess"]),
                    "min_tail_ess": _safe_float(min_tail),
                    "median_tail_ess": _safe_float(diag["median_tail_ess"]),
                    "bulk_ess_per_1k_grads": _safe_float(bulk_per_1k),
                    "tail_ess_per_1k_grads": _safe_float(tail_per_1k),
                    "bulk_ess_per_sec": _safe_float(bulk_per_sec),
                    "sampling_wall_s": _safe_float(wall_s),
                }
                records.append(rec)
                target_records.append(rec)

            bvals = [r["bulk_ess_per_1k_grads"] for r in target_records if r["bulk_ess_per_1k_grads"] is not None]
            tvals = [r["tail_ess_per_1k_grads"] for r in target_records if r["tail_ess_per_1k_grads"] is not None]
            evals = [r["bulk_ess_per_sec"] for r in target_records if r["bulk_ess_per_sec"] is not None]
            rvals = [r["max_rhat"] for r in target_records if r["max_rhat"] is not None]
            wvals = [r["sampling_wall_s"] for r in target_records if r["sampling_wall_s"] is not None]
            tot_div = sum(r["divergences"] for r in target_records)
            print(
                f"  cmdstan_nuts_diag | bulk/1k={np.mean(bvals):7.2f} | tail/1k={np.mean(tvals):6.2f} "
                f"| ESS/s={np.mean(evals):7.1f} | wall={np.mean(wvals):5.2f}s | max_rhat={np.max(rvals):5.3f} | divs={tot_div:4d}",
                flush=True,
            )

    payload = {
        "config": {
            "cmdstan_version": ".".join(str(x) for x in cmdstanpy.cmdstan_version()),
            "cmdstan_path": Path(CMDSTAN_PATH).name,
            "cmdstanpy_version": cmdstanpy.__version__,
            "metric": "diag_e",
            "adapt_delta": adapt_delta,
            "seeds": list(seeds),
            "n_chains": int(n_chains),
            "n_warmup": int(n_warmup),
            "n_samples": int(n_samples),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "cpu_count": int(os.cpu_count() or 1),
        },
        "compile_times_s": compile_times,
        "log_prob_probes": sample_probes,
        "records": records,
    }

    json_path = RESULTS_DIR / "cmdstan_sota_bench.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    csv_path = RESULTS_DIR / "cmdstan_sota_bench.csv"
    fieldnames = [
        "target", "category", "dim", "method", "seed", "n_warmup",
        "compile_wall_s", "warmup_grad_evals", "sampling_grad_evals",
        "total_grad_evals", "divergences", "diag_invalid_coords", "max_rhat",
        "min_bulk_ess", "median_bulk_ess", "min_tail_ess", "median_tail_ess",
        "bulk_ess_per_1k_grads", "tail_ess_per_1k_grads", "bulk_ess_per_sec",
        "sampling_wall_s",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in fieldnames})

    print(f"\nSaved: {json_path} and {csv_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_cmdstan_benchmarks()
