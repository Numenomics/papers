"""Total-cost-accounted 3-seed benchmark harness for Paper 7.

Compares four samplers across 11 targets (6 synthetic pathologies including
100D 2-parent hierarchical funnel, 3 posteriordb models, and 2 real-world case
studies: Linespots d=47 Beta GLMM & Bodyfat d=15 Gamma-log GLM):
  1. nuts_diag             : Standard BlackJAX window-adapted NUTS (diagonal mass)
  2. nuts_dense            : Standard BlackJAX window-adapted NUTS (dense mass)
  3. laplace_nuts          : Ungated Laplace/affine-only preconditioned BlackJAX NUTS
  4. compiler_reparam_nuts : Full white-box compiler-pass (Pass 1 + Pass 2a + Pass 2b +
                             Pass-3 Do-No-Harm gate + tiered lightweight warmup) NUTS

Every gradient evaluation (Phase-1 compiler probes/L-BFGS/Hessians + Phase-2
warmup leapfrog steps + Phase-2 sampling leapfrog steps) is charged to total_grad_evals.
Diagnostics follow Vehtari et al. (2021): folded rank-normalized split-Rhat,
bulk Min-ESS, and tail Min-ESS.

Outputs (strict RFC-8259 JSON with allow_nan=False, plus tidy CSVs):
  - results/bench_results.json
  - results/bench_results.csv
  - results/compiler_summary.csv
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.stats import norm, rankdata

jax.config.update("jax_enable_x64", True)

THIS_DIR = Path(__file__).resolve().parent
PAPER_DIR = THIS_DIR.parents[1]
RESULTS_DIR = PAPER_DIR / "results"
sys.path.insert(0, str(THIS_DIR))

from compiler_reparam import compile_reparameterization  # noqa: E402
from models import BenchmarkTarget, get_all_targets  # noqa: E402


# ---------------------------------------------------------------------------
# Vehtari et al. (2021) rank-normalized split-Rhat, bulk-ESS, and tail-ESS
# ---------------------------------------------------------------------------


def _rank_normalize(x: np.ndarray) -> np.ndarray:
    """Blom's rank-based inverse normal transformation with average-tie ranks (Vehtari et al. 2021)."""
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
    """Split-Rhat on (C, N) array. Returns NaN for constant or non-finite inputs."""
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
    """Geyer's initial monotone positive sequence split-ESS on (C, N) array.

    Returns NaN for constant or non-finite inputs. Does not artificially cap ESS
    at M*N, allowing negatively correlated (antithetic) chains to report ESS > M*N
    (bounded above at 10 * M * N for numerical stability).
    """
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

    # FFT autocorrelation per split chain (biased autocovariance for Geyer PSD property)
    n_fft = 1 << int(np.ceil(np.log2(2 * N)))
    centered = sc - chain_means[:, None]
    f = np.fft.rfft(centered, n=n_fft, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=n_fft, axis=1)[:, :N] / N
    mean_acov = np.mean(acov, axis=0)

    # Combined autocorrelation rho_t = 1 - (W - mean_acov[t]) / var_plus
    rho = 1.0 - (W - mean_acov) / var_plus
    rho[0] = 1.0

    # Geyer's initial monotone positive sequence on pairs P_k = rho_{2k} + rho_{2k+1}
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
    """Compute Vehtari et al. (2021) folded rank-normalized split-Rhat, bulk-ESS, tail-ESS.

    Constant or non-finite coordinates yield NaN (never substituted with fake
    constants) and are counted explicitly in ``diag_invalid_coords``.
    """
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

        # Tail-ESS: min of 5% and 95% quantile indicator ESS (Vehtari et al., 2021)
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


def compute_accuracy_metrics(chains: np.ndarray, target: BenchmarkTarget) -> dict[str, float | None]:
    """Compare empirical moments (mean z-error and relative SD error) against reference moments."""
    if target.ref_mean is None or target.ref_sd is None:
        return {"max_mean_z": None, "rms_mean_z": None, "max_sd_rel_err": None}
    draws = chains.reshape(-1, target.dim)
    if target.to_constrained is not None:
        draws = np.asarray(target.to_constrained(jnp.asarray(draws, dtype=jnp.float64)), dtype=np.float64)
    mean = np.mean(draws, axis=0)
    sd = np.std(draws, axis=0, ddof=1)
    z_err = np.abs(mean - target.ref_mean) / np.maximum(target.ref_sd, 1e-8)
    sd_rel = np.abs(sd - target.ref_sd) / np.maximum(target.ref_sd, 1e-8)
    return {
        "max_mean_z": float(np.max(z_err)),
        "rms_mean_z": float(np.sqrt(np.mean(z_err**2))),
        "max_sd_rel_err": float(np.max(sd_rel)),
    }


# ---------------------------------------------------------------------------
# BlackJAX NUTS runner with exact warmup + sampling gradient accounting
# ---------------------------------------------------------------------------


def run_nuts_on_density(
    log_prob_fn: Callable[[jax.Array], jax.Array],
    dim: int,
    seed: int,
    n_chains: int = 4,
    n_warmup: int = 400,
    n_samples: int = 600,
    is_diagonal: bool = True,
    init_scale: float = 0.5,
    map_back_fn: Callable[[jax.Array], jax.Array] | None = None,
    overdispersed_init: bool = False,
) -> dict[str, Any]:
    """Run BlackJAX window-adapted NUTS and return target-space chains + exact grad counts.

    When ``overdispersed_init=True``, widens multi-chain initialization to at least
    ``init_scale = 2.0`` across chains so isolated modes are surfaced via split-Rhat.
    """
    t0 = time.perf_counter()
    key = jax.random.PRNGKey(seed)
    k_init, k_warm, k_run = jax.random.split(key, 3)
    eff_init_scale = max(float(init_scale), 2.0) if overdispersed_init else float(init_scale)
    init_pos = jax.random.normal(k_init, (n_chains, dim), dtype=jnp.float64) * eff_init_scale

    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        log_prob_fn,
        is_mass_matrix_diagonal=is_diagonal,
        target_acceptance_rate=0.8,
    )

    def _run_chain(pos0, kw, kr):
        (state, params), warm_info = warmup.run(kw, pos0, num_steps=n_warmup)
        warm_steps = jnp.sum(warm_info.info.num_integration_steps)
        kernel = blackjax.nuts(log_prob_fn, **params).step

        def _step(st, k):
            st_next, info = kernel(k, st)
            return st_next, (st_next.position, info.num_integration_steps, info.is_divergent)

        _, (pos_seq, steps_seq, div_seq) = jax.lax.scan(_step, state, jax.random.split(kr, n_samples))
        return pos_seq, warm_steps, jnp.sum(steps_seq), jnp.sum(div_seq)

    warm_keys = jax.random.split(k_warm, n_chains)
    run_keys = jax.random.split(k_run, n_chains)
    chains_raw, warm_steps_all, samp_steps_all, divs_all = jax.vmap(_run_chain)(init_pos, warm_keys, run_keys)

    if map_back_fn is not None:
        chains_theta = jax.vmap(jax.vmap(map_back_fn))(chains_raw)
    else:
        chains_theta = chains_raw

    chains_theta.block_until_ready()
    wall_s = time.perf_counter() - t0

    return {
        "chains": np.asarray(chains_theta, dtype=np.float64),
        # Include the n_chains initial value+grad evaluations at warmup initialization
        "warmup_grad_evals": int(jnp.sum(warm_steps_all)) + int(n_chains),
        "sampling_grad_evals": int(jnp.sum(samp_steps_all)),
        "divergences": int(jnp.sum(divs_all)),
        "wall_s": float(wall_s),
    }


# ---------------------------------------------------------------------------
# Main benchmark loop
# ---------------------------------------------------------------------------


def _safe_float(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not np.isfinite(f):
        return None
    return f


def _environment_metadata() -> dict[str, Any]:
    sources = (
        Path(__file__), THIS_DIR / "compiler_reparam.py", THIS_DIR / "models.py",
        PAPER_DIR.parent / "shared/python/sota_and_posteriordb.py",
    )
    git_rev = "unknown"
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PAPER_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            git_rev = out
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "jax": jax.__version__,
        "blackjax": blackjax.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": int(os.cpu_count() or 1),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "git_rev": git_rev,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }


def _build_record(
    target: BenchmarkTarget,
    method_name: str,
    seed: int,
    method_warmup: int,
    comp_grads: int,
    comp_wall_s: float,
    res: dict[str, Any],
) -> dict[str, Any]:
    diag = compute_vehtari_diagnostics(res["chains"])
    acc = compute_accuracy_metrics(res["chains"], target)

    total_grads = int(comp_grads + res["warmup_grad_evals"] + res["sampling_grad_evals"])
    total_wall = float(comp_wall_s + res["wall_s"])
    min_bulk = diag["min_bulk_ess"]
    min_tail = diag["min_tail_ess"]
    bulk_per_1k = (
        float(min_bulk / max(total_grads / 1000.0, 1e-9)) if np.isfinite(min_bulk) else float("nan")
    )
    tail_per_1k = (
        float(min_tail / max(total_grads / 1000.0, 1e-9)) if np.isfinite(min_tail) else float("nan")
    )
    bulk_per_sec = (
        float(min_bulk / max(total_wall, 1e-9)) if np.isfinite(min_bulk) else float("nan")
    )

    return {
        "target": target.name,
        "category": target.category,
        "dim": int(target.dim),
        "method": method_name,
        "seed": int(seed),
        "n_warmup": int(method_warmup),
        "compile_grad_evals": int(comp_grads),
        "warmup_grad_evals": int(res["warmup_grad_evals"]),
        "sampling_grad_evals": int(res["sampling_grad_evals"]),
        "total_grad_evals": total_grads,
        "divergences": int(res["divergences"]),
        "diag_invalid_coords": int(diag["diag_invalid_coords"]),
        "max_rhat": _safe_float(diag["max_rhat"]),
        "min_bulk_ess": _safe_float(diag["min_bulk_ess"]),
        "median_bulk_ess": _safe_float(diag["median_bulk_ess"]),
        "min_tail_ess": _safe_float(diag["min_tail_ess"]),
        "median_tail_ess": _safe_float(diag["median_tail_ess"]),
        "bulk_ess_per_1k_grads": _safe_float(bulk_per_1k),
        "tail_ess_per_1k_grads": _safe_float(tail_per_1k),
        "bulk_ess_per_sec": _safe_float(bulk_per_sec),
        "compile_wall_s": _safe_float(comp_wall_s),
        "sampling_wall_s": _safe_float(res["wall_s"]),
        "total_wall_s": _safe_float(total_wall),
        "max_mean_z": _safe_float(acc["max_mean_z"]),
        "rms_mean_z": _safe_float(acc["rms_mean_z"]),
        "max_sd_rel_err": _safe_float(acc["max_sd_rel_err"]),
    }


def _fmt_summary(sub: list[dict[str, Any]], method_name: str) -> str:
    bvals = [r["bulk_ess_per_1k_grads"] for r in sub if r["bulk_ess_per_1k_grads"] is not None]
    tvals = [r["tail_ess_per_1k_grads"] for r in sub if r["tail_ess_per_1k_grads"] is not None]
    rvals = [r["max_rhat"] for r in sub if r["max_rhat"] is not None]
    tot_div = int(np.sum([r["divergences"] for r in sub]))
    tot_inv = int(np.sum([r.get("diag_invalid_coords", 0) for r in sub]))
    b_str = f"{float(np.mean(bvals)):7.2f}" if bvals else "    NaN"
    t_str = f"{float(np.mean(tvals)):6.2f}" if tvals else "   NaN"
    r_str = f"{float(np.max(rvals)):5.3f}" if rvals else "  NaN"
    return (
        f"  {method_name:24s} | bulk/1k={b_str} | tail/1k={t_str} "
        f"| max_rhat={r_str} | divs={tot_div:4d} | inv={tot_inv}"
    )


WARMUP_ABLATION_TARGETS = {
    "blr",
    "bodyfat_gamma",
    "ill_cond_gaussian_100d",
    "neals_funnel_10d",
    "rosenbrock_10d",
}


def run_all_benchmarks(
    seeds: tuple[int, ...] = (0, 1, 2),
    n_chains: int = 4,
    n_warmup: int = 400,
    n_samples: int = 600,
    only_targets: set[str] | None = None,
    only_methods: set[str] | None = None,
    run_ablation: bool = True,
) -> dict[str, Any]:
    targets = get_all_targets()
    json_path = RESULTS_DIR / "bench_results.json"
    records: list[dict[str, Any]] = []
    compiler_summaries: list[dict[str, Any]] = []
    ablation_records: list[dict[str, Any]] = []

    environment = _environment_metadata()
    current_config = {
        "seeds": list(seeds),
        "n_chains": int(n_chains),
        "n_warmup": int(n_warmup),
        "n_samples": int(n_samples),
    }

    if (only_targets is not None or only_methods is not None) and json_path.exists():
        prev = json.loads(json_path.read_text(encoding="utf-8"))
        prev_cfg = prev.get("config", {})
        if prev_cfg != current_config:
            raise ValueError(
                f"Cannot merge subset run into {json_path}: config mismatch "
                f"(existing={prev_cfg}, current={current_config}). Run a full benchmark instead."
            )
        if prev.get("environment") != environment:
            raise ValueError(
                f"Cannot merge subset run into {json_path}: source or environment mismatch. "
                "Run a full benchmark instead."
            )
        for r in prev["records"]:
            t_match = only_targets is None or r["target"] in only_targets
            m_match = only_methods is None or r["method"] in only_methods
            if not (t_match and m_match):
                r.setdefault("n_warmup", int(n_warmup))
                r.setdefault("diag_invalid_coords", 0)
                r.setdefault("max_sd_rel_err", None)
                records.append(r)
        for c in prev["compiler_summaries"]:
            t_match = only_targets is None or c["target"] in only_targets
            c_update = only_methods is None or "compiler_reparam_nuts" in only_methods
            if not (t_match and c_update):
                compiler_summaries.append(c)
        for a in prev.get("warmup_ablation", []):
            t_match = only_targets is None or a["target"] in only_targets
            # Replace ablations only when both fitted arms will actually rerun.
            refit_both = only_methods is None or {"laplace_nuts", "compiler_reparam_nuts"} <= only_methods
            if not (t_match and run_ablation and refit_both):
                ablation_records.append(a)

    for target in targets:
        if only_targets is not None and target.name not in only_targets:
            continue
        print(f"\n=== Target: {target.name} (d={target.dim}, {target.category}) ===", flush=True)

        # Phase 1a: Compile full white-box reparameterization once per target (deterministic)
        compiled_full = None
        compile_full_s = 0.0
        if only_methods is None or "compiler_reparam_nuts" in only_methods:
            t_c0 = time.perf_counter()
            compiled_full = compile_reparameterization(
                target.log_prob,
                target.dim,
                enable_nc=True,
                enable_flat=True,
                enable_aff=True,
                enable_aff_gate=True,
                warmup_default=n_warmup,
            )
            compile_full_s = time.perf_counter() - t_c0
            csum = compiled_full.summary()
            csum["target"] = target.name
            csum["category"] = target.category
            csum["compile_wall_s"] = float(compile_full_s)
            compiler_summaries.append(csum)
            print(
                f"  [Compiler] id={csum['is_identity']} nc={csum['nc_active']} "
                f"(p={csum['nc_num_parents']}, ch={csum['nc_num_children']}, "
                f"lam=[{csum['nc_lambda_min']:.2f},{csum['nc_lambda_max']:.2f}]), "
                f"flat={csum['flat_active']} (edges={csum['flat_num_edges']}), "
                f"aff={csum['aff_active']} (rho={csum['rho_aff']:.3f}, kappa={csum['kappa_P']:.1f}, "
                f"w={csum['recommended_warmup']}), "
                f"compile_grads={csum['compile_grad_evals']}, wall={compile_full_s:.2f}s",
                flush=True,
            )

        # Phase 1b: Compile ungated Laplace/Affine-only baseline
        compiled_lap = None
        compile_lap_s = 0.0
        if only_methods is None or "laplace_nuts" in only_methods:
            t_l0 = time.perf_counter()
            compiled_lap = compile_reparameterization(
                target.log_prob,
                target.dim,
                enable_nc=False,
                enable_flat=False,
                enable_aff=True,
                enable_aff_gate=False,
                warmup_default=n_warmup,
            )
            compile_lap_s = time.perf_counter() - t_l0

        methods: list[
            tuple[str, Callable[[jax.Array], jax.Array], bool, int, int, float, Callable[[jax.Array], jax.Array] | None]
        ] = []
        if only_methods is None or "nuts_diag" in only_methods:
            methods.append(("nuts_diag", target.log_prob, True, n_warmup, 0, 0.0, None))
        if only_methods is None or "nuts_dense" in only_methods:
            methods.append(("nuts_dense", target.log_prob, False, n_warmup, 0, 0.0, None))
        if compiled_lap is not None:
            pullback_lap = compiled_lap.pullback_log_prob(target.log_prob)
            methods.append(
                ("laplace_nuts", pullback_lap, True, n_warmup, compiled_lap.compile_grad_evals, compile_lap_s, compiled_lap.forward)
            )
        if compiled_full is not None:
            # Paired identity control: when all three passes are disabled, bypass the
            # wrapper and pass the exact same density callable & identity map as nuts_diag.
            if compiled_full.is_identity:
                lp_full = target.log_prob
                map_full = None
            else:
                lp_full = compiled_full.pullback_log_prob(target.log_prob)
                map_full = compiled_full.forward
            methods.append(
                (
                    "compiler_reparam_nuts",
                    lp_full,
                    True,
                    compiled_full.recommended_warmup,
                    compiled_full.compile_grad_evals,
                    compile_full_s,
                    map_full,
                )
            )

        for method_name, lp_fn, is_diag, method_warmup, comp_grads, comp_wall_s, map_back in methods:
            for seed in seeds:
                res = run_nuts_on_density(
                    log_prob_fn=lp_fn,
                    dim=target.dim,
                    seed=100 * seed + 7,
                    n_chains=n_chains,
                    n_warmup=method_warmup,
                    n_samples=n_samples,
                    is_diagonal=is_diag,
                    map_back_fn=map_back,
                )
                rec = _build_record(
                    target, method_name, seed, method_warmup, comp_grads, comp_wall_s, res
                )
                records.append(rec)

            sub = [r for r in records if r["target"] == target.name and r["method"] == method_name]
            print(_fmt_summary(sub, method_name), flush=True)

        # Matched warmup-budget ablation (separates geometry gains from W=150 vs W=400)
        if (
            run_ablation
            and target.name in WARMUP_ABLATION_TARGETS
            and compiled_lap is not None
            and compiled_full is not None
        ):
            ablation_specs = [
                (
                    "laplace_nuts_w150",
                    compiled_lap.pullback_log_prob(target.log_prob),
                    150,
                    compiled_lap.compile_grad_evals,
                    compile_lap_s,
                    compiled_lap.forward,
                ),
                (
                    "compiler_reparam_w400",
                    target.log_prob if compiled_full.is_identity else compiled_full.pullback_log_prob(target.log_prob),
                    n_warmup,
                    compiled_full.compile_grad_evals,
                    compile_full_s,
                    None if compiled_full.is_identity else compiled_full.forward,
                ),
            ]
            for ab_name, lp_fn, ab_w, comp_grads, comp_wall_s, map_back in ablation_specs:
                for seed in seeds:
                    res = run_nuts_on_density(
                        log_prob_fn=lp_fn,
                        dim=target.dim,
                        seed=100 * seed + 7,
                        n_chains=n_chains,
                        n_warmup=ab_w,
                        n_samples=n_samples,
                        is_diagonal=True,
                        map_back_fn=map_back,
                    )
                    rec = _build_record(target, ab_name, seed, ab_w, comp_grads, comp_wall_s, res)
                    ablation_records.append(rec)
                sub = [r for r in ablation_records if r["target"] == target.name and r["method"] == ab_name]
                print(_fmt_summary(sub, f"[ablation] {ab_name}"), flush=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": current_config,
        "environment": environment,
        "compiler_summaries": compiler_summaries,
        "records": records,
        "warmup_ablation": ablation_records,
    }
    json_path = RESULTS_DIR / "bench_results.json"
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    csv_path = RESULTS_DIR / "bench_results.csv"
    fieldnames = [
        "target", "category", "dim", "method", "seed", "n_warmup",
        "compile_grad_evals", "warmup_grad_evals", "sampling_grad_evals",
        "total_grad_evals", "divergences", "diag_invalid_coords", "max_rhat",
        "min_bulk_ess", "median_bulk_ess", "min_tail_ess", "median_tail_ess",
        "bulk_ess_per_1k_grads", "tail_ess_per_1k_grads", "bulk_ess_per_sec",
        "compile_wall_s", "sampling_wall_s", "total_wall_s",
        "max_mean_z", "rms_mean_z", "max_sd_rel_err",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k) for k in fieldnames})

    ab_csv = RESULTS_DIR / "ablation_warmup.csv"
    with ab_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in ablation_records:
            w.writerow({k: r.get(k) for k in fieldnames})

    csum_csv = RESULTS_DIR / "compiler_summary.csv"
    cfields = [
        "target", "category", "dim", "is_identity", "jaxpr_has_exp", "nc_active",
        "nc_num_parents", "nc_num_children", "nc_lambda_min", "nc_lambda_max",
        "flat_active", "flat_num_edges", "aff_active", "rho_aff", "kappa_P",
        "recommended_warmup", "compile_grad_evals", "compile_wall_s",
        "prim_plain_grad", "prim_hessian", "prim_trace_hess_grad",
        "prim_subgraph_ad", "prim_directional_ad",
    ]
    with csum_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cfields)
        w.writeheader()
        for c in compiler_summaries:
            pc = c.get("primitive_counts", {})
            row = {k: c.get(k) for k in cfields if not k.startswith("prim_")}
            row["prim_plain_grad"] = int(pc.get("plain_grad", 0))
            row["prim_hessian"] = int(pc.get("hessian", 0))
            row["prim_trace_hess_grad"] = int(pc.get("trace_hess_grad", 0))
            row["prim_subgraph_ad"] = int(pc.get("subgraph_ad", 0))
            row["prim_directional_ad"] = int(pc.get("directional_ad", 0))
            w.writerow(row)

    print(f"\nSaved: {json_path}, {csv_path}, {ab_csv}, {csum_csv}", flush=True)
    return payload


if __name__ == "__main__":
    raw_args = sys.argv[1:]
    only_methods: set[str] | None = None
    target_args: list[str] = []
    run_ablation = True
    for arg in raw_args:
        if arg.startswith("--methods="):
            only_methods = set(arg.split("=", 1)[1].split(","))
        elif arg == "--no-ablation":
            run_ablation = False
        else:
            target_args.append(arg)
    only_targets = set(target_args) if target_args else None
    run_all_benchmarks(only_targets=only_targets, only_methods=only_methods, run_ablation=run_ablation)
