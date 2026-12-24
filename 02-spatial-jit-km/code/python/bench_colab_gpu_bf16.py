#!/usr/bin/env python3
"""Google Colab GPU benchmark for Paper 02 Proposition 1:
Native bf16-Force / fp64-State and fp32-Force / fp64-State Canonical Shear HMC
vs. Pure fp64 HMC on a large-matrix Bayesian Logistic Regression target.

Measures:
  1. Raw batched force-evaluation latency (fp64 vs fp32 vs bf16) across chain batch sizes.
  2. Converged end-to-end HMC sampling accuracy (R-hat, Min-ESS, Max |z| vs fp64 ref),
     acceptance rate, and true GPU wall-clock Min-ESS/s across 3 seeds.
"""

from __future__ import annotations

import json
import platform
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def _rank_norm_split_rhat_ess(chains: np.ndarray) -> tuple[float, float]:
    """Vehtari et al. (2021) rank-normalized split-Rhat and bulk-ESS.
    chains: shape (C, T, D). Returns (max_rhat, min_ess).
    """
    from scipy.stats import norm

    C, T, D = chains.shape
    half = T // 2
    split = np.concatenate([chains[:, :half, :], chains[:, half : 2 * half, :]], axis=0)
    M, N, _ = split.shape
    max_rhat = 0.0
    min_ess = float("inf")

    for d in range(D):
        x = split[:, :, d]
        # Rank-normalize across all M*N draws (Blom's offset 3/8)
        flat = x.ravel()
        order = np.argsort(flat, kind="mergesort")
        ranks = np.empty_like(flat, dtype=np.float64)
        ranks[order] = np.arange(1, flat.size + 1, dtype=np.float64)
        z = norm.ppf((ranks - 0.375) / (flat.size + 0.25)).reshape(M, N)

        chain_means = z.mean(axis=1)
        chain_vars = z.var(axis=1, ddof=1)
        W = float(np.mean(chain_vars))
        B = float(N * np.var(chain_means, ddof=1))
        var_hat = ((N - 1.0) / N) * W + (1.0 / N) * B
        rhat = float(np.sqrt(var_hat / max(W, 1e-30)))
        if rhat > max_rhat:
            max_rhat = rhat

        # Geyer initial positive sequence ESS via FFT autocorrelation
        nfft = 1 << (2 * N - 1).bit_length()
        zc = z - chain_means[:, None]
        f = np.fft.rfft(zc, n=nfft, axis=1)
        acov = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :N] / N
        mean_acov = acov.mean(axis=0)
        rho = 1.0 - (W - mean_acov) / max(var_hat, 1e-30)
        rho[0] = 1.0
        # Pairwise positive sum
        tau = -1.0
        for k in range(0, N - 1, 2):
            pair = rho[k] + rho[k + 1]
            if pair <= 0.0:
                break
            tau += 2.0 * pair
        tau = max(tau, 1.0 / (M * N))
        ess = float((M * N) / max(tau, 1.0))
        if ess < min_ess:
            min_ess = ess

    return max_rhat, min_ess


def make_logreg_data(N: int, D: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0 / np.sqrt(D), size=(N, D))
    # Add mild realistic feature correlation & scale variation (kappa ~ 25)
    scales = np.geomspace(0.5, 2.5, D)
    X = X * scales[None, :]
    w_true = rng.normal(0.0, 0.5, size=D) / scales
    logits = X @ w_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=N) < probs).astype(np.float64)
    prior_prec = 1.0

    # Fast Newton-Raphson MAP + diagonal Hessian inverse for frozen Phase-1 plan
    w = np.zeros(D, dtype=np.float64)
    for _ in range(12):
        eta = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
        g = X.T @ (p - y) + prior_prec * w
        w_diag = p * (1.0 - p)
        H = (X.T * w_diag[None, :]) @ X + prior_prec * np.eye(D)
        step = np.linalg.solve(H, g)
        w -= step
        if np.linalg.norm(step) < 1e-10:
            break
    eta = X @ w
    p = 1.0 / (1.0 + np.exp(-np.clip(eta, -40.0, 40.0)))
    w_diag = p * (1.0 - p)
    H = (X.T * w_diag[None, :]) @ X + prior_prec * np.eye(D)
    diag_std = 1.0 / np.sqrt(np.diag(H))
    return X, y, w, diag_std, prior_prec


def run_benchmark() -> dict[str, Any]:
    dev = jax.devices()[0]
    device_kind = getattr(dev, "device_kind", str(dev))
    platform_name = dev.platform
    print(f"[info] JAX {jax.__version__} on {platform_name}: {device_kind}", flush=True)

    N = 65_536
    D = 256
    X_np, y_np, w_map_np, inv_mass_sqrt_np, prior_prec = make_logreg_data(N, D, seed=42)

    X_f64 = jnp.asarray(X_np, dtype=jnp.float64)
    y_f64 = jnp.asarray(y_np, dtype=jnp.float64)
    X_f32 = jnp.asarray(X_np, dtype=jnp.float32)
    y_f32 = jnp.asarray(y_np, dtype=jnp.float32)
    X_bf16 = jnp.asarray(X_np, dtype=jnp.bfloat16)
    y_bf16 = jnp.asarray(y_np, dtype=jnp.bfloat16)

    s_f64 = jnp.asarray(inv_mass_sqrt_np, dtype=jnp.float64)
    w_map = jnp.asarray(w_map_np, dtype=jnp.float64)

    # Exact fp64 potential U(Q) for batch Q: (B, D) -> (B,)
    def potential_batch_f64(Q_f64: jnp.ndarray) -> jnp.ndarray:
        eta = jnp.matmul(X_f64, Q_f64.T)  # (N, B)
        # softplus(eta) - y * eta, summed in fp64
        nll = jnp.sum(jax.nn.softplus(eta) - y_f64[:, None] * eta, axis=0)
        prior = 0.5 * prior_prec * jnp.sum(Q_f64 * Q_f64, axis=1)
        return nll + prior

    # Native force oracles returning (B, D) in fp64 (Proposition 1 canonical shear)
    def grad_batch_f64(Q_f64: jnp.ndarray) -> jnp.ndarray:
        eta = jnp.matmul(X_f64, Q_f64.T)  # (N, B) fp64
        resid = jax.nn.sigmoid(eta) - y_f64[:, None]
        g_lik = jnp.matmul(resid.T, X_f64)  # (B, D) fp64
        return g_lik + prior_prec * Q_f64

    def grad_batch_f32(Q_f64: jnp.ndarray) -> jnp.ndarray:
        Q_f32 = Q_f64.astype(jnp.float32)
        eta = jnp.matmul(X_f32, Q_f32.T)  # (N, B) fp32
        resid = jax.nn.sigmoid(eta) - y_f32[:, None]
        g_lik = jnp.matmul(resid.T, X_f32)  # (B, D) fp32
        return (g_lik + jnp.float32(prior_prec) * Q_f32).astype(jnp.float64)

    def grad_batch_bf16(Q_f64: jnp.ndarray) -> jnp.ndarray:
        Q_bf = Q_f64.astype(jnp.bfloat16)
        # Native bf16 Tensor Core matmul with fp32 accumulation (standard TC path)
        eta = jnp.matmul(X_bf16, Q_bf.T, preferred_element_type=jnp.float32)
        resid_bf = (jax.nn.sigmoid(eta) - y_bf16[:, None].astype(jnp.float32)).astype(jnp.bfloat16)
        g_lik = jnp.matmul(resid_bf.T, X_bf16, preferred_element_type=jnp.float32)
        return (g_lik + jnp.float32(prior_prec) * Q_bf.astype(jnp.float32)).astype(jnp.float64)

    # ------------------------------------------------------------------
    # Part 1: Raw batched force-evaluation latency (fp64 vs fp32 vs bf16)
    # ------------------------------------------------------------------
    micro_results: list[dict[str, Any]] = []
    for B in (16, 64, 256):
        Q_test = w_map[None, :] + 0.2 * jax.random.normal(jax.random.PRNGKey(B), (B, D), dtype=jnp.float64) * s_f64[None, :]
        Q_test.block_until_ready()
        row: dict[str, Any] = {"batch_chains": B}
        for label, fn in [("fp64", grad_batch_f64), ("fp32", grad_batch_f32), ("bf16", grad_batch_bf16)]:
            jfn = jax.jit(fn)
            # Warmup compile + cache
            out = jfn(Q_test)
            out.block_until_ready()
            n_iters = 40 if B <= 64 else 20
            t0 = time.perf_counter()
            for _ in range(n_iters):
                out = jfn(Q_test)
            out.block_until_ready()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
            row[f"{label}_ms"] = round(dt_ms, 4)
        row["speedup_fp32_vs_fp64"] = round(row["fp64_ms"] / row["fp32_ms"], 3)
        row["speedup_bf16_vs_fp64"] = round(row["fp64_ms"] / row["bf16_ms"], 3)
        row["speedup_bf16_vs_fp32"] = round(row["fp32_ms"] / row["bf16_ms"], 3)
        micro_results.append(row)
        print(
            f"[micro B={B:3d}] fp64={row['fp64_ms']:.3f}ms | fp32={row['fp32_ms']:.3f}ms "
            f"({row['speedup_fp32_vs_fp64']:.2f}x) | bf16={row['bf16_ms']:.3f}ms "
            f"({row['speedup_bf16_vs_fp64']:.2f}x vs fp64, {row['speedup_bf16_vs_fp32']:.2f}x vs fp32)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part 2: End-to-End Converged Batched HMC (B=64 chains, 3 seeds)
    #   Proposition 1: fp64 state (q, p), fp64 endpoint MH, {fp64, fp32, bf16} forces
    # ------------------------------------------------------------------
    B_chains = 64
    n_warmup = 100
    n_samples = 400
    n_leapfrog = 8
    step_size = 0.25  # well-tuned for preconditioned logreg

    def make_hmc_runner(force_fn):
        def leapfrog(q0: jnp.ndarray, p0: jnp.ndarray, h: float):
            g0 = force_fn(q0)
            p = p0 - 0.5 * h * g0
            def body(i, carry):
                q_c, p_c = carry
                q_n = q_c + h * (s_f64 * s_f64)[None, :] * p_c
                g_n = force_fn(q_n)
                p_n = jnp.where(i < n_leapfrog - 1, p_c - h * g_n, p_c - 0.5 * h * g_n)
                return (q_n, p_n)
            return jax.lax.fori_loop(0, n_leapfrog, body, (q0, p))

        def one_step(carry, key):
            q_curr, U_curr = carry
            k_p, k_u = jax.random.split(key)
            # Sample p ~ N(0, M) where M = diag(1 / s^2)
            p0 = jax.random.normal(k_p, q_curr.shape, dtype=jnp.float64) / s_f64[None, :]
            K0 = 0.5 * jnp.sum((s_f64[None, :] * p0) ** 2, axis=1)
            q_prop, p_prop = leapfrog(q_curr, p0, step_size)
            U_prop = potential_batch_f64(q_prop)
            K_prop = 0.5 * jnp.sum((s_f64[None, :] * p_prop) ** 2, axis=1)
            # Shift-invariant Hamiltonian difference (Paper 11/02 Rust hardening)
            log_alpha = (U_curr - U_prop) + (K0 - K_prop)
            log_alpha = jnp.where(jnp.isfinite(log_alpha), jnp.minimum(0.0, log_alpha), -jnp.inf)
            u = jnp.log(jax.random.uniform(k_u, (q_curr.shape[0],), dtype=jnp.float64))
            acc = u < log_alpha
            q_next = jnp.where(acc[:, None], q_prop, q_curr)
            U_next = jnp.where(acc, U_prop, U_curr)
            return (q_next, U_next), (q_next, acc)

        @jax.jit
        def run_chain(q_init: jnp.ndarray, seed_key: jax.Array):
            U_init = potential_batch_f64(q_init)
            keys = jax.random.split(seed_key, n_warmup + n_samples)
            (q_w, U_w), _ = jax.lax.scan(one_step, (q_init, U_init), keys[:n_warmup])
            _, (qs, accs) = jax.lax.scan(one_step, (q_w, U_w), keys[n_warmup:])
            # qs: (n_samples, B_chains, D) -> transpose to (B_chains, n_samples, D)
            return jnp.transpose(qs, (1, 0, 2)), jnp.mean(accs)

        return run_chain

    runners = {
        "Pure fp64 HMC": make_hmc_runner(grad_batch_f64),
        "Prop 1 fp32-Force / fp64-State": make_hmc_runner(grad_batch_f32),
        "Prop 1 bf16-Force / fp64-State": make_hmc_runner(grad_batch_bf16),
    }

    # Compile all 3 runners once (warm-JIT timing)
    q_warm = w_map[None, :] + 0.5 * jax.random.normal(jax.random.PRNGKey(999), (B_chains, D), dtype=jnp.float64) * s_f64[None, :]
    for name, fn in runners.items():
        qs, acc = fn(q_warm, jax.random.PRNGKey(999))
        qs.block_until_ready()
        print(f"[compile] {name} warm-up acc={float(acc):.3f}", flush=True)

    # Run 3 seeds for each method; use pooled fp64 draws as reference mean/SD
    raw_draws_f64: list[np.ndarray] = []
    per_method_runs: dict[str, list[dict[str, Any]]] = {k: [] for k in runners}

    for seed in (0, 1, 2):
        k_init, k_run = jax.random.split(jax.random.PRNGKey(1000 + seed))
        q0 = w_map[None, :] + 0.5 * jax.random.normal(k_init, (B_chains, D), dtype=jnp.float64) * s_f64[None, :]
        q0.block_until_ready()

        for name, fn in runners.items():
            t0 = time.perf_counter()
            qs_dev, acc_dev = fn(q0, k_run)
            qs_dev.block_until_ready()
            wall_s = time.perf_counter() - t0
            qs_np = np.asarray(qs_dev, dtype=np.float64)
            acc_val = float(acc_dev)
            max_rhat, min_ess = _rank_norm_split_rhat_ess(qs_np)
            if name == "Pure fp64 HMC":
                raw_draws_f64.append(qs_np)
            per_method_runs[name].append(
                {
                    "seed": seed,
                    "wall_s": wall_s,
                    "acc": acc_val,
                    "max_rhat": max_rhat,
                    "min_ess": min_ess,
                    "min_ess_per_s": min_ess / wall_s,
                    "mean": qs_np.mean(axis=(0, 1)),
                    "sd": qs_np.std(axis=(0, 1), ddof=1),
                }
            )
            print(
                f"[seed={seed}] {name:30s} | wall={wall_s:.3f}s | acc={acc_val:.3f} | "
                f"Rhat={max_rhat:.4f} | Min-ESS={min_ess:.1f} | ESS/s={min_ess/wall_s:.1f}",
                flush=True,
            )

    ref_all = np.concatenate(raw_draws_f64, axis=0)  # (3*B, T, D)
    ref_mean = ref_all.mean(axis=(0, 1))
    ref_sd = ref_all.std(axis=(0, 1), ddof=1)

    summary_rows: list[dict[str, Any]] = []
    fp64_ess_s_mean = float(np.mean([r["min_ess_per_s"] for r in per_method_runs["Pure fp64 HMC"]]))
    fp64_wall_mean = float(np.mean([r["wall_s"] for r in per_method_runs["Pure fp64 HMC"]]))

    for name, runs in per_method_runs.items():
        walls = [r["wall_s"] for r in runs]
        accs = [r["acc"] for r in runs]
        rhats = [r["max_rhat"] for r in runs]
        esses = [r["min_ess"] for r in runs]
        ess_s = [r["min_ess_per_s"] for r in runs]
        max_zs = [float(np.max(np.abs(r["mean"] - ref_mean) / ref_sd)) for r in runs]
        max_sd_errs = [float(np.max(np.abs(r["sd"] - ref_sd) / ref_sd)) for r in runs]
        row = {
            "method": name,
            "wall_s_mean": round(float(np.mean(walls)), 4),
            "wall_s_sd": round(float(np.std(walls, ddof=1)), 4),
            "wall_speedup_vs_fp64": round(fp64_wall_mean / float(np.mean(walls)), 3),
            "acc_mean": round(float(np.mean(accs)), 4),
            "max_rhat_mean": round(float(np.mean(rhats)), 4),
            "max_rhat_worst": round(float(np.max(rhats)), 4),
            "min_ess_mean": round(float(np.mean(esses)), 1),
            "min_ess_sd": round(float(np.std(esses, ddof=1)), 1),
            "min_ess_per_s_mean": round(float(np.mean(ess_s)), 1),
            "min_ess_per_s_sd": round(float(np.std(ess_s, ddof=1)), 1),
            "ess_s_speedup_vs_fp64": round(float(np.mean(ess_s)) / fp64_ess_s_mean, 3),
            "max_z_mean": round(float(np.mean(max_zs)), 4),
            "max_sd_err_mean": round(float(np.mean(max_sd_errs)), 4),
        }
        summary_rows.append(row)

    payload = {
        "hardware": {
            "platform": platform_name,
            "device_kind": device_kind,
            "jax_version": jax.__version__,
            "python_version": platform.python_version(),
        },
        "problem": {
            "target": "Bayesian Logistic Regression (dense feature matrix, kappa~25)",
            "N": N,
            "D": D,
            "B_chains": B_chains,
            "n_warmup": n_warmup,
            "n_samples": n_samples,
            "n_leapfrog": n_leapfrog,
            "step_size": step_size,
            "seeds": [0, 1, 2],
        },
        "microbenchmark": micro_results,
        "hmc_summary": summary_rows,
    }
    print("===JSON_START===")
    print(json.dumps(payload, indent=2))
    print("===JSON_END===")
    return payload


if __name__ == "__main__":
    run_benchmark()
