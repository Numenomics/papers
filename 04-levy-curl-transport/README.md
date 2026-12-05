# Lévy-Curl Transport: Heavy-Tailed Subordinated Lévy Bridges with Divergence-Free Curl Gauges

Code, benchmark outputs, R analysis scripts, and Typst manuscript for Paper 4 (Focused HyperTransport: Harlequin #98 + #86 + #56 + #80).

## Repository layout

- `code/python/levy_curl_transport.py`: JAX implementation of `FrozenHyperTransport`, Chambers-Mallows-Stuck $(\alpha/2)$-stable subordination, whitened low-rank skew-symmetric curl gauges, unbiased partial WFR birth-death cloning, single-`lax.scan` exact Girsanov-Jarzynski bridge rollouts, and strict two-phase `plan_hypertransport` / `execute_hypertransport`.
- `code/python/run_bench.py`: 5-target, 4-variant factorial ablation benchmark (`student_t_10d`, `student_t_mix_10d` with $\nu = 1.5$, `gmm_4mode_10d`, `rosenbrock_10d`, `neals_funnel_10d`).
- `code/R/analyze.R`: Generates vector figures (`.svg` and `.pdf`) in `results/figures/` and Typst tables in `results/tables/`.
- `manuscript/main.typ` and `manuscript/references.bib`: Typst manuscript source and verified BibTeX bibliography.

## Reproducing locally

From the repository root:

```bash
# 1. Run the JAX factorial ablation benchmark (writes results/bench_results.csv and bench_summary.json)
make -C papers/04-levy-curl-transport bench

# 2. Generate vector figures, Typst tables, and compile manuscript/main.pdf
make -C papers/04-levy-curl-transport all
```

Requirements:
- Python 3.11+ with `uv` (managed in `harlequin/`) and JAX (`jax`, `jaxlib`, `numpy`, `scipy`).
- R with `ggplot2`, `dplyr`, `tidyr`, `jsonlite`, `scales`, and `readr`.
- Typst CLI (`typst`).

## Running on Google Colab (GPU/CPU)

In a Colab notebook, install JAX (preinstalled on Colab) and run the standalone engine directly:

```python
!pip install -q jax jaxlib numpy scipy
import sys, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

# Upload or clone papers/04-levy-curl-transport/code/python/levy_curl_transport.py
from levy_curl_transport import plan_hypertransport, execute_hypertransport

# Example: 10D multivariate Student-t target (nu = 2.5)
def log_prob(x):
    d, nu = x.shape[-1], 2.5
    c = (
        jax.scipy.special.gammaln(0.5 * (nu + d))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * d * jnp.log(nu * jnp.pi)
    )
    return c - 0.5 * (nu + d) * jnp.log1p(jnp.sum(x**2) / nu)

plan = plan_hypertransport(log_prob, dim=10, plan_key=jax.random.PRNGKey(0))
draws, log_w_norm, log_z_hat, diag = execute_hypertransport(
    log_prob, plan, exec_key=jax.random.PRNGKey(1), n_particles=2048
)
print(f"log Z_hat = {log_z_hat:.4f}, ESS ratio = {diag['ess_ratio']:.3f}")
```
