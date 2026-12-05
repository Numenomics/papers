# Paper 1: Jet-Sheaf Atlas

**Title:** Jet-Sheaf Atlas: Radial Taylor-Mode Collapse on Sheaf-Glued Local Atlases

This directory contains the self-contained JAX implementation, benchmark harness, R analysis pipeline, vector figures, Typst tables, and publication manuscript for Paper 1 (fusing Harlequin #77 `jax.jet` Radial-Ray Collapse and #79 Cech-Nerve Sheaf-Glued Local Atlas).

## Directory Layout

- `code/python/jet_sheaf_atlas.py`: Core JAX implementation (`FrozenAtlas`, `log_pou_weights`, 4th-order `jax.experimental.jet` `fit_ray_sas_t`, `sample_and_logq_ray`, `eval_chart_log_q`, `synchronize_cech_nerve`, `discover_charts`, `plan_atlas`, `execute_frozen_atlas`).
- `code/python/run_bench.py`: Multi-seed benchmark runner across six Harlequin targets (`student_t_10d`, `gmm_4mode_10d`, `gmm_8mode_20d`, `ill_cond_gaussian_100d`, `rosenbrock_10d`, `neals_funnel_10d`).
- `code/R/analyze.R`: R script generating vector figures (`.svg`, `.pdf`) and Typst tables (`.typ`) from `results/bench_results.csv`.
- `results/`: Saved benchmark outputs (`bench_results.csv`, `bench_summary.json`, `figures/`, `tables/`).
- `manuscript/main.typ` & `manuscript/references.bib`: Complete Typst manuscript and verified bibliography.

## Reproducibility (Local)

From `papers/01-jet-sheaf-atlas/`:

```bash
# 1. Run the full Python benchmark suite (uses the harlequin uv environment)
make bench

# 2. Generate R figures and Typst tables, then compile manuscript/main.pdf
make all
```

Or run each step directly:

```bash
cd ../../harlequin && uv run python ../papers/01-jet-sheaf-atlas/code/python/run_bench.py
cd ../papers/01-jet-sheaf-atlas
Rscript code/R/analyze.R
typst compile --root .. manuscript/main.typ manuscript/main.pdf
```

## Reproducibility (Google Colab)

1. Install JAX (`float64` enabled), SciPy, and NumPy:
   ```python
   !pip install -q jax scipy numpy
   ```
2. Upload `code/python/jet_sheaf_atlas.py` and import `discover_charts`, `plan_atlas`, and `execute_frozen_atlas`.
3. Call `discover_charts(log_prob, dim, k0)` and `plan_atlas(log_prob, mus, Ls, k1)` with `plan_key`, then call `execute_frozen_atlas(log_prob, atlas, k2)` with an independent `exec_key`.
