#!/usr/bin/env python3
"""Speculative Parallel-in-Time Exact Hamiltonian Monte Carlo (JAX).

Public library interface re-exporting the exact canonical kernels, target
densities, and multi-chain diagnostics from bench_colab_gpu.py so that local
unit tests and GPU benchmarks execute the exact same implementation with zero
duplication.
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bench_colab_gpu import (
    compute_bulk_tail_ess_1d,
    compute_ess_1d,
    compute_multichain_diagnostics,
    compute_multichain_ess_1d,
    compute_rank_split_rhat_1d,
    draw_step_rng,
    draw_step_rng_da,
    eight_schools_ncp_log_prob,
    expected_linear_steps,
    kinetic_energy,
    make_delayed_acceptance_hmc,
    make_serial_surrogate_hmc,
    make_speculative_binary_tree_hmc,
    make_speculative_linear_hmc,
    poisson_glmm_log_prob,
    predict_crossover_q,
    surrogate_leapfrog,
)

# Backwards-compatible aliases
make_serial_surrogate_hmc_runner = make_serial_surrogate_hmc
make_speculative_linear_hmc_runner = make_speculative_linear_hmc
make_speculative_binary_tree_hmc_runner = make_speculative_binary_tree_hmc
make_delayed_acceptance_hmc_runner = make_delayed_acceptance_hmc

__all__ = [
    "compute_bulk_tail_ess_1d",
    "compute_ess_1d",
    "compute_multichain_diagnostics",
    "compute_multichain_ess_1d",
    "compute_rank_split_rhat_1d",
    "draw_step_rng",
    "draw_step_rng_da",
    "eight_schools_ncp_log_prob",
    "expected_linear_steps",
    "kinetic_energy",
    "make_delayed_acceptance_hmc",
    "make_delayed_acceptance_hmc_runner",
    "make_serial_surrogate_hmc",
    "make_serial_surrogate_hmc_runner",
    "make_speculative_binary_tree_hmc",
    "make_speculative_binary_tree_hmc_runner",
    "make_speculative_linear_hmc",
    "make_speculative_linear_hmc_runner",
    "poisson_glmm_log_prob",
    "predict_crossover_q",
    "surrogate_leapfrog",
]
