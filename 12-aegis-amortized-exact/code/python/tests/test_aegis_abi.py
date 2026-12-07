"""Unit tests verifying mathematical invariants and edge cases of all 4 Aegis-ABI layers."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import kstest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aegis_abi import (
    BroadReferencePrior,
    CalibratorState,
    PairwiseGraphHodge,
    TargetPriorSpec,
    _gpdfit_zhang_stephens,
    ar1_prewhitened_hac_inflation,
    build_twelve_prior_suite,
    compute_psis_khat,
    evaluate_prior_logpdf,
    exchangeable_order_statistic_threshold,
    global_sbc_audit,
    godambe_sandwich_eta,
    joint_local_certificate,
    kallioinen_power_scaling,
    lyddon_fisher_eta,
    null_calibrated_eta,
    prepare_tier2_hmc_init,
    psis_log_weights,
    psis_loo,
    roc_auc_and_recall,
    route_simulator_only,
    run_tier2_hmc_or_refuse,
    snis_polish,
    summary_mmd_loo_on_ref,
    summary_mmd_score,
)


class TestAegisABIInvariants(unittest.TestCase):
    def test_psis_and_overdispersed_joint_certificate(self) -> None:
        """Verify PSIS k-hat misses over-dispersed proposals while joint (k-hat, ESS) catches them."""
        rng = np.random.default_rng(42)
        m = 4096
        draws = rng.normal(0.0, 3.0, size=(m, 2))
        log_p = -0.5 * np.sum((draws / 0.5) ** 2, axis=1) - 2 * np.log(0.5)
        log_q = -0.5 * np.sum((draws / 3.0) ** 2, axis=1) - 2 * np.log(3.0)
        lw = log_p - log_q

        cert = joint_local_certificate(lw, k_threshold=0.5, ess_frac_threshold=0.15)
        self.assertLess(cert["k_hat"], 0.1)
        self.assertLess(cert["ess_frac"], 0.10)
        self.assertTrue(cert["escalate"])
        self.assertEqual(cert["tier"], 2)

        draws_good = rng.normal(0.0, 1.05, size=(m, 4))
        lw_good = (
            -0.5 * np.sum(draws_good**2, axis=1)
            + 0.5 * np.sum((draws_good / 1.05) ** 2, axis=1)
            + 4 * np.log(1.05)
        )
        cert_good = joint_local_certificate(lw_good, k_threshold=0.5, ess_frac_threshold=0.15)
        self.assertLess(cert_good["k_hat"], 0.3)
        self.assertGreater(cert_good["ess_frac"], 0.7)
        self.assertGreater(cert_good["raw_ess_frac"], 0.7)
        self.assertEqual(cert_good["tier"], 1)

    def test_psis_dominant_particle_never_erased(self) -> None:
        """M5 counterexample: [0]*4095 + [20] must NEVER pass Tier 1 or erase dominant weight."""
        lw = np.zeros(4096, dtype=np.float64)
        lw[-1] = 20.0
        cert = joint_local_certificate(lw, k_threshold=0.5, ess_frac_threshold=0.15)
        self.assertEqual(cert["status"], "indeterminate_sparse_tail")
        self.assertTrue(math.isinf(cert["k_hat"]))
        self.assertAlmostEqual(cert["raw_ess"], 1.000017, delta=1e-4)
        self.assertGreater(cert["max_raw_w"], 0.9999)
        self.assertEqual(cert["tier"], 2)
        self.assertTrue(cert["escalate"])

        # Even with 6 dominant particles (enough for GPD fit), raw ESS gate forces Tier 2
        lw6 = np.zeros(4096, dtype=np.float64)
        lw6[-6:] = 20.0
        cert6 = joint_local_certificate(lw6, k_threshold=0.5, ess_frac_threshold=0.15)
        self.assertLess(cert6["raw_ess"], 7.0)
        self.assertEqual(cert6["tier"], 2)
        self.assertTrue(cert6["escalate"])

    def test_psis_nonfinite_and_zero_mass_handling(self) -> None:
        """M5: NaN and +inf force Tier 2; -inf denotes zero mass and counts in log Z denominator."""
        lw_posinf = np.zeros(4096, dtype=np.float64)
        lw_posinf[-1] = np.inf
        cert_inf = joint_local_certificate(lw_posinf)
        self.assertEqual(cert_inf["status"], "nonfinite")
        self.assertTrue(math.isinf(cert_inf["k_hat"]))
        self.assertEqual(cert_inf["raw_ess"], 0.0)
        self.assertEqual(cert_inf["tier"], 2)
        self.assertTrue(cert_inf["escalate"])

        lw_nan = np.zeros(4096, dtype=np.float64)
        lw_nan[0] = np.nan
        cert_nan = joint_local_certificate(lw_nan)
        self.assertEqual(cert_nan["status"], "nonfinite")
        self.assertTrue(math.isinf(cert_nan["k_hat"]))
        self.assertEqual(cert_nan["raw_ess"], 0.0)
        self.assertEqual(cert_nan["tier"], 2)
        self.assertTrue(cert_nan["escalate"])

        # 10 unit weights (log w = 0) and 10 zero weights (log w = -inf) -> log Z = -log(2)
        lw_half = np.r_[np.zeros(10), np.full(10, -np.inf)]
        res_half = psis_log_weights(lw_half)
        self.assertAlmostEqual(res_half["log_z"], -math.log(2.0), places=12)
        self.assertAlmostEqual(res_half["raw_ess"], 10.0, places=10)
        self.assertAlmostEqual(res_half["raw_ess_frac"], 0.5, places=10)
        self.assertEqual(res_half["n_finite"], 10)
        self.assertEqual(res_half["n_zero"], 10)

        # All -inf -> log_z = -inf, Tier 2
        cert_zero = joint_local_certificate(np.full(50, -np.inf))
        self.assertEqual(cert_zero["status"], "all_zero")
        self.assertEqual(cert_zero["log_z"], -np.inf)
        self.assertEqual(cert_zero["tier"], 2)

    def test_gpdfit_scale_equivariance_and_shift_invariance(self) -> None:
        """M5: _gpdfit_zhang_stephens must be scale-equivariant across 1e-14 to 1e14."""
        x_base = np.arange(1, 51, dtype=np.float64) ** 1.5
        k_unit, s_unit = _gpdfit_zhang_stephens(x_base)
        self.assertTrue(np.isfinite(k_unit))
        self.assertLess(k_unit, 0.0)

        for scale in (1e-14, 1e-7, 1e7, 1e14):
            k_s, sig_s = _gpdfit_zhang_stephens(x_base * scale)
            self.assertAlmostEqual(k_s, k_unit, places=10)
            self.assertAlmostEqual(sig_s / scale, s_unit, places=8)

        # Shift invariance under +10000 on finite log weights
        rng = np.random.default_rng(77)
        lw = rng.normal(0.0, 0.8, size=1000)
        r1 = psis_log_weights(lw)
        r2 = psis_log_weights(lw + 10000.0)
        self.assertAlmostEqual(r1["k_hat"], r2["k_hat"], places=10)
        np.testing.assert_allclose(r1["w_smooth"], r2["w_smooth"], rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(r2["log_z"] - r1["log_z"], 10000.0, places=9)

    def test_psis_hill_overflow_guard(self) -> None:
        """Extreme OOD log-weight spread must never overflow or return k_hat <= 0."""
        lw = np.linspace(-2000.0, 0.0, 1000)
        k_hat, _ = compute_psis_khat(lw)
        self.assertTrue(np.isfinite(k_hat))
        self.assertGreater(k_hat, 1.0)

        # Extreme > 700-nat tail span triggers Hill fallback cleanly
        lw_ext = np.linspace(-20000.0, 0.0, 1000)
        res_ext = psis_log_weights(lw_ext)
        self.assertEqual(res_ext["status"], "extreme_tail_hill_fallback")
        self.assertGreater(res_ext["k_hat"], 10.0)

    def test_prior_disentangled_suite_and_power_scaling(self) -> None:
        """All 12 unseen priors evaluate cleanly and yield valid Kallioinen sensitivity."""
        rng = np.random.default_rng(7)
        q0 = BroadReferencePrior(dim=4, df=3.5, scale=2.0)
        samples = q0.sample(rng, 2000)
        lq0 = q0.logpdf(samples)
        suite = build_twelve_prior_suite()
        self.assertEqual(len(suite), 12)

        for spec in suite:
            lp = evaluate_prior_logpdf(samples, spec)
            self.assertEqual(lp.shape, (2000,))
            self.assertGreater(np.sum(np.isfinite(lp)), 50)

        oos = TargetPriorSpec("oos", "normal", {"loc": 9.0, "scale": 0.5})
        lw_oos = evaluate_prior_logpdf(samples, oos) - lq0
        res = snis_polish(samples, lw_oos)
        self.assertTrue(res["escalate"])
        self.assertEqual(res["tier"], 2)

        base_spec = TargetPriorSpec("base", "normal", {"loc": 0.0, "scale": 1.0})
        ks = kallioinen_power_scaling(samples, evaluate_prior_logpdf(samples, base_spec))
        self.assertGreaterEqual(ks["sensitivity_score"], 0.0)

    def test_hodge_decomposition_identifiability_and_validation(self) -> None:
        """Verify Theorem 3, K_3 tie ambiguity, custom graph validation, and vector kernel."""
        rng = np.random.default_rng(123)
        h = PairwiseGraphHodge(k_models=5)
        self.assertTrue(h.is_two_edge_connected)
        self.assertTrue(h.is_single_edge_identifiable)

        log_z = rng.normal(0.0, 3.0, size=(50, 5))
        r_star = h.exact_log_bfs(log_z)
        self.assertLess(float(np.max(h.cycle_holonomy(r_star))), 1e-12)

        noise = rng.normal(0.0, 1.5, size=r_star.shape)
        r_hat = r_star + noise
        _, r_grad, r_curl = h.hodge_project(r_hat)
        mse_raw = np.sum((r_hat - r_star) ** 2, axis=1)
        mse_grad = np.sum((r_grad - r_star) ** 2, axis=1)
        curl_sq = np.sum(r_curl**2, axis=1)
        np.testing.assert_allclose(mse_raw, mse_grad + curl_sq, rtol=1e-10, atol=1e-10)
        self.assertTrue(np.all(mse_grad < mse_raw))

        # Exact triangle identity on K_5
        tri = h.triangle_residuals(r_hat)
        np.testing.assert_allclose(np.sum(tri**2, axis=1), 5.0 * curl_sq, rtol=1e-10, atol=1e-10)

        # Vector kernel: C(r + B b) == C r identically
        b = np.array([5.0, 0.0, 0.0, 0.0, 0.0])
        delta_r = (h.B @ b)[None, :]
        np.testing.assert_allclose(
            (r_hat + delta_r) @ h.C.T, r_hat @ h.C.T, rtol=1e-12, atol=1e-12
        )
        # Note M4: at one fixed input, delta_r = -2 C r_hat preserves scalar norm ||C r|| while reversing vector
        delta_flip = -2.0 * (r_hat @ h.C.T)
        np.testing.assert_allclose(
            h.cycle_holonomy(r_hat + delta_flip), h.cycle_holonomy(r_hat), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            (r_hat + delta_flip) @ h.C.T, -(r_hat @ h.C.T), rtol=1e-12, atol=1e-12
        )

        # Unique single-edge fault localization on K_5
        fault_edge = 3
        r_corrupt = r_star.copy()
        r_corrupt[:, fault_edge] += 6.0
        det = h.localize_single_edge_fault_detailed(r_corrupt)
        self.assertTrue(np.all(det["pred_edge"] == fault_edge))
        self.assertFalse(np.any(det["ambiguous"]))

        # M4 counterexample: Triangle K_3 is 2-edge-connected but NOT single-edge identifiable
        h3 = PairwiseGraphHodge(k_models=3)
        self.assertTrue(h3.is_two_edge_connected)
        self.assertFalse(h3.is_single_edge_identifiable)
        for e_fault in range(3):
            r_unit = np.zeros((1, 3), dtype=np.float64)
            r_unit[0, e_fault] = 1.0
            det3 = h3.localize_single_edge_fault_detailed(r_unit)
            np.testing.assert_allclose(det3["scores"][0], [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], atol=1e-12)
            self.assertTrue(det3["ambiguous"][0])
            self.assertEqual(det3["tied_edges"][0], [0, 1, 2])

        # K_4 IS single-edge identifiable
        h4 = PairwiseGraphHodge(k_models=4)
        self.assertTrue(h4.is_single_edge_identifiable)

        # Custom graph validation rejects self-loops, duplicates, disconnected, bridges
        with self.assertRaises(ValueError):
            PairwiseGraphHodge(k_models=4, edges=[(0, 0), (0, 1), (1, 2), (2, 3), (3, 0)])
        with self.assertRaises(ValueError):
            PairwiseGraphHodge(k_models=4, edges=[(0, 1), (1, 0), (1, 2), (2, 3), (3, 0)])
        with self.assertRaises(ValueError):
            PairwiseGraphHodge(k_models=4, edges=[(0, 1), (1, 2), (2, 0)])  # vertex 3 isolated
        with self.assertRaises(ValueError):
            PairwiseGraphHodge(k_models=4, edges=[(0, 1), (1, 2), (2, 0), (2, 3)])  # (2,3) is a bridge

    def test_self_healing_calibrators_and_exchangeable_threshold(self) -> None:
        """Verify M9: trace-matching vs Lyddon Fisher eta, exchangeable order statistic, and AR(1)-HAC."""
        rng = np.random.default_rng(99)
        H = np.diag([10.0, 20.0, 15.0])
        g = np.sqrt(H)
        self.assertAlmostEqual(godambe_sandwich_eta(g, H), 1.0, places=5)
        self.assertAlmostEqual(godambe_sandwich_eta(2.0 * g, H), 0.25, places=4)

        # M9 anisotropic check: H = I_2, J = diag(1, 9) -> trace-matching = 1/5, Lyddon = 5/9
        H2 = np.eye(2)
        g2 = np.diag([1.0, 3.0])
        self.assertAlmostEqual(godambe_sandwich_eta(g2, H2, ridge=0.0), 0.2, places=6)
        self.assertAlmostEqual(lyddon_fisher_eta(g2, H2, ridge=0.0), 5.0 / 9.0, places=6)

        # M9 exact exchangeable order statistic: ceil(401 * 0.975) = 391 (1-indexed -> value 391 in 1..400)
        vals = np.arange(1, 401, dtype=np.float64)
        self.assertEqual(exchangeable_order_statistic_threshold(vals, channel_alpha=0.025), 391.0)

        n_datasets, n_obs = 100, 50
        sigma = 0.3
        r_white = rng.normal(0.0, sigma, size=(n_datasets, n_obs))
        tau_white = ar1_prewhitened_hac_inflation(r_white, sigma_obs=sigma)
        self.assertLess(float(np.median(tau_white)), 1.6)

        r_ar1 = np.zeros((n_datasets, n_obs))
        eps = rng.normal(0.0, 2.5 * sigma * np.sqrt(1.0 - 0.75**2), size=(n_datasets, n_obs))
        r_ar1[:, 0] = rng.normal(0.0, 2.5 * sigma, size=n_datasets)
        for t in range(1, n_obs):
            r_ar1[:, t] = 0.75 * r_ar1[:, t - 1] + eps[:, t]
        tau_ar1 = ar1_prewhitened_hac_inflation(r_ar1, sigma_obs=sigma)
        self.assertGreater(float(np.median(tau_ar1)), 15.0)

        s_null = rng.normal(0.0, 1.0, size=(n_datasets, 8))
        cal = CalibratorState(
            summary_mean=np.zeros(8),
            summary_inv_cov=np.eye(8),
            tau_null_thresh=exchangeable_order_statistic_threshold(tau_white, 0.025),
            ood_null_thresh=exchangeable_order_statistic_threshold(np.linalg.norm(s_null, axis=1), 0.025),
        )
        eta_null, _ = null_calibrated_eta(r_white, s_null, cal, sigma_obs=sigma)
        eta_ar1, _ = null_calibrated_eta(r_ar1, s_null, cal, sigma_obs=sigma)
        self.assertEqual(float(np.median(eta_null)), 1.0)
        self.assertLess(float(np.median(eta_ar1)), 0.10)

    def test_sbc_randomized_discrete_mmd_loo_roc(self) -> None:
        """Verify M6 randomized discrete SBC matches exact two-sided KS, plus MMD/LOO/ROC."""
        rng = np.random.default_rng(11)
        theta_true = rng.normal(0.0, 1.0, size=(200, 2))
        draws = rng.normal(0.0, 1.0, size=(200, 100, 2))
        sbc = global_sbc_audit(theta_true, draws, seed=42)
        self.assertGreater(sbc["bonferroni_min_p"], 0.01)
        # Verify manual two-sided KS matches scipy.stats.kstest exactly
        for j in range(2):
            sp_stat = float(kstest(sbc["ranks_u"][:, j], "uniform").statistic)
            self.assertAlmostEqual(sbc["ks_stats"][j], sp_stat, places=12)

        s_ref = rng.normal(0.0, 1.0, size=(100, 6))
        s_ood = rng.normal(3.0, 1.0, size=(20, 6))
        d_id = summary_mmd_score(s_ref, s_ref[:20])
        d_ood = summary_mmd_score(s_ref, s_ood)
        auc = roc_auc_and_recall(
            np.r_[np.zeros(20), np.ones(20)], np.r_[d_id, d_ood], fpr_target=0.2
        )
        self.assertGreater(auc["roc_auc"], 0.95)

        ll = rng.normal(-1.0, 0.2, size=(400, 15))
        loo = psis_loo(ll)
        self.assertTrue(np.isfinite(loo["elpd_loo"]))

    def test_gpu_scripts_share_exact_aegis_abi_and_pass_m5_m10_checks(self) -> None:
        """Verify M5 & M10: GPU scripts parse cleanly, embed exact aegis_abi modules, and enforce stratified splits."""
        import ast
        import base64
        import types
        import zlib

        py_root = Path(__file__).resolve().parent.parent
        pkg_dir = py_root / "aegis_abi"

        for script_name, req_mods in [
            ("bench_gpu_exp1.py", ("diagnostics.py", "calibrator.py", "hodge.py")),
            ("bench_gpu_exp2.py", ("diagnostics.py",)),
        ]:
            src = (py_root / script_name).read_text(encoding="utf-8")
            tree = ast.parse(src, filename=script_name)
            # Extract _EMBEDDED_AEGIS_ABI dict literal directly from AST
            embedded = None
            for node in tree.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_EMBEDDED_AEGIS_ABI":
                    embedded = ast.literal_eval(node.value)
                    break
            self.assertIsNotNone(embedded, f"_EMBEDDED_AEGIS_ABI missing in {script_name}")
            for mod_fname in req_mods:
                self.assertIn(mod_fname, embedded)
                decoded = zlib.decompress(base64.b64decode(embedded[mod_fname]))
                expected = (pkg_dir / mod_fname).read_bytes()
                self.assertEqual(decoded, expected, f"{script_name} fallback drifted from aegis_abi/{mod_fname}")

            # Run M5 dominant-particle and zero-mass counterexamples against unpacked diagnostics
            diag_src = zlib.decompress(base64.b64decode(embedded["diagnostics.py"])).decode("utf-8")
            mod = types.ModuleType("unpacked_diag")
            exec(compile(diag_src, "unpacked_diag.py", "exec"), mod.__dict__)

            lw_dom = np.zeros(4096, dtype=np.float64)
            lw_dom[-1] = 20.0
            c_dom = mod.joint_local_certificate(lw_dom)
            self.assertEqual(c_dom["tier"], 2)
            self.assertTrue(c_dom["escalate"])
            self.assertAlmostEqual(c_dom["raw_ess"], 1.000017, delta=1e-4)

            lw_half = np.r_[np.zeros(10), np.full(10, -np.inf)]
            r_half = mod.psis_log_weights(lw_half)
            self.assertAlmostEqual(r_half["log_z"], -math.log(2.0), places=12)

        # Verify M10 stratified split assertion & Major 2/3/5 invariants in GPU scripts
        exp1_src = (py_root / "bench_gpu_exp1.py").read_text(encoding="utf-8")
        exp2_src = (py_root / "bench_gpu_exp2.py").read_text(encoding="utf-8")
        self.assertIn("np.bincount(l_val_ref, minlength=K_MOD) == 200", exp1_src)
        self.assertIn("np.bincount(l_val_cal, minlength=K_MOD) == 300", exp1_src)
        # Major 2: NO invalid split_rhat applied to SMC particle runs
        self.assertNotIn("split_rhat(runs_np)", exp1_src)
        # Major 3 / R3 Major 2: NO NaN/+inf masking into -inf before certificate, safe HMC refusal propagation in both scripts
        self.assertNotIn("np.where(np.isfinite(lp_new_", exp1_src)
        self.assertIn("run_tier2_hmc_or_refuse(", exp1_src)
        self.assertIn("run_tier2_hmc_or_refuse(", exp2_src)
        self.assertNotIn("fallback_samples=prop_np", exp2_src)
        self.assertIn("sample_glm_prior_np(", exp2_src)
        self.assertIn("route_simulator_only(", exp1_src)
        # Major 5: Hybrid standardization fitted strictly on disjoint val_ref
        self.assertIn("np.mean(h_cyc_ref)", exp1_src)
        self.assertIn("np.mean(mmd_ref_loo)", exp1_src)
        self.assertNotIn("np.mean(h_cyc_cal)", exp1_src)

    def test_caller_hmc_init_zero_mass_and_nonfinite_fallbacks(self) -> None:
        """Major 3: Tier-2 HMC start sampling must never fail on zero-sum or nonfinite weights."""
        rng = np.random.default_rng(2026)
        samples = rng.normal(0.0, 1.0, size=(200, 4))
        fallback = rng.normal(0.0, 2.0, size=(16, 4))

        # 1. All-zero weights (e.g., all -inf log weights) WITH fallback -> ok_fallback_starts
        cert_zero = joint_local_certificate(np.full(200, -np.inf))
        self.assertEqual(cert_zero["tier"], 2)
        init_fb = prepare_tier2_hmc_init(samples, cert_zero["w_smooth"], 8, rng, fallback_samples=fallback)
        self.assertEqual(init_fb["status"], "ok_fallback_starts")
        self.assertEqual(init_fb["source"], "fallback_proposal")
        self.assertEqual(init_fb["init_positions"].shape, (8, 4))
        self.assertTrue(np.all(np.isfinite(init_fb["init_positions"])))
        self.assertTrue(np.all(init_fb["inv_mass"] >= 0.02))

        # 2. All-zero weights WITHOUT fallback -> explicit failed_zero_mass refusal (never crashes!)
        init_fail = prepare_tier2_hmc_init(samples, cert_zero["w_smooth"], 8, rng, fallback_samples=None)
        self.assertEqual(init_fail["status"], "failed_zero_mass")
        self.assertIsNone(init_fail["init_positions"])
        self.assertIsNone(init_fail["inv_mass"])

        # 3. Nonfinite (NaN / +inf) log weights -> cert nonfinite, safe fallback or explicit refusal
        lw_nan = np.zeros(200, dtype=np.float64)
        lw_nan[5] = np.nan
        cert_nan = joint_local_certificate(lw_nan)
        self.assertEqual(cert_nan["status"], "nonfinite")
        init_nan_fb = prepare_tier2_hmc_init(samples, cert_nan["w_smooth"], 8, rng, fallback_samples=fallback)
        self.assertEqual(init_nan_fb["status"], "ok_fallback_starts")
        init_nan_fail = prepare_tier2_hmc_init(samples, np.full(200, np.nan), 8, rng, fallback_samples=None)
        self.assertEqual(init_nan_fail["status"], "failed_zero_mass")

        # 4. Valid positive weights -> weighted_proposal
        w_ok = np.ones(200, dtype=np.float64) / 200.0
        init_ok = prepare_tier2_hmc_init(samples, w_ok, 8, rng, fallback_samples=fallback)
        self.assertEqual(init_ok["status"], "ok")
        self.assertEqual(init_ok["source"], "weighted_proposal")
        self.assertEqual(init_ok["init_positions"].shape, (8, 4))

    def test_simulator_only_return_contract_and_no_nan_masking(self) -> None:
        """Major 3: Simulator-only path exposes log_z_ratio (not raw log_z) and refuses when gated."""
        rng = np.random.default_rng(707)
        samples = rng.normal(0.0, 1.0, size=(1000, 3))

        # Well-behaved prior ratio -> accepted_tier1 with log_z_ratio (NO raw log_z key!)
        lw_good = rng.normal(0.0, 0.25, size=1000)
        res_ok = route_simulator_only(samples, lw_good)
        self.assertEqual(res_ok["status"], "accepted_tier1")
        self.assertTrue(res_ok["accepted"])
        self.assertFalse(res_ok["refused"])
        self.assertIn("log_z_ratio", res_ok)
        self.assertNotIn("log_z", res_ok)
        self.assertIsNotNone(res_ok["weights"])
        self.assertTrue(np.all(np.isfinite(res_ok["mean"])))

        # NaN or +inf prior score passed directly without masking -> refused_tier2_no_likelihood + certified outputs None
        for bad_val in (np.nan, np.inf):
            lw_bad = lw_good.copy()
            lw_bad[0] = bad_val
            res_bad = route_simulator_only(samples, lw_bad)
            self.assertEqual(res_bad["cert_status"], "nonfinite")
            self.assertEqual(res_bad["status"], "refused_tier2_no_likelihood")
            self.assertFalse(res_bad["accepted"])
            self.assertTrue(res_bad["refused"])
            self.assertIsNone(res_bad["weights"])
            self.assertIsNone(res_bad["mean"])
            self.assertIsNone(res_bad["sd"])
            self.assertIsNone(res_bad["samples"])
            self.assertIsNone(res_bad["log_z_ratio"])

        # Extreme overlap collapse (ESS << 15%) -> refused_tier2_no_likelihood, log_z_ratio is None, ungated_weights kept
        lw_col = np.linspace(-80.0, 0.0, 1000)
        res_col = route_simulator_only(samples, lw_col)
        self.assertEqual(res_col["status"], "refused_tier2_no_likelihood")
        self.assertFalse(res_col["accepted"])
        self.assertIsNone(res_col["weights"])
        self.assertIsNone(res_col["mean"])
        self.assertIsNone(res_col["samples"])
        self.assertIsNone(res_col["log_z_ratio"])
        self.assertAlmostEqual(float(np.sum(res_col["ungated_weights"])), 1.0, places=10)

    def test_route_simulator_only_zero_mass_and_positive_mass_nan_samples(self) -> None:
        """Major 2 (R3): Zero-mass NaN draw is excluded cleanly; positive-mass NaN draw refuses cleanly."""
        rng = np.random.default_rng(808)
        pts = np.vstack([rng.normal(1.5, 0.5, size=(99, 3)), np.array([[np.nan, np.nan, np.nan]])])
        lw_zero_nan = np.r_[np.zeros(99, dtype=np.float64), -np.inf]

        res_ok = route_simulator_only(pts, lw_zero_nan)
        self.assertEqual(res_ok["status"], "accepted_tier1")
        self.assertTrue(res_ok["accepted"])
        self.assertFalse(res_ok["refused"])
        self.assertIsNotNone(res_ok["mean"])
        self.assertTrue(np.all(np.isfinite(res_ok["mean"])))
        np.testing.assert_allclose(res_ok["mean"], np.mean(pts[:99], axis=0), rtol=1e-12, atol=1e-12)
        self.assertEqual(res_ok["samples"].shape, (99, 3))
        self.assertTrue(np.all(np.isfinite(res_ok["samples"])))
        self.assertAlmostEqual(res_ok["log_z_ratio"], math.log(99.0 / 100.0), places=12)

        # Positive-weight NaN (or +inf) draw must refuse with status='nonfinite_samples' and None outputs
        for bad_coord in (np.nan, np.inf):
            pts_bad = pts.copy()
            pts_bad[-1, 0] = bad_coord
            lw_all_eq = np.zeros(100, dtype=np.float64)
            res_bad = route_simulator_only(pts_bad, lw_all_eq)
            self.assertEqual(res_bad["status"], "nonfinite_samples")
            self.assertFalse(res_bad["accepted"])
            self.assertTrue(res_bad["refused"])
            self.assertEqual(res_bad["tier"], 2)
            self.assertIsNone(res_bad["mean"])
            self.assertIsNone(res_bad["sd"])
            self.assertIsNone(res_bad["samples"])
            self.assertIsNone(res_bad["weights"])
            self.assertIsNone(res_bad["log_z_ratio"])

    def test_psis_loo_zero_total_mass_refusal_no_warnings(self) -> None:
        """Major 2 (R3): psis_loo guards zero total mass cleanly without divide warnings or NaN SE."""
        import warnings

        rng = np.random.default_rng(909)
        ll = rng.normal(-1.0, 0.2, size=(100, 12))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loo_zero = psis_loo(ll, sample_weights=np.zeros(100, dtype=np.float64))
            loo_nan = psis_loo(ll, sample_weights=np.full(100, np.nan, dtype=np.float64))
        self.assertEqual(len(caught), 0, f"Unexpected warnings: {[str(w.message) for w in caught]}")
        for res in (loo_zero, loo_nan):
            self.assertEqual(res["status"], "zero_mass")
            self.assertIsNone(res["elpd"])
            self.assertIsNone(res["se"])
            self.assertIsNone(res["elpd_loo"])
            self.assertIsNone(res["se_elpd_loo"])

        # Valid call still returns status='ok' with finite elpd and se
        loo_ok = psis_loo(ll)
        self.assertEqual(loo_ok["status"], "ok")
        self.assertTrue(np.isfinite(loo_ok["elpd"]))
        self.assertTrue(np.isfinite(loo_ok["se"]))

    def test_caller_refusal_propagation_helper_task1_and_exp2(self) -> None:
        """Major 2 (R3): run_tier2_hmc_or_refuse never invokes HMC on failed_zero_mass and uses fresh fallback."""
        rng = np.random.default_rng(1010)
        bad_cloud = np.full((64, 4), np.nan, dtype=np.float64)
        zero_w = np.zeros(64, dtype=np.float64)
        fresh_fb = rng.normal(0.0, 1.0, size=(16, 4))

        # 1. Nonfinite cloud with NO valid fallback -> failed_zero_mass, runner NEVER called, escalated=False
        calls = {"n": 0}

        def _fake_hmc(p0: np.ndarray, im: np.ndarray) -> np.ndarray:
            calls["n"] += 1
            return p0

        esc_ref = run_tier2_hmc_or_refuse(bad_cloud, zero_w, 8, rng, _fake_hmc, fallback_samples=None)
        self.assertEqual(calls["n"], 0)
        self.assertEqual(esc_ref["status"], "failed_zero_mass")
        self.assertEqual(esc_ref["init_status"], "failed_zero_mass")
        self.assertFalse(esc_ref["escalated"])
        self.assertTrue(esc_ref["refused"])
        self.assertIsNone(esc_ref["hmc_output"])

        # Same if a buggy caller passed bad_cloud as fallback (nonfinite fallback rejected)
        esc_bad_fb = run_tier2_hmc_or_refuse(bad_cloud, zero_w, 8, rng, _fake_hmc, fallback_samples=bad_cloud)
        self.assertEqual(calls["n"], 0)
        self.assertEqual(esc_bad_fb["status"], "failed_zero_mass")
        self.assertFalse(esc_bad_fb["escalated"])
        self.assertTrue(esc_bad_fb["refused"])

        # 2. Nonfinite cloud WITH fresh finite prior fallback -> ok_fallback_starts, runner called with finite starts
        esc_fb = run_tier2_hmc_or_refuse(bad_cloud, zero_w, 8, rng, _fake_hmc, fallback_samples=fresh_fb)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(esc_fb["status"], "ok_fallback_starts")
        self.assertTrue(esc_fb["escalated"])
        self.assertFalse(esc_fb["refused"])
        self.assertTrue(np.all(np.isfinite(esc_fb["hmc_output"])))

        # Minor 7 check: 9 equal finite log weights trigger insufficient_finite BEFORE constant_weights -> Tier 2
        cert_9 = joint_local_certificate(np.zeros(9, dtype=np.float64))
        self.assertEqual(cert_9["status"], "insufficient_finite")
        self.assertEqual(cert_9["tier"], 2)
        self.assertTrue(cert_9["escalate"])

    def test_summary_mmd_loo_matches_reference_fitted_leave_one_out(self) -> None:
        """Major 5 / Minor 4: Leave-one-out MMD with fixed reference-fitted kernel matches manual calculation."""
        rng = np.random.default_rng(515)
        s_ref = rng.normal(0.0, 1.0, size=(30, 5))
        loo = summary_mmd_loo_on_ref(s_ref)
        self.assertEqual(loo.shape, (30,))
        self.assertTrue(np.all(np.isfinite(loo)))

        # Cross-check point 0 against explicit manual off-diagonal leave-one-out computation
        mu = np.mean(s_ref, axis=0, keepdims=True)
        sd = np.std(s_ref, axis=0, keepdims=True) + 1e-6
        r = (s_ref - mu) / sd
        d_rr = np.maximum(np.sum((r[:, None, :] - r[None, :, :]) ** 2, axis=-1), 0.0)
        base = max(float(np.median(d_rr)), 1e-3)
        manual_0 = 0.0
        for mult in (0.5, 1.0, 2.0, 4.0):
            k = np.exp(-d_rr / (2.0 * base * mult))
            k_sub = k[1:, 1:]
            term_rr = (np.sum(k_sub) - 29.0) / (29.0 * 28.0)
            term_qr = np.mean(k[0, 1:])
            manual_0 += 1.0 + term_rr - 2.0 * term_qr
        manual_0 /= 4.0
        self.assertAlmostEqual(float(loo[0]), float(manual_0), places=12)

    def test_all_refused_and_zero_mass_loo_summary_exports_cleanly(self) -> None:
        """Round 4 Major 2: Zero-mass LOO and all-refused Task 1 / Task 2A / Exp 2 summaries export cleanly."""
        import json as _json

        def _fmt_opt(val, spec: str = ".4f") -> str:
            return format(val, spec) if (val is not None and np.isfinite(val)) else "None"

        def _safe_loo_pair_stats(rows):
            pairs = [
                (float(r["gt_elpd_loo"]), float(r["aegis_elpd_loo"]))
                for r in rows
                if r.get("gt_elpd_loo") is not None
                and r.get("aegis_elpd_loo") is not None
                and np.isfinite(r["gt_elpd_loo"])
                and np.isfinite(r["aegis_elpd_loo"])
            ]
            n_pairs = len(pairs)
            if n_pairs == 0:
                return None, None, 0
            gt_v = np.asarray([p[0] for p in pairs], dtype=np.float64)
            ae_v = np.asarray([p[1] for p in pairs], dtype=np.float64)
            mae = float(np.mean(np.abs(gt_v - ae_v)))
            corr = float(np.corrcoef(gt_v, ae_v)[0, 1]) if n_pairs >= 2 and np.std(gt_v) > 0 and np.std(ae_v) > 0 else None
            return corr, mae, n_pairs

        # 1. Task 2A zero-mass LOO produces None without crashing pair correlation/MAE
        ll_mat = np.zeros((20, 5), dtype=np.float64)
        zero_loo = psis_loo(ll_mat, sample_weights=np.zeros(20, dtype=np.float64))
        self.assertEqual(zero_loo["status"], "zero_mass")
        self.assertIsNone(zero_loo["elpd_loo"])
        rows_2a = [
            {"gt_elpd_loo": -10.0, "aegis_elpd_loo": zero_loo["elpd_loo"]},
            {"gt_elpd_loo": -12.0, "aegis_elpd_loo": -12.1},
            {"gt_elpd_loo": -15.0, "aegis_elpd_loo": -15.2},
        ]
        r_2a, mae_2a, n_2a = _safe_loo_pair_stats(rows_2a)
        self.assertEqual(n_2a, 2)
        self.assertIsNotNone(r_2a)
        self.assertAlmostEqual(mae_2a, 0.15, places=12)

        # 2. All-refused Task 1 / Exp 2 group formats cleanly and round-trips strict JSON
        edit_rows = [{"id": "e_ref", "refused_count": 5, "aegis_mean_rmse": None}]
        mean_rmse = (
            float(np.mean([r["aegis_mean_rmse"] for r in edit_rows if r["aegis_mean_rmse"] is not None]))
            if any(r["aegis_mean_rmse"] is not None for r in edit_rows)
            else None
        )
        self.assertIsNone(mean_rmse)
        self.assertEqual(_fmt_opt(edit_rows[0]["aegis_mean_rmse"]), "None")
        payload = _json.dumps({"edits": edit_rows, "mean_aegis_rmse": mean_rmse}, allow_nan=False)
        self.assertIn('"aegis_mean_rmse": null', payload)

        # 3. Verify both GPU scripts contain the safe formatting & pair-LOO helpers cleanly
        py_root = Path(__file__).resolve().parent.parent
        exp1_src = (py_root / "bench_gpu_exp1.py").read_text(encoding="utf-8")
        exp2_src = (py_root / "bench_gpu_exp2.py").read_text(encoding="utf-8")
        self.assertIn("def _safe_loo_pair_stats", exp1_src)
        self.assertIn('"aegis_refused_count": refused_2a_cnt', exp1_src)
        self.assertIn('"loo_n_complete": loo_n_2a', exp1_src)
        self.assertIn("def _fmt_opt", exp1_src)
        self.assertIn("LOO r={_fmt_opt(loo_r_2a)}", exp1_src)
        self.assertIn("MDN LOO r={_fmt_opt(loo_r_2b)}", exp1_src)
        self.assertIn("Aegis Pol W1={_fmt_opt(t2_summary['setting_2a']['aegis_polished_mean_w1'])}", exp1_src)
        self.assertIn("def _fmt_opt", exp2_src)
        self.assertIn('"refused_total_count":', exp2_src)

    def test_sparse_2connected_graph_and_sherman_morrison_loeo_blame(self) -> None:
        from aegis_abi.hodge import build_sparse_2connected_graph

        rng = np.random.default_rng(110)
        K = 12
        pts = rng.normal(0.0, 1.0, size=(K, 3))
        cost = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        edges, tree_idx, cycles = build_sparse_2connected_graph(
            cost, extra_chords_ratio=0.65, ensure_identifiable=True
        )
        self.assertEqual(len(tree_idx), K - 1)
        self.assertLess(len(edges), K * (K - 1) // 2)
        self.assertGreaterEqual(len(cycles), 2)

        g = PairwiseGraphHodge(k_models=K, edges=edges, allow_bridges=False)
        self.assertTrue(g.is_two_edge_connected)
        self.assertTrue(g.is_single_edge_identifiable)

        # Unweighted Sherman-Morrison LOEO blame^2 must equal 1-sparse matched filter S_e identically
        r_clean = g.exact_log_bfs(rng.normal(0.0, 2.0, size=(10, K)))
        r_cor = r_clean.copy()
        r_cor[:, 3] += 4.5
        _, mf_scores = g.localize_single_edge_fault(r_cor)
        sm_diag = g.sherman_morrison_loeo_blame(r_cor, var_hat=None)
        np.testing.assert_allclose(sm_diag["blame_scores"] ** 2, mf_scores, atol=1e-10)
        self.assertTrue(np.all(sm_diag["pred_edge"] == 3))

        # Heteroscedastic variances: exact single-edge fault recovery on every edge
        var_hat = rng.uniform(0.2, 2.5, size=g.n_edges)
        for e_idx in range(g.n_edges):
            r_fault = r_clean[:1].copy()
            r_fault[0, e_idx] += 6.0 * np.sqrt(var_hat[e_idx])
            diag = g.sherman_morrison_loeo_blame(r_fault, var_hat=var_hat)
            self.assertEqual(int(diag["pred_edge"][0]), e_idx)

    def test_anchored_hodge_closes_coherent_gradient_kernel(self) -> None:
        from aegis_abi.hodge import AnchoredPairwiseGraphHodge

        rng = np.random.default_rng(2026)
        K = 5
        anc = AnchoredPairwiseGraphHodge(k_models=K, anchor_weight=1.0)
        s_true = rng.normal(0.0, 1.5, size=(16, K))
        s_anc_true = rng.normal(0.0, 1.0, size=(16, 1))
        r_cand = anc.cand_graph.exact_log_bfs(s_true)
        r_anc = s_true - s_anc_true

        # Clean exact potentials yield zero anchored holonomy
        clean_out = anc.project_and_holonomy(r_cand, r_anc)
        np.testing.assert_allclose(clean_out["h_anc"], 0.0, atol=1e-12)

        # Coherent candidate shift delta_r = B b is invisible to unanchored H(y) but detected by H_anc(y)
        b = np.array([5.0, 0.0, 0.0, 0.0, 0.0])
        delta_cand = (anc.cand_graph.B @ b)[None, :]
        h_unanc = anc.cand_graph.cycle_holonomy(r_cand + delta_cand)
        np.testing.assert_allclose(h_unanc, 0.0, atol=1e-12)

        shifted_out = anc.project_and_holonomy(r_cand + delta_cand, r_anc)
        expected_h = anc.theoretical_coherent_shift_holonomy(b)
        # On K_5 with w_0 = 1: ||B b||_2^2 / (K + 1) = 100 / 6
        self.assertAlmostEqual(expected_h, np.sqrt(100.0 / 6.0), places=12)
        np.testing.assert_allclose(shifted_out["h_anc"], expected_h, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
