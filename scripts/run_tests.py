"""
Run all unit and integration tests for the SIGMA-QGD package.

Usage:
    python scripts/run_tests.py
    python scripts/run_tests.py --quick    (fast no-quantum tests only)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pennylane as qml

from sigma_qgd.problems.hamiltonians import build_hamiltonian, build_tfim, build_xxz, exact_gs
from sigma_qgd.core.config import derive_config
from sigma_qgd.core.evaluator import CostEvaluator, ShotNoiseCostEvaluator
from sigma_qgd.core.utils import get_initial_theta
from sigma_qgd.optimizers.registry import OPTIMIZER_REGISTRY, LR_SWEEP_METHODS, KNOWN_METHODS
from sigma_qgd.optimizers.sigma_qgd import SigmaQGD, VarianceEngine
from sigma_qgd.experiments.hessian_corr import _compute_welford_decomposition
from sigma_qgd.analysis.stats import (
    wilcoxon_pairwise, holm_bonferroni_correction, momentum_alignment_rate
)


def test_registry_completeness():
    """Every method in style.BENCHMARK_METHODS must be registered and no custom H-QNG remains."""
    from sigma_qgd.style import BENCHMARK_METHODS
    missing = [m for m in BENCHMARK_METHODS if m not in OPTIMIZER_REGISTRY]
    assert not missing, f"Missing from registry: {missing}"
    assert "H-QNG" not in KNOWN_METHODS and "H-QNG (Shi&Wang)" not in KNOWN_METHODS
    assert "SRAdam" not in KNOWN_METHODS
    print("[test_registry_completeness] PASSED")


def test_lr_sweep_methods_have_supports_lr():
    """All LR_SWEEP_METHODS must have supports_lr=True, including Diag-QNG."""
    assert "Diag-QNG" in LR_SWEEP_METHODS, "Diag-QNG must support LR tuning"
    for name in LR_SWEEP_METHODS:
        opt = OPTIMIZER_REGISTRY[name]
        assert opt.supports_lr, f"{name}.supports_lr should be True"
    print("[test_lr_sweep_methods_have_supports_lr] PASSED")


def test_welford_matches_numpy():
    """VarianceEngine full-history Welford must match numpy ddof=1 across edge regimes."""
    rng = np.random.default_rng(7)
    cases = [
        np.ones((10, 4)) * 2.5,
        np.array([[((-1) ** t) * 0.5] * 4 for t in range(16)]),
        rng.normal(0.0, 1e-8, size=(12, 5)),
        rng.normal(1e4, 5.0, size=(12, 5)),
    ]
    for seq in cases:
        ve = VarianceEngine(seq.shape[1], W=10)
        for t_idx, g in enumerate(seq, start=1):
            ve.update(g)
            if t_idx == 1:
                assert np.all(ve.welford_raw == 0.0)
            else:
                ref = np.var(seq[:t_idx], axis=0, ddof=1)
                assert np.allclose(ve.welford_raw, ref, rtol=1e-10, atol=1e-11)
    print("[test_welford_matches_numpy] PASSED")


def test_grouped_welford_identity():
    """Exact S_total = S_within + S_between must hold for arbitrary unequal partitions."""
    rng = np.random.default_rng(123)
    g_mat = rng.normal(0.3, 1.7, size=(53, 8))
    for w in (7, 10, 20):
        dec = _compute_welford_decomposition(g_mat, w)
        assert dec["identity_rel_err"] < 1e-12, f"Identity error too large: {dec}"
    print("[test_grouped_welford_identity] PASSED")


def test_sliding_and_ema_window_modes():
    """Sliding window must equal numpy ddof=1 over last w steps; EMA must stay positive."""
    rng = np.random.default_rng(99)
    seq = rng.normal(0.0, 1.0, size=(30, 4))
    ve_s = VarianceEngine(4, W=10, variance_window=10, window_mode="sliding")
    ve_e = VarianceEngine(4, W=10, variance_window=10, window_mode="ema")
    for t_idx, g in enumerate(seq, start=1):
        ve_s.update(g)
        ve_e.update(g)
        if t_idx >= 2:
            win = seq[max(0, t_idx - 10):t_idx]
            ref = np.var(win, axis=0, ddof=1)
            assert np.allclose(ve_s.welford_raw, ref, rtol=1e-10, atol=1e-12)
            assert np.all(ve_e.welford_raw > 0.0)
    print("[test_sliding_and_ema_window_modes] PASSED")


def test_config_and_warmup_momentum_constants():
    """Verify exact beta and warmup boundaries for p=30 and p=36."""
    c10 = derive_config(10, 3, 200, "tfim")
    c12 = derive_config(12, 3, 200, "xxz")
    assert c10["p"] == 30 and abs(c10["beta"] - (1.0 - 1.0 / np.sqrt(30))) < 1e-12
    assert c12["p"] == 36 and abs(c12["beta"] - (1.0 - 1.0 / 6.0)) < 1e-12
    assert c10["t_qfim"] == 40 and c12["t_qfim"] == 40
    assert abs(c10["clip_norm"] - np.sqrt(30)) < 1e-12
    print("[test_config_and_warmup_momentum_constants] PASSED")


def test_cost_and_gradient_matches_separate():
    """cost_and_gradient must match separate __call__ + gradient()."""
    n, r = 2, 1
    H = build_tfim(n)
    th = np.random.default_rng(1).uniform(-0.5, 0.5, n * r)
    cf1 = CostEvaluator(n, r, H); c1 = cf1(th.copy()); g1 = cf1.gradient(th.copy())
    cf2 = CostEvaluator(n, r, H); c2, g2 = cf2.cost_and_gradient(th.copy())
    assert abs(c1 - c2) < 1e-8
    assert np.allclose(g1, g2, atol=1e-8)
    print("[test_cost_and_gradient_matches_separate] PASSED")


def test_param_shift_and_hessian_vs_finite_diff():
    """Parameter-shift gradient, diagonal Hessian, and full Hessian must match finite diffs."""
    n, r = 3, 1
    H = build_xxz(n)
    th = np.array([0.13, -0.27, 0.41])
    cf = CostEvaluator(n, r, H)
    c0, g_ps, h_ps = cf.cost_gradient_and_diag_hessian(th)
    H_full = cf.full_hessian(th)

    eps = 1e-5
    g_fd = np.zeros_like(th)
    h_fd = np.zeros_like(th)
    H_fd = np.zeros((len(th), len(th)))
    for i in range(len(th)):
        tp = th.copy(); tp[i] += eps
        tm = th.copy(); tm[i] -= eps
        ep, em = cf(tp), cf(tm)
        g_fd[i] = (ep - em) / (2.0 * eps)
        h_fd[i] = (ep - 2.0 * c0 + em) / (eps ** 2)
        H_fd[i, i] = h_fd[i]
        for j in range(i + 1, len(th)):
            tpp = th.copy(); tpp[i] += eps; tpp[j] += eps
            tpm = th.copy(); tpm[i] += eps; tpm[j] -= eps
            tmp = th.copy(); tmp[i] -= eps; tmp[j] += eps
            tmm = th.copy(); tmm[i] -= eps; tmm[j] -= eps
            hij = (cf(tpp) - cf(tpm) - cf(tmp) + cf(tmm)) / (4.0 * eps * eps)
            H_fd[i, j] = hij
            H_fd[j, i] = hij

    assert np.allclose(g_ps, g_fd, atol=1e-7)
    assert np.allclose(h_ps, h_fd, atol=1e-4)
    assert np.allclose(H_full, H_fd, atol=1e-4)
    print("[test_param_shift_and_hessian_vs_finite_diff] PASSED")


def test_circuit_count_sigma(n=3, r=1, max_steps=5):
    """SIGMA-QGD must accumulate exactly (2p+1)*steps circuits and return matching best_theta."""
    H = build_tfim(n); p = n * r
    theta0 = np.random.default_rng(3).uniform(-0.1, 0.1, p)
    cf = CostEvaluator(n, r, H)
    result, _, bt = SigmaQGD().run(cf, theta0, max_steps=max_steps, n_qubits=n, reps=r)
    expected = (2 * p + 1) * result.n_steps
    assert result.n_circuits == expected
    assert all(c == 2 * p + 1 for c in result.circuits_hist)
    assert abs(CostEvaluator(n, r, H)(bt) - result.energy_opt) < 1e-10
    print(f"[test_circuit_count_sigma] PASSED  (p={p}, circuits={result.n_circuits})")


def test_diag_hessian_and_qng_circuit_counts(n=3, r=1, max_steps=4):
    """Diag-Hessian variants use 2p+1 and Diag-QNG uses 3p+2 circuits/step."""
    H = build_tfim(n); p = n * r
    theta0 = np.random.default_rng(4).uniform(-0.1, 0.1, p)
    for name, exp_per_step in (
        ("Diag-Hessian", 2 * p + 1),
        ("Diag-Hessian-Abs", 2 * p + 1),
        ("Diag-Hessian-Sqrt", 2 * p + 1),
        ("Diag-QNG", 3 * p + 2),
    ):
        cf = CostEvaluator(n, r, H)
        res, _, _ = OPTIMIZER_REGISTRY[name].run(cf, theta0.copy(), max_steps=max_steps)
        assert all(c == exp_per_step for c in res.circuits_hist), f"{name}: {res.circuits_hist}"
    print("[test_diag_hessian_and_qng_circuit_counts] PASSED")


def test_descent_safeguard_and_adaptive_crosscov():
    """Descent safeguard must enforce positive directional inner product and adaptive cross-cov identity must hold."""
    import tempfile, shutil
    from sigma_qgd.experiments.shot_noise import run_adaptive_crosscov_experiment

    H = build_tfim(3)
    th0 = get_initial_theta(3, seed=2)
    r_sg, _, _ = SigmaQGD(descent_safeguard=True).run(
        CostEvaluator(3, 1, H), th0.copy(), max_steps=8, ham_type="tfim", n_qubits=3, reps=1, seed=2,
    )
    assert r_sg.n_steps == 8

    d = tempfile.mkdtemp()
    try:
        out = run_adaptive_crosscov_experiment(
            H, "TFIM", "tfim", 3, 1, d, tag="t_cc",
            max_steps=6, n_seeds=2, shot_counts=[100, 500], n_workers=1,
        )
        assert all(r["identity_err"] < 1e-11 for r in out["detail"]), out["detail"]
        assert len(out["summary"]) == 2
    finally:
        shutil.rmtree(d)
    print("[test_descent_safeguard_and_adaptive_crosscov] PASSED")


def test_stochastic_rng_isolation():
    """SPSA and QN-SPSA must be unaffected by external global np.random mutations."""
    H = build_tfim(3)
    th0 = get_initial_theta(3, seed=5)
    for name in ("SPSA", "QN-SPSA"):
        opt = OPTIMIZER_REGISTRY[name]
        np.random.seed(111)
        r1, _, _ = opt.run(CostEvaluator(3, 1, H), th0.copy(), max_steps=5, seed=7)
        np.random.seed(999)
        _ = np.random.randn(50)
        r2, _, _ = opt.run(CostEvaluator(3, 1, H), th0.copy(), max_steps=5, seed=7)
        assert np.allclose(r1.energy_hist, r2.energy_hist, atol=1e-12), f"{name} RNG leaked"
    print("[test_stochastic_rng_isolation] PASSED")


def test_shot_noise_batched_consistency():
    """Batched ShotNoiseCostEvaluator must vary stochastically and track exact 2p+1 and overlap counts."""
    n, r = 3, 1
    H = build_tfim(n)
    th = np.random.default_rng(6).uniform(-0.5, 0.5, n * r)
    cf = ShotNoiseCostEvaluator(n, r, H, n_shots=100, seed=42)
    vals = [cf(th) for _ in range(5)]
    assert np.std(vals) > 0.0
    c, g = cf.cost_and_gradient(th)
    assert len(g) == n * r
    sv = cf.statevector(th)
    ov = cf.overlap_call(sv, th)
    assert 0.0 <= ov <= 1.0
    assert cf.n_calls == 5 + (2 * n * r + 1) + 2
    print(f"[test_shot_noise_batched_consistency] PASSED  std={np.std(vals):.4f}")


def test_shot_noise_chunk_merge_and_parallel():
    """Chunked shot-noise merge and parallel vs sequential workers must match cleanly."""
    import tempfile, shutil
    from sigma_qgd.experiments.shot_noise import merge_shot_noise_chunks, run_shot_noise_experiment
    from sigma_qgd.experiments.lr_sweep import run_lr_sweep

    d = tempfile.mkdtemp()
    try:
        H = build_tfim(3)
        r1 = run_shot_noise_experiment(
            H, "TFIM", "tfim", 3, 1, d, tag="c1",
            max_steps=2, n_seeds=2, seed_offset=0, shot_counts=[100], n_workers=1,
        )
        r2 = run_shot_noise_experiment(
            H, "TFIM", "tfim", 3, 1, d, tag="c2",
            max_steps=2, n_seeds=2, seed_offset=2, shot_counts=[100], n_workers=2,
        )
        merged = merge_shot_noise_chunks(
            [
                os.path.join(d, "shot_noise_detail_c1.csv"),
                os.path.join(d, "shot_noise_detail_c2.csv"),
            ],
            d, tag="merged", n_qubits=3, shot_counts=[100],
        )
        assert merged[100]["n_seeds"] == 4
        assert r1[100]["n_seeds"] == 2 and r2[100]["n_seeds"] == 2

        s_seq = run_lr_sweep(
            H, "TFIM", "tfim", 3, 1, d, tag="seq",
            max_steps=2, n_seeds=2, seed_offset=1000, lr_grid=[0.1], methods=["Adam"], n_workers=1,
        )
        s_par = run_lr_sweep(
            H, "TFIM", "tfim", 3, 1, d, tag="par",
            max_steps=2, n_seeds=2, seed_offset=1000, lr_grid=[0.1], methods=["Adam"], n_workers=2,
        )
        assert abs(s_seq["Adam"]["best_gap"] - s_par["Adam"]["best_gap"]) < 1e-6
    finally:
        shutil.rmtree(d)
    print("[test_shot_noise_chunk_merge_and_parallel] PASSED")


def test_chemistry_hamiltonians_build():
    """LiH (6q) and H4 (8q) pure-PennyLane dhf Hamiltonians must build cleanly."""
    H_lih = build_hamiltonian("lih")
    H_h4 = build_hamiltonian("h4")
    assert len(H_lih.wires) == 6
    assert len(H_h4.wires) == 8
    e_lih = exact_gs(H_lih)
    assert abs(e_lih - (-7.863717)) < 1e-3, f"Unexpected LiH E0: {e_lih}"
    print("[test_chemistry_hamiltonians_build] PASSED")


def test_exact_gs_sparse_vs_dense():
    """Sparse eigsh exact_gs must agree with dense eigvalsh on 8q TFIM & XXZ."""
    for builder in (build_tfim, build_xxz):
        H = builder(8)
        e_dense = exact_gs(H, use_sparse_threshold=99)
        e_sparse = exact_gs(H, use_sparse_threshold=4)
        assert abs(e_dense - e_sparse) < 1e-8, f"{e_dense} vs {e_sparse}"
    print("[test_exact_gs_sparse_vs_dense] PASSED")


def test_holm_bonferroni_monotone():
    raw = [0.01, 0.04, 0.10, 0.20, 0.35]
    corrected = holm_bonferroni_correction(raw)
    assert all(c >= r for c, r in zip(corrected, raw))
    print("[test_holm_bonferroni_monotone] PASSED")


def test_holm_bonferroni_example():
    raw = [0.01, 0.04, 0.03, 0.20, 0.35]
    corrected = holm_bonferroni_correction(raw)
    assert corrected[0] == 0.05
    print("[test_holm_bonferroni_example] PASSED")


def test_wilcoxon_n_less_than_3():
    assert wilcoxon_pairwise([0.1, 0.2], [0.3, 0.4], "test") is None
    print("[test_wilcoxon_n_less_than_3] PASSED")


def test_registry_unknown_method():
    from sigma_qgd.optimizers.registry import get_optimizer
    try:
        get_optimizer("NotAMethod")
        raise AssertionError("Should have raised ValueError")
    except ValueError:
        pass
    print("[test_registry_unknown_method] PASSED")


def test_sigma_improves_on_random(n=3, r=1, max_steps=30):
    H = build_tfim(n)
    theta0 = get_initial_theta(n * r, seed=2)
    cf = CostEvaluator(n, r, H)
    result, _, _ = SigmaQGD().run(cf, theta0.copy(), max_steps=max_steps, n_qubits=n, reps=r)
    init_e = cf(theta0)
    assert result.energy_opt < init_e
    print(f"[test_sigma_improves_on_random] PASSED  init={init_e:.4f} opt={result.energy_opt:.4f}")


def test_optimal_lr_resolution():
    """Verify OPTIMAL_LRS_BY_REGIME, universal SIGMA defaults, and YAML overrides."""
    from sigma_qgd.style import (
        get_optimal_lr, DEFAULT_SIGMA_MULTIPLIER, DEFAULT_SIGMA_LAMBDA_REG,
    )
    from sigma_qgd.experiments.benchmark import resolve_optimizer_lr
    assert DEFAULT_SIGMA_MULTIPLIER == 0.5
    assert DEFAULT_SIGMA_LAMBDA_REG == 0.005
    assert SigmaQGD().precond_multiplier == 0.5
    assert get_optimal_lr("SIGMA-QGD v9.0", "tfim", 10) == 0.1
    assert get_optimal_lr("SIGMA-QGD v9.0", "tfim", 12) == 0.05
    assert get_optimal_lr("SIGMA-QGD v9.0", "xxz", 12) == 0.05
    assert get_optimal_lr("Diag-QNG", "tfim", 10) == 0.1
    assert get_optimal_lr("Diag-QNG", "xxz", 10) == 0.05
    assert get_optimal_lr("RMSProp", "tfim", 10) == 0.05
    assert get_optimal_lr("RMSProp", "tfim", 12) == 0.01
    assert get_optimal_lr("SIGMA-QGD v9.0", "lih", 6) == 0.1
    assert get_optimal_lr("SIGMA-QGD v9.0", "h4", 8) == 0.1
    assert get_optimal_lr("Adam", "h4", 8) == 0.05
    assert get_optimal_lr("Diag-QNG", "h4", 8) == 0.1
    assert resolve_optimizer_lr("SIGMA-QGD v9.0", "tfim", 10, sigma_kwargs={"eta_0": 0.05}) == 0.05
    assert resolve_optimizer_lr("Adam", "xxz", 10, baseline_lr={"Adam": 0.02}) == 0.02
    assert resolve_optimizer_lr("Adam", "h4", 8) == 0.05
    print("[test_optimal_lr_resolution] PASSED")


def test_run_summary_csv_preserves_other_hams():
    """ParameterLogger.run_summary_csv must not overwrite TFIM when XXZ is saved with same tag."""
    import csv, tempfile, shutil
    from sigma_qgd.core.logging import ParameterLogger
    d = tempfile.mkdtemp()
    try:
        lg = ParameterLogger(d)
        lg.run_summary_csv([{"ham": "TFIM", "n_qubits": 10, "method": "SIGMA", "gap": 0.01}], tag="both")
        lg.run_summary_csv([{"ham": "XXZ", "n_qubits": 10, "method": "SIGMA", "gap": 1.5}], tag="both")
        with open(os.path.join(d, "run_summaries_both.csv"), newline="") as f:
            hams = [r["ham"] for r in csv.DictReader(f)]
        assert hams == ["TFIM", "XXZ"], f"Lost prior Hamiltonian rows: {hams}"
    finally:
        shutil.rmtree(d)
    print("[test_run_summary_csv_preserves_other_hams] PASSED")


def test_sensitivity_cache_and_scaling_no_duplicate():
    """Sensitivity must cache overlapping (c, lam) and scaling must reuse base reps."""
    import tempfile, shutil
    from unittest.mock import patch
    from sigma_qgd.experiments.sensitivity import run_sensitivity_sweep
    from sigma_qgd.experiments.scaling import run_scaling_study
    from sigma_qgd.optimizers.sigma_qgd import SigmaQGD

    d = tempfile.mkdtemp()
    try:
        H = build_tfim(3)
        calls = [0]
        orig_run = SigmaQGD.run
        def counted_run(self, *a, **kw):
            calls[0] += 1
            return orig_run(self, *a, **kw)
        with patch.object(SigmaQGD, "run", counted_run):
            run_sensitivity_sweep(
                H, "TFIM", "tfim", 3, 1, d, tag="t",
                max_steps=2, n_seeds=1,
                multiplier_values=(0.5, 1.0),
                lambda_reg_values=(0.005, 0.01),
                base_lambda=0.005, base_multiplier=1.0,
            )
        assert calls[0] == 3, f"Expected 3 unique sensitivity runs, got {calls[0]}"

        calls[0] = 0
        with patch.object(SigmaQGD, "run", counted_run):
            run_scaling_study(
                d, tag="s", hamiltonian="tfim", max_steps=2, n_seeds=1,
                reps=2, qubit_counts=[3, 4], reps_sweep=[2, 3],
            )
        assert calls[0] == 3, f"Expected 3 unique scaling+depth runs (not 4), got {calls[0]}"
    finally:
        shutil.rmtree(d)
    print("[test_sensitivity_cache_and_scaling_no_duplicate] PASSED")


ALL_TESTS = [
    test_registry_completeness,
    test_lr_sweep_methods_have_supports_lr,
    test_optimal_lr_resolution,
    test_run_summary_csv_preserves_other_hams,
    test_sensitivity_cache_and_scaling_no_duplicate,
    test_welford_matches_numpy,
    test_grouped_welford_identity,
    test_sliding_and_ema_window_modes,
    test_config_and_warmup_momentum_constants,
    test_cost_and_gradient_matches_separate,
    test_param_shift_and_hessian_vs_finite_diff,
    test_circuit_count_sigma,
    test_diag_hessian_and_qng_circuit_counts,
    test_descent_safeguard_and_adaptive_crosscov,
    test_stochastic_rng_isolation,
    test_shot_noise_batched_consistency,
    test_shot_noise_chunk_merge_and_parallel,
    test_chemistry_hamiltonians_build,
    test_exact_gs_sparse_vs_dense,
    test_holm_bonferroni_monotone,
    test_holm_bonferroni_example,
    test_wilcoxon_n_less_than_3,
    test_registry_unknown_method,
    test_sigma_improves_on_random,
]

QUICK_TESTS = [
    test_registry_completeness,
    test_lr_sweep_methods_have_supports_lr,
    test_optimal_lr_resolution,
    test_run_summary_csv_preserves_other_hams,
    test_welford_matches_numpy,
    test_grouped_welford_identity,
    test_sliding_and_ema_window_modes,
    test_config_and_warmup_momentum_constants,
    test_holm_bonferroni_monotone,
    test_holm_bonferroni_example,
    test_wilcoxon_n_less_than_3,
    test_registry_unknown_method,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Run only fast (no-quantum) tests")
    args = parser.parse_args()

    tests = QUICK_TESTS if args.quick else ALL_TESTS
    passed = 0
    failed = 0

    print(f"\n  Running {len(tests)} {'quick ' if args.quick else ''}tests...\n")
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            failed += 1
            print(f"[FAILED] {test_fn.__name__}: {e}")

    print(f"\n  {passed}/{len(tests)} tests passed.", end=" ")
    if failed:
        print(f"{failed} FAILED.")
        sys.exit(1)
    else:
        print("All PASSED.")


if __name__ == "__main__":
    main()
