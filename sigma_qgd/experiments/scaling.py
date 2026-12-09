"""
System size and ansatz depth scaling study across qubit counts (TFIM & XXZ).
"""

from __future__ import annotations

import csv
import os
from typing import List, Optional

import numpy as np

try:
    from ..core.evaluator import CostEvaluator
    from ..core.utils import get_initial_theta
    from ..optimizers.sigma_qgd import SigmaQGD
    from ..optimizers.adam_family import Adam
    from ..problems.hamiltonians import build_tfim, build_xxz, exact_gs
    from ..analysis.stats import wilcoxon_pairwise, effect_size_summary
    from ..style import get_optimal_lr, DEFAULT_SIGMA_MULTIPLIER, DEFAULT_SIGMA_LAMBDA_REG
except ImportError:
    print("Could not import required modules. Please install sigma-qgd first.")


def run_scaling_study(
    results_dir: str,
    tag: str = "",
    hamiltonian: str = "tfim",
    max_steps: int = 200,
    n_seeds: int = 15,
    seed_offset: int = 0,
    reps: int = 3,
    qubit_counts: Optional[List[int]] = None,
    reps_sweep: Optional[List[int]] = None,
    multiplier: float = DEFAULT_SIGMA_MULTIPLIER,
    lambda_reg: float = DEFAULT_SIGMA_LAMBDA_REG,
) -> dict:
    """
    Compare SIGMA-QGD vs Adam across increasing qubit counts (and optional depth sweep
    at max qubit count to separate expressivity limits from optimization difficulty).
    """
    if qubit_counts is None:
        qubit_counts = [6, 8, 10, 12]
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    ht = "xxz" if hamiltonian.lower() in ("xxz", "heisenberg") else "tfim"
    builder = build_xxz if ht == "xxz" else build_tfim

    scaling_results = {}
    sigma_opt = SigmaQGD(precond_multiplier=multiplier)
    adam_opt = Adam()

    for nq in qubit_counts:
        H = builder(nq)
        exact_E = exact_gs(H)
        n_params = nq * reps
        sigma_gaps = []
        adam_gaps = []
        sigma_lr = get_optimal_lr("SIGMA-QGD v9.0", ht, nq)
        adam_lr = get_optimal_lr("Adam", ht, nq)

        for i_s in range(n_seeds):
            seed = seed_offset + i_s
            theta0 = get_initial_theta(n_params, seed)

            cf = CostEvaluator(nq, reps, H, exact_E=exact_E)
            r, _, _ = sigma_opt.run(
                cf, theta0.copy(), max_steps=max_steps,
                ham_type=ht, n_qubits=nq, reps=reps, eta_0=sigma_lr,
                lambda_reg=lambda_reg, multiplier=multiplier, seed=seed,
                n_seeds=n_seeds, exact_E=exact_E,
                method_name=f"Scaling {nq}q (SIGMA)",
            )
            sigma_gaps.append(abs(r.energy_opt - exact_E))

            cf2 = CostEvaluator(nq, reps, H, exact_E=exact_E)
            r2, _, _ = adam_opt.run(
                cf2, theta0.copy(), max_steps=max_steps, lr=adam_lr,
                seed=seed, n_seeds=n_seeds, exact_E=exact_E,
                method_name=f"Scaling {nq}q (Adam)",
            )
            adam_gaps.append(abs(r2.energy_opt - exact_E))

        stat = wilcoxon_pairwise(sigma_gaps, adam_gaps, "Adam")
        eff = effect_size_summary(sigma_gaps, adam_gaps, "Adam")
        wp = stat["p_value"] if stat else float("nan")
        direction = stat["direction"] if stat else "SKIP (n<3)"

        scaling_results[nq] = dict(
            hamiltonian=ht,
            n_qubits=nq,
            reps=reps,
            p=n_params,
            n_seeds=n_seeds,
            sigma_lr=sigma_lr,
            adam_lr=adam_lr,
            sigma_gap_mean=float(np.mean(sigma_gaps)),
            sigma_gap_std=float(np.std(sigma_gaps)),
            adam_gap_mean=float(np.mean(adam_gaps)),
            adam_gap_std=float(np.std(adam_gaps)),
            wilcoxon_p=wp,
            cohens_d=eff.get("cohens_d"),
            wilcoxon_direction=direction,
        )
        print(
            f"  [{ht.upper()}] n_qubits={nq}  p={n_params}  "
            f"SIGMA(lr={sigma_lr})={np.mean(sigma_gaps):.5f}±{np.std(sigma_gaps):.5f}  "
            f"Adam(lr={adam_lr})={np.mean(adam_gaps):.5f}±{np.std(adam_gaps):.5f}  "
            f"p={wp:.4f}  {direction}"
        )

    sc_path = os.path.join(results_dir, f"scaling_results{sfx}.csv")
    if scaling_results:
        first = next(iter(scaling_results.values()))
        with open(sc_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(first.keys()))
            w.writeheader()
            for nq in sorted(scaling_results.keys()):
                w.writerow(scaling_results[nq])
        print(f"  [Scaling] Saved -> {sc_path}")

    if reps_sweep:
        depth_rows = []
        nq_ref = max(qubit_counts)
        H_ref = builder(nq_ref)
        exact_ref = exact_gs(H_ref)
        sigma_lr = get_optimal_lr("SIGMA-QGD v9.0", ht, nq_ref)
        adam_lr = get_optimal_lr("Adam", ht, nq_ref)
        for r_val in reps_sweep:
            if r_val == reps and nq_ref in scaling_results:
                cached = scaling_results[nq_ref]
                depth_rows.append({
                    "hamiltonian": ht,
                    "n_qubits": nq_ref,
                    "reps": r_val,
                    "p": cached["p"],
                    "n_seeds": n_seeds,
                    "sigma_gap_mean": round(cached["sigma_gap_mean"], 6),
                    "sigma_gap_std": round(cached["sigma_gap_std"], 6),
                    "adam_gap_mean": round(cached["adam_gap_mean"], 6),
                    "adam_gap_std": round(cached["adam_gap_std"], 6),
                })
                print(f"  [Depth Scaling] Reused (n={nq_ref}, reps={r_val}) from qubit scaling")
                continue

            n_params = nq_ref * r_val
            sg, ag = [], []
            for i_s in range(n_seeds):
                seed = seed_offset + i_s
                theta0 = get_initial_theta(n_params, seed)
                cf1 = CostEvaluator(nq_ref, r_val, H_ref, exact_E=exact_ref)
                res1, _, _ = sigma_opt.run(
                    cf1, theta0.copy(), max_steps=max_steps,
                    ham_type=ht, n_qubits=nq_ref, reps=r_val, eta_0=sigma_lr,
                    lambda_reg=lambda_reg, multiplier=multiplier, seed=seed,
                    n_seeds=n_seeds, exact_E=exact_ref,
                    method_name=f"Depth r={r_val} (SIGMA)",
                )
                sg.append(abs(res1.energy_opt - exact_ref))
                cf2 = CostEvaluator(nq_ref, r_val, H_ref, exact_E=exact_ref)
                res2, _, _ = adam_opt.run(
                    cf2, theta0.copy(), max_steps=max_steps, lr=adam_lr,
                    seed=seed, n_seeds=n_seeds, exact_E=exact_ref,
                    method_name=f"Depth r={r_val} (Adam)",
                )
                ag.append(abs(res2.energy_opt - exact_ref))
            depth_rows.append({
                "hamiltonian": ht,
                "n_qubits": nq_ref,
                "reps": r_val,
                "p": n_params,
                "n_seeds": n_seeds,
                "sigma_gap_mean": round(float(np.mean(sg)), 6),
                "sigma_gap_std": round(float(np.std(sg)), 6),
                "adam_gap_mean": round(float(np.mean(ag)), 6),
                "adam_gap_std": round(float(np.std(ag)), 6),
            })
        dp_path = os.path.join(results_dir, f"depth_scaling_results{sfx}.csv")
        with open(dp_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(depth_rows[0].keys()))
            w.writeheader()
            w.writerows(depth_rows)
        print(f"  [Depth Scaling] Saved -> {dp_path}")

    return scaling_results
