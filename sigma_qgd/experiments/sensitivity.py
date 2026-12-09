"""
Hyperparameter sensitivity sweep over preconditioning multiplier and regularization parameters.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np

from ..core.device import make_device
from ..core.evaluator import CostEvaluator
from ..core.parallel import OptionalWorkerSpec, iter_parallel_tasks
from ..core.utils import get_initial_theta
from ..optimizers.sigma_qgd import SigmaQGD
from ..problems.hamiltonians import build_hamiltonian, exact_gs
from ..style import ABLATION_MAX_SEEDS


def _sensitivity_seed_worker(task: dict) -> dict:
    """Execute one (multiplier, lambda_reg, seed) sensitivity trial in a worker process."""
    ham_type = task["ham_type"]
    n_qubits = task["n_qubits"]
    reps = task["reps"]
    exact_E = task["exact_E"]
    seed = task["seed"]

    H = build_hamiltonian(ham_type, n_qubits)
    theta0 = get_initial_theta(n_qubits * reps, seed)
    cf = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
    opt = SigmaQGD(precond_multiplier=task["multiplier"])
    r, _, _ = opt.run(
        cf, theta0.copy(), max_steps=task["max_steps"],
        ham_type=ham_type, n_qubits=n_qubits, reps=reps,
        eta_0=task["base_eta"], lambda_reg=task["lambda_reg"], seed=seed,
        n_seeds=task["n_seeds"], exact_E=exact_E,
        method_name=f"Sens: {task['sweep']}={task['value']}",
    )
    return {"seed": seed, "gap": abs(r.energy_opt - exact_E)}


def run_sensitivity_sweep(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    max_steps: int = 200,
    n_seeds: int = 15,
    seed_offset: int = 1000,
    multiplier_values: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0),
    lambda_reg_values: Tuple[float, ...] = (0.0005, 0.001, 0.005, 0.01, 0.05),
    base_eta: float = 0.1,
    base_lambda: float = 0.005,
    base_multiplier: float = 1.0,
    device=None,
    n_workers: OptionalWorkerSpec = 1,
) -> List[dict]:
    """
    One-factor-at-a-time sweep over SIGMA-QGD hyperparameters (multiplier, lambda_reg),
    caching identical (multiplier, lambda_reg) evaluations so overlapping center points
    are never executed twice.
    """
    n_seeds = min(n_seeds, ABLATION_MAX_SEEDS)
    exact_E = exact_gs(H)
    n_params = n_qubits * reps
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    use_parallel = str(n_workers).lower() not in ("1", "none") if n_workers is not None else False
    if not use_parallel and device is None:
        device, _ = make_device(n_qubits)

    rows: List[dict] = []
    point_cache: Dict[Tuple[float, float], Tuple[float, float]] = {}

    def _run_point(sweep: str, value: float, multiplier: float, lambda_reg: float) -> dict:
        key = (round(float(multiplier), 12), round(float(lambda_reg), 12))
        if key in point_cache:
            gap_mean, gap_std = point_cache[key]
            print(f"    {sweep:<12} = {str(value):<6}  gap={gap_mean:.5f} ± {gap_std:.5f} (cached)")
        else:
            if use_parallel and n_seeds > 1:
                tasks = [
                    {
                        "ham_type": ham_type,
                        "n_qubits": n_qubits,
                        "reps": reps,
                        "exact_E": exact_E,
                        "max_steps": max_steps,
                        "n_seeds": n_seeds,
                        "seed": seed_offset + i_s,
                        "sweep": sweep,
                        "value": value,
                        "multiplier": multiplier,
                        "lambda_reg": lambda_reg,
                        "base_eta": base_eta,
                    }
                    for i_s in range(n_seeds)
                ]
                gaps = [
                    out["gap"]
                    for _, out in iter_parallel_tasks(_sensitivity_seed_worker, tasks, n_workers=n_workers)
                ]
            else:
                gaps = []
                for i_s in range(n_seeds):
                    seed = seed_offset + i_s
                    theta0 = get_initial_theta(n_params, seed)
                    cf = CostEvaluator(n_qubits, reps, H, device=device, exact_E=exact_E)
                    opt = SigmaQGD(precond_multiplier=multiplier)
                    r, _, _ = opt.run(
                        cf, theta0.copy(), max_steps=max_steps,
                        ham_type=ham_type, n_qubits=n_qubits, reps=reps,
                        eta_0=base_eta, lambda_reg=lambda_reg, seed=seed,
                        n_seeds=n_seeds, exact_E=exact_E,
                        method_name=f"Sens: {sweep}={value}",
                    )
                    gaps.append(abs(r.energy_opt - exact_E))
            gap_mean = float(np.mean(gaps))
            gap_std = float(np.std(gaps))
            point_cache[key] = (gap_mean, gap_std)
            print(f"    {sweep:<12} = {str(value):<6}  gap={gap_mean:.5f} ± {gap_std:.5f}")

        row = dict(
            sweep=sweep, value=value,
            gap_mean=gap_mean, gap_std=gap_std,
            n_seeds=n_seeds, n_qubits=n_qubits,
        )
        rows.append(row)
        return row

    print("\n  -- multiplier sweep --")
    for mv in multiplier_values:
        _run_point("multiplier", mv, mv, base_lambda)

    print("\n  -- lambda_reg sweep --")
    for lv in lambda_reg_values:
        _run_point("lambda_reg", lv, base_multiplier, lv)

    path = os.path.join(results_dir, f"sensitivity_sweep{sfx}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sweep", "value", "gap_mean", "gap_std", "n_seeds", "n_qubits"])
        w.writeheader()
        w.writerows(rows)
    print(f"  [Sensitivity] Saved -> {path}")
    return rows
