"""
Verify inline diagnostic claims from SIGMA-QGD trajectories:
  1. Coordinate-wise sign alignment rate (S_- = empty)
  2. Max preconditioner condition ratio F_i(t) / lambda_reg
  3. Strict descent step rate (<d_t, -g_t> > 0)
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sigma_qgd.core.config import derive_config
from sigma_qgd.core.device import make_device
from sigma_qgd.core.evaluator import CostEvaluator
from sigma_qgd.core.utils import get_initial_theta
from sigma_qgd.optimizers.sigma_qgd import CurvatureProxy, VarianceEngine
from sigma_qgd.problems.hamiltonians import build_tfim, build_xxz, exact_gs


def _run_seed(args: tuple[str, int, int, int, int]) -> dict:
    ham_type, n_qubits, reps, max_steps, seed = args
    H = build_tfim(n_qubits) if ham_type == "tfim" else build_xxz(n_qubits)
    ex = exact_gs(H)
    dev, _ = make_device(n_qubits)
    cfg = derive_config(n_qubits, reps, max_steps, ham_type, eta_0=0.1, lambda_reg=0.005)
    p = cfg["p"]
    beta = cfg["beta"]
    cn = cfg["clip_norm"]
    lambda_reg = 0.005
    eta_0 = 0.1

    total_coord_steps = 0
    aligned_coord_steps = 0
    total_precond_steps = 0
    descent_precond_steps = 0
    total_all_steps = 0
    descent_all_steps = 0
    max_cond_ratio = 0.0

    theta = get_initial_theta(p, seed)
    cf = CostEvaluator(n_qubits, reps, H, device=dev, exact_E=ex)
    var_eng = VarianceEngine(p, cfg["W"])
    curv = CurvatureProxy(eta_0, lambda_reg, multiplier=1.0)
    m = np.zeros(p)
    best_e = np.inf

    for t in range(1, max_steps + 1):
        cost, g = cf.cost_and_gradient(theta)
        if cost < best_e:
            best_e = cost
        gnorm = float(np.linalg.norm(g))
        gc = g * cn / (gnorm + 1e-30) if gnorm > cn else g.copy()
        var_eng.update(gc)
        m = beta * m + (1.0 - beta) * gc
        mhat = m / (1.0 - beta ** t)

        # Alignment with descent: mhat_i * g_i >= 0 iff (-mhat_i) * (-g_i) >= 0
        mask = (g != 0) & (mhat != 0)
        total_coord_steps += int(np.sum(mask))
        aligned_coord_steps += int(np.sum(mhat[mask] * g[mask] >= 0.0))

        # Update is theta_{t} = theta_{t-1} - eta_0 * d_t; descent holds iff <d_t, g_t> > 0
        if t >= cfg["t_qfim"]:
            F_diag = 1.0 * var_eng.welford_raw + lambda_reg
            max_cond_ratio = max(max_cond_ratio, float(np.max(F_diag / lambda_reg)))
            d = curv.precondition(var_eng.welford_raw, mhat)
            ip = float(np.dot(d, g))
            total_precond_steps += 1
            if ip > 0.0:
                descent_precond_steps += 1
        else:
            d = mhat
            ip = float(np.dot(d, g))

        total_all_steps += 1
        if ip > 0.0:
            descent_all_steps += 1

        theta = theta - eta_0 * d

    return {
        "gap": abs(best_e - ex),
        "total_coord_steps": total_coord_steps,
        "aligned_coord_steps": aligned_coord_steps,
        "total_precond_steps": total_precond_steps,
        "descent_precond_steps": descent_precond_steps,
        "total_all_steps": total_all_steps,
        "descent_all_steps": descent_all_steps,
        "max_cond_ratio": max_cond_ratio,
    }


def measure_regime(ham_type: str, n_qubits: int, reps: int = 3, n_seeds: int = 20, max_steps: int = 200, workers: int = 4) -> dict:
    tasks = [(ham_type, n_qubits, reps, max_steps, s) for s in range(n_seeds)]
    if workers > 1 and n_seeds > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_run_seed, tasks))
    else:
        results = [_run_seed(t) for t in tasks]

    total_coord_steps = sum(r["total_coord_steps"] for r in results)
    aligned_coord_steps = sum(r["aligned_coord_steps"] for r in results)
    total_precond_steps = sum(r["total_precond_steps"] for r in results)
    descent_precond_steps = sum(r["descent_precond_steps"] for r in results)
    total_all_steps = sum(r["total_all_steps"] for r in results)
    descent_all_steps = sum(r["descent_all_steps"] for r in results)
    max_cond_ratio = max(r["max_cond_ratio"] for r in results)
    final_gaps = [r["gap"] for r in results]

    return {
        "regime": f"{ham_type}_{n_qubits}q",
        "n_seeds": n_seeds,
        "gap_mean": round(float(np.mean(final_gaps)), 6),
        "coord_alignment_pct": round(100.0 * aligned_coord_steps / total_coord_steps, 2),
        "max_cond_ratio": round(max_cond_ratio, 2),
        "descent_all_steps_pct": round(100.0 * descent_all_steps / total_all_steps, 2),
        "descent_all_count": f"{descent_all_steps}/{total_all_steps}",
        "descent_precond_steps_pct": round(100.0 * descent_precond_steps / total_precond_steps, 2),
        "descent_precond_count": f"{descent_precond_steps}/{total_precond_steps}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", type=str, default=None, help="JSON file of already computed regimes to reuse")
    args = parser.parse_args()

    existing = {}
    if args.partial and os.path.exists(args.partial):
        for item in json.loads(Path(args.partial).read_text(encoding="utf-8")):
            existing[item["regime"]] = item

    workers = min(4, max(1, (os.cpu_count() or 4) - 1))
    out = []
    for ham in ("tfim", "xxz"):
        for nq in (10, 12):
            key = f"{ham}_{nq}q"
            if key in existing:
                print(f"Reusing {key}: {existing[key]}", flush=True)
                out.append(existing[key])
            else:
                res = measure_regime(ham, nq, workers=workers)
                print(res, flush=True)
                out.append(res)

    out_path = PROJECT_ROOT / "sigma_data" / "benchmark_results" / "inline_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
