"""
Small-system (6q TFIM and 6q XXZ) diagnostic comparing normalized trajectory
gradient variance Q_i against |H_ii|, H_ii^2, and diagonal Quantum Fisher
Information diag(QFI) = 0.25 * (1 - |<psi(theta)|psi(theta + pi e_i)>|^2).
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sigma_qgd.core.config import derive_config
from sigma_qgd.core.evaluator import CostEvaluator
from sigma_qgd.core.utils import get_initial_theta
from sigma_qgd.optimizers.sigma_qgd import CurvatureProxy, VarianceEngine
from sigma_qgd.problems.hamiltonians import build_hamiltonian, exact_gs


def _compute_diag_qfi(cf: CostEvaluator, theta: np.ndarray) -> np.ndarray:
    p = len(theta)
    sv = cf.statevector(theta)
    qfi = np.empty(p, dtype=float)
    for i in range(p):
        th_s = theta.copy()
        th_s[i] += np.pi
        ov = cf.overlap_call(sv, th_s)
        qfi[i] = 0.25 * max(1.0 - ov, 0.0)
    return qfi


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) < 1e-14 or np.std(y) < 1e-14:
        return float("nan"), float("nan")
    pr = float(stats.pearsonr(x, y)[0])
    sr = float(stats.spearmanr(x, y)[0])
    return pr, sr


def main():
    os.makedirs(os.path.join(PROJECT_ROOT, "sigma_data", "revision"), exist_ok=True)
    n_qubits, reps, max_steps, n_seeds = 6, 3, 200, 5
    p = n_qubits * reps
    w = 20

    detail_rows = []
    summary_rows = []

    for label, ht, eta_0 in [("TFIM 6q", "tfim", 0.1), ("XXZ 6q", "xxz", 0.1)]:
        H = build_hamiltonian(ht, n_qubits)
        exact_E = exact_gs(H)
        cfg = derive_config(n_qubits, reps, max_steps, ht, eta_0=eta_0, lambda_reg=0.005)
        beta = cfg["beta"]
        cn = cfg["clip_norm"]
        curv = CurvatureProxy(eta_0, 0.005, multiplier=0.5)

        q_all, absh_all, hsq_all, qfi_all = [], [], [], []

        for seed in range(n_seeds):
            theta = get_initial_theta(p, seed)
            ve = VarianceEngine(p, cfg["W"])
            m = np.zeros(p)
            cf = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)

            th_hist, gc_hist, hd_hist, qfi_hist = [], [], [], []
            for t in range(1, max_steps + 1):
                _, g, hd = cf.cost_gradient_and_diag_hessian(theta)
                qfi = _compute_diag_qfi(cf, theta)

                gnorm = float(np.linalg.norm(g))
                gc = g * cn / (gnorm + 1e-30) if gnorm > cn else g.copy()
                ve.update(gc)
                m = beta * m + (1.0 - beta) * gc
                mhat = m / (1.0 - beta ** t)
                d = curv.precondition(ve.welford_raw, mhat) if t >= cfg["t_qfim"] else mhat

                th_hist.append(theta.copy())
                gc_hist.append(gc.copy())
                hd_hist.append(hd.copy())
                qfi_hist.append(qfi)
                theta = theta - eta_0 * d

            th_arr = np.asarray(th_hist)
            gc_arr = np.asarray(gc_hist)
            hd_arr = np.asarray(hd_hist)
            qf_arr = np.asarray(qfi_hist)

            q_s, ah_s, hs_s, qf_s = [], [], [], []
            for s in range(0, max_steps, w):
                e = min(s + w, max_steps)
                if e - s < 4:
                    continue
                mid = (s + e) // 2
                vg = np.var(gc_arr[s:e], axis=0, ddof=1)
                vt = np.var(th_arr[s:e], axis=0, ddof=1)
                q_s.append(vg / (vt + 1e-12))
                ah_s.append(np.abs(hd_arr[mid]))
                hs_s.append(hd_arr[mid] ** 2)
                qf_s.append(qf_arr[mid])

            qa = np.concatenate(q_s)
            aa = np.concatenate(ah_s)
            ha = np.concatenate(hs_s)
            fa = np.concatenate(qf_s)
            q_all.append(qa); absh_all.append(aa); hsq_all.append(ha); qfi_all.append(fa)

            pr_qh, sr_qh = _safe_corr(qa, aa)
            pr_qh2, sr_qh2 = _safe_corr(qa, ha)
            pr_qf, sr_qf = _safe_corr(qa, fa)
            pr_hf, sr_hf = _safe_corr(aa, fa)

            detail_rows.append({
                "regime": label,
                "seed": seed,
                "pearson_Q_absH": round(pr_qh, 6),
                "spearman_Q_absH": round(sr_qh, 6),
                "pearson_Q_H2": round(pr_qh2, 6),
                "spearman_Q_H2": round(sr_qh2, 6),
                "diag_qfi_min": round(float(np.min(fa)), 8),
                "diag_qfi_max": round(float(np.max(fa)), 8),
                "diag_qfi_std": float(np.std(fa)),
                "pearson_Q_QFI": round(pr_qf, 6),
                "spearman_Q_QFI": round(sr_qf, 6),
                "pearson_absH_QFI": round(pr_hf, 6),
                "spearman_absH_QFI": round(sr_hf, 6),
            })

        qp = np.concatenate(q_all)
        ap = np.concatenate(absh_all)
        hp = np.concatenate(hsq_all)
        fp = np.concatenate(qfi_all)
        pr_qh, sr_qh = _safe_corr(qp, ap)
        pr_qh2, sr_qh2 = _safe_corr(qp, hp)
        pr_qf, sr_qf = _safe_corr(qp, fp)
        pr_hf, sr_hf = _safe_corr(ap, fp)

        summary_rows.append({
            "regime": label,
            "n_seeds": n_seeds,
            "n_qubits": n_qubits,
            "pearson_Q_absH": round(pr_qh, 4),
            "spearman_Q_absH": round(sr_qh, 4),
            "pearson_Q_H2": round(pr_qh2, 4),
            "spearman_Q_H2": round(sr_qh2, 4),
            "diag_qfi_min": round(float(np.min(fp)), 8),
            "diag_qfi_max": round(float(np.max(fp)), 8),
            "diag_qfi_std": float(np.std(fp)),
            "pearson_Q_QFI": round(pr_qf, 4),
            "spearman_Q_QFI": round(sr_qf, 4),
            "pearson_absH_QFI": round(pr_hf, 4),
            "spearman_absH_QFI": round(sr_hf, 4),
        })

    out_det = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "curvature_qfi_6q_detail.csv")
    out_sum = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "curvature_qfi_6q_summary.csv")
    with open(out_det, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader(); w.writerows(detail_rows)
    with open(out_sum, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)

    for r in summary_rows:
        print(r)


if __name__ == "__main__":
    main()
