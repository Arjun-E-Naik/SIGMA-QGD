"""
Extract post-warmup descent-margin quantiles (p01, p05, median, min) and
maximum consecutive negative-margin episode durations from existing
Diagnostics/*.npz trajectory archives, cross-validating against CSVs.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from sigma_qgd.core.config import derive_config
from sigma_qgd.optimizers.sigma_qgd import CurvatureProxy
from sigma_qgd.problems.hamiltonians import build_hamiltonian
from sigma_qgd.style import get_optimal_lr


REGIMES = [
    ("TFIM 10q", "tfim", 10, "sigma_data/Diagnostics/TFIM_10q_12q/diagnostics_trajectories_diagnostics_tfim_10q.npz", "sigma_data/Diagnostics/TFIM_10q_12q/hessian_correlation_results_diagnostics_tfim_10q.csv"),
    ("TFIM 12q", "tfim", 12, "sigma_data/Diagnostics/TFIM_10q_12q/diagnostics_trajectories_diagnostics_tfim_12q.npz", "sigma_data/Diagnostics/TFIM_10q_12q/hessian_correlation_results_diagnostics_tfim_12q.csv"),
    ("XXZ 10q", "xxz", 10, "sigma_data/Diagnostics/XXZ_10q_12q/diagnostics_trajectories_diagnostics_xxz_10q.npz", "sigma_data/Diagnostics/XXZ_10q_12q/hessian_correlation_results_diagnostics_xxz_10q.csv"),
    ("XXZ 12q", "xxz", 12, "sigma_data/Diagnostics/XXZ_10q_12q/diagnostics_trajectories_diagnostics_xxz_12q.npz", "sigma_data/Diagnostics/XXZ_10q_12q/hessian_correlation_results_diagnostics_xxz_12q.csv"),
]


def _max_and_mean_neg_streaks(arr: np.ndarray) -> tuple[int, list[int]]:
    """Return max streak length and all consecutive non-positive run lengths."""
    streaks = []
    cur = 0
    for val in arr:
        if val <= 0.0:
            cur += 1
        else:
            if cur > 0:
                streaks.append(cur)
                cur = 0
    if cur > 0:
        streaks.append(cur)
    return (max(streaks) if streaks else 0), streaks


def main():
    os.makedirs(os.path.join(PROJECT_ROOT, "sigma_data", "revision"), exist_ok=True)
    detail_rows = []
    summary_rows = []

    for label, ht, nq, npz_rel, csv_rel in REGIMES:
        npz_path = os.path.join(PROJECT_ROOT, npz_rel)
        csv_path = os.path.join(PROJECT_ROOT, csv_rel)
        csv_ref = {int(r["seed"]): r for r in csv.DictReader(open(csv_path, encoding="utf-8"))}

        eta_0 = get_optimal_lr("SIGMA-QGD v9.0", ht, nq)
        cfg = derive_config(nq, 3, 200, ht, eta_0=eta_0, lambda_reg=0.005)
        H = build_hamiltonian(ht, nq)
        p = cfg["p"]
        G_max = min(np.sqrt(p), float(np.sum(np.abs([float(c) for c in H.coeffs]))))
        F_max = max(1.0, 2.0 * 0.5 * (G_max ** 2) + 0.005)

        curv = CurvatureProxy(eta_0, 0.005, multiplier=0.5)
        beta = cfg["beta"]
        t_qfim = cfg["t_qfim"]

        z = np.load(npz_path)
        all_gammas = []
        all_streaks = []
        neg_seeds = 0
        max_csv_diff = 0.0

        for seed in range(15):
            gr = z[f"seed_{seed}_g_raw"]
            gc = z[f"seed_{seed}_g_clip"]
            wf = z[f"seed_{seed}_welford"]

            m = np.zeros(p)
            gammas_pw = []
            for t_idx in range(gr.shape[0]):
                t = t_idx + 1
                m = beta * m + (1.0 - beta) * gc[t_idx]
                mhat = m / (1.0 - beta ** t)
                if t >= t_qfim:
                    d = curv.precondition(wf[t_idx], mhat)
                    ip = float(np.dot(d, gr[t_idx]))
                    gnorm = float(np.linalg.norm(gr[t_idx]))
                    gamma_t = (F_max * ip) / (gnorm ** 2 + 1e-30)
                    gammas_pw.append(gamma_t)

            g_arr = np.asarray(gammas_pw, dtype=float)
            max_streak, streaks = _max_and_mean_neg_streaks(g_arr)
            if max_streak > 0:
                neg_seeds += 1
            all_streaks.extend(streaks)
            all_gammas.append(g_arr)

            ref = csv_ref[seed]
            max_csv_diff = max(
                max_csv_diff,
                abs(float(np.min(g_arr)) - float(ref["gamma_min"])),
                abs(float(np.percentile(g_arr, 5)) - float(ref["gamma_p05"])),
                abs(float(np.median(g_arr)) - float(ref["gamma_median"])),
            )

            detail_rows.append({
                "regime": label,
                "seed": seed,
                "n_postwarm": len(g_arr),
                "neg_steps": int(np.sum(g_arr <= 0.0)),
                "pos_pct": round(float(np.mean(g_arr > 0.0)) * 100.0, 2),
                "gamma_min": round(float(np.min(g_arr)), 6),
                "gamma_p01": round(float(np.percentile(g_arr, 1)), 6),
                "gamma_p05": round(float(np.percentile(g_arr, 5)), 6),
                "gamma_median": round(float(np.median(g_arr)), 6),
                "max_neg_streak": max_streak,
                "n_neg_episodes": len(streaks),
            })

        pooled = np.concatenate(all_gammas)
        mean_streak = float(np.mean(all_streaks)) if all_streaks else 0.0
        max_streak_overall = max(all_streaks) if all_streaks else 0
        summary_rows.append({
            "regime": label,
            "n_seeds": 15,
            "seeds_with_neg": neg_seeds,
            "pos_pct_overall": round(float(np.mean(pooled > 0.0)) * 100.0, 2),
            "neg_steps_total": int(np.sum(pooled <= 0.0)),
            "gamma_min_overall": round(float(np.min(pooled)), 4),
            "gamma_p01_pooled": round(float(np.percentile(pooled, 1)), 4),
            "gamma_p05_pooled": round(float(np.percentile(pooled, 5)), 4),
            "gamma_median_pooled": round(float(np.median(pooled)), 4),
            "max_neg_streak": max_streak_overall,
            "mean_neg_episode_len": round(mean_streak, 2),
            "csv_cross_check_err": float(max_csv_diff),
        })

    out_det = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "negative_margins_detail.csv")
    out_sum = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "negative_margins_summary.csv")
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
