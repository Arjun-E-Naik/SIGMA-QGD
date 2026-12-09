"""
Read-only summary extractor for 15-seed Log-OLS partial slopes (b1 on log|H_ii|
and b2 on log Var_W[theta_i]), R^2, and normalized Spearman rho(Q_i, |H_ii|) from
existing Diagnostics CSVs in sigma_data/Diagnostics/.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

REGIMES = [
    ("TFIM 10q", os.path.join(PROJECT_ROOT, "sigma_data", "Diagnostics", "TFIM_10q_12q", "hessian_correlation_results_diagnostics_tfim_10q.csv")),
    ("TFIM 12q", os.path.join(PROJECT_ROOT, "sigma_data", "Diagnostics", "TFIM_10q_12q", "hessian_correlation_results_diagnostics_tfim_12q.csv")),
    ("XXZ 10q", os.path.join(PROJECT_ROOT, "sigma_data", "Diagnostics", "XXZ_10q_12q", "hessian_correlation_results_diagnostics_xxz_10q.csv")),
    ("XXZ 12q", os.path.join(PROJECT_ROOT, "sigma_data", "Diagnostics", "XXZ_10q_12q", "hessian_correlation_results_diagnostics_xxz_12q.csv")),
]


def _summary_stats(vals: list[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    std_sample = float(np.std(arr, ddof=1))
    std_pop = float(np.std(arr, ddof=0))
    se = std_sample / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, std_pop, mean - t_crit * se, mean + t_crit * se


def main() -> None:
    out_path = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "log_ols_slope_summary.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_rows = []

    for label, path in REGIMES:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        b1_vals = [float(r["ols_slope_h"]) for r in rows]
        b2_vals = [float(r["ols_slope_var_theta"]) for r in rows]
        r2_vals = [float(r["ols_r2"]) for r in rows]
        rho_vals = [float(r["norm_Q_spearman"]) for r in rows]
        off_vals = [float(r["mean_offdiag_ratio"]) for r in rows]

        b1_m, b1_s, b1_lo, b1_hi = _summary_stats(b1_vals)
        b2_m, b2_s, b2_lo, b2_hi = _summary_stats(b2_vals)
        r2_m, r2_s, r2_lo, r2_hi = _summary_stats(r2_vals)
        rh_m, rh_s, rh_lo, rh_hi = _summary_stats(rho_vals)
        of_m, of_s, _, _ = _summary_stats(off_vals)

        row = {
            "regime": label,
            "n_seeds": len(rows),
            "n_windows_max": 10 * int(rows[0]["n_qubits"]) * int(rows[0]["reps"]),
            "b1_slope_h_mean": round(b1_m, 4),
            "b1_slope_h_std": round(b1_s, 4),
            "b1_ci95_low": round(b1_lo, 4),
            "b1_ci95_high": round(b1_hi, 4),
            "b1_neg_seeds": sum(1 for v in b1_vals if v < 0.0),
            "b2_slope_theta_mean": round(b2_m, 4),
            "b2_slope_theta_std": round(b2_s, 4),
            "b2_ci95_low": round(b2_lo, 4),
            "b2_ci95_high": round(b2_hi, 4),
            "ols_r2_mean": round(r2_m, 4),
            "ols_r2_std": round(r2_s, 4),
            "norm_Q_spearman_mean": round(rh_m, 4),
            "norm_Q_spearman_std": round(rh_s, 4),
            "offdiag_ratio_mean": round(of_m, 2),
        }
        out_rows.append(row)
        print(
            f"{label:9s} | n={len(rows)} | b1={b1_m:+.4f}+/-{b1_s:.4f} "
            f"[{b1_lo:+.4f}, {b1_hi:+.4f}] neg={row['b1_neg_seeds']}/{len(rows)} | "
            f"b2={b2_m:+.4f}+/-{b2_s:.4f} [{b2_lo:+.4f}, {b2_hi:+.4f}] | "
            f"R2={r2_m:.4f} | rho={rh_m:+.4f}"
        )

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
