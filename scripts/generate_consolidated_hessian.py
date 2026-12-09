"""
Generate publication-quality consolidated Theoretical Diagnostics figure and table
combining Experiments B, C, and D across TFIM 10q, TFIM 12q, XXZ 10q, and XXZ 12q (15 seeds each):
  - Exp B (Theories A & C): Log-space curvature correlation, normalized Q_i rank correlation,
    OLS log-regression R^2, matrix Frobenius error ||Sigma_g - H Sigma_theta H^T||_F, off-diagonal ratio
  - Exp C (Theory B): Exact grouped Welford decomposition S_total = S_within + S_between
  - Exp D (Theories D & E): Positive descent rate, margin gamma_t > 0 rate, momentum alignment,
    clipping activation %, and preconditioner condition ratio

Outputs:
  1. Consolidated 3-panel publication figure (PDF + PNG at 300 DPI)
  2. Unified LaTeX / Markdown / CSV tables
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def _find_diag_file(data_dirs, filename):
    """Locate a diagnostic CSV across candidate root and subfolder paths."""
    subfolders = ["", "TFIM_10q_12q", "XXZ_10q_12q", "TFIM", "XXZ"]
    for d in data_dirs:
        for sub in subfolders:
            cand = os.path.join(d, sub, filename) if sub else os.path.join(d, filename)
            if os.path.exists(cand):
                return cand
    raise FileNotFoundError(f"Could not find {filename} in any of: {data_dirs}")


def _col_stats(rows, key):
    vals = np.array([float(r[key]) for r in rows if r.get(key) not in (None, "", "nan", "NaN")], dtype=float)
    if len(vals) == 0:
        return 0.0, 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)


def load_diagnostics_data(data_dirs=None):
    """Load Exp B, Exp C, and Exp D diagnostic CSVs for all 4 regimes."""
    if data_dirs is None:
        data_dirs = ["sigma_data/Diagnostics", "sigma_data/hessian_results"]

    regimes = [
        ("tfim_10q", "TFIM", 10, 30, "diagnostics_tfim_10q"),
        ("tfim_12q", "TFIM", 12, 36, "diagnostics_tfim_12q"),
        ("xxz_10q",  "XXZ",  10, 30, "diagnostics_xxz_10q"),
        ("xxz_12q",  "XXZ",  12, 36, "diagnostics_xxz_12q"),
    ]

    data = {}
    for key, model_name, n_q, p_params, tag in regimes:
        h_path = _find_diag_file(data_dirs, f"hessian_correlation_results_{tag}.csv")
        w_path = _find_diag_file(data_dirs, f"welford_decomposition_{tag}.csv")
        c_path = _find_diag_file(data_dirs, f"covariance_validation_{tag}.csv")

        with open(h_path, "r", encoding="utf-8") as f:
            h_rows = list(csv.DictReader(f))
        with open(w_path, "r", encoding="utf-8") as f:
            w_rows = list(csv.DictReader(f))
        with open(c_path, "r", encoding="utf-8") as f:
            c_rows = list(csv.DictReader(f))

        p_arr = np.array([float(r["pearson_log"]) for r in h_rows])
        nq_s_arr = np.array([float(r["norm_Q_spearman"]) for r in h_rows])
        _, p_val_p = stats.wilcoxon(p_arr)
        _, p_val_nq = stats.wilcoxon(nq_s_arr) if np.any(nq_s_arr != 0) else (0.0, 1.0)

        w20_rows = [r for r in w_rows if int(r["window_size"]) == 20] or w_rows

        data[key] = {
            "model": model_name,
            "n_qubits": n_q,
            "p_params": p_params,
            "n_seeds": len(h_rows),
            "n_points_per_seed": int(h_rows[0]["n_points"]),
            "pearson_mean": _col_stats(h_rows, "pearson_log")[0],
            "pearson_std": _col_stats(h_rows, "pearson_log")[1],
            "pearson_p_val": float(p_val_p),
            "spearman_mean": _col_stats(h_rows, "spearman")[0],
            "spearman_std": _col_stats(h_rows, "spearman")[1],
            "norm_Q_pearson_mean": _col_stats(h_rows, "norm_Q_pearson_log")[0],
            "norm_Q_pearson_std": _col_stats(h_rows, "norm_Q_pearson_log")[1],
            "norm_Q_spearman_mean": _col_stats(h_rows, "norm_Q_spearman")[0],
            "norm_Q_spearman_std": _col_stats(h_rows, "norm_Q_spearman")[1],
            "norm_Q_p_val": float(p_val_nq),
            "ols_r2_mean": _col_stats(h_rows, "ols_r2")[0],
            "ols_r2_std": _col_stats(h_rows, "ols_r2")[1],
            "ols_slope_h_mean": _col_stats(h_rows, "ols_slope_h")[0],
            "ols_slope_th_mean": _col_stats(h_rows, "ols_slope_var_theta")[0],
            "frob_rel_err_mean": _col_stats(c_rows, "frob_rel_err")[0],
            "offdiag_ratio_mean": _col_stats(c_rows, "offdiag_coupling_ratio")[0],
            "within_frac_mean": _col_stats(w20_rows, "within_frac")[0],
            "between_frac_mean": _col_stats(w20_rows, "between_frac")[0],
            "early_within_mean": _col_stats(w20_rows, "early_within_frac")[0],
            "late_within_mean": _col_stats(w20_rows, "late_within_frac")[0],
            "identity_rel_err_max": float(max(float(r["identity_rel_err"]) for r in w_rows)),
            "coord_align_mean": _col_stats(h_rows, "coord_align_pct")[0],
            "agg_align_mean": _col_stats(h_rows, "agg_align_pct")[0],
            "descent_all_mean": _col_stats(h_rows, "descent_all_pct")[0],
            "gamma_pos_mean": _col_stats(h_rows, "gamma_pos_pct")[0],
            "gamma_p05_mean": _col_stats(h_rows, "gamma_p05")[0],
            "clip_active_mean": _col_stats(h_rows, "clip_active_pct")[0],
            "max_cond_mean": _col_stats(h_rows, "max_cond_ratio")[0],
        }
    return data


def generate_consolidated_hessian(data_dirs=None, out_dirs=None):
    data = load_diagnostics_data(data_dirs)
    if out_dirs is None:
        out_dirs = ["figures", "sigma_data/hessian_results", "sigma_data/Diagnostics"]

    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })

    reg_keys = ["tfim_10q", "tfim_12q", "xxz_10q", "xxz_12q"]
    labels = ["TFIM\n10q", "TFIM\n12q", "XXZ\n10q", "XXZ\n12q"]
    x = np.arange(len(reg_keys))

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))

    # Panel (a): Curvature Proxy & Matrix OLS (Exp B: Theories A & C)
    ax = axes[0]
    w = 0.25
    r_raw = [data[k]["pearson_mean"] for k in reg_keys]
    q_spear = [data[k]["norm_Q_spearman_mean"] for k in reg_keys]
    ols_r2 = [data[k]["ols_r2_mean"] for k in reg_keys]
    ax.bar(x - w, r_raw, width=w, color="#1F77B4", edgecolor="black", label="Raw $\\log \\hat{\\sigma}_i^2$ vs $|H_{ii}|$ ($r$)")
    ax.bar(x, q_spear, width=w, color="#00C9A7", edgecolor="black", label="Norm. $Q_i$ vs $|H_{ii}|$ ($\\rho$)")
    ax.bar(x + w, ols_r2, width=w, color="#FF7F0E", edgecolor="black", label="Log-OLS $R^2$ (Eq. 11)")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    for i, k in enumerate(reg_keys):
        off_r = data[k]["offdiag_ratio_mean"]
        top_y = max(r_raw[i], q_spear[i], ols_r2[i])
        ax.text(i, top_y + 0.05, f"Off-diag:\n{off_r:.1f}x", ha="center", va="bottom", fontsize=7.8, color="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.22, 1.08)
    ax.set_ylabel("Correlation / $R^2$")
    ax.set_title("(a) Exp B: Curvature Proxy & Off-Diag. Coupling", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, axis="y")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=7.8)

    # Panel (b): Exact Grouped Welford Split (Exp C: Theory B)
    ax = axes[1]
    within_pct = np.array([100.0 * data[k]["within_frac_mean"] for k in reg_keys])
    between_pct = np.array([100.0 * data[k]["between_frac_mean"] for k in reg_keys])
    ax.bar(x, within_pct, width=0.52, color="#2E8B57", edgecolor="black", label="Within-window $S_{\\mathrm{within}}$ (local)")
    ax.bar(x, between_pct, width=0.52, bottom=within_pct, color="#D95F02", edgecolor="black", label="Between-window $S_{\\mathrm{between}}$ (drift)")
    for i in range(len(reg_keys)):
        ax.text(i, within_pct[i] / 2.0, f"{within_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        if between_pct[i] > 6.0:
            ax.text(i, within_pct[i] + between_pct[i] / 2.0, f"{between_pct[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of Total Welford Variance (%)")
    ax.set_title("(b) Exp C: Exact Welford Split ($w=20$)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, axis="y")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=8.0)

    # Panel (c): Descent & Alignment Audit (Exp D: Theories D & E)
    ax = axes[2]
    desc_pct = [data[k]["descent_all_mean"] for k in reg_keys]
    gpos_pct = [data[k]["gamma_pos_mean"] for k in reg_keys]
    align_pct = [data[k]["agg_align_mean"] for k in reg_keys]
    ax.bar(x - w, desc_pct, width=w, color="#008080", edgecolor="black", label="Descent steps $\\langle d_t, g_t\\rangle>0$")
    ax.bar(x, gpos_pct, width=w, color="#6A0DAD", edgecolor="black", label="Post-warmup margin $\\gamma_t>0$")
    ax.bar(x + w, align_pct, width=w, color="#4682B4", edgecolor="black", label="Momentum alignment")
    for i in range(len(reg_keys)):
        top_bar = max(desc_pct[i], gpos_pct[i], align_pct[i])
        ax.text(i, top_bar + 0.12,
                f"clip={data[reg_keys[i]]['clip_active_mean']:.2f}%", ha="center", va="bottom", fontsize=7.8, color="#222222")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(95.5, 100.85)
    ax.set_ylabel("Trajectory Fraction (%)")
    ax.set_title("(c) Exp D: Empirical Margin & Alignment", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35, axis="y")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=7.8)

    plt.tight_layout()
    for out_dir in out_dirs:
        png_path = os.path.join(out_dir, "fig_hessian_correlation_consolidated.png")
        pdf_path = os.path.join(out_dir, "fig_hessian_correlation_consolidated.pdf")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.savefig(pdf_path, bbox_inches="tight")
        print(f"  Saved figure: {png_path} & {pdf_path}")
    plt.close(fig)

    # LaTeX Table
    rows_meta = [
        ("TFIM", "10q ($p=30$)", data["tfim_10q"]),
        ("TFIM", "12q ($p=36$)", data["tfim_12q"]),
        ("XXZ",  "10q ($p=30$)", data["xxz_10q"]),
        ("XXZ",  "12q ($p=36$)", data["xxz_12q"]),
    ]

    tex_lines = [
        "% Consolidated Theoretical Diagnostics Table (Experiments B, C, D)",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Empirical audit of Theoretical Propositions A--F across 200-step SIGMA-QGD trajectories ($N=15$ seeds per regime, $c=0.5$, $\lambda_{\mathrm{reg}}=0.005$). Columns report: raw log-Pearson $r(\log\hat{\sigma}_i^2, \log|H_{ii}|)$, normalized curvature Spearman $\rho(Q_i, |H_{ii}|)$ where $Q_i=\hat{\sigma}_i^2/\mathrm{Var}[\theta_i]$, log-OLS $R^2$, matrix covariance error $\|\Sigma_g - H\Sigma_\theta H^\top\|_F / \|\Sigma_g\|_F$, off-diagonal Hessian coupling ratio, grouped Welford within-window share ($S_{\mathrm{within}}/S_{\mathrm{total}}$ at $w=20$, identity error $<10^{-15}$), post-warmup positive descent margin rate ($\gamma_t > 0$), and clipping activation rate.}",
        r"\label{tab:hessian_corr_consolidated}",
        r"\begin{tabular}{llcccccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Size} & $r_{\log}$ & $\rho(Q_i,|H_{ii}|)$ & OLS $R^2$ & $\epsilon_{\mathrm{cov}}$ & Off-Diag. & $S_{\mathrm{within}}/S_{\mathrm{total}}$ & $\gamma_t>0$ (\%) & Clip (\%) \\",
        r"\midrule",
    ]
    for m_lbl, sz_lbl, d in rows_meta:
        tex_lines.append(
            f"{m_lbl} & {sz_lbl} & "
            f"${d['pearson_mean']:.3f}$ & ${d['norm_Q_spearman_mean']:.3f}$ & "
            f"${d['ols_r2_mean']:.3f}$ & ${d['frob_rel_err_mean']:.2f}$ & "
            f"${d['offdiag_ratio_mean']:.1f}\\times$ & ${100*d['within_frac_mean']:.1f}\\%$ & "
            f"${d['gamma_pos_mean']:.2f}\\%$ & ${d['clip_active_mean']:.2f}\\%$ \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    tex_str = "\n".join(tex_lines) + "\n"

    # Markdown & CSV
    md_lines = [
        "# Consolidated Theoretical Diagnostics Summary (Experiments B, C, D)",
        "",
        "| Model | Qubits | $p$ | Raw $r_{\\log}$ | Norm. $\\rho(Q_i,|H_{ii}|)$ | OLS $R^2$ | Frob Err | Off-Diag Ratio | $S_{\\text{within}}/S_{\\text{total}}$ ($w=20$) | Welford Rel Err Max | Descent % | $\\gamma_t>0$ % | Clip % | Cond Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    csv_rows = [[
        "Model", "Qubits", "Params", "Pearson_Log_Mean", "NormQ_Spearman_Mean",
        "OLS_R2_Mean", "Frob_Rel_Err_Mean", "OffDiag_Ratio_Mean",
        "Within_Frac_W20", "Between_Frac_W20", "Identity_Rel_Err_Max",
        "Descent_All_Pct", "Gamma_Pos_Pct", "Gamma_P05_Mean",
        "Agg_Align_Pct", "Clip_Active_Pct", "Max_Cond_Ratio",
    ]]
    for m_lbl, _, d in rows_meta:
        md_lines.append(
            f"| {m_lbl} | {d['n_qubits']} | {d['p_params']} | {d['pearson_mean']:.4f} | "
            f"{d['norm_Q_spearman_mean']:.4f} | {d['ols_r2_mean']:.4f} | {d['frob_rel_err_mean']:.3f} | "
            f"{d['offdiag_ratio_mean']:.2f}x | {100*d['within_frac_mean']:.2f}% | "
            f"{d['identity_rel_err_max']:.2e} | {d['descent_all_mean']:.2f}% | "
            f"{d['gamma_pos_mean']:.2f}% | {d['clip_active_mean']:.2f}% | {d['max_cond_mean']:.1f} |"
        )
        csv_rows.append([
            m_lbl, d["n_qubits"], d["p_params"],
            round(d["pearson_mean"], 6), round(d["norm_Q_spearman_mean"], 6),
            round(d["ols_r2_mean"], 6), round(d["frob_rel_err_mean"], 6),
            round(d["offdiag_ratio_mean"], 4), round(d["within_frac_mean"], 6),
            round(d["between_frac_mean"], 6), d["identity_rel_err_max"],
            round(d["descent_all_mean"], 4), round(d["gamma_pos_mean"], 4),
            round(d["gamma_p05_mean"], 4), round(d["agg_align_mean"], 4),
            round(d["clip_active_mean"], 4), round(d["max_cond_mean"], 4),
        ])

    for out_dir in out_dirs:
        with open(os.path.join(out_dir, "table_hessian_consolidated.tex"), "w", encoding="utf-8") as f:
            f.write(tex_str)
        with open(os.path.join(out_dir, "table_hessian_consolidated.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        with open(os.path.join(out_dir, "table_hessian_consolidated.csv"), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(csv_rows)
        print(f"  Saved tables in: {out_dir}")


if __name__ == "__main__":
    generate_consolidated_hessian(
        ["sigma_data/Diagnostics", "sigma_data/hessian_results"],
        ["figures", "sigma_data/hessian_results", "sigma_data/Diagnostics"],
    )
