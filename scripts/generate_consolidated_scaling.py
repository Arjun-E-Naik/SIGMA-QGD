"""
Generate publication-quality consolidated Qubit & Depth Scaling figure and table
combining:
  - TFIM qubit scaling (n in {6, 8, 10, 12}, r=3, N=15 seeds)
  - XXZ qubit scaling (n in {6, 8, 10, 12}, r=3, N=15 seeds)
  - XXZ 12-qubit ansatz depth expressivity test (r=3 vs r=6, N=15 seeds)

Outputs:
  - figures/fig_scaling_consolidated.{pdf,png} & sigma_data/scaling_results/
  - figures/table_scaling_consolidated.{csv,md,tex} & sigma_data/scaling_results/
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _find_scaling_file(data_dir: str, filename: str) -> str:
    for sub in ("", "data"):
        cand = os.path.join(data_dir, sub, filename) if sub else os.path.join(data_dir, filename)
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Could not find {filename} in {data_dir}")


def _load_csv_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_consolidated_scaling(data_dir: str = "sigma_data/scaling_results", out_dirs=None) -> None:
    if out_dirs is None:
        out_dirs = ["figures", "sigma_data/scaling_results"]
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)

    tfim_rows = _load_csv_rows(_find_scaling_file(data_dir, "scaling_results_scaling_tfim.csv"))
    xxz_rows = _load_csv_rows(_find_scaling_file(data_dir, "scaling_results_scaling_xxz.csv"))
    depth_rows = _load_csv_rows(_find_scaling_file(data_dir, "depth_scaling_results_scaling_xxz.csv"))

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))
    c_sigma = "#00C9A7"
    c_adam = "#E24B4A"

    # Panel (a): TFIM Qubit Scaling (Log Scale)
    ax = axes[0]
    nq_t = [int(r["n_qubits"]) for r in tfim_rows]
    s_m_t = [float(r["sigma_gap_mean"]) for r in tfim_rows]
    s_s_t = [float(r["sigma_gap_std"]) for r in tfim_rows]
    a_m_t = [float(r["adam_gap_mean"]) for r in tfim_rows]
    a_s_t = [float(r["adam_gap_std"]) for r in tfim_rows]

    ax.errorbar(nq_t, s_m_t, yerr=s_s_t, fmt="-D", color=c_sigma, lw=2.2, ms=6.5, capsize=3.5, label="SIGMA-QGD v9.0")
    ax.errorbar(nq_t, a_m_t, yerr=a_s_t, fmt="-.X", color=c_adam, lw=1.9, ms=6.5, capsize=3.5, label="Adam")
    ax.set_yscale("log")
    ax.set_xticks(nq_t)
    ax.set_xlabel("System Size $n$ (qubits)")
    ax.set_ylabel("Energy Gap $\\Delta E$ ($J=1$ units, log scale)")
    ax.set_title("(a) TFIM Scaling ($n=6..12, r=3$)", fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", framealpha=0.95)
    ax.annotate(f"$\\Delta E = {s_m_t[-1]:.4f}$ vs. ${a_m_t[-1]:.4f}$\n($p<10^{{-4}}$)", xy=(12, s_m_t[-1]), xytext=(8.6, 0.028),
                fontsize=8.3, fontweight="bold", color="#007A65",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#007A65", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="#007A65", lw=1.2))

    # Panel (b): XXZ Qubit Scaling (Linear Scale)
    ax = axes[1]
    nq_x = [int(r["n_qubits"]) for r in xxz_rows]
    s_m_x = [float(r["sigma_gap_mean"]) for r in xxz_rows]
    s_s_x = [float(r["sigma_gap_std"]) for r in xxz_rows]
    a_m_x = [float(r["adam_gap_mean"]) for r in xxz_rows]
    a_s_x = [float(r["adam_gap_std"]) for r in xxz_rows]

    ax.errorbar(nq_x, s_m_x, yerr=s_s_x, fmt="-D", color=c_sigma, lw=2.2, ms=6.5, capsize=3.5, label="SIGMA-QGD v9.0")
    ax.errorbar(nq_x, a_m_x, yerr=a_s_x, fmt="-.X", color=c_adam, lw=1.9, ms=6.5, capsize=3.5, label="Adam")
    ax.set_xticks(nq_x)
    ax.set_xlabel("System Size $n$ (qubits)")
    ax.set_ylabel("Energy Gap $\\Delta E$ ($J=1$ units)")
    ax.set_title("(b) XXZ Scaling ($n=6..12, r=3$)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", framealpha=0.95)

    # Panel (c): XXZ 12q Depth Expressivity (r=3 vs r=6)
    ax = axes[2]
    x_pos = np.arange(len(depth_rows))
    w = 0.34
    d_labels = [f"r={r['reps']} (p={r['p']})" for r in depth_rows]
    sd_m = [float(r["sigma_gap_mean"]) for r in depth_rows]
    sd_s = [float(r["sigma_gap_std"]) for r in depth_rows]
    ad_m = [float(r["adam_gap_mean"]) for r in depth_rows]
    ad_s = [float(r["adam_gap_std"]) for r in depth_rows]

    ax.bar(x_pos - w / 2, sd_m, width=w, yerr=sd_s, capsize=4, color=c_sigma, edgecolor="black", label="SIGMA-QGD v9.0")
    ax.bar(x_pos + w / 2, ad_m, width=w, yerr=ad_s, capsize=4, color=c_adam, edgecolor="black", label="Adam")
    for idx in range(len(depth_rows)):
        ax.text(x_pos[idx] - w / 2, sd_m[idx] + sd_s[idx] + 0.08, f"{sd_m[idx]:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.text(x_pos[idx] + w / 2, ad_m[idx] + ad_s[idx] + 0.08, f"{ad_m[idx]:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(d_labels)
    ax.set_ylim(0, max(ad_m[0] + ad_s[0], sd_m[0] + sd_s[0]) * 1.18)
    ax.set_xlabel("Ansatz Depth ($n=12$ XXZ)")
    ax.set_ylabel("Energy Gap $\\Delta E$ ($J=1$ units)")
    ax.set_title("(c) XXZ 12q Expressivity Check", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4, axis="y")
    ax.legend(loc="upper right", framealpha=0.95)

    plt.tight_layout()
    for d in out_dirs:
        png_p = os.path.join(d, "fig_scaling_consolidated.png")
        pdf_p = os.path.join(d, "fig_scaling_consolidated.pdf")
        fig.savefig(png_p, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_p, bbox_inches="tight")
        print(f"  Saved scaling figure: {png_p} & {pdf_p}")
    plt.close(fig)

    # Tables (CSV, MD, TeX)
    csv_rows = [[
        "Model", "Qubits", "Reps", "Params",
        "SIGMA_Gap_Mean", "SIGMA_Gap_Std",
        "Adam_Gap_Mean", "Adam_Gap_Std", "Wilcoxon_p", "Cohens_d", "Direction",
    ]]
    md_lines = [
        "# Consolidated Qubit & Depth Scaling Study (N=15 Seeds)",
        "",
        "| Model | Qubits | Depth $r$ | $p$ | SIGMA-QGD $\\Delta E$ | Adam $\\Delta E$ | Wilcoxon $p$ | Cohen's $d$ | Direction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    tex_lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Dimensional scaling across $n \in \{6,8,10,12\}$ qubits ($r=3$, $N=15$ seeds) and XXZ depth expressivity check ($n=12$, $r=3$ vs.\ $r=6$) comparing SIGMA-QGD against Adam at regime-tuned step sizes.}",
        r"\label{tab:scaling_consolidated}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Qubits ($n$)} & \textbf{Depth ($r$)} & $p$ & \textbf{SIGMA-QGD $\Delta E$} & \textbf{Adam $\Delta E$} & \textbf{Wilcoxon $p$} & \textbf{Advantage / $d$} \\",
        r"\midrule",
    ]

    for row in tfim_rows + xxz_rows:
        model = row["hamiltonian"].upper()
        nq, rp, pp = int(row["n_qubits"]), int(row["reps"]), int(row["p"])
        sm, ss = float(row["sigma_gap_mean"]), float(row["sigma_gap_std"])
        am, asd = float(row["adam_gap_mean"]), float(row["adam_gap_std"])
        wp = float(row["wilcoxon_p"])
        cd = float(row["cohens_d"])
        dr = row["wilcoxon_direction"]
        csv_rows.append([model, nq, rp, pp, round(sm, 6), round(ss, 6), round(am, 6), round(asd, 6), wp, cd, dr])
        md_lines.append(f"| {model} | {nq} | {rp} | {pp} | {sm:.4f} ± {ss:.4f} | {am:.4f} ± {asd:.4f} | {wp:.4g} | {cd:.3f} | {dr} |")
        p_tex = "$<10^{-4}$" if wp < 1e-4 else f"${wp:.4f}$"
        tex_lines.append(f"{model} & {nq} & {rp} & {pp} & {sm:.4f} $\\pm$ {ss:.4f} & {am:.4f} $\\pm$ {asd:.4f} & {p_tex} & {dr} ($d={cd:.2f}$) \\\\")

    tex_lines.append(r"\midrule")
    for row in depth_rows:
        if int(row["reps"]) == 3:
            continue
        nq, rp, pp = int(row["n_qubits"]), int(row["reps"]), int(row["p"])
        sm, ss = float(row["sigma_gap_mean"]), float(row["sigma_gap_std"])
        am, asd = float(row["adam_gap_mean"]), float(row["adam_gap_std"])
        csv_rows.append(["XXZ (Depth)", nq, rp, pp, round(sm, 6), round(ss, 6), round(am, 6), round(asd, 6), "", "", "Expressivity check"])
        md_lines.append(f"| XXZ (Depth) | {nq} | {rp} | {pp} | {sm:.4f} ± {ss:.4f} | {am:.4f} ± {asd:.4f} | --- | --- | Expressivity check |")
        tex_lines.append(f"XXZ (Depth) & {nq} & {rp} & {pp} & {sm:.4f} $\\pm$ {ss:.4f} & {am:.4f} $\\pm$ {asd:.4f} & --- & Expressivity check \\\\")

    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])

    for d in out_dirs:
        with open(os.path.join(d, "table_scaling_consolidated.csv"), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(csv_rows)
        with open(os.path.join(d, "table_scaling_consolidated.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        with open(os.path.join(d, "table_scaling_consolidated.tex"), "w", encoding="utf-8") as f:
            f.write("\n".join(tex_lines) + "\n")
        print(f"  Saved scaling tables in: {d}")


if __name__ == "__main__":
    generate_consolidated_scaling("sigma_data/scaling_results", ["figures", "sigma_data/scaling_results"])
