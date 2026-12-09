"""
Generate publication-quality consolidated Molecular Chemistry VQE figure and tables
for LiH (STO-3G, 6q) and Linear H4 (STO-3G, 8q) across all 10 standard optimizers (20 seeds):
  1. Consolidated 2x2 Vector Figure (PDF + PNG at 300 DPI):
     - (a) LiH 6q Convergence Trajectory (mean log energy gap + IQR shading)
     - (b) H4 8q Convergence Trajectory (mean log energy gap + IQR shading)
     - (c) LiH 6q Final Energy-Gap Boxplots + Chemical Accuracy threshold (1.6 mHa)
     - (d) H4 8q Final Energy-Gap Boxplots
  2. Consolidated LaTeX, Markdown, and CSV tables (including LR sweep best LRs,
     mean +/- std, median (IQR), chemical accuracy rate < 1.6 mHa, and Holm p-values).
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigma_qgd.style import COLOURS, LINES, LW, MARKERS, BENCHMARK_METHODS


def _load_chem_regime(base_dir: str, sub: str, tag: str, prefix: str, exact_fallback: float):
    rdir = os.path.join(base_dir, sub)
    bench_csv = None
    for fn in os.listdir(rdir):
        if fn.startswith("benchmark_") and fn.endswith(".csv"):
            bench_csv = os.path.join(rdir, fn)
            break
    sig_csv = os.path.join(rdir, f"significance_tests_{tag}.csv")
    sum_csv = os.path.join(rdir, f"run_summaries_{tag}.csv")
    npz_path = os.path.join(rdir, f"trajectories_{tag}.npz")

    sig_map = {}
    if os.path.exists(sig_csv):
        with open(sig_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sig_map[r["baseline"].strip()] = r

    seed_gaps = defaultdict(list)
    if os.path.exists(sum_csv):
        with open(sum_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                seed_gaps[r["method"].strip()].append(float(r["gap"]))

    summary = {}
    exact_E = exact_fallback
    if bench_csv and os.path.exists(bench_csv):
        with open(bench_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                m = r["method"].strip()
                exact_E = float(r.get("exact_E", exact_fallback))
                sg = np.array(seed_gaps.get(m, []), dtype=float)
                med = float(np.median(sg)) if len(sg) else float("nan")
                iqr = float(np.percentile(sg, 75) - np.percentile(sg, 25)) if len(sg) else float("nan")
                chem_acc = int(np.sum(sg < 0.0016)) if len(sg) else 0
                sig = sig_map.get(m, {})
                summary[m] = {
                    "lr": r.get("lr", "N/A"),
                    "gap_mean": float(r["gap_mean"]),
                    "gap_std": float(r["gap_std"]),
                    "median": med,
                    "iqr": iqr,
                    "min_gap": float(np.min(sg)) if len(sg) else float("nan"),
                    "chem_acc": chem_acc,
                    "n_seeds": int(r.get("n_seeds", 20)),
                    "circuits": int(round(float(r["circuits_mean"]))),
                    "p_value": sig.get("p_value", "---"),
                    "p_value_holm": sig.get("p_value_holm", "---"),
                    "cohens_d": sig.get("cohens_d", "---"),
                    "gaps": sg,
                }
    return {"exact_E": exact_E, "prefix": prefix, "summary": summary, "npz": npz_path}


def _fmt_p(p_str: str) -> str:
    if not p_str or p_str == "---":
        return "---"
    val = float(p_str)
    if val < 1e-4:
        return "$< 10^{-4}$"
    return f"{val:.4f}"


def plot_consolidated_chemistry(lih_data: dict, h4_data: dict, out_dirs: list[str]) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
    specs = [
        (0, lih_data, "(a) LiH (STO-3G, 6q, $p=18$): Convergence", True),
        (1, h4_data,  "(b) Linear H$_4$ (STO-3G, 8q, $p=24$): Convergence", True),
    ]

    # Top row: Convergence trajectories
    for col, reg, title, use_log in specs:
        ax = axes[0, col]
        z = np.load(reg["npz"])
        pref = reg["prefix"]
        exact_E = reg["exact_E"]
        for m in BENCHMARK_METHODS:
            safe_m = m.replace(" ", "_").replace(".", "")
            key = next((c for c in (f"{pref}__{m}__energy", f"{pref}__{safe_m}__energy") if c in z.files), None)
            if key is None:
                continue
            arr = z[key]
            gaps = np.abs(arr - exact_E)
            mean_g = np.mean(gaps, axis=0)
            q25 = np.percentile(gaps, 25, axis=0)
            q75 = np.percentile(gaps, 75, axis=0)
            steps = np.arange(1, arr.shape[1] + 1)
            c = COLOURS.get(m, "#555555")
            is_sig = "SIGMA" in m
            lbl = "SIGMA-QGD v9.0" if is_sig else m
            ax.plot(
                steps, mean_g,
                color=c, linestyle=LINES.get(m, "-"), linewidth=LW.get(m, 1.8),
                marker=MARKERS.get(m, "o"), markevery=25, markersize=5.2 if is_sig else 3.8,
                label=lbl if col == 0 else None,
                zorder=10 if is_sig else 4, alpha=0.95 if is_sig else 0.85,
            )
            if is_sig or m in ("Diag-Hessian", "Adam", "Diag-QNG"):
                ax.fill_between(
                    steps,
                    np.maximum(q25, 1e-4 if use_log else -1e9),
                    np.maximum(q75, 1e-4 if use_log else -1e9),
                    color=c, alpha=0.14 if is_sig else 0.06, zorder=2,
                )
        if col == 0:
            ax.axhline(0.0016, color="#222222", linestyle="--", linewidth=1.0, alpha=0.7)
            ax.text(198, 0.0019, "Chem. Acc. (1.6 mHa)", ha="right", va="bottom", fontsize=7.8, color="#222222")
        ax.set_yscale("log")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Optimization Step $t$")
        if col == 0:
            ax.set_ylabel("Mean Energy Gap $|E(t) - E_0|$ (Ha)")
        ax.grid(True, which="both", linestyle=":", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=5,
        bbox_to_anchor=(0.5, 0.515), framealpha=0.95, fontsize=8.4,
    )

    # Bottom row: Final distributions (boxplots + jittered seeds)
    box_specs = [
        (0, lih_data, "(c) LiH (6q) Final Gap Distribution ($N=20$ Seeds)", True),
        (1, h4_data,  "(d) Linear H$_4$ (8q) Final Gap Distribution ($N=20$ Seeds)", False),
    ]
    order = sorted(
        BENCHMARK_METHODS,
        key=lambda m: lih_data["summary"][m]["gap_mean"],
    )
    short_lbl = [
        ("SIGMA-\nQGD" if "SIGMA" in m else m.replace("Diag-", "Diag-\n").replace("AdaBelief", "Ada-\nBelief").replace("RMSProp", "RMS-\nProp"))
        for m in order
    ]

    rng = np.random.default_rng(42)
    for col, reg, title, show_chem in box_specs:
        ax = axes[1, col]
        cur_order = sorted(BENCHMARK_METHODS, key=lambda m: reg["summary"][m]["gap_mean"])
        cur_labels = [
            ("SIGMA-\nQGD" if "SIGMA" in m else m.replace("Diag-", "Diag-\n").replace("AdaBelief", "Ada-\nBelief").replace("RMSProp", "RMS-\nProp"))
            for m in cur_order
        ]
        vals = [reg["summary"][m]["gaps"] for m in cur_order]
        pos = np.arange(1, len(cur_order) + 1)
        bp = ax.boxplot(
            vals, positions=pos, widths=0.56, patch_artist=True, showfliers=False,
            medianprops=dict(color="#111111", linewidth=1.6),
            whiskerprops=dict(color="#444444", linewidth=1.0),
            capprops=dict(color="#444444", linewidth=1.0),
        )
        for patch, m in zip(bp["boxes"], cur_order):
            patch.set_facecolor(COLOURS.get(m, "#888888"))
            patch.set_alpha(0.68 if "SIGMA" not in m else 0.85)
            patch.set_edgecolor("#222222")
        for x_i, arr, m in zip(pos, vals, cur_order):
            jitter = rng.uniform(-0.14, 0.14, size=len(arr))
            ax.scatter(
                np.full_like(arr, x_i, dtype=float) + jitter, arr,
                color=COLOURS.get(m, "#555555"), edgecolor="#111111", linewidth=0.35,
                s=16, alpha=0.82, zorder=5,
            )
            ax.scatter([x_i], [np.mean(arr)], marker="D", color="#C81E1E", s=24, zorder=8)

        if show_chem:
            ax.axhline(0.0016, color="#222222", linestyle="--", linewidth=1.0, alpha=0.75)
            ax.text(len(cur_order) + 0.4, 0.012, "1.6 mHa", ha="right", va="bottom", fontsize=7.6, color="#222222")
        ax.set_xticks(pos)
        ax.set_xticklabels(cur_labels, fontsize=7.8)
        ax.set_title(title, fontweight="bold")
        if col == 0:
            ax.set_ylabel("Final Energy Gap $|E(\\boldsymbol{\\theta}^*) - E_0|$ (Ha)")
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout()
    fig.subplots_adjust(hspace=0.42)
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        png_out = os.path.join(d, "fig_chemistry_consolidated.png")
        pdf_out = os.path.join(d, "fig_chemistry_consolidated.pdf")
        fig.savefig(png_out, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_out, format="pdf", bbox_inches="tight")
        print(f"  [CHEMISTRY] Saved -> {png_out} and {pdf_out}")
    plt.close(fig)


def write_consolidated_tables(lih_data: dict, h4_data: dict, out_dirs: list[str]) -> None:
    md_lines = [
        "# Consolidated Molecular Chemistry VQE Benchmarks (N=20 Seeds, 10 Optimizers)",
        "",
        f"- **LiH (STO-3G, 6q, $p=18$, 62 Pauli terms):** $E_0 = {lih_data['exact_E']:.6f}$ Ha, 200 steps (`7,400` circuits for $2p+1$ methods; `11,200` for Diag-QNG)",
        f"- **Linear H4 (STO-3G, 8q, $p=24$, 185 Pauli terms):** $E_0 = {h4_data['exact_E']:.6f}$ Ha, 200 steps (`9,800` circuits for $2p+1$ methods; `14,800` for Diag-QNG)",
        "",
        "| Optimizer | LiH $\\eta^*$ | LiH Mean ± Std (Ha) | LiH Med (IQR) | LiH $<1.6$ mHa | LiH $p_{\\text{Holm}}$ | H4 $\\eta^*$ | H4 Mean ± Std (Ha) | H4 Med (IQR) | H4 $p_{\\text{Holm}}$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    csv_rows = []
    tex_rows = []
    for m in BENCHMARK_METHODS:
        l = lih_data["summary"][m]
        h = h4_data["summary"][m]
        lbl = "\\textbf{SIGMA-QGD}" if "SIGMA" in m else m
        md_lines.append(
            f"| {lbl} | {l['lr']} | {l['gap_mean']:.4f} ± {l['gap_std']:.4f} | "
            f"{l['median']:.4f} ({l['iqr']:.4f}) | {l['chem_acc']}/20 | {_fmt_p(l['p_value_holm'])} | "
            f"{h['lr']} | {h['gap_mean']:.4f} ± {h['gap_std']:.4f} | "
            f"{h['median']:.4f} ({h['iqr']:.4f}) | {_fmt_p(h['p_value_holm'])} |"
        )
        csv_rows.append([
            m, l["lr"], f"{l['gap_mean']:.6f}", f"{l['gap_std']:.6f}", f"{l['median']:.6f}", f"{l['iqr']:.6f}",
            f"{l['chem_acc']}/20", l["p_value_holm"], l["circuits"],
            h["lr"], f"{h['gap_mean']:.6f}", f"{h['gap_std']:.6f}", f"{h['median']:.6f}", f"{h['iqr']:.6f}",
            h["p_value_holm"], h["circuits"],
        ])
        tex_rows.append(
            f"{lbl} & {l['lr']} & {l['gap_mean']:.4f} $\\pm$ {l['gap_std']:.4f} & {l['chem_acc']}/20 & {_fmt_p(l['p_value_holm'])} & "
            f"{h['lr']} & {h['gap_mean']:.4f} $\\pm$ {h['gap_std']:.4f} & {_fmt_p(h['p_value_holm'])} \\\\"
        )

    tex_content = "\n".join([
        "% Consolidated Molecular Chemistry Benchmarks (LiH 6q and H4 8q)",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\small",
        "\\caption{Molecular chemistry VQE benchmarks on LiH ($6$ qubits, $p=18$, $E_0=-7.863717$~Ha) and linear H$_4$ ($8$ qubits, $p=24$, $E_0=-2.166387$~Ha) across $N=20$ seeds ($200$ steps). Learning rates $\\eta^*$ were selected on $15$ disjoint seeds ($1000$--$1014$).}",
        "\\label{tab:chemistry_consolidated}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\multirow{2}{*}{\\textbf{Optimizer}} & \\multicolumn{4}{c}{\\textbf{LiH (STO-3G, 6q)}} & \\multicolumn{3}{c}{\\textbf{Linear H$_4$ (STO-3G, 8q)}} \\\\",
        "\\cmidrule(lr){2-5} \\cmidrule(lr){6-8}",
        "& $\\eta^*$ & $\\Delta E \\pm \\sigma$ & $<1.6$ mHa & $p_{\\text{Holm}}$ & $\\eta^*$ & $\\Delta E \\pm \\sigma$ & $p_{\\text{Holm}}$ \\\\",
        "\\midrule",
        *tex_rows,
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ])

    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "table_chemistry_consolidated.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        with open(os.path.join(d, "table_chemistry_consolidated.tex"), "w", encoding="utf-8") as f:
            f.write(tex_content + "\n")
        with open(os.path.join(d, "table_chemistry_consolidated.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "Method", "LiH_LR", "LiH_Gap_Mean", "LiH_Gap_Std", "LiH_Median", "LiH_IQR",
                "LiH_ChemAcc", "LiH_p_Holm", "LiH_Circuits",
                "H4_LR", "H4_Gap_Mean", "H4_Gap_Std", "H4_Median", "H4_IQR",
                "H4_p_Holm", "H4_Circuits",
            ])
            w.writerows(csv_rows)
        print(f"  [CHEMISTRY] Saved tables -> {d}")


def main() -> None:
    base_dir = "sigma_data/chemical_runs"
    out_dirs = ["figures", base_dir]
    lih_data = _load_chem_regime(base_dir, "LiH_run", "benchmark_chem_lih", "lih_6q", -7.863717)
    h4_data  = _load_chem_regime(base_dir, "H4_run",  "benchmark_chem_h4",  "h4_8q",  -2.166387)
    plot_consolidated_chemistry(lih_data, h4_data, out_dirs)
    write_consolidated_tables(lih_data, h4_data, out_dirs)


if __name__ == "__main__":
    main()
