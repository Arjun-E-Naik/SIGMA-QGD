"""
Consolidate 20-seed (seeds 0..19) comparisons between SIGMA-QGD, positive-part
Diag-Hessian, Diag-Hessian-Abs, and Diag-Hessian-Sqrt across all 6 regimes.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REGIMES = [
    ("tfim_10q", "TFIM 10q", "sigma_data/benchmark_10q/TFIM/run_summaries_benchmark_tfim_10q.csv", "sigma_data/revision/run_summaries_rev_diag_bench_tfim_10q.csv"),
    ("tfim_12q", "TFIM 12q", "sigma_data/benchmark_12q/TFIM/run_summaries_benchmark_tfim_12q.csv", "sigma_data/revision/run_summaries_rev_diag_bench_tfim_12q.csv"),
    ("xxz_10q",  "XXZ 10q",  "sigma_data/benchmark_10q/XXZ/run_summaries_benchmark_xxz_10q.csv",   "sigma_data/revision/run_summaries_rev_diag_bench_xxz_10q.csv"),
    ("xxz_12q",  "XXZ 12q",  "sigma_data/benchmark_12q/XXZ/run_summaries_benchmark_xxz_12q.csv",   "sigma_data/revision/run_summaries_rev_diag_bench_xxz_12q.csv"),
    ("chem_lih", "LiH 6q",   "sigma_data/chemical_runs/LiH_run/run_summaries_benchmark_chem_lih.csv", "sigma_data/revision/run_summaries_rev_diag_bench_chem_lih.csv"),
    ("chem_h4",  "H4 8q",    "sigma_data/chemical_runs/H4_run/run_summaries_benchmark_chem_h4.csv",    "sigma_data/revision/run_summaries_rev_diag_bench_chem_h4.csv"),
]


def _load_method_gaps(path: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = r["method"].strip()
            s = int(r["seed"])
            out.setdefault(m, {})[s] = float(r["gap"])
    return out


def _load_method_lrs(path: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                out[r["method"].strip()] = float(r["lr"])
            except (TypeError, ValueError):
                continue
    return out


def _holm_adjust(pvals: list[float]) -> list[float]:
    k = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * k
    running = 0.0
    for rank, (idx, p) in enumerate(indexed):
        val = min(1.0, p * (k - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def main():
    rows = []
    for key, label, base_rel, rev_rel in REGIMES:
        base_path = os.path.join(PROJECT_ROOT, base_rel)
        rev_path = os.path.join(PROJECT_ROOT, rev_rel)
        if not os.path.exists(rev_path):
            raise FileNotFoundError(f"Missing completed revision summary: {rev_path}")

        bg = _load_method_gaps(base_path)
        bl = _load_method_lrs(base_path)
        rg = _load_method_gaps(rev_path)
        rl = _load_method_lrs(rev_path)

        seeds = list(range(20))
        sig_gaps = np.array([bg["SIGMA-QGD v9.0"][s] for s in seeds], dtype=float)
        variants = [
            ("Diag-Hessian", bg["Diag-Hessian"], bl["Diag-Hessian"]),
            ("Diag-Hessian-Abs", rg["Diag-Hessian-Abs"], rl["Diag-Hessian-Abs"]),
            ("Diag-Hessian-Sqrt", rg["Diag-Hessian-Sqrt"], rl["Diag-Hessian-Sqrt"]),
        ]

        raw_ps = []
        stats_tmp = []
        for mname, mdict, mlr in variants:
            mg = np.array([mdict[s] for s in seeds], dtype=float)
            diff = sig_gaps - mg
            if np.allclose(diff, 0.0):
                p_val = 1.0
            else:
                _, p_val = stats.wilcoxon(sig_gaps, mg, alternative="two-sided")
            sd = float(np.std(diff, ddof=1))
            d_val = float(np.mean(diff) / sd) if sd > 1e-14 else 0.0
            raw_ps.append(float(p_val))
            stats_tmp.append((mname, mlr, mg, float(p_val), d_val))

        holm_ps = _holm_adjust(raw_ps)
        rows.append({
            "regime": label,
            "method": "SIGMA-QGD",
            "lr": bl["SIGMA-QGD v9.0"],
            "mean": float(np.mean(sig_gaps)),
            "std": float(np.std(sig_gaps, ddof=0)),
            "median": float(np.median(sig_gaps)),
            "iqr": float(np.percentile(sig_gaps, 75) - np.percentile(sig_gaps, 25)),
            "chem_acc": int(np.sum(sig_gaps < 0.0016)) if key.startswith("chem_") else -1,
            "p_raw": float("nan"),
            "p_holm_3": float("nan"),
            "cohens_d": float("nan"),
        })
        for (mname, mlr, mg, p_raw, d_val), p_holm in zip(stats_tmp, holm_ps):
            rows.append({
                "regime": label,
                "method": mname,
                "lr": mlr,
                "mean": float(np.mean(mg)),
                "std": float(np.std(mg, ddof=0)),
                "median": float(np.median(mg)),
                "iqr": float(np.percentile(mg, 75) - np.percentile(mg, 25)),
                "chem_acc": int(np.sum(mg < 0.0016)) if key.startswith("chem_") else -1,
                "p_raw": p_raw,
                "p_holm_3": p_holm,
                "cohens_d": d_val,
            })

    out_csv = os.path.join(PROJECT_ROOT, "sigma_data", "revision", "diag_hessian_variants_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {out_csv}")
    for r in rows:
        p_s = "---" if np.isnan(r["p_raw"]) else f"p_raw={r['p_raw']:.4g}, p_holm3={r['p_holm_3']:.4g}, d={r['cohens_d']:.3f}"
        ca = f", chem_acc={r['chem_acc']}/20" if r["chem_acc"] >= 0 else ""
        print(f"{r['regime']:8s} | {r['method']:18s} | lr={r['lr']:<4g} | {r['mean']:.4f} +/- {r['std']:.4f} (med={r['median']:.4f}, iqr={r['iqr']:.4f}{ca}) | {p_s}")


if __name__ == "__main__":
    main()
