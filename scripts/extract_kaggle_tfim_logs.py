"""
Extract missing 20-seed TFIM benchmark rows from Kaggle console logs and merge
them with existing QN-SPSA TFIM and XXZ rows in sigma_data/benchmark_{10q,12q}/.
"""

from __future__ import annotations

import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from sigma_qgd.analysis.stats import holm_bonferroni_correction, wilcoxon_pairwise

EXACT_E = {
    10: -10.635604,
    12: -12.762569,
}

TFIM_HAM_NAME = "TFIM (J=1, h=0.5)"

ROW_RE = re.compile(
    r"✓\s+(.+?)\s+(?:\[Seed\s+\d+\]\s+)?E=([-+\d.]+)\s+gap=([-+\d.]+)"
    r"\s+circ=([\d,]+)\s+steps=(\d+)\s+t=([\d.]+)s"
)


def parse_tfim_rows_from_log(log_path: Path, n_qubits: int, lr_map: dict[str, str]) -> list[dict]:
    """Parse per-seed TFIM completion records from a Kaggle benchmark log."""
    exact_e = EXACT_E[n_qubits]
    cur_ham = None
    cur_seed = None
    extracted: list[dict] = []

    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "TFIM (J=1, h=0.5)  |" in line:
            cur_ham = "TFIM"
        elif "XXZ (Jxy=1, Jz=0.5, h=0.1)  |" in line:
            cur_ham = "XXZ"
        elif "Seed " in line and "|theta0|=" in line:
            m_seed = re.search(r"Seed\s+(\d+)\s+", line)
            if m_seed:
                cur_seed = int(m_seed.group(1))

        if cur_ham != "TFIM" or cur_seed is None:
            continue

        m = ROW_RE.search(line)
        if not m:
            continue

        method = m.group(1).strip()
        if method == "QN-SPSA":
            # Use the updated Gacon rank-2 QN-SPSA rows already saved in run_summaries.
            continue

        e_printed = float(m.group(2))
        gap = float(m.group(3))
        circ = int(m.group(4).replace(",", ""))
        steps = int(m.group(5))
        wall_time = float(m.group(6))

        # Reconstruct 5-decimal energy_opt from gap relative to exact_E and check consistency.
        energy_opt = round(exact_e + gap, 6)
        assert abs(energy_opt - e_printed) <= 1.5e-4, (
            f"Mismatch for {method} seed {cur_seed}: {energy_opt} vs {e_printed}"
        )

        extracted.append(
            {
                "ham": TFIM_HAM_NAME,
                "method": method,
                "seed": str(cur_seed),
                "n_qubits": str(n_qubits),
                "n_seeds": "20",
                "lr": lr_map.get(method, "N/A"),
                "energy_opt": str(energy_opt),
                "exact_E": str(exact_e),
                "gap": str(round(gap, 6)),
                "n_circuits": str(circ),
                "n_steps": str(steps),
                "wall_time": str(round(wall_time, 3)),
            }
        )

    return extracted


def process_qubit_regime(n_qubits: int, log_path: Path) -> None:
    q_dir = PROJECT_ROOT / "sigma_data" / f"benchmark_{n_qubits}q"
    tfim_csv = q_dir / f"benchmark_TFIM_J1_h0.5_benchmark_both_{n_qubits}q.csv"
    run_sum_plural = q_dir / f"run_summaries_benchmark_both_{n_qubits}q.csv"
    run_sum_singular = q_dir / f"run_summary_benchmark_both_{n_qubits}q.csv"
    sig_csv = q_dir / f"significance_tests_benchmark_both_{n_qubits}q.csv"

    with open(tfim_csv, encoding="utf-8") as f:
        tfim_summary = {r["method"]: r for r in csv.DictReader(f)}
    lr_map = {m: r["lr"] for m, r in tfim_summary.items()}

    tfim_extracted = parse_tfim_rows_from_log(log_path, n_qubits, lr_map)
    by_method = defaultdict(list)
    for row in tfim_extracted:
        by_method[row["method"]].append(float(row["gap"]))

    assert len(by_method) == 10, f"Expected 10 non-QNSPSA TFIM methods, got {len(by_method)}"
    for method, gaps in by_method.items():
        assert len(gaps) == 20, f"{method}: expected 20 seeds, got {len(gaps)}"
        csv_mean = float(tfim_summary[method]["gap_mean"])
        log_mean = float(np.mean(gaps))
        assert abs(csv_mean - log_mean) < 2e-5, (
            f"{n_qubits}q {method}: log mean {log_mean:.6f} != CSV mean {csv_mean:.6f}"
        )

    with open(run_sum_plural, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    kept_rows = [
        r
        for r in existing_rows
        if ("XXZ" in r["ham"]) or (r["ham"] == TFIM_HAM_NAME and r["method"] == "QN-SPSA")
    ]
    merged_rows = tfim_extracted + kept_rows
    merged_rows.sort(key=lambda r: (0 if "TFIM" in r["ham"] else 1, int(r["seed"]), r["method"]))

    assert len(merged_rows) == 440, f"Expected 440 total rows, got {len(merged_rows)}"

    for out_path in (run_sum_plural, run_sum_singular):
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(merged_rows)
        print(f"Wrote {len(merged_rows)} rows -> {out_path}")

    # Recompute TFIM QN-SPSA significance row cleanly (and update TFIM Holm p-values)
    sigma_tfim = [
        float(r["gap"])
        for r in sorted(
            [x for x in merged_rows if x["ham"] == TFIM_HAM_NAME and x["method"] == "SIGMA-QGD v9.0"],
            key=lambda x: int(x["seed"]),
        )
    ]
    qnspsa_tfim = [
        float(r["gap"])
        for r in sorted(
            [x for x in merged_rows if x["ham"] == TFIM_HAM_NAME and x["method"] == "QN-SPSA"],
            key=lambda x: int(x["seed"]),
        )
    ]

    with open(sig_csv, encoding="utf-8") as f:
        sig_reader = csv.DictReader(f)
        sig_fields = list(sig_reader.fieldnames or [])
        sig_rows = list(sig_reader)

    tfim_indices = [i for i, r in enumerate(sig_rows) if "TFIM" in r["ham"]]
    for i in tfim_indices:
        if sig_rows[i]["baseline"] == "QN-SPSA":
            res = wilcoxon_pairwise(sigma_tfim, qnspsa_tfim, "QN-SPSA")
            assert res is not None
            sig_rows[i]["statistic"] = str(round(float(res["statistic"]), 1))
            sig_rows[i]["p_value"] = f"{res['p_value']:.2e}"
            sig_rows[i]["mean_diff"] = str(res["mean_diff"])
            sig_rows[i]["direction"] = res["direction"]

    raw_tfim_pvals = [float(sig_rows[i]["p_value"]) for i in tfim_indices]
    holm_tfim = holm_bonferroni_correction(raw_tfim_pvals)
    for i, hp in zip(tfim_indices, holm_tfim):
        sig_rows[i]["p_value_holm"] = f"{hp:.2e}" if hp < 1e-4 else str(round(hp, 6))

    with open(sig_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sig_fields)
        writer.writeheader()
        writer.writerows(sig_rows)
    print(f"Updated TFIM QN-SPSA significance stats -> {sig_csv}")


def main() -> None:
    logs = {
        10: Path(r"c:\Users\arjun\Downloads\tfim_xxz_10q_benchmark_log.txt"),
        12: Path(r"c:\Users\arjun\Downloads\tfim_xxz_12q_benchmark_log.txt"),
    }
    for nq, lp in logs.items():
        if not lp.exists():
            raise FileNotFoundError(f"Missing log file: {lp}")
        process_qubit_regime(nq, lp)


if __name__ == "__main__":
    main()
