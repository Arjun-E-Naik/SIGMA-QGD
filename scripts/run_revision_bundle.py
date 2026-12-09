"""
Single-command orchestrator for all QIP major-revision Kaggle experiments.

Usage:
    python scripts/run_revision_bundle.py
    python run_all_results.py --stage revision

Runs cleanly within a single Kaggle CPU session (< 12 hours, workers=auto):
  1. XXZ 12q zero-extra-circuit descent safeguard 15-seed comparison
  2. LiH 6q and H4 8q (c, lambda_reg) sensitivity sweeps (10 tuning seeds)
  3. TFIM 10q and XXZ 10q adaptive finite-shot cross-covariance decomposition
  4. Upper LR boundary check (lr=0.2) across all 6 regimes and 7 LR-tunable baselines
  5. Diag-Hessian-Abs & Diag-Hessian-Sqrt LR sweeps across all 6 regimes
  6. Diag-Hessian-Abs & Diag-Hessian-Sqrt 20-seed evaluations across all 6 regimes
  7. Auto-triggered 20-seed re-evaluation for any baseline where lr=0.2 beats prior best
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time
import zipfile

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(PROJECT_ROOT, "configs")
DRIVER_SCRIPT = os.path.join(PROJECT_ROOT, "scripts", "run_experiment.py")

IS_KAGGLE = (
    "KAGGLE_KERNEL_RUN_TYPE" in os.environ
    or os.path.exists("/kaggle/working")
)
DEFAULT_RESULTS_DIR = (
    "/kaggle/working/sigma_qgd_results"
    if IS_KAGGLE
    else os.path.join(os.path.dirname(PROJECT_ROOT), "sigma_qgd_results")
)

# Verified historical best tuning gaps across seeds 1000..1014 on grid [0.001..0.1]
PRIOR_BEST_TUNING = {
    "tfim_10q": {
        "SIGMA-QGD v9.0": 0.008862,
        "Adam": 0.070706,
        "AdaBelief": 0.059879,
        "RMSProp": 0.356185,
        "Yogi": 0.077179,
        "Diag-Hessian": 0.435048,
        "Diag-QNG": 0.034359,
    },
    "tfim_12q": {
        "SIGMA-QGD v9.0": 0.023441,
        "Adam": 0.208058,
        "AdaBelief": 0.181449,
        "RMSProp": 0.506145,
        "Yogi": 0.228908,
        "Diag-Hessian": 0.561659,
        "Diag-QNG": 0.057240,
    },
    "xxz_10q": {
        "SIGMA-QGD v9.0": 1.482068,
        "Adam": 2.083415,
        "AdaBelief": 1.947223,
        "RMSProp": 1.913789,
        "Yogi": 2.047017,
        "Diag-Hessian": 2.307316,
        "Diag-QNG": 1.672756,
    },
    "xxz_12q": {
        "SIGMA-QGD v9.0": 1.972429,
        "Adam": 2.519092,
        "AdaBelief": 2.499632,
        "RMSProp": 2.363821,
        "Yogi": 2.634076,
        "Diag-Hessian": 2.704728,
        "Diag-QNG": 1.984096,
    },
    "chem_lih": {
        "SIGMA-QGD v9.0": 0.061273,
        "Adam": 0.116177,
        "AdaBelief": 0.119739,
        "RMSProp": 0.131667,
        "Yogi": 0.092568,
        "Diag-Hessian": 0.112891,
        "Diag-QNG": 0.149471,
    },
    "chem_h4": {
        "SIGMA-QGD v9.0": 0.262258,
        "Adam": 0.494217,
        "AdaBelief": 0.410113,
        "RMSProp": 0.348406,
        "Yogi": 0.471497,
        "Diag-Hessian": 0.342986,
        "Diag-QNG": 0.587303,
    },
}

REGIME_SPECS = [
    ("tfim_10q", "tfim", 10, "TFIM_J1_h0.5"),
    ("tfim_12q", "tfim", 12, "TFIM_J1_h0.5"),
    ("xxz_10q", "xxz", 10, "XXZ_Jxy1_Jz0.5_h0.1"),
    ("xxz_12q", "xxz", 12, "XXZ_Jxy1_Jz0.5_h0.1"),
    ("chem_lih", "lih", 6, "LiH_STO-3G_6q"),
    ("chem_h4", "h4", 8, "H4_STO-3G_8q"),
]


def _run_cfg(cfg_path: str, expected_csv: str, results_dir: str, workers: str | None) -> dict:
    """Execute one YAML config with resume check and timing summary."""
    t0 = time.time()
    if expected_csv and os.path.exists(expected_csv):
        print(f"  [Skip] Already exists: {os.path.basename(expected_csv)}")
        return {"config": os.path.basename(cfg_path), "status": "skipped_existing", "elapsed_s": 0.0}

    cmd = [sys.executable, DRIVER_SCRIPT, "--config", cfg_path, "--results-dir", results_dir, "--no-plots"]
    if workers is not None:
        cmd.extend(["--workers", str(workers)])

    print(f"\n{'#'*78}")
    print(f"  [Revision Bundle] Running {os.path.basename(cfg_path)}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'#'*78}", flush=True)

    ret = subprocess.run(cmd)
    elapsed = time.time() - t0
    if ret.returncode != 0:
        raise RuntimeError(f"Config failed (exit={ret.returncode}): {cfg_path}")

    return {"config": os.path.basename(cfg_path), "status": "completed", "elapsed_s": round(elapsed, 2)}


def _check_auto_lr02(data_dir: str, results_dir: str, workers: str | None) -> list[dict]:
    """Trigger 20-seed evaluation for any baseline where lr=0.2 beats its prior best LR."""
    logs = []
    for reg_key, ht, nq, safe_ham in REGIME_SPECS:
        sum_csv = os.path.join(data_dir, f"lr_sweep_summary_rev_lr_boundary_{reg_key}.csv")
        if not os.path.exists(sum_csv):
            continue
        winners = []
        prior_map = PRIOR_BEST_TUNING[reg_key]
        with open(sum_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                m = row["method"].strip()
                gap_02 = float(row["best_gap"])
                if m in prior_map and gap_02 < prior_map[m] - 1e-6:
                    winners.append((m, gap_02, prior_map[m]))
        if not winners:
            continue

        print(f"\n  [Auto lr=0.2 Triggered] {reg_key}: {winners}")
        winning_methods = [w[0] for w in winners]
        lr_dict = {m: 0.2 for m in winning_methods if m != "SIGMA-QGD v9.0"}
        sigma_dict = {"eta_0": 0.2, "multiplier": 0.5, "lambda_reg": 0.005, "use_restarts": False}
        tag = f"rev_auto_lr02_{reg_key}"
        auto_cfg_path = os.path.join(results_dir, f"{tag}.yaml")
        cfg_obj = {
            "experiment": "benchmark",
            "hamiltonian": ht,
            "n_qubits": nq,
            "reps": 3,
            "n_seeds": 20,
            "seed_offset": 0,
            "max_steps": 200,
            "workers": "auto",
            "methods": winning_methods,
            "sigma_qgd": sigma_dict,
            "baselines": {"use_optimal_lrs": False, "lr_by_method": lr_dict},
            "out_tag": tag,
        }
        with open(auto_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_obj, f, sort_keys=False)

        expected_csv = os.path.join(data_dir, f"benchmark_{safe_ham}_{tag}.csv")
        rec = _run_cfg(auto_cfg_path, expected_csv, results_dir, workers)
        rec["triggered_methods"] = winners
        logs.append(rec)
    return logs


def _package_results_zip(results_dir: str, out_zip: str) -> None:
    """Archive all revision CSV/JSON outputs into a single downloadable zip."""
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(results_dir):
            for fn in sorted(files):
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, os.path.dirname(results_dir))
                zf.write(full, rel)
    print(f"\n  [Archive] Revision results packaged -> {out_zip}")


def main():
    parser = argparse.ArgumentParser(description="Run all QIP revision experiments in one command.")
    parser.add_argument("--results-dir", "-r", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--workers", "-w", default=None, help="Override worker count ('auto' or int)")
    parser.add_argument("--skip-archive", action="store_true", help="Do not create sigma_revision_results.zip")
    args = parser.parse_args()

    results_dir = args.results_dir
    data_dir = os.path.join(results_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    schedule = [
        ("rev_safeguard_xxz_12q.yaml", os.path.join(data_dir, "benchmark_XXZ_Jxy1_Jz0.5_h0.1_rev_safeguard_xxz_12q.csv")),
        ("rev_sens_chem_lih.yaml", os.path.join(data_dir, "sensitivity_sweep_rev_sens_chem_lih.csv")),
        ("rev_sens_chem_h4.yaml", os.path.join(data_dir, "sensitivity_sweep_rev_sens_chem_h4.csv")),
        ("rev_crosscov_tfim_10q.yaml", os.path.join(data_dir, "adaptive_crosscov_summary_rev_crosscov_tfim_10q.csv")),
        ("rev_crosscov_xxz_10q.yaml", os.path.join(data_dir, "adaptive_crosscov_summary_rev_crosscov_xxz_10q.csv")),
    ]
    for reg_key, _, _, _ in REGIME_SPECS:
        schedule.append((
            f"rev_lr_boundary_{reg_key}.yaml",
            os.path.join(data_dir, f"lr_sweep_summary_rev_lr_boundary_{reg_key}.csv"),
        ))
    for reg_key, _, _, _ in REGIME_SPECS:
        schedule.append((
            f"rev_diag_lr_{reg_key}.yaml",
            os.path.join(data_dir, f"lr_sweep_summary_rev_diag_lr_{reg_key}.csv"),
        ))
    for reg_key, _, _, safe_ham in REGIME_SPECS:
        schedule.append((
            f"rev_diag_bench_{reg_key}.yaml",
            os.path.join(data_dir, f"benchmark_{safe_ham}_rev_diag_bench_{reg_key}.csv"),
        ))

    bundle_t0 = time.time()
    records = []
    for cfg_file, expected_csv in schedule:
        cfg_path = os.path.join(CONFIG_DIR, cfg_file)
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(f"Missing revision config: {cfg_path}")
        records.append(_run_cfg(cfg_path, expected_csv, results_dir, args.workers))

    records.extend(_check_auto_lr02(data_dir, results_dir, args.workers))

    total_elapsed = round(time.time() - bundle_t0, 2)
    manifest = {
        "completed_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "total_elapsed_s": total_elapsed,
        "results_dir": results_dir,
        "stages": records,
    }
    manifest_path = os.path.join(data_dir, "revision_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    if not args.skip_archive:
        zip_dir = "/kaggle/working" if IS_KAGGLE else os.path.dirname(results_dir)
        os.makedirs(zip_dir, exist_ok=True)
        _package_results_zip(results_dir, os.path.join(zip_dir, "sigma_revision_results.zip"))

    print(f"\n  ALL REVISION STAGES COMPLETED in {total_elapsed / 60:.1f} min.")
    print(f"  Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
