"""
Main CLI entry point for running experiments.

Usage:
    python scripts/run_experiment.py --config configs/benchmark_tfim_10q.yaml
    python scripts/run_experiment.py --config configs/lr_sweep_tfim_10q.yaml
    python scripts/run_experiment.py --config configs/diagnostics_tfim_10q.yaml
    python scripts/run_experiment.py --config configs/ablation_tfim_10q.yaml
"""

import argparse
import datetime
import io
import json
import os
import platform
import subprocess
import sys

import yaml

for stream in (sys.stdout, sys.stderr):
    if isinstance(stream, io.TextIOWrapper) and stream.encoding and stream.encoding.lower() != "utf-8":
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pennylane as qml
import scipy

from sigma_qgd.problems.hamiltonians import build_hamiltonian, exact_gs
from sigma_qgd.core.logging import ParameterLogger
from sigma_qgd.core.device import make_device
from sigma_qgd.optimizers.registry import KNOWN_METHODS
from sigma_qgd.style import (
    DEFAULT_SEEDS,
    DEFAULT_SIGMA_LAMBDA_REG,
    DEFAULT_SIGMA_MULTIPLIER,
    get_optimal_lr,
)

from sigma_qgd.experiments.benchmark     import run_benchmark
from sigma_qgd.experiments.ablation      import run_ablation, run_precond_variance_ablation
from sigma_qgd.experiments.sensitivity   import run_sensitivity_sweep
from sigma_qgd.experiments.shot_noise    import (
    run_adaptive_crosscov_experiment,
    run_shot_noise_baselines,
    run_shot_noise_experiment,
    run_shot_variance_decomposition,
)
from sigma_qgd.experiments.scaling       import run_scaling_study
from sigma_qgd.experiments.hessian_corr  import run_hessian_correlation_experiment
from sigma_qgd.experiments.cma_sigma     import run_cma_sigma_experiment
from sigma_qgd.experiments.lr_sweep      import run_lr_sweep

from sigma_qgd.analysis.plots import (
    plot_convergence, plot_boxplots, plot_efficiency,
    plot_ablation_heatmap, plot_shot_noise, plot_scaling,
    plot_lr_sweep, plot_sensitivity_sweep,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IS_KAGGLE = (
    "KAGGLE_KERNEL_RUN_TYPE" in os.environ
    or os.path.exists("/kaggle/working")
)
if IS_KAGGLE:
    DEFAULT_RESULTS_DIR = "/kaggle/working/sigma_qgd_results"
else:
    DEFAULT_RESULTS_DIR = os.path.join(
        os.path.dirname(PROJECT_ROOT), "sigma_qgd_results"
    )


def _build_hamiltonian(ham_type: str, n_qubits: int):
    return build_hamiltonian(ham_type, n_qubits)


def _display_ham_name(ham_type: str) -> str:
    ht = ham_type.lower().strip()
    if ht == "tfim":
        return "TFIM (J=1, h=0.5)"
    if ht in ("xxz", "heisenberg", "xyz"):
        return "XXZ (Jxy=1, Jz=0.5, h=0.1)"
    if ht == "lih":
        return "LiH (STO-3G, 6q)"
    if ht == "h4":
        return "H4 (STO-3G, 8q)"
    return ham_type.upper()


def _resolve_tag(tag: str, ht: str, is_both: bool) -> str:
    if not is_both:
        return tag
    if "tfim" in tag:
        return tag.replace("tfim", ht)
    if "xxz" in tag:
        return tag.replace("xxz", ht)
    if "both" in tag:
        return tag.replace("both", ht)
    if tag.endswith(f"_{ht}"):
        return tag
    return f"{tag}_{ht}"


def _validate_methods(methods):
    unknown = [m for m in methods if m not in KNOWN_METHODS]
    if unknown:
        raise ValueError(
            f"Unknown method(s): {unknown}. Valid: {sorted(KNOWN_METHODS)}"
        )
    return methods


def _save_metadata(data_dir: str, tag: str, cfg: dict, gpu_status: str, exact_energies: dict) -> None:
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_sha = "unknown"

    meta = {
        "timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "git_sha": git_sha,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "pennylane": getattr(qml, "__version__", "unknown"),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "backend": gpu_status,
        "exact_energies": exact_energies,
        "config": cfg,
    }
    path = os.path.join(data_dir, f"metadata_{tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  [Audit] Metadata -> {path}")


def main():
    parser = argparse.ArgumentParser(
        description="SIGMA-QGD — run an experiment from a YAML config."
    )
    parser.add_argument("--config", "-c", required=True,
                        help="Path to a YAML config file, e.g. configs/benchmark_tfim_10q.yaml")
    parser.add_argument("--results-dir", "-r", default=None,
                        help=f"Override results directory (default: {DEFAULT_RESULTS_DIR})")
    parser.add_argument("--device", "-d", default=None,
                        choices=["auto", "gpu", "cpu", "qrack", "lightning.gpu", "lightning.qubit", "default.qubit"],
                        help="Force simulation backend (default: auto)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip generating figures (save CSVs only)")
    parser.add_argument("--workers", "-w", default=None,
                        help="Parallel seed worker processes ('auto' or integer, default from YAML or 1)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    exp_type        = cfg.get("experiment", "benchmark").lower()
    ham_type        = cfg.get("hamiltonian", "tfim").lower()
    default_nq      = 6 if ham_type == "lih" else (8 if ham_type == "h4" else 10)
    n_qubits        = cfg.get("n_qubits", default_nq)
    reps            = cfg.get("reps", 3)
    n_seeds         = cfg.get("n_seeds", DEFAULT_SEEDS)
    seed_offset     = int(cfg.get("seed_offset", 0))
    max_steps       = cfg.get("max_steps", 200)
    n_workers       = args.workers if args.workers is not None else cfg.get("workers", 1)
    tag             = cfg.get("out_tag", f"{ham_type}_{n_qubits}q")
    methods         = cfg.get("methods", None)
    baselines_cfg   = cfg.get("baselines", {})
    use_optimal_lrs = baselines_cfg.get("use_optimal_lrs", True)
    baseline_lr     = baselines_cfg.get("lr_by_method", baselines_cfg.get("lr", None))
    sigma_cfg       = cfg.get("sigma_qgd", {})

    results_dir = args.results_dir or cfg.get("results_dir", DEFAULT_RESULTS_DIR)
    data_dir    = os.path.join(results_dir, "data")
    figs_dir    = os.path.join(results_dir, "figures")

    try:
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(figs_dir, exist_ok=True)
    except (PermissionError, OSError) as e:
        fallback_dir = "/kaggle/working/sigma_qgd_results" if os.path.exists("/kaggle/working") else os.path.join(PROJECT_ROOT, "sigma_qgd_results")
        print(f"  [Notice] Output directory '{results_dir}' is read-only ({e}). Redirecting to: {fallback_dir}")
        results_dir = fallback_dir
        data_dir    = os.path.join(results_dir, "data")
        figs_dir    = os.path.join(results_dir, "figures")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(figs_dir, exist_ok=True)

    if methods:
        _validate_methods(methods)

    device_pref = args.device or cfg.get("device", "auto")
    dev, gpu_status = make_device(max(n_qubits, 1), device_pref=device_pref, verbose=True)

    print(f"  SIGMA-QGD v9.0 — {exp_type.upper()}")
    print(f"  Config: {args.config}")
    print(f"  Backend: {gpu_status}")
    print(f"  n_qubits={n_qubits}  reps={reps}  n_seeds={n_seeds} (offset={seed_offset})  max_steps={max_steps}")
    print(f"  hamiltonian={ham_type}  use_optimal_lrs={use_optimal_lrs}")
    print(f"  Results -> {results_dir}")

    logger = ParameterLogger(data_dir)
    exact_energies = {}

    if exp_type in ("benchmark", "baseline"):
        lr_sum_name = cfg.get("lr_summary_file")
        if lr_sum_name:
            cand = lr_sum_name if os.path.isabs(lr_sum_name) else os.path.join(data_dir, lr_sum_name)
            if os.path.exists(cand):
                import csv as _csv
                with open(cand, newline="", encoding="utf-8") as _lf:
                    learned = {r["method"].strip(): float(r["best_lr"]) for r in _csv.DictReader(_lf)}
                if "SIGMA-QGD v9.0" in learned:
                    sigma_cfg = dict(sigma_cfg, eta_0=learned["SIGMA-QGD v9.0"])
                baseline_lr = dict(baseline_lr) if isinstance(baseline_lr, dict) else {}
                for k, v in learned.items():
                    if k != "SIGMA-QGD v9.0" and k not in baseline_lr:
                        baseline_lr[k] = v
                print(f"  [Audit] Loaded disjoint LRs from {cand}")
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        all_results = {}
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            ham_name = _display_ham_name(ht)
            all_res, summary, exact_E = run_benchmark(
                H, ham_name, ht, n_qubits, reps,
                data_dir, tag=tag, n_seeds=n_seeds, seed_offset=seed_offset,
                max_steps=max_steps, methods=methods, sigma_kwargs=sigma_cfg,
                baseline_lr=baseline_lr, use_optimal_lrs=use_optimal_lrs,
                logger=logger, device=dev, n_workers=n_workers,
            )
            all_results[ht] = (all_res, summary, exact_E)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_E

        if not args.no_plots and ham_types[0] in ("tfim", "xxz"):
            r_t, s_t, e_t = all_results.get("tfim", (None, None, None))
            r_x, s_x, e_x = all_results.get("xxz",  (None, None, None))
            plot_convergence(r_t, e_t, r_x, e_x, n_seeds, n_qubits, figs_dir, tag)
            plot_boxplots(s_t, e_t, s_x, e_x, n_seeds, n_qubits, figs_dir, tag)
            plot_efficiency(s_t, e_t, s_x, e_x, n_qubits, figs_dir, tag)

    elif exp_type == "ablation":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_E = exact_gs(H)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_E
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            abl_results = run_ablation(
                H, ht.upper(), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                eta_0=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                logger=logger, device=dev,
            )
            if not args.no_plots:
                plot_ablation_heatmap(abl_results, exact_E, n_qubits, figs_dir, cur_tag)

    elif exp_type == "precond_ablation":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            run_precond_variance_ablation(
                H, ht.upper(), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps, n_seeds=n_seeds,
                eta_0=sigma_cfg.get("eta_0", 0.1),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                logger=logger, device=dev,
            )

    elif exp_type == "sensitivity":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            h_name = _display_ham_name(ht)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            sens_kw = {}
            if "multiplier_values" in cfg:
                sens_kw["multiplier_values"] = tuple(cfg["multiplier_values"])
            if "lambda_reg_values" in cfg:
                sens_kw["lambda_reg_values"] = tuple(cfg["lambda_reg_values"])
            rows = run_sensitivity_sweep(
                H, h_name, ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                base_eta=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                base_lambda=sigma_cfg.get("lambda_reg", 0.005),
                base_multiplier=sigma_cfg.get("multiplier", 1.0),
                device=dev,
                n_workers=n_workers,
                **sens_kw,
            )
            if not args.no_plots:
                plot_sensitivity_sweep(rows, h_name, n_qubits, figs_dir, cur_tag)

    elif exp_type == "adaptive_crosscov":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            run_adaptive_crosscov_experiment(
                H, _display_ham_name(ht), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                eta_0=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                shot_counts=cfg.get("shot_counts", None),
                n_workers=n_workers,
            )

    elif exp_type == "shot_noise":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            shot_counts = cfg.get("shot_counts", None)
            shot_results = run_shot_noise_experiment(
                H, ht.upper(), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                eta_0=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                shot_counts=shot_counts,
                n_workers=n_workers,
            )
            if not cfg.get("skip_variance_decomp", False):
                run_shot_variance_decomposition(
                    H, ht.upper(), ht, n_qubits, reps,
                    data_dir, tag=cur_tag, shot_counts=shot_counts,
                    n_repeats=int(cfg.get("variance_repeats", 20)),
                    seed=seed_offset,
                )
            if not args.no_plots:
                plot_shot_noise(shot_results, n_qubits, figs_dir, cur_tag)

    elif exp_type == "shot_noise_baselines":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_E = exact_gs(H)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_E
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            run_shot_noise_baselines(
                H, _display_ham_name(ht), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                n_shots=int(cfg.get("n_shots", 1024)),
                methods=methods,
                sigma_kwargs=sigma_cfg,
                baseline_lr=baseline_lr,
                use_optimal_lrs=use_optimal_lrs,
                n_workers=n_workers,
            )

    elif exp_type == "scaling":
        qubit_counts = cfg.get("scaling_qubits", [6, 8, 10, 12])
        reps_sweep = cfg.get("reps_sweep", None)
        scaling_res = run_scaling_study(
            data_dir, tag=tag, hamiltonian=ham_type, max_steps=max_steps,
            n_seeds=n_seeds, seed_offset=seed_offset, reps=reps,
            qubit_counts=qubit_counts, reps_sweep=reps_sweep,
            multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
            lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
        )
        if not args.no_plots:
            plot_scaling(scaling_res, figs_dir, tag)

    elif exp_type in ("hessian_correlation", "diagnostics"):
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            run_hessian_correlation_experiment(
                H, ht.upper(), ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                eta_0=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                window_sizes=tuple(cfg.get("window_sizes", [10, 20, 40])),
                compute_full_hessian=bool(cfg.get("compute_full_hessian", True)),
                n_full_hessian_windows=int(cfg.get("n_full_hessian_windows", 4)),
                save_trajectories=bool(cfg.get("save_trajectories", True)),
                device=dev,
            )

    elif exp_type == "cma_sigma":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            h_name = "TFIM (J=1, h=0.5)" if ht == "tfim" else "XXZ (Jxy=1, Jz=0.5)"
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            run_cma_sigma_experiment(
                H, h_name, ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                eta_0=sigma_cfg.get("eta_0", get_optimal_lr("SIGMA-QGD v9.0", ht, n_qubits)),
                multiplier=sigma_cfg.get("multiplier", DEFAULT_SIGMA_MULTIPLIER),
                lambda_reg=sigma_cfg.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG),
                n_shots=cfg.get("cma_shots", 1024),
                cma_sigma0=cfg.get("cma_sigma0", 0.3),
            )

    elif exp_type == "lr_sweep":
        ham_types = ["tfim", "xxz"] if ham_type == "both" else [ham_type]
        lr_grid = cfg.get("lr_values", None)
        for ht in ham_types:
            H = _build_hamiltonian(ht, n_qubits)
            exact_energies[f"{ht}_{n_qubits}q"] = exact_gs(H)
            h_name = _display_ham_name(ht)
            cur_tag = _resolve_tag(tag, ht, ham_type == "both")
            summary = run_lr_sweep(
                H, h_name, ht, n_qubits, reps,
                data_dir, tag=cur_tag, max_steps=max_steps,
                n_seeds=n_seeds, seed_offset=seed_offset,
                lr_grid=lr_grid, methods=methods, sigma_kwargs=sigma_cfg,
                device=dev, n_workers=n_workers,
            )
            if not args.no_plots:
                plot_lr_sweep(
                    list(summary.values()) if not isinstance(list(summary.values())[0], dict)
                    else [{"method": k, **v} for k, v in summary.items()],
                    figs_dir, cur_tag,
                )

    else:
        print(f"  [ERROR] Unknown experiment type: {exp_type!r}")
        sys.exit(1)

    _save_metadata(data_dir, tag, cfg, gpu_status, exact_energies)
    logger.save(tag=tag)
    print(f"\n  Done. Results in {results_dir}/")


if __name__ == "__main__":
    main()
