"""
Shot-noise robustness experiments, baseline comparisons under shot noise,
and James-Stein shrinkage evaluations.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    from ..analysis.stats import (
        effect_size_summary,
        holm_bonferroni_correction,
        wilcoxon_pairwise,
    )
    from ..core.evaluator import CostEvaluator, ShotNoiseCostEvaluator
    from ..core.parallel import OptionalWorkerSpec, iter_parallel_tasks
    from ..core.utils import get_initial_theta
    from ..optimizers.registry import get_optimizer
    from ..optimizers.sigma_qgd import SigmaQGD
    from ..problems.hamiltonians import build_hamiltonian, exact_gs
    from ..style import (
        DEFAULT_SIGMA_LAMBDA_REG,
        DEFAULT_SIGMA_MULTIPLIER,
        get_optimal_lr,
    )
except ImportError:
    raise ImportError("Failed to import required modules from sigma_qgd.")


def _shot_label(key) -> str:
    return "inf" if key == "noiseless" else str(key)


def _shot_sort_key(lbl: str) -> tuple:
    if lbl == "inf" or lbl == "noiseless":
        return (0, 0)
    return (1, int(lbl))


def _shot_noise_seed_worker(task: dict) -> dict:
    """Execute noiseless + finite-shot sweeps for one seed in an isolated worker."""
    ham_type = task["ham_type"]
    n_qubits = task["n_qubits"]
    reps = task["reps"]
    exact_E = task["exact_E"]
    max_steps = task["max_steps"]
    n_seeds_total = task["n_seeds"]
    seed = task["seed"]
    eta_0 = task["eta_0"]
    multiplier = task["multiplier"]
    lambda_reg = task["lambda_reg"]
    shot_counts = task["shot_counts"]

    H = build_hamiltonian(ham_type, n_qubits)
    n_params = n_qubits * reps
    theta0 = get_initial_theta(n_params, seed)
    opt = SigmaQGD(precond_multiplier=multiplier)

    seed_results = {}
    detail_rows = []

    cf_nl = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
    r_nl, _, bt_nl = opt.run(
        cf_nl,
        theta0.copy(),
        max_steps=max_steps,
        ham_type=ham_type,
        n_qubits=n_qubits,
        reps=reps,
        eta_0=eta_0,
        lambda_reg=lambda_reg,
        seed=seed,
        n_seeds=n_seeds_total,
        exact_E=exact_E,
        method_name="ShotNoise: noiseless",
    )
    cf_exact = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
    gap_nl = abs(cf_exact(bt_nl) - exact_E)
    seed_results["noiseless"] = (r_nl, gap_nl)
    detail_rows.append({
        "seed": seed,
        "n_shots": "inf",
        "gap_exact": round(gap_nl, 8),
        "n_circuits": r_nl.n_circuits,
        "n_steps": r_nl.n_steps,
        "wall_time": round(r_nl.wall_time, 3),
    })

    for ns in shot_counts:
        cf_noisy = ShotNoiseCostEvaluator(
            n_qubits, reps, H, n_shots=ns, exact_E=exact_E,
            seed=(seed + 1) * 100000 + int(ns),
        )
        r_noisy, _, bt_noisy = opt.run(
            cf_noisy,
            theta0.copy(),
            max_steps=max_steps,
            ham_type=ham_type,
            n_qubits=n_qubits,
            reps=reps,
            eta_0=eta_0,
            lambda_reg=lambda_reg,
            seed=seed,
            n_seeds=n_seeds_total,
            exact_E=exact_E,
            method_name=f"ShotNoise: {ns} shots",
        )
        cf_exact2 = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
        gap_exact = abs(cf_exact2(bt_noisy) - exact_E)
        seed_results[ns] = (r_noisy, gap_exact)
        detail_rows.append({
            "seed": seed,
            "n_shots": str(ns),
            "gap_exact": round(gap_exact, 8),
            "n_circuits": r_noisy.n_circuits,
            "n_steps": r_noisy.n_steps,
            "wall_time": round(r_noisy.wall_time, 3),
        })

    return {"seed": seed, "seed_results": seed_results, "detail_rows": detail_rows}


def _write_shot_detail_csv(path: str, rows: List[dict]) -> None:
    ordered = sorted(rows, key=lambda r: (int(r["seed"]), _shot_sort_key(str(r["n_shots"]))))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["seed", "n_shots", "gap_exact", "n_circuits", "n_steps", "wall_time"]
        )
        w.writeheader()
        w.writerows(ordered)


def _summarize_shot_rows(
    detail_rows: List[dict],
    shot_counts: List[int],
    n_qubits: int,
    results_dir: str,
    sfx: str,
) -> dict:
    """Compute paired Wilcoxon tests and summary CSV from per-seed detail rows."""
    by_shot: Dict[str, Dict[int, float]] = {}
    for r in detail_rows:
        lbl = "inf" if str(r["n_shots"]) == "noiseless" else str(r["n_shots"])
        by_shot.setdefault(lbl, {})[int(r["seed"])] = float(r["gap_exact"])

    seeds_sorted = sorted(by_shot.get("inf", {}).keys())
    noiseless_exact = np.array([by_shot["inf"][s] for s in seeds_sorted], dtype=float)
    n_seeds = len(seeds_sorted)

    csv_rows = []
    all_summary = {}

    print(f"\n{'Shots':<12} {'Exact Gap':>10} {'Gap std':>10} {'Wilcoxon p':>11}  Direction")
    for key in ["noiseless"] + shot_counts:
        lbl = _shot_label(key)
        shot_map = by_shot.get(lbl, {})
        paired_seeds = [s for s in seeds_sorted if s in shot_map]
        g_exact = np.array([shot_map[s] for s in paired_seeds], dtype=float)
        g_nl_paired = np.array([by_shot["inf"][s] for s in paired_seeds], dtype=float)
        gm = float(np.mean(g_exact))
        gs = float(np.std(g_exact))

        wp_str = ""
        direction = "-- (reference)"
        wp = None
        if key != "noiseless" and len(paired_seeds) >= 3:
            stat = wilcoxon_pairwise(g_nl_paired, g_exact, f"{key} shots")
            if stat:
                wp = stat["p_value"]
                wp_str = f"{wp:.4e}" if wp < 1e-4 else f"{wp:.4f}"
                direction = "noiseless better" if stat["mean_diff"] < 0 else "fewer shots better"

        print(f"{lbl:<12} {gm:>10.5f} {gs:>10.5f} {wp_str:>11}  {direction}")
        csv_rows.append(dict(
            n_shots=lbl,
            gap_mean=round(gm, 6),
            gap_std=round(gs, 6),
            n_seeds=len(paired_seeds),
            n_qubits=n_qubits,
            wilcoxon_p=round(wp, 6) if wp is not None else "",
            direction=direction,
        ))
        all_summary[key] = dict(
            gap_mean=gm,
            gap_std=gs,
            wilcoxon_p=wp,
            direction=direction,
            n_seeds=n_seeds,
        )

    csv_path = os.path.join(results_dir, f"shot_noise_results{sfx}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["n_shots", "gap_mean", "gap_std", "n_seeds", "n_qubits", "wilcoxon_p", "direction"],
        )
        w.writeheader()
        w.writerows(csv_rows)
    print(f"  [Shot-noise] Saved -> {csv_path}")
    return all_summary


def run_shot_noise_experiment(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    max_steps: int = 200,
    n_seeds: int = 15,
    seed_offset: int = 0,
    eta_0: Optional[float] = None,
    multiplier: float = DEFAULT_SIGMA_MULTIPLIER,
    lambda_reg: float = DEFAULT_SIGMA_LAMBDA_REG,
    shot_counts: Optional[list] = None,
    n_workers: OptionalWorkerSpec = 1,
) -> dict:
    """
    Evaluate optimizer convergence under varying finite shot noise levels with
    incremental per-seed checkpointing and optional parallel seed execution.
    """
    if shot_counts is None:
        shot_counts = [100, 500, 1000, 5000, 10000]
    if eta_0 is None:
        eta_0 = get_optimal_lr("SIGMA-QGD v9.0", ham_type, n_qubits)

    exact_E = exact_gs(H)
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""
    detail_path = os.path.join(results_dir, f"shot_noise_detail{sfx}.csv")

    expected_labels = {"inf"} | {str(ns) for ns in shot_counts}
    existing_by_seed: Dict[int, Dict[str, dict]] = {}
    if os.path.exists(detail_path):
        with open(detail_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                s = int(r["seed"])
                lbl = "inf" if str(r["n_shots"]) == "noiseless" else str(r["n_shots"])
                existing_by_seed.setdefault(s, {})[lbl] = r

    target_seeds = [seed_offset + i for i in range(n_seeds)]
    completed_seeds = [
        s for s in target_seeds if expected_labels.issubset(existing_by_seed.get(s, {}).keys())
    ]
    pending_seeds = [s for s in target_seeds if s not in completed_seeds]

    print(
        f"\nShot-noise evaluation: {ham_name} (qubits={n_qubits}, seeds={target_seeds[0]}..{target_seeds[-1]})\n"
        f"Shot budgets: {shot_counts} | Completed cached={len(completed_seeds)} | Pending={len(pending_seeds)} | Workers={n_workers}"
    )

    detail_rows: List[dict] = []
    for s in completed_seeds:
        for lbl in sorted(expected_labels, key=_shot_sort_key):
            r = existing_by_seed[s][lbl]
            detail_rows.append({
                "seed": int(r["seed"]),
                "n_shots": str(r["n_shots"]),
                "gap_exact": float(r["gap_exact"]),
                "n_circuits": int(float(r.get("n_circuits", 0))),
                "n_steps": int(float(r.get("n_steps", max_steps))),
                "wall_time": float(r.get("wall_time", 0.0)),
            })

    results_by_seed: Dict[int, dict] = {}
    if pending_seeds:
        tasks = [
            {
                "ham_type": ham_type,
                "n_qubits": n_qubits,
                "reps": reps,
                "exact_E": exact_E,
                "max_steps": max_steps,
                "n_seeds": n_seeds,
                "seed": s,
                "eta_0": eta_0,
                "multiplier": multiplier,
                "lambda_reg": lambda_reg,
                "shot_counts": list(shot_counts),
            }
            for s in pending_seeds
        ]
        for _, out in iter_parallel_tasks(_shot_noise_seed_worker, tasks, n_workers=n_workers):
            s = out["seed"]
            results_by_seed[s] = out["seed_results"]
            detail_rows.extend(out["detail_rows"])
            _write_shot_detail_csv(detail_path, detail_rows)
            print(f"  [Checkpoint] Seed {s} saved -> {detail_path}")
    else:
        _write_shot_detail_csv(detail_path, detail_rows)

    all_summary = _summarize_shot_rows(detail_rows, list(shot_counts), n_qubits, results_dir, sfx)

    results = {ns: [] for ns in shot_counts}
    results["noiseless"] = []
    for s in target_seeds:
        if s in results_by_seed:
            for key in ["noiseless"] + list(shot_counts):
                res_obj, _ = results_by_seed[s][key]
                results[key].append(res_obj)

    for key in ["noiseless"] + list(shot_counts):
        all_summary[key]["results"] = results[key]

    return all_summary


def merge_shot_noise_chunks(
    detail_paths: Sequence[str],
    out_dir: str,
    tag: str,
    n_qubits: int = 12,
    shot_counts: Optional[List[int]] = None,
) -> dict:
    """
    Merge chunked per-seed `shot_noise_detail_*.csv` files into one canonical
    `shot_noise_detail_{tag}.csv` and `shot_noise_results_{tag}.csv`.
    """
    if shot_counts is None:
        shot_counts = [100, 500, 1000, 5000, 10000]
    os.makedirs(out_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    dedup: Dict[tuple, dict] = {}
    for p in detail_paths:
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                lbl = "inf" if str(r["n_shots"]) == "noiseless" else str(r["n_shots"])
                key = (int(r["seed"]), lbl)
                dedup[key] = {
                    "seed": int(r["seed"]),
                    "n_shots": lbl,
                    "gap_exact": float(r["gap_exact"]),
                    "n_circuits": int(float(r.get("n_circuits", 0))),
                    "n_steps": int(float(r.get("n_steps", 200))),
                    "wall_time": float(r.get("wall_time", 0.0)),
                }

    merged_rows = list(dedup.values())
    detail_out = os.path.join(out_dir, f"shot_noise_detail{sfx}.csv")
    _write_shot_detail_csv(detail_out, merged_rows)
    print(f"  [Merge] Merged {len(merged_rows)} rows -> {detail_out}")
    return _summarize_shot_rows(merged_rows, shot_counts, n_qubits, out_dir, sfx)


def _shot_baseline_seed_worker(task: dict) -> dict:
    """Run all finite-shot baseline optimizers for a single seed."""
    ham_type = task["ham_type"]
    n_qubits = task["n_qubits"]
    reps = task["reps"]
    exact_E = task["exact_E"]
    max_steps = task["max_steps"]
    n_seeds_total = task["n_seeds"]
    seed = task["seed"]
    n_shots = task["n_shots"]
    methods = task["methods"]
    lrs = task["lrs"]
    sigma_mult = task["multiplier"]
    sigma_lam = task["lambda_reg"]

    H = build_hamiltonian(ham_type, n_qubits)
    theta0 = get_initial_theta(n_qubits * reps, seed)
    rows = []

    for name in methods:
        cf_noisy = ShotNoiseCostEvaluator(
            n_qubits, reps, H, n_shots=n_shots, exact_E=exact_E,
            seed=(seed + 1) * 100000 + int(n_shots),
        )
        opt = SigmaQGD(precond_multiplier=sigma_mult) if name == "SIGMA-QGD v9.0" else get_optimizer(name)
        run_kw = dict(
            max_steps=max_steps,
            ham_type=ham_type,
            n_qubits=n_qubits,
            reps=reps,
            seed=seed,
            n_seeds=n_seeds_total,
            exact_E=exact_E,
            method_name=f"{name} ({n_shots}s)",
        )
        if name == "SIGMA-QGD v9.0":
            run_kw.update(eta_0=lrs[name], multiplier=sigma_mult, lambda_reg=sigma_lam)
        elif opt.supports_lr:
            run_kw["lr"] = lrs[name]

        res, _, bt = opt.run(cf_noisy, theta0.copy(), **run_kw)
        cf_exact = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
        exact_gap = abs(cf_exact(bt) - exact_E)
        rows.append({
            "seed": seed,
            "method": name,
            "n_shots": n_shots,
            "lr": lrs.get(name, "N/A"),
            "gap_exact": round(exact_gap, 8),
            "n_circuits": res.n_circuits,
            "n_steps": res.n_steps,
            "wall_time": round(res.wall_time, 3),
        })

    return {"seed": seed, "rows": rows}


def run_shot_noise_baselines(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    max_steps: int = 200,
    n_seeds: int = 15,
    seed_offset: int = 0,
    n_shots: int = 1024,
    methods: Optional[List[str]] = None,
    sigma_kwargs: Optional[dict] = None,
    baseline_lr=None,
    use_optimal_lrs: bool = True,
    n_workers: OptionalWorkerSpec = 1,
) -> dict:
    """
    Compare SIGMA-QGD against adaptive first-order and natural-gradient baselines
    under identical finite-shot measurement noise (exact noiseless test evaluation).
    """
    if methods is None:
        methods = ["SIGMA-QGD v9.0", "Adam", "AdaBelief", "Diag-QNG"]
    sigma_kwargs = sigma_kwargs or {}
    sigma_mult = float(sigma_kwargs.get("multiplier", DEFAULT_SIGMA_MULTIPLIER))
    sigma_lam = float(sigma_kwargs.get("lambda_reg", DEFAULT_SIGMA_LAMBDA_REG))

    exact_E = exact_gs(H)
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    lrs = {}
    for m in methods:
        if m == "SIGMA-QGD v9.0":
            lrs[m] = float(sigma_kwargs.get("eta_0", get_optimal_lr(m, ham_type, n_qubits)))
        elif isinstance(baseline_lr, dict) and m in baseline_lr:
            lrs[m] = float(baseline_lr[m])
        elif use_optimal_lrs:
            lrs[m] = get_optimal_lr(m, ham_type, n_qubits)
        else:
            lrs[m] = get_optimal_lr(m, ham_type, n_qubits)

    detail_path = os.path.join(results_dir, f"shot_noise_baselines_detail{sfx}.csv")
    existing_by_seed: Dict[int, Dict[str, dict]] = {}
    if os.path.exists(detail_path):
        with open(detail_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing_by_seed.setdefault(int(r["seed"]), {})[r["method"]] = r

    target_seeds = [seed_offset + i for i in range(n_seeds)]
    completed_seeds = [
        s for s in target_seeds if set(methods).issubset(existing_by_seed.get(s, {}).keys())
    ]
    pending_seeds = [s for s in target_seeds if s not in completed_seeds]

    detail_rows = []
    for s in completed_seeds:
        for m in methods:
            r = existing_by_seed[s][m]
            detail_rows.append({
                "seed": int(r["seed"]),
                "method": str(r["method"]),
                "n_shots": int(r["n_shots"]),
                "lr": r["lr"],
                "gap_exact": float(r["gap_exact"]),
                "n_circuits": int(float(r["n_circuits"])),
                "n_steps": int(float(r["n_steps"])),
                "wall_time": float(r["wall_time"]),
            })

    if pending_seeds:
        tasks = [
            {
                "ham_type": ham_type,
                "n_qubits": n_qubits,
                "reps": reps,
                "exact_E": exact_E,
                "max_steps": max_steps,
                "n_seeds": n_seeds,
                "seed": s,
                "n_shots": n_shots,
                "methods": methods,
                "lrs": lrs,
                "multiplier": sigma_mult,
                "lambda_reg": sigma_lam,
            }
            for s in pending_seeds
        ]
        for _, out in iter_parallel_tasks(_shot_baseline_seed_worker, tasks, n_workers=n_workers):
            detail_rows.extend(out["rows"])
            ordered = sorted(detail_rows, key=lambda r: (int(r["seed"]), methods.index(r["method"])))
            with open(detail_path, "w", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["seed", "method", "n_shots", "lr", "gap_exact", "n_circuits", "n_steps", "wall_time"],
                )
                w.writeheader()
                w.writerows(ordered)
            print(f"  [Shot-baselines] Checkpoint seed {out['seed']} -> {detail_path}")

    # Aggregate summary & paired significance tests vs SIGMA-QGD v9.0
    by_method: Dict[str, List[dict]] = {m: [] for m in methods}
    for r in sorted(detail_rows, key=lambda x: int(x["seed"])):
        if r["method"] in by_method:
            by_method[r["method"]].append(r)

    sigma_key = "SIGMA-QGD v9.0"
    sigma_gaps = [float(r["gap_exact"]) for r in by_method.get(sigma_key, [])]
    sig_rows = []
    raw_pvals = []
    for m in methods:
        if m == sigma_key or not by_method[m]:
            continue
        base_gaps = [float(r["gap_exact"]) for r in by_method[m]]
        res_st = wilcoxon_pairwise(sigma_gaps, base_gaps, m)
        eff = effect_size_summary(sigma_gaps, base_gaps, m)
        if res_st:
            sig_rows.append({
                "ham": ham_name,
                "baseline": m,
                "n_qubits": n_qubits,
                "n_shots": n_shots,
                "n_seeds": len(base_gaps),
                "p_value": res_st["p_value"],
                "mean_diff": res_st["mean_diff"],
                "cohens_d": eff.get("cohens_d"),
                "direction": res_st["direction"],
            })
            raw_pvals.append(res_st["p_value"])

    if raw_pvals:
        for row, hp in zip(sig_rows, holm_bonferroni_correction(raw_pvals)):
            row["p_value_holm"] = round(hp, 6)

    sig_map = {r["baseline"]: r for r in sig_rows}
    sum_rows = []
    for m in methods:
        rs = by_method[m]
        gaps = [float(r["gap_exact"]) for r in rs]
        circs = [int(r["n_circuits"]) for r in rs]
        se = sig_map.get(m, {})
        sum_rows.append({
            "method": m,
            "ham": ham_name,
            "n_qubits": n_qubits,
            "n_shots": n_shots,
            "lr": lrs.get(m, "N/A"),
            "gap_mean": round(float(np.mean(gaps)), 6),
            "gap_std": round(float(np.std(gaps)), 6),
            "circuits_mean": round(float(np.mean(circs)), 1),
            "n_seeds": len(gaps),
            "p_value_holm": se.get("p_value_holm", "---"),
            "direction": se.get("direction", "(ref)"),
        })

    sum_path = os.path.join(results_dir, f"shot_noise_baselines{sfx}.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    print(f"  [Shot-baselines] Summary -> {sum_path}")

    if sig_rows:
        sig_path = os.path.join(results_dir, f"shot_noise_baselines_sig{sfx}.csv")
        with open(sig_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
            w.writeheader()
            w.writerows(sig_rows)
        print(f"  [Shot-baselines] Significance -> {sig_path}")

    return {"summary": sum_rows, "significance": sig_rows}


def run_shot_variance_decomposition(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    shot_counts: Optional[list] = None,
    n_repeats: int = 20,
    seed: int = 0,
) -> list:
    """
    Fixed-parameter shot-variance diagnostic (Theory G):
    Measures empirical Var[g_tilde_i] at fixed theta0 across shot counts M
    to verify 1/M scaling and zero gradient bias prior to clipping.
    """
    if shot_counts is None:
        shot_counts = [100, 500, 1000, 5000, 10000]
    exact_E = exact_gs(H)
    n_params = n_qubits * reps
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    theta0 = get_initial_theta(n_params, seed)
    cf_exact = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
    g_true = cf_exact.gradient(theta0)

    rows = []
    for ns in shot_counts:
        samples = []
        for rep_idx in range(n_repeats):
            cf_s = ShotNoiseCostEvaluator(
                n_qubits, reps, H, n_shots=ns, exact_E=exact_E,
                seed=(seed + 1) * 100000 + int(ns) * 100 + rep_idx,
            )
            samples.append(cf_s.gradient(theta0))
        arr = np.asarray(samples)
        mean_bias = float(np.linalg.norm(np.mean(arr, axis=0) - g_true))
        mean_var = float(np.mean(np.var(arr, axis=0, ddof=1)))
        rows.append({
            "n_shots": ns,
            "n_repeats": n_repeats,
            "mean_coord_var": round(mean_var, 8),
            "scaled_M_var": round(ns * mean_var, 6),
            "mean_bias_norm": round(mean_bias, 6),
        })

    out_path = os.path.join(results_dir, f"shot_variance_scaling{sfx}.csv")
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  [Shot-variance] Saved -> {out_path}")
    return rows


def run_js_shrinkage_under_noise(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    max_steps: int = 100,
    n_seeds: int = 15,
    n_shots: int = 1024,
) -> dict:
    """Compare raw vs James-Stein shrunk preconditioner under shot noise."""
    exact_E = exact_gs(H)
    n_params = n_qubits * reps
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    raw_gaps = []
    shrunk_gaps = []
    per_seed_rows = []

    for seed in range(n_seeds):
        theta0 = get_initial_theta(n_params, seed)

        for pv, gap_list in [("raw", raw_gaps), ("shrunk", shrunk_gaps)]:
            cf = ShotNoiseCostEvaluator(n_qubits, reps, H, n_shots=n_shots, exact_E=exact_E)
            opt = SigmaQGD(precond_variance=pv)
            r, _, bt = opt.run(
                cf,
                theta0.copy(),
                max_steps=max_steps,
                ham_type=ham_type,
                n_qubits=n_qubits,
                reps=reps,
                seed=seed,
                n_seeds=n_seeds,
                exact_E=exact_E,
                method_name=f"JS-Shrinkage: {pv}",
            )
            cf_ex = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
            gap = abs(cf_ex(bt) - exact_E)
            gap_list.append(gap)

        per_seed_rows.append(dict(
            seed=seed,
            raw_gap=round(raw_gaps[-1], 6),
            shrunk_gap=round(shrunk_gaps[-1], 6),
        ))
        print(f"  seed={seed}  raw_gap={raw_gaps[-1]:.5f}  shrunk_gap={shrunk_gaps[-1]:.5f}")

    stat = wilcoxon_pairwise(raw_gaps, shrunk_gaps, "shrunk")
    wp = stat["p_value"] if stat else float("nan")
    direction = ("shrunk better" if stat and stat["mean_diff"] > 0 else "raw better") if stat else "N/A"

    js_path = os.path.join(results_dir, f"js_shrinkage_noise{sfx}.csv")
    with open(js_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "raw_gap", "shrunk_gap"])
        w.writeheader()
        w.writerows(per_seed_rows)
    print(f"  [JS-Shrinkage] Saved -> {js_path}")
    return {
        "raw_gaps": raw_gaps,
        "shrunk_gaps": shrunk_gaps,
        "wilcoxon_p": wp,
        "direction": direction,
    }


class _RecordingCostProxy:
    """Thin cost wrapper recording exact (theta_t, raw_gradient_t) at every optimizer step."""

    def __init__(self, inner_cf):
        self._cf = inner_cf
        self.theta_hist: List[np.ndarray] = []
        self.grad_hist: List[np.ndarray] = []

    def cost_and_gradient(self, theta: np.ndarray):
        cost, g = self._cf.cost_and_gradient(theta)
        self.theta_hist.append(np.array(theta, copy=True))
        self.grad_hist.append(np.array(g, copy=True))
        return cost, g

    @property
    def n_calls(self) -> int:
        return self._cf.n_calls

    def __getattr__(self, item: str):
        return getattr(self._cf, item)


def _adaptive_crosscov_seed_worker(task: dict) -> dict:
    """Measure exact empirical decomposition V_noisy = V_traj + V_meas + C_adapt for one seed."""
    from ..core.config import derive_config

    ham_type = task["ham_type"]
    n_qubits = task["n_qubits"]
    reps = task["reps"]
    exact_E = task["exact_E"]
    max_steps = task["max_steps"]
    n_seeds_total = task["n_seeds"]
    seed = task["seed"]
    eta_0 = task["eta_0"]
    multiplier = task["multiplier"]
    lambda_reg = task["lambda_reg"]
    shot_counts = task["shot_counts"]

    H = build_hamiltonian(ham_type, n_qubits)
    n_params = n_qubits * reps
    theta0 = get_initial_theta(n_params, seed)
    clip_norm = derive_config(n_qubits, reps, max_steps, ham_type, eta_0, lambda_reg)["clip_norm"]
    opt = SigmaQGD(precond_multiplier=multiplier)

    rows = []
    for ns in shot_counts:
        cf_noisy = ShotNoiseCostEvaluator(
            n_qubits, reps, H, n_shots=int(ns), exact_E=exact_E,
            seed=(seed + 1) * 100000 + int(ns),
        )
        proxy = _RecordingCostProxy(cf_noisy)
        r_noisy, _, _ = opt.run(
            proxy,
            theta0.copy(),
            max_steps=max_steps,
            ham_type=ham_type,
            n_qubits=n_qubits,
            reps=reps,
            eta_0=eta_0,
            lambda_reg=lambda_reg,
            seed=seed,
            n_seeds=n_seeds_total,
            exact_E=exact_E,
            method_name=f"AdaptiveCrossCov: {ns} shots",
        )

        g_noisy_raw = np.stack(proxy.grad_hist, axis=0)
        cf_exact = CostEvaluator(n_qubits, reps, H, exact_E=exact_E)
        g_true = np.stack([cf_exact.gradient(th) for th in proxy.theta_hist], axis=0)
        xi = g_noisy_raw - g_true

        t_steps = g_noisy_raw.shape[0]
        v_noisy = float(np.mean(np.var(g_noisy_raw, axis=0, ddof=1)))
        v_traj = float(np.mean(np.var(g_true, axis=0, ddof=1)))
        v_meas = float(np.mean(np.var(xi, axis=0, ddof=1)))

        g_centered = g_true - np.mean(g_true, axis=0, keepdims=True)
        xi_centered = xi - np.mean(xi, axis=0, keepdims=True)
        c_adapt = float(np.mean(2.0 * np.sum(g_centered * xi_centered, axis=0) / max(t_steps - 1, 1)))
        identity_err = abs(v_noisy - (v_traj + v_meas + c_adapt))

        gnorms = np.linalg.norm(g_noisy_raw, axis=1)
        frac_clipped = float(np.mean(gnorms > clip_norm))

        rows.append({
            "seed": seed,
            "n_shots": int(ns),
            "v_noisy": round(v_noisy, 8),
            "v_traj": round(v_traj, 8),
            "v_meas": round(v_meas, 8),
            "c_adapt": round(c_adapt, 8),
            "c_adapt_frac": round(c_adapt / max(v_noisy, 1e-12), 6),
            "meas_frac": round(v_meas / max(v_noisy, 1e-12), 6),
            "frac_clipped": round(frac_clipped, 6),
            "identity_err": float(identity_err),
            "wall_time": round(r_noisy.wall_time, 3),
        })
    return {"seed": seed, "rows": rows}


def run_adaptive_crosscov_experiment(
    H,
    ham_name: str,
    ham_type: str,
    n_qubits: int,
    reps: int,
    results_dir: str,
    tag: str = "",
    max_steps: int = 200,
    n_seeds: int = 5,
    seed_offset: int = 0,
    eta_0: float = None,
    multiplier: float = DEFAULT_SIGMA_MULTIPLIER,
    lambda_reg: float = DEFAULT_SIGMA_LAMBDA_REG,
    shot_counts: Optional[List[int]] = None,
    n_workers: OptionalWorkerSpec = 1,
) -> dict:
    """
    Empirically decompose raw noisy trajectory gradient variance into
        V_noisy = V_traj + V_meas + C_adapt
    across finite shot budgets M, explicitly retaining adaptive coupling C_adapt.
    """
    if shot_counts is None:
        shot_counts = [100, 500, 1000, 5000, 10000]
    if eta_0 is None:
        eta_0 = get_optimal_lr("SIGMA-QGD v9.0", ham_type, n_qubits)

    exact_E = exact_gs(H)
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    print(f"\n{'='*78}")
    print(f"  ADAPTIVE FINITE-SHOT CROSS-COVARIANCE: {ham_name} ({n_qubits}q, {n_seeds} seeds)")
    print(f"  shot_counts={shot_counts}  workers={n_workers}")
    print(f"{'='*78}")

    tasks = [
        {
            "ham_type": ham_type,
            "n_qubits": n_qubits,
            "reps": reps,
            "exact_E": exact_E,
            "max_steps": max_steps,
            "n_seeds": n_seeds,
            "seed": seed_offset + i_s,
            "eta_0": eta_0,
            "multiplier": multiplier,
            "lambda_reg": lambda_reg,
            "shot_counts": [int(ns) for ns in shot_counts],
        }
        for i_s in range(n_seeds)
    ]

    completed = {}
    for _, out in iter_parallel_tasks(_adaptive_crosscov_seed_worker, tasks, n_workers=n_workers):
        completed[out["seed"]] = out["rows"]

    detail_rows = []
    for i_s in range(n_seeds):
        detail_rows.extend(completed[seed_offset + i_s])

    summary_rows = []
    for ns in shot_counts:
        sub = [r for r in detail_rows if int(r["n_shots"]) == int(ns)]
        summary_rows.append({
            "n_shots": int(ns),
            "n_seeds": len(sub),
            "v_noisy_mean": round(float(np.mean([r["v_noisy"] for r in sub])), 6),
            "v_traj_mean": round(float(np.mean([r["v_traj"] for r in sub])), 6),
            "v_meas_mean": round(float(np.mean([r["v_meas"] for r in sub])), 6),
            "c_adapt_mean": round(float(np.mean([r["c_adapt"] for r in sub])), 6),
            "c_adapt_std": round(float(np.std([r["c_adapt"] for r in sub])), 6),
            "c_adapt_frac_mean": round(float(np.mean([r["c_adapt_frac"] for r in sub])), 6),
            "meas_frac_mean": round(float(np.mean([r["meas_frac"] for r in sub])), 6),
            "frac_clipped_mean": round(float(np.mean([r["frac_clipped"] for r in sub])), 6),
            "max_identity_err": float(max(r["identity_err"] for r in sub)),
        })

    det_path = os.path.join(results_dir, f"adaptive_crosscov_detail{sfx}.csv")
    with open(det_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    sum_path = os.path.join(results_dir, f"adaptive_crosscov_summary{sfx}.csv")
    with open(sum_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"  [AdaptiveCrossCov] Detail  -> {det_path}")
    print(f"  [AdaptiveCrossCov] Summary -> {sum_path}")
    return {"detail": detail_rows, "summary": summary_rows}
