"""
Comprehensive theoretical diagnostics (Experiments B, C, D):
  - Exp B: Matrix covariance-Hessian relation (Sigma_g vs H Sigma_theta H^T),
           normalized curvature proxy Q_i = sigma_i^2 / Var[theta_i],
           log-space multiple regression, and off-diagonal Hessian coupling.
  - Exp C: Exact grouped full-history Welford decomposition (S_within + S_between)
           across early, active, and late-stage plateau phases.
  - Exp D: Descent inner product <d_t, g_t>, normalized margin gamma_t,
           coordinate/step alignment, clipping activation, and condition ratios.
"""

from __future__ import annotations

import csv
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats as scipy_stats

try:
    from ..core.config import derive_config
    from ..core.device import make_device
    from ..core.evaluator import CostEvaluator
    from ..core.progress import ProgressReporter
    from ..core.utils import get_initial_theta
    from ..optimizers.sigma_qgd import VarianceEngine, CurvatureProxy
    from ..problems.hamiltonians import exact_gs
    from ..analysis.stats import correlation_summary
    from ..style import ABLATION_MAX_SEEDS
except ImportError:
    raise ImportError("Could not import required modules. Please install sigma-qgd first.")


def _partition_slices(T: int, w: int) -> List[Tuple[int, int]]:
    """Partition [0, T) into contiguous windows of size w (plus trailing remainder)."""
    return [(s, min(s + w, T)) for s in range(0, T, w)]


def _compute_welford_decomposition(g_mat: np.ndarray, w: int) -> dict:
    """
    Verify exact grouped sample-variance identity on g_mat (shape T x p):
        S_total = sum_i (T-1) * var_full_i = S_within + S_between
    """
    T, p = g_mat.shape
    if T < 2:
        return {}
    g_bar = np.mean(g_mat, axis=0)
    S_total = float(np.sum((g_mat - g_bar) ** 2))
    S_within = 0.0
    S_between = 0.0
    for s, e in _partition_slices(T, w):
        blk = g_mat[s:e]
        wk = blk.shape[0]
        m_k = np.mean(blk, axis=0)
        S_within += float(np.sum((blk - m_k) ** 2))
        S_between += float(wk * np.sum((m_k - g_bar) ** 2))
    abs_err = abs(S_total - (S_within + S_between))
    rel_err = abs_err / (S_total + 1e-30)
    return {
        "S_total": S_total,
        "S_within": S_within,
        "S_between": S_between,
        "within_frac": S_within / (S_total + 1e-30),
        "between_frac": S_between / (S_total + 1e-30),
        "identity_rel_err": rel_err,
    }


def _ols_log_regression(var_g: np.ndarray, abs_h: np.ndarray, var_th: np.ndarray) -> dict:
    """
    Fit log(var_g + eps) = b1 * log(|H_ii| + eps) + b2 * log(var_th + eps) + b0.
    """
    eps = 1e-16
    mask = (var_g > 1e-14) & (abs_h > 1e-12) & (var_th > 1e-14)
    if int(np.sum(mask)) < 10:
        return {"slope_h": float("nan"), "slope_th": float("nan"), "r2": float("nan")}
    y = np.log(var_g[mask] + eps)
    x1 = np.log(abs_h[mask] + eps)
    x2 = np.log(var_th[mask] + eps)
    X = np.column_stack([x1, x2, np.ones_like(x1)])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-30)
    return {"slope_h": float(beta[0]), "slope_th": float(beta[1]), "r2": float(r2)}


def run_hessian_correlation_experiment(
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
    eta_0: float = 0.1,
    multiplier: float = 0.5,
    lambda_reg: float = 0.005,
    window_sizes: Tuple[int, ...] = (10, 20, 40),
    compute_full_hessian: bool = True,
    n_full_hessian_windows: int = 4,
    save_trajectories: bool = True,
    device=None,
) -> dict:
    """
    Run Experiments B, C, and D across n_seeds independent runs of SIGMA-QGD.
    Diagnostic Hessian evaluations (diagonal and full H) use a separate CostEvaluator
    so optimizer runtime circuit accounting remains strictly 2p+1 per step.
    """
    n_seeds = min(n_seeds, ABLATION_MAX_SEEDS)
    exact_E = exact_gs(H)
    n_params = n_qubits * reps
    os.makedirs(results_dir, exist_ok=True)
    sfx = f"_{tag}" if tag else ""

    if device is None:
        device, _ = make_device(n_qubits)

    per_seed_rows: List[dict] = []
    decomp_rows: List[dict] = []
    cov_rows: List[dict] = []
    traj_archive: Dict[str, np.ndarray] = {}

    for i_s in range(n_seeds):
        seed = seed_offset + i_s
        theta = get_initial_theta(n_params, seed)

        cfg = derive_config(n_qubits, reps, max_steps, ham_type, eta_0=eta_0, lambda_reg=lambda_reg)
        p = cfg["p"]
        var_eng = VarianceEngine(p, cfg["W"])
        curvature = CurvatureProxy(eta_0, lambda_reg, multiplier=multiplier)
        m = np.zeros(p)
        beta = cfg["beta"]
        cn = cfg["clip_norm"]

        # Optimizer evaluator (tracks optimizer circuits) vs separate diagnostic evaluator
        cf_opt = CostEvaluator(n_qubits, reps, H, device=device, exact_E=exact_E)
        cf_diag = CostEvaluator(n_qubits, reps, H, device=device, exact_E=exact_E)

        G_max = min(np.sqrt(p), float(np.sum(np.abs([float(c) for c in H.coeffs]))))
        F_max = max(1.0, 2.0 * multiplier * (G_max ** 2) + lambda_reg)

        theta_hist = []
        g_raw_hist = []
        g_clip_hist = []
        welford_hist = []
        mhat_hist = []
        d_hist = []
        hess_diag_hist = []
        energy_hist = []
        clip_coeff_hist = []
        gamma_postwarm = []

        total_coord = 0
        aligned_coord = 0
        agg_aligned = 0
        descent_all = 0
        descent_postwarm = 0
        n_postwarm = 0
        clip_active = 0
        max_cond_ratio = 0.0
        best_e = np.inf

        rep = ProgressReporter(max_steps, desc="Diagnostics (B/C/D)", exact_E=exact_E,
                               seed=i_s, n_seeds=n_seeds)

        for t in range(1, max_steps + 1):
            cost, g = cf_opt.cost_and_gradient(theta)
            _, _, hess_diag = cf_diag.cost_gradient_and_diag_hessian(theta)

            if cost < best_e:
                best_e = cost
            gnorm = float(np.linalg.norm(g))
            alpha_clip = min(1.0, cn / (gnorm + 1e-30)) if gnorm > cn else 1.0
            if gnorm > cn:
                clip_active += 1
            gc = g * alpha_clip

            var_eng.update(gc)
            m = beta * m + (1.0 - beta) * gc
            mhat = m / (1.0 - beta ** t)

            if t >= cfg["t_qfim"]:
                F_diag = multiplier * var_eng.welford_raw + lambda_reg
                max_cond_ratio = max(max_cond_ratio, float(np.max(F_diag / lambda_reg)))
                d = curvature.precondition(var_eng.welford_raw, mhat)
            else:
                d = mhat

            # Descent & alignment diagnostics against true raw gradient g
            mask = (g != 0) & (mhat != 0)
            total_coord += int(np.sum(mask))
            aligned_coord += int(np.sum(mhat[mask] * g[mask] >= 0.0))
            if float(np.dot(mhat, g)) > 0.0:
                agg_aligned += 1

            ip = float(np.dot(d, g))
            gamma_t = (F_max * ip) / (gnorm ** 2 + 1e-30)
            if ip > 0.0:
                descent_all += 1
            if t >= cfg["t_qfim"]:
                n_postwarm += 1
                if ip > 0.0:
                    descent_postwarm += 1
                gamma_postwarm.append(gamma_t)

            theta_hist.append(theta.copy())
            g_raw_hist.append(g.copy())
            g_clip_hist.append(gc.copy())
            welford_hist.append(var_eng.welford_raw.copy())
            mhat_hist.append(mhat.copy())
            d_hist.append(d.copy())
            hess_diag_hist.append(hess_diag.copy())
            energy_hist.append(float(cost))
            clip_coeff_hist.append(float(alpha_clip))

            theta = theta - eta_0 * d
            rep.update(t, cost, theta, gnorm=gnorm, circuits=cf_opt.n_calls)

        rep.finish(final_energy=best_e, final_theta=theta, circuits=cf_opt.n_calls, steps=max_steps)

        th_arr = np.asarray(theta_hist)     # (T, p)
        gr_arr = np.asarray(g_raw_hist)     # (T, p)
        gc_arr = np.asarray(g_clip_hist)    # (T, p)
        wf_arr = np.asarray(welford_hist)   # (T, p)
        hd_arr = np.asarray(hess_diag_hist) # (T, p)

        # Unnormalized log-space correlation (for direct continuity with prior Table 2)
        w_flat = wf_arr[1:].ravel()
        h_flat = (hd_arr[1:] ** 2).ravel()
        corr_unnorm = correlation_summary(w_flat, h_flat)

        # Normalized local-window proxy Q_i = Var_W[g_i] / (Var_W[theta_i] + eps) vs H_ii^2
        q_vals, h_mid_sq, var_g_win, var_th_win, abs_h_mid = [], [], [], [], []
        w_default = 20
        for s, e in _partition_slices(max_steps, w_default):
            if e - s < 4:
                continue
            mid = (s + e) // 2
            vg = np.var(gc_arr[s:e], axis=0, ddof=1)
            vt = np.var(th_arr[s:e], axis=0, ddof=1)
            h_mid = hd_arr[mid]
            q_vals.append(vg / (vt + 1e-12))
            h_mid_sq.append(h_mid ** 2)
            var_g_win.append(vg)
            var_th_win.append(vt)
            abs_h_mid.append(np.abs(h_mid))

        q_arr = np.concatenate(q_vals)
        hs_arr = np.concatenate(h_mid_sq)
        corr_norm = correlation_summary(q_arr, hs_arr)
        ols = _ols_log_regression(
            np.concatenate(var_g_win),
            np.concatenate(abs_h_mid),
            np.concatenate(var_th_win),
        )

        # Exp C: Exact grouped full-history decomposition across window sizes & phases
        t_warm = cfg["t_qfim"]
        t_mid = max(t_warm + 2, max_steps // 2)
        for w in window_sizes:
            full_dec = _compute_welford_decomposition(gc_arr, w)
            early_dec = _compute_welford_decomposition(gc_arr[:t_warm], min(w, max(2, t_warm // 2)))
            active_dec = _compute_welford_decomposition(gc_arr[t_warm:t_mid], w)
            late_dec = _compute_welford_decomposition(gc_arr[t_mid:], w)
            decomp_rows.append({
                "seed": seed,
                "n_qubits": n_qubits,
                "window_size": w,
                "S_total": round(full_dec["S_total"], 6),
                "S_within": round(full_dec["S_within"], 6),
                "S_between": round(full_dec["S_between"], 6),
                "within_frac": round(full_dec["within_frac"], 6),
                "between_frac": round(full_dec["between_frac"], 6),
                "identity_rel_err": full_dec["identity_rel_err"],
                "early_within_frac": round(early_dec.get("within_frac", float("nan")), 6),
                "active_within_frac": round(active_dec.get("within_frac", float("nan")), 6),
                "late_within_frac": round(late_dec.get("within_frac", float("nan")), 6),
            })

        # Exp B: Full matrix covariance-Hessian & off-diagonal coupling at selected windows
        frob_errs, diag_errs, offdiag_ratios = [], [], []
        if compute_full_hessian:
            slices = [sl for sl in _partition_slices(max_steps, w_default) if (sl[1] - sl[0]) >= 4]
            pick_idx = np.linspace(0, len(slices) - 1, min(n_full_hessian_windows, len(slices)), dtype=int)
            for idx in pick_idx:
                s, e = slices[idx]
                mid = (s + e) // 2
                Sig_th = np.cov(th_arr[s:e], rowvar=False, ddof=1)
                Sig_g = np.cov(gr_arr[s:e], rowvar=False, ddof=1)
                H_full = cf_diag.full_hessian(th_arr[mid])
                Sig_pred = H_full @ Sig_th @ H_full.T
                frob_rel = float(np.linalg.norm(Sig_g - Sig_pred, ord="fro") / (np.linalg.norm(Sig_g, ord="fro") + 1e-12))
                diag_g = np.diag(Sig_g)
                diag_pred = (np.diag(H_full) ** 2) * np.diag(Sig_th)
                diag_rel = float(np.linalg.norm(diag_g - diag_pred) / (np.linalg.norm(diag_g) + 1e-12))
                abs_H = np.abs(H_full)
                diag_abs = np.diag(abs_H)
                off_sum = np.sum(abs_H, axis=1) - diag_abs
                coupling_ratio = float(np.mean(off_sum / (diag_abs + 1e-6)))

                frob_errs.append(frob_rel)
                diag_errs.append(diag_rel)
                offdiag_ratios.append(coupling_ratio)
                cov_rows.append({
                    "seed": seed,
                    "n_qubits": n_qubits,
                    "win_start": s + 1,
                    "win_end": e,
                    "mid_step": mid + 1,
                    "frob_rel_err": round(frob_rel, 6),
                    "diag_rel_err": round(diag_rel, 6),
                    "offdiag_coupling_ratio": round(coupling_ratio, 6),
                    "diag_circuits_cumulative": cf_diag.n_calls,
                })

        gp = np.asarray(gamma_postwarm)
        row = {
            "seed": seed,
            "n_qubits": n_qubits,
            "reps": reps,
            "n_steps": max_steps,
            "n_points": len(w_flat),
            "final_gap": round(abs(best_e - exact_E), 6),
            "opt_circuits": cf_opt.n_calls,
            "diag_circuits": cf_diag.n_calls,
            "pearson_log": corr_unnorm["pearson_log"],
            "spearman": corr_unnorm["spearman"],
            "norm_Q_pearson_log": corr_norm["pearson_log"],
            "norm_Q_spearman": corr_norm["spearman"],
            "ols_slope_h": round(ols["slope_h"], 4) if ols["slope_h"] == ols["slope_h"] else float("nan"),
            "ols_slope_var_theta": round(ols["slope_th"], 4) if ols["slope_th"] == ols["slope_th"] else float("nan"),
            "ols_r2": round(ols["r2"], 4) if ols["r2"] == ols["r2"] else float("nan"),
            "mean_frob_rel_err": round(float(np.mean(frob_errs)), 4) if frob_errs else float("nan"),
            "mean_diag_rel_err": round(float(np.mean(diag_errs)), 4) if diag_errs else float("nan"),
            "mean_offdiag_ratio": round(float(np.mean(offdiag_ratios)), 4) if offdiag_ratios else float("nan"),
            "coord_align_pct": round(100.0 * aligned_coord / max(total_coord, 1), 3),
            "agg_align_pct": round(100.0 * agg_aligned / max_steps, 3),
            "descent_all_pct": round(100.0 * descent_all / max_steps, 3),
            "descent_postwarm_pct": round(100.0 * descent_postwarm / max(n_postwarm, 1), 3),
            "gamma_min": round(float(np.min(gp)), 6) if len(gp) else float("nan"),
            "gamma_p05": round(float(np.percentile(gp, 5)), 6) if len(gp) else float("nan"),
            "gamma_median": round(float(np.median(gp)), 6) if len(gp) else float("nan"),
            "gamma_pos_pct": round(100.0 * float(np.mean(gp > 0.0)), 3) if len(gp) else float("nan"),
            "max_cond_ratio": round(max_cond_ratio, 3),
            "clip_active_pct": round(100.0 * clip_active / max_steps, 3),
            "mean_clip_coeff": round(float(np.mean(clip_coeff_hist)), 6),
        }
        per_seed_rows.append(row)

        if save_trajectories:
            traj_archive[f"seed_{seed}_theta"] = th_arr
            traj_archive[f"seed_{seed}_g_raw"] = gr_arr
            traj_archive[f"seed_{seed}_g_clip"] = gc_arr
            traj_archive[f"seed_{seed}_welford"] = wf_arr
            traj_archive[f"seed_{seed}_hess_diag"] = hd_arr
            traj_archive[f"seed_{seed}_energy"] = np.asarray(energy_hist)

        print(
            f"  seed={seed}  r_unnorm={row['pearson_log']:.3f}  r_normQ={row['norm_Q_pearson_log']:.3f}  "
            f"offdiag={row['mean_offdiag_ratio']}  desc_pw={row['descent_postwarm_pct']:.1f}%  "
            f"clip={row['clip_active_pct']:.1f}%"
        )

    # Save CSVs
    per_path = os.path.join(results_dir, f"hessian_correlation_results{sfx}.csv")
    if per_seed_rows:
        with open(per_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
            w.writeheader()
            w.writerows(per_seed_rows)
        print(f"  [Diagnostics] Summary -> {per_path}")

    if decomp_rows:
        dec_path = os.path.join(results_dir, f"welford_decomposition{sfx}.csv")
        with open(dec_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(decomp_rows[0].keys()))
            w.writeheader()
            w.writerows(decomp_rows)
        print(f"  [Diagnostics] Welford decomposition -> {dec_path}")

    if cov_rows:
        cov_path = os.path.join(results_dir, f"covariance_validation{sfx}.csv")
        with open(cov_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
            w.writeheader()
            w.writerows(cov_rows)
        print(f"  [Diagnostics] Matrix covariance -> {cov_path}")

    if save_trajectories and traj_archive:
        npz_path = os.path.join(results_dir, f"diagnostics_trajectories{sfx}.npz")
        np.savez_compressed(npz_path, **traj_archive)
        print(f"  [Diagnostics] Trajectories -> {npz_path}")

    p_arr = np.array([r["pearson_log"] for r in per_seed_rows if r["pearson_log"] == r["pearson_log"]])
    q_p_arr = np.array([r["norm_Q_pearson_log"] for r in per_seed_rows if r["norm_Q_pearson_log"] == r["norm_Q_pearson_log"]])
    return {
        "pearson_mean": float(np.mean(p_arr)) if len(p_arr) else float("nan"),
        "norm_Q_pearson_mean": float(np.mean(q_p_arr)) if len(q_p_arr) else float("nan"),
        "per_seed": per_seed_rows,
    }
