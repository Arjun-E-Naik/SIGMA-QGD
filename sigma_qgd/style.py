"""
Plot styling configurations and optimizer hyperparameter definitions.
"""

from __future__ import annotations

COLOURS = {
    "SIGMA-QGD v9.0": "#00C9A7",
    "Adam": "#E24B4A",
    "COBYLA": "#708090",
    "SPSA": "#8B4513",
    "Diag-QNG": "#6A0DAD",
    "QN-SPSA": "#FF6F00",
    "AdaBelief": "#1F77B4",
    "RMSProp": "#BCBD22",
    "Yogi": "#17BECF",
    "Diag-Hessian": "#8C564B",
    "Diag-Hessian-Abs": "#A569BD",
    "Diag-Hessian-Sqrt": "#D35400",
    "CMA-ES": "#2CA02C",
}

LINES = {
    "SIGMA-QGD v9.0": "-",
    "Adam": "-.",
    "COBYLA": "--",
    "SPSA": ":",
    "Diag-QNG": "-",
    "QN-SPSA": "--",
    "AdaBelief": "-.",
    "RMSProp": ":",
    "Yogi": "--",
    "Diag-Hessian": "--",
    "Diag-Hessian-Abs": "-.",
    "Diag-Hessian-Sqrt": ":",
    "CMA-ES": "-",
}

LW = {
    "SIGMA-QGD v9.0": 3.0,
    "Adam": 1.8,
    "COBYLA": 1.5,
    "SPSA": 1.5,
    "Diag-QNG": 2.0,
    "QN-SPSA": 1.8,
    "AdaBelief": 1.8,
    "RMSProp": 1.5,
    "Yogi": 1.5,
    "Diag-Hessian": 1.8,
    "Diag-Hessian-Abs": 1.8,
    "Diag-Hessian-Sqrt": 1.8,
    "CMA-ES": 2.0,
}

MARKERS = {
    "SIGMA-QGD v9.0": "D",
    "Adam": "X",
    "COBYLA": "H",
    "SPSA": "p",
    "Diag-QNG": "^",
    "QN-SPSA": "v",
    "AdaBelief": "P",
    "RMSProp": "s",
    "Yogi": "*",
    "Diag-Hessian": "h",
    "Diag-Hessian-Abs": "d",
    "Diag-Hessian-Sqrt": "x",
    "CMA-ES": "o",
}

LR_SWEEP_METHODS = [
    "SIGMA-QGD v9.0",
    "Adam",
    "AdaBelief",
    "RMSProp",
    "Yogi",
    "Diag-Hessian",
    "Diag-QNG",
]

BENCHMARK_METHODS = [
    "SIGMA-QGD v9.0",
    "Adam",
    "COBYLA",
    "SPSA",
    "Diag-QNG",
    "QN-SPSA",
    "AdaBelief",
    "RMSProp",
    "Yogi",
    "Diag-Hessian",
]

TOP2_BASELINE_SET = ["SIGMA-QGD v9.0", "Adam", "Diag-QNG"]

DEFAULT_LR: float = 0.1
DEFAULT_SEEDS: int = 20
ABLATION_MAX_SEEDS: int = 15
DEFAULT_SIGMA_MULTIPLIER: float = 0.5
DEFAULT_SIGMA_LAMBDA_REG: float = 0.005

# Tuned optimal learning rates from disjoint 15-seed LR sweeps (seed = 1000..1014)
OPTIMAL_LRS_BY_REGIME = {
    ("tfim", 10): {
        "SIGMA-QGD v9.0": 0.1,
        "Adam": 0.1,
        "AdaBelief": 0.1,
        "RMSProp": 0.05,
        "Yogi": 0.1,
        "Diag-Hessian": 0.1,
        "Diag-QNG": 0.1,
    },
    ("tfim", 12): {
        "SIGMA-QGD v9.0": 0.05,
        "Adam": 0.1,
        "AdaBelief": 0.1,
        "RMSProp": 0.01,
        "Yogi": 0.1,
        "Diag-Hessian": 0.1,
        "Diag-QNG": 0.1,
    },
    ("xxz", 10): {
        "SIGMA-QGD v9.0": 0.1,
        "Adam": 0.05,
        "AdaBelief": 0.1,
        "RMSProp": 0.05,
        "Yogi": 0.05,
        "Diag-Hessian": 0.05,
        "Diag-QNG": 0.05,
    },
    ("xxz", 12): {
        "SIGMA-QGD v9.0": 0.05,
        "Adam": 0.1,
        "AdaBelief": 0.1,
        "RMSProp": 0.1,
        "Yogi": 0.1,
        "Diag-Hessian": 0.05,
        "Diag-QNG": 0.05,
    },
    ("lih", 6): {
        "SIGMA-QGD v9.0": 0.1,
        "Adam": 0.1,
        "AdaBelief": 0.1,
        "RMSProp": 0.1,
        "Yogi": 0.1,
        "Diag-Hessian": 0.1,
        "Diag-QNG": 0.1,
    },
    ("h4", 8): {
        "SIGMA-QGD v9.0": 0.1,
        "Adam": 0.05,
        "AdaBelief": 0.1,
        "RMSProp": 0.1,
        "Yogi": 0.1,
        "Diag-Hessian": 0.1,
        "Diag-QNG": 0.1,
    },
}

OPTIMAL_LRS = OPTIMAL_LRS_BY_REGIME[("tfim", 10)]

OPTIMAL_LRS_BY_HAM = {
    "tfim": OPTIMAL_LRS_BY_REGIME[("tfim", 10)],
    "xxz": OPTIMAL_LRS_BY_REGIME[("xxz", 10)],
}


def get_optimal_lr(method_name: str, ham_type: str = "tfim", n_qubits: int = 10) -> float:
    """Return the tuned learning rate for a method given Hamiltonian and system size."""
    s = str(ham_type).lower().strip()
    if "xxz" in s or "heis" in s:
        ht = "xxz"
    elif "lih" in s:
        ht = "lih"
    elif "h4" in s:
        ht = "h4"
    else:
        ht = "tfim"
    nq = int(n_qubits)

    if (ht, nq) in OPTIMAL_LRS_BY_REGIME and method_name in OPTIMAL_LRS_BY_REGIME[(ht, nq)]:
        return OPTIMAL_LRS_BY_REGIME[(ht, nq)][method_name]

    if ht in ("lih", "h4"):
        return OPTIMAL_LRS.get(method_name, DEFAULT_LR)

    # For intermediate scaling sizes (e.g., n=6, 8), use the 10-qubit regime LRs
    fallback_nq = 12 if nq >= 12 else 10
    if (ht, fallback_nq) in OPTIMAL_LRS_BY_REGIME and method_name in OPTIMAL_LRS_BY_REGIME[(ht, fallback_nq)]:
        return OPTIMAL_LRS_BY_REGIME[(ht, fallback_nq)][method_name]

    return OPTIMAL_LRS.get(method_name, DEFAULT_LR)
