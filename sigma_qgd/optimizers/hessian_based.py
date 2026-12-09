"""
Diagonal Hessian-based optimizer.

Reuses parameter-shift evaluations to obtain the diagonal Hessian elements.
"""

from __future__ import annotations

import time
import numpy as np

try:
    from .base import BaseOptimizer
    from ..core.config import Result
    from ..style import DEFAULT_LR
except ImportError:
    raise ImportError("Failed to import BaseOptimizer or core modules.")


class _DiagHessianBase(BaseOptimizer):
    """
    Shared diagonal Hessian optimizer base using exact parameter-shift
    second derivatives evaluated in the same 2p+1 circuit budget per step.
    """

    supports_lr = True
    default_lr = DEFAULT_LR
    method_label = "Diag-Hessian"
    default_lambda_reg = 0.001
    precond_mode = "pos"

    @staticmethod
    def _preconditioner(hess_diag: np.ndarray, lambda_reg: float, mode: str) -> np.ndarray:
        if mode == "pos":
            return np.where(hess_diag > 0.0, hess_diag + lambda_reg, lambda_reg)
        if mode == "abs":
            return np.abs(hess_diag) + lambda_reg
        if mode == "sqrt":
            return np.sqrt(hess_diag ** 2 + lambda_reg ** 2)
        raise ValueError(f"Unknown diagonal Hessian mode: {mode!r}")

    def run(
        self,
        cost_fn,
        theta_init,
        max_steps: int = 200,
        lr: float = DEFAULT_LR,
        lambda_reg: float | None = None,
        **kwargs,
    ) -> tuple:
        reg = float(self.default_lambda_reg if lambda_reg is None else lambda_reg)
        theta = theta_init.copy()
        p = len(theta)
        best_e = np.inf
        best_theta = theta.copy()
        eh = []
        gh = []
        ch = []
        t0 = time.time()
        rep = self._create_progress_reporter(cost_fn, max_steps, kwargs, default_desc=self.method_label)

        for t in range(1, max_steps + 1):
            cost, g, hess_diag = cost_fn.cost_gradient_and_diag_hessian(theta)

            if cost < best_e:
                best_e = cost
                best_theta = theta.copy()

            F_diag = self._preconditioner(hess_diag, reg, self.precond_mode)
            d = g / F_diag
            theta -= lr * d

            gnorm = float(np.linalg.norm(g))
            eh.append(cost)
            gh.append(gnorm)
            ch.append(2 * p + 1)

            rep.update(t, cost, theta, gnorm=gnorm, circuits=cost_fn.n_calls)
            if gnorm < 1e-6:
                break

        rep.finish(final_energy=best_e, final_theta=best_theta, circuits=cost_fn.n_calls, steps=len(eh))
        result = Result(
            self.method_label,
            best_e,
            eh,
            gh,
            cost_fn.n_calls,
            len(eh),
            circuits_hist=ch,
            wall_time=time.time() - t0,
            best_theta=best_theta.copy(),
        )
        return result, [], best_theta


class DiagHessian(_DiagHessianBase):
    """
    Diagonal Newton step with Levenberg-Marquardt positive-curvature damping:
        F_i = max(h_ii, 0) + lambda_reg (default lambda_reg=0.001).
    """

    method_label = "Diag-Hessian"
    default_lambda_reg = 0.001
    precond_mode = "pos"


class DiagHessianAbs(_DiagHessianBase):
    """
    Magnitude-regularized diagonal Hessian preconditioner (Dauphin-style abs damping):
        F_i = |h_ii| + lambda_reg (default lambda_reg=0.005).
    """

    method_label = "Diag-Hessian-Abs"
    default_lambda_reg = 0.005
    precond_mode = "abs"


class DiagHessianSqrt(_DiagHessianBase):
    """
    Smooth quadratic-regularized diagonal Hessian preconditioner:
        F_i = sqrt(h_ii^2 + lambda_reg^2) (default lambda_reg=0.005).
    """

    method_label = "Diag-Hessian-Sqrt"
    default_lambda_reg = 0.005
    precond_mode = "sqrt"
