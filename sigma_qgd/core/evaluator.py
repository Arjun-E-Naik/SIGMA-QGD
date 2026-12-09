"""
Circuit cost evaluation and shot-noise simulation wrappers.
"""

from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pennylane as qml
from pennylane.tape import QuantumScript, QuantumTape
from .device import make_device
from ..problems.ansatz import ansatz_function


class CostEvaluator:
    """
    Wraps a PennyLane device and tracks total circuit evaluations.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int,
        H: qml.Hamiltonian,
        device=None,
        shots: Optional[int] = None,
        exact_E: Optional[float] = None,
    ):
        self.n_qubits = n_qubits
        self.reps = reps
        self.H = H
        self.n_calls = 0
        self.shots = shots
        self.exact_E = exact_E
        if device is not None:
            self.device = device
            self.status = "external device"
        else:
            self.device, self.status = make_device(n_qubits)

    def _tape(self, theta: np.ndarray) -> QuantumScript:
        with QuantumTape() as tape:
            ansatz_function(theta, self.n_qubits, self.reps)
            qml.expval(self.H)
        if self.shots is not None:
            tape = QuantumScript(tape.operations, tape.measurements, shots=self.shots)
        return tape

    def _batch_execute(self, tapes):
        try:
            return self.device.execute(tapes)
        except Exception:
            pass
        try:
            return self.device.batch_execute(tapes)
        except AttributeError:
            return qml.execute(tapes, self.device, diff_method=None)

    def __call__(self, theta: np.ndarray) -> float:
        """Single energy evaluation (1 circuit)."""
        self.n_calls += 1
        result = self._batch_execute([self._tape(theta)])
        return float(np.asarray(result[0]))

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        """Parameter-shift gradient (2p circuits)."""
        p = len(theta)
        tapes = []
        for i in range(p):
            tp = theta.copy()
            tp[i] += np.pi / 2
            tm = theta.copy()
            tm[i] -= np.pi / 2
            tapes.append(self._tape(tp))
            tapes.append(self._tape(tm))
        results = self._batch_execute(tapes)
        self.n_calls += len(tapes)
        g = np.zeros(p)
        for i in range(p):
            g[i] = 0.5 * (float(np.asarray(results[2 * i])) - float(np.asarray(results[2 * i + 1])))
        return g

    def cost_and_gradient(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        """Energy and gradient evaluated jointly (2p+1 circuits total)."""
        cost, g, _ = self._cost_grad_hess(theta)
        return cost, g

    def cost_gradient_and_diag_hessian(
        self, theta: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Energy, gradient, and diagonal Hessian elements (2p+1 circuits total).

        Uses the parameter-shift formula for diagonal Hessian entries:
            h_ii = 0.5 * (E(θ + π/2 e_i) + E(θ - π/2 e_i) - 2 * E(θ))
        """
        return self._cost_grad_hess(theta)

    def _cost_grad_hess(
        self, theta: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        p = len(theta)
        tapes = [self._tape(theta)]
        for i in range(p):
            tp = theta.copy()
            tp[i] += np.pi / 2
            tm = theta.copy()
            tm[i] -= np.pi / 2
            tapes.append(self._tape(tp))
            tapes.append(self._tape(tm))
        results = self._batch_execute(tapes)
        self.n_calls += len(tapes)
        cost = float(np.asarray(results[0]))
        g = np.zeros(p)
        hess_diag = np.zeros(p)
        for i in range(p):
            ev_plus = float(np.asarray(results[1 + 2 * i]))
            ev_minus = float(np.asarray(results[2 + 2 * i]))
            g[i] = 0.5 * (ev_plus - ev_minus)
            hess_diag[i] = 0.5 * (ev_plus + ev_minus - 2.0 * cost)
        return cost, g, hess_diag

    def full_hessian(self, theta: np.ndarray) -> np.ndarray:
        """
        Exact full p x p Hessian via parameter-shift rule (Mari et al. 2021).
        Diagnostic helper only (never counted as optimizer budget unless explicit).
        Uses 2*p^2 + 1 batched circuit evaluations.
        """
        p = len(theta)
        _, _, h_diag = self._cost_grad_hess(theta)
        H_mat = np.diag(h_diag)
        if p < 2:
            return H_mat

        tapes = []
        pairs = []
        shift = np.pi / 2.0
        for i in range(p):
            for j in range(i + 1, p):
                pairs.append((i, j))
                for si, sj in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
                    t = theta.copy()
                    t[i] += si * shift
                    t[j] += sj * shift
                    tapes.append(self._tape(t))

        results = self._batch_execute(tapes)
        self.n_calls += len(tapes)
        for idx, (i, j) in enumerate(pairs):
            epp = float(np.asarray(results[4 * idx]))
            epm = float(np.asarray(results[4 * idx + 1]))
            emp = float(np.asarray(results[4 * idx + 2]))
            emm = float(np.asarray(results[4 * idx + 3]))
            h_ij = 0.25 * (epp - epm - emp + emm)
            H_mat[i, j] = h_ij
            H_mat[j, i] = h_ij
        return H_mat

    def statevector(self, theta: np.ndarray) -> np.ndarray:
        """Return the statevector of the ansatz state."""
        self.n_calls += 1
        with QuantumTape() as tape:
            ansatz_function(theta, self.n_qubits, self.reps)
            qml.state()
        return np.asarray(self._batch_execute([tape])[0])

    def overlap_call(self, sv_base: np.ndarray, theta_shift: np.ndarray) -> float:
        """Compute the squared state overlap |<ψ|ψ'>|^2."""
        self.n_calls += 1
        with QuantumTape() as tape:
            ansatz_function(theta_shift, self.n_qubits, self.reps)
            qml.state()
        sv_shift = np.asarray(self._batch_execute([tape])[0])
        return float(abs(np.vdot(sv_base, sv_shift)) ** 2)


class ShotNoiseCostEvaluator:
    """
    Cost evaluator with finite measurement shots and batched tape execution.
    """

    def __init__(
        self,
        n_qubits: int,
        reps: int,
        H: qml.Hamiltonian,
        n_shots: int = 1024,
        exact_E: Optional[float] = None,
        device=None,
        seed: Optional[int] = None,
    ):
        self.n_qubits = n_qubits
        self.reps = reps
        self.H = H
        self.n_shots = n_shots
        self.n_calls = 0
        self.exact_E = exact_E
        if device is None:
            if seed is not None:
                try:
                    device = qml.device("lightning.qubit", wires=n_qubits, seed=int(seed))
                    self.status = "CPU (lightning.qubit, seeded)"
                except Exception:
                    try:
                        device = qml.device("default.qubit", wires=n_qubits, seed=int(seed))
                        self.status = "CPU (default.qubit, seeded)"
                    except Exception:
                        device, self.status = make_device(n_qubits)
            else:
                device, self.status = make_device(n_qubits)
        else:
            self.status = "external device"

        self.base = CostEvaluator(
            n_qubits, reps, H, device=device, shots=n_shots, exact_E=exact_E
        )
        self._overlap_eval: Optional[CostEvaluator] = None
        self._rng = np.random.default_rng(None if seed is None else int(seed) + 77777)

    def _get_overlap_eval(self) -> CostEvaluator:
        if self._overlap_eval is None:
            self._overlap_eval = CostEvaluator(
                self.n_qubits, self.reps, self.H, shots=None, exact_E=self.exact_E
            )
        return self._overlap_eval

    def __call__(self, theta: np.ndarray) -> float:
        val = self.base(theta)
        self.n_calls = self.base.n_calls
        return val

    def gradient(self, theta: np.ndarray) -> np.ndarray:
        g = self.base.gradient(theta)
        self.n_calls = self.base.n_calls
        return g

    def cost_and_gradient(self, theta: np.ndarray) -> Tuple[float, np.ndarray]:
        cost, g = self.base.cost_and_gradient(theta)
        self.n_calls = self.base.n_calls
        return cost, g

    def cost_gradient_and_diag_hessian(
        self, theta: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        cost, g, hess = self.base.cost_gradient_and_diag_hessian(theta)
        self.n_calls = self.base.n_calls
        return cost, g, hess

    def statevector(self, theta: np.ndarray) -> np.ndarray:
        """Return base statevector for compute-uncompute metric overlap circuits."""
        sv = self._get_overlap_eval().statevector(theta)
        self.base.n_calls += 1
        self.n_calls = self.base.n_calls
        return sv

    def overlap_call(self, sv_base: np.ndarray, theta_shift: np.ndarray) -> float:
        """Sample finite-shot overlap |<psi|psi'>|^2 ~ Binomial(n_shots, p) / n_shots."""
        p_exact = self._get_overlap_eval().overlap_call(sv_base, theta_shift)
        self.base.n_calls += 1
        self.n_calls = self.base.n_calls
        p_clip = float(np.clip(p_exact, 0.0, 1.0))
        return float(self._rng.binomial(int(self.n_shots), p_clip) / float(self.n_shots))
