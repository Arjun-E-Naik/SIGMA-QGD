"""
Hamiltonian constructors and exact ground state solvers for VQE benchmarks.
"""

from __future__ import annotations

import numpy as np
import pennylane as qml
from scipy.sparse.linalg import eigsh


def build_tfim(n: int, J: float = 1.0, h: float = 0.5) -> qml.Hamiltonian:
    """
    Transverse-field Ising model with periodic boundary conditions:
        H = -J sum_i Z_i Z_{i+1} - h sum_i X_i
    """
    coeffs = []
    ops = []

    for i in range(n):
        j = (i + 1) % n
        coeffs.append(-J)
        ops.append(qml.PauliZ(i) @ qml.PauliZ(j))

    for i in range(n):
        coeffs.append(-h)
        ops.append(qml.PauliX(i))

    return qml.Hamiltonian(coeffs, ops)


def build_xxz(n: int, Jxy: float = 1.0, Jz: float = 0.5, h: float = 0.1) -> qml.Hamiltonian:
    """
    Heisenberg XXZ model with periodic boundary conditions:
        H = Jxy sum_i (X_i X_{i+1} + Y_i Y_{i+1}) + Jz sum_i Z_i Z_{i+1} + h sum_i Z_i
    """
    coeffs = []
    ops = []

    for i in range(n):
        j = (i + 1) % n
        coeffs += [Jxy, Jxy, Jz]
        ops += [
            qml.PauliX(i) @ qml.PauliX(j),
            qml.PauliY(i) @ qml.PauliY(j),
            qml.PauliZ(i) @ qml.PauliZ(j),
        ]

    for i in range(n):
        coeffs.append(h)
        ops.append(qml.PauliZ(i))

    return qml.Hamiltonian(coeffs, ops)


def build_lih(bond_length: float = 2.9693) -> qml.Hamiltonian:
    """
    Lithium hydride (LiH) STO-3G molecular Hamiltonian in a 6-qubit active space
    (active_electrons=2, active_orbitals=3) built with differentiable Hartree-Fock
    (no external pyscf dependency).
    """
    coords = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, float(bond_length)]])
    H, _ = qml.qchem.molecular_hamiltonian(
        ["Li", "H"],
        coords,
        method="dhf",
        active_electrons=2,
        active_orbitals=3,
    )
    return H


def build_h4(spacing: float = 1.889726) -> qml.Hamiltonian:
    """
    Linear H4 chain STO-3G molecular Hamiltonian (8 qubits, 185 Pauli terms,
    1.0 Angstrom = 1.889726 Bohr spacing) built with differentiable Hartree-Fock.
    """
    d = float(spacing)
    coords = np.array([
        [0.0, 0.0, -1.5 * d],
        [0.0, 0.0, -0.5 * d],
        [0.0, 0.0,  0.5 * d],
        [0.0, 0.0,  1.5 * d],
    ])
    H, _ = qml.qchem.molecular_hamiltonian(
        ["H", "H", "H", "H"],
        coords,
        method="dhf",
    )
    return H


def build_hamiltonian(ham_type: str, n_qubits: int = 10):
    """Build a named Hamiltonian ('tfim', 'xxz', 'lih', or 'h4')."""
    ht = ham_type.lower().strip()
    if ht == "tfim":
        return build_tfim(n_qubits)
    if ht in ("xxz", "heisenberg", "xyz"):
        return build_xxz(n_qubits)
    if ht == "lih":
        return build_lih()
    if ht == "h4":
        return build_h4()
    raise ValueError(f"Unknown hamiltonian type: {ham_type!r}. Use 'tfim', 'xxz', 'lih', or 'h4'.")


def exact_gs(H: qml.Hamiltonian, use_sparse_threshold: int = 10) -> float:
    """
    Compute exact minimum eigenvalue of the Hamiltonian.
    Uses sparse Lanczos (eigsh) for >= use_sparse_threshold qubits,
    and dense eigvalsh for smaller systems.
    """
    n_wires = len(H.wires)
    if n_wires >= use_sparse_threshold:
        try:
            sp_mat = H.sparse_matrix().tocsc()
            vals = eigsh(sp_mat, k=1, which="SA", return_eigenvectors=False)
            return float(np.min(np.real(vals)))
        except Exception:
            pass
    mat = np.array(qml.matrix(H))
    return float(np.min(np.linalg.eigvalsh(mat)))
