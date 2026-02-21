"""
Quantum Ansatz
==============
RealAmplitudes: trainable variational circuit.
8 qubits, reps=3, linear nearest-neighbor entanglement.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qiskit.circuit.library import RealAmplitudes
from config import N_QUBITS, ANSATZ_REPS, ANSATZ_ENTANGLEMENT


def create_ansatz(
    n_qubits: int = N_QUBITS,
    reps: int = ANSATZ_REPS,
    entanglement: str = ANSATZ_ENTANGLEMENT,
) -> RealAmplitudes:
    """
    Create a RealAmplitudes ansatz for the variational quantum circuit.

    RealAmplitudes applies R_Y rotations and CNOT entangling layers,
    forming a trainable parameterized quantum circuit.

    Args:
        n_qubits: Number of qubits.
        reps: Number of repetition layers.
        entanglement: Entanglement strategy ('linear', 'full', 'circular').

    Returns:
        RealAmplitudes circuit instance.
    """
    ansatz = RealAmplitudes(
        num_qubits=n_qubits,
        reps=reps,
        entanglement=entanglement,
    )
    print(f"RealAmplitudes created: {n_qubits} qubits, {reps} reps, {entanglement} entanglement")
    print(f"  Trainable parameters: {ansatz.num_parameters}")
    print(f"  Depth: {ansatz.depth()}")
    return ansatz


if __name__ == "__main__":
    ans = create_ansatz()
    print(ans.decompose().draw("text"))
