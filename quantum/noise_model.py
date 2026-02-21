"""
Noise Model
============
Constructs a realistic noise model derived from IBMQ Lima parameters.

Noise parameters (from spec):
    T1 = 100 μs
    T2 = 50 μs
    Single-qubit gate error = 0.1%
    Two-qubit (CNOT) gate error = 1.0%
    Readout error = 2.0%
    Gate time = 35 ns
"""

import numpy as np
from qiskit_aer.noise import (
    NoiseModel,
    thermal_relaxation_error,
    depolarizing_error,
    ReadoutError,
)
from config import (
    N_QUBITS,
    T1_US,
    T2_US,
    SINGLE_GATE_ERROR,
    TWO_QUBIT_GATE_ERROR,
    READOUT_ERROR,
    GATE_TIME_US,
)


def build_noise_model(
    n_qubits: int = N_QUBITS,
    t1: float = T1_US,
    t2: float = T2_US,
    single_gate_error: float = SINGLE_GATE_ERROR,
    two_qubit_gate_error: float = TWO_QUBIT_GATE_ERROR,
    readout_error: float = READOUT_ERROR,
    gate_time: float = GATE_TIME_US,
) -> NoiseModel:
    """
    Build a noise model emulating IBMQ Lima characteristics.

    The model includes:
    1. Thermal relaxation (T1/T2) for single-qubit gates
    2. Depolarizing error for single-qubit gates
    3. Thermal relaxation + depolarizing for two-qubit (CNOT) gates
    4. Readout (measurement) error

    Args:
        n_qubits: Number of qubits in the system.
        t1: T1 relaxation time in microseconds.
        t2: T2 dephasing time in microseconds.
        single_gate_error: Depolarizing error rate for 1-qubit gates.
        two_qubit_gate_error: Depolarizing error rate for 2-qubit gates.
        readout_error: Probability of incorrect measurement outcome.
        gate_time: Gate duration in microseconds.

    Returns:
        Configured NoiseModel instance.
    """
    noise_model = NoiseModel()

    # ── Single-qubit gate errors ──
    # Thermal relaxation
    thermal_error_1q = thermal_relaxation_error(t1, t2, gate_time)

    # Depolarizing
    depol_error_1q = depolarizing_error(single_gate_error, 1)

    # Compose: thermal + depolarizing
    error_1q = thermal_error_1q.compose(depol_error_1q)

    # Apply to all single-qubit gates
    single_qubit_gates = ["u1", "u2", "u3", "rx", "ry", "rz", "id", "x", "y", "z",
                          "h", "s", "sdg", "t", "tdg", "sx"]
    for gate in single_qubit_gates:
        noise_model.add_all_qubit_quantum_error(error_1q, gate)

    # ── Two-qubit gate errors ──
    # Thermal relaxation for 2 qubits (CNOT uses ~2x gate time)
    cnot_gate_time = gate_time * 2
    thermal_error_2q_0 = thermal_relaxation_error(t1, t2, cnot_gate_time)
    thermal_error_2q_1 = thermal_relaxation_error(t1, t2, cnot_gate_time)
    thermal_error_2q = thermal_error_2q_0.expand(thermal_error_2q_1)

    # Depolarizing for 2-qubit
    depol_error_2q = depolarizing_error(two_qubit_gate_error, 2)

    # Compose
    error_2q = thermal_error_2q.compose(depol_error_2q)

    noise_model.add_all_qubit_quantum_error(error_2q, "cx")

    # ── Readout error ──
    # Symmetric readout error: P(0|1) = P(1|0) = readout_error
    prob_meas0_given1 = readout_error
    prob_meas1_given0 = readout_error
    read_err = ReadoutError(
        [[1 - prob_meas1_given0, prob_meas1_given0],
         [prob_meas0_given1, 1 - prob_meas0_given1]]
    )
    for qubit in range(n_qubits):
        noise_model.add_readout_error(read_err, [qubit])

    print(f"Noise model built (IBMQ Lima-derived):")
    print(f"  T1={t1}μs, T2={t2}μs, gate_time={gate_time*1000:.0f}ns")
    print(f"  1Q error={single_gate_error*100:.1f}%, "
          f"2Q error={two_qubit_gate_error*100:.1f}%, "
          f"readout={readout_error*100:.1f}%")

    return noise_model


def get_noisy_backend(noise_model: NoiseModel = None):
    """
    Get the Aer qasm_simulator with optional noise model attached.

    Returns:
        (backend, noise_model)
    """
    from qiskit_aer import AerSimulator

    if noise_model is None:
        noise_model = build_noise_model()

    backend = AerSimulator(
        method="automatic",
        noise_model=noise_model,
    )

    print(f"Noisy AerSimulator backend ready")
    return backend, noise_model


if __name__ == "__main__":
    nm = build_noise_model()
    backend, _ = get_noisy_backend(nm)
    print(f"\nBackend: {backend.name}")
    print(f"Noise model basis gates: {nm.basis_gates}")
