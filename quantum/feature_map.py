"""
Quantum Feature Map
===================
ZZFeatureMap: fixed, non-trainable encoding circuit.
8 qubits, reps=2 as specified.
"""

from qiskit.circuit.library import ZZFeatureMap
from config import N_QUBITS, FEATURE_MAP_REPS


def create_feature_map(
    n_qubits: int = N_QUBITS,
    reps: int = FEATURE_MAP_REPS,
) -> ZZFeatureMap:
    """
    Create a ZZFeatureMap for quantum data encoding.

    The ZZFeatureMap applies Hadamard gates followed by parameterized
    ZZ interactions. It encodes classical data into quantum states
    via angle encoding with entangling ZZ gates.

    Args:
        n_qubits: Number of qubits (= feature dimension after PCA).
        reps: Number of repetitions of the encoding layer.

    Returns:
        ZZFeatureMap circuit instance.
    """
    feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=reps,
        entanglement="linear",
    )
    print(f"ZZFeatureMap created: {n_qubits} qubits, {reps} reps")
    print(f"  Parameters: {feature_map.num_parameters}")
    print(f"  Depth: {feature_map.depth()}")
    return feature_map


if __name__ == "__main__":
    fm = create_feature_map()
    print(fm.decompose().draw("text"))
