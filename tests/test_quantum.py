import numpy as np
import pytest
from core.quantum_engine import QuantumEngine

def test_quantum_engine_statevector():
    engine = QuantumEngine(n_qubits=4, n_layers=1)
    x = np.array([0.5, 1.2, 2.1, 0.8])
    
    state = engine.get_quantum_state(x)
    assert len(state) == 16  # 2^4 = 16 basis amplitudes
    
    # Statevector must be normalized: sum(|c_k|^2) == 1.0
    norm = np.sum(np.abs(state) ** 2)
    assert np.isclose(norm, 1.0, atol=1e-5)

def test_quantum_fidelity_and_kernel():
    engine = QuantumEngine(n_qubits=4, n_layers=1)
    x1 = np.array([0.5, 1.2, 2.1, 0.8])
    x2 = np.array([0.5, 1.2, 2.1, 0.8])
    x3 = np.array([2.5, 0.1, 0.3, 3.0])
    
    # Self-fidelity must be exactly 1.0
    f_self = engine.compute_quantum_fidelity(x1, x2)
    assert np.isclose(f_self, 1.0, atol=1e-5)
    
    # Symmetry: F(x1, x3) == F(x3, x1)
    f_13 = engine.compute_quantum_fidelity(x1, x3)
    f_31 = engine.compute_quantum_fidelity(x3, x1)
    assert np.isclose(f_13, f_31, atol=1e-5)
    assert 0.0 <= f_13 <= 1.0
    
    # Kernel Gram matrix
    X = np.array([x1, x3])
    K = engine.compute_kernel_matrix(X, X)
    assert K.shape == (2, 2)
    assert np.isclose(K[0, 0], 1.0, atol=1e-5)
    assert np.isclose(K[1, 1], 1.0, atol=1e-5)
    assert np.isclose(K[0, 1], K[1, 0], atol=1e-5)
