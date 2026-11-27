# Quantum Machine Learning Engine: VQC, QSVM, and Quantum Feature Maps
import numpy as np
import pennylane as qml
from sklearn.svm import SVC

class QuantumEngine:
    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.dev = qml.device('default.qubit', wires=n_qubits)
        self.vqc_weights = None
        self.vqc_bias = 0.0
        self.qsvm_model = None
        self.X_train_qsvm = None
        
        self._build_pennylane_nodes()

    def _build_pennylane_nodes(self):
        n_qubits = self.n_qubits
        n_layers = self.n_layers

        @qml.qnode(self.dev, interface='autograd')
        def vqc_circuit(weights, bias, x):
            # 1. Quantum Feature Map (Hadamard + Angle Embedding + ZZ Entanglement)
            for i in range(n_qubits):
                qml.Hadamard(wires=i)
                qml.RY(x[i], wires=i)

            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                phase = (np.pi - x[i]) * (np.pi - x[i + 1])
                qml.RZ(phase, wires=i + 1)
                qml.CNOT(wires=[i, i + 1])

            # 2. Variational Layers
            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.RY(weights[l, i, 0], wires=i)
                    qml.RZ(weights[l, i, 1], wires=i)
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])

            return qml.expval(qml.PauliZ(0))

        @qml.qnode(self.dev)
        def state_circuit(x):
            for i in range(n_qubits):
                qml.Hadamard(wires=i)
                qml.RY(x[i], wires=i)
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                phase = (np.pi - x[i]) * (np.pi - x[i + 1])
                qml.RZ(phase, wires=i + 1)
                qml.CNOT(wires=[i, i + 1])
            return qml.state()

        self._vqc_qnode = vqc_circuit
        self._state_qnode = state_circuit

    def get_quantum_state(self, x: np.ndarray) -> np.ndarray:
        "Return the 2^n complex statevector after quantum feature embedding."
        x_clean = np.asarray(x, dtype=float).flatten()[:self.n_qubits]
        return np.array(self._state_qnode(x_clean), dtype=complex)

    def compute_quantum_fidelity(self, x1: np.ndarray, x2: np.ndarray) -> float:
        "Quantum fidelity |<psi(x1)|psi(x2)>|^2 in Hilbert space."
        s1 = self.get_quantum_state(x1)
        s2 = self.get_quantum_state(x2)
        overlap = np.vdot(s2, s1)
        return float(np.abs(overlap) ** 2)

    def compute_kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        "Vectorized computation of Quantum Kernel Gram matrix using statevector fidelity."
        n1 = len(X1)
        n2 = len(X2)
        
        states1 = np.array([self.get_quantum_state(X1[i]) for i in range(n1)])
        if X1 is X2:
            states2 = states1
            gram = np.abs(np.dot(states1, states2.conj().T)) ** 2
            np.fill_diagonal(gram, 1.0)
            return np.clip(gram, 0.0, 1.0)
        else:
            states2 = np.array([self.get_quantum_state(X2[j]) for j in range(n2)])
            gram = np.abs(np.dot(states1, states2.conj().T)) ** 2
            return np.clip(gram, 0.0, 1.0)

    # ------------------ VQC Classifier ------------------ #
    def fit_vqc(self, X: np.ndarray, y: np.ndarray, epochs: int = 10, lr: float = 0.15, batch_size: int = 24):
        rng = np.random.default_rng(42)
        self.vqc_weights = rng.normal(0, 0.2, size=(self.n_layers, self.n_qubits, 2))
        self.vqc_bias = 0.0

        y_target = 2 * y - 1  # Map {0, 1} to {-1, +1}
        n_samples = len(X)
        subset_size = min(n_samples, 60)

        for ep in range(epochs):
            indices = rng.permutation(n_samples)
            for start in range(0, subset_size, batch_size):
                batch_idx = indices[start:start + batch_size]
                grad_w = np.zeros_like(self.vqc_weights)
                grad_b = 0.0

                for idx in batch_idx:
                    xi = X[idx]
                    yi = y_target[idx]
                    expval = float(self._vqc_qnode(self.vqc_weights, self.vqc_bias, xi))
                    pred = expval + self.vqc_bias
                    loss_grad = 2 * (pred - yi)

                    shift = np.pi / 2
                    for l in range(self.n_layers):
                        for q in range(self.n_qubits):
                            for p in range(2):
                                self.vqc_weights[l, q, p] += shift
                                val_p = float(self._vqc_qnode(self.vqc_weights, self.vqc_bias, xi))
                                self.vqc_weights[l, q, p] -= 2 * shift
                                val_m = float(self._vqc_qnode(self.vqc_weights, self.vqc_bias, xi))
                                self.vqc_weights[l, q, p] += shift
                                grad_w[l, q, p] += loss_grad * (val_p - val_m) / 2.0

                    grad_b += loss_grad

                n_b = len(batch_idx)
                self.vqc_weights -= lr * (grad_w / n_b)
                self.vqc_bias -= lr * (grad_b / n_b)

        return self

    def predict_vqc_proba(self, X: np.ndarray) -> np.ndarray:
        probas = []
        for x in X:
            expval = float(self._vqc_qnode(self.vqc_weights, self.vqc_bias, x))
            score = expval + self.vqc_bias
            p1 = 1.0 / (1.0 + np.exp(-1.8 * score))
            probas.append([1.0 - p1, p1])
        return np.array(probas)

    def predict_vqc(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_vqc_proba(X)[:, 1]
        return (proba >= threshold).astype(int)

    # ------------------ QSVM Classifier ------------------ #
    def fit_qsvm(self, X: np.ndarray, y: np.ndarray, C: float = 1.0):
        self.X_train_qsvm = np.copy(X)
        K_train = self.compute_kernel_matrix(X, X)
        self.qsvm_model = SVC(kernel='precomputed', C=C, probability=True, random_state=42)
        self.qsvm_model.fit(K_train, y)
        return self

    def predict_qsvm(self, X: np.ndarray) -> np.ndarray:
        K_test = self.compute_kernel_matrix(X, self.X_train_qsvm)
        return self.qsvm_model.predict(K_test)

    def predict_qsvm_proba(self, X: np.ndarray) -> np.ndarray:
        K_test = self.compute_kernel_matrix(X, self.X_train_qsvm)
        return self.qsvm_model.predict_proba(K_test)
