import numpy as np
import pytest
from core.quantum_engine import QuantumEngine
from core.classical_engine import ClassicalBaselines
from core.benchmark import evaluate_model

def test_classical_models():
    rng = np.random.default_rng(42)
    X = rng.normal(0, 1, size=(40, 7))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    classical = ClassicalBaselines()
    classical.fit(X, y)
    
    for name in classical.models:
        preds = classical.predict(name, X)
        probas = classical.predict_proba(name, X)
        assert len(preds) == 40
        assert probas.shape == (40, 2)
        assert np.all((preds == 0) | (preds == 1))

def test_qsvm_training_and_eval():
    rng = np.random.default_rng(42)
    X_q = rng.uniform(0, np.pi, size=(20, 4))
    y = (X_q[:, 0] > np.pi / 2).astype(int)
    
    engine = QuantumEngine(n_qubits=4, n_layers=1)
    engine.fit_qsvm(X_q, y)
    
    preds = engine.predict_qsvm(X_q)
    probas = engine.predict_qsvm_proba(X_q)
    
    assert len(preds) == 20
    assert probas.shape == (20, 2)
    
    metrics = evaluate_model(y, preds, probas[:, 1])
    assert 0.0 <= metrics['Accuracy'] <= 1.0
    assert 0.0 <= metrics['ROC-AUC'] <= 1.0
