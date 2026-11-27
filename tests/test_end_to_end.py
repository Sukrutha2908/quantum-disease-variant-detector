import os
import sys
import numpy as np
import pytest

from core.genomic_features import GenomicFeaturePipeline
from core.quantum_engine import QuantumEngine
from core.classical_engine import ClassicalBaselines
from core.benchmark import evaluate_model
from data.clinvar_generator import generate_clinvar_dataset, REAL_CLINICAL_PRESETS

def test_full_pipeline_and_models():
    # 1. Dataset
    df = generate_clinvar_dataset(n_samples=60)
    assert len(df) == 60
    assert 'cadd_phred' in df.columns
    assert 'label' in df.columns

    # 2. Features
    pipeline = GenomicFeaturePipeline(n_quantum_qubits=4)
    pipeline.fit(df)
    X_c = pipeline.transform_classical(df)
    X_q = pipeline.transform_quantum(df)
    y = df['label'].values

    assert X_c.shape[0] == 60
    assert X_q.shape == (60, 4)

    # 3. Quantum Engine
    q_engine = QuantumEngine(n_qubits=4, n_layers=1)
    
    # QSVM
    q_engine.fit_qsvm(X_q[:40], y[:40])
    qsvm_preds = q_engine.predict_qsvm(X_q[40:])
    qsvm_probas = q_engine.predict_qsvm_proba(X_q[40:])
    assert len(qsvm_preds) == 20
    assert qsvm_probas.shape == (20, 2)

    # VQC
    q_engine.fit_vqc(X_q[:40], y[:40], epochs=4, lr=0.15)
    vqc_preds = q_engine.predict_vqc(X_q[40:])
    vqc_probas = q_engine.predict_vqc_proba(X_q[40:])
    assert len(vqc_preds) == 20
    assert vqc_probas.shape == (20, 2)

    # 4. Classical
    c_engine = ClassicalBaselines()
    c_engine.fit(X_c[:40], y[:40])
    for name in c_engine.models:
        preds = c_engine.predict(name, X_c[40:])
        probas = c_engine.predict_proba(name, X_c[40:])
        metrics = evaluate_model(y[40:], preds, probas[:, 1])
        assert 0.0 <= metrics['Accuracy'] <= 1.0

    # 5. Single Variant Predict on Real Clinical Preset (BRCA1 Pathogenic)
    brca1_preset = REAL_CLINICAL_PRESETS[0]
    x_single_c, x_single_q = pipeline.transform_single(brca1_preset)
    pred_vqc = q_engine.predict_vqc_proba(x_single_q)[0, 1]
    pred_qsvm = q_engine.predict_qsvm_proba(x_single_q)[0, 1]
    
    assert 0.0 <= pred_vqc <= 1.0
    assert 0.0 <= pred_qsvm <= 1.0
    
    # Statevector
    state = q_engine.get_quantum_state(x_single_q[0])
    assert len(state) == 16
    assert np.isclose(np.sum(np.abs(state)**2), 1.0, atol=1e-5)
