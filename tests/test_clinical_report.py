import pytest
import numpy as np
import pandas as pd
from core.clinical_report_engine import (
    CLINICAL_KNOWLEDGE_BASE,
    SAMPLE_CLINICAL_REPORTS,
    parse_clinical_report_text,
    evaluate_clinical_report,
    generate_printable_html_report
)
from core.genomic_features import GenomicFeaturePipeline
from core.quantum_engine import QuantumEngine
from core.classical_engine import ClassicalBaselines
from data.clinvar_generator import generate_clinvar_dataset

def test_knowledge_base_integrity():
    required_genes = ['BRCA1', 'TP53', 'CFTR', 'LDLR', 'HBB', 'APOE']
    for gene in required_genes:
        assert gene in CLINICAL_KNOWLEDGE_BASE
        entry = CLINICAL_KNOWLEDGE_BASE[gene]
        assert 'disease_name' in entry
        assert 'inheritance' in entry
        assert 'prescribed_medicines' in entry
        assert len(entry['prescribed_medicines']) >= 1
        assert 'precautions' in entry
        assert len(entry['precautions']) >= 3

def test_parse_sample_reports():
    for name, sample in SAMPLE_CLINICAL_REPORTS.items():
        parsed = parse_clinical_report_text(sample['raw_text'])
        assert parsed['detected_gene'] == sample['detected_gene']
        assert parsed['patient_name'] == sample['patient_name']
        assert parsed['cadd_phred'] > 0
        assert 0.0 <= parsed['sift_score'] <= 1.0

def test_evaluate_report_and_generate_html():
    df = generate_clinvar_dataset(n_samples=40)
    pipeline = GenomicFeaturePipeline(n_quantum_qubits=4)
    pipeline.fit(df)

    q_engine = QuantumEngine(n_qubits=4, n_layers=1)
    q_engine.vqc_weights = np.zeros((1, 4, 2))
    q_engine.vqc_bias = 0.0
    X_q = pipeline.transform_quantum(df)
    y = df['label'].values
    q_engine.fit_qsvm(X_q[:30], y[:30])

    c_engine = ClassicalBaselines()
    X_c = pipeline.transform_classical(df)
    c_engine.fit(X_c[:30], y[:30])

    system = {'pipeline': pipeline, 'q_engine': q_engine, 'c_engine': c_engine}

    sample_brca = SAMPLE_CLINICAL_REPORTS['Sample 1: Oncology Panel - BRCA1 Pathogenic Mutation']
    parsed = parse_clinical_report_text(sample_brca['raw_text'])
    eval_res = evaluate_clinical_report(parsed, system)

    assert 0.0 <= eval_res['harmfulness_pct'] <= 100.0
    assert eval_res['severity_tier'] in [
        'HIGH RISK / PATHOGENIC',
        'MODERATE RISK / LIKELY PATHOGENIC (VUS)',
        'LOW RISK / LIKELY BENIGN'
    ]
    assert len(eval_res['knowledge']['prescribed_medicines']) > 0

    html = generate_printable_html_report(eval_res)
    assert 'Eleanor Vance' in html
    assert 'BRCA1' in html
    assert 'Olaparib' in html
    assert 'Harmfulness Risk' in html
