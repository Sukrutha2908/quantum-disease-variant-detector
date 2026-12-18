import json
import xml.etree.ElementTree as ET
import numpy as np
import pytest

from core.clinical_report_engine import (
    CLINICAL_KNOWLEDGE_BASE,
    SAMPLE_CLINICAL_REPORTS,
    parse_clinical_report_text,
    evaluate_clinical_report,
    evaluate_clinical_report_batch,
    generate_printable_html_report,
)
from core import clinvar_client
from core.genomic_features import GenomicFeaturePipeline
from core.quantum_engine import QuantumEngine
from core.classical_engine import ClassicalBaselines
from data.clinvar_generator import generate_clinvar_dataset


def _build_test_system():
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

    return {'pipeline': pipeline, 'q_engine': q_engine, 'c_engine': c_engine}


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
    for _, sample in SAMPLE_CLINICAL_REPORTS.items():
        parsed = parse_clinical_report_text(sample['raw_text'])
        assert parsed['detected_gene'] == sample['detected_gene']
        assert parsed['patient_name'] == sample['patient_name']
        assert parsed['cadd_phred'] > 0
        assert 0.0 <= parsed['sift_score'] <= 1.0
        assert parsed['ref'] == sample['ref']
        assert parsed['alt'] == sample['alt']


def test_evaluate_report_and_generate_html():
    system = _build_test_system()

    sample_brca = SAMPLE_CLINICAL_REPORTS['Sample 1: Oncology Panel - BRCA1 Pathogenic Mutation']
    parsed = parse_clinical_report_text(sample_brca['raw_text'])
    eval_res = evaluate_clinical_report(parsed, system)

    assert 0.0 <= eval_res['harmfulness_pct'] <= 100.0
    assert eval_res['severity_tier'] in [
        'HIGHER EXPERIMENTAL MODEL SCORE',
        'INTERMEDIATE EXPERIMENTAL MODEL SCORE',
        'LOWER EXPERIMENTAL MODEL SCORE',
    ]
    assert len(eval_res['knowledge']['prescribed_medicines']) > 0

    html = generate_printable_html_report(eval_res)
    assert 'Eleanor Vance' in html
    assert 'BRCA1' in html
    assert 'Olaparib' not in html
    assert 'Experimental model score' in html
    assert 'not a clinical risk probability' in html


def test_batch_report_respects_missing_annotations():
    system = _build_test_system()
    payload = "CSV_TABLE_JSON:" + json.dumps([
        {
            'patient_name': 'Jane Test',
            'sample_id': 'CASE-1',
            'gene': 'BRCA1',
            'chrom': '17',
            'pos': 43057062,
            'ref': 'C',
            'alt': 'CC',
            'consequence': 'frameshift_variant',
            'cadd_phred': 34.0,
            'sift_score': 0.0,
            'polyphen_score': 0.99,
            'phylop_score': 7.82,
            'gnomad_af': 0.00004,
        },
        {
            'patient_name': 'Jane Test',
            'sample_id': 'CASE-1',
            'gene': 'UNKNOWN_GENE',
            'chrom': '1',
            'pos': 12345,
            'ref': 'A',
            'alt': 'G',
        },
    ])
    parsed = parse_clinical_report_text(payload)
    batch = evaluate_clinical_report_batch(parsed, system)

    assert batch['patient_summary']['total_variants'] == 2
    assert batch['patient_summary']['evaluated_variants'] == 1
    assert batch['patient_summary']['not_evaluated_variants'] == 1
    assert batch['variants'][0]['evaluation_status'] == 'Evaluated'
    assert batch['variants'][1]['evaluation_status'] == 'Not evaluated'


def test_clinvar_exact_match_xml_parsing(monkeypatch):
    sample_xml = """<?xml version="1.0" encoding="utf-8"?>
    <ClinVarResult-Set>
      <VariationArchive VariationID="17677" Accession="VCV000017677">
        <ClassifiedRecord>
          <SimpleAllele>
            <Location>
              <SequenceLocation Assembly="GRCh38" Chr="17" positionVCF="43057062" referenceAlleleVCF="T" alternateAlleleVCF="TG" />
            </Location>
          </SimpleAllele>
          <Classifications>
            <GermlineClassification>
              <Description>Pathogenic</Description>
              <ReviewStatus>reviewed by expert panel</ReviewStatus>
            </GermlineClassification>
          </Classifications>
          <ClinicalAssertionList>
            <ClinicalAssertion>
              <Classification>
                <ReviewStatus>reviewed by expert panel</ReviewStatus>
                <GermlineClassification>Pathogenic</GermlineClassification>
              </Classification>
              <TraitSet><Trait><Name><ElementValue Type="Preferred">Hereditary breast and ovarian cancer syndrome</ElementValue></Name></Trait></TraitSet>
            </ClinicalAssertion>
          </ClinicalAssertionList>
        </ClassifiedRecord>
      </VariationArchive>
    </ClinVarResult-Set>"""

    monkeypatch.setattr(clinvar_client, "_fetch_candidate_records", lambda chrom, pos, assembly, email: ("17677",))
    monkeypatch.setattr(clinvar_client, "_fetch_vcv", lambda variation_id, email: ET.fromstring(sample_xml))

    res = clinvar_client.lookup_clinvar_variant(
        {"chrom": "17", "pos": 43057062, "ref": "T", "alt": "TG"},
        assembly="GRCh38",
    )
    assert res["found"] is True
    assert len(res["records"]) == 1
    assert res["records"][0]["clinical_significance"] == "Pathogenic"
    assert res["records"][0]["vcv_accession"] == "VCV000017677"
