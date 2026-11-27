import numpy as np
import pandas as pd
import pytest
from core.genomic_features import GenomicFeaturePipeline

def test_genomic_feature_pipeline():
    # Sample variant records
    data = [
        {
            'variant_id': 'VAR1',
            'gene': 'BRCA1',
            'chrom': '17',
            'pos': 43045712,
            'ref': 'C',
            'alt': 'T',
            'consequence': 'missense_variant',
            'cadd_phred': 32.0,
            'sift_score': 0.01,
            'polyphen_score': 0.95,
            'phylop_score': 7.5,
            'gnomad_af': 0.00001,
            'label': 1
        },
        {
            'variant_id': 'VAR2',
            'gene': 'BRCA1',
            'chrom': '17',
            'pos': 43071077,
            'ref': 'A',
            'alt': 'G',
            'consequence': 'synonymous_variant',
            'cadd_phred': 5.0,
            'sift_score': 0.90,
            'polyphen_score': 0.05,
            'phylop_score': -0.2,
            'gnomad_af': 0.25,
            'label': 0
        }
    ]
    df = pd.DataFrame(data)
    
    pipeline = GenomicFeaturePipeline(n_quantum_qubits=4)
    pipeline.fit(df)
    
    assert pipeline.is_fitted
    
    X_class = pipeline.transform_classical(df)
    assert X_class.shape == (2, 7)  # 5 continuous + 2 engineered
    
    X_quant = pipeline.transform_quantum(df)
    assert X_quant.shape == (2, 4)
    assert np.all(X_quant >= 0.0 - 1e-5)
    assert np.all(X_quant <= np.pi + 1e-5)
