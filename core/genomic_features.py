# Genomic Feature Extraction and Normalization for Quantum/Classical ML
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

FEATURE_COLS = [
    'cadd_phred',
    'sift_score',
    'polyphen_score',
    'phylop_score',
    'log_af'
]

CONSEQUENCE_RISK = {
    'stop_gained': 1.0,
    'frameshift_variant': 0.95,
    'splice_donor_variant': 0.90,
    'splice_acceptor_variant': 0.90,
    'inframe_deletion': 0.75,
    'missense_variant': 0.50,
    'intron_variant': 0.15,
    'synonymous_variant': 0.05
}

class GenomicFeaturePipeline:
    def __init__(self, n_quantum_qubits: int = 4):
        self.n_quantum_qubits = n_quantum_qubits
        self.scaler = MinMaxScaler(feature_range=(0, np.pi))
        self.classical_scaler = StandardScaler()
        self.pca = None
        self.actual_pca_components = n_quantum_qubits
        self.is_fitted = False

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Log-transformed allele frequency
        af = df['gnomad_af'].fillna(1e-6).clip(lower=1e-8, upper=1.0)
        df['log_af'] = -np.log10(af)
        
        # Consequence severity numeric weight
        df['consequence_risk'] = df['consequence'].map(CONSEQUENCE_RISK).fillna(0.4)
        
        # Transition vs Transversion (Ts/Tv)
        purines = {'A', 'G'}
        pyrimidines = {'C', 'T'}
        def is_transition(row):
            ref = str(row.get('ref', '')).upper()
            alt = str(row.get('alt', '')).upper()
            if (ref in purines and alt in purines) or (ref in pyrimidines and alt in pyrimidines):
                return 1.0
            return 0.0
        df['is_transition'] = df.apply(is_transition, axis=1)
        
        cols = FEATURE_COLS + ['consequence_risk', 'is_transition']
        return df[cols].fillna(0.0)

    def fit(self, df: pd.DataFrame):
        X_eng = self._engineer_features(df)
        self.classical_scaler.fit(X_eng)
        X_std = self.classical_scaler.transform(X_eng)
        
        # Fit PCA for quantum register dimension matching
        n_samples, n_features = X_std.shape
        self.actual_pca_components = min(n_samples, n_features, self.n_quantum_qubits)
        self.pca = PCA(n_components=self.actual_pca_components, random_state=42)
        self.pca.fit(X_std)
        X_reduced = self.pca.transform(X_std)
        
        # If reduced has fewer columns than qubits, pad with zeros
        if X_reduced.shape[1] < self.n_quantum_qubits:
            pad_width = self.n_quantum_qubits - X_reduced.shape[1]
            X_reduced = np.pad(X_reduced, ((0, 0), (0, pad_width)), mode='constant')

        self.scaler.fit(X_reduced)
        self.is_fitted = True
        return self

    def transform_classical(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError('Pipeline must be fitted before transform.')
        X_eng = self._engineer_features(df)
        return self.classical_scaler.transform(X_eng)

    def transform_quantum(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError('Pipeline must be fitted before transform.')
        X_std = self.transform_classical(df)
        X_pca = self.pca.transform(X_std)
        if X_pca.shape[1] < self.n_quantum_qubits:
            pad_width = self.n_quantum_qubits - X_pca.shape[1]
            X_pca = np.pad(X_pca, ((0, 0), (0, pad_width)), mode='constant')
        # Scaled strictly to [0, np.pi] for quantum angle rotation
        X_quantum = self.scaler.transform(X_pca)
        return np.clip(X_quantum, 0.0, np.pi)

    def transform_single(self, variant_dict: dict) -> tuple[np.ndarray, np.ndarray]:
        df = pd.DataFrame([variant_dict])
        x_class = self.transform_classical(df)
        x_quant = self.transform_quantum(df)
        return x_class, x_quant
