# Classical Machine Learning Baselines for Comparative Genomics Benchmark
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

class ClassicalBaselines:
    def __init__(self):
        self.models = {
            'Support Vector Machine (RBF)': SVC(kernel='rbf', C=1.5, probability=True, random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
            'Logistic Regression': LogisticRegression(max_iter=500, random_state=42)
        }
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        for name, model in self.models.items():
            model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError('Classical models must be fitted before predict.')
        return self.models[model_name].predict(X)

    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError('Classical models must be fitted before predict_proba.')
        return self.models[model_name].predict_proba(X)

    def get_all_predictions(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {name: self.predict(name, X) for name in self.models}

    def get_all_probas(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {name: self.predict_proba(name, X) for name in self.models}
