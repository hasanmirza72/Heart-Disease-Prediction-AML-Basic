"""
Shared settings and preprocessing used by all phases.

Keeping the folder paths, the train/test split and the preprocessing pipeline
in one file guarantees that every phase uses exactly the same ones.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Folders, relative to the repository root (scripts can be run from anywhere)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT
VISUALS_DIR = ROOT / 'Visuals'
RESULTS_DIR = ROOT / 'Results'
for folder in (VISUALS_DIR, RESULTS_DIR):
    folder.mkdir(exist_ok=True)

RAW_FILE = DATA_DIR / 'heart_disease_raw.csv'
CLEANED_FILE = DATA_DIR / 'heart_disease_cleaned.csv'

RANDOM_STATE = 42
TEST_SIZE = 0.2

COLUMNS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
           'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
FEATURES = COLUMNS[:-1]  # 'target' and 'hospital' are never model inputs
CATEGORICAL = ('sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal')


def load_and_split():
    """Stratified 80/20 split. Hospital labels are returned for reporting only."""
    df = pd.read_csv(CLEANED_FILE)
    return train_test_split(df[FEATURES], df['target'].astype(int), df['hospital'],
                            test_size=TEST_SIZE, stratify=df['target'],
                            random_state=RANDOM_STATE)


class ScaledKNNImputer(BaseEstimator, TransformerMixin):
    """KNN imputation on standardised features.

    Without scaling, cholesterol (0-600) would dominate the distance between
    patients. Imputed categorical values are snapped to the nearest valid
    category (e.g. thal -> 3, 6 or 7).
    """

    def __init__(self, n_neighbors=5, categorical=()):
        self.n_neighbors = n_neighbors
        self.categorical = categorical

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X)
        self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors).fit(self.scaler_.transform(X))
        self.cat_values_ = {c: np.sort(X[c].dropna().unique()) for c in self.categorical}
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        filled = self.scaler_.inverse_transform(self.imputer_.transform(self.scaler_.transform(X)))
        out = pd.DataFrame(filled, columns=self.columns_, index=X.index)
        for col, valid in self.cat_values_.items():
            missing = X[col].isna().to_numpy()
            if missing.any():
                vals = out.loc[missing, col].to_numpy()
                out.loc[missing, col] = valid[np.abs(vals[:, None] - valid).argmin(axis=1)]
        return out


def make_pipeline(model):
    """Impute -> scale -> model. Every step is fitted on training data only,
    and refitted inside each cross-validation fold."""
    return Pipeline([
        ('impute', ScaledKNNImputer(n_neighbors=5, categorical=CATEGORICAL)),
        ('scale', StandardScaler()),
        ('model', model),
    ])