"""Leak-free scikit-learn preprocessing pipelines fitted strictly inside CV folds."""
from typing import List
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop redundant features whose pairwise |r| exceeds threshold inside fit() ONLY."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold
        self.keep_mask_: np.ndarray = np.array([])

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=np.float64)
        n_features = X_arr.shape[1]
        if n_features <= 1:
            self.keep_mask_ = np.ones(n_features, dtype=bool)
            return self

        # Compute correlation safely on training fold only
        stds = np.std(X_arr, axis=0)
        valid = stds > 1e-12
        keep = np.copy(valid)
        if valid.sum() > 1:
            corr = np.corrcoef(X_arr[:, valid], rowvar=False)
            corr = np.abs(np.nan_to_num(corr, nan=0.0))
            upper = np.triu(corr, k=1)
            drop_valid = np.any(upper > self.threshold, axis=0)
            valid_indices = np.where(valid)[0]
            keep[valid_indices[drop_valid]] = False

        self.keep_mask_ = keep
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr[:, self.keep_mask_]


def build_preprocessor(
    connectome_cols: List[str],
    quant_cols: List[str],
    cat_cols: List[str],
    mode: str = "raw",
    pca_components: int = 128,
    select_k: int = 250,
    scale_numeric: bool = True,
    seed: int = SEED,
) -> ColumnTransformer:
    """
    Build a leak-free ColumnTransformer for raw vs reduced feature representations.

    Modes:
    - "raw": median imputation + constant removal (+ optional scaling) on all features
    - "pca": median imputation + variance filter + scaling + PCA on high-dim connectome
    - "select_k": median imputation + variance filter + scaling + supervised SelectKBest on connectome
    - "corr_pca": variance filter + correlation filter (on non-connectome) + PCA on connectome
    """
    transformers = []

    if connectome_cols:
        conn_steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("var_filter", VarianceThreshold(threshold=0.0 if mode == "raw" else 1e-4)),
        ]
        if scale_numeric or mode in {"pca", "select_k", "corr_pca"}:
            conn_steps.append(("scaler", StandardScaler()))

        if mode in {"pca", "corr_pca"}:
            conn_steps.append(
                ("pca", PCA(n_components=pca_components, svd_solver="randomized", random_state=seed))
            )
        elif mode == "select_k":
            conn_steps.append(
                ("select_k", SelectKBest(score_func=f_classif, k=select_k))
            )

        transformers.append(("connectome", Pipeline(conn_steps), connectome_cols))

    if quant_cols:
        quant_steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("var_filter", VarianceThreshold(threshold=0.0)),
        ]
        if mode == "corr_pca":
            quant_steps.append(("corr_filter", CorrelationFilter(threshold=0.95)))
        if scale_numeric:
            quant_steps.append(("scaler", StandardScaler()))
        transformers.append(("quant", Pipeline(quant_steps), quant_cols))

    if cat_cols:
        cat_steps = [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
