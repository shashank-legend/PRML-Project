"""Traditional machine learning model specifications and cross-validation runner.

Strictly traditional ML only (scikit-learn):
NO neural networks, NO deep learning, NO pretrained models.
"""
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

from src.config import SEED
from src.metrics import compute_sample_weights, evaluate_predictions
from src.preprocessing import build_preprocessor


@dataclass
class CandidateSpec:
    name: str
    preprocess_mode: str
    scale_numeric: bool
    make_estimator: Callable[[], object]
    use_metric_sample_weight: bool = False
    is_baseline: bool = False


@dataclass
class CVModelResult:
    name: str
    fold_metrics: List[Dict[str, float]]
    oof_prob_adhd: np.ndarray
    oof_prob_sex: np.ndarray
    summary: Dict[str, float]
    spec: CandidateSpec


def get_candidate_specs(n_connectome: int, seed: int = SEED) -> List[CandidateSpec]:
    """Return a compact, defensible suite of traditional ML baselines and candidates."""
    pca_k = max(16, min(128, n_connectome)) if n_connectome > 0 else 16
    sel_k = max(16, min(250, n_connectome)) if n_connectome > 0 else 16

    return [
        CandidateSpec(
            name="Baseline: Majority Class",
            preprocess_mode="raw",
            scale_numeric=False,
            make_estimator=lambda: DummyClassifier(strategy="most_frequent"),
            is_baseline=True,
        ),
        CandidateSpec(
            name="Baseline: Logistic Regression (Raw)",
            preprocess_mode="raw",
            scale_numeric=True,
            make_estimator=lambda: LogisticRegression(
                C=1.0, max_iter=1500, solver="lbfgs", random_state=seed
            ),
            is_baseline=True,
        ),
        CandidateSpec(
            name="Logistic Regression (L2 Balanced, Raw)",
            preprocess_mode="raw",
            scale_numeric=True,
            make_estimator=lambda: LogisticRegression(
                C=0.05,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=seed,
            ),
        ),
        CandidateSpec(
            name=f"Logistic Regression (L2 Balanced, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: LogisticRegression(
                C=0.10,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=seed,
            ),
        ),
        CandidateSpec(
            name=f"Logistic Regression (L2 Balanced, SelectK-{sel_k})",
            preprocess_mode="select_k",
            scale_numeric=True,
            make_estimator=lambda: LogisticRegression(
                C=0.10,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=seed,
            ),
        ),
        CandidateSpec(
            name=f"Linear SVM (Calibrated Balanced, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=0.05, class_weight="balanced", max_iter=5000, random_state=seed
                ),
                cv=3,
                method="sigmoid",
            ),
        ),
        CandidateSpec(
            name=f"RBF SVM (Balanced, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: SVC(
                C=1.0,
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            ),
        ),
        CandidateSpec(
            name=f"Random Forest (Balanced, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        CandidateSpec(
            name=f"Extra Trees (Balanced, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: ExtraTreesClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
        ),
        CandidateSpec(
            name=f"HistGradientBoosting (2x-Weighted, PCA-{pca_k})",
            preprocess_mode="pca",
            scale_numeric=True,
            make_estimator=lambda: HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=5,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=seed,
            ),
            use_metric_sample_weight=True,
        ),
    ]


def build_target_pipeline(
    spec: CandidateSpec,
    connectome_cols: List[str],
    quant_cols: List[str],
    cat_cols: List[str],
    seed: int = SEED,
) -> Pipeline:
    """Create a fresh unfitted sklearn Pipeline for one binary target."""
    pca_k = max(16, min(128, len(connectome_cols))) if connectome_cols else 16
    sel_k = max(16, min(250, len(connectome_cols))) if connectome_cols else 16

    pre = build_preprocessor(
        connectome_cols=connectome_cols,
        quant_cols=quant_cols,
        cat_cols=cat_cols,
        mode=spec.preprocess_mode,
        pca_components=pca_k,
        select_k=sel_k,
        scale_numeric=spec.scale_numeric,
        seed=seed,
    )
    est = spec.make_estimator()
    return Pipeline([("preprocess", pre), ("model", est)])


def _predict_pos_proba(fitted_pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    if hasattr(fitted_pipe, "predict_proba"):
        proba = fitted_pipe.predict_proba(X)
        if proba.shape[1] == 1:
            cls = int(fitted_pipe.classes_[0])
            return np.full(len(X), float(cls), dtype=np.float64)
        return proba[:, 1].astype(np.float64)
    preds = fitted_pipe.predict(X)
    return np.asarray(preds, dtype=np.float64)


def summarize_fold_metrics(fold_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    keys = ["adhd_f1_weighted", "sex_f1_weighted", "project_score", "adhd_accuracy", "sex_accuracy"]
    summary: Dict[str, float] = {}
    for k in keys:
        vals = np.array([m[k] for m in fold_metrics], dtype=np.float64)
        summary[f"{k}_mean"] = float(np.mean(vals))
        summary[f"{k}_std"] = float(np.std(vals, ddof=0))
    return summary


def run_cv_for_spec(
    spec: CandidateSpec,
    X_dev: pd.DataFrame,
    y_adhd_dev: np.ndarray,
    y_sex_dev: np.ndarray,
    cv_folds: List[Tuple[np.ndarray, np.ndarray]],
    connectome_cols: List[str],
    quant_cols: List[str],
    cat_cols: List[str],
    seed: int = SEED,
) -> CVModelResult:
    """Evaluate a candidate model specification across the exact shared CV folds."""
    n_dev = len(X_dev)
    oof_adhd = np.zeros(n_dev, dtype=np.float64)
    oof_sex = np.zeros(n_dev, dtype=np.float64)
    fold_metrics: List[Dict[str, float]] = []

    base_pipe = build_target_pipeline(
        spec=spec,
        connectome_cols=connectome_cols,
        quant_cols=quant_cols,
        cat_cols=cat_cols,
        seed=seed,
    )

    for tr_idx, va_idx in cv_folds:
        X_tr = X_dev.iloc[tr_idx]
        X_va = X_dev.iloc[va_idx]
        y_a_tr, y_a_va = y_adhd_dev[tr_idx], y_adhd_dev[va_idx]
        y_s_tr, y_s_va = y_sex_dev[tr_idx], y_sex_dev[va_idx]

        pipe_adhd = clone(base_pipe)
        pipe_sex = clone(base_pipe)

        if spec.use_metric_sample_weight:
            sw_tr = compute_sample_weights(y_a_tr, y_s_tr)
            pipe_adhd.fit(X_tr, y_a_tr, model__sample_weight=sw_tr)
            pipe_sex.fit(X_tr, y_s_tr, model__sample_weight=sw_tr)
        else:
            pipe_adhd.fit(X_tr, y_a_tr)
            pipe_sex.fit(X_tr, y_s_tr)

        p_a_prob = _predict_pos_proba(pipe_adhd, X_va)
        p_s_prob = _predict_pos_proba(pipe_sex, X_va)

        oof_adhd[va_idx] = p_a_prob
        oof_sex[va_idx] = p_s_prob

        p_a_bin = (p_a_prob >= 0.5).astype(int)
        p_s_bin = (p_s_prob >= 0.5).astype(int)
        fold_metrics.append(evaluate_predictions(y_a_va, y_s_va, p_a_bin, p_s_bin))

    return CVModelResult(
        name=spec.name,
        fold_metrics=fold_metrics,
        oof_prob_adhd=oof_adhd,
        oof_prob_sex=oof_sex,
        summary=summarize_fold_metrics(fold_metrics),
        spec=spec,
    )
