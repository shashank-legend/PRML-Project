"""Cross-validated threshold optimization without holdout leakage."""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from src.config import THRESHOLD_GRID
from src.metrics import evaluate_predictions, project_score


@dataclass
class ThresholdSelectionResult:
    default_cv_score_mean: float
    default_cv_score_std: float
    tuned_cv_score_mean: float
    tuned_cv_score_std: float
    use_tuned: bool
    chosen_threshold_adhd: float
    chosen_threshold_sex: float
    grid_heatmap: List[Dict[str, float]]


def _find_best_thresholds_on_subset(
    y_adhd: np.ndarray,
    y_sex: np.ndarray,
    prob_adhd: np.ndarray,
    prob_sex: np.ndarray,
    grid: List[float],
) -> Tuple[float, float, float]:
    """Grid search (t_adhd, t_sex) maximizing project_score on a CV training slice."""
    best_score = -1.0
    best_ta = 0.50
    best_ts = 0.50
    for ta in grid:
        pa = (prob_adhd >= ta).astype(int)
        for ts in grid:
            ps = (prob_sex >= ts).astype(int)
            sc = project_score(y_adhd, y_sex, pa, ps)
            if sc > best_score + 1e-12:
                best_score = sc
                best_ta = ta
                best_ts = ts
    return float(best_ta), float(best_ts), float(best_score)


def optimize_thresholds_nested_cv(
    y_adhd_dev: np.ndarray,
    y_sex_dev: np.ndarray,
    oof_prob_adhd: np.ndarray,
    oof_prob_sex: np.ndarray,
    cv_folds: List[Tuple[np.ndarray, np.ndarray]],
    grid: List[float] = THRESHOLD_GRID,
) -> ThresholdSelectionResult:
    """
    Evaluate threshold tuning cleanly inside CV folds:
    - For each fold k, find best (t_adhd, t_sex) on the OTHER folds' OOF predictions.
    - Score fold k using those thresholds and compare against fixed 0.50.
    - If tuned thresholds improve mean CV project score, compute the final frozen
      (t_adhd, t_sex) across the full 80% OOF CV predictions; otherwise keep 0.50.
    """
    default_scores: List[float] = []
    tuned_scores: List[float] = []
    fold_thresholds: List[Tuple[float, float]] = []

    for tr_idx, va_idx in cv_folds:
        # Default 0.50 on fold k
        m_def = evaluate_predictions(
            y_adhd_dev[va_idx],
            y_sex_dev[va_idx],
            (oof_prob_adhd[va_idx] >= 0.50).astype(int),
            (oof_prob_sex[va_idx] >= 0.50).astype(int),
        )
        default_scores.append(m_def["project_score"])

        # Nested threshold search on tr_idx OOF slice only
        ta_k, ts_k, _ = _find_best_thresholds_on_subset(
            y_adhd_dev[tr_idx],
            y_sex_dev[tr_idx],
            oof_prob_adhd[tr_idx],
            oof_prob_sex[tr_idx],
            grid,
        )
        fold_thresholds.append((ta_k, ts_k))
        m_tun = evaluate_predictions(
            y_adhd_dev[va_idx],
            y_sex_dev[va_idx],
            (oof_prob_adhd[va_idx] >= ta_k).astype(int),
            (oof_prob_sex[va_idx] >= ts_k).astype(int),
        )
        tuned_scores.append(m_tun["project_score"])

    def_mean = float(np.mean(default_scores))
    def_std = float(np.std(default_scores, ddof=0))
    tun_mean = float(np.mean(tuned_scores))
    tun_std = float(np.std(tuned_scores, ddof=0))

    use_tuned = tun_mean > def_mean + 1e-4

    if use_tuned:
        final_ta, final_ts, _ = _find_best_thresholds_on_subset(
            y_adhd_dev, y_sex_dev, oof_prob_adhd, oof_prob_sex, grid
        )
    else:
        final_ta, final_ts = 0.50, 0.50

    # Record full OOF threshold sensitivity surface (80% dev only) for Figure 3
    heatmap_rows: List[Dict[str, float]] = []
    for ta in grid:
        pa = (oof_prob_adhd >= ta).astype(int)
        for ts in grid:
            ps = (oof_prob_sex >= ts).astype(int)
            sc = project_score(y_adhd_dev, y_sex_dev, pa, ps)
            heatmap_rows.append({"t_adhd": ta, "t_sex": ts, "oof_project_score": sc})

    return ThresholdSelectionResult(
        default_cv_score_mean=def_mean,
        default_cv_score_std=def_std,
        tuned_cv_score_mean=tun_mean,
        tuned_cv_score_std=tun_std,
        use_tuned=use_tuned,
        chosen_threshold_adhd=final_ta,
        chosen_threshold_sex=final_ts,
        grid_heatmap=heatmap_rows,
    )
