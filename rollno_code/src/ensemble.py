"""Cross-validated probability ensemble investigation."""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from src.metrics import evaluate_predictions
from src.models import CVModelResult, summarize_fold_metrics


@dataclass
class EnsembleResult:
    name: str
    adhd_models: Tuple[str, str]
    sex_models: Tuple[str, str]
    weight_adhd_first: float
    weight_sex_first: float
    fold_metrics: List[Dict[str, float]]
    oof_prob_adhd: np.ndarray
    oof_prob_sex: np.ndarray
    summary: Dict[str, float]
    improves_over_best_single: bool


def evaluate_cv_ensemble(
    results: List[CVModelResult],
    y_adhd_dev: np.ndarray,
    y_sex_dev: np.ndarray,
    cv_folds: List[Tuple[np.ndarray, np.ndarray]],
    best_single_cv_score: float,
) -> EnsembleResult:
    """
    Blend probabilities from the top two distinct non-baseline models per target.
    Weights are chosen strictly via nested CV on the 80% dev folds.
    If the ensemble does not beat the best single/target-specific model,
    improves_over_best_single is False and it is not forced.
    """
    non_baselines = [r for r in results if not r.spec.is_baseline]
    if len(non_baselines) < 2:
        raise ValueError("Need at least 2 non-baseline candidate models to evaluate an ensemble.")

    ranked_adhd = sorted(
        non_baselines, key=lambda r: r.summary["adhd_f1_weighted_mean"], reverse=True
    )
    ranked_sex = sorted(
        non_baselines, key=lambda r: r.summary["sex_f1_weighted_mean"], reverse=True
    )

    a1, a2 = ranked_adhd[0], ranked_adhd[1]
    s1, s2 = ranked_sex[0], ranked_sex[1]

    weight_grid = [round(0.1 * i, 1) for i in range(11)]  # 0.0 .. 1.0
    oof_a = np.zeros(len(y_adhd_dev), dtype=np.float64)
    oof_s = np.zeros(len(y_sex_dev), dtype=np.float64)
    fold_metrics: List[Dict[str, float]] = []
    fold_wa: List[float] = []
    fold_ws: List[float] = []

    for tr_idx, va_idx in cv_folds:
        # Select blend weights using ONLY training-fold OOF predictions
        best_score_tr = -1.0
        best_wa, best_ws = 0.5, 0.5

        for wa in weight_grid:
            pa_tr = (wa * a1.oof_prob_adhd[tr_idx] + (1.0 - wa) * a2.oof_prob_adhd[tr_idx] >= 0.5).astype(int)
            for ws in weight_grid:
                ps_tr = (ws * s1.oof_prob_sex[tr_idx] + (1.0 - ws) * s2.oof_prob_sex[tr_idx] >= 0.5).astype(int)
                sc = evaluate_predictions(y_adhd_dev[tr_idx], y_sex_dev[tr_idx], pa_tr, ps_tr)["project_score"]
                if sc > best_score_tr + 1e-12:
                    best_score_tr = sc
                    best_wa, best_ws = wa, ws

        fold_wa.append(best_wa)
        fold_ws.append(best_ws)

        pa_va_prob = best_wa * a1.oof_prob_adhd[va_idx] + (1.0 - best_wa) * a2.oof_prob_adhd[va_idx]
        ps_va_prob = best_ws * s1.oof_prob_sex[va_idx] + (1.0 - best_ws) * s2.oof_prob_sex[va_idx]
        oof_a[va_idx] = pa_va_prob
        oof_s[va_idx] = ps_va_prob

        fold_metrics.append(
            evaluate_predictions(
                y_adhd_dev[va_idx],
                y_sex_dev[va_idx],
                (pa_va_prob >= 0.5).astype(int),
                (ps_va_prob >= 0.5).astype(int),
            )
        )

    summary = summarize_fold_metrics(fold_metrics)
    final_wa = float(np.round(np.mean(fold_wa), 2))
    final_ws = float(np.round(np.mean(fold_ws), 2))
    improves = summary["project_score_mean"] > best_single_cv_score + 1e-4

    return EnsembleResult(
        name=f"Final Ensemble (Weighted Blend)",
        adhd_models=(a1.name, a2.name),
        sex_models=(s1.name, s2.name),
        weight_adhd_first=final_wa,
        weight_sex_first=final_ws,
        fold_metrics=fold_metrics,
        oof_prob_adhd=oof_a,
        oof_prob_sex=oof_s,
        summary=summary,
        improves_over_best_single=improves,
    )
