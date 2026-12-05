"""Official project evaluation metric and contextual accuracy utilities."""
from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_sample_weights(y_adhd, y_sex) -> np.ndarray:
    """Assign 2x weight to children who are simultaneously female (1) and ADHD+ (1)."""
    y_adhd_arr = np.asarray(y_adhd).astype(int)
    y_sex_arr = np.asarray(y_sex).astype(int)
    return 1 + ((y_adhd_arr == 1) & (y_sex_arr == 1)).astype(int)


def project_score(y_adhd, y_sex, p_adhd, p_sex) -> float:
    """
    Compute the primary project metric:
    mean of weighted ADHD F1 and weighted Sex F1,
    where female ADHD-positive children receive 2x weight.
    """
    y_adhd_arr = np.asarray(y_adhd).astype(int)
    y_sex_arr = np.asarray(y_sex).astype(int)
    p_adhd_arr = np.asarray(p_adhd).astype(int)
    p_sex_arr = np.asarray(p_sex).astype(int)

    w = compute_sample_weights(y_adhd_arr, y_sex_arr)

    f1_adhd = f1_score(y_adhd_arr, p_adhd_arr, sample_weight=w, zero_division=0)
    f1_sex = f1_score(y_sex_arr, p_sex_arr, sample_weight=w, zero_division=0)

    return float((f1_adhd + f1_sex) / 2.0)


def evaluate_predictions(y_adhd, y_sex, p_adhd, p_sex) -> Dict[str, float]:
    """Compute all required primary and contextual metrics using the shared weighting."""
    y_adhd_arr = np.asarray(y_adhd).astype(int)
    y_sex_arr = np.asarray(y_sex).astype(int)
    p_adhd_arr = np.asarray(p_adhd).astype(int)
    p_sex_arr = np.asarray(p_sex).astype(int)

    w = compute_sample_weights(y_adhd_arr, y_sex_arr)
    f1_adhd = float(f1_score(y_adhd_arr, p_adhd_arr, sample_weight=w, zero_division=0))
    f1_sex = float(f1_score(y_sex_arr, p_sex_arr, sample_weight=w, zero_division=0))
    score = project_score(y_adhd_arr, y_sex_arr, p_adhd_arr, p_sex_arr)

    acc_adhd = float(accuracy_score(y_adhd_arr, p_adhd_arr))
    acc_sex = float(accuracy_score(y_sex_arr, p_sex_arr))

    return {
        "adhd_f1_weighted": f1_adhd,
        "sex_f1_weighted": f1_sex,
        "project_score": score,
        "adhd_accuracy": acc_adhd,
        "sex_accuracy": acc_sex,
    }


def get_confusion_matrices(y_adhd, y_sex, p_adhd, p_sex) -> Dict[str, np.ndarray]:
    """Return 2x2 confusion matrices with explicit [0, 1] label ordering."""
    cm_adhd = confusion_matrix(
        np.asarray(y_adhd).astype(int),
        np.asarray(p_adhd).astype(int),
        labels=[0, 1],
    )
    cm_sex = confusion_matrix(
        np.asarray(y_sex).astype(int),
        np.asarray(p_sex).astype(int),
        labels=[0, 1],
    )
    return {"adhd": cm_adhd, "sex": cm_sex}
