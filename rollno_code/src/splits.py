"""Protected 20% holdout split and shared StratifiedKFold CV split creation."""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import HOLDOUT_FRACTION, N_SPLITS, SEED


@dataclass
class DataSplits:
    dev_indices: np.ndarray
    holdout_indices: np.ndarray
    cv_folds: List[Tuple[np.ndarray, np.ndarray]]
    strata_all: pd.Series
    strata_dev: pd.Series


def create_stratified_splits(
    ids: pd.Series,
    y_adhd: pd.Series,
    y_sex: pd.Series,
    id_col: str,
    holdout_ids_path: Path,
    holdout_fraction: float = HOLDOUT_FRACTION,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
) -> DataSplits:
    """
    Reserve an untouched 20% holdout set stratified jointly on (ADHD, Sex)
    BEFORE any preprocessing, feature selection, or modeling.
    Save held-out IDs to outputs/holdout_ids.csv and return fixed CV folds
    on the remaining 80% development set.
    """
    strata = y_adhd.astype(int).astype(str) + "_" + y_sex.astype(int).astype(str)
    all_indices = np.arange(len(ids))

    dev_idx, holdout_idx = train_test_split(
        all_indices,
        test_size=holdout_fraction,
        stratify=strata,
        random_state=seed,
    )

    # Sort indices deterministically
    dev_idx = np.sort(dev_idx)
    holdout_idx = np.sort(holdout_idx)

    # Save held-out IDs cleanly (IDs only, no leaked target manipulation)
    holdout_ids_path.parent.mkdir(parents=True, exist_ok=True)
    holdout_id_df = pd.DataFrame({id_col: ids.iloc[holdout_idx].values})
    holdout_id_df.to_csv(holdout_ids_path, index=False)

    strata_dev = strata.iloc[dev_idx].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # Fold indices are relative to dev_idx (0 .. len(dev_idx)-1)
    cv_folds: List[Tuple[np.ndarray, np.ndarray]] = []
    dummy_X = np.zeros(len(dev_idx))
    for tr_idx, va_idx in skf.split(dummy_X, strata_dev):
        cv_folds.append((tr_idx, va_idx))

    return DataSplits(
        dev_indices=dev_idx,
        holdout_indices=holdout_idx,
        cv_folds=cv_folds,
        strata_all=strata,
        strata_dev=strata_dev,
    )
