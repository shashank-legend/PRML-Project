"""Automatic dataset discovery, EDA summary, and leakage audit.

Does NOT hardcode Kaggle filenames or column names.
Does NOT inspect or tune on competition test labels.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import pandas as pd


@dataclass
class DatasetBundle:
    id_col: str
    adhd_col: str
    sex_col: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    y_adhd: pd.Series
    y_sex: pd.Series
    submission_template: pd.DataFrame
    submission_cols: List[str]
    connectome_cols: List[str]
    quant_cols: List[str]
    cat_cols: List[str]
    eda_report: Dict = field(default_factory=dict)


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file format: {path}")


def _find_data_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. "
            "Place the downloaded Kaggle competition files under rollno_code/data/ "
            "or set WIDS_DATA_DIR."
        )
    supported = {".csv", ".xlsx", ".xls", ".parquet"}
    files = sorted(
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in supported and not p.name.startswith("~$")
    )
    if not files:
        raise FileNotFoundError(
            f"No CSV/XLSX/Parquet files found under {data_dir}."
        )
    return files


def _detect_id_col(tables: Dict[Path, pd.DataFrame]) -> str:
    """Identify the shared subject identifier column across tables."""
    col_counts: Dict[str, int] = {}
    for df in tables.values():
        for col in df.columns:
            col_counts[col] = col_counts.get(col, 0) + 1

    candidates = [col for col, cnt in col_counts.items() if cnt == len(tables)]
    if not candidates:
        # Fallback: most frequent column whose values are unique per row
        candidates = sorted(col_counts.keys(), key=lambda c: col_counts[c], reverse=True)

    for col in candidates:
        is_unique_everywhere = all(
            df[col].nunique(dropna=False) == len(df)
            for df in tables.values()
            if col in df.columns
        )
        if is_unique_everywhere:
            return col

    for col in candidates:
        if "id" in col.lower():
            return col
    raise RuntimeError("Unable to automatically detect a unique subject ID column.")


def _is_binary_series(s: pd.Series) -> bool:
    vals = set(s.dropna().unique().tolist())
    return len(vals) == 2 and vals.issubset({0, 1, 0.0, 1.0, False, True})


def _detect_solutions_and_submission(
    tables: Dict[Path, pd.DataFrame],
    id_col: str,
) -> Tuple[Path, Path, str, str]:
    """Automatically locate the training solutions table and sample submission table."""
    solutions_path: Optional[Path] = None
    submission_path: Optional[Path] = None
    adhd_col: Optional[str] = None
    sex_col: Optional[str] = None

    # Candidate narrow tables (<= 5 columns)
    narrow = [(p, df) for p, df in tables.items() if id_col in df.columns and df.shape[1] <= 5]

    for p, df in narrow:
        other_cols = [c for c in df.columns if c != id_col]
        if len(other_cols) == 2:
            c1, c2 = other_cols
            name_lower = p.name.lower()
            is_sub_name = "sub" in name_lower or "sample" in name_lower
            if is_sub_name:
                submission_path = p
                continue
            if _is_binary_series(df[c1]) and _is_binary_series(df[c2]):
                solutions_path = p

    if solutions_path is None:
        # Search any narrow table with two binary non-constant columns
        for p, df in narrow:
            if p == submission_path:
                continue
            other_cols = [c for c in df.columns if c != id_col]
            binary_cols = [c for c in other_cols if _is_binary_series(df[c])]
            if len(binary_cols) >= 2:
                solutions_path = p
                break

    if solutions_path is None:
        raise RuntimeError("Could not automatically detect the training solutions/target file.")

    sol_df = tables[solutions_path]
    target_candidates = [c for c in sol_df.columns if c != id_col]
    for c in target_candidates:
        cl = c.lower()
        if "adhd" in cl or "outcome" in cl or "diag" in cl:
            adhd_col = c
        elif "sex" in cl or "female" in cl or "gender" in cl:
            sex_col = c

    if adhd_col is None or sex_col is None:
        if len(target_candidates) >= 2:
            adhd_col = adhd_col or target_candidates[0]
            sex_col = sex_col or [c for c in target_candidates if c != adhd_col][0]
        else:
            raise RuntimeError("Could not identify ADHD and Sex target columns.")

    if submission_path is None:
        # Look for table with matching target column names whose IDs are disjoint from solutions
        sol_ids = set(sol_df[id_col])
        for p, df in tables.items():
            if p == solutions_path or id_col not in df.columns:
                continue
            if set(df.columns) >= {id_col, adhd_col, sex_col} and set(df[id_col]).isdisjoint(sol_ids):
                submission_path = p
                break

    if submission_path is None:
        raise RuntimeError("Could not automatically detect the sample submission file.")

    return solutions_path, submission_path, adhd_col, sex_col


def load_and_inspect_dataset(
    data_dir: Path,
    eda_output_path: Optional[Path] = None,
) -> DatasetBundle:
    """Discover dataset files, align tables, audit leakage, and produce EDA summary."""
    files = _find_data_files(data_dir)
    tables: Dict[Path, pd.DataFrame] = {p: _read_table(p) for p in files}

    id_col = _detect_id_col(tables)
    sol_path, sub_path, adhd_col, sex_col = _detect_solutions_and_submission(tables, id_col)

    sol_df = tables[sol_path].copy()
    sub_df = tables[sub_path].copy()
    train_ids = set(sol_df[id_col])
    test_ids = set(sub_df[id_col])

    if not train_ids.isdisjoint(test_ids):
        overlap = len(train_ids.intersection(test_ids))
        raise RuntimeError(f"Data leakage alert: {overlap} overlapping IDs between train and test!")

    train_feature_tables: List[Tuple[Path, pd.DataFrame]] = []
    test_feature_tables: List[Tuple[Path, pd.DataFrame]] = []

    for p, df in tables.items():
        if p in {sol_path, sub_path}:
            continue
        if id_col not in df.columns:
            # Skip auxiliary files such as Data Dictionary workbooks
            continue
        df_ids = set(df[id_col])
        if df_ids == train_ids or (len(df_ids & train_ids) > 0 and len(df_ids & test_ids) == 0):
            train_feature_tables.append((p, df))
        elif df_ids == test_ids or (len(df_ids & test_ids) > 0 and len(df_ids & train_ids) == 0):
            test_feature_tables.append((p, df))

    if not train_feature_tables or not test_feature_tables:
        raise RuntimeError("Failed to match feature tables to training and test IDs.")

    # Merge training tables safely on id_col
    train_merged = sol_df[[id_col, adhd_col, sex_col]].copy()
    test_merged = sub_df[[id_col]].copy()

    connectome_cols: List[str] = []
    table_summaries = []

    # Sort tables deterministically by shape/name so column ordering is stable
    train_feature_tables.sort(key=lambda item: item[0].name)
    test_feature_tables.sort(key=lambda item: item[0].name)

    for p, df in train_feature_tables:
        cols = [c for c in df.columns if c != id_col]
        table_summaries.append({
            "file": p.name,
            "rows": int(len(df)),
            "columns": int(len(cols)),
            "missing_cells": int(df[cols].isna().sum().sum()),
        })
        if len(cols) > 500:
            connectome_cols.extend(cols)
        train_merged = train_merged.merge(df, on=id_col, how="inner", validate="one_to_one")

    for p, df in test_feature_tables:
        test_merged = test_merged.merge(df, on=id_col, how="inner", validate="one_to_one")

    # Separate targets and feature columns
    y_adhd = train_merged[adhd_col].astype(int)
    y_sex = train_merged[sex_col].astype(int)

    raw_feature_cols = [c for c in train_merged.columns if c not in {id_col, adhd_col, sex_col}]
    # Ensure exact intersection of train and test feature columns
    test_feature_set = set(test_merged.columns) - {id_col}
    missing_in_test = [c for c in raw_feature_cols if c not in test_feature_set]
    extra_in_test = [c for c in test_feature_set if c not in set(raw_feature_cols)]

    shared_feature_cols = [c for c in raw_feature_cols if c in test_feature_set]

    # Explicit leakage audit on column names
    suspicious_tokens = ("adhd", "sex", "outcome", "target", "label", "diagnosis")
    suspicious_cols = [
        c for c in shared_feature_cols
        if any(tok in c.lower() for tok in suspicious_tokens)
    ]
    # Remove any direct target-leaking columns if detected
    feature_cols = [c for c in shared_feature_cols if c not in suspicious_cols]

    connectome_set = set(connectome_cols)
    connectome_final = [c for c in feature_cols if c in connectome_set]
    non_connectome = [c for c in feature_cols if c not in connectome_set]

    cat_cols: List[str] = []
    quant_cols: List[str] = []
    for c in non_connectome:
        dtype = train_merged[c].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype) or isinstance(dtype, pd.CategoricalDtype):
            cat_cols.append(c)
        elif pd.api.types.is_numeric_dtype(dtype):
            # Treat low-cardinality encoded categorical codes if explicitly coded or keep as numeric
            quant_cols.append(c)
        else:
            cat_cols.append(c)

    # EDA statistics computed strictly on TRAINING data (no test leakage)
    X_train_only = train_merged[feature_cols]
    missing_per_col = X_train_only.isna().sum()
    cols_with_missing = missing_per_col[missing_per_col > 0].sort_values(ascending=False)

    nunique_series = X_train_only.nunique(dropna=True)
    constant_cols = nunique_series[nunique_series <= 1].index.tolist()

    # Near-constant: single value >= 99.5% of non-null rows
    near_constant_cols: List[str] = []
    for c in non_connectome:
        vc = X_train_only[c].value_counts(normalize=True, dropna=True)
        if len(vc) > 0 and vc.iloc[0] >= 0.995:
            near_constant_cols.append(c)

    dup_rows = int(X_train_only.duplicated().sum())
    # Check duplicate columns on non-connectome metadata (plus hash check on all)
    col_hashes = pd.util.hash_array(X_train_only.fillna(-999999).values.T) if len(feature_cols) > 0 else []
    dup_cols = int(len(col_hashes) - len(set(col_hashes))) if len(col_hashes) > 0 else 0

    strata = y_adhd.astype(str) + "_" + y_sex.astype(str)
    strata_counts = strata.value_counts().sort_index().to_dict()
    n_train = len(train_merged)

    eda_report = {
        "files_discovered": [p.name for p in files],
        "solutions_file": sol_path.name,
        "submission_file": sub_path.name,
        "id_col": id_col,
        "adhd_col": adhd_col,
        "sex_col": sex_col,
        "n_train_children": int(n_train),
        "n_test_children": int(len(test_merged)),
        "n_total_features": int(len(feature_cols)),
        "n_connectome_features": int(len(connectome_final)),
        "n_quantitative_features": int(len(quant_cols)),
        "n_categorical_features": int(len(cat_cols)),
        "adhd_counts": {str(k): int(v) for k, v in y_adhd.value_counts().sort_index().items()},
        "adhd_pct": {str(k): round(float(v) / n_train * 100.0, 2) for k, v in y_adhd.value_counts().sort_index().items()},
        "sex_counts": {str(k): int(v) for k, v in y_sex.value_counts().sort_index().items()},
        "sex_pct": {str(k): round(float(v) / n_train * 100.0, 2) for k, v in y_sex.value_counts().sort_index().items()},
        "joint_strata_counts": {str(k): int(v) for k, v in strata_counts.items()},
        "joint_strata_pct": {str(k): round(float(v) / n_train * 100.0, 2) for k, v in strata_counts.items()},
        "female_adhd_2x_weight_count": int(((y_adhd == 1) & (y_sex == 1)).sum()),
        "total_missing_cells_train": int(missing_per_col.sum()),
        "n_cols_with_missing_train": int(len(cols_with_missing)),
        "top_missing_cols_train": {str(k): int(v) for k, v in cols_with_missing.head(15).items()},
        "n_constant_features_train": int(len(constant_cols)),
        "n_near_constant_non_connectome_train": int(len(near_constant_cols)),
        "n_duplicate_rows_train": dup_rows,
        "n_duplicate_cols_train": dup_cols,
        "leakage_audit": {
            "train_test_id_overlap": 0,
            "missing_in_test_dropped": missing_in_test,
            "extra_in_test_ignored": extra_in_test,
            "suspicious_columns_removed": suspicious_cols,
        },
        "train_tables": table_summaries,
    }

    if eda_output_path is not None:
        eda_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(eda_output_path, "w", encoding="utf-8") as f:
            json.dump(eda_report, f, indent=2)

    return DatasetBundle(
        id_col=id_col,
        adhd_col=adhd_col,
        sex_col=sex_col,
        train_df=train_merged[[id_col] + feature_cols].copy(),
        test_df=test_merged[[id_col] + feature_cols].copy(),
        y_adhd=y_adhd.reset_index(drop=True),
        y_sex=y_sex.reset_index(drop=True),
        submission_template=sub_df.copy(),
        submission_cols=list(sub_df.columns),
        connectome_cols=connectome_final,
        quant_cols=quant_cols,
        cat_cols=cat_cols,
        eda_report=eda_report,
    )
