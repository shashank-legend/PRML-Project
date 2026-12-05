"""Table generation, figure plotting, Kaggle submission export, and reproducibility logging."""
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import SEED
from src.metrics import get_confusion_matrices


def _fmt_mean_std(mean_val: float, std_val: float) -> str:
    return f"{mean_val:.3f} ± {std_val:.3f}"


def _fmt_mean(mean_val: float) -> str:
    return f"{mean_val:.3f}"


def build_and_save_table1(
    rows: List[Dict],
    output_csv: Path,
    numeric_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Create mandatory Table 1 in exact column format:
    Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score | ADHD accuracy | Sex accuracy
    """
    formatted_records = []
    numeric_records = []
    for r in rows:
        s = r["summary"]
        formatted_records.append({
            "Model": r["name"],
            "ADHD F1 (weighted)": _fmt_mean_std(s["adhd_f1_weighted_mean"], s["adhd_f1_weighted_std"]),
            "Sex F1 (weighted)": _fmt_mean_std(s["sex_f1_weighted_mean"], s["sex_f1_weighted_std"]),
            "Project score": _fmt_mean_std(s["project_score_mean"], s["project_score_std"]),
            "ADHD accuracy": _fmt_mean(s["adhd_accuracy_mean"]),
            "Sex accuracy": _fmt_mean(s["sex_accuracy_mean"]),
        })
        numeric_records.append({
            "Model": r["name"],
            "is_final": bool(r.get("is_final", False)),
            **s,
        })

    df_fmt = pd.DataFrame(formatted_records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df_fmt.to_csv(output_csv, index=False)

    if numeric_csv is not None:
        pd.DataFrame(numeric_records).to_csv(numeric_csv, index=False)

    return df_fmt


def build_and_save_table2(
    final_model_name: str,
    holdout_metrics: Dict[str, float],
    output_csv: Path,
) -> pd.DataFrame:
    """Save mandatory Table 2 (once-only protected 20% holdout evaluation)."""
    df = pd.DataFrame([{
        "Model": final_model_name,
        "ADHD F1 (weighted)": f"{holdout_metrics['adhd_f1_weighted']:.3f}",
        "Sex F1 (weighted)": f"{holdout_metrics['sex_f1_weighted']:.3f}",
        "Project score": f"{holdout_metrics['project_score']:.3f}",
        "ADHD accuracy": f"{holdout_metrics['adhd_accuracy']:.3f}",
        "Sex accuracy": f"{holdout_metrics['sex_accuracy']:.3f}",
    }])
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df


def plot_figure1_model_comparison(
    rows: List[Dict],
    final_model_name: str,
    output_path: Path,
) -> None:
    """Figure 1: Horizontal bar chart of CV Project Score with ± std error bars."""
    names = [r["name"] for r in rows]
    means = [r["summary"]["project_score_mean"] for r in rows]
    stds = [r["summary"]["project_score_std"] for r in rows]
    colors = ["#0284C7" if n == final_model_name else "#94A3B8" for n in names]

    fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.52 * len(names) + 1.5)))
    y_pos = np.arange(len(names))
    bars = ax.barh(
        y_pos,
        means,
        xerr=stds,
        align="center",
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        ecolor="#334155",
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("5-Fold Cross-Validated Project Score (Mean ± Std)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Figure 1. Cross-Validated Model Comparison (Primary Project Metric)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0.0, min(1.05, max(m + s for m, s in zip(means, stds)) + 0.12))

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            m + s + 0.01,
            bar.get_y() + bar.get_height() / 2.0,
            f"{m:.3f} ± {s:.3f}",
            va="center",
            fontsize=8.5,
            color="#0F172A",
        )

    fig.text(
        0.5,
        0.01,
        f"Highlighted bar indicates selected final model ({final_model_name}) chosen solely via 5-fold CV.",
        ha="center",
        fontsize=8.5,
        color="#475569",
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_figure2_confusion_matrices(
    y_adhd_holdout: np.ndarray,
    y_sex_holdout: np.ndarray,
    p_adhd_holdout: np.ndarray,
    p_sex_holdout: np.ndarray,
    adhd_path: Path,
    sex_path: Path,
) -> Dict[str, List[List[int]]]:
    """Figure 2: Two separate confusion matrices with exact counts on the protected 20% holdout."""
    cms = get_confusion_matrices(y_adhd_holdout, y_sex_holdout, p_adhd_holdout, p_sex_holdout)

    configs = [
        ("adhd", cms["adhd"], ["No ADHD (0)", "ADHD (1)"], "ADHD Diagnosis — Protected 20% Holdout", adhd_path, "Blues"),
        ("sex", cms["sex"], ["Male (0)", "Female (1)"], "Sex Prediction — Protected 20% Holdout", sex_path, "Teal"),
    ]
    cmap_map = {"Blues": "Blues", "Teal": "GnBu"}

    for _, cm, labels, title, path, cmap_key in configs:
        fig, ax = plt.subplots(figsize=(5.2, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap_map[cmap_key],
            cbar=False,
            xticklabels=labels,
            yticklabels=labels,
            linewidths=0.8,
            linecolor="#CBD5E1",
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Actual Label", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        plt.tight_layout()
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=220)
        plt.close(fig)

    return {
        "adhd": cms["adhd"].tolist(),
        "sex": cms["sex"].tolist(),
    }


def plot_figure3_additional_analysis(
    rows: List[Dict],
    final_model_name: str,
    threshold_heatmap: List[Dict[str, float]],
    output_path: Path,
) -> None:
    """
    Figure 3: Two-panel methodological analysis:
    Left: Per-fold Project Score across the 5 shared CV folds.
    Right: Out-of-fold CV threshold sensitivity heatmap (ADHD threshold vs Sex threshold).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left panel: Per-fold project scores for key models
    ax_left = axes[0]
    key_rows = [r for r in rows if r["name"] == final_model_name or "Baseline" in r["name"] or "Raw" in r["name"]]
    # Deduplicate and keep up to 4 informative curves
    seen = set()
    selected_rows = []
    for r in key_rows:
        if r["name"] not in seen:
            seen.add(r["name"])
            selected_rows.append(r)
    selected_rows = selected_rows[:4]

    folds = np.arange(1, len(selected_rows[0]["fold_metrics"]) + 1)
    for r in selected_rows:
        scores = [m["project_score"] for m in r["fold_metrics"]]
        lw = 2.6 if r["name"] == final_model_name else 1.5
        ls = "-" if r["name"] == final_model_name else "--"
        ax_left.plot(folds, scores, marker="o", linewidth=lw, linestyle=ls, label=r["name"])

    ax_left.set_xticks(folds)
    ax_left.set_xlabel("Cross-Validation Fold", fontsize=10, fontweight="bold")
    ax_left.set_ylabel("Weighted Project Score", fontsize=10, fontweight="bold")
    ax_left.set_title("A. Per-Fold CV Stability", fontsize=11, fontweight="bold")
    ax_left.grid(True, linestyle="--", alpha=0.35)
    ax_left.legend(fontsize=8, loc="lower right")

    # Right panel: OOF threshold heatmap
    ax_right = axes[1]
    hm_df = pd.DataFrame(threshold_heatmap)
    pivot = hm_df.pivot(index="t_adhd", columns="t_sex", values="oof_project_score")
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        annot_kws={"size": 7.5},
        ax=ax_right,
    )
    ax_right.set_xlabel("Sex Decision Threshold", fontsize=10, fontweight="bold")
    ax_right.set_ylabel("ADHD Decision Threshold", fontsize=10, fontweight="bold")
    ax_right.set_title("B. CV Threshold Sensitivity (80% OOF)", fontsize=11, fontweight="bold")

    fig.suptitle(
        "Figure 3. Fold-Level Stability and Threshold Optimization Analysis",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_submission(
    submission_template: pd.DataFrame,
    id_col: str,
    adhd_col: str,
    sex_col: str,
    test_ids: pd.Series,
    pred_adhd: np.ndarray,
    pred_sex: np.ndarray,
    output_csv: Path,
) -> pd.DataFrame:
    """Generate Kaggle submission matching the exact template columns and ID order."""
    pred_map = pd.DataFrame({
        id_col: test_ids.values,
        adhd_col: pred_adhd.astype(int),
        sex_col: pred_sex.astype(int),
    })
    sub = submission_template[[id_col]].merge(pred_map, on=id_col, how="left", validate="one_to_one")
    sub = sub[list(submission_template.columns)]
    if sub.isna().any().any():
        raise RuntimeError("Submission contains missing values after aligning test IDs!")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(output_csv, index=False)
    return sub


def append_run_log(
    log_path: Path,
    holdout_project_score: float,
    seed: int = SEED,
) -> int:
    """Append reproducibility run record (date, run number, held-out project score)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    existing_runs = 0
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("Run "):
                    existing_runs += 1

    run_num = existing_runs + 1
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if existing_runs == 0:
        header = "Run | Date (UTC) | Seed | Held-out Project Score\n" + "-" * 58 + "\n"
    else:
        header = ""

    entry = f"Run {run_num} | {timestamp} | {seed} | {holdout_project_score:.3f}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        if header:
            f.write(header)
        f.write(entry)
    return run_num


def save_summary_json(payload: Dict, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
