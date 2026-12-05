"""End-to-end deterministic traditional ML pipeline runner."""
from src.config import (
    DATA_DIR,
    FIGURES_DIR,
    OUTPUT_DIR,
    SEED,
    ensure_output_dirs,
    set_deterministic_environment,
)

# Enforce deterministic threading before numerical imports
set_deterministic_environment(SEED)

import numpy as np
from sklearn.base import clone

from src.data_discovery import load_and_inspect_dataset
from src.ensemble import evaluate_cv_ensemble
from src.evaluation import (
    append_run_log,
    build_and_save_table1,
    build_and_save_table2,
    plot_figure1_model_comparison,
    plot_figure2_confusion_matrices,
    plot_figure3_additional_analysis,
    save_submission,
    save_summary_json,
)
from src.metrics import compute_sample_weights, evaluate_predictions
from src.models import (
    build_target_pipeline,
    get_candidate_specs,
    run_cv_for_spec,
    summarize_fold_metrics,
    _predict_pos_proba,
)
from src.splits import create_stratified_splits
from src.thresholds import optimize_thresholds_nested_cv


def main() -> None:
    set_deterministic_environment(SEED)
    ensure_output_dirs()

    # Phase 1 & 2: Inspect dataset and perform training-only EDA & leakage audit
    bundle = load_and_inspect_dataset(
        data_dir=DATA_DIR,
        eda_output_path=OUTPUT_DIR / "eda_report.json",
    )

    feature_cols = bundle.connectome_cols + bundle.quant_cols + bundle.cat_cols
    X_all = bundle.train_df[feature_cols].copy()
    y_adhd_all = bundle.y_adhd.values
    y_sex_all = bundle.y_sex.values

    # Phase 3: Reserve untouched 20% stratified holdout BEFORE any modeling/preprocessing
    splits = create_stratified_splits(
        ids=bundle.train_df[bundle.id_col],
        y_adhd=bundle.y_adhd,
        y_sex=bundle.y_sex,
        id_col=bundle.id_col,
        holdout_ids_path=OUTPUT_DIR / "holdout_ids.csv",
    )

    X_dev = X_all.iloc[splits.dev_indices].reset_index(drop=True)
    y_adhd_dev = y_adhd_all[splits.dev_indices]
    y_sex_dev = y_sex_all[splits.dev_indices]

    X_holdout = X_all.iloc[splits.holdout_indices].reset_index(drop=True)
    y_adhd_holdout = y_adhd_all[splits.holdout_indices]
    y_sex_holdout = y_sex_all[splits.holdout_indices]

    # Phase 4-8: Evaluate baselines & candidate traditional ML models on identical CV folds
    specs = get_candidate_specs(n_connectome=len(bundle.connectome_cols), seed=SEED)
    cv_results = [
        run_cv_for_spec(
            spec=spec,
            X_dev=X_dev,
            y_adhd_dev=y_adhd_dev,
            y_sex_dev=y_sex_dev,
            cv_folds=splits.cv_folds,
            connectome_cols=bundle.connectome_cols,
            quant_cols=bundle.quant_cols,
            cat_cols=bundle.cat_cols,
            seed=SEED,
        )
        for spec in specs
    ]

    # Phase 7 (Two-target strategy): Check if pairing the best ADHD model + best Sex model improves CV
    non_baselines = [r for r in cv_results if not r.spec.is_baseline]
    best_adhd_res = max(non_baselines, key=lambda r: r.summary["adhd_f1_weighted_mean"])
    best_sex_res = max(non_baselines, key=lambda r: r.summary["sex_f1_weighted_mean"])

    best_single_family = max(non_baselines, key=lambda r: r.summary["project_score_mean"])

    separate_fold_metrics = []
    for _, va_idx in splits.cv_folds:
        separate_fold_metrics.append(
            evaluate_predictions(
                y_adhd_dev[va_idx],
                y_sex_dev[va_idx],
                (best_adhd_res.oof_prob_adhd[va_idx] >= 0.5).astype(int),
                (best_sex_res.oof_prob_sex[va_idx] >= 0.5).astype(int),
            )
        )
    separate_summary = summarize_fold_metrics(separate_fold_metrics)

    use_separate_pair = (
        best_adhd_res.name != best_sex_res.name
        and separate_summary["project_score_mean"] > best_single_family.summary["project_score_mean"] + 1e-4
    )

    if use_separate_pair:
        best_non_ens_name = f"Target-Specific Pair ({best_adhd_res.name} / {best_sex_res.name})"
        best_non_ens_oof_a = best_adhd_res.oof_prob_adhd
        best_non_ens_oof_s = best_sex_res.oof_prob_sex
        best_non_ens_score = separate_summary["project_score_mean"]
    else:
        best_non_ens_name = best_single_family.name
        best_non_ens_oof_a = best_single_family.oof_prob_adhd
        best_non_ens_oof_s = best_single_family.oof_prob_sex
        best_non_ens_score = best_single_family.summary["project_score_mean"]

    # Phase 9: Evaluate probability ensemble strictly via nested CV
    ensemble_res = evaluate_cv_ensemble(
        results=cv_results,
        y_adhd_dev=y_adhd_dev,
        y_sex_dev=y_sex_dev,
        cv_folds=splits.cv_folds,
        best_single_cv_score=best_non_ens_score,
    )

    # Phase 10: Select final model based ONLY on CV performance
    use_ensemble = ensemble_res.improves_over_best_single
    final_model_name = ensemble_res.name if use_ensemble else best_non_ens_name
    final_oof_a = ensemble_res.oof_prob_adhd if use_ensemble else best_non_ens_oof_a
    final_oof_s = ensemble_res.oof_prob_sex if use_ensemble else best_non_ens_oof_s

    # Phase 7/10: Nested CV threshold optimization
    thresh_res = optimize_thresholds_nested_cv(
        y_adhd_dev=y_adhd_dev,
        y_sex_dev=y_sex_dev,
        oof_prob_adhd=final_oof_a,
        oof_prob_sex=final_oof_s,
        cv_folds=splits.cv_folds,
    )
    t_adhd = thresh_res.chosen_threshold_adhd
    t_sex = thresh_res.chosen_threshold_sex

    # Prepare Table 1 rows (every trained model + separate pair if used + ensemble if evaluated)
    table1_rows = [
        {
            "name": r.name,
            "summary": r.summary,
            "fold_metrics": r.fold_metrics,
            "is_final": (not use_ensemble and not use_separate_pair and r.name == final_model_name),
        }
        for r in cv_results
    ]
    if use_separate_pair:
        table1_rows.append({
            "name": best_non_ens_name,
            "summary": separate_summary,
            "fold_metrics": separate_fold_metrics,
            "is_final": (not use_ensemble),
        })
    if use_ensemble:
        table1_rows.append({
            "name": ensemble_res.name,
            "summary": ensemble_res.summary,
            "fold_metrics": ensemble_res.fold_metrics,
            "is_final": True,
        })

    table1_df = build_and_save_table1(
        rows=table1_rows,
        output_csv=OUTPUT_DIR / "table1.csv",
        numeric_csv=OUTPUT_DIR / "table1_numeric.csv",
    )

    # Phase 11 & 12: Freeze decisions, fit once on 80% dev, evaluate ONCE on 20% holdout
    def _fit_and_predict(spec, target_y, X_fit, X_pred, y_a_fit, y_s_fit):
        pipe = clone(
            build_target_pipeline(
                spec=spec,
                connectome_cols=bundle.connectome_cols,
                quant_cols=bundle.quant_cols,
                cat_cols=bundle.cat_cols,
                seed=SEED,
            )
        )
        if spec.use_metric_sample_weight:
            sw = compute_sample_weights(y_a_fit, y_s_fit)
            pipe.fit(X_fit, target_y, model__sample_weight=sw)
        else:
            pipe.fit(X_fit, target_y)
        return _predict_pos_proba(pipe, X_pred)

    spec_map = {r.name: r.spec for r in cv_results}
    X_test = bundle.test_df[feature_cols].copy()

    if use_ensemble:
        a_spec1 = spec_map[ensemble_res.adhd_models[0]]
        a_spec2 = spec_map[ensemble_res.adhd_models[1]]
        s_spec1 = spec_map[ensemble_res.sex_models[0]]
        s_spec2 = spec_map[ensemble_res.sex_models[1]]

        wa = ensemble_res.weight_adhd_first
        ws = ensemble_res.weight_sex_first

        prob_a_hold = wa * _fit_and_predict(a_spec1, y_adhd_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev) + (1.0 - wa) * _fit_and_predict(a_spec2, y_adhd_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)
        prob_s_hold = ws * _fit_and_predict(s_spec1, y_sex_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev) + (1.0 - ws) * _fit_and_predict(s_spec2, y_sex_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)

        prob_a_test = wa * _fit_and_predict(a_spec1, y_adhd_dev, X_dev, X_test, y_adhd_dev, y_sex_dev) + (1.0 - wa) * _fit_and_predict(a_spec2, y_adhd_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)
        prob_s_test = ws * _fit_and_predict(s_spec1, y_sex_dev, X_dev, X_test, y_adhd_dev, y_sex_dev) + (1.0 - ws) * _fit_and_predict(s_spec2, y_sex_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)
    elif use_separate_pair:
        prob_a_hold = _fit_and_predict(best_adhd_res.spec, y_adhd_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)
        prob_s_hold = _fit_and_predict(best_sex_res.spec, y_sex_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)

        prob_a_test = _fit_and_predict(best_adhd_res.spec, y_adhd_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)
        prob_s_test = _fit_and_predict(best_sex_res.spec, y_sex_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)
    else:
        prob_a_hold = _fit_and_predict(best_single_family.spec, y_adhd_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)
        prob_s_hold = _fit_and_predict(best_single_family.spec, y_sex_dev, X_dev, X_holdout, y_adhd_dev, y_sex_dev)

        prob_a_test = _fit_and_predict(best_single_family.spec, y_adhd_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)
        prob_s_test = _fit_and_predict(best_single_family.spec, y_sex_dev, X_dev, X_test, y_adhd_dev, y_sex_dev)

    pred_a_hold = (prob_a_hold >= t_adhd).astype(int)
    pred_s_hold = (prob_s_hold >= t_sex).astype(int)
    holdout_metrics = evaluate_predictions(y_adhd_holdout, y_sex_holdout, pred_a_hold, pred_s_hold)

    # Phase 13: Table 2 and Figures
    table2_df = build_and_save_table2(
        final_model_name=final_model_name,
        holdout_metrics=holdout_metrics,
        output_csv=OUTPUT_DIR / "table2.csv",
    )
    plot_figure1_model_comparison(
        rows=table1_rows,
        final_model_name=final_model_name,
        output_path=FIGURES_DIR / "model_comparison.png",
    )
    cms = plot_figure2_confusion_matrices(
        y_adhd_holdout=y_adhd_holdout,
        y_sex_holdout=y_sex_holdout,
        p_adhd_holdout=pred_a_hold,
        p_sex_holdout=pred_s_hold,
        adhd_path=FIGURES_DIR / "confusion_adhd.png",
        sex_path=FIGURES_DIR / "confusion_sex.png",
    )
    plot_figure3_additional_analysis(
        rows=table1_rows,
        final_model_name=final_model_name,
        threshold_heatmap=thresh_res.grid_heatmap,
        output_path=FIGURES_DIR / "additional_analysis.png",
    )

    # Phase 14: Competition Submission
    pred_a_test = (prob_a_test >= t_adhd).astype(int)
    pred_s_test = (prob_s_test >= t_sex).astype(int)
    save_submission(
        submission_template=bundle.submission_template,
        id_col=bundle.id_col,
        adhd_col=bundle.adhd_col,
        sex_col=bundle.sex_col,
        test_ids=bundle.test_df[bundle.id_col],
        pred_adhd=pred_a_test,
        pred_sex=pred_s_test,
        output_csv=OUTPUT_DIR / "submission.csv",
    )

    # Phase 15: Reproducibility logging
    run_num = append_run_log(
        log_path=OUTPUT_DIR / "run_log.txt",
        holdout_project_score=holdout_metrics["project_score"],
        seed=SEED,
    )

    save_summary_json(
        payload={
            "seed": SEED,
            "run_number": run_num,
            "eda": bundle.eda_report,
            "final_model_name": final_model_name,
            "use_separate_pair": use_separate_pair,
            "use_ensemble": use_ensemble,
            "ensemble_details": {
                "adhd_models": list(ensemble_res.adhd_models),
                "sex_models": list(ensemble_res.sex_models),
                "weight_adhd_first": ensemble_res.weight_adhd_first,
                "weight_sex_first": ensemble_res.weight_sex_first,
                "cv_summary": ensemble_res.summary,
            },
            "thresholds": {
                "default_cv_score_mean": thresh_res.default_cv_score_mean,
                "tuned_cv_score_mean": thresh_res.tuned_cv_score_mean,
                "use_tuned": thresh_res.use_tuned,
                "adhd_threshold": t_adhd,
                "sex_threshold": t_sex,
            },
            "table1": table1_df.to_dict(orient="records"),
            "table2": table2_df.to_dict(orient="records"),
            "confusion_matrices": cms,
        },
        output_path=OUTPUT_DIR / "summary_results.json",
    )

    print("Pipeline complete.")
    print(f"Final Model: {final_model_name}")
    print(f"Thresholds: ADHD={t_adhd:.2f}, Sex={t_sex:.2f}")
    print(f"Holdout Project Score: {holdout_metrics['project_score']:.3f} (Run {run_num})")


if __name__ == "__main__":
    main()
