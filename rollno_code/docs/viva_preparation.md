# Viva Preparation Guide (24 Core Questions & Concise Answers)

1. **Why did you choose this model?**  
   Because resting-state fMRI connectivity is high-dimensional ($p \gg n$) and noisy, regularized linear/kernel models and constrained tree ensembles evaluated across identical 5-fold CV folds control overfitting while remaining interpretable; the final choice is determined strictly by highest CV `project_score` in Table 1 (`TO BE COMPUTED` after execution).

2. **Why is F1 used instead of accuracy?**  
   With imbalanced classes and clinical outcomes, high accuracy can be achieved by predicting the majority class while missing positive ADHD or female-ADHD cases; F1 balances precision and recall for the positive class.

3. **Why are female ADHD cases weighted 2×?**  
   ADHD is historically underdiagnosed in females due to different symptom presentations; doubling the sample weight when `ADHD == 1` and `Sex == 1` prioritizes accurate detection of female ADHD cases in both sub-metrics.

4. **What is data leakage?**  
   Data leakage occurs when information from validation, holdout, or test data influences training, preprocessing, feature selection, or threshold choices, producing artificially inflated scores that fail to generalize.

5. **How did you prevent leakage?**  
   We isolated a 20% stratified holdout before any exploration or modeling, put all imputation, variance filtering, scaling, PCA, and `SelectKBest` inside `sklearn.pipeline.Pipeline` fitted per CV training fold, ran threshold and ensemble selection via nested CV on the 80% set only, and audited column names and train–test ID overlap.

6. **Why did you reserve 20% as a holdout?**  
   To preserve a completely untouched benchmark that estimates true out-of-sample generalization once all model, feature, threshold, and ensemble choices are frozen.

7. **Why is the holdout not used during model selection?**  
   Repeatedly selecting models or tuning thresholds on the holdout turns it into an implicit training set and causes selection bias; evaluating it exactly once keeps Table 2 unbiased.

8. **Why did you use cross-validation?**  
   On modest neuroimaging cohorts, a single train/validation split has high variance; 5-fold CV averages performance across five disjoint validation partitions and provides a standard deviation (`mean ± std`) for stability comparison.

9. **Why did you choose this number of folds (5 folds)?**  
   5 folds balance bias, variance, and compute cost: each training fold retains 80% of the development set (64% of total data) while keeping validation folds large enough to contain sufficient `Female + ADHD` positive cases for stable weighted F1 calculation.

10. **Why did you use scaling?**  
    Linear models, SVMs, and PCA are scale-sensitive—without `StandardScaler` inside CV, high-variance behavioral questionnaires or connectome edges dominate regularization penalties and principal component directions.

11. **Why did you use PCA / feature selection?**  
    Because connectome matrices contain ~19,900+ pairwise correlations for far fewer subjects, comparing raw regularized features against in-fold `PCA` and supervised `SelectKBest` tests whether compressing noise improves CV generalization.

12. **Why did you choose the final model?**  
    It achieved the highest 5-fold cross-validated `project_score` on the 80% development set among all baselines, individual candidates, target-specific pairings, and ensembles (exact model name and score `TO BE COMPUTED` from Table 1).

13. **Why did you (or did you not) use an ensemble?**  
    We tested weighted probability blending of complementary linear/kernel and tree models strictly inside nested CV; per project rules, it is retained only if it improves CV `project_score` over the best single/target-specific model, otherwise the simpler model is preferred.

14. **How were thresholds selected?**  
    Grid values `[0.30, 0.35, ..., 0.70]` were evaluated via nested CV on the 80% out-of-fold probabilities; tuned thresholds replace `0.50` only if nested CV `project_score` improves.

15. **How did you handle class imbalance?**  
    Inside CV folds only, using `class_weight="balanced"` / `"balanced_subsample"`, 2× female-ADHD `sample_weight` alignment during training, and nested CV threshold tuning—without any pre-split oversampling.

16. **Why can accuracy be misleading here?**  
    If one class dominates or the minority female-ADHD subgroup is misclassified, overall accuracy stays deceptively high while the weighted F1 score drops sharply.

17. **What does the weighted F1 mean?**  
    It computes precision and recall using sample weights where `w = 2` for `ADHD=1 & Sex=1` and `w = 1` otherwise, so errors on female ADHD children count twice as much in both ADHD F1 and Sex F1.

18. **What does the confusion matrix tell you?**  
    It breaks down exact true positives, false positives, true negatives, and false negatives on the 20% holdout, showing whether errors come from missed diagnoses (FN) or false alarms (FP).

19. **What are the major limitations?**  
    fMRI scan noise and site effects, modest female-ADHD subgroup size, questionnaire reporting biases, inability of flat tabular ML to model brain-graph topology directly, and lack of external clinical validation.

20. **How did you prove reproducibility?**  
    By fixing `SEED = 42`, forcing single-threaded BLAS (`OMP_NUM_THREADS=1`, `n_jobs=1`), and executing `run_all.ipynb` three separate times from fresh sessions, verifying identical held-out scores to 3 decimal places in `outputs/run_log.txt`.

21. **What would you improve with more data?**  
    Add multi-site ComBat harmonization inside CV, engineer graph-theoretic network features (modularity, centrality), and train separate well-powered subgroup-calibrated models across age brackets.

22. **Why are neural networks not used?**  
    The project brief strictly mandates traditional ML only; furthermore, deep learning on tabular/flattened connectomes with modest $n$ and high $p$ often overfits compared to regularized traditional methods.

23. **How do you know the test set was not leaked?**  
    `src/data_discovery.py` asserts zero ID overlap between train and test, EDA computes statistics only on training rows, test features are never used in preprocessing fit or model selection, and test labels do not exist in the dataset.

24. **Explain your entire pipeline from raw data to prediction.**  
    Auto-discover and audit raw Kaggle tables -> reserve 20% stratified holdout (`holdout_ids.csv`) -> build shared 5-fold stratified CV on 80% dev -> fit in-fold imputation/scaling/reduction + traditional ML candidates -> test target-specific pairing, nested CV ensemble, and nested CV thresholds -> select final frozen pipeline on CV alone -> train once on 80% and evaluate once on 20% holdout -> generate Table 1, Table 2, figures, `submission.csv`, and `run_log.txt`.
