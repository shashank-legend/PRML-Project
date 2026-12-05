# Predicting ADHD Diagnosis and Sex from Brain Connectivity Data

**Dataset:** WiDS Datathon 2025 (`https://www.kaggle.com/competitions/widsdatathon2025`)  
**Author / Roll No:** [Your Name] · [Roll Number]  

---

## 1. Summary

This project develops a strictly traditional, leakage-free machine learning pipeline to jointly predict childhood ADHD diagnosis (`1 = ADHD`, `0 = No ADHD`) and biological sex (`1 = Female`, `0 = Male`) from resting-state functional brain connectivity matrices and permitted demographic and behavioral metadata. To guarantee unbiased evaluation, 20% of labelled training children are isolated in a jointly stratified holdout set before any exploration, preprocessing, or hyperparameter selection, with held-out identifiers logged to `outputs/holdout_ids.csv`. The remaining 80% undergoes 5-fold stratified cross-validation across identical folds using a unified `project_score` metric—the mean of weighted ADHD F1 and weighted Sex F1 assigning 2× weight to female ADHD-positive children. Candidate linear, kernel, and tree-ensemble models, PCA/SelectKBest dimensionality reduction, imbalance weighting, nested threshold tuning, and probability ensembles are compared strictly on cross-validation. Final holdout performance is `TO BE COMPUTED` upon executing `run_all.ipynb` with the competition dataset.

---

## 2. Data

The pipeline automatically discovers and validates the downloaded Kaggle WiDS Datathon 2025 files inside `rollno_code/data/` via `src/data_discovery.py` without hardcoding filenames or column names. Expected modalities include high-dimensional vectorized functional connectivity features alongside quantitative behavioral/parenting questionnaires and categorical demographic/site attributes, linked by a unique subject identifier (`participant_id` or auto-detected ID column) to binary target labels (`ADHD_Outcome` and `Sex_F`).

### Dataset Audit Summary (Training Data Only)

| Property | Value |
|---|---|
| Training children count | `TO BE COMPUTED` |
| Competition test children count | `TO BE COMPUTED` |
| Total shared features | `TO BE COMPUTED` |
| Brain connectivity features | `TO BE COMPUTED` |
| Quantitative metadata features | `TO BE COMPUTED` |
| Categorical metadata features | `TO BE COMPUTED` |
| ADHD class counts / percentages | `TO BE COMPUTED` |
| Sex class counts / percentages | `TO BE COMPUTED` |
| Female + ADHD (2× weight) count | `TO BE COMPUTED` |
| Total missing cells (train) | `TO BE COMPUTED` |
| Constant / near-constant features | `TO BE COMPUTED` |
| Duplicate rows / duplicate columns | `TO BE COMPUTED` |
| Train–test ID overlap | `TO BE COMPUTED` (verified `0` required) |

*Leakage Audit:* `src/data_discovery.py` verifies disjoint training and test IDs, intersects train/test feature columns, removes any column matching target-like substrings (`adhd`, `sex`, `outcome`, `target`, `label`, `diagnosis`), and restricts all exploratory statistics to training rows only.

---

## 3. Validation Design

To prevent optimistic bias and data leakage, validation follows a strict two-stage partition with global `SEED = 42`:

1. **Protected 20% Holdout (`src/splits.py`):** Before any imputation, scaling, dimensionality reduction, or model fitting, 20% of labelled training children are split off using `train_test_split(..., stratify=strata, random_state=42)` where `strata = y_adhd.astype(str) + "_" + y_sex.astype(str)`. Their IDs are immediately written to `outputs/holdout_ids.csv`. This holdout set is never inspected or used for model selection, feature selection, threshold tuning, or ensemble weighting.
2. **Shared 5-Fold Cross-Validation:** The remaining 80% development set is divided using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the joint 4-class `strata`. Every baseline, candidate model, feature pipeline, threshold search, and ensemble uses the exact same 5 folds for fair paired comparison.
3. **Evaluation Metric (`src/metrics.py`):** Implemented once in `project_score(y_adhd, y_sex, p_adhd, p_sex)`:
   - Sample weight $w_i = 1 + \mathbb{I}(y_{\text{adhd},i} = 1 \land y_{\text{sex},i} = 1)$, giving 2× emphasis to female ADHD-positive children.
   - Primary score $= \frac{1}{2}\big(\text{F1}_w(\text{ADHD}) + \text{F1}_w(\text{Sex})\big)$.
   - Plain ADHD accuracy and Sex accuracy are reported for context only.

---

## 4. Methods

### 4.1 Preprocessing & Feature Reduction (`src/preprocessing.py`)
All preprocessing transformers are encapsulated inside `sklearn.pipeline.Pipeline` and `ColumnTransformer` so parameters are learned strictly from each CV training fold:
- **Numerical & Connectome Features:** `SimpleImputer(strategy="median")`, `VarianceThreshold` (constant removal), and `StandardScaler`.
- **Categorical Features:** `SimpleImputer(strategy="most_frequent")` and `OneHotEncoder(handle_unknown="ignore")`.
- **High-Dimensional Reduction Comparison:** We directly compare raw high-dimensional features against two in-fold dimensionality reduction branches on connectivity features: `PCA(n_components=128)` and supervised `SelectKBest(f_classif, k=250)` (with an optional training-fold `CorrelationFilter` for redundant metadata).

### 4.2 Traditional ML Candidate Models (`src/models.py`)
No neural networks, deep learning, or pretrained models are used. We evaluate:
- **Baselines:** Majority-class `DummyClassifier` and unweighted `LogisticRegression` (raw features).
- **Linear & Kernel Models:** L2-regularized `LogisticRegression` (`C=0.05` raw, `C=0.10` PCA/SelectKBest, `class_weight="balanced"`), calibrated `LinearSVC` (`CalibratedClassifierCV`), and RBF-kernel `SVC` on PCA-reduced features.
- **Tree Ensembles:** `RandomForestClassifier` (`balanced_subsample`), `ExtraTreesClassifier` (`balanced`), and `HistGradientBoostingClassifier` trained with explicit 2× female-ADHD `sample_weight`.

### 4.3 Two-Target Strategy, Imbalance, Thresholds & Ensemble
- **Two-Target Strategy:** ADHD and Sex are modeled as separate binary tasks; CV tests whether pairing distinct top models per target outperforms a single model family.
- **Class Imbalance:** Handled strictly inside CV via `class_weight="balanced"` / `balanced_subsample` and sample weighting aligned with the 2× metric weight—never by resampling outside CV.
- **Threshold Optimization (`src/thresholds.py`):** Grids `(t_adhd, t_sex) ∈ {0.30, 0.35, ..., 0.70}` are evaluated via nested out-of-fold CV on the 80% development set. Tuned thresholds are adopted only if they outperform `(0.50, 0.50)` in nested CV.
- **Ensemble (`src/ensemble.py`):** Weighted probability averaging between the top two complementary models per target is evaluated via nested CV and retained only if it improves CV `project_score` over the best single/target-specific model.

---

## 5. Results

### Table 1: 5-Fold Cross-Validation Comparison (80% Development Set)

*Generated automatically to `outputs/table1.csv`. All unexecuted values are marked `TO BE COMPUTED`.*

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score | ADHD accuracy | Sex accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline: Majority Class | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Baseline: Logistic Regression (Raw) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Logistic Regression (L2 Balanced, Raw) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Logistic Regression (L2 Balanced, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Logistic Regression (L2 Balanced, SelectK-250) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Linear SVM (Calibrated Balanced, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| RBF SVM (Balanced, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Random Forest (Balanced, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Extra Trees (Balanced, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| HistGradientBoosting (2x-Weighted, PCA-128) | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |
| Final Selected Model / Ensemble | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |

### Table 2: Protected 20% Holdout Evaluation (Evaluated Once)

*Generated automatically to `outputs/table2.csv`.*

| Model | ADHD F1 (weighted) | Sex F1 (weighted) | Project score | ADHD accuracy | Sex accuracy |
|---|---:|---:|---:|---:|---:|
| `TO BE COMPUTED` | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED | TO BE COMPUTED |

### Mandatory Figures
- **Figure 1 (`outputs/figures/model_comparison.png`):** Bar chart of CV Project Score (`mean ± std`) from Table 1 highlighting the final selected model (`TO BE COMPUTED`).
- **Figure 2 (`outputs/figures/confusion_adhd.png`, `outputs/figures/confusion_sex.png`):** Holdout confusion matrices with exact counts for ADHD and Sex (`TO BE COMPUTED`).
- **Figure 3 (`outputs/figures/additional_analysis.png`):** Per-fold CV stability across shared folds and 80% OOF threshold sensitivity heatmap (`TO BE COMPUTED`).

---

## 6. Discussion

Once executed on the Kaggle WiDS Datathon 2025 dataset, interpretation must be grounded strictly in Table 1, Table 2, and Figure 2–3:
- **Raw vs. Reduced Connectivity:** Functional connectome matrices contain roughly ~19,900+ pairwise correlations against a much smaller cohort size ($p \gg n$), creating severe variance in unregularized models. Comparing raw L2 logistic regression against PCA/SelectKBest quantifies whether linear shrinkage or explicit subspace compression yields stronger CV stability.
- **Imbalance & 2× Female-ADHD Weighting:** Because females with ADHD are historically underrepresented and carry 2× metric weight, accuracy alone can appear high while failing the weighted F1 objective. Comparing unweighted baselines against `class_weight="balanced"`, 2× sample weighting, and nested CV thresholds directly measures this trade-off.
- **Limitations:** Resting-state fMRI connectivity exhibits head-motion artifacts, scanner/site batch effects, and low signal-to-noise ratio. Subgroup sample sizes (especially female ADHD cases) limit generalization, demographic/questionnaire features may encode reporting bias, and traditional tabular models cannot exploit topological graph structure without handcrafted graph features. Clinical deployment is inappropriate without multi-site prospective validation and clinician oversight.

---

## 7. Improvements

With additional resources and strict compliance with traditional ML constraints, promising extensions include:
1. **Graph-Theoretic Connectivity Features:** Computing region-level node strength, clustering coefficient, modularity, and network-level (DMN, frontoparietal, salience) summary statistics rather than relying purely on flattened pairwise edges.
2. **Site Harmonization Inside CV:** Applying ComBat-style site-effect adjustment fitted strictly inside each training fold to reduce multi-site scanner confounding.
3. **Nested Elastic-Net Feature Selection:** Combining L1 sparsity with L2 grouping inside CV to identify interpretable brain-network biomarkers.
4. **Larger Multi-Site Cohorts:** Expanding female ADHD sample size to reduce variance in subgroup F1 estimation.

---

## 8. Reproducibility Statement

Determinism is enforced globally via `SEED = 42` in `src/config.py`, single-threaded BLAS/OpenMP environment variables (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), fixed `n_jobs=1` on tree ensembles, and identical `StratifiedKFold` indices across every experiment. Running `run_all.ipynb` from a fresh Python session three separate times logs each run to `outputs/run_log.txt`:

| Run | Date (UTC) | Held-out Project Score |
|---|---|---:|
| Run 1 | TO BE COMPUTED | TO BE COMPUTED |
| Run 2 | TO BE COMPUTED | TO BE COMPUTED |
| Run 3 | TO BE COMPUTED | TO BE COMPUTED |

---

## 9. References and Declaration

1. WiDS Datathon 2025 Competition: *Unraveling the Mysteries of the Female Brain: Sex Patterns in ADHD*, Kaggle (`https://www.kaggle.com/competitions/widsdatathon2025`).
2. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12, pp. 2825–2830.

**AI Assistance Declaration:** AI tools were used strictly for brainstorming experimental structure, assisting with modular Python boilerplate, and refining prose clarity. All modeling rules, leakage safeguards, validation logic, and final interpretations have been verified and can be independently defended in the project viva.
