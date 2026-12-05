# Slide Deck Specification (16:9 · Min 18pt Font · Max 6 Bullets/Slide · No Code Screenshots)

---

## Slide 1 — Problem and Data

- **Problem:** Predict childhood ADHD diagnosis and biological sex simultaneously from resting-state fMRI brain connectivity and permitted behavioral metadata using traditional ML.
- **Dataset:** WiDS Datathon 2025 (`https://www.kaggle.com/competitions/widsdatathon2025`) — `TO BE COMPUTED` train children, `TO BE COMPUTED` test children, `TO BE COMPUTED` features.
- **Target 1 (ADHD):** `1` = ADHD diagnosis, `0` = No ADHD (`TO BE COMPUTED` positive rate).
- **Target 2 (Sex):** `1` = Female, `0` = Male (`TO BE COMPUTED` female rate).
- **Metric:** Mean of weighted ADHD F1 and weighted Sex F1 (2× sample weight for Female + ADHD positive).
- **Presenter:** [Your Name] · Roll No: [Roll Number]

---

## Slide 2 — Novelty

*Main message: Disciplined leak-free validation and metric-aligned modeling outperform naive baselines.*

- **Jointly Stratified Validation:** Reserves an untouched 20% holdout and shared 5-fold CV preserving all four `(ADHD, Sex)` strata, lifting CV Project Score from `TO BE COMPUTED` (Majority Baseline) to `TO BE COMPUTED` (Final Model).
- **In-Fold Subspace & Imbalance Alignment:** Compares raw high-dimensional connectivity against CV-only PCA/SelectKBest reduction and 2× female-ADHD metric weighting (`TO BE COMPUTED` vs `TO BE COMPUTED` unweighted baseline).
- **Nested CV Threshold & Target Pairing:** Optimizes decision thresholds and target-specific model selection strictly inside CV folds rather than assuming default `0.50` (`TO BE COMPUTED` CV score).

---

## Slide 3 — Methodology

```text
Raw Kaggle Files
       ↓
Data Cleaning & Leakage Audit
       ↓
Protected 20% Holdout (Stratified on ADHD_Sex)
       ↓
Training 80%
       ↓
5-Fold Stratified Cross Validation (Shared Folds)
       ↓
In-Fold Preprocessing (Impute, Scale, PCA / SelectKBest)
       ↓
Candidate Traditional ML Models (Linear, SVM, RF, ET, HistGB)
       ↓
Class Imbalance Handling (Balanced Weights & 2x Sample Weight)
       ↓
Nested CV Threshold Selection (0.30 – 0.70)
       ↓
Model / Ensemble Selection (CV-Only)
       ↓
Final Training on 80% Dev Set
       ↓
Once-Only Holdout Evaluation & Kaggle Submission
```

- **Key Settings:** Global `SEED = 42`; 5-fold `StratifiedKFold`; traditional `scikit-learn` models only; ensemble adopted only if CV `project_score` improves.

---

## Slide 4 — Scores

*Main message: Cross-validated model selection generalizes consistently to the untouched 20% holdout.*

- **Table 1 (5-Fold CV, 80% Dev):**
  - Baseline (Majority): Project Score = `TO BE COMPUTED`
  - Baseline (Simple Logistic): Project Score = `TO BE COMPUTED`
  - Best Single / Target-Specific Model: Project Score = `TO BE COMPUTED`
  - **Final Selected Model (`TO BE COMPUTED`):** ADHD F1 = `TO BE COMPUTED` · Sex F1 = `TO BE COMPUTED` · Project Score = `TO BE COMPUTED`
- **Table 2 (Untouched 20% Holdout):** ADHD F1 = `TO BE COMPUTED` · Sex F1 = `TO BE COMPUTED` · **Project Score = `TO BE COMPUTED`** (ADHD Acc = `TO BE COMPUTED`, Sex Acc = `TO BE COMPUTED`).
- **Visual:** Embed `outputs/figures/model_comparison.png` (highlight final selected model bar).

---

## Slide 5 — Improvements and Limitations

*Main message: Biological noise, subgroup size, and linear-tabular constraints bound clinical readiness.*

- **Dataset & Scan Noise:** Resting-state fMRI connectivity contains substantial head-motion and multi-site scanner variance.
- **Class Imbalance & Small Subgroups:** Female ADHD children (`TO BE COMPUTED` in training) form a minority subgroup despite receiving 2× metric weight.
- **Demographic & Questionnaire Bias:** Sociodemographic and parent-reported scales may reflect cultural or diagnostic access biases.
- **Traditional ML Limits:** Flattened pairwise edges ignore brain network graph topology without domain-engineered graph metrics.
- **Clinical Risk:** Not suitable for standalone medical diagnosis; requires multi-site external validation and clinician review.
- **Future Improvements:** In-fold site harmonization (ComBat), network-level graph features, and larger balanced cohorts.

---

## Slide 6 — Analysis

*Main message: Confusion matrices and fold curves reveal where false negatives occur.*

- **ADHD Confusion Matrix (`outputs/figures/confusion_adhd.png`):** TP = `TO BE COMPUTED`, FN = `TO BE COMPUTED`, FP = `TO BE COMPUTED`, TN = `TO BE COMPUTED`.
- **Sex Confusion Matrix (`outputs/figures/confusion_sex.png`):** TP = `TO BE COMPUTED`, FN = `TO BE COMPUTED`, FP = `TO BE COMPUTED`, TN = `TO BE COMPUTED`.
- **Fold & Threshold Analysis (`outputs/figures/additional_analysis.png`):** Shows fold-to-fold variance (`± TO BE COMPUTED`) and nested CV threshold sensitivity across `[0.30, 0.70]`.
- **Error Pattern Focus:** Inspects false negatives among female ADHD-positive children who drive 2× penalty in weighted F1.

---

## Slide 7 — Reproducibility

*Main message: Fixed seed and single-threaded execution yield identical holdout results across fresh runs.*

| Run | Date | Held-out Project Score |
|---|---|---:|
| Run 1 | TO BE COMPUTED | TO BE COMPUTED |
| Run 2 | TO BE COMPUTED | TO BE COMPUTED |
| Run 3 | TO BE COMPUTED | TO BE COMPUTED |

- **Controls:** Global `SEED = 42`, `PYTHONHASHSEED=42`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `n_jobs=1`.
- **Execution:** `run_all.ipynb` runs top-to-bottom in fresh sessions and writes `outputs/run_log.txt`.
