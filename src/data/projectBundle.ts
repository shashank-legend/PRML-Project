import readmeMd from '../../rollno_code/README.md?raw';
import requirementsTxt from '../../rollno_code/requirements.txt?raw';
import runAllIpynb from '../../rollno_code/run_all.ipynb?raw';
import configPy from '../../rollno_code/src/config.py?raw';
import metricsPy from '../../rollno_code/src/metrics.py?raw';
import dataDiscoveryPy from '../../rollno_code/src/data_discovery.py?raw';
import splitsPy from '../../rollno_code/src/splits.py?raw';
import preprocessingPy from '../../rollno_code/src/preprocessing.py?raw';
import modelsPy from '../../rollno_code/src/models.py?raw';
import thresholdsPy from '../../rollno_code/src/thresholds.py?raw';
import ensemblePy from '../../rollno_code/src/ensemble.py?raw';
import evaluationPy from '../../rollno_code/src/evaluation.py?raw';
import runPipelinePy from '../../rollno_code/src/run_pipeline.py?raw';
import writtenReportMd from '../../rollno_code/docs/written_report.md?raw';
import slideDeckMd from '../../rollno_code/docs/slide_deck.md?raw';
import aiDeclarationMd from '../../rollno_code/docs/ai_declaration.md?raw';
import vivaPrepMd from '../../rollno_code/docs/viva_preparation.md?raw';

export interface ProjectFile {
  path: string;
  category: 'Root' | 'Python Pipeline' | 'Documentation';
  description: string;
  content: string;
}

export const PROJECT_FILES: ProjectFile[] = [
  {
    path: 'rollno_code/README.md',
    category: 'Root',
    description: 'Concise 5-line execution instructions covering environment, data location, seed, and outputs.',
    content: readmeMd,
  },
  {
    path: 'rollno_code/requirements.txt',
    category: 'Root',
    description: 'Python libraries imported by the pipeline (pins written automatically on local execution).',
    content: requirementsTxt,
  },
  {
    path: 'rollno_code/run_all.ipynb',
    category: 'Root',
    description: 'Top-to-bottom deterministic Jupyter notebook generating all tables, figures, and submission.',
    content: runAllIpynb,
  },
  {
    path: 'rollno_code/src/config.py',
    category: 'Python Pipeline',
    description: 'Global SEED = 42, single-threaded BLAS setup, and canonical project paths.',
    content: configPy,
  },
  {
    path: 'rollno_code/src/metrics.py',
    category: 'Python Pipeline',
    description: 'Single shared project_score function (2x Female+ADHD weighted F1 mean) and accuracies.',
    content: metricsPy,
  },
  {
    path: 'rollno_code/src/data_discovery.py',
    category: 'Python Pipeline',
    description: 'Automatic file/column discovery, training-only EDA summary, and leakage audit.',
    content: dataDiscoveryPy,
  },
  {
    path: 'rollno_code/src/splits.py',
    category: 'Python Pipeline',
    description: 'Protected 20% jointly stratified holdout (holdout_ids.csv) and shared 5-fold CV.',
    content: splitsPy,
  },
  {
    path: 'rollno_code/src/preprocessing.py',
    category: 'Python Pipeline',
    description: 'In-fold ColumnTransformer comparing raw features vs PCA, SelectKBest, and correlation filter.',
    content: preprocessingPy,
  },
  {
    path: 'rollno_code/src/models.py',
    category: 'Python Pipeline',
    description: 'Traditional ML candidates (Dummy, Logistic, LinearSVC, RBF SVC, RF, ExtraTrees, HistGB).',
    content: modelsPy,
  },
  {
    path: 'rollno_code/src/thresholds.py',
    category: 'Python Pipeline',
    description: 'Nested CV threshold grid search over [0.30, 0.70] without holdout leakage.',
    content: thresholdsPy,
  },
  {
    path: 'rollno_code/src/ensemble.py',
    category: 'Python Pipeline',
    description: 'Nested CV weighted probability averaging; adopted only if CV project_score improves.',
    content: ensemblePy,
  },
  {
    path: 'rollno_code/src/evaluation.py',
    category: 'Python Pipeline',
    description: 'Generates Table 1, Table 2, 4 figures, submission.csv, and run_log.txt.',
    content: evaluationPy,
  },
  {
    path: 'rollno_code/src/run_pipeline.py',
    category: 'Python Pipeline',
    description: 'CLI pipeline orchestrator matching run_all.ipynb phase by phase.',
    content: runPipelinePy,
  },
  {
    path: 'rollno_code/docs/written_report.md',
    category: 'Documentation',
    description: '9-section academic report template with TO BE COMPUTED markers for unexecuted values.',
    content: writtenReportMd,
  },
  {
    path: 'rollno_code/docs/slide_deck.md',
    category: 'Documentation',
    description: '7-slide 16:9 presentation specification following exact brief ordering.',
    content: slideDeckMd,
  },
  {
    path: 'rollno_code/docs/viva_preparation.md',
    category: 'Documentation',
    description: 'All 24 viva questions with concise answers grounded in the pipeline.',
    content: vivaPrepMd,
  },
  {
    path: 'rollno_code/docs/ai_declaration.md',
    category: 'Documentation',
    description: 'Honest academic AI assistance declaration.',
    content: aiDeclarationMd,
  },
];

export const PIPELINE_PHASES = [
  'Raw Kaggle Files',
  'Data Cleaning & Leakage Audit',
  'Protected 20% Holdout (Stratified on ADHD_Sex)',
  'Training 80% Development Set',
  '5-Fold Stratified Cross-Validation (Shared Folds)',
  'In-Fold Preprocessing (Impute, Scale, PCA / SelectKBest)',
  'Traditional ML Candidates (Linear, SVM, RF, ET, HistGB)',
  'Class Imbalance Handling (Balanced & 2x Sample Weights)',
  'Nested CV Threshold Selection (0.30 – 0.70)',
  'Model / Ensemble Selection (CV-Only)',
  'Final Training on 80% Development Set',
  'Once-Only Holdout Evaluation & Submission Export',
];

export interface VivaItem {
  id: number;
  question: string;
  answer: string;
  topic: 'Models' | 'Metrics' | 'Leakage & CV' | 'Reproducibility';
}

export const VIVA_ITEMS: VivaItem[] = [
  {
    id: 1,
    topic: 'Models',
    question: 'Why did you choose this model?',
    answer: 'Resting-state fMRI connectivity is high-dimensional (p >> n) and noisy. Regularized linear/kernel models and constrained tree ensembles evaluated across identical 5-fold CV folds control overfitting while remaining interpretable; the final choice is governed strictly by highest CV project_score in Table 1.',
  },
  {
    id: 2,
    topic: 'Metrics',
    question: 'Why is F1 used instead of accuracy?',
    answer: 'With imbalanced classes and clinical outcomes, high accuracy can be achieved by predicting the majority class while missing positive ADHD or female-ADHD cases; F1 balances precision and recall for the positive class.',
  },
  {
    id: 3,
    topic: 'Metrics',
    question: 'Why are female ADHD cases weighted 2x?',
    answer: 'ADHD is historically underdiagnosed in females due to different symptom presentations; doubling the sample weight when ADHD == 1 and Sex == 1 prioritizes accurate detection of female ADHD cases in both sub-metrics.',
  },
  {
    id: 4,
    topic: 'Leakage & CV',
    question: 'What is data leakage?',
    answer: 'Data leakage occurs when information from validation, holdout, or test data influences training, preprocessing, feature selection, or threshold choices, producing artificially inflated scores that fail to generalize.',
  },
  {
    id: 5,
    topic: 'Leakage & CV',
    question: 'How did you prevent leakage?',
    answer: 'We isolated a 20% stratified holdout before any exploration or modeling, placed imputation, variance filtering, scaling, PCA, and SelectKBest inside sklearn Pipelines fitted per CV training fold, ran threshold and ensemble selection via nested CV on the 80% set only, and audited column names and train-test ID overlap.',
  },
  {
    id: 6,
    topic: 'Leakage & CV',
    question: 'Why did you reserve 20% as a holdout?',
    answer: 'To preserve a completely untouched benchmark that estimates true out-of-sample generalization once all model, feature, threshold, and ensemble choices are frozen.',
  },
  {
    id: 7,
    topic: 'Leakage & CV',
    question: 'Why is the holdout not used during model selection?',
    answer: 'Repeatedly selecting models or tuning thresholds on the holdout turns it into an implicit training set and causes selection bias; evaluating it exactly once keeps Table 2 unbiased.',
  },
  {
    id: 8,
    topic: 'Leakage & CV',
    question: 'Why did you use cross-validation?',
    answer: 'On modest neuroimaging cohorts, a single train/validation split has high variance; 5-fold CV averages performance across five disjoint validation partitions and provides a standard deviation (mean ± std) for stability comparison.',
  },
  {
    id: 9,
    topic: 'Leakage & CV',
    question: 'Why did you choose 5 folds?',
    answer: 'Five folds balance bias, variance, and compute cost: each training fold retains 80% of the development set (64% of total data) while keeping validation folds large enough to contain sufficient Female + ADHD positive cases for stable weighted F1 calculation.',
  },
  {
    id: 10,
    topic: 'Models',
    question: 'Why did you use scaling?',
    answer: 'Linear models, SVMs, and PCA are scale-sensitive—without StandardScaler inside CV, high-variance behavioral questionnaires or connectome edges dominate regularization penalties and principal component directions.',
  },
  {
    id: 11,
    topic: 'Models',
    question: 'Why did you use PCA / feature selection?',
    answer: 'Because connectome matrices contain ~19,900+ pairwise correlations for far fewer subjects, comparing raw regularized features against in-fold PCA and supervised SelectKBest tests whether compressing noise improves CV generalization.',
  },
  {
    id: 12,
    topic: 'Models',
    question: 'Why did you choose the final model?',
    answer: 'It achieved the highest 5-fold cross-validated project_score on the 80% development set among all baselines, individual candidates, target-specific pairings, and ensembles as recorded in Table 1.',
  },
  {
    id: 13,
    topic: 'Models',
    question: 'Why did you (or did you not) use an ensemble?',
    answer: 'We tested weighted probability blending of complementary linear/kernel and tree models strictly inside nested CV; per project rules, it is retained only if it improves CV project_score over the best single/target-specific model, otherwise the simpler model is preferred.',
  },
  {
    id: 14,
    topic: 'Metrics',
    question: 'How were thresholds selected?',
    answer: 'Grid values [0.30, 0.35, ..., 0.70] were evaluated via nested CV on the 80% out-of-fold probabilities; tuned thresholds replace 0.50 only if nested CV project_score improves.',
  },
  {
    id: 15,
    topic: 'Metrics',
    question: 'How did you handle class imbalance?',
    answer: 'Inside CV folds only, using class_weight="balanced" / "balanced_subsample", 2x female-ADHD sample_weight alignment during training, and nested CV threshold tuning—without pre-split oversampling.',
  },
  {
    id: 16,
    topic: 'Metrics',
    question: 'Why can accuracy be misleading here?',
    answer: 'If one class dominates or the minority female-ADHD subgroup is misclassified, overall accuracy stays deceptively high while the weighted F1 score drops sharply.',
  },
  {
    id: 17,
    topic: 'Metrics',
    question: 'What does the weighted F1 mean?',
    answer: 'It computes precision and recall using sample weights where w = 2 for ADHD=1 & Sex=1 and w = 1 otherwise, so errors on female ADHD children count twice as much in both ADHD F1 and Sex F1.',
  },
  {
    id: 18,
    topic: 'Metrics',
    question: 'What does the confusion matrix tell you?',
    answer: 'It breaks down exact true positives, false positives, true negatives, and false negatives on the 20% holdout, showing whether errors come from missed diagnoses (FN) or false alarms (FP).',
  },
  {
    id: 19,
    topic: 'Models',
    question: 'What are the major limitations?',
    answer: 'fMRI scan noise and site effects, modest female-ADHD subgroup size, questionnaire reporting biases, inability of flat tabular ML to model brain-graph topology directly, and lack of external clinical validation.',
  },
  {
    id: 20,
    topic: 'Reproducibility',
    question: 'How did you prove reproducibility?',
    answer: 'By fixing SEED = 42, forcing single-threaded BLAS (OMP_NUM_THREADS=1, n_jobs=1), and executing run_all.ipynb three separate times from fresh sessions, verifying identical held-out scores to 3 decimal places in outputs/run_log.txt.',
  },
  {
    id: 21,
    topic: 'Models',
    question: 'What would you improve with more data?',
    answer: 'Add multi-site ComBat harmonization inside CV, engineer graph-theoretic network features (modularity, centrality), and train separate well-powered subgroup-calibrated models across age brackets.',
  },
  {
    id: 22,
    topic: 'Models',
    question: 'Why are neural networks not used?',
    answer: 'The project brief strictly mandates traditional ML only; furthermore, deep learning on tabular/flattened connectomes with modest n and high p often overfits compared to regularized traditional methods.',
  },
  {
    id: 23,
    topic: 'Leakage & CV',
    question: 'How do you know the test set was not leaked?',
    answer: 'src/data_discovery.py asserts zero ID overlap between train and test, EDA computes statistics only on training rows, test features are never used in preprocessing fit or model selection, and test labels do not exist in the dataset.',
  },
  {
    id: 24,
    topic: 'Reproducibility',
    question: 'Explain your entire pipeline from raw data to prediction.',
    answer: 'Auto-discover and audit raw Kaggle tables -> reserve 20% stratified holdout (holdout_ids.csv) -> build shared 5-fold stratified CV on 80% dev -> fit in-fold imputation/scaling/reduction + traditional ML candidates -> test target-specific pairing, nested CV ensemble, and nested CV thresholds -> select final frozen pipeline on CV alone -> train once on 80% and evaluate once on 20% holdout -> generate Table 1, Table 2, figures, submission.csv, and run_log.txt.',
  },
];

export interface ChecklistItem {
  id: string;
  label: string;
  phase: 'Compliance' | 'Execution Output' | 'Documentation';
  codeVerified: boolean;
}

export const QC_CHECKLIST: ChecklistItem[] = [
  { id: 'no-nn', label: 'No neural networks, deep learning, or pretrained models used', phase: 'Compliance', codeVerified: true },
  { id: 'no-ext', label: 'No external labelled data or test labels used', phase: 'Compliance', codeVerified: true },
  { id: 'holdout-20', label: '20% stratified holdout created before modeling & saved to holdout_ids.csv', phase: 'Compliance', codeVerified: true },
  { id: 'holdout-untouched', label: 'Holdout never used for model, feature, threshold, or ensemble selection', phase: 'Compliance', codeVerified: true },
  { id: 'shared-folds', label: 'Identical 5-fold StratifiedKFold split used for every model', phase: 'Compliance', codeVerified: true },
  { id: 'single-metric', label: 'Single shared project_score function (2x Female+ADHD weight) used everywhere', phase: 'Compliance', codeVerified: true },
  { id: 'table1-csv', label: 'outputs/table1.csv generated automatically with mean ± std (3 decimals)', phase: 'Execution Output', codeVerified: false },
  { id: 'table2-csv', label: 'outputs/table2.csv generated once from protected 20% holdout', phase: 'Execution Output', codeVerified: false },
  { id: 'figures', label: 'All 4 figures exported under outputs/figures/ (model_comparison, confusion_adhd, confusion_sex, additional_analysis)', phase: 'Execution Output', codeVerified: false },
  { id: 'submission', label: 'outputs/submission.csv matches sample submission columns and all test IDs', phase: 'Execution Output', codeVerified: false },
  { id: 'repro-3x', label: 'run_all.ipynb executed 3 times from fresh sessions; 3 scores match to 3 decimals in run_log.txt', phase: 'Execution Output', codeVerified: false },
  { id: 'req-txt', label: 'requirements.txt pinned to exact installed versions from target environment', phase: 'Execution Output', codeVerified: false },
  { id: 'slides-5-7', label: 'Slide deck contains 5–7 slides in exact order with no appendix slides', phase: 'Documentation', codeVerified: true },
  { id: 'report-9-sec', label: 'Written report follows exact 9-section structure and references Table 1 & Table 2', phase: 'Documentation', codeVerified: true },
  { id: 'viva-24', label: 'All 24 viva questions reviewed and grounded in actual results', phase: 'Documentation', codeVerified: true },
];
