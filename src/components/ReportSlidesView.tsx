import { useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import aiDeclarationMd from '../../rollno_code/docs/ai_declaration.md?raw';
import writtenReportMd from '../../rollno_code/docs/written_report.md?raw';
import { PIPELINE_PHASES } from '../data/projectBundle';
import type { IngestedSummary } from '../utils/projectMetrics';

interface ReportSlidesViewProps {
  ingested: IngestedSummary | null;
}

const SLIDE_TITLES = [
  '1. Problem and Data',
  '2. Novelty',
  '3. Methodology',
  '4. Scores',
  '5. Improvements and Limitations',
  '6. Analysis',
  '7. Reproducibility',
];

export function ReportSlidesView({ ingested }: ReportSlidesViewProps) {
  const [subTab, setSubTab] = useState<'slides' | 'report' | 'declaration'>('slides');
  const [slideIdx, setSlideIdx] = useState(0);

  const eda = ingested?.eda as Record<string, unknown> | undefined;
  const valOrTbc = (v: unknown): string =>
    v !== undefined && v !== null && String(v).trim() !== '' ? String(v) : 'TO BE COMPUTED';

  const t1First = ingested?.table1?.[0];
  const t1Final = ingested?.table1?.find((r) => r.Model === ingested.final_model_name) ?? ingested?.table1?.at(-1);
  const t2Row = ingested?.table2?.[0];

  return (
    <div className="space-y-6">
      {/* Sub-navigation */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-white border border-slate-200 rounded-lg px-5 py-3">
        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
          {[
            { id: 'slides', label: 'Slide Deck (7 Slides · 16:9)' },
            { id: 'report', label: 'Written Report (9 Sections)' },
            { id: 'declaration', label: 'AI Declaration' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id as 'slides' | 'report' | 'declaration')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                subTab === tab.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <span className="text-xs text-slate-500">
          16:9 · Min 18pt slide typography · Zero fabricated numbers
        </span>
      </div>

      {subTab === 'slides' && (
        <div className="space-y-4">
          {/* Slide Switcher Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-1.5">
              {SLIDE_TITLES.map((title, idx) => (
                <button
                  key={title}
                  type="button"
                  onClick={() => setSlideIdx(idx)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    slideIdx === idx
                      ? 'bg-sky-700 text-white border-sky-700'
                      : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  {title}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                aria-label="Previous slide"
                disabled={slideIdx === 0}
                onClick={() => setSlideIdx((s) => Math.max(0, s - 1))}
                className="p-2 bg-white border border-slate-300 rounded-md text-slate-700 disabled:opacity-40 hover:bg-slate-50 cursor-pointer"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <span className="text-xs font-mono tabular-nums text-slate-600">
                {slideIdx + 1} / 7
              </span>
              <button
                type="button"
                aria-label="Next slide"
                disabled={slideIdx === 6}
                onClick={() => setSlideIdx((s) => Math.min(6, s + 1))}
                className="p-2 bg-white border border-slate-300 rounded-md text-slate-700 disabled:opacity-40 hover:bg-slate-50 cursor-pointer"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* 16:9 Slide Canvas */}
          <div className="bg-white border border-slate-300 rounded-lg p-8 sm:p-12 aspect-video flex flex-col justify-between overflow-y-auto">
            <div>
              <p className="text-sm font-mono text-sky-700">
                Slide {slideIdx + 1} of 7 · WiDS Datathon 2025
              </p>
              <h2 className="mt-1 text-2xl sm:text-3xl font-semibold text-slate-900">
                {SLIDE_TITLES[slideIdx].replace(/^\d+\.\s*/, '')}
              </h2>

              <div className="mt-6 text-[18px] leading-relaxed text-slate-800 space-y-3">
                {slideIdx === 0 && (
                  <ul className="list-disc pl-6 space-y-3">
                    <li>
                      <strong>Problem:</strong> Jointly predict childhood ADHD diagnosis and biological sex from resting-state fMRI connectomes and behavioral metadata using traditional ML.
                    </li>
                    <li>
                      <strong>Dataset:</strong> WiDS Datathon 2025 (<span className="font-mono text-base">kaggle.com/competitions/widsdatathon2025</span>) — {valOrTbc(eda?.n_train_children)} train, {valOrTbc(eda?.n_test_children)} test, {valOrTbc(eda?.n_total_features)} features.
                    </li>
                    <li>
                      <strong>Targets:</strong> ADHD (<span className="font-mono">1</span> = ADHD, <span className="font-mono">0</span> = No ADHD) and Sex (<span className="font-mono">1</span> = Female, <span className="font-mono">0</span> = Male).
                    </li>
                    <li>
                      <strong>Metric:</strong> Mean of weighted ADHD F1 and weighted Sex F1 (2× weight for Female + ADHD positive).
                    </li>
                    <li>
                      <strong>Presenter:</strong> [Your Name] · Roll No: [Roll Number]
                    </li>
                  </ul>
                )}

                {slideIdx === 1 && (
                  <ul className="list-disc pl-6 space-y-3">
                    <li>
                      <strong>Main Message:</strong> Disciplined leak-free validation and metric-aligned modeling outperform naive baselines.
                    </li>
                    <li>
                      <strong>Jointly Stratified Holdout &amp; Shared CV:</strong> Preserves all four (ADHD, Sex) strata, raising CV Project Score from{' '}
                      <span className="font-mono">{valOrTbc(t1First?.['Project score'])}</span> (Baseline) to{' '}
                      <span className="font-mono">{valOrTbc(t1Final?.['Project score'])}</span> (Final Model).
                    </li>
                    <li>
                      <strong>In-Fold Subspace &amp; Weight Alignment:</strong> Evaluates raw high-dimensional edges against CV-only PCA/SelectKBest and 2× female-ADHD weighting.
                    </li>
                    <li>
                      <strong>Nested CV Threshold &amp; Target Pairing:</strong> Selects thresholds and target-specific pairings strictly inside CV folds rather than assuming 0.50.
                    </li>
                  </ul>
                )}

                {slideIdx === 2 && (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2.5 text-sm">
                      {PIPELINE_PHASES.map((step, i) => (
                        <div key={step} className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                          <span className="font-mono text-xs text-sky-700 mr-1.5">{i + 1}.</span>
                          <span className="font-medium text-slate-900">{step}</span>
                        </div>
                      ))}
                    </div>
                    <ul className="list-disc pl-6 space-y-2">
                      <li><strong>Validation:</strong> 20% untouched stratified holdout + 5-fold shared StratifiedKFold (Seed 42).</li>
                      <li><strong>Models:</strong> Traditional scikit-learn models only; ensemble retained only if CV score improves.</li>
                    </ul>
                  </div>
                )}

                {slideIdx === 3 && (
                  <div className="space-y-4">
                    <p><strong>Table 1 (5-Fold CV) &amp; Table 2 (20% Holdout):</strong></p>
                    <table className="w-full text-base border-collapse border border-slate-200">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200">
                          <th className="py-2 px-3 text-left">Evaluation Stage</th>
                          <th className="py-2 px-3 text-right">ADHD F1 (w)</th>
                          <th className="py-2 px-3 text-right">Sex F1 (w)</th>
                          <th className="py-2 px-3 text-right">Project Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr className="border-b border-slate-100">
                          <td className="py-2 px-3">CV Baseline ({valOrTbc(t1First?.Model)})</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t1First?.['ADHD F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t1First?.['Sex F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t1First?.['Project score'])}</td>
                        </tr>
                        <tr className="border-b border-slate-100 bg-sky-50/70 font-semibold">
                          <td className="py-2 px-3">CV Final ({valOrTbc(t1Final?.Model)})</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t1Final?.['ADHD F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t1Final?.['Sex F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-sky-700">{valOrTbc(t1Final?.['Project score'])}</td>
                        </tr>
                        <tr className="font-semibold">
                          <td className="py-2 px-3">Protected 20% Holdout (Table 2)</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t2Row?.['ADHD F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums">{valOrTbc(t2Row?.['Sex F1 (weighted)'])}</td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-sky-700">{valOrTbc(t2Row?.['Project score'])}</td>
                        </tr>
                      </tbody>
                    </table>
                    <p className="text-base text-slate-600">
                      Visual reference: <span className="font-mono">outputs/figures/model_comparison.png</span>
                    </p>
                  </div>
                )}

                {slideIdx === 4 && (
                  <ul className="list-disc pl-6 space-y-3">
                    <li><strong>Brain-Scan Noise:</strong> Resting-state fMRI connectomes exhibit head-motion and multi-site scanner artifacts.</li>
                    <li><strong>Class Imbalance &amp; Subgroups:</strong> Female ADHD children ({valOrTbc(eda?.female_adhd_2x_weight_count)}) form a small subgroup despite 2× metric weighting.</li>
                    <li><strong>Demographic Bias:</strong> Parent-reported behavioral scales and site distributions introduce confounding bias.</li>
                    <li><strong>Traditional ML Limits:</strong> Flattened pairwise correlations ignore explicit network graph topology.</li>
                    <li><strong>Clinical Risk:</strong> Must not be used for standalone clinical diagnosis without external prospective validation.</li>
                    <li><strong>Future Work:</strong> In-fold ComBat site harmonization and graph-theoretic network features.</li>
                  </ul>
                )}

                {slideIdx === 5 && (
                  <ul className="list-disc pl-6 space-y-3">
                    <li>
                      <strong>ADHD Holdout Confusion Matrix:</strong>{' '}
                      {ingested?.confusion_matrices
                        ? `TN=${ingested.confusion_matrices.adhd[0][0]}, FP=${ingested.confusion_matrices.adhd[0][1]}, FN=${ingested.confusion_matrices.adhd[1][0]}, TP=${ingested.confusion_matrices.adhd[1][1]}`
                        : 'TO BE COMPUTED (outputs/figures/confusion_adhd.png)'}
                    </li>
                    <li>
                      <strong>Sex Holdout Confusion Matrix:</strong>{' '}
                      {ingested?.confusion_matrices
                        ? `TN=${ingested.confusion_matrices.sex[0][0]}, FP=${ingested.confusion_matrices.sex[0][1]}, FN=${ingested.confusion_matrices.sex[1][0]}, TP=${ingested.confusion_matrices.sex[1][1]}`
                        : 'TO BE COMPUTED (outputs/figures/confusion_sex.png)'}
                    </li>
                    <li>
                      <strong>Fold &amp; Threshold Analysis:</strong> Inspects per-fold CV variance and OOF threshold surface (<span className="font-mono text-base">additional_analysis.png</span>).
                    </li>
                    <li>
                      <strong>Key Error Pattern:</strong> Focuses on female ADHD false negatives carrying 2× penalty in weighted F1.
                    </li>
                  </ul>
                )}

                {slideIdx === 6 && (
                  <div className="space-y-4">
                    <table className="w-full text-base border-collapse border border-slate-200">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200">
                          <th className="py-2 px-3 text-left">Run</th>
                          <th className="py-2 px-3 text-left">Date</th>
                          <th className="py-2 px-3 text-right">Held-out Project Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[1, 2, 3].map((run) => (
                          <tr key={run} className="border-b border-slate-100">
                            <td className="py-2 px-3 font-medium">Run {run}</td>
                            <td className="py-2 px-3 font-mono">TO BE COMPUTED</td>
                            <td className="py-2 px-3 text-right font-mono tabular-nums">TO BE COMPUTED</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <ul className="list-disc pl-6 space-y-2">
                      <li>Global <span className="font-mono">SEED = 42</span>, single-threaded BLAS, and <span className="font-mono">n_jobs = 1</span>.</li>
                      <li>Executed top-to-bottom via <span className="font-mono">run_all.ipynb</span> logging to <span className="font-mono">outputs/run_log.txt</span>.</li>
                    </ul>
                  </div>
                )}
              </div>
            </div>

            <div className="pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-400">
              <span>Traditional ML Project · WiDS Datathon 2025</span>
              <span className="font-mono">Slide {slideIdx + 1} / 7</span>
            </div>
          </div>
        </div>
      )}

      {subTab === 'report' && (
        <article className="bg-white border border-slate-200 rounded-lg p-6 sm:p-8">
          <div className="border-b border-slate-100 pb-4 mb-5 flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="text-base font-semibold text-slate-900">
              Written Report (9-Section Brief Specification)
            </h2>
            <span className="font-mono text-xs text-slate-500">rollno_code/docs/written_report.md</span>
          </div>
          <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-800">
            {writtenReportMd}
          </pre>
        </article>
      )}

      {subTab === 'declaration' && (
        <article className="bg-white border border-slate-200 rounded-lg p-6 sm:p-8 max-w-3xl">
          <div className="border-b border-slate-100 pb-4 mb-5 flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="text-base font-semibold text-slate-900">
              AI Use Declaration
            </h2>
            <span className="font-mono text-xs text-slate-500">rollno_code/docs/ai_declaration.md</span>
          </div>
          <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed text-slate-800">
            {aiDeclarationMd}
          </pre>
        </article>
      )}
    </div>
  );
}
