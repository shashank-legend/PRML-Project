import { useMemo, useState } from 'react';
import {
  evaluateThresholds,
  type IngestedSummary,
  type ProbabilitySample,
} from '../utils/projectMetrics';

// Deterministic unit-test verification cohort (strictly for demonstrating the project_score math, NOT Kaggle data)
const FORMULA_VERIFICATION_SAMPLES: ProbabilitySample[] = [
  { yAdhd: 1, ySex: 1, probAdhd: 0.78, probSex: 0.72 },
  { yAdhd: 1, ySex: 1, probAdhd: 0.44, probSex: 0.61 },
  { yAdhd: 1, ySex: 1, probAdhd: 0.37, probSex: 0.48 },
  { yAdhd: 1, ySex: 0, probAdhd: 0.81, probSex: 0.22 },
  { yAdhd: 1, ySex: 0, probAdhd: 0.54, probSex: 0.39 },
  { yAdhd: 1, ySex: 0, probAdhd: 0.41, probSex: 0.18 },
  { yAdhd: 0, ySex: 1, probAdhd: 0.29, probSex: 0.83 },
  { yAdhd: 0, ySex: 1, probAdhd: 0.46, probSex: 0.45 },
  { yAdhd: 0, ySex: 1, probAdhd: 0.19, probSex: 0.67 },
  { yAdhd: 0, ySex: 0, probAdhd: 0.15, probSex: 0.20 },
  { yAdhd: 0, ySex: 0, probAdhd: 0.52, probSex: 0.31 },
  { yAdhd: 0, ySex: 0, probAdhd: 0.33, probSex: 0.47 },
];

const THRESHOLDS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7];

const DEFAULT_TABLE1_MODELS = [
  'Baseline: Majority Class',
  'Baseline: Logistic Regression (Raw)',
  'Logistic Regression (L2 Balanced, Raw)',
  'Logistic Regression (L2 Balanced, PCA-128)',
  'Logistic Regression (L2 Balanced, SelectK-250)',
  'Linear SVM (Calibrated Balanced, PCA-128)',
  'RBF SVM (Balanced, PCA-128)',
  'Random Forest (Balanced, PCA-128)',
  'Extra Trees (Balanced, PCA-128)',
  'HistGradientBoosting (2x-Weighted, PCA-128)',
];

interface MetricLabViewProps {
  ingested: IngestedSummary | null;
}

export function MetricLabView({ ingested }: MetricLabViewProps) {
  const [tAdhd, setTAdhd] = useState<number>(0.5);
  const [tSex, setTSex] = useState<number>(0.5);

  const metrics = useMemo(
    () => evaluateThresholds(FORMULA_VERIFICATION_SAMPLES, tAdhd, tSex),
    [tAdhd, tSex],
  );

  const baselineAtHalf = useMemo(
    () => evaluateThresholds(FORMULA_VERIFICATION_SAMPLES, 0.5, 0.5),
    [],
  );

  const table1Rows = ingested?.table1 ?? DEFAULT_TABLE1_MODELS.map((m) => ({
    Model: m,
    'ADHD F1 (weighted)': 'TO BE COMPUTED',
    'Sex F1 (weighted)': 'TO BE COMPUTED',
    'Project score': 'TO BE COMPUTED',
    'ADHD accuracy': 'TO BE COMPUTED',
    'Sex accuracy': 'TO BE COMPUTED',
  }));

  const table2Rows = ingested?.table2 ?? [{
    Model: 'TO BE COMPUTED',
    'ADHD F1 (weighted)': 'TO BE COMPUTED',
    'Sex F1 (weighted)': 'TO BE COMPUTED',
    'Project score': 'TO BE COMPUTED',
    'ADHD accuracy': 'TO BE COMPUTED',
    'Sex accuracy': 'TO BE COMPUTED',
  }];

  return (
    <div className="space-y-8">
      {/* Table 1 & Table 2 Section */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Table 1 · 5-Fold Cross-Validation Model Comparison (80% Development Set)
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              {ingested
                ? `Loaded from outputs/table1.csv · Final model selected via CV: ${ingested.final_model_name}`
                : 'Awaiting local execution of run_all.ipynb on Kaggle data · Values marked TO BE COMPUTED.'}
            </p>
          </div>
          <span className="font-mono text-xs text-slate-500">
            Format: mean ± std (3 decimal places)
          </span>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600">
                <th className="py-2.5 pr-4 font-semibold">Model</th>
                <th className="py-2.5 px-3 text-right font-semibold">ADHD F1 (weighted)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Sex F1 (weighted)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Project score</th>
                <th className="py-2.5 px-3 text-right font-semibold">ADHD accuracy</th>
                <th className="py-2.5 pl-3 text-right font-semibold">Sex accuracy</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {table1Rows.map((row) => {
                const isFinal = ingested?.final_model_name === row.Model;
                return (
                  <tr
                    key={row.Model}
                    className={isFinal ? 'bg-sky-50/70 font-medium text-slate-900' : 'text-slate-700'}
                  >
                    <td className="py-2.5 pr-4">
                      {row.Model}
                      {isFinal ? <span className="ml-2 font-mono text-[11px] text-sky-700">(Selected)</span> : null}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['ADHD F1 (weighted)']}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['Sex F1 (weighted)']}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {row['Project score']}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['ADHD accuracy']}</td>
                    <td className="py-2.5 pl-3 text-right font-mono tabular-nums">{row['Sex accuracy']}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <h2 className="text-base font-semibold text-slate-900">
          Table 2 · Protected 20% Holdout Evaluation (Once-Only)
        </h2>
        <p className="mt-1 text-xs text-slate-500">
          Evaluated strictly once after freezing preprocessing, model selection, ensemble weights, and thresholds.
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-600">
                <th className="py-2.5 pr-4 font-semibold">Final Model</th>
                <th className="py-2.5 px-3 text-right font-semibold">ADHD F1 (weighted)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Sex F1 (weighted)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Project score</th>
                <th className="py-2.5 px-3 text-right font-semibold">ADHD accuracy</th>
                <th className="py-2.5 pl-3 text-right font-semibold">Sex accuracy</th>
              </tr>
            </thead>
            <tbody>
              {table2Rows.map((row, idx) => (
                <tr key={`${row.Model}-${idx}`} className="text-slate-900 font-medium">
                  <td className="py-2.5 pr-4">{row.Model}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['ADHD F1 (weighted)']}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['Sex F1 (weighted)']}</td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums text-sky-700 font-semibold">
                    {row['Project score']}
                  </td>
                  <td className="py-2.5 px-3 text-right font-mono tabular-nums">{row['ADHD accuracy']}</td>
                  <td className="py-2.5 pl-3 text-right font-mono tabular-nums">{row['Sex accuracy']}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Interactive Mathematical Formula Verifier */}
      <section className="bg-white border border-slate-200 rounded-lg p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Interactive Metric &amp; Threshold Formula Verifier
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Uses a 12-sample synthetic unit-test fixture strictly to verify the{' '}
              <span className="font-mono">project_score</span> math and 2x female-ADHD weighting (not competition data).
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              setTAdhd(0.5);
              setTSex(0.5);
            }}
            className="px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Reset Thresholds (0.50)
          </button>
        </div>

        <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-8">
          {/* Threshold Controls */}
          <div className="lg:col-span-5 space-y-5">
            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="adhd-thresh" className="font-semibold text-slate-800">
                  ADHD Decision Threshold
                </label>
                <span className="font-mono tabular-nums font-semibold text-sky-700">
                  {tAdhd.toFixed(2)}
                </span>
              </div>
              <input
                id="adhd-thresh"
                type="range"
                min={0.3}
                max={0.7}
                step={0.05}
                value={tAdhd}
                onChange={(e) => setTAdhd(Number(e.target.value))}
                className="mt-2 w-full accent-sky-700 cursor-pointer"
              />
              <div className="mt-1 flex justify-between text-[11px] font-mono tabular-nums text-slate-400">
                {THRESHOLDS.filter((_, idx) => idx % 2 === 0).map((v) => (
                  <span key={v}>{v.toFixed(2)}</span>
                ))}
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="sex-thresh" className="font-semibold text-slate-800">
                  Sex Decision Threshold
                </label>
                <span className="font-mono tabular-nums font-semibold text-sky-700">
                  {tSex.toFixed(2)}
                </span>
              </div>
              <input
                id="sex-thresh"
                type="range"
                min={0.3}
                max={0.7}
                step={0.05}
                value={tSex}
                onChange={(e) => setTSex(Number(e.target.value))}
                className="mt-2 w-full accent-sky-700 cursor-pointer"
              />
              <div className="mt-1 flex justify-between text-[11px] font-mono tabular-nums text-slate-400">
                {THRESHOLDS.filter((_, idx) => idx % 2 === 0).map((v) => (
                  <span key={v}>{v.toFixed(2)}</span>
                ))}
              </div>
            </div>

            <div className="p-4 bg-slate-50 border border-slate-200 rounded-md space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-600">Toy Cohort Size</span>
                <span className="font-mono tabular-nums font-medium">{metrics.totalCount} children</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Female + ADHD (2x weight)</span>
                <span className="font-mono tabular-nums font-medium">{metrics.femaleAdhdCount} children</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Total Effective Weight</span>
                <span className="font-mono tabular-nums font-medium">{metrics.totalWeight}</span>
              </div>
              <div className="flex justify-between pt-2 border-t border-slate-200">
                <span className="text-slate-600">Delta vs 0.50 / 0.50</span>
                <span className="font-mono tabular-nums font-semibold text-sky-700">
                  {metrics.projectScore - baselineAtHalf.projectScore >= 0 ? '+' : ''}
                  {(metrics.projectScore - baselineAtHalf.projectScore).toFixed(3)}
                </span>
              </div>
            </div>
          </div>

          {/* Live Computed Readouts & Confusion Matrices */}
          <div className="lg:col-span-7 space-y-5">
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-[11px] text-slate-500">Project Score</p>
                <p className="mt-1 text-lg font-mono tabular-nums font-semibold text-sky-700">
                  {metrics.projectScore.toFixed(3)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-[11px] text-slate-500">ADHD F1 (w)</p>
                <p className="mt-1 text-lg font-mono tabular-nums font-semibold text-slate-900">
                  {metrics.adhdF1Weighted.toFixed(3)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-[11px] text-slate-500">Sex F1 (w)</p>
                <p className="mt-1 text-lg font-mono tabular-nums font-semibold text-slate-900">
                  {metrics.sexF1Weighted.toFixed(3)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-[11px] text-slate-500">ADHD Acc</p>
                <p className="mt-1 text-lg font-mono tabular-nums font-semibold text-slate-700">
                  {metrics.adhdAccuracy.toFixed(3)}
                </p>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="text-[11px] text-slate-500">Sex Acc</p>
                <p className="mt-1 text-lg font-mono tabular-nums font-semibold text-slate-700">
                  {metrics.sexAccuracy.toFixed(3)}
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {[
                { title: 'ADHD Confusion (Unit-Test Toy)', labels: ['No ADHD', 'ADHD'], matrix: metrics.adhdConfusion },
                { title: 'Sex Confusion (Unit-Test Toy)', labels: ['Male', 'Female'], matrix: metrics.sexConfusion },
              ].map((cm) => (
                <div key={cm.title} className="p-4 border border-slate-200 rounded-md">
                  <p className="text-xs font-semibold text-slate-800">{cm.title}</p>
                  <table className="mt-3 w-full text-center text-xs border-collapse">
                    <thead>
                      <tr className="text-slate-500">
                        <th className="py-1" />
                        <th className="py-1 font-medium">Pred {cm.labels[0]}</th>
                        <th className="py-1 font-medium">Pred {cm.labels[1]}</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th className="py-1.5 text-left font-medium text-slate-500">True {cm.labels[0]}</th>
                        <td className="py-2 bg-slate-100 border border-white font-mono tabular-nums font-semibold">
                          {cm.matrix[0][0]}
                        </td>
                        <td className="py-2 bg-rose-50 border border-white font-mono tabular-nums font-semibold text-rose-800">
                          {cm.matrix[0][1]}
                        </td>
                      </tr>
                      <tr>
                        <th className="py-1.5 text-left font-medium text-slate-500">True {cm.labels[1]}</th>
                        <td className="py-2 bg-amber-50 border border-white font-mono tabular-nums font-semibold text-amber-800">
                          {cm.matrix[1][0]}
                        </td>
                        <td className="py-2 bg-sky-50 border border-white font-mono tabular-nums font-semibold text-sky-900">
                          {cm.matrix[1][1]}
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
