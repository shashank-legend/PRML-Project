import { ArrowDown, ArrowRight, Check, FolderOpen, Lock, ShieldCheck } from 'lucide-react';
import { PIPELINE_PHASES } from '../data/projectBundle';
import type { IngestedSummary } from '../utils/projectMetrics';

interface OverviewViewProps {
  ingested: IngestedSummary | null;
  onNavigate: (tab: 'overview' | 'metric-lab' | 'codebase' | 'report-slides' | 'viva-qc') => void;
  onOpenLoadModal: () => void;
}

export function OverviewView({ ingested, onNavigate, onOpenLoadModal }: OverviewViewProps) {
  const eda = ingested?.eda as Record<string, unknown> | undefined;

  const getEdaValue = (key: string): string => {
    if (!eda || eda[key] === undefined || eda[key] === null) return 'TO BE COMPUTED';
    return String(eda[key]);
  };

  return (
    <div className="space-y-10">
      {/* Primary Hero / Research Summary Header */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-stretch">
        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-lg p-7 flex flex-col justify-between">
          <div>
            <p className="text-xs font-mono text-slate-500 tracking-wide">
              WiDS Datathon 2025 · Traditional ML Pipeline · Global Seed 42
            </p>
            <h1 className="mt-2.5 text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900 text-balance">
              Predicting Childhood ADHD Diagnosis and Sex from Brain Connectivity Data
            </h1>
            <p className="mt-3 text-sm sm:text-base text-slate-600 leading-relaxed max-w-2xl">
              Complete leak-free traditional machine learning codebase (scikit-learn), deterministic Jupyter runner,
              metric verification lab, 7-slide presentation spec, 9-section written report, and 24-question viva guide.
            </p>
          </div>

          <div className="mt-6 pt-5 border-t border-slate-100 flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => onNavigate('codebase')}
              className="px-4 py-2 text-sm font-medium bg-sky-700 text-white rounded-md hover:bg-sky-800 transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-2 cursor-pointer"
            >
              Inspect Pipeline Code
              <ArrowRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate('metric-lab')}
              className="px-4 py-2 text-sm font-medium bg-white text-slate-800 border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Verify Metric Formula
            </button>
            <button
              type="button"
              onClick={onOpenLoadModal}
              className="px-4 py-2 text-sm font-medium text-sky-700 hover:text-sky-900 underline underline-offset-4 whitespace-nowrap shrink-0 cursor-pointer"
            >
              Ingest Local Run Outputs
            </button>
          </div>
        </div>

        {/* Right Status & Key Rules Panel */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Execution &amp; Data Status</h2>
            <p className="mt-2 text-xs text-slate-600 leading-relaxed">
              {ingested
                ? `Loaded verified local run outputs (Seed ${ingested.seed}, Run #${ingested.run_number ?? 1}).`
                : 'Kaggle competition files and scikit-learn are not present in this browser sandbox. All unexecuted metrics remain explicitly marked TO BE COMPUTED.'}
            </p>
          </div>

          <dl className="mt-5 space-y-3 border-t border-slate-100 pt-4 text-xs">
            <div className="flex items-center justify-between gap-4">
              <dt className="text-slate-500">Training Children</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-900">
                {getEdaValue('n_train_children')}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-4">
              <dt className="text-slate-500">Test Children</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-900">
                {getEdaValue('n_test_children')}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-4">
              <dt className="text-slate-500">Shared Features</dt>
              <dd className="font-mono tabular-nums font-medium text-slate-900">
                {getEdaValue('n_total_features')}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-4">
              <dt className="text-slate-500">Final Selected Model</dt>
              <dd className="font-mono text-right font-medium text-slate-900 truncate max-w-[180px]">
                {ingested ? ingested.final_model_name : 'TO BE COMPUTED'}
              </dd>
            </div>
          </dl>
        </div>
      </section>

      {/* Core Constraints & Metric strip */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <ShieldCheck className="w-4 h-4 text-sky-700 shrink-0" />
            <span>Zero Data Leakage</span>
          </div>
          <p className="mt-2 text-xs text-slate-600 leading-relaxed">
            20% holdout stratified jointly on <span className="font-mono">(ADHD, Sex)</span> is isolated to{' '}
            <span className="font-mono">outputs/holdout_ids.csv</span> before any exploration, imputation, scaling, PCA, or threshold tuning.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <Lock className="w-4 h-4 text-sky-700 shrink-0" />
            <span>Traditional ML Only</span>
          </div>
          <p className="mt-2 text-xs text-slate-600 leading-relaxed">
            Strictly scikit-learn baselines and candidates: Dummy, Logistic Regression, LinearSVC, RBF SVC, Random Forest, Extra Trees, and HistGradientBoosting. Zero neural networks.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-center gap-2 text-slate-900 font-semibold text-sm">
            <FolderOpen className="w-4 h-4 text-sky-700 shrink-0" />
            <span>2x Female-ADHD Weight</span>
          </div>
          <p className="mt-2 text-xs text-slate-600 leading-relaxed">
            Primary metric averages weighted ADHD F1 and weighted Sex F1 where{' '}
            <span className="font-mono">w = 1 + ((y_adhd == 1) &amp; (y_sex == 1))</span>.
          </p>
        </div>
      </section>

      {/* End-to-End Methodology Pipeline Diagram + Local Execution Guide */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6">
          <h2 className="text-base font-semibold text-slate-900">
            End-to-End Pipeline Architecture
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Executed deterministically top-to-bottom by <span className="font-mono">rollno_code/run_all.ipynb</span>
          </p>

          <ol className="mt-5 grid grid-cols-1 sm:grid-cols-2 gap-3">
            {PIPELINE_PHASES.map((phase, idx) => (
              <li
                key={phase}
                className="flex items-start gap-3 p-3 bg-slate-50 border border-slate-200 rounded-md"
              >
                <span className="font-mono tabular-nums text-xs font-semibold text-sky-700 mt-0.5 shrink-0">
                  {String(idx + 1).padStart(2, '0')}
                </span>
                <span className="text-xs font-medium text-slate-800 leading-snug">{phase}</span>
              </li>
            ))}
          </ol>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              How to Execute Locally on Kaggle Data
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Five-step reproducibility protocol matching <span className="font-mono">rollno_code/README.md</span>
            </p>

            <div className="mt-4 space-y-3 text-xs text-slate-700">
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="font-semibold text-slate-900">1. Install Dependencies</p>
                <code className="mt-1 block font-mono text-[11px] text-slate-700">
                  cd rollno_code &amp;&amp; pip install -r requirements.txt
                </code>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="font-semibold text-slate-900">2. Add Competition Files</p>
                <p className="mt-1 text-slate-600">
                  Place downloaded <span className="font-mono">widsdatathon2025</span> files inside{' '}
                  <span className="font-mono">rollno_code/data/</span>. No filenames are hardcoded.
                </p>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="font-semibold text-slate-900">3. Run Notebook 3 Separate Times</p>
                <code className="mt-1 block font-mono text-[11px] text-slate-700">
                  jupyter nbconvert --to notebook --execute --inplace run_all.ipynb
                </code>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <p className="font-semibold text-slate-900">4. Inspect &amp; Ingest Outputs</p>
                <p className="mt-1 text-slate-600">
                  Upload <span className="font-mono">outputs/summary_results.json</span> or{' '}
                  <span className="font-mono">outputs/table1.csv</span> via <strong>Load Outputs</strong> above to populate all tables and slides.
                </p>
              </div>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Check className="w-3.5 h-3.5 text-sky-700" />
              Deterministic BLAS &amp; Seed 42 configured
            </span>
            <ArrowDown className="w-3.5 h-3.5 text-slate-400" />
          </div>
        </div>
      </section>
    </div>
  );
}
