import { useState } from 'react';
import { CodebaseView } from './components/CodebaseView';
import { LoadOutputsModal } from './components/LoadOutputsModal';
import { MetricLabView } from './components/MetricLabView';
import { OverviewView } from './components/OverviewView';
import { ReportSlidesView } from './components/ReportSlidesView';
import { VivaChecklistView } from './components/VivaChecklistView';
import type { IngestedSummary } from './utils/projectMetrics';

type TabKey = 'overview' | 'metric-lab' | 'codebase' | 'report-slides' | 'viva-qc';

const NAV_TABS: { key: TabKey; label: string }[] = [
  { key: 'overview', label: 'Overview' },
  { key: 'metric-lab', label: 'Metric Lab' },
  { key: 'codebase', label: 'Codebase' },
  { key: 'report-slides', label: 'Slides & Report' },
  { key: 'viva-qc', label: 'Viva & QC' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [ingested, setIngested] = useState<IngestedSummary | null>(null);
  const [loadModalOpen, setLoadModalOpen] = useState(false);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Strict 3-zone Top Bar Contract */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-30">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('overview');
            }}
            className="text-base sm:text-lg font-semibold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            WiDS 2025 ML Workbench
          </a>

          <nav aria-label="Primary sections" className="hidden md:flex items-center gap-6">
            {NAV_TABS.map((tab) => {
              const active = activeTab === tab.key;
              return (
                <button
                  key={tab.key}
                  type="button"
                  aria-current={active ? 'page' : undefined}
                  onClick={() => setActiveTab(tab.key)}
                  className={`text-sm font-medium py-1 transition-colors whitespace-nowrap shrink-0 cursor-pointer border-b-2 ${
                    active
                      ? 'text-sky-700 border-sky-700'
                      : 'text-slate-600 border-transparent hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => setLoadModalOpen(true)}
              className="px-4 py-2 text-xs font-medium bg-sky-700 text-white rounded-md hover:bg-sky-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Load Outputs
            </button>
          </div>
        </div>

        {/* Mobile navigation row */}
        <nav
          aria-label="Mobile sections"
          className="md:hidden border-t border-slate-100 px-4 py-2 flex items-center gap-4 overflow-x-auto"
        >
          {NAV_TABS.map((tab) => {
            const active = activeTab === tab.key;
            return (
              <button
                key={tab.key}
                type="button"
                aria-current={active ? 'page' : undefined}
                onClick={() => setActiveTab(tab.key)}
                className={`text-xs font-medium py-1 whitespace-nowrap shrink-0 cursor-pointer ${
                  active ? 'text-sky-700 font-semibold' : 'text-slate-600'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 py-8">
        {activeTab === 'overview' && (
          <OverviewView
            ingested={ingested}
            onNavigate={setActiveTab}
            onOpenLoadModal={() => setLoadModalOpen(true)}
          />
        )}
        {activeTab === 'metric-lab' && <MetricLabView ingested={ingested} />}
        {activeTab === 'codebase' && <CodebaseView />}
        {activeTab === 'report-slides' && <ReportSlidesView ingested={ingested} />}
        {activeTab === 'viva-qc' && <VivaChecklistView />}
      </main>

      <footer className="bg-white border-t border-slate-200 py-4 px-4 sm:px-6">
        <div className="max-w-7xl mx-auto flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>Predicting ADHD Diagnosis and Sex from Brain Connectivity Data · WiDS Datathon 2025</span>
          <span>Traditional ML Only · Seed 42 · {ingested ? 'Run Outputs Loaded' : 'Awaiting Local Execution'}</span>
        </div>
      </footer>

      <LoadOutputsModal
        open={loadModalOpen}
        onClose={() => setLoadModalOpen(false)}
        onLoad={(summary) => setIngested(summary)}
        onClear={() => setIngested(null)}
        hasLoaded={Boolean(ingested)}
      />
    </div>
  );
}
