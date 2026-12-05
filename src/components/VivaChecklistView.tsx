import { useEffect, useState } from 'react';
import { Search } from 'lucide-react';
import { QC_CHECKLIST, VIVA_ITEMS, type VivaItem } from '../data/projectBundle';

const STORAGE_KEY = 'wids2025_qc_checked_v1';

export function VivaChecklistView() {
  const [query, setQuery] = useState('');
  const [topicFilter, setTopicFilter] = useState<'All' | VivaItem['topic']>('All');
  const [checkedIds, setCheckedIds] = useState<Record<string, boolean>>(() => {
    const initial: Record<string, boolean> = {};
    for (const item of QC_CHECKLIST) {
      initial[item.id] = item.codeVerified;
    }
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        return { ...initial, ...(JSON.parse(saved) as Record<string, boolean>) };
      }
    } catch {
      // Ignore storage error
    }
    return initial;
  });

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(checkedIds));
    } catch {
      // Ignore storage error
    }
  }, [checkedIds]);

  const filteredViva = VIVA_ITEMS.filter((item) => {
    const matchesTopic = topicFilter === 'All' || item.topic === topicFilter;
    const q = query.trim().toLowerCase();
    const matchesQuery =
      q === '' ||
      item.question.toLowerCase().includes(q) ||
      item.answer.toLowerCase().includes(q);
    return matchesTopic && matchesQuery;
  });

  const completedCount = QC_CHECKLIST.filter((c) => checkedIds[c.id]).length;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
      {/* Left: 24 Viva Questions */}
      <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Viva Preparation (24 Core Defense Questions)
          </h2>
          <p className="mt-1 text-xs text-slate-500">
            Grounded directly in the leak-free traditional ML pipeline implementation.
          </p>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter viva questions (e.g., leakage, weighted F1, PCA)..."
              aria-label="Filter viva questions"
              className="w-full pl-9 pr-3 py-2 text-xs bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-sky-600"
            />
          </div>

          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md overflow-x-auto">
            {(['All', 'Leakage & CV', 'Metrics', 'Models', 'Reproducibility'] as const).map((topic) => (
              <button
                key={topic}
                type="button"
                onClick={() => setTopicFilter(topic)}
                className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  topicFilter === topic
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {topic}
              </button>
            ))}
          </div>
        </div>

        {filteredViva.length === 0 ? (
          <p className="py-8 text-center text-xs text-slate-500">
            No viva questions match "{query}".
          </p>
        ) : (
          <div className="divide-y divide-slate-100">
            {filteredViva.map((item) => (
              <article key={item.id} className="py-4 first:pt-1 last:pb-1">
                <div className="flex items-baseline gap-2.5">
                  <span className="font-mono tabular-nums text-xs font-semibold text-sky-700 shrink-0">
                    Q{String(item.id).padStart(2, '0')}
                  </span>
                  <h3 className="text-sm font-semibold text-slate-900">{item.question}</h3>
                </div>
                <p className="mt-1.5 pl-8 text-xs text-slate-600 leading-relaxed">
                  {item.answer}
                </p>
                <p className="mt-1 pl-8 text-[11px] font-mono text-slate-400">{item.topic}</p>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* Right: Quality Control Checklist */}
      <aside className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-6 space-y-4">
        <div className="flex items-baseline justify-between gap-4 border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Quality Control Checklist
            </h2>
            <p className="mt-1 text-xs text-slate-500">
              Code compliance items pre-verified; execution items await local notebook runs.
            </p>
          </div>
          <span className="font-mono tabular-nums text-xs font-semibold text-sky-700 shrink-0">
            {completedCount} / {QC_CHECKLIST.length}
          </span>
        </div>

        <ul className="space-y-2.5">
          {QC_CHECKLIST.map((item) => {
            const checked = Boolean(checkedIds[item.id]);
            return (
              <li key={item.id}>
                <label className="flex items-start gap-3 p-2.5 rounded-md border border-slate-200 hover:bg-slate-50 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) =>
                      setCheckedIds((prev) => ({ ...prev, [item.id]: e.target.checked }))
                    }
                    className="mt-0.5 w-4 h-4 accent-sky-700 shrink-0 cursor-pointer"
                  />
                  <div className="min-w-0">
                    <span className="block text-xs font-medium text-slate-800 leading-snug">
                      {item.label}
                    </span>
                    <span className="mt-0.5 block text-[11px] text-slate-500">
                      {item.phase} · {item.codeVerified ? 'Verified in codebase' : 'Verify after running notebook'}
                    </span>
                  </div>
                </label>
              </li>
            );
          })}
        </ul>
      </aside>
    </div>
  );
}
