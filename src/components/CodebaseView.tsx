import { useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import { PROJECT_FILES, type ProjectFile } from '../data/projectBundle';

export function CodebaseView() {
  const [selectedPath, setSelectedPath] = useState<string>(PROJECT_FILES[0].path);
  const [copied, setCopied] = useState(false);

  const selectedFile: ProjectFile =
    PROJECT_FILES.find((f) => f.path === selectedPath) ?? PROJECT_FILES[0];

  const categories: ProjectFile['category'][] = ['Root', 'Python Pipeline', 'Documentation'];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(selectedFile.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = () => {
    const blob = new Blob([selectedFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = selectedFile.path.split('/').pop() ?? 'file.txt';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left File Explorer */}
      <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-4">
        <h2 className="text-sm font-semibold text-slate-900 px-2">
          Project Tree · rollno_code
        </h2>
        <p className="mt-1 text-xs text-slate-500 px-2">
          {PROJECT_FILES.length} generated repository files
        </p>

        <div className="mt-4 space-y-5">
          {categories.map((cat) => (
            <div key={cat}>
              <h3 className="px-2 text-[11px] font-semibold text-slate-500 tracking-wide">
                {cat}
              </h3>
              <ul className="mt-1.5 space-y-1">
                {PROJECT_FILES.filter((f) => f.category === cat).map((file) => {
                  const active = file.path === selectedFile.path;
                  const shortName = file.path.replace(/^rollno_code\//, '');
                  return (
                    <li key={file.path}>
                      <button
                        type="button"
                        onClick={() => setSelectedPath(file.path)}
                        className={`w-full text-left px-2.5 py-2 rounded-md text-xs font-mono transition-colors flex items-center gap-2 cursor-pointer ${
                          active
                            ? 'bg-sky-50 text-sky-800 font-semibold'
                            : 'text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        <FileCode2 className="w-3.5 h-3.5 shrink-0" />
                        <span className="truncate">{shortName}</span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      </aside>

      {/* Right Code Viewer */}
      <section className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div className="min-w-0">
            <h2 className="text-sm font-mono font-semibold text-slate-900 truncate">
              {selectedFile.path}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">{selectedFile.description}</p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleCopy}
              className="px-3 py-1.5 text-xs font-medium bg-white border border-slate-300 text-slate-700 rounded-md hover:bg-slate-50 inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-sky-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="px-3 py-1.5 text-xs font-medium bg-sky-700 text-white rounded-md hover:bg-sky-800 inline-flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download
            </button>
          </div>
        </div>

        <pre className="p-5 text-xs font-mono leading-relaxed text-slate-800 bg-slate-50 overflow-x-auto max-h-[680px]">
          <code>{selectedFile.content}</code>
        </pre>
      </section>
    </div>
  );
}
