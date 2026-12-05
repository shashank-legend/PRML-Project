export type BinaryLabel = 0 | 1;

export interface MetricSummary {
  adhdF1Weighted: number;
  sexF1Weighted: number;
  projectScore: number;
  adhdAccuracy: number;
  sexAccuracy: number;
  adhdConfusion: [[number, number], [number, number]];
  sexConfusion: [[number, number], [number, number]];
  totalCount: number;
  femaleAdhdCount: number;
  totalWeight: number;
}

export interface ProbabilitySample {
  yAdhd: BinaryLabel;
  ySex: BinaryLabel;
  probAdhd: number;
  probSex: number;
}

export interface Table1Row {
  Model: string;
  'ADHD F1 (weighted)': string;
  'Sex F1 (weighted)': string;
  'Project score': string;
  'ADHD accuracy': string;
  'Sex accuracy': string;
}

export interface Table2Row {
  Model: string;
  'ADHD F1 (weighted)': string;
  'Sex F1 (weighted)': string;
  'Project score': string;
  'ADHD accuracy': string;
  'Sex accuracy': string;
}

export interface IngestedSummary {
  seed: number;
  run_number?: number;
  final_model_name: string;
  thresholds?: {
    adhd_threshold: number;
    sex_threshold: number;
    use_tuned: boolean;
  };
  eda?: Record<string, unknown>;
  table1: Table1Row[];
  table2: Table2Row[];
  confusion_matrices?: {
    adhd: [[number, number], [number, number]];
    sex: [[number, number], [number, number]];
  };
}

/**
 * Exact implementation of sample weighting:
 * Female (Sex == 1) and ADHD positive (ADHD == 1) receive 2x weight; all others receive 1x.
 */
export function computeSampleWeights(
  yAdhd: readonly BinaryLabel[],
  ySex: readonly BinaryLabel[],
): number[] {
  if (yAdhd.length !== ySex.length) {
    throw new Error('yAdhd and ySex arrays must have equal length.');
  }
  return yAdhd.map((adhd, idx) => (adhd === 1 && ySex[idx] === 1 ? 2 : 1));
}

/**
 * Weighted binary F1 matching sklearn.metrics.f1_score(..., sample_weight=w, zero_division=0).
 */
export function computeWeightedF1(
  yTrue: readonly BinaryLabel[],
  yPred: readonly BinaryLabel[],
  weights: readonly number[],
): number {
  if (yTrue.length !== yPred.length || yTrue.length !== weights.length) {
    throw new Error('Input arrays and weights must have equal length.');
  }

  let tpW = 0;
  let fpW = 0;
  let fnW = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const w = weights[i];
    const yt = yTrue[i];
    const yp = yPred[i];
    if (yt === 1 && yp === 1) tpW += w;
    else if (yt === 0 && yp === 1) fpW += w;
    else if (yt === 1 && yp === 0) fnW += w;
  }

  const denom = 2 * tpW + fpW + fnW;
  return denom === 0 ? 0 : (2 * tpW) / denom;
}

function computeConfusion(
  yTrue: readonly BinaryLabel[],
  yPred: readonly BinaryLabel[],
): [[number, number], [number, number]] {
  let tn = 0;
  let fp = 0;
  let fn = 0;
  let tp = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === 0 && yPred[i] === 0) tn++;
    else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
    else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
    else tp++;
  }
  return [
    [tn, fp],
    [fn, tp],
  ];
}

function computeAccuracy(
  yTrue: readonly BinaryLabel[],
  yPred: readonly BinaryLabel[],
): number {
  if (yTrue.length === 0) return 0;
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] === yPred[i]) correct++;
  }
  return correct / yTrue.length;
}

/**
 * Exact project_score = 0.5 * (weighted_F1_adhd + weighted_F1_sex).
 */
export function computeProjectScore(
  yAdhd: readonly BinaryLabel[],
  ySex: readonly BinaryLabel[],
  pAdhd: readonly BinaryLabel[],
  pSex: readonly BinaryLabel[],
): MetricSummary {
  if (
    yAdhd.length !== ySex.length ||
    yAdhd.length !== pAdhd.length ||
    yAdhd.length !== pSex.length
  ) {
    throw new Error('All prediction and target arrays must have identical length.');
  }

  const weights = computeSampleWeights(yAdhd, ySex);
  const adhdF1Weighted = computeWeightedF1(yAdhd, pAdhd, weights);
  const sexF1Weighted = computeWeightedF1(ySex, pSex, weights);
  const projectScore = (adhdF1Weighted + sexF1Weighted) / 2;

  const femaleAdhdCount = yAdhd.filter((a, i) => a === 1 && ySex[i] === 1).length;
  const totalWeight = weights.reduce((acc, w) => acc + w, 0);

  return {
    adhdF1Weighted,
    sexF1Weighted,
    projectScore,
    adhdAccuracy: computeAccuracy(yAdhd, pAdhd),
    sexAccuracy: computeAccuracy(ySex, pSex),
    adhdConfusion: computeConfusion(yAdhd, pAdhd),
    sexConfusion: computeConfusion(ySex, pSex),
    totalCount: yAdhd.length,
    femaleAdhdCount,
    totalWeight,
  };
}

/**
 * Apply probability thresholds (tAdhd, tSex) and compute MetricSummary.
 */
export function evaluateThresholds(
  samples: readonly ProbabilitySample[],
  tAdhd: number,
  tSex: number,
): MetricSummary {
  const yAdhd = samples.map((s) => s.yAdhd);
  const ySex = samples.map((s) => s.ySex);
  const pAdhd: BinaryLabel[] = samples.map((s) => (s.probAdhd >= tAdhd ? 1 : 0));
  const pSex: BinaryLabel[] = samples.map((s) => (s.probSex >= tSex ? 1 : 0));
  return computeProjectScore(yAdhd, ySex, pAdhd, pSex);
}

const REQUIRED_TABLE1_HEADERS = [
  'Model',
  'ADHD F1 (weighted)',
  'Sex F1 (weighted)',
  'Project score',
  'ADHD accuracy',
  'Sex accuracy',
] as const;

/**
 * Parse and validate an uploaded outputs/table1.csv file.
 */
export function parseTable1Csv(csvText: string): Table1Row[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one model row.');
  }

  const headers = splitCsvLine(lines[0]);
  for (const req of REQUIRED_TABLE1_HEADERS) {
    if (!headers.includes(req)) {
      throw new Error(`Missing required Table 1 column: "${req}".`);
    }
  }

  const indexMap = Object.fromEntries(headers.map((h, i) => [h, i]));
  const rows: Table1Row[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cells = splitCsvLine(lines[i]);
    if (cells.length !== headers.length) {
      throw new Error(`Row ${i + 1} has ${cells.length} cells; expected ${headers.length}.`);
    }
    rows.push({
      Model: cells[indexMap['Model']],
      'ADHD F1 (weighted)': cells[indexMap['ADHD F1 (weighted)']],
      'Sex F1 (weighted)': cells[indexMap['Sex F1 (weighted)']],
      'Project score': cells[indexMap['Project score']],
      'ADHD accuracy': cells[indexMap['ADHD accuracy']],
      'Sex accuracy': cells[indexMap['Sex accuracy']],
    });
  }

  return rows;
}

function splitCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

export function parseSummaryJson(jsonText: string): IngestedSummary {
  let parsed: unknown;
  try {
    parsed = JSON.parse(jsonText);
  } catch {
    throw new Error('Invalid JSON syntax in summary_results.json.');
  }
  if (!parsed || typeof parsed !== 'object') {
    throw new Error('Summary JSON must be an object.');
  }
  const obj = parsed as Record<string, unknown>;
  if (!Array.isArray(obj.table1) || !Array.isArray(obj.table2) || typeof obj.final_model_name !== 'string') {
    throw new Error('JSON must contain "final_model_name", "table1", and "table2" arrays.');
  }
  return obj as unknown as IngestedSummary;
}
