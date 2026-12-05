import test from 'node:test';
import assert from 'node:assert/strict';
import {
  computeProjectScore,
  computeSampleWeights,
  computeWeightedF1,
  evaluateThresholds,
  parseSummaryJson,
  parseTable1Csv,
  type ProbabilitySample,
} from './projectMetrics';

test('computeSampleWeights assigns 2x strictly to Female (1) + ADHD (1)', () => {
  const weights = computeSampleWeights([0, 0, 1, 1], [0, 1, 0, 1]);
  assert.deepEqual(weights, [1, 1, 1, 2]);
});

test('computeWeightedF1 matches hand-verified weighted precision/recall math', () => {
  // 4 samples:
  // idx 0: y=0, p=0, w=1 (TN)
  // idx 1: y=1, p=1, w=1 (TP, w=1)
  // idx 2: y=1, p=0, w=2 (FN, w=2 -> female ADHD miss!)
  // idx 3: y=0, p=1, w=1 (FP, w=1)
  // tpW = 1, fnW = 2, fpW = 1 -> 2*1 / (2*1 + 1 + 2) = 2/5 = 0.4
  const f1 = computeWeightedF1([0, 1, 1, 0], [0, 1, 0, 1], [1, 1, 2, 1]);
  assert.ok(Math.abs(f1 - 0.4) < 1e-12);
});

test('computeProjectScore averages weighted ADHD F1 and Sex F1 with 2x female-ADHD weight', () => {
  const yAdhd = [1, 1, 0, 0] as const;
  const ySex = [1, 0, 1, 0] as const;
  const pAdhd = [1, 1, 0, 0] as const;
  const pSex = [1, 0, 0, 0] as const;

  // weights = [2, 1, 1, 1]
  // ADHD: perfect -> F1 = 1.0
  // Sex: idx0 (y=1,p=1,w=2 -> tpW=2), idx2 (y=1,p=0,w=1 -> fnW=1) -> F1 = 2*2/(2*2+0+1) = 4/5 = 0.8
  // Project score = (1.0 + 0.8) / 2 = 0.9
  const res = computeProjectScore(yAdhd, ySex, pAdhd, pSex);
  assert.equal(res.femaleAdhdCount, 1);
  assert.equal(res.totalWeight, 5);
  assert.ok(Math.abs(res.adhdF1Weighted - 1.0) < 1e-12);
  assert.ok(Math.abs(res.sexF1Weighted - 0.8) < 1e-12);
  assert.ok(Math.abs(res.projectScore - 0.9) < 1e-12);
  assert.equal(res.adhdAccuracy, 1.0);
  assert.equal(res.sexAccuracy, 0.75);
});

test('evaluateThresholds applies distinct thresholds per target', () => {
  const samples: ProbabilitySample[] = [
    { yAdhd: 1, ySex: 1, probAdhd: 0.42, probSex: 0.65 },
    { yAdhd: 0, ySex: 0, probAdhd: 0.35, probSex: 0.25 },
  ];
  const atHalf = evaluateThresholds(samples, 0.5, 0.5);
  const atTuned = evaluateThresholds(samples, 0.4, 0.5);
  assert.ok(atTuned.projectScore > atHalf.projectScore);
  assert.equal(atTuned.adhdF1Weighted, 1.0);
});

test('parseTable1Csv parses valid Table 1 CSV and rejects missing columns', () => {
  const csv = [
    'Model,ADHD F1 (weighted),Sex F1 (weighted),Project score,ADHD accuracy,Sex accuracy',
    'Baseline: Majority Class,0.000 ± 0.000,0.000 ± 0.000,0.000 ± 0.000,0.650,0.650',
  ].join('\n');
  const parsed = parseTable1Csv(csv);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].Model, 'Baseline: Majority Class');

  assert.throws(() => parseTable1Csv('Model,Score\nA,0.5'), /Missing required Table 1 column/);
});

test('parseSummaryJson validates required fields', () => {
  const valid = JSON.stringify({
    seed: 42,
    final_model_name: 'Linear SVM',
    table1: [],
    table2: [],
  });
  const obj = parseSummaryJson(valid);
  assert.equal(obj.final_model_name, 'Linear SVM');

  assert.throws(() => parseSummaryJson('{bad json'), /Invalid JSON/);
  assert.throws(() => parseSummaryJson('{"seed": 42}'), /must contain/);
});
