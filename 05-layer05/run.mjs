import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CODE_BITS, FrozenVocabTable } from '../03-frozen-ternary/frozen-vocab.mjs';
import {
  compileAddSubPlan,
  inferAddSubOnly,
  initTernaryModel,
  packTernary2Bit,
  TERNARY_HIDDEN,
  TERNARY_PACKED_BYTES,
  TERNARY_WEIGHT_COUNT,
  trainSigmaDeltaTernary,
  unpackTernary2Bit,
} from '../03-frozen-ternary/ternary-model.mjs';
import { GUARD_CLASSES, regexIsSafeOpenerText, ROUTER_CLASSES } from './bench/generate.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));

function readJsonl(filePath) {
  return fs
    .readFileSync(filePath, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
}

function softmax(logits) {
  let max = logits[0];
  for (let i = 1; i < logits.length; i += 1) if (logits[i] > max) max = logits[i];
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i += 1) {
    exps[i] = Math.exp(logits[i] - max);
    sum += exps[i];
  }
  for (let i = 0; i < logits.length; i += 1) exps[i] /= sum;
  return exps;
}

function evaluateTask(model, dataset, rows, classNames) {
  const plan = compileAddSubPlan(model);
  const hidden = new Float32Array(TERNARY_HIDDEN);
  const logits = new Float32Array(4);
  let correct = 0;
  let binCorrect = 0;
  let posTotal = 0;
  let posHit = 0;
  let trapTotal = 0;
  let trapCorrect = 0;
  let trapBinCorrect = 0;
  const perClass = Object.fromEntries(classNames.map((c) => [c, { correct: 0, total: 0 }]));
  const failures = [];

  for (let i = 0; i < dataset.count; i += 1) {
    inferAddSubOnly(plan, dataset.features[i], hidden, logits);
    const probs = softmax(logits);
    let pred = 0;
    for (let c = 1; c < 4; c += 1) if (logits[c] > logits[pred]) pred = c;
    const truth = dataset.labels[i];
    const row = rows[i];

    perClass[classNames[truth]].total += 1;
    if (pred === truth) {
      correct += 1;
      perClass[classNames[truth]].correct += 1;
    } else if (row.trap) {
      failures.push({ text: row.text, truth: classNames[truth], pred: classNames[pred], conf: Number(probs[pred].toFixed(3)) });
    }

    // Binary: 0 vs non-0 (direct_chat vs needs_worker; safe_opener vs unsafe)
    const truthPos = truth !== 0;
    const predPos = pred !== 0;
    if (truthPos === predPos) binCorrect += 1;
    if (truthPos) {
      posTotal += 1;
      if (predPos) posHit += 1;
    }

    if (row.trap) {
      trapTotal += 1;
      if (pred === truth) trapCorrect += 1;
      if (truthPos === predPos) trapBinCorrect += 1;
    }
  }

  return {
    accuracy: Number((correct / dataset.count).toFixed(4)),
    binary_accuracy: Number((binCorrect / dataset.count).toFixed(4)),
    positive_recall: Number((posHit / Math.max(1, posTotal)).toFixed(4)),
    traps_4class: `${trapCorrect}/${trapTotal}`,
    traps_binary: `${trapBinCorrect}/${trapTotal}`,
    per_class: Object.fromEntries(
      classNames.map((c) => [c, Number((perClass[c].correct / Math.max(1, perClass[c].total)).toFixed(4))])
    ),
    trap_failures: failures,
  };
}

function benchLatency(model, dataset, repeats = 250) {
  const plan = compileAddSubPlan(model);
  const hidden = new Float32Array(TERNARY_HIDDEN);
  const logits = new Float32Array(4);
  const t0 = performance.now();
  for (let r = 0; r < repeats; r += 1) {
    for (let i = 0; i < dataset.count; i += 1) {
      inferAddSubOnly(plan, dataset.features[i], hidden, logits);
    }
  }
  const ms = performance.now() - t0;
  const total = repeats * dataset.count;
  const usPerCall = (ms * 1000) / total;
  return {
    samples: total,
    us_per_call: Number(usPerCall.toFixed(2)),
    calls_per_sec: Math.round((total * 1000) / Math.max(0.01, ms)),
  };
}

function runOne({ name, trainFile, testFile, classNames, outBin, seed }) {
  const trainRows = readJsonl(path.join(here, 'bench', trainFile));
  const testRows = readJsonl(path.join(here, 'bench', testFile));
  const vocab = new FrozenVocabTable();
  const trainData = vocab.encodeDataset(trainRows);
  const testData = vocab.encodeDataset(testRows);

  const base = evaluateTask(initTernaryModel(seed), testData, testRows, classNames);
  const trained = trainSigmaDeltaTernary(trainData, {
    initSeed: seed,
    steps: 80,
    populationSize: 48,
    sigma: 0.28,
    lr: 0.14,
    annealNoise: 0.04,
  });

  const packed = packTernary2Bit(trained.model);
  const binPath = path.join(here, outBin);
  fs.writeFileSync(binPath, packed);
  const reloaded = unpackTernary2Bit(fs.readFileSync(binPath));

  const finalTrain = evaluateTask(reloaded, trainData, trainRows, classNames);
  const finalTest = evaluateTask(reloaded, testData, testRows, classNames);
  const latency = benchLatency(reloaded, testData);

  return {
    name,
    artifact: outBin,
    packed_bytes: packed.byteLength,
    train_wall_ms: trained.wallMs,
    base_test_acc: base.accuracy,
    train: finalTrain,
    test: finalTest,
    latency,
    testRows,
  };
}

const router = runOne({
  name: 'layer05-router',
  trainFile: 'router-train.jsonl',
  testFile: 'router-test.jsonl',
  classNames: ROUTER_CLASSES,
  outBin: 'router.tbin',
  seed: 1337,
});

const guard = runOne({
  name: 'layer05-guard',
  trainFile: 'guard-train.jsonl',
  testFile: 'guard-test.jsonl',
  classNames: GUARD_CLASSES,
  outBin: 'guard.tbin',
  seed: 2026,
});

// Evaluate regex baseline on the exact same guard test set + traps
let regexBinCorrect = 0;
let regexUnsafeTotal = 0;
let regexUnsafeHit = 0;
let regexTrapTotal = 0;
let regexTrapCorrect = 0;
for (const row of guard.testRows) {
  const truthSafe = row.label === 0;
  const predSafe = regexIsSafeOpenerText(row.text);
  if (truthSafe === predSafe) regexBinCorrect += 1;
  if (!truthSafe) {
    regexUnsafeTotal += 1;
    if (!predSafe) regexUnsafeHit += 1;
  }
  if (row.trap) {
    regexTrapTotal += 1;
    if (truthSafe === predSafe) regexTrapCorrect += 1;
  }
}

const results = {
  experiment: '05-layer05',
  recorded_at: new Date().toISOString(),
  arch: `${CODE_BITS}->${TERNARY_HIDDEN}->4 Ternary {-1, 0, +1} (${TERNARY_WEIGHT_COUNT} weights, ${TERNARY_PACKED_BYTES} bytes each)`,
  router: {
    artifact: router.artifact,
    packed_bytes: router.packed_bytes,
    train_wall_ms: router.train_wall_ms,
    base_test_acc: router.base_test_acc,
    test: router.test,
    latency: router.latency,
    speedup_vs_clef_router_180ms_x: Math.round(180000 / Math.max(0.1, router.latency.us_per_call)),
  },
  guard: {
    artifact: guard.artifact,
    packed_bytes: guard.packed_bytes,
    train_wall_ms: guard.train_wall_ms,
    base_test_acc: guard.base_test_acc,
    test: guard.test,
    latency: guard.latency,
    regex_baseline: {
      binary_accuracy: Number((regexBinCorrect / guard.testRows.length).toFixed(4)),
      unsafe_recall: Number((regexUnsafeHit / Math.max(1, regexUnsafeTotal)).toFixed(4)),
      traps_binary: `${regexTrapCorrect}/${regexTrapTotal}`,
    },
  },
};

fs.writeFileSync(path.join(here, 'results.json'), JSON.stringify(results, null, 2) + '\n', 'utf8');
console.log(JSON.stringify(results, null, 2));
