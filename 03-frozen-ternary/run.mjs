import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { encodeDataset, evaluateBase, initWeights, PARAM_COUNT } from '../01-seed-swarm/model.mjs';
import { CODE_BITS, FrozenVocabTable } from './frozen-vocab.mjs';
import {
  compileAddSubPlan,
  evaluateTernaryAddSub,
  inferAddSubOnly,
  initTernaryModel,
  packTernary2Bit,
  TERNARY_HIDDEN,
  TERNARY_PACKED_BYTES,
  TERNARY_WEIGHT_COUNT,
  trainSigmaDeltaTernary,
  unpackTernary2Bit,
} from './ternary-model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.join(here, '..');
const trainRows = fs
  .readFileSync(path.join(rootDir, 'bench', 'train.jsonl'), 'utf8')
  .trim()
  .split('\n')
  .map((line) => JSON.parse(line));
const testRows = fs
  .readFileSync(path.join(rootDir, 'bench', 'test.jsonl'), 'utf8')
  .trim()
  .split('\n')
  .map((line) => JSON.parse(line));

const vocab = new FrozenVocabTable();
const trainData = vocab.encodeDataset(trainRows);
const testData = vocab.encodeDataset(testRows);

const baseModel = initTernaryModel(1337);
const baseTest = evaluateTernaryAddSub(baseModel, testData, testRows);

const trained = trainSigmaDeltaTernary(trainData, {
  initSeed: 1337,
  steps: 120,
  populationSize: 64,
  sigma: 0.28,
  lr: 0.14,
  annealNoise: 0.04,
});

const packedBytes = packTernary2Bit(trained.model);
const artifactPath = path.join(here, 'model.tbin');
fs.writeFileSync(artifactPath, packedBytes);
const reloaded = unpackTernary2Bit(fs.readFileSync(artifactPath));

const finalTrain = evaluateTernaryAddSub(reloaded, trainData);
const finalTest = evaluateTernaryAddSub(reloaded, testData, testRows);

const novelRows = testRows.map((row, idx) => ({
  ...row,
  text: row.text
    .replace(/\b(client|workers|packages|cmd|internal|migrations|guides|infra)\b/g, `unseen_dir_${idx}`)
    .replace(/\b(accounts|events|ledger|audits|keys)\b/g, `unseen_tbl_${idx}`),
}));
const novelData = vocab.encodeDataset(novelRows);
const novelTest = evaluateTernaryAddSub(reloaded, novelData);

const plan = compileAddSubPlan(reloaded);
const hidden = new Float32Array(TERNARY_HIDDEN);
const logits = new Float32Array(4);
const benchRepeats = 250;
const t0 = performance.now();
for (let rep = 0; rep < benchRepeats; rep += 1) {
  for (let n = 0; n < testData.count; n += 1) {
    inferAddSubOnly(plan, testData.features[n], hidden, logits);
  }
}
const ternaryInferMs = performance.now() - t0;
const ternaryCmdsPerSec = Math.round((benchRepeats * testData.count * 1000) / Math.max(0.01, ternaryInferMs));

const fp32Data = encodeDataset(testRows);
const fp32Weights = initWeights(1337);
const t1 = performance.now();
for (let rep = 0; rep < benchRepeats; rep += 1) {
  evaluateBase(fp32Weights, fp32Data);
}
const fp32InferMs = performance.now() - t1;
const fp32CmdsPerSec = Math.round((benchRepeats * testData.count * 1000) / Math.max(0.01, fp32InferMs));

const deltaPts = Number(((finalTest.accuracy - baseTest.accuracy) * 100).toFixed(2));
const passed = finalTest.accuracy >= baseTest.accuracy + 0.5 && packedBytes.byteLength === TERNARY_PACKED_BYTES;

const results = {
  experiment: '03-frozen-ternary',
  recorded_at: new Date().toISOString(),
  algorithm: 'Frozen 512-bit binary vocab (arXiv 2610.22428v1) + Sigma-Delta ternary LOO-ROLL (arXiv 2610.22621v2, zero backprop)',
  model: {
    arch: `${CODE_BITS}->${TERNARY_HIDDEN}->4 Ternary {-1, 0, +1}`,
    trainable_vocab_params: 0,
    ternary_weight_count: TERNARY_WEIGHT_COUNT,
    packed_2bit_bytes: packedBytes.byteLength,
    fp32_equivalent_bytes: TERNARY_WEIGHT_COUNT * 4,
    compression_vs_fp32_same_arch_x: Number(((TERNARY_WEIGHT_COUNT * 4) / packedBytes.byteLength).toFixed(1)),
    compression_vs_01_fp32_x: Number(((PARAM_COUNT * 4) / packedBytes.byteLength).toFixed(1)),
    frozen_vocab_entries: vocab.cache.size,
    frozen_vocab_bytes: vocab.tableBytes(),
    weight_sparsity: finalTest.sparsity,
  },
  base: {
    test_loss: Number(baseTest.loss.toFixed(6)),
    test_acc: Number(baseTest.accuracy.toFixed(4)),
  },
  ternary_sigma_delta: {
    steps: 120,
    population_size: 64,
    total_evals: trained.totalEvals,
    wall_ms: trained.wallMs,
    train_loss: Number(finalTrain.loss.toFixed(6)),
    train_acc: Number(finalTrain.accuracy.toFixed(4)),
    test_loss: Number(finalTest.loss.toFixed(6)),
    test_acc: Number(finalTest.accuracy.toFixed(4)),
    test_delta_pts: deltaPts,
    test_per_class: finalTest.perClass,
    test_adversarial_safe_read: finalTest.adversarialSafeRead,
    unseen_vocab_test_acc: Number(novelTest.accuracy.toFixed(4)),
    unseen_vocab_drop_pts: Number(((finalTest.accuracy - novelTest.accuracy) * 100).toFixed(2)),
    history: trained.history,
  },
  cpu_inference_benchmark: {
    samples_evaluated: benchRepeats * testData.count,
    ternary_add_sub_only_cmds_per_sec: ternaryCmdsPerSec,
    fp32_matmul_cmds_per_sec: fp32CmdsPerSec,
    speedup_vs_fp32_x: Number((ternaryCmdsPerSec / Math.max(1, fp32CmdsPerSec)).toFixed(2)),
    multiplications_in_linear_layers: 0,
  },
  verdict: passed ? 'PASS' : 'KILL',
};

fs.writeFileSync(path.join(here, 'results.json'), JSON.stringify(results, null, 2) + '\n', 'utf8');
console.log(JSON.stringify(results, null, 2));
