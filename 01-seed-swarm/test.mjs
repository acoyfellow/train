import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  applyRank1Update,
  applyStepLedger,
  cloneWeights,
  encodeDataset,
  evaluateBase,
  evaluatePerturbed,
  initWeights,
  replayLedger,
} from './model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const trainPath = path.join(here, '..', 'bench', 'train.jsonl');
const rows = fs
  .readFileSync(trainPath, 'utf8')
  .trim()
  .split('\n')
  .slice(0, 32)
  .map((line) => JSON.parse(line));
const dataset = encodeDataset(rows);

const base = initWeights(1337);
const explicit = cloneWeights(base);
applyRank1Update(explicit, 99991, 0.08);
const fastEval = evaluatePerturbed(base, dataset, 99991, 0.08);
const explicitEval = evaluateBase(explicit, dataset);
assert.ok(
  Math.abs(fastEval.loss - explicitEval.loss) < 1e-5,
  `rank1 forward mismatch: ${fastEval.loss} vs ${explicitEval.loss}`,
);
assert.equal(fastEval.accuracy, explicitEval.accuracy);

const fakeLedger = [
  {
    step: 0,
    entries: [
      [1001, 0.0021],
      [1002, -0.0019],
    ],
  },
  {
    step: 1,
    entries: [
      [2001, 0.0015],
      [2002, -0.0014],
    ],
  },
];
const replayed = replayLedger(1337, fakeLedger);
const incremental = initWeights(1337);
for (const stepUpdate of fakeLedger) {
  applyStepLedger(incremental, stepUpdate);
}
for (let i = 0; i < replayed.w1.length; i += 1) {
  assert.equal(replayed.w1[i], incremental.w1[i]);
}
for (let i = 0; i < replayed.w2.length; i += 1) {
  assert.equal(replayed.w2[i], incremental.w2[i]);
}

const forbidden = /\b(backward|autograd|torch|tensorflow|jax\.grad|computeGrad)\b/i;
const files = ['model.mjs', 'worker-node.mjs', 'run.mjs', path.join('worker', 'index.mjs')];
for (const rel of files) {
  const full = path.join(here, rel);
  if (!fs.existsSync(full)) continue;
  const src = fs.readFileSync(full, 'utf8');
  assert.equal(forbidden.test(src), false, `forbidden gradient routine in ${rel}`);
}

console.log('01-seed-swarm unit tests passed: rank1 identity, seed-replay determinism, zero-backprop audit');
