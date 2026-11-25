import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { CODE_BITS, FrozenVocabTable } from './frozen-vocab.mjs';
import {
  evaluateTernaryAddSub,
  initTernaryModel,
  packTernary2Bit,
  TERNARY_HIDDEN,
  TERNARY_PACKED_BYTES,
  unpackTernary2Bit,
} from './ternary-model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const trainPath = path.join(here, '..', 'bench', 'train.jsonl');
const rows = fs
  .readFileSync(trainPath, 'utf8')
  .trim()
  .split('\n')
  .slice(0, 32)
  .map((line) => JSON.parse(line));

const vocab = new FrozenVocabTable();
const dataset = vocab.encodeDataset(rows);
assert.equal(dataset.features[0].length, CODE_BITS);

const model = initTernaryModel(1337);
for (const arr of [model.w1, model.w2]) {
  for (let i = 0; i < arr.length; i += 1) {
    assert.ok(arr[i] === -1 || arr[i] === 0 || arr[i] === 1, `non-ternary weight ${arr[i]}`);
  }
}

const packed = packTernary2Bit(model);
assert.equal(packed.byteLength, TERNARY_PACKED_BYTES);
const unpacked = unpackTernary2Bit(packed);
for (let i = 0; i < model.w1.length; i += 1) assert.equal(unpacked.w1[i], model.w1[i]);
for (let i = 0; i < model.w2.length; i += 1) assert.equal(unpacked.w2[i], model.w2[i]);

const addSubEval = evaluateTernaryAddSub(model, dataset);
const denseLoss = (() => {
  let total = 0;
  const h = new Float32Array(TERNARY_HIDDEN);
  const l = new Float32Array(4);
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    for (let r = 0; r < TERNARY_HIDDEN; r += 1) {
      let acc = 0;
      const base = r * CODE_BITS;
      for (let c = 0; c < CODE_BITS; c += 1) acc += model.w1[base + c] * x[c];
      const v = acc * 0.3;
      h[r] = v > 0 ? v : 0;
    }
    let maxL = -Infinity;
    for (let r = 0; r < 4; r += 1) {
      let acc = 0;
      const base = r * TERNARY_HIDDEN;
      for (let c = 0; c < TERNARY_HIDDEN; c += 1) acc += model.w2[base + c] * h[c];
      l[r] = acc * 0.45;
      if (l[r] > maxL) maxL = l[r];
    }
    let sumExp = 0;
    for (let r = 0; r < 4; r += 1) sumExp += Math.exp(l[r] - maxL);
    total += -(l[dataset.labels[n]] - maxL - Math.log(sumExp));
  }
  return total / dataset.count;
})();
assert.ok(Math.abs(addSubEval.loss - denseLoss) < 1e-5, `add/sub mismatch: ${addSubEval.loss} vs ${denseLoss}`);

const forbidden = /\b(backward|autograd|torch|tensorflow|jax\.grad|computeGrad)\b/i;
for (const rel of ['frozen-vocab.mjs', 'ternary-model.mjs', 'run.mjs']) {
  const full = path.join(here, rel);
  if (!fs.existsSync(full)) continue;
  const src = fs.readFileSync(full, 'utf8');
  assert.equal(forbidden.test(src), false, `forbidden gradient routine in ${rel}`);
}

console.log(
  `03-frozen-ternary unit tests passed: strict {-1,0,+1}, lossless 2-bit pack (${TERNARY_PACKED_BYTES}B), add/sub parity, zero-backprop audit`,
);
