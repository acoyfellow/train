import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const wgslSrc = fs.readFileSync(path.join(here, 'public', 'wgsl-kernel.mjs'), 'utf8');
assert.ok(wgslSrc.includes('fn eval_examples'), 'missing eval_examples WGSL kernel');
assert.ok(wgslSrc.includes('fn reduce_rewards'), 'missing reduce_rewards WGSL kernel');
assert.ok(wgslSrc.includes('navigator.gpu'), 'missing WebGPU API usage');

const forbidden = /\b(backward|autograd|torch|tensorflow|jax\.grad|computeGrad)\b/i;
const files = [
  'run.mjs',
  path.join('worker', 'index.mjs'),
  path.join('public', 'wgsl-kernel.mjs'),
  path.join('public', 'tab-worker.mjs'),
];
for (const rel of files) {
  const src = fs.readFileSync(path.join(here, rel), 'utf8');
  assert.equal(forbidden.test(src), false, `forbidden gradient routine in ${rel}`);
}

console.log('02-webgpu-swarm static & zero-backprop audit passed');
