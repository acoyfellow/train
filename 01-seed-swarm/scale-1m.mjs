import fs from 'node:fs';
import { encodeDataset, INPUT_DIM, mulberry32, NUM_CLASSES, randn } from './model.mjs';

export const H1_1M = 1024;
export const H2_1M = 768;
export const PARAM_COUNT_1M =
  INPUT_DIM * H1_1M + H1_1M + H1_1M * H2_1M + H2_1M + H2_1M * NUM_CLASSES + NUM_CLASSES;

function initWeights1M(seed) {
  const rng = mulberry32(seed);
  const w1 = new Float32Array(H1_1M * INPUT_DIM);
  const b1 = new Float32Array(H1_1M);
  const w2 = new Float32Array(H2_1M * H1_1M);
  const b2 = new Float32Array(H2_1M);
  const w3 = new Float32Array(NUM_CLASSES * H2_1M);
  const b3 = new Float32Array(NUM_CLASSES);
  const s1 = Math.sqrt(2.0 / INPUT_DIM);
  const s2 = Math.sqrt(2.0 / H1_1M);
  const s3 = Math.sqrt(2.0 / H2_1M);
  for (let i = 0; i < w1.length; i += 1) w1[i] = randn(rng) * s1;
  for (let i = 0; i < w2.length; i += 1) w2[i] = randn(rng) * s2;
  for (let i = 0; i < w3.length; i += 1) w3[i] = randn(rng) * s3;
  return { w1, b1, w2, b2, w3, b3 };
}

function sampleRank1Large(seed) {
  const rng = mulberry32(seed);
  const fill = (n) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i += 1) a[i] = randn(rng);
    return a;
  };
  return {
    u1: fill(H1_1M),
    v1: fill(INPUT_DIM),
    u2: fill(H2_1M),
    v2: fill(H1_1M),
    u3: fill(NUM_CLASSES),
    v3: fill(H2_1M),
  };
}

function applyStep1M(weights, stepUpdate) {
  const { w1, w2, w3 } = weights;
  for (const [seed, scale] of stepUpdate.entries) {
    const p = sampleRank1Large(seed);
    for (let r = 0; r < H1_1M; r += 1) {
      const su = scale * p.u1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) w1[base + c] += su * p.v1[c];
    }
    for (let r = 0; r < H2_1M; r += 1) {
      const su = scale * p.u2[r];
      const base = r * H1_1M;
      for (let c = 0; c < H1_1M; c += 1) w2[base + c] += su * p.v2[c];
    }
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      const su = scale * p.u3[r];
      const base = r * H2_1M;
      for (let c = 0; c < H2_1M; c += 1) w3[base + c] += su * p.v3[c];
    }
  }
}

function evalPerturbed1M(weights, dataset, seed, sigma) {
  const p = sampleRank1Large(seed);
  const { w1, b1, w2, b2, w3, b3 } = weights;
  const h1 = new Float32Array(H1_1M);
  const h2 = new Float32Array(H2_1M);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    let v1x = 0;
    for (let c = 0; c < INPUT_DIM; c += 1) v1x += p.v1[c] * x[c];
    const s1 = sigma * v1x;
    for (let r = 0; r < H1_1M; r += 1) {
      let acc = b1[r] + s1 * p.u1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) acc += w1[base + c] * x[c];
      h1[r] = acc > 0 ? acc : 0;
    }
    let v2h = 0;
    for (let c = 0; c < H1_1M; c += 1) v2h += p.v2[c] * h1[c];
    const s2 = sigma * v2h;
    for (let r = 0; r < H2_1M; r += 1) {
      let acc = b2[r] + s2 * p.u2[r];
      const base = r * H1_1M;
      for (let c = 0; c < H1_1M; c += 1) acc += w2[base + c] * h1[c];
      h2[r] = acc > 0 ? acc : 0;
    }
    let v3h = 0;
    for (let c = 0; c < H2_1M; c += 1) v3h += p.v3[c] * h2[c];
    const s3 = sigma * v3h;
    let maxLogit = -Infinity;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = b3[r] + s3 * p.u3[r];
      const base = r * H2_1M;
      for (let c = 0; c < H2_1M; c += 1) acc += w3[base + c] * h2[c];
      logits[r] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) sumExp += Math.exp(logits[r] - maxLogit);
    totalLoss += -(logits[dataset.labels[n]] - maxLogit - Math.log(sumExp));
  }
  return -(totalLoss / dataset.count);
}

if (process.argv[2] === '--worker') {
  const [, , , baseUrl, runId, workerId, trainPath, initSeedRaw, batchSizeRaw] = process.argv;
  const rows = fs
    .readFileSync(trainPath, 'utf8')
    .trim()
    .split('\n')
    .slice(0, 16)
    .map((line) => JSON.parse(line));
  const dataset = encodeDataset(rows);
  const weights = initWeights1M(Number(initSeedRaw));
  let appliedStep = 0;
  let evalCount = 0;
  const postJson = async (action, payload) => {
    const res = await fetch(`${baseUrl}/swarm/${runId}/${action}`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`${action} failed: ${res.status}`);
    return res.json();
  };
  while (true) {
    const claim = await postJson('claim', {
      workerId,
      sinceStep: appliedStep,
      batchSize: Number(batchSizeRaw),
    });
    for (const update of claim.updates) {
      if (update.step === appliedStep) {
        applyStep1M(weights, update);
        appliedStep += 1;
      }
    }
    if (claim.done) break;
    if (claim.seeds.length === 0) {
      await new Promise((r) => setTimeout(r, 10));
      continue;
    }
    const results = claim.seeds.map((seed) => {
      evalCount += 1;
      return { seed, reward: evalPerturbed1M(weights, dataset, seed, claim.sigma) };
    });
    await postJson('report', { workerId, step: claim.step, results });
  }
  process.stdout.write(JSON.stringify({ workerId, evalCount, appliedStep }) + '\n');
}
