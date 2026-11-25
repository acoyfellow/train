import {
  applyStepLedger,
  encodeDataset,
  evaluatePerturbed,
  initWeights,
  sampleRank1,
} from '/assets/model.mjs';
import { createWebGpuEvaluator } from '/wgsl-kernel.mjs';

const qs = new URLSearchParams(location.search);
const mode = qs.get('mode') ?? 'swarm';
const runId = qs.get('run') ?? 'default';
const workerId = qs.get('worker') ?? 'tab-0';
const initSeed = Number(qs.get('initSeed') ?? '1337');
const batchSize = Number(qs.get('batch') ?? '16');

async function postJson(action, payload) {
  const res = await fetch(`/swarm/${runId}/${action}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`${action} failed: ${res.status} ${await res.text()}`);
  }
  return res.json();
}

async function run() {
  const trainText = await (await fetch('/assets/train.jsonl')).text();
  const trainRows = trainText
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
  const dataset = encodeDataset(trainRows);
  const weights = initWeights(initSeed);
  const gpu = await createWebGpuEvaluator(dataset);
  gpu.syncWeights(weights);

  if (mode === 'parity') {
    const testSeeds = [1001, 2002, 3003, 4004, 5005, 6006, 7007, 8008];
    const sigma = 0.04;
    const gpuRewards = await gpu.evalBatch(testSeeds, sigma, sampleRank1);
    const cpuRewards = testSeeds.map((s) => evaluatePerturbed(weights, dataset, s, sigma).reward);
    let maxAbsDiff = 0;
    for (let i = 0; i < testSeeds.length; i += 1) {
      const d = Math.abs(gpuRewards[i] - cpuRewards[i]);
      if (d > maxAbsDiff) maxAbsDiff = d;
    }
    window.__result = {
      mode: 'parity',
      adapterInfo: gpu.adapterInfo,
      seeds: testSeeds.length,
      maxAbsDiff,
      gpuRewards,
      cpuRewards,
    };
    document.body.textContent = JSON.stringify(window.__result);
    return;
  }

  let appliedStep = 0;
  let evalCount = 0;
  let gpuDispatches = 0;
  const startedAt = performance.now();

  while (true) {
    const claim = await postJson('claim', {
      workerId,
      sinceStep: appliedStep,
      batchSize,
    });
    let weightsChanged = false;
    for (const update of claim.updates) {
      if (update.step === appliedStep) {
        applyStepLedger(weights, update);
        appliedStep += 1;
        weightsChanged = true;
      }
    }
    if (weightsChanged) {
      gpu.syncWeights(weights);
    }
    if (claim.done) break;
    if (claim.seeds.length === 0) {
      await new Promise((r) => setTimeout(r, 5));
      continue;
    }
    const rewards = await gpu.evalBatch(claim.seeds, claim.sigma, sampleRank1);
    gpuDispatches += 1;
    evalCount += claim.seeds.length;
    const results = claim.seeds.map((seed, idx) => ({ seed, reward: rewards[idx] }));
    await postJson('report', {
      workerId,
      step: claim.step,
      results,
    });
  }

  window.__result = {
    mode: 'swarm',
    workerId,
    adapterInfo: gpu.adapterInfo,
    appliedStep,
    evalCount,
    gpuDispatches,
    wallMs: Math.round(performance.now() - startedAt),
  };
  document.body.textContent = JSON.stringify(window.__result);
}

run().catch((err) => {
  window.__result = { error: String(err) };
  document.body.textContent = String(err);
});
