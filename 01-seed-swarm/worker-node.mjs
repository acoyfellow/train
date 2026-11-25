import fs from 'node:fs';
import {
  applyStepLedger,
  encodeDataset,
  evaluatePerturbed,
  initWeights,
  packWeightsBase64,
  unpackWeightsBase64,
} from './model.mjs';

const [, , baseUrl, runId, workerId, trainPath, initSeedRaw, batchSizeRaw] = process.argv;
const initSeed = Number(initSeedRaw);
const batchSize = Number(batchSizeRaw);

const trainRows = fs
  .readFileSync(trainPath, 'utf8')
  .trim()
  .split('\n')
  .map((line) => JSON.parse(line));
const dataset = encodeDataset(trainRows);
let weights = initWeights(initSeed);

let appliedStep = 0;
let evalCount = 0;
let replayedSteps = 0;
let loadedCheckpointStep = 0;
let uploadedCheckpoints = 0;

async function postJson(action, payload) {
  const res = await fetch(`${baseUrl}/swarm/${runId}/${action}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`${action} failed: ${res.status} ${await res.text()}`);
  }
  return res.json();
}

async function getJson(action) {
  const res = await fetch(`${baseUrl}/swarm/${runId}/${action}`);
  if (!res.ok) {
    throw new Error(`${action} failed: ${res.status} ${await res.text()}`);
  }
  return res.json();
}

while (true) {
  const claim = await postJson('claim', {
    workerId,
    sinceStep: appliedStep,
    batchSize,
  });
  if (claim.needCheckpoint) {
    const ckpt = await getJson('checkpoint/latest');
    if (ckpt.weightsBase64 !== null && ckpt.step > appliedStep) {
      weights = unpackWeightsBase64(ckpt.weightsBase64);
      appliedStep = ckpt.step;
      loadedCheckpointStep = ckpt.step;
    }
    continue;
  }
  for (const update of claim.updates) {
    if (update.step === appliedStep) {
      applyStepLedger(weights, update);
      appliedStep += 1;
      replayedSteps += 1;
    }
  }
  if (claim.needCheckpointUpload && appliedStep === claim.step) {
    await postJson('checkpoint', {
      step: appliedStep,
      weightsBase64: packWeightsBase64(weights),
    });
    uploadedCheckpoints += 1;
  }
  if (claim.done) break;
  if (claim.seeds.length === 0) {
    await new Promise((r) => setTimeout(r, 5));
    continue;
  }
  const results = [];
  for (const seed of claim.seeds) {
    const score = evaluatePerturbed(weights, dataset, seed, claim.sigma);
    evalCount += 1;
    results.push({ seed, reward: score.reward });
  }
  await postJson('report', {
    workerId,
    step: claim.step,
    results,
  });
}

process.stdout.write(
  JSON.stringify({
    workerId,
    evalCount,
    appliedStep,
    replayedSteps,
    loadedCheckpointStep,
    uploadedCheckpoints,
  }) + '\n',
);
