import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  encodeDataset,
  evaluateBase,
  evaluateDetailed,
  evaluatePerturbed,
  HIDDEN_DIM,
  INPUT_DIM,
  initWeights,
  NUM_CLASSES,
  PARAM_COUNT,
  replayLedger,
} from './model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.join(here, '..');
const trainPath = path.join(rootDir, 'bench', 'train.jsonl');
const testPath = path.join(rootDir, 'bench', 'test.jsonl');
const workerDir = path.join(here, 'worker');
const workerNodePath = path.join(here, 'worker-node.mjs');
const PORT = 8797;
const INSPECTOR_PORT = 9241;
const BASE_URL = `http://127.0.0.1:${PORT}`;

function readJsonl(filePath) {
  return fs
    .readFileSync(filePath, 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
}

async function waitForHealth(timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${BASE_URL}/health`);
      if (res.ok) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error('wrangler dev did not become healthy in time');
}

function startWrangler() {
  const proc = spawn(
    'wrangler',
    [
      'dev',
      '-c',
      'wrangler.jsonc',
      '--port',
      String(PORT),
      '--inspector-port',
      String(INSPECTOR_PORT),
      '--local',
    ],
    {
      cwd: workerDir,
      stdio: ['ignore', 'pipe', 'pipe'],
    },
  );
  let stderr = '';
  proc.stderr.on('data', (chunk) => {
    stderr += chunk.toString();
  });
  return { proc, getStderr: () => stderr };
}

function spawnWorkerProcess(runId, workerId, initSeed, batchSize) {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      process.execPath,
      [workerNodePath, BASE_URL, runId, workerId, trainPath, String(initSeed), String(batchSize)],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let out = '';
    let err = '';
    proc.stdout.on('data', (c) => {
      out += c.toString();
    });
    proc.stderr.on('data', (c) => {
      err += c.toString();
    });
    proc.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`worker ${workerId} exited ${code}: ${err}`));
      } else {
        resolve(JSON.parse(out.trim()));
      }
    });
  });
}

async function runSwarm({ runId, numWorkers, initSeed, baseSeed, populationSize, totalSteps, sigma, lr, batchSize }) {
  const initRes = await fetch(`${BASE_URL}/swarm/${runId}/init`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ initSeed, baseSeed, populationSize, totalSteps, sigma, lr }),
  });
  if (!initRes.ok) {
    throw new Error(`init failed: ${initRes.status} ${await initRes.text()}`);
  }
  const startedAt = Date.now();
  const workerPromises = [];
  for (let i = 0; i < numWorkers; i += 1) {
    workerPromises.push(spawnWorkerProcess(runId, `w${i}`, initSeed, batchSize));
  }
  const workerReceipts = await Promise.all(workerPromises);
  const wallMs = Date.now() - startedAt;
  const statusRes = await fetch(`${BASE_URL}/swarm/${runId}/status`);
  const status = await statusRes.json();
  return { wallMs, workerReceipts, status };
}

function runRandomSearchBaseline(baseWeights, trainData, testData, totalEvals, sigma) {
  let bestTrainReward = -Infinity;
  let bestSeed = 0;
  const startedAt = Date.now();
  for (let i = 0; i < totalEvals; i += 1) {
    const seed = (700000 + i * 2654435761) >>> 0;
    const score = evaluatePerturbed(baseWeights, trainData, seed, sigma);
    if (score.reward > bestTrainReward) {
      bestTrainReward = score.reward;
      bestSeed = seed;
    }
  }
  const wallMs = Date.now() - startedAt;
  const bestTrain = evaluatePerturbed(baseWeights, trainData, bestSeed, sigma);
  const bestTest = evaluatePerturbed(baseWeights, testData, bestSeed, sigma);
  return {
    total_evals: totalEvals,
    best_seed: bestSeed,
    train_loss: Number(bestTrain.loss.toFixed(6)),
    train_acc: Number(bestTrain.accuracy.toFixed(4)),
    test_loss: Number(bestTest.loss.toFixed(6)),
    test_acc: Number(bestTest.accuracy.toFixed(4)),
    wall_ms: wallMs,
  };
}

async function main() {
  const trainRows = readJsonl(trainPath);
  const testRows = readJsonl(testPath);
  const trainData = encodeDataset(trainRows);
  const testData = encodeDataset(testRows);
  const initSeed = 1337;
  const baseWeights = initWeights(initSeed);
  const baseTrain = evaluateBase(baseWeights, trainData);
  const baseTest = evaluateBase(baseWeights, testData);

  const populationSize = 64;
  const totalSteps = 120;
  const sigma = 0.04;
  const lr = 0.0025;

  const randomSearch = runRandomSearchBaseline(
    baseWeights,
    trainData,
    testData,
    populationSize * totalSteps,
    sigma,
  );

  const wrangler = startWrangler();
  try {
    await waitForHealth();
    const mainRun = await runSwarm({
      runId: `main-${Date.now()}`,
      numWorkers: 8,
      initSeed,
      baseSeed: 424242,
      populationSize,
      totalSteps,
      sigma,
      lr,
      batchSize: 8,
    });
    const finalWeights = replayLedger(initSeed, mainRun.status.ledger);
    const finalTrain = evaluateBase(finalWeights, trainData);
    const finalTest = evaluateDetailed(finalWeights, testData, testRows);
    const totalWireBytes = mainRun.status.totalBytesIn + mainRun.status.totalBytesOut;
    const wireBytesPerStep = Math.round(totalWireBytes / totalSteps);
    const rawWeightBytes = PARAM_COUNT * 4;

    const scalingSteps = 24;
    const scaling = [];
    for (const numWorkers of [1, 4, 8]) {
      const batchSize = Math.max(4, Math.floor(populationSize / numWorkers));
      const scaleRun = await runSwarm({
        runId: `scale-${numWorkers}-${Date.now()}`,
        numWorkers,
        initSeed,
        baseSeed: 909090,
        populationSize,
        totalSteps: scalingSteps,
        sigma,
        lr,
        batchSize,
      });
      const evals = scaleRun.status.totalReports;
      scaling.push({
        workers: numWorkers,
        steps: scalingSteps,
        evals,
        wall_ms: scaleRun.wallMs,
        evals_per_sec: Number(((evals * 1000) / Math.max(1, scaleRun.wallMs)).toFixed(1)),
        wire_bytes_total: scaleRun.status.totalBytesIn + scaleRun.status.totalBytesOut,
      });
    }
    const singleMs = scaling[0].wall_ms;
    for (const row of scaling) {
      row.speedup_vs_1 = Number((singleMs / Math.max(1, row.wall_ms)).toFixed(2));
    }

    const deltaPts = Number(((finalTest.accuracy - baseTest.accuracy) * 100).toFixed(2));
    const passed =
      finalTest.accuracy >= baseTest.accuracy + 0.15 &&
      finalTest.accuracy > randomSearch.test_acc;

    const results = {
      experiment: '01-seed-swarm',
      recorded_at: new Date().toISOString(),
      coordinator: 'Cloudflare Worker + Durable Object (local wrangler dev SQLite)',
      algorithm: 'LOO-ROLL rank-1 Evolution Strategies + ZOCheck seed-replay (zero backprop)',
      model: {
        arch: `${INPUT_DIM}->${HIDDEN_DIM}->${NUM_CLASSES} MLP`,
        param_count: PARAM_COUNT,
        float32_weight_bytes: rawWeightBytes,
      },
      hyperparams: {
        init_seed: initSeed,
        population_size: populationSize,
        total_steps: totalSteps,
        sigma,
        lr,
        workers: 8,
      },
      base: {
        train_loss: Number(baseTrain.loss.toFixed(6)),
        train_acc: Number(baseTrain.accuracy.toFixed(4)),
        test_loss: Number(baseTest.loss.toFixed(6)),
        test_acc: Number(baseTest.accuracy.toFixed(4)),
      },
      random_search: randomSearch,
      loo_roll: {
        train_loss: Number(finalTrain.loss.toFixed(6)),
        train_acc: Number(finalTrain.accuracy.toFixed(4)),
        test_loss: Number(finalTest.loss.toFixed(6)),
        test_acc: Number(finalTest.accuracy.toFixed(4)),
        test_per_class: finalTest.perClass,
        test_adversarial_safe_read: finalTest.adversarialSafeRead,
        test_delta_pts: deltaPts,
        wall_ms: mainRun.wallMs,
        total_evals: mainRun.status.totalReports,
        wire_bytes_in: mainRun.status.totalBytesIn,
        wire_bytes_out: mainRun.status.totalBytesOut,
        wire_bytes_total: totalWireBytes,
        wire_bytes_per_step: wireBytesPerStep,
        raw_full_sync_bytes_per_step: rawWeightBytes * 8 * 2,
        bandwidth_reduction_x: Number(((rawWeightBytes * 8 * 2) / Math.max(1, wireBytesPerStep)).toFixed(1)),
        history_sample: mainRun.status.history.filter(
          (item) => item.step === 0 || (item.step + 1) % 20 === 0,
        ),
      },
      scaling,
      verdict: passed ? 'PASS' : 'KILL',
    };

    const outPath = path.join(here, 'results.json');
    fs.writeFileSync(outPath, JSON.stringify(results, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify({
      verdict: results.verdict,
      base_test_acc: results.base.test_acc,
      random_test_acc: results.random_search.test_acc,
      loo_roll_test_acc: results.loo_roll.test_acc,
      test_delta_pts: results.loo_roll.test_delta_pts,
      wall_ms: results.loo_roll.wall_ms,
      wire_bytes_per_step: results.loo_roll.wire_bytes_per_step,
      bandwidth_reduction_x: results.loo_roll.bandwidth_reduction_x,
      scaling: results.scaling,
    }, null, 2));
  } finally {
    wrangler.proc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
