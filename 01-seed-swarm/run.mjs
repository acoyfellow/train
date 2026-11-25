import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runInt8Benchmark } from './int8-model.mjs';
import {
  applyStepLedger,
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
  unpackWeightsBase64,
} from './model.mjs';
import { H1_1M, H2_1M, PARAM_COUNT_1M } from './scale-1m.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.join(here, '..');
const trainPath = path.join(rootDir, 'bench', 'train.jsonl');
const testPath = path.join(rootDir, 'bench', 'test.jsonl');
const workerDir = path.join(here, 'worker');
const workerNodePath = path.join(here, 'worker-node.mjs');
const scale1mPath = path.join(here, 'scale-1m.mjs');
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
  return { proc };
}

function startWorkerHandle(scriptArgs) {
  const proc = spawn(process.execPath, scriptArgs, { stdio: ['ignore', 'pipe', 'pipe'] });
  let out = '';
  let err = '';
  proc.stdout.on('data', (c) => {
    out += c.toString();
  });
  proc.stderr.on('data', (c) => {
    err += c.toString();
  });
  const done = new Promise((resolve, reject) => {
    proc.on('close', (code, signal) => {
      if (signal === 'SIGKILL') {
        resolve({ killed: true, signal });
      } else if (code !== 0) {
        reject(new Error(`worker exited ${code}: ${err}`));
      } else {
        resolve(JSON.parse(out.trim()));
      }
    });
  });
  return { proc, done };
}

function spawnWorkerProcess(runId, workerId, initSeed, batchSize) {
  return startWorkerHandle([
    workerNodePath,
    BASE_URL,
    runId,
    workerId,
    trainPath,
    String(initSeed),
    String(batchSize),
  ]).done;
}

async function initRun(runId, cfg) {
  const initRes = await fetch(`${BASE_URL}/swarm/${runId}/init`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(cfg),
  });
  if (!initRes.ok) {
    throw new Error(`init failed: ${initRes.status} ${await initRes.text()}`);
  }
}

async function runSwarm({
  runId,
  numWorkers,
  initSeed,
  baseSeed,
  populationSize,
  totalSteps,
  sigma,
  lr,
  batchSize,
  checkpointEvery = 0,
}) {
  await initRun(runId, { initSeed, baseSeed, populationSize, totalSteps, sigma, lr, checkpointEvery });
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

function maxWeightDiff(a, b) {
  let maxDiff = 0;
  for (const key of ['w1', 'b1', 'w2', 'b2']) {
    for (let i = 0; i < a[key].length; i += 1) {
      const d = Math.abs(a[key][i] - b[key][i]);
      if (d > maxDiff) maxDiff = d;
    }
  }
  return maxDiff;
}

async function runFaultToleranceTest(initSeed, sigma, lr) {
  const runId = `ft-${Date.now()}`;
  const totalSteps = 30;
  const populationSize = 64;
  const checkpointEvery = 10;
  await initRun(runId, {
    initSeed,
    baseSeed: 515151,
    populationSize,
    totalSteps,
    sigma,
    lr,
    checkpointEvery,
    leaseMs: 600,
  });
  const startedAt = Date.now();
  const handles = [];
  for (let i = 0; i < 4; i += 1) {
    handles.push(
      startWorkerHandle([workerNodePath, BASE_URL, runId, `w${i}`, trainPath, String(initSeed), '8']),
    );
  }
  let killAtStep = 0;
  while (true) {
    await new Promise((r) => setTimeout(r, 80));
    const st = await (await fetch(`${BASE_URL}/swarm/${runId}/status`)).json();
    if (st.latestCheckpointStep >= 10 || st.done) {
      killAtStep = st.step;
      break;
    }
  }
  handles[2].proc.kill('SIGKILL');
  handles[3].proc.kill('SIGKILL');
  await new Promise((r) => setTimeout(r, 120));
  const rejoins = [
    startWorkerHandle([workerNodePath, BASE_URL, runId, 'w-rejoin-0', trainPath, String(initSeed), '8']),
    startWorkerHandle([workerNodePath, BASE_URL, runId, 'w-rejoin-1', trainPath, String(initSeed), '8']),
  ];
  const initialReceipts = await Promise.all(handles.map((h) => h.done));
  const rejoinReceipts = await Promise.all(rejoins.map((h) => h.done));
  const wallMs = Date.now() - startedAt;
  const status = await (await fetch(`${BASE_URL}/swarm/${runId}/status`)).json();
  const ckpt = await (await fetch(`${BASE_URL}/swarm/${runId}/checkpoint/latest`)).json();
  const fromFull = replayLedger(initSeed, status.ledger);
  const fromCkpt = unpackWeightsBase64(ckpt.weightsBase64);
  for (const item of status.ledger) {
    if (item.step >= ckpt.step) {
      applyStepLedger(fromCkpt, item);
    }
  }
  const diff = maxWeightDiff(fromFull, fromCkpt);
  const maxRejoinLoadedStep = Math.max(...rejoinReceipts.map((r) => r.loadedCheckpointStep ?? 0));
  const minRejoinReplayed = Math.min(...rejoinReceipts.map((r) => r.replayedSteps ?? totalSteps));
  return {
    total_steps: totalSteps,
    checkpoint_every: checkpointEvery,
    killed_workers: 2,
    kill_at_step: killAtStep,
    latest_checkpoint_step: status.latestCheckpointStep,
    rejoin_loaded_checkpoint_step: maxRejoinLoadedStep,
    rejoin_tail_replayed_steps: minRejoinReplayed,
    total_reports: status.totalReports,
    expected_reports: totalSteps * populationSize,
    max_weight_diff_ckpt_vs_full: Number(diff.toExponential(3)),
    wall_ms: wallMs,
    passed:
      status.done &&
      status.totalReports === totalSteps * populationSize &&
      maxRejoinLoadedStep >= 10 &&
      minRejoinReplayed < totalSteps &&
      diff < 1e-6 &&
      initialReceipts[2].killed === true &&
      initialReceipts[3].killed === true,
  };
}

async function run1MScaleTest(initSeed, sigma, lr) {
  const runId = `scale1m-${Date.now()}`;
  const totalSteps = 6;
  const populationSize = 64;
  const numWorkers = 4;
  await initRun(runId, {
    initSeed,
    baseSeed: 818181,
    populationSize,
    totalSteps,
    sigma,
    lr,
    checkpointEvery: 0,
  });
  const startedAt = Date.now();
  const workers = [];
  for (let i = 0; i < numWorkers; i += 1) {
    workers.push(
      startWorkerHandle([
        scale1mPath,
        '--worker',
        BASE_URL,
        runId,
        `w1m-${i}`,
        trainPath,
        String(initSeed),
        '8',
      ]).done,
    );
  }
  await Promise.all(workers);
  const wallMs = Date.now() - startedAt;
  const status = await (await fetch(`${BASE_URL}/swarm/${runId}/status`)).json();
  const wireTotal = status.totalBytesIn + status.totalBytesOut;
  const wirePerStep = Math.round(wireTotal / totalSteps);
  const weightBytes = PARAM_COUNT_1M * 4;
  const naiveFullSyncPerStep = weightBytes * numWorkers * 2;
  return {
    arch: `${INPUT_DIM}->${H1_1M}->${H2_1M}->${NUM_CLASSES} MLP`,
    param_count: PARAM_COUNT_1M,
    float32_weight_bytes: weightBytes,
    workers: numWorkers,
    steps: totalSteps,
    population_size: populationSize,
    total_evals: status.totalReports,
    wall_ms: wallMs,
    wire_bytes_total: wireTotal,
    wire_bytes_per_step: wirePerStep,
    raw_full_sync_bytes_per_step: naiveFullSyncPerStep,
    bandwidth_reduction_x: Number((naiveFullSyncPerStep / Math.max(1, wirePerStep)).toFixed(1)),
  };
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
  const int8Bench = runInt8Benchmark(trainRows, testRows, initSeed, totalSteps, populationSize);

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
      checkpointEvery: 40,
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

    const faultTolerance = await runFaultToleranceTest(initSeed, sigma, lr);
    const scale1m = await run1MScaleTest(initSeed, sigma, lr);

    const deltaPts = Number(((finalTest.accuracy - baseTest.accuracy) * 100).toFixed(2));
    const passed =
      finalTest.accuracy >= baseTest.accuracy + 0.15 &&
      finalTest.accuracy > randomSearch.test_acc &&
      faultTolerance.passed &&
      int8Bench.test_acc >= int8Bench.base_test_acc + 0.15 &&
      scale1m.bandwidth_reduction_x >= 1000;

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
        checkpoint_every: 40,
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
        latest_checkpoint_step: mainRun.status.latestCheckpointStep,
        history_sample: mainRun.status.history.filter(
          (item) => item.step === 0 || (item.step + 1) % 20 === 0,
        ),
      },
      scaling,
      fault_tolerance: faultTolerance,
      int8_egg_c_style: int8Bench,
      scale_1m: scale1m,
      verdict: passed ? 'PASS' : 'KILL',
    };

    const outPath = path.join(here, 'results.json');
    fs.writeFileSync(outPath, JSON.stringify(results, null, 2) + '\n', 'utf8');
    console.log(
      JSON.stringify(
        {
          verdict: results.verdict,
          loo_roll_test_acc: results.loo_roll.test_acc,
          wire_bytes_per_step: results.loo_roll.wire_bytes_per_step,
          fault_tolerance: results.fault_tolerance,
          int8_egg_c_style: results.int8_egg_c_style,
          scale_1m: results.scale_1m,
        },
        null,
        2,
      ),
    );
  } finally {
    wrangler.proc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
