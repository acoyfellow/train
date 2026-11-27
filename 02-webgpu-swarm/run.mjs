import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const playwrightPath = process.env.PLAYWRIGHT_PATH || 'playwright-core';
const { chromium } = await import(playwrightPath);
import {
  encodeDataset,
  evaluateBase,
  evaluateDetailed,
  HIDDEN_DIM,
  INPUT_DIM,
  initWeights,
  NUM_CLASSES,
  PARAM_COUNT,
  replayLedger,
} from '../01-seed-swarm/model.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.join(here, '..');
const trainPath = path.join(rootDir, 'bench', 'train.jsonl');
const testPath = path.join(rootDir, 'bench', 'test.jsonl');
const modelPath = path.join(rootDir, '01-seed-swarm', 'model.mjs');
const cpuWorkerPath = path.join(rootDir, '01-seed-swarm', 'worker-node.mjs');
const workerDir = path.join(here, 'worker');
const PORT = 8798;
const INSPECTOR_PORT = 9242;
const BASE_URL = `http://localhost:${PORT}`;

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
  throw new Error('wrangler dev (02-webgpu-swarm) did not become healthy');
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

async function uploadSharedAssets() {
  const modelSrc = fs.readFileSync(modelPath, 'utf8');
  const trainSrc = fs.readFileSync(trainPath, 'utf8');
  const put = async (name, contentType, body) => {
    const res = await fetch(`${BASE_URL}/assets/${name}`, {
      method: 'PUT',
      headers: { 'content-type': contentType },
      body,
    });
    if (!res.ok) throw new Error(`upload ${name} failed: ${res.status}`);
  };
  await put('model.mjs', 'application/javascript; charset=utf-8', modelSrc);
  await put('train.jsonl', 'text/plain; charset=utf-8', trainSrc);
}

async function initRun(runId, cfg) {
  const res = await fetch(`${BASE_URL}/swarm/${runId}/init`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(cfg),
  });
  if (!res.ok) throw new Error(`init failed: ${res.status} ${await res.text()}`);
}

async function runTab(context, query) {
  const page = await context.newPage();
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(String(err)));
  await page.goto(`${BASE_URL}/train?${query}`);
  await page.waitForFunction(() => window.__result !== undefined, null, { timeout: 90000 });
  const result = await page.evaluate(() => window.__result);
  await page.close();
  if (result.error) {
    throw new Error(`tab error: ${result.error}`);
  }
  if (pageErrors.length > 0) {
    throw new Error(`page errors: ${pageErrors.join('; ')}`);
  }
  return result;
}

function runCpuWorker(runId, workerId, initSeed, batchSize) {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      process.execPath,
      [cpuWorkerPath, BASE_URL, runId, workerId, trainPath, String(initSeed), String(batchSize)],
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
      if (code !== 0) reject(new Error(`cpu worker failed ${code}: ${err}`));
      else resolve(JSON.parse(out.trim()));
    });
  });
}

async function runWebGpuSwarm(browser, { runId, numTabs, initSeed, baseSeed, populationSize, totalSteps, sigma, lr, batchSize }) {
  await initRun(runId, { initSeed, baseSeed, populationSize, totalSteps, sigma, lr });
  const context = await browser.newContext();
  const startedAt = Date.now();
  const promises = [];
  for (let i = 0; i < numTabs; i += 1) {
    const q = `mode=swarm&run=${encodeURIComponent(runId)}&worker=tab-${i}&initSeed=${initSeed}&batch=${batchSize}`;
    promises.push(runTab(context, q));
  }
  const tabReceipts = await Promise.all(promises);
  const wallMs = Date.now() - startedAt;
  await context.close();
  const status = await (await fetch(`${BASE_URL}/swarm/${runId}/status`)).json();
  return { wallMs, tabReceipts, status };
}

async function runHeterogeneousSwarm(browser, { initSeed, sigma, lr }) {
  const runId = `hetero-${Date.now()}`;
  const totalSteps = 24;
  const populationSize = 64;
  await initRun(runId, { initSeed, baseSeed: 616161, populationSize, totalSteps, sigma, lr });
  const context = await browser.newContext();
  const startedAt = Date.now();
  const tasks = [
    runTab(context, `mode=swarm&run=${encodeURIComponent(runId)}&worker=gpu-tab-0&initSeed=${initSeed}&batch=16`),
    runTab(context, `mode=swarm&run=${encodeURIComponent(runId)}&worker=gpu-tab-1&initSeed=${initSeed}&batch=16`),
    runCpuWorker(runId, 'cpu-node-0', initSeed, 8),
    runCpuWorker(runId, 'cpu-node-1', initSeed, 8),
  ];
  const receipts = await Promise.all(tasks);
  const wallMs = Date.now() - startedAt;
  await context.close();
  const status = await (await fetch(`${BASE_URL}/swarm/${runId}/status`)).json();
  const gpuEvals = receipts[0].evalCount + receipts[1].evalCount;
  const cpuEvals = receipts[2].evalCount + receipts[3].evalCount;
  return {
    steps: totalSteps,
    total_reports: status.totalReports,
    expected_reports: totalSteps * populationSize,
    gpu_tab_evals: gpuEvals,
    cpu_node_evals: cpuEvals,
    wall_ms: wallMs,
    passed: status.done && status.totalReports === totalSteps * populationSize && gpuEvals > 0 && cpuEvals > 0,
  };
}

async function main() {
  const trainRows = readJsonl(trainPath);
  const testRows = readJsonl(testPath);
  const trainData = encodeDataset(trainRows);
  const testData = encodeDataset(testRows);
  const initSeed = 1337;
  const baseWeights = initWeights(initSeed);
  const baseTest = evaluateBase(baseWeights, testData);

  const populationSize = 64;
  const totalSteps = 120;
  const sigma = 0.04;
  const lr = 0.0025;

  const wrangler = startWrangler();
  let browser = null;
  try {
    await waitForHealth();
    await uploadSharedAssets();
    browser = await chromium.launch({
      headless: true,
      channel: 'chrome',
      args: ['--enable-unsafe-webgpu'],
    });

    const parityCtx = await browser.newContext();
    const parity = await runTab(parityCtx, `mode=parity&initSeed=${initSeed}`);
    await parityCtx.close();

    const mainRun = await runWebGpuSwarm(browser, {
      runId: `webgpu-main-${Date.now()}`,
      numTabs: 4,
      initSeed,
      baseSeed: 424242,
      populationSize,
      totalSteps,
      sigma,
      lr,
      batchSize: 16,
    });
    const finalWeights = replayLedger(initSeed, mainRun.status.ledger);
    const finalTrain = evaluateBase(finalWeights, trainData);
    const finalTest = evaluateDetailed(finalWeights, testData, testRows);
    const totalWireBytes = mainRun.status.totalBytesIn + mainRun.status.totalBytesOut;
    const wireBytesPerStep = Math.round(totalWireBytes / totalSteps);
    const rawWeightBytes = PARAM_COUNT * 4;

    const scalingSteps = 24;
    const scaling = [];
    for (const [numTabs, batchSize] of [
      [1, 64],
      [4, 16],
    ]) {
      const scaleRun = await runWebGpuSwarm(browser, {
        runId: `webgpu-scale-${numTabs}-${Date.now()}`,
        numTabs,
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
        tabs: numTabs,
        batch_per_dispatch: batchSize,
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

    const heterogeneous = await runHeterogeneousSwarm(browser, { initSeed, sigma, lr });
    const deltaPts = Number(((finalTest.accuracy - baseTest.accuracy) * 100).toFixed(2));
    const passed =
      parity.maxAbsDiff < 1e-4 &&
      finalTest.accuracy >= baseTest.accuracy + 0.5 &&
      heterogeneous.passed;

    const results = {
      experiment: '02-webgpu-swarm',
      recorded_at: new Date().toISOString(),
      coordinator: 'Cloudflare Worker + Durable Object (local wrangler dev SQLite)',
      browser_runtime: 'Headless Chrome WebGPU (WGSL compute shaders, zero backprop)',
      adapter: parity.adapterInfo,
      model: {
        arch: `${INPUT_DIM}->${HIDDEN_DIM}->${NUM_CLASSES} MLP`,
        param_count: PARAM_COUNT,
        float32_weight_bytes: rawWeightBytes,
      },
      parity: {
        seeds_checked: parity.seeds,
        max_abs_loss_diff_vs_cpu: Number(parity.maxAbsDiff.toExponential(3)),
        passed: parity.maxAbsDiff < 1e-4,
      },
      base: {
        test_loss: Number(baseTest.loss.toFixed(6)),
        test_acc: Number(baseTest.accuracy.toFixed(4)),
      },
      webgpu_loo_roll: {
        tabs: 4,
        steps: totalSteps,
        population_size: populationSize,
        total_evals: mainRun.status.totalReports,
        train_loss: Number(finalTrain.loss.toFixed(6)),
        train_acc: Number(finalTrain.accuracy.toFixed(4)),
        test_loss: Number(finalTest.loss.toFixed(6)),
        test_acc: Number(finalTest.accuracy.toFixed(4)),
        test_per_class: finalTest.perClass,
        test_adversarial_safe_read: finalTest.adversarialSafeRead,
        test_delta_pts: deltaPts,
        wall_ms: mainRun.wallMs,
        evals_per_sec: Number(((mainRun.status.totalReports * 1000) / Math.max(1, mainRun.wallMs)).toFixed(1)),
        wire_bytes_total: totalWireBytes,
        wire_bytes_per_step: wireBytesPerStep,
        raw_full_sync_bytes_per_step: rawWeightBytes * 4 * 2,
        bandwidth_reduction_x: Number(((rawWeightBytes * 4 * 2) / Math.max(1, wireBytesPerStep)).toFixed(1)),
        tab_receipts: mainRun.tabReceipts.map((r) => ({
          workerId: r.workerId,
          evalCount: r.evalCount,
          gpuDispatches: r.gpuDispatches,
          wallMs: r.wallMs,
        })),
      },
      scaling,
      heterogeneous_cpu_plus_webgpu: heterogeneous,
      verdict: passed ? 'PASS' : 'KILL',
    };

    fs.writeFileSync(path.join(here, 'results.json'), JSON.stringify(results, null, 2) + '\n', 'utf8');
    console.log(JSON.stringify({
      verdict: results.verdict,
      adapter: results.adapter,
      parity: results.parity,
      webgpu_test_acc: results.webgpu_loo_roll.test_acc,
      test_delta_pts: results.webgpu_loo_roll.test_delta_pts,
      wall_ms: results.webgpu_loo_roll.wall_ms,
      evals_per_sec: results.webgpu_loo_roll.evals_per_sec,
      wire_bytes_per_step: results.webgpu_loo_roll.wire_bytes_per_step,
      scaling: results.scaling,
      heterogeneous: results.heterogeneous_cpu_plus_webgpu,
    }, null, 2));
  } finally {
    if (browser !== null) await browser.close();
    wrangler.proc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
