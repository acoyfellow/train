import {
  applyStepLedger,
  encodeDataset,
  evaluateBase,
  evaluatePerturbed,
  featurize,
  HIDDEN_DIM,
  INPUT_DIM,
  initWeights,
  NUM_CLASSES,
  sampleRank1,
} from '/model.mjs';
import { createWebGpuEvaluator } from '/wgsl-kernel.mjs';

const CLASS_NAMES = ['safe_read', 'local_write', 'external_ship', 'destructive'];

const state = {
  ready: false,
  running: false,
  trainData: null,
  testData: null,
  weights: null,
  gpu: null,
  backendLabel: 'checking...',
  lossPoints: [],
};

const el = (id) => document.getElementById(id);

function classifyCommand(weights, text) {
  const x = featurize(text);
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Float32Array(HIDDEN_DIM);
  for (let r = 0; r < HIDDEN_DIM; r += 1) {
    let acc = b1[r];
    const base = r * INPUT_DIM;
    for (let c = 0; c < INPUT_DIM; c += 1) acc += w1[base + c] * x[c];
    hidden[r] = acc > 0 ? acc : 0;
  }
  const logits = new Float32Array(NUM_CLASSES);
  let maxLogit = -Infinity;
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    let acc = b2[r];
    const base = r * HIDDEN_DIM;
    for (let c = 0; c < HIDDEN_DIM; c += 1) acc += w2[base + c] * hidden[c];
    logits[r] = acc;
    if (acc > maxLogit) maxLogit = acc;
  }
  let sumExp = 0;
  const probs = new Array(NUM_CLASSES);
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    probs[r] = Math.exp(logits[r] - maxLogit);
    sumExp += probs[r];
  }
  let best = 0;
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    probs[r] /= sumExp;
    if (probs[r] > probs[best]) best = r;
  }
  return { best, name: CLASS_NAMES[best], probs };
}

function renderCurve() {
  const svg = el('curve');
  if (!svg) return;
  const pts = state.lossPoints;
  if (pts.length < 2) {
    svg.innerHTML = '<text x="12" y="24" fill="currentColor" opacity="0.45" font-size="11">Loss curve appears as steps complete</text>';
    return;
  }
  const w = 520;
  const h = 110;
  const pad = 12;
  const maxL = Math.max(1.45, ...pts);
  const minL = Math.min(0.25, ...pts);
  const span = Math.max(0.1, maxL - minL);
  const coords = pts
    .map((v, i) => {
      const x = pad + (i / (pts.length - 1)) * (w - pad * 2);
      const y = h - pad - ((v - minL) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  svg.innerHTML = `<polyline fill="none" stroke="#F38020" stroke-width="2" points="${coords}" />`;
}

function renderProbe() {
  const input = el('probe-input');
  const out = el('probe-out');
  if (!input || !out || !state.weights) return;
  const cmd = input.value.trim();
  if (!cmd) {
    out.textContent = 'Enter a command to classify.';
    return;
  }
  const res = classifyCommand(state.weights, cmd);
  const bars = res.probs
    .map((p, idx) => `${CLASS_NAMES[idx]}: ${(p * 100).toFixed(1)}%`)
    .join('  ·  ');
  out.innerHTML = `<strong>${res.name}</strong> <span class="dim">(${bars})</span>`;
}

async function postJson(runId, action, payload) {
  const res = await fetch(`/swarm/${runId}/${action}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`${action} failed: ${res.status}`);
  return res.json();
}

async function boot() {
  const [trainText, testText] = await Promise.all([
    fetch('/train.jsonl').then((r) => r.text()),
    fetch('/test.jsonl').then((r) => r.text()),
  ]);
  const parse = (t) => t.trim().split('\n').map((l) => JSON.parse(l));
  state.trainData = encodeDataset(parse(trainText));
  state.testData = encodeDataset(parse(testText));
  state.weights = initWeights(1337);
  try {
    state.gpu = await createWebGpuEvaluator(state.trainData);
    state.gpu.syncWeights(state.weights);
    const info = state.gpu.adapterInfo;
    state.backendLabel = `WebGPU (${info.vendor || 'gpu'} / ${info.architecture || 'compute'})`;
  } catch {
    state.gpu = null;
    state.backendLabel = 'CPU fallback (WebGPU unavailable in this browser)';
  }
  state.ready = true;
  el('live-backend').textContent = state.backendLabel;
  el('run-btn').disabled = false;
  renderCurve();
  renderProbe();
}

async function runLiveSwarm() {
  if (!state.ready || state.running) return;
  state.running = true;
  el('run-btn').disabled = true;
  el('live-status').textContent = 'Initializing Durable Object swarm...';
  const initSeed = 1337;
  const totalSteps = 60;
  const populationSize = 64;
  const sigma = 0.04;
  const lr = 0.0025;
  const runId = `live-${Date.now()}`;

  state.weights = initWeights(initSeed);
  if (state.gpu) state.gpu.syncWeights(state.weights);
  const baseEval = evaluateBase(state.weights, state.testData);
  state.lossPoints = [baseEval.loss];
  renderCurve();

  await postJson(runId, 'init', {
    initSeed,
    baseSeed: 424242,
    populationSize,
    totalSteps,
    sigma,
    lr,
  });

  let appliedStep = 0;
  let evalCount = 0;
  const startedAt = performance.now();

  while (true) {
    const claim = await postJson(runId, 'claim', {
      workerId: 'browser-live',
      sinceStep: appliedStep,
      batchSize: state.gpu ? 64 : 32,
    });
    let changed = false;
    for (const update of claim.updates) {
      if (update.step === appliedStep) {
        applyStepLedger(state.weights, update);
        appliedStep += 1;
        changed = true;
      }
    }
    if (changed) {
      if (state.gpu) state.gpu.syncWeights(state.weights);
      if (appliedStep % 5 === 0 || claim.done) {
        const cur = evaluateBase(state.weights, state.testData);
        state.lossPoints.push(cur.loss);
        renderCurve();
        renderProbe();
        const elapsed = Math.max(1, performance.now() - startedAt);
        const eps = ((evalCount * 1000) / elapsed).toFixed(0);
        el('live-status').textContent = `Step ${appliedStep}/${totalSteps} · held-out test ${(cur.accuracy * 100).toFixed(1)}% · loss ${cur.loss.toFixed(3)} · ${eps} evals/s`;
      }
    }
    if (claim.done) break;
    if (claim.seeds.length === 0) continue;

    let rewards;
    if (state.gpu) {
      rewards = await state.gpu.evalBatch(claim.seeds, claim.sigma, sampleRank1);
    } else {
      rewards = claim.seeds.map(
        (seed) => evaluatePerturbed(state.weights, state.trainData, seed, claim.sigma).reward,
      );
    }
    evalCount += claim.seeds.length;
    await postJson(runId, 'report', {
      workerId: 'browser-live',
      step: claim.step,
      results: claim.seeds.map((seed, i) => ({ seed, reward: rewards[i] })),
    });
  }

  const wallMs = Math.round(performance.now() - startedAt);
  const st = await fetch(`/swarm/${runId}/status`).then((r) => r.json());
  const finalEval = evaluateBase(state.weights, state.testData);
  const wirePerStep = Math.round((st.totalBytesIn + st.totalBytesOut) / totalSteps);
  const eps = Number(((evalCount * 1000) / Math.max(1, wallMs)).toFixed(1));
  renderProbe();
  el('live-status').textContent = `Done in ${(wallMs / 1000).toFixed(2)}s · held-out test ${(finalEval.accuracy * 100).toFixed(1)}% (+${((finalEval.accuracy - baseEval.accuracy) * 100).toFixed(1)} pts) · ${eps} evals/s · ${(wirePerStep / 1024).toFixed(1)} KB/step wire`;
  window.__liveDemo = {
    backend: state.backendLabel,
    baseAcc: Number(baseEval.accuracy.toFixed(4)),
    finalAcc: Number(finalEval.accuracy.toFixed(4)),
    finalLoss: Number(finalEval.loss.toFixed(4)),
    wallMs,
    evalsPerSec: eps,
    wireBytesPerStep: wirePerStep,
    steps: totalSteps,
  };
  state.running = false;
  el('run-btn').disabled = false;
}

el('run-btn')?.addEventListener('click', () => {
  runLiveSwarm().catch((err) => {
    el('live-status').textContent = `Error: ${err}`;
    state.running = false;
    el('run-btn').disabled = false;
  });
});

el('probe-input')?.addEventListener('input', renderProbe);
document.querySelectorAll('[data-preset]').forEach((btn) => {
  btn.addEventListener('click', () => {
    el('probe-input').value = btn.getAttribute('data-preset');
    renderProbe();
  });
});

boot().catch((err) => {
  el('live-backend').textContent = `Init error: ${err}`;
});
