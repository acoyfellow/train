import { HIDDEN_DIM, INPUT_DIM, mulberry32, NUM_CLASSES, PARAM_COUNT, featurize } from './model.mjs';

export const INT8_WEIGHT_BYTES = PARAM_COUNT;

function clampInt8(v) {
  if (v > 127) return 127;
  if (v < -127) return -127;
  return v | 0;
}

function sampleIntVec(rng, len) {
  const out = new Int8Array(len);
  for (let i = 0; i < len; i += 1) {
    const r = rng();
    if (r < 0.25) out[i] = -1;
    else if (r > 0.75) out[i] = 1;
    else out[i] = 0;
  }
  return out;
}

export function encodeDatasetInt8(rows) {
  const features = rows.map((row) => {
    const f = featurize(row.text);
    const q = new Int8Array(INPUT_DIM);
    for (let i = 0; i < INPUT_DIM; i += 1) {
      q[i] = clampInt8(Math.round(f[i] * 127));
    }
    return q;
  });
  const labels = Int32Array.from(rows.map((row) => row.label));
  return { features, labels, count: rows.length };
}

export function initWeightsInt8(initSeed) {
  const rng = mulberry32(initSeed);
  const w1 = new Int8Array(HIDDEN_DIM * INPUT_DIM);
  const b1 = new Int8Array(HIDDEN_DIM);
  const w2 = new Int8Array(NUM_CLASSES * HIDDEN_DIM);
  const b2 = new Int8Array(NUM_CLASSES);
  for (let i = 0; i < w1.length; i += 1) {
    w1[i] = clampInt8(Math.round((rng() - 0.5) * 16));
  }
  for (let i = 0; i < w2.length; i += 1) {
    w2[i] = clampInt8(Math.round((rng() - 0.5) * 24));
  }
  return { w1, b1, w2, b2 };
}

export function sampleRank1Int8(seed) {
  const rng = mulberry32(seed);
  return {
    u1: sampleIntVec(rng, HIDDEN_DIM),
    v1: sampleIntVec(rng, INPUT_DIM),
    db1: sampleIntVec(rng, HIDDEN_DIM),
    u2: sampleIntVec(rng, NUM_CLASSES),
    v2: sampleIntVec(rng, HIDDEN_DIM),
    db2: sampleIntVec(rng, NUM_CLASSES),
  };
}

export function evaluateBaseInt8(weights, dataset) {
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Int8Array(HIDDEN_DIM);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      let acc = b1[r] * 128;
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) {
        acc += w1[base + c] * x[c];
      }
      const scaled = acc >> 7;
      hidden[r] = scaled > 0 ? (scaled > 127 ? 127 : scaled) : 0;
    }
    let maxLogit = -Infinity;
    let bestClass = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = b2[r] * 128;
      const base = r * HIDDEN_DIM;
      for (let c = 0; c < HIDDEN_DIM; c += 1) {
        acc += w2[base + c] * hidden[c];
      }
      const val = acc / 2048.0;
      logits[r] = val;
      if (val > maxLogit) {
        maxLogit = val;
        bestClass = r;
      }
    }
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      sumExp += Math.exp(logits[r] - maxLogit);
    }
    const label = dataset.labels[n];
    totalLoss += -(logits[label] - maxLogit - Math.log(sumExp));
    if (bestClass === label) correct += 1;
  }
  const loss = totalLoss / dataset.count;
  return { loss, accuracy: correct / dataset.count, reward: -loss };
}

export function evaluatePerturbedInt8(weights, dataset, seed, sigmaInt) {
  const p = sampleRank1Int8(seed);
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Int8Array(HIDDEN_DIM);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    let v1DotX = 0;
    for (let c = 0; c < INPUT_DIM; c += 1) {
      v1DotX += p.v1[c] * x[c];
    }
    const s1Proj = v1DotX * sigmaInt;
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      let acc = (b1[r] + p.db1[r] * sigmaInt) * 128 + s1Proj * p.u1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) {
        acc += w1[base + c] * x[c];
      }
      const scaled = acc >> 7;
      hidden[r] = scaled > 0 ? (scaled > 127 ? 127 : scaled) : 0;
    }
    let v2DotH = 0;
    for (let c = 0; c < HIDDEN_DIM; c += 1) {
      v2DotH += p.v2[c] * hidden[c];
    }
    const s2Proj = v2DotH * sigmaInt;
    let maxLogit = -Infinity;
    let bestClass = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = (b2[r] + p.db2[r] * sigmaInt) * 128 + s2Proj * p.u2[r];
      const base = r * HIDDEN_DIM;
      for (let c = 0; c < HIDDEN_DIM; c += 1) {
        acc += w2[base + c] * hidden[c];
      }
      const val = acc / 2048.0;
      logits[r] = val;
      if (val > maxLogit) {
        maxLogit = val;
        bestClass = r;
      }
    }
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      sumExp += Math.exp(logits[r] - maxLogit);
    }
    const label = dataset.labels[n];
    totalLoss += -(logits[label] - maxLogit - Math.log(sumExp));
    if (bestClass === label) correct += 1;
  }
  const loss = totalLoss / dataset.count;
  return { loss, accuracy: correct / dataset.count, reward: -loss };
}

export function applyLooRollStepInt8(weights, seeds, rewards, stepScale) {
  const k = seeds.length;
  let sum = 0;
  for (let i = 0; i < k; i += 1) sum += rewards[i];
  const advs = new Float32Array(k);
  let varSum = 0;
  for (let i = 0; i < k; i += 1) {
    const loo = (sum - rewards[i]) / (k - 1);
    const a = rewards[i] - loo;
    advs[i] = a;
    varSum += a * a;
  }
  const std = Math.sqrt(varSum / k) + 1e-8;
  const intVotes = new Int32Array(k);
  for (let i = 0; i < k; i += 1) {
    intVotes[i] = Math.round((advs[i] / std) * 64);
  }
  const accW1 = new Int32Array(weights.w1.length);
  const accB1 = new Int32Array(weights.b1.length);
  const accW2 = new Int32Array(weights.w2.length);
  const accB2 = new Int32Array(weights.b2.length);
  for (let i = 0; i < k; i += 1) {
    const vote = intVotes[i];
    if (vote === 0) continue;
    const p = sampleRank1Int8(seeds[i]);
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      const vu = vote * p.u1[r];
      if (vu !== 0) {
        const base = r * INPUT_DIM;
        for (let c = 0; c < INPUT_DIM; c += 1) {
          accW1[base + c] += vu * p.v1[c];
        }
      }
      accB1[r] += vote * p.db1[r];
    }
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      const vu = vote * p.u2[r];
      if (vu !== 0) {
        const base = r * HIDDEN_DIM;
        for (let c = 0; c < HIDDEN_DIM; c += 1) {
          accW2[base + c] += vu * p.v2[c];
        }
      }
      accB2[r] += vote * p.db2[r];
    }
  }
  const denom = Math.max(1, Math.round((k * 64) / stepScale));
  for (let i = 0; i < weights.w1.length; i += 1) {
    weights.w1[i] = clampInt8(weights.w1[i] + Math.round(accW1[i] / denom));
  }
  for (let i = 0; i < weights.b1.length; i += 1) {
    weights.b1[i] = clampInt8(weights.b1[i] + Math.round(accB1[i] / denom));
  }
  for (let i = 0; i < weights.w2.length; i += 1) {
    weights.w2[i] = clampInt8(weights.w2[i] + Math.round(accW2[i] / denom));
  }
  for (let i = 0; i < weights.b2.length; i += 1) {
    weights.b2[i] = clampInt8(weights.b2[i] + Math.round(accB2[i] / denom));
  }
}

export function runInt8Benchmark(trainRows, testRows, initSeed = 1337, steps = 120, populationSize = 64) {
  const trainData = encodeDatasetInt8(trainRows);
  const testData = encodeDatasetInt8(testRows);
  const weights = initWeightsInt8(initSeed);
  const baseTest = evaluateBaseInt8(weights, testData);
  const sigmaInt = 6;
  const stepScale = 24;
  const startedAt = Date.now();
  let totalEvals = 0;
  for (let step = 0; step < steps; step += 1) {
    const seeds = new Array(populationSize);
    const rewards = new Float64Array(populationSize);
    let h = (424242 ^ Math.imul(step + 1, 2654435761)) >>> 0;
    for (let i = 0; i < populationSize; i += 1) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      h = (h + Math.imul(i + 1, 3266489917)) >>> 0;
      seeds[i] = h >>> 0;
      rewards[i] = evaluatePerturbedInt8(weights, trainData, seeds[i], sigmaInt).reward;
      totalEvals += 1;
    }
    applyLooRollStepInt8(weights, seeds, rewards, stepScale);
  }
  const wallMs = Date.now() - startedAt;
  const finalTrain = evaluateBaseInt8(weights, trainData);
  const finalTest = evaluateBaseInt8(weights, testData);
  return {
    weight_bytes: INT8_WEIGHT_BYTES,
    memory_reduction_vs_fp32_x: 4.0,
    steps,
    population_size: populationSize,
    total_evals: totalEvals,
    wall_ms: wallMs,
    evals_per_sec: Number(((totalEvals * 1000) / Math.max(1, wallMs)).toFixed(1)),
    base_test_acc: Number(baseTest.accuracy.toFixed(4)),
    train_acc: Number(finalTrain.accuracy.toFixed(4)),
    test_acc: Number(finalTest.accuracy.toFixed(4)),
    test_loss: Number(finalTest.loss.toFixed(6)),
    test_delta_pts: Number(((finalTest.accuracy - baseTest.accuracy) * 100).toFixed(2)),
  };
}
