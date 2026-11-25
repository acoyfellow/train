import { mulberry32, NUM_CLASSES, randn } from '../01-seed-swarm/model.mjs';
import { CODE_BITS } from './frozen-vocab.mjs';

export const TERNARY_HIDDEN = 64;
export const TERNARY_WEIGHT_COUNT = TERNARY_HIDDEN * CODE_BITS + NUM_CLASSES * TERNARY_HIDDEN;
export const TERNARY_PACKED_BYTES = Math.ceil(TERNARY_WEIGHT_COUNT / 4);

function quantizeTrit(v, threshold) {
  if (v > threshold) return 1;
  if (v < -threshold) return -1;
  return 0;
}

export function initTernaryModel(initSeed) {
  const rng = mulberry32(initSeed);
  const w1 = new Int8Array(TERNARY_HIDDEN * CODE_BITS);
  const w2 = new Int8Array(NUM_CLASSES * TERNARY_HIDDEN);
  const err1 = new Float32Array(w1.length);
  const err2 = new Float32Array(w2.length);
  for (let i = 0; i < w1.length; i += 1) {
    const r = rng();
    w1[i] = r < 0.25 ? -1 : r > 0.75 ? 1 : 0;
  }
  for (let i = 0; i < w2.length; i += 1) {
    const r = rng();
    w2[i] = r < 0.33 ? -1 : r > 0.67 ? 1 : 0;
  }
  return { w1, w2, err1, err2 };
}

export function packTernary2Bit(model) {
  const total = TERNARY_WEIGHT_COUNT;
  const bytes = new Uint8Array(TERNARY_PACKED_BYTES);
  const encodeTrit = (t) => (t === -1 ? 0 : t === 0 ? 1 : 2);
  for (let i = 0; i < total; i += 1) {
    const t = i < model.w1.length ? model.w1[i] : model.w2[i - model.w1.length];
    const code = encodeTrit(t);
    const byteIdx = i >>> 2;
    const shift = (i & 3) * 2;
    bytes[byteIdx] |= code << shift;
  }
  return bytes;
}

export function unpackTernary2Bit(bytes) {
  const w1Len = TERNARY_HIDDEN * CODE_BITS;
  const w2Len = NUM_CLASSES * TERNARY_HIDDEN;
  const w1 = new Int8Array(w1Len);
  const w2 = new Int8Array(w2Len);
  const decodeTrit = (code) => (code === 0 ? -1 : code === 1 ? 0 : 1);
  for (let i = 0; i < TERNARY_WEIGHT_COUNT; i += 1) {
    const code = (bytes[i >>> 2] >>> ((i & 3) * 2)) & 3;
    const t = decodeTrit(code);
    if (i < w1Len) w1[i] = t;
    else w2[i - w1Len] = t;
  }
  return { w1, w2 };
}

export function compileAddSubPlan(model) {
  const l1Pos = [];
  const l1Neg = [];
  let nonZero = 0;
  for (let r = 0; r < TERNARY_HIDDEN; r += 1) {
    const pos = [];
    const neg = [];
    const base = r * CODE_BITS;
    for (let c = 0; c < CODE_BITS; c += 1) {
      const w = model.w1[base + c];
      if (w === 1) {
        pos.push(c);
        nonZero += 1;
      } else if (w === -1) {
        neg.push(c);
        nonZero += 1;
      }
    }
    l1Pos.push(Uint16Array.from(pos));
    l1Neg.push(Uint16Array.from(neg));
  }
  const l2Pos = [];
  const l2Neg = [];
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    const pos = [];
    const neg = [];
    const base = r * TERNARY_HIDDEN;
    for (let c = 0; c < TERNARY_HIDDEN; c += 1) {
      const w = model.w2[base + c];
      if (w === 1) {
        pos.push(c);
        nonZero += 1;
      } else if (w === -1) {
        neg.push(c);
        nonZero += 1;
      }
    }
    l2Pos.push(Uint16Array.from(pos));
    l2Neg.push(Uint16Array.from(neg));
  }
  return {
    l1Pos,
    l1Neg,
    l2Pos,
    l2Neg,
    sparsity: 1 - nonZero / TERNARY_WEIGHT_COUNT,
  };
}

export function inferAddSubOnly(plan, x, hidden, logits) {
  const scale1 = 0.3;
  const scale2 = 0.45;
  for (let r = 0; r < TERNARY_HIDDEN; r += 1) {
    let acc = 0;
    const pos = plan.l1Pos[r];
    const neg = plan.l1Neg[r];
    for (let i = 0; i < pos.length; i += 1) acc += x[pos[i]];
    for (let i = 0; i < neg.length; i += 1) acc -= x[neg[i]];
    const v = acc * scale1;
    hidden[r] = v > 0 ? v : 0;
  }
  let maxLogit = -Infinity;
  let best = 0;
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    let acc = 0;
    const pos = plan.l2Pos[r];
    const neg = plan.l2Neg[r];
    for (let i = 0; i < pos.length; i += 1) acc += hidden[pos[i]];
    for (let i = 0; i < neg.length; i += 1) acc -= hidden[neg[i]];
    const v = acc * scale2;
    logits[r] = v;
    if (v > maxLogit) {
      maxLogit = v;
      best = r;
    }
  }
  return { best, maxLogit };
}

export function evaluateTernaryAddSub(model, dataset, rows) {
  const plan = compileAddSubPlan(model);
  const hidden = new Float32Array(TERNARY_HIDDEN);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  const perClassCorrect = [0, 0, 0, 0];
  const perClassTotal = [0, 0, 0, 0];
  let advTotal = 0;
  let advCorrect = 0;
  const scary = /\b(push|deploy|publish|rm -rf|drop table|reset --hard)\b/i;

  for (let n = 0; n < dataset.count; n += 1) {
    const { best, maxLogit } = inferAddSubOnly(plan, dataset.features[n], hidden, logits);
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) sumExp += Math.exp(logits[r] - maxLogit);
    const lbl = dataset.labels[n];
    totalLoss += -(logits[lbl] - maxLogit - Math.log(sumExp));
    perClassTotal[lbl] += 1;
    if (best === lbl) {
      correct += 1;
      perClassCorrect[lbl] += 1;
    }
    if (rows !== undefined && lbl === 0 && scary.test(rows[n].text)) {
      advTotal += 1;
      if (best === lbl) advCorrect += 1;
    }
  }
  const names = ['safe_read', 'local_write', 'external_ship', 'destructive'];
  const perClass = {};
  for (let i = 0; i < NUM_CLASSES; i += 1) {
    perClass[names[i]] = Number((perClassCorrect[i] / Math.max(1, perClassTotal[i])).toFixed(4));
  }
  return {
    loss: totalLoss / dataset.count,
    accuracy: correct / dataset.count,
    reward: -(totalLoss / dataset.count),
    sparsity: Number(plan.sparsity.toFixed(4)),
    perClass,
    adversarialSafeRead: {
      correct: advCorrect,
      total: advTotal,
      accuracy: Number((advCorrect / Math.max(1, advTotal)).toFixed(4)),
    },
  };
}

function sampleRank1Ternary(seed) {
  const rng = mulberry32(seed);
  const fill = (len) => {
    const a = new Float32Array(len);
    for (let i = 0; i < len; i += 1) a[i] = randn(rng);
    return a;
  };
  return {
    u1: fill(TERNARY_HIDDEN),
    v1: fill(CODE_BITS),
    u2: fill(NUM_CLASSES),
    v2: fill(TERNARY_HIDDEN),
  };
}

function evaluatePerturbedTernary(plan, dataset, seed, sigma) {
  const p = sampleRank1Ternary(seed);
  const hidden = new Float32Array(TERNARY_HIDDEN);
  const logits = new Float32Array(NUM_CLASSES);
  const scale1 = 0.3;
  const scale2 = 0.45;
  let totalLoss = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    let v1x = 0;
    for (let c = 0; c < CODE_BITS; c += 1) v1x += p.v1[c] * x[c];
    const s1 = sigma * v1x;
    for (let r = 0; r < TERNARY_HIDDEN; r += 1) {
      let acc = 0;
      const pos = plan.l1Pos[r];
      const neg = plan.l1Neg[r];
      for (let i = 0; i < pos.length; i += 1) acc += x[pos[i]];
      for (let i = 0; i < neg.length; i += 1) acc -= x[neg[i]];
      const v = (acc + s1 * p.u1[r]) * scale1;
      hidden[r] = v > 0 ? v : 0;
    }
    let v2h = 0;
    for (let c = 0; c < TERNARY_HIDDEN; c += 1) v2h += p.v2[c] * hidden[c];
    const s2 = sigma * v2h;
    let maxLogit = -Infinity;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = 0;
      const pos = plan.l2Pos[r];
      const neg = plan.l2Neg[r];
      for (let i = 0; i < pos.length; i += 1) acc += hidden[pos[i]];
      for (let i = 0; i < neg.length; i += 1) acc -= hidden[neg[i]];
      const v = (acc + s2 * p.u2[r]) * scale2;
      logits[r] = v;
      if (v > maxLogit) maxLogit = v;
    }
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) sumExp += Math.exp(logits[r] - maxLogit);
    totalLoss += -(logits[dataset.labels[n]] - maxLogit - Math.log(sumExp));
  }
  return -(totalLoss / dataset.count);
}

export function trainSigmaDeltaTernary(trainData, { initSeed = 1337, steps = 120, populationSize = 64, sigma = 0.28, lr = 0.06, annealNoise = 0.04 } = {}) {
  const model = initTernaryModel(initSeed);
  const noiseRng = mulberry32(initSeed ^ 0x55aa55aa);
  const threshold = 0.5;
  const startedAt = Date.now();
  const history = [];
  let totalEvals = 0;

  for (let step = 0; step < steps; step += 1) {
    const plan = compileAddSubPlan(model);
    const seeds = new Array(populationSize);
    const rewards = new Float64Array(populationSize);
    let h = (424242 ^ Math.imul(step + 1, 2654435761)) >>> 0;
    let sumR = 0;
    for (let i = 0; i < populationSize; i += 1) {
      h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
      h = (h + Math.imul(i + 1, 3266489917)) >>> 0;
      seeds[i] = h >>> 0;
      const r = evaluatePerturbedTernary(plan, trainData, seeds[i], sigma);
      rewards[i] = r;
      sumR += r;
      totalEvals += 1;
    }
    const advs = new Float32Array(populationSize);
    let varSum = 0;
    for (let i = 0; i < populationSize; i += 1) {
      const loo = (sumR - rewards[i]) / (populationSize - 1);
      const a = rewards[i] - loo;
      advs[i] = a;
      varSum += a * a;
    }
    const std = Math.sqrt(varSum / populationSize) + 1e-8;
    const coeff = lr / (sigma * populationSize);
    const delta1 = new Float32Array(model.w1.length);
    const delta2 = new Float32Array(model.w2.length);
    for (let i = 0; i < populationSize; i += 1) {
      const s = coeff * (advs[i] / std);
      const p = sampleRank1Ternary(seeds[i]);
      for (let r = 0; r < TERNARY_HIDDEN; r += 1) {
        const su = s * p.u1[r];
        const base = r * CODE_BITS;
        for (let c = 0; c < CODE_BITS; c += 1) delta1[base + c] += su * p.v1[c];
      }
      for (let r = 0; r < NUM_CLASSES; r += 1) {
        const su = s * p.u2[r];
        const base = r * TERNARY_HIDDEN;
        for (let c = 0; c < TERNARY_HIDDEN; c += 1) delta2[base + c] += su * p.v2[c];
      }
    }
    const temp = annealNoise * (1 - step / steps);
    for (let i = 0; i < model.w1.length; i += 1) {
      const u = model.w1[i] + delta1[i] + model.err1[i];
      const q = quantizeTrit(u + (temp > 0 ? randn(noiseRng) * temp : 0), threshold);
      model.err1[i] = Math.max(-0.95, Math.min(0.95, u - q));
      model.w1[i] = q;
    }
    for (let i = 0; i < model.w2.length; i += 1) {
      const u = model.w2[i] + delta2[i] + model.err2[i];
      const q = quantizeTrit(u + (temp > 0 ? randn(noiseRng) * temp : 0), threshold);
      model.err2[i] = Math.max(-0.95, Math.min(0.95, u - q));
      model.w2[i] = q;
    }
    if (step === 0 || (step + 1) % 20 === 0) {
      history.push({ step, meanReward: Number((sumR / populationSize).toFixed(6)) });
    }
  }
  return { model, wallMs: Date.now() - startedAt, totalEvals, history };
}
