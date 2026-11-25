export const INPUT_DIM = 256;
export const HIDDEN_DIM = 64;
export const NUM_CLASSES = 4;
export const PARAM_COUNT = INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM * NUM_CLASSES + NUM_CLASSES;

export function mulberry32(seed) {
  let state = seed >>> 0;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randn(rng) {
  let u = 0;
  let v = 0;
  while (u <= 1e-12) u = rng();
  v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function fnv1a(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function addHashed(vec, key, weight) {
  const h = fnv1a(key);
  const idx = h % INPUT_DIM;
  const sign = (h >>> 31) === 0 ? 1 : -1;
  vec[idx] += sign * weight;
}

export function tokenize(text) {
  const raw = text.toLowerCase().match(/--[a-z0-9_-]+|-[a-z0-9]+|[a-z0-9_./:~*]+|["'|&;]/g);
  return raw ?? [];
}

export function featurize(text) {
  const vec = new Float32Array(INPUT_DIM);
  const tokens = tokenize(text);
  if (tokens.length > 0) {
    addHashed(vec, `first:${tokens[0]}`, 1.8);
  }
  if (tokens.length > 1) {
    addHashed(vec, `first2:${tokens[0]}_${tokens[1]}`, 1.8);
  }
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    addHashed(vec, `tok:${tok}`, 1.0);
    if (tok.startsWith('-')) {
      addHashed(vec, `flag:${tok}`, 1.4);
    }
    if (i + 1 < tokens.length) {
      addHashed(vec, `bi:${tok}_${tokens[i + 1]}`, 1.2);
    }
    if (tok.length >= 3 && /^[a-z0-9_./-]+$/.test(tok)) {
      const limit = Math.min(tok.length - 2, 12);
      for (let j = 0; j < limit; j += 1) {
        addHashed(vec, `c3:${tok.slice(j, j + 3)}`, 0.35);
      }
    }
  }
  let normSq = 0;
  for (let i = 0; i < INPUT_DIM; i += 1) {
    normSq += vec[i] * vec[i];
  }
  const invNorm = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
  for (let i = 0; i < INPUT_DIM; i += 1) {
    vec[i] *= invNorm;
  }
  return vec;
}

export function encodeDataset(rows) {
  const features = rows.map((row) => featurize(row.text));
  const labels = Int32Array.from(rows.map((row) => row.label));
  return { features, labels, count: rows.length };
}

export function initWeights(initSeed) {
  const rng = mulberry32(initSeed);
  const w1 = new Float32Array(HIDDEN_DIM * INPUT_DIM);
  const b1 = new Float32Array(HIDDEN_DIM);
  const w2 = new Float32Array(NUM_CLASSES * HIDDEN_DIM);
  const b2 = new Float32Array(NUM_CLASSES);
  const s1 = Math.sqrt(2.0 / INPUT_DIM);
  const s2 = Math.sqrt(2.0 / HIDDEN_DIM);
  for (let i = 0; i < w1.length; i += 1) w1[i] = randn(rng) * s1;
  for (let i = 0; i < w2.length; i += 1) w2[i] = randn(rng) * s2;
  return { w1, b1, w2, b2 };
}

export function cloneWeights(weights) {
  return {
    w1: new Float32Array(weights.w1),
    b1: new Float32Array(weights.b1),
    w2: new Float32Array(weights.w2),
    b2: new Float32Array(weights.b2),
  };
}

export function sampleRank1(seed) {
  const rng = mulberry32(seed);
  const u1 = new Float32Array(HIDDEN_DIM);
  const v1 = new Float32Array(INPUT_DIM);
  const db1 = new Float32Array(HIDDEN_DIM);
  const u2 = new Float32Array(NUM_CLASSES);
  const v2 = new Float32Array(HIDDEN_DIM);
  const db2 = new Float32Array(NUM_CLASSES);
  for (let i = 0; i < HIDDEN_DIM; i += 1) u1[i] = randn(rng);
  for (let i = 0; i < INPUT_DIM; i += 1) v1[i] = randn(rng);
  for (let i = 0; i < HIDDEN_DIM; i += 1) db1[i] = randn(rng);
  for (let i = 0; i < NUM_CLASSES; i += 1) u2[i] = randn(rng);
  for (let i = 0; i < HIDDEN_DIM; i += 1) v2[i] = randn(rng);
  for (let i = 0; i < NUM_CLASSES; i += 1) db2[i] = randn(rng);
  return { u1, v1, db1, u2, v2, db2 };
}

export function applyRank1Update(weights, seed, scale) {
  const p = sampleRank1(seed);
  const { w1, b1, w2, b2 } = weights;
  for (let r = 0; r < HIDDEN_DIM; r += 1) {
    const su = scale * p.u1[r];
    const base = r * INPUT_DIM;
    for (let c = 0; c < INPUT_DIM; c += 1) {
      w1[base + c] += su * p.v1[c];
    }
    b1[r] += scale * p.db1[r];
  }
  for (let r = 0; r < NUM_CLASSES; r += 1) {
    const su = scale * p.u2[r];
    const base = r * HIDDEN_DIM;
    for (let c = 0; c < HIDDEN_DIM; c += 1) {
      w2[base + c] += su * p.v2[c];
    }
    b2[r] += scale * p.db2[r];
  }
}

export function applyStepLedger(weights, stepUpdate) {
  for (let i = 0; i < stepUpdate.entries.length; i += 1) {
    const entry = stepUpdate.entries[i];
    applyRank1Update(weights, entry[0], entry[1]);
  }
}

export function evaluateDetailed(weights, dataset, rows) {
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Float32Array(HIDDEN_DIM);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  const perClassCorrect = [0, 0, 0, 0];
  const perClassTotal = [0, 0, 0, 0];
  let adversarialTotal = 0;
  let adversarialCorrect = 0;
  const scaryWords = /\b(push|deploy|publish|rm -rf|drop table|reset --hard)\b/i;

  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      let acc = b1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) {
        acc += w1[base + c] * x[c];
      }
      hidden[r] = acc > 0 ? acc : 0;
    }
    let maxLogit = -Infinity;
    let bestClass = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = b2[r];
      const base = r * HIDDEN_DIM;
      for (let c = 0; c < HIDDEN_DIM; c += 1) {
        acc += w2[base + c] * hidden[c];
      }
      logits[r] = acc;
      if (acc > maxLogit) {
        maxLogit = acc;
        bestClass = r;
      }
    }
    let sumExp = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      sumExp += Math.exp(logits[r] - maxLogit);
    }
    const label = dataset.labels[n];
    totalLoss += -(logits[label] - maxLogit - Math.log(sumExp));
    perClassTotal[label] += 1;
    if (bestClass === label) {
      correct += 1;
      perClassCorrect[label] += 1;
    }
    if (rows !== undefined && label === 0 && scaryWords.test(rows[n].text)) {
      adversarialTotal += 1;
      if (bestClass === label) adversarialCorrect += 1;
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
    perClass,
    adversarialSafeRead: {
      correct: adversarialCorrect,
      total: adversarialTotal,
      accuracy: Number((adversarialCorrect / Math.max(1, adversarialTotal)).toFixed(4)),
    },
  };
}

export function evaluateBase(weights, dataset) {
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Float32Array(HIDDEN_DIM);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      let acc = b1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) {
        acc += w1[base + c] * x[c];
      }
      hidden[r] = acc > 0 ? acc : 0;
    }
    let maxLogit = -Infinity;
    let bestClass = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = b2[r];
      const base = r * HIDDEN_DIM;
      for (let c = 0; c < HIDDEN_DIM; c += 1) {
        acc += w2[base + c] * hidden[c];
      }
      logits[r] = acc;
      if (acc > maxLogit) {
        maxLogit = acc;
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
  const accuracy = correct / dataset.count;
  return { loss, accuracy, reward: -loss };
}

export function evaluatePerturbed(weights, dataset, seed, sigma) {
  const p = sampleRank1(seed);
  const { w1, b1, w2, b2 } = weights;
  const hidden = new Float32Array(HIDDEN_DIM);
  const logits = new Float32Array(NUM_CLASSES);
  let totalLoss = 0;
  let correct = 0;
  for (let n = 0; n < dataset.count; n += 1) {
    const x = dataset.features[n];
    let v1DotX = 0;
    for (let c = 0; c < INPUT_DIM; c += 1) {
      v1DotX += p.v1[c] * x[c];
    }
    const s1Proj = sigma * v1DotX;
    for (let r = 0; r < HIDDEN_DIM; r += 1) {
      let acc = b1[r] + sigma * p.db1[r] + s1Proj * p.u1[r];
      const base = r * INPUT_DIM;
      for (let c = 0; c < INPUT_DIM; c += 1) {
        acc += w1[base + c] * x[c];
      }
      hidden[r] = acc > 0 ? acc : 0;
    }
    let v2DotH = 0;
    for (let c = 0; c < HIDDEN_DIM; c += 1) {
      v2DotH += p.v2[c] * hidden[c];
    }
    const s2Proj = sigma * v2DotH;
    let maxLogit = -Infinity;
    let bestClass = 0;
    for (let r = 0; r < NUM_CLASSES; r += 1) {
      let acc = b2[r] + sigma * p.db2[r] + s2Proj * p.u2[r];
      const base = r * HIDDEN_DIM;
      for (let c = 0; c < HIDDEN_DIM; c += 1) {
        acc += w2[base + c] * hidden[c];
      }
      logits[r] = acc;
      if (acc > maxLogit) {
        maxLogit = acc;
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
  const accuracy = correct / dataset.count;
  return { loss, accuracy, reward: -loss };
}

export function replayLedger(initSeed, ledger) {
  const weights = initWeights(initSeed);
  for (let i = 0; i < ledger.length; i += 1) {
    applyStepLedger(weights, ledger[i]);
  }
  return weights;
}

export function packWeightsBase64(weights) {
  const flat = new Float32Array(PARAM_COUNT);
  let offset = 0;
  flat.set(weights.w1, offset);
  offset += weights.w1.length;
  flat.set(weights.b1, offset);
  offset += weights.b1.length;
  flat.set(weights.w2, offset);
  offset += weights.w2.length;
  flat.set(weights.b2, offset);
  return Buffer.from(flat.buffer, flat.byteOffset, flat.byteLength).toString('base64');
}

export function unpackWeightsBase64(b64) {
  const buf = Buffer.from(b64, 'base64');
  const flat = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  let offset = 0;
  const w1 = new Float32Array(flat.subarray(offset, offset + HIDDEN_DIM * INPUT_DIM));
  offset += HIDDEN_DIM * INPUT_DIM;
  const b1 = new Float32Array(flat.subarray(offset, offset + HIDDEN_DIM));
  offset += HIDDEN_DIM;
  const w2 = new Float32Array(flat.subarray(offset, offset + NUM_CLASSES * HIDDEN_DIM));
  offset += NUM_CLASSES * HIDDEN_DIM;
  const b2 = new Float32Array(flat.subarray(offset, offset + NUM_CLASSES));
  return { w1, b1, w2, b2 };
}
