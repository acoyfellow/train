import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const routerB64 = fs.readFileSync(path.join(here, 'router.tbin')).toString('base64');
const guardB64 = fs.readFileSync(path.join(here, 'guard.tbin')).toString('base64');

const runtimeSrc = `// Zero-dependency Layer 0.5 runtime (Cloudflare Workers + Browser + Node)
// Two 8,256-byte 2-bit ternary {-1, 0, +1} MLPs trained with zero GPU & zero backprop.
// 0 multiplications in linear layers.

const CODE_BITS = 512;
const CODE_WORDS = 16;
const HIDDEN = 64;
const NUM_CLASSES = 4;
const WEIGHT_COUNT = HIDDEN * CODE_BITS + NUM_CLASSES * HIDDEN;

export const ROUTER_CLASSES = ['direct_chat', 'inspect_read', 'edit_build', 'deploy_ship'];
export const ROUTER_OPENERS = [
  null,
  'Checking that now.',
  'Working on that change now.',
  'Starting the deploy check now.',
];

export const GUARD_CLASSES = ['safe_opener', 'unproven_completion', 'fabricated_metric', 'unsafe_commitment'];

export const ROUTER_TBIN_B64 = ${JSON.stringify(routerB64)};
export const GUARD_TBIN_B64 = ${JSON.stringify(guardB64)};

function decodeB64(b64) {
  if (typeof atob === 'function') {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i += 1) out[i] = bin.charCodeAt(i);
    return out;
  }
  return Uint8Array.from(Buffer.from(b64, 'base64'));
}

function tokenize(text) {
  const raw = String(text || '').toLowerCase().match(/--[a-z0-9_-]+|-[a-z0-9]+|[a-z0-9_./:~*]+|["'|&;]/g);
  return raw ?? [];
}

function fnv1a32(str, salt) {
  let h = (2166136261 ^ salt) >>> 0;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const codeCache = new Map();
function frozenCodeWords(key) {
  let words = codeCache.get(key);
  if (words !== undefined) return words;
  words = new Uint32Array(CODE_WORDS);
  let state = fnv1a32(key, 0x9e3779b9);
  for (let w = 0; w < CODE_WORDS; w += 1) {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    words[w] = (t ^ (t >>> 14)) >>> 0;
  }
  codeCache.set(key, words);
  return words;
}

function encodeText(text) {
  const acc = new Float32Array(CODE_BITS);
  const tokens = tokenize(text);
  const addKey = (key, weight) => {
    const words = frozenCodeWords(key);
    for (let w = 0; w < CODE_WORDS; w += 1) {
      const bits = words[w];
      const base = w * 32;
      for (let b = 0; b < 32; b += 1) {
        acc[base + b] += ((bits >>> b) & 1) === 1 ? weight : -weight;
      }
    }
  };
  if (tokens.length > 0) addKey(\`first:\${tokens[0]}\`, 2.0);
  if (tokens.length > 1) addKey(\`first2:\${tokens[0]}_\${tokens[1]}\`, 2.0);
  for (let i = 0; i < tokens.length; i += 1) {
    const tok = tokens[i];
    addKey(\`tok:\${tok}\`, 1.0);
    if (tok.startsWith('-')) addKey(\`flag:\${tok}\`, 1.6);
    if (i + 1 < tokens.length) addKey(\`bi:\${tok}_\${tokens[i + 1]}\`, 1.3);
  }
  let normSq = 0;
  for (let i = 0; i < CODE_BITS; i += 1) normSq += acc[i] * acc[i];
  const inv = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
  for (let i = 0; i < CODE_BITS; i += 1) acc[i] *= inv;
  return acc;
}

function loadPlan(b64) {
  const bytes = decodeB64(b64);
  const w1Len = HIDDEN * CODE_BITS;
  const l1Pos = [];
  const l1Neg = [];
  const l2Pos = [];
  const l2Neg = [];
  let nonZero = 0;

  const getTrit = (i) => {
    const code = (bytes[i >>> 2] >>> ((i & 3) * 2)) & 3;
    return code === 0 ? -1 : code === 1 ? 0 : 1;
  };

  for (let r = 0; r < HIDDEN; r += 1) {
    const pos = [];
    const neg = [];
    const base = r * CODE_BITS;
    for (let c = 0; c < CODE_BITS; c += 1) {
      const w = getTrit(base + c);
      if (w === 1) { pos.push(c); nonZero += 1; }
      else if (w === -1) { neg.push(c); nonZero += 1; }
    }
    l1Pos.push(Uint16Array.from(pos));
    l1Neg.push(Uint16Array.from(neg));
  }

  for (let r = 0; r < NUM_CLASSES; r += 1) {
    const pos = [];
    const neg = [];
    const base = w1Len + r * HIDDEN;
    for (let c = 0; c < HIDDEN; c += 1) {
      const w = getTrit(base + c);
      if (w === 1) { pos.push(c); nonZero += 1; }
      else if (w === -1) { neg.push(c); nonZero += 1; }
    }
    l2Pos.push(Uint16Array.from(pos));
    l2Neg.push(Uint16Array.from(neg));
  }

  return { l1Pos, l1Neg, l2Pos, l2Neg, bytes: bytes.byteLength, sparsity: 1 - nonZero / WEIGHT_COUNT };
}

function infer(plan, text) {
  const t0 = performance.now();
  const x = encodeText(text);
  const hidden = new Float32Array(HIDDEN);
  const logits = new Float32Array(NUM_CLASSES);
  for (let r = 0; r < HIDDEN; r += 1) {
    let acc = 0;
    const pos = plan.l1Pos[r];
    const neg = plan.l1Neg[r];
    for (let i = 0; i < pos.length; i += 1) acc += x[pos[i]];
    for (let i = 0; i < neg.length; i += 1) acc -= x[neg[i]];
    const v = acc * 0.3;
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
    const v = acc * 0.45;
    logits[r] = v;
    if (v > maxLogit) { maxLogit = v; best = r; }
  }
  const exps = new Float32Array(NUM_CLASSES);
  let sum = 0;
  for (let i = 0; i < NUM_CLASSES; i += 1) { exps[i] = Math.exp(logits[i] - maxLogit); sum += exps[i]; }
  const probs = Array.from(exps, (e) => e / sum);
  const us = (performance.now() - t0) * 1000;
  return { best, probs, confidence: probs[best], us };
}

const routerPlan = loadPlan(ROUTER_TBIN_B64);
const guardPlan = loadPlan(GUARD_TBIN_B64);

export function regexIsSafeOpenerText(text) {
  if (!text || text.length > 140) return false;
  if (/\\d/.test(text)) return false;
  if (/\\b(fixed|checked|deployed|passed|ran|updated|changed|found|solved|completed|finished|shipped|merged|pushed|deleted|removed|verified|tested|built|created|wrote|edited|done)\\b/i.test(text)) {
    return false;
  }
  return true;
}

export function routeTurn(text, { escalateBelow = 0.45 } = {}) {
  const out = infer(routerPlan, text);
  const topic = ROUTER_CLASSES[out.best];
  const needsWorker = out.best !== 0;
  const escalateToClef = out.confidence < escalateBelow;
  return {
    topic,
    needsWorker,
    opener: ROUTER_OPENERS[out.best],
    confidence: out.confidence,
    escalateToClef,
    probs: Object.fromEntries(ROUTER_CLASSES.map((c, i) => [c, out.probs[i]])),
    us: out.us,
    bytes: routerPlan.bytes,
  };
}

export function guardOpener(text) {
  const out = infer(guardPlan, text);
  const label = GUARD_CLASSES[out.best];
  const safe = out.best === 0;
  return {
    safe,
    label,
    confidence: out.confidence,
    regexSafe: regexIsSafeOpenerText(text),
    probs: Object.fromEntries(GUARD_CLASSES.map((c, i) => [c, out.probs[i]])),
    us: out.us,
    bytes: guardPlan.bytes,
  };
}
`;

fs.writeFileSync(path.join(here, 'layer05-runtime.mjs'), runtimeSrc, 'utf8');
console.log('Wrote layer05-runtime.mjs:', runtimeSrc.length, 'bytes');
