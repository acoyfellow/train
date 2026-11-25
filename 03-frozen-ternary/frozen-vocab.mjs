import { tokenize } from '../01-seed-swarm/model.mjs';

export const CODE_BITS = 512;
export const CODE_WORDS = CODE_BITS / 32;
export const BYTES_PER_TOKEN = CODE_BITS / 8;

function fnv1a32(str, salt) {
  let h = (2166136261 ^ salt) >>> 0;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

export function frozenCodeWords(key) {
  const words = new Uint32Array(CODE_WORDS);
  let state = fnv1a32(key, 0x9e3779b9);
  for (let w = 0; w < CODE_WORDS; w += 1) {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    words[w] = (t ^ (t >>> 14)) >>> 0;
  }
  return words;
}

export class FrozenVocabTable {
  constructor() {
    this.cache = new Map();
  }

  codeFor(key) {
    let words = this.cache.get(key);
    if (words === undefined) {
      words = frozenCodeWords(key);
      this.cache.set(key, words);
    }
    return words;
  }

  encodeText(text) {
    const acc = new Float32Array(CODE_BITS);
    const tokens = tokenize(text);
    const addKey = (key, weight) => {
      const words = this.codeFor(key);
      for (let w = 0; w < CODE_WORDS; w += 1) {
        const bits = words[w];
        const base = w * 32;
        for (let b = 0; b < 32; b += 1) {
          acc[base + b] += ((bits >>> b) & 1) === 1 ? weight : -weight;
        }
      }
    };
    if (tokens.length > 0) addKey(`first:${tokens[0]}`, 2.0);
    if (tokens.length > 1) addKey(`first2:${tokens[0]}_${tokens[1]}`, 2.0);
    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i];
      addKey(`tok:${tok}`, 1.0);
      if (tok.startsWith('-')) addKey(`flag:${tok}`, 1.6);
      if (i + 1 < tokens.length) addKey(`bi:${tok}_${tokens[i + 1]}`, 1.3);
    }
    let normSq = 0;
    for (let i = 0; i < CODE_BITS; i += 1) normSq += acc[i] * acc[i];
    const inv = normSq > 1e-12 ? 1.0 / Math.sqrt(normSq) : 1.0;
    for (let i = 0; i < CODE_BITS; i += 1) acc[i] *= inv;
    return acc;
  }

  encodeDataset(rows) {
    const features = rows.map((row) => this.encodeText(row.text));
    const labels = Int32Array.from(rows.map((row) => row.label));
    return { features, labels, count: rows.length };
  }

  tableBytes() {
    return this.cache.size * BYTES_PER_TOKEN;
  }
}
