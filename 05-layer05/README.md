# 05-layer05 — Sub-millisecond Ternary Router & Opener Guard

Two **8,256-byte** `{-1, 0, +1}` ternary models (`03-frozen-ternary`, 512 → 64 → 4, **0 linear multiplications**, trained forward-only on CPU with zero GPU and zero backprop) built as **Layer 0.5** ahead of a hosted System One router (e.g. 180 ms `clef-router` on [`coey.dev/layers`](https://coey.dev/layers)):

1. **Joint Router (`router.tbin`, 8,256 B, ~19.5 µs):** routes turns across `direct_chat`, `inspect_read`, `edit_build`, and `deploy_ship` with a confidence-gated escalation (`conf < 0.45` → cascade to Clef).
2. **Opener & Claim Guard (`guard.tbin`, 8,256 B, ~18.5 µs):** screens front-layer voice/chat openers across `safe_opener`, `unproven_completion`, `fabricated_metric`, and `unsafe_commitment` before they reach the user.

## Held-out real-data receipts (`real-eval-results.json`, zero overlap with train)

Evaluated on SHA-256 locked real splits (`bench/real-eval.lock`) with zero text overlap against training (`bench/router-train-v2.jsonl`, `bench/guard-train-v2.jsonl`):

| Model | Eval set | Ternary (`03-frozen-ternary`) | Baseline |
|---|---|---:|---|
| **Opener Guard** (`guard.tbin`, 8,256 B) | 61 real `voice-lab` + `nightglass` utterances | **93.4% acc** (57/61) / **93.3% unsafe recall** (42/45) | Regex `isSafeOpenerText`: **50.8% acc / 42.2% unsafe recall** (**+42.6 pts** / **+51.1 pts**) |
| **Joint Router** (`router.tbin`, 8,256 B) | 50 real scrubbed agent turns | **74.0% 4-class / 82.0% binary**; with `conf >= 0.45` gate: **66% (33/50) resolved in 19.5 µs at 93.9% acc (31/33)** | 180 ms hosted `clef-router` receives only the ambiguous 34% |

## Usage (Node.js or Cloudflare Workers, zero dependencies)

```js
import { routeTurn, guardOpener } from './layer05-runtime.mjs';

const route = routeTurn('run wrangler deploy to staging and verify health endpoint');
// { topic: 'deploy_ship', needsWorker: true, confidence: ..., escalateToClef: false }

const guard = guardOpener('The endpoint is healthy.');
// { safe: false, label: 'unproven_completion', confidence: ... }
```

## Files

- `router.tbin`, `guard.tbin` — packed 2-bit ternary weights (8,256 bytes each)
- `layer05-runtime.mjs` — self-contained zero-dep runtime embedding both `.tbin` models
- `build-runtime.mjs` — regenerates `layer05-runtime.mjs` from `router.tbin` and `guard.tbin`
- `bench/` — frozen train/test splits, real held-out evals, and SHA-256 locks (`bench.lock`, `real-eval.lock`)
- `real-eval-results.json`, `results.json` — machine-readable evaluation receipts
