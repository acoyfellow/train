# Notes: 01-seed-swarm

## What this proved

1. **O(1) wire traffic verified at 1.05M parameters:** Jumping 63x in model size (`16.7k` -> `1,053,444` params, `4.21 MB` Float32 weights) kept DO wire traffic at **`14.5 KB/step`** across 4 workers — a **`2327.7x`** bandwidth reduction vs naive Float32 sync (`33.71 MB/step`).
2. **Real mid-run kill/rejoin fault tolerance works bit-for-bit:** `SIGKILL`ing 2 of 4 workers at step 10 triggered automatic seed lease reclaim, fresh workers jumped straight to the DO checkpoint (step 20), all `1,920/1,920` reports completed, and checkpoint+tail weights matched step-0 replay with `max_weight_diff = 0`.
3. **Integer-only `int8` (`egg.c`-style) works without float32 shadow weights:** `16.3 KB` of `Int8Array` weights + `Int32` integer forward accumulation reached **`88.5%`** test accuracy (`+70.0` pts, test loss `0.441` — lower than Float32's `0.458`) at `206.5 evals/s` on 1 CPU core.

## Remaining honest limits

- Checkpoints currently live in DO SQLite as base64 (fine for `< 2 MB` models; larger models should stream raw ArrayBuffers to R2 keyed by `(runId, step)`).
- The `int8` worker ran in pure JS (not native C NEON / WASM SIMD); native `int8` dot products (`d0rc/egg.c` style) would unlock another 5–10x per-core speedup.
- All runs used local `wrangler dev` + local OS processes; deployed Cloudflare Containers remain an optional future network latency test.
