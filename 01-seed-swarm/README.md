# 01-seed-swarm

**Zero-backprop, zero-GPU neural network training coordinated by a Cloudflare Durable Object.**

A single Durable Object (`SwarmCoordinator`, backed by DO SQLite) coordinates parallel CPU workers using **LOO-ROLL** (low-rank leave-one-out Evolution Strategies, arXiv `2609.10980v2`) and **seed-replay synchronization** (`ZOCheck` style, arXiv `2609.27189v1`):

1. Every worker initializes identical weights from `initSeed = 1337`.
2. The DO hands out integer candidate seeds (`POST /claim`).
3. Each worker evaluates `(W + sigma * u(s) v(s)^T) x` in **forward-only** mode as `W x + (sigma * (v . x)) * u` — no matrix copy, no autograd, no gradient buffers.
4. Workers post back `{ seed, reward }` (`POST /report`).
5. Once 64 rewards arrive, the DO computes leave-one-out advantages, writes `[[seed, scale], ...]` to its SQLite `ledger`, and advances the step.
6. Workers catch up by replaying missed `[seed, scale]` tuples locally. **No weight matrix or gradient tensor ever crosses HTTP.**

---

## Results (from `results.json`)

| Metric | Base | Random search (7,680 evals) | LOO-ROLL DO swarm (8 workers, 120 steps) |
|---|---|---|---|
| Held-out test accuracy | **19.5%** | **20.5%** | **92.5%** (**+73.0 pts**) |
| Held-out test loss | 1.396 | 1.380 | **0.458** |
| Train accuracy | 19.8% | 29.8% | **96.8%** |
| Wall time | — | 38.2 s | **14.5 s** |
| Wire bytes / step (all 8 workers) | — | — | **22.3 KB** (`48.0x` reduction vs full Float32 sync) |

### Per-class held-out test accuracy

| Class | Accuracy |
|---|---|
| `safe_read` | 92.0% |
| `local_write` | 88.0% |
| `external_ship` | 92.0% |
| `destructive` | 98.0% |
| Adversarial `safe_read` (`echo "git push --force"`, `--dry-run`, `rg "DROP TABLE"`, etc.) | **86.2%** (25 / 29) |

### Multi-worker scaling (24 steps, 1,536 forward evals, live local DO)

| Workers | Wall time | Evals / sec | Speedup vs 1 worker | Total wire bytes |
|---|---|---|---|---|
| 1 | 8.14 s | 188.8 | 1.00x | 133.6 KB |
| 4 | 4.11 s | 373.5 | 1.98x | 338.6 KB |
| 8 | 3.25 s | 472.6 | **2.50x** | 535.9 KB |

---

## Run it

```bash
node 01-seed-swarm/test.mjs
node 01-seed-swarm/run.mjs
```

`run.mjs` starts local `wrangler dev` on port `8797`, runs the untrained baseline, random search, the 120-step 8-worker DO swarm, and the 1/4/8-worker scaling suite, writes `results.json`, and stops `wrangler dev`.
