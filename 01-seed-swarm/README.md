# 01-seed-swarm

**Zero-backprop, zero-GPU neural network training coordinated by a Cloudflare Durable Object.**

A single Durable Object (`SwarmCoordinator`, backed by DO SQLite) coordinates parallel CPU workers using **LOO-ROLL** (low-rank leave-one-out Evolution Strategies, arXiv `2609.10980v2`), **seed-replay synchronization** (`ZOCheck`, arXiv `2609.27189v1`), and **periodic checkpoints**:

1. Every worker initializes identical weights from `initSeed = 1337`.
2. The DO hands out integer candidate seeds (`POST /claim`) with a lease timeout (`leaseMs`) so crashed workers' seeds are automatically reclaimed.
3. Each worker evaluates `(W + sigma * u(s) v(s)^T) x` in **forward-only** mode as `W x + (sigma * (v . x)) * u` — no matrix copy, no autograd, no gradient buffers.
4. Workers post `{ seed, reward }` (`POST /report`). Once 64 rewards arrive, the DO writes `[[seed, scale], ...]` to SQLite `ledger` and advances the step.
5. Every `checkpointEvery` steps, a worker uploads a binary checkpoint to DO SQLite (`POST /checkpoint`). Late-joining or restarted workers jump straight to `GET /checkpoint/latest` and replay only the tail steps.

---

## Results (from `results.json`)

| Metric | Base | Random search (7,680 evals) | LOO-ROLL DO swarm (Float32, 8 workers) | LOO-ROLL `int8` (`egg.c`-style, 1 CPU) |
|---|---|---|---|---|
| Weight bytes | 66.8 KB | 66.8 KB | 66.8 KB | **16.3 KB** (`4.0x` smaller) |
| Held-out test accuracy | **19.5%** | **20.5%** | **92.5%** (**+73.0 pts**) | **88.5%** (**+70.0 pts** from 18.5%) |
| Held-out test loss | 1.396 | 1.380 | 0.458 | **0.441** |
| Train accuracy | 19.8% | 29.8% | 96.8% | 93.3% |
| Wall time | — | 37.6 s | **11.4 s** | 37.2 s (`206.5 evals/s`) |
| Wire bytes / step | — | — | **23.6 KB** (`45.2x` less than Float32 sync) | — |

### Per-class held-out test accuracy (Float32 DO swarm)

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
| 1 | 7.84 s | 195.9 | 1.00x | 135.4 KB |
| 4 | 4.01 s | 383.5 | 1.96x | 355.0 KB |
| 8 | 3.08 s | 499.0 | **2.55x** | 565.5 KB |

### Fault tolerance (mid-run `SIGKILL` + checkpoint rejoin)

- 30-step DO run (`checkpointEvery = 10`, `leaseMs = 600`), 4 workers started.
- **2 of 4 workers `SIGKILL`ed at step 10**; 2 fresh replacement workers joined.
- Replacement workers downloaded checkpoint at **step 20** (skipping step-0 replay), completed all **`1,920 / 1,920`** reports in `3.94 s`, and checkpoint+tail weights matched full step-0 replay with **`max_weight_diff = 0`** (bit-for-bit identical).

### O(1) wire bandwidth at `1,053,444` parameters (`256→1024→768→4` MLP, `4.21 MB` weights)

- 4 CPU workers × 6 steps × 64 candidates against the live DO (`2.35 s`):
  - Measured DO wire traffic: **`14.5 KB/step`**
  - Naive Float32 full-tensor sync (4 workers upload + download): **`33.71 MB/step`**
  - Measured reduction: **`2327.7x`** — confirming wire traffic depends on population size `K`, not parameter count `P`.

---

## Run it

```bash
node 01-seed-swarm/test.mjs
node 01-seed-swarm/run.mjs
```
