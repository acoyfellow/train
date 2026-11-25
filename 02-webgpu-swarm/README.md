# 02-webgpu-swarm

**Real WGSL compute shaders running inside browser tabs, coordinated by the exact same Cloudflare Durable Object.**

The Worker serves `/train` (static assets + shared `model.mjs` and frozen `bench/train.jsonl` via DO) alongside `SwarmCoordinator` (`/swarm/<runId>/...`). Every browser tab that opens `/train`:

1. Uploads `bench/train.jsonl` once to GPU storage buffers.
2. Claims batches of candidate seeds from the Durable Object (`POST /claim`).
3. Dispatches two **WGSL compute shaders** (`eval_examples` over `(N_examples, B_candidates)` + `reduce_rewards` over `B_candidates`) in a single command buffer — running all forward passes in parallel on the browser's GPU and reading back only `B` floats (`64 bytes` for `B = 16`).
4. Posts `{ seed, reward }` back to the DO (`POST /report`) and replays `[seed, scale]` seed updates locally when the step advances.

**Zero backprop. Zero rented GPUs. Zero weight tensors on the wire.**

---

## Results (from `results.json`, headless Chrome on Apple `metal-3`)

| Check | Result |
|---|---|
| WebGPU adapter | `apple` / **`metal-3`** |
| WGSL-vs-CPU parity (8 seeds × 400 examples) | **`max_abs_loss_diff = 4.092e-7`** (`< 1e-4`, PASS) |
| Full 120-step training (4 tabs, 7,680 evals) | **92.5%** test acc (**+73.0 pts** over 19.5% base), test loss `0.458` |
| Adversarial `safe_read` accuracy | **86.2%** (25 / 29) |
| Wall time / throughput (4 tabs, 120 steps) | **2.31 s** (**`3330.4 evals/s`**, `6.3x` faster than 8 CPU Node workers) |
| Wire bytes / step (all 4 tabs) | **13.1 KB/step** (`40.8x` less than Float32 sync) |
| Heterogeneous swarm (2 `metal-3` tabs + 2 CPU Node workers on the same DO) | **PASS** — `1,536 / 1,536` reports in `1.07 s` (GPU tabs: 1,688 evals, CPU nodes: 200 evals) |

### 1-tab vs 4-tab scaling on one laptop GPU (24 steps, 1,536 evals)

| Tabs | Batch / dispatch | Wall time | Evals / sec | Speedup vs 1 tab | Total wire bytes |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | **517 ms** | **2971.0** | 1.00x | 135.5 KB |
| 4 | 16 | 615 ms | 2497.6 | **0.84x** | 315.5 KB |

*Why 4 tabs is `0.84x` on one machine:* all 4 tabs share the **same physical Apple `metal-3` GPU**, and 1 tab dispatching `batch = 64` already saturates it with fewer HTTP round-trips. Multi-tab speedup comes from tabs running on **separate physical devices** (laptops/phones), each bringing its own GPU.

---

## Run it

```bash
node 02-webgpu-swarm/test.mjs
node 02-webgpu-swarm/run.mjs
```
