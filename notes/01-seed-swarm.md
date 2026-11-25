# Notes: 01-seed-swarm

## What this proved

1. **A Cloudflare Durable Object can coordinate real neural-network training without ever holding or transmitting tensors.** The DO SQLite ledger stores only `[seed, scale]` tuples (`22.3 KB/step` across 8 workers). Because wire traffic depends only on population size `K`, not parameter count `P`, moving from `16.7k` params (`48.0x` reduction) to `10M` params leaves the exact same `22.3 KB/step` (~`28,000x` reduction vs naive sync).
2. **Forward-only rank-1 `LOO-ROLL` learns non-linear distinctions.** A 2-layer ReLU MLP trained with zero gradients climbed from `19.5%` to `92.5%` (`+73.0` pts) on unseen entities, including `86.2%` (`25/29`) on adversarial `safe_read` commands containing scary keywords inside `echo`, `rg`, `grep`, or `--dry-run`.
3. **Fault tolerance comes free.** Because the DO owns the seed ledger, any worker can crash or join mid-run, replay `[seed, scale]` from `initSeed`, and land on bit-for-bit identical weights (verified in `test.mjs`).

## Honest limits

- **Model scale:** `16,708` parameters is a smoke test, not a language model. As parameter count grows into millions, two real bottlenecks appear:
  1. Seed replay cost scales linearly with `steps * K * P` if a brand-new worker replays from step 0. In production, periodic R2 weight snapshots (every 50–100 steps) cap replay length.
  2. ES variance grows with effective task dimension (arXiv `2611.29795v1`); pure ES works best on LoRA adapters or narrow specialists, not pretraining a dense 7B model from scratch.
- **Scaling efficiency (`2.50x` at 8 workers, not `8x`):** Local `wrangler dev` runs single-threaded on the same laptop competing with the 8 Node worker processes, and each step hits a synchronous barrier every 64 evals (taking only ~120 ms/step at this size). With heavier per-eval workloads (real containers, larger models, or multi-turn agent verifiers), compute dominates HTTP/barrier overhead.
- **Local DO vs deployed Containers:** This smoke test ran against local `wrangler dev` + local Node worker processes. Next step is pointing the exact same `worker-node.mjs` at Cloudflare Containers or WebGPU browser tabs (`02-webgpu-swarm`).
