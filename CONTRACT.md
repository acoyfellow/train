# cf-edge-train Contract

Locked: 2026-11-25
Repo: `/Users/jcoeyman/cloudflare/cf-edge-train`

## Goal

Prove or cleanly kill forward-only, zero-GPU, zero-backprop neural network training coordinated by a Cloudflare Worker + Durable Object (`01-seed-swarm`) using rank-1 leave-one-out Evolution Strategies (`LOO-ROLL`, arXiv `2609.10980v2`) and seed-replay synchronization (`ZOCheck` style, only `(seed, reward)` and `(seed, scale)` tuples on the wire).

## Frozen Benchmark (`bench/`)

- Task: 4-class Agent Action Risk & Routing classification (`safe_read`, `local_write`, `external_ship`, `destructive`) with adversarial phrasing (risky keywords inside `echo`/`rg`/`--dry-run` vs real wrapped `bash -c` / destructive commands).
- Split: 400 train (`bench/train.jsonl`), 200 held-out test (`bench/test.jsonl`), disjoint entity vocabularies, zero exact string overlap.
- Integrity: `bench/bench.lock` pins SHA-256 of `bench/generate.py`, `bench/train.jsonl`, and `bench/test.jsonl`.

## Gate (`python3 gate.py`)

`gate.py` checks all of:
1. `bench/bench.lock` matches `bench/generate.py`, `bench/train.jsonl`, and `bench/test.jsonl`.
2. Zero train/test command overlap and exact 400/200 stratified split.
3. Unit + determinism test suite (`node 01-seed-swarm/test.mjs`) passes: seed-replay weights match direct rank-1 updates to `< 1e-6`, and zero backprop/gradient routines exist in `01-seed-swarm/`.
4. `01-seed-swarm/results.json` exists, was produced against a live local Durable Object (`wrangler dev`), and satisfies either:
   - **PASS**: `loo_roll.test_acc >= base.test_acc + 0.15` (`+15.0` pts), `loo_roll.test_acc > random_search.test_acc`, `wire_bytes_per_step > 0` recorded, and `scaling` measured for 1, 4, and 8 workers; OR
   - **KILL**: an explicit `"verdict": "KILL"` receipt with real measured numbers and an explanation in `notes/01-seed-swarm.md`.
5. Numbers reported in `README.md` and `01-seed-swarm/README.md` match `01-seed-swarm/results.json`.

## Hardware & Hygiene Rules

- Work Mac: authoring, local `wrangler dev`, local CPU workers, analysis only. No downloaded model weights.
- No tokens or secrets written to disk. No live Cloudflare account deploys in this loop.
- No source-code comments (enforced by git pre-commit hook).
