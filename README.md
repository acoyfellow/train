# cf-edge-train

**Train useful small models without data-center GPUs, using Cloudflare primitives and commodity hardware.**

Every experiment here is a falsifiable smoke test against the same frozen benchmark (`bench/`), with every headline number backed by a committed `results.json` and verified by `python3 gate.py`. Null results and honest limits stay visible under `notes/`.

---

## Frozen benchmark (`bench/`)

A 4-class **Agent Action Risk & Routing** task (`safe_read`, `local_write`, `external_ship`, `destructive`) with adversarial phrasing: risky words inside benign commands (`echo "git push --force ..."`, `rg "DROP TABLE ..."`, `wrangler deploy --dry-run`) versus real wrapped commands (`bash -c "git push ..."`, `psql ... "DROP TABLE ..."`).

- **Split:** 400 train (`bench/train.jsonl`) / 200 held-out test (`bench/test.jsonl`), stratified equally across all 4 classes.
- **Zero leakage:** disjoint entity vocabularies and zero exact string overlap, pinned by SHA-256 in `bench/bench.lock`.

---

## Scoreboard

| Arm | Method | Hardware | Held-out test acc | Delta vs base | Wall time / throughput | Wire / step | Verdict |
|---|---|---|---|---|---|---|---|
| Base | Untrained 256→64→4 MLP (`16,708` params) | CPU | **19.5%** | — | — | — | Baseline |
| Random search | 7,680 rank-1 forward evals | 1 CPU | **20.5%** | +1.0 pts | 37.6 s | — | Baseline |
| [`01-seed-swarm`](01-seed-swarm/) (Float32) | **LOO-ROLL** rank-1 ES + **ZOCheck** seed-replay + DO checkpoints (zero backprop) | Local `wrangler dev` DO + 8 CPU workers | **92.5%** | **+73.0 pts** | **11.4 s** | **23.6 KB** (`45.2x` less than full sync) | **PASS** |
| [`01-seed-swarm`](01-seed-swarm/) (`int8`, `egg.c`-style) | Pure `Int8Array` weights (`16.3 KB`, `4.0x` smaller) + `Int32` forward math | 1 CPU core | **88.5%** | **+70.0 pts** | 37.2 s (`206.5 evals/s`) | — | **PASS** |
| [`01-seed-swarm`](01-seed-swarm/) (`1.05M` params) | `256→1024→768→4` MLP (`4.21 MB` weights) over live DO | Local DO + 4 CPU workers | — (bandwidth proof) | — | 2.35 s (6 steps) | **14.5 KB** (**`2327.7x`** less than full sync) | **PASS** |
| [`02-webgpu-swarm`](02-webgpu-swarm/) | Real **WGSL compute shaders** in `/train` browser tabs + live DO coordinator (zero backprop) | 4 headless Chrome **`metal-3`** WebGPU tabs | **92.5%** | **+73.0 pts** | **2.31 s** (**`3330.4 evals/s`**) | **13.1 KB** (`40.8x` less than full sync) | **PASS** |
| [`03-frozen-ternary`](03-frozen-ternary/) | Frozen 512-bit binary vocab + strict `{-1,0,+1}` **`ΣΔ` ternary** (`8.1 KB` `.tbin`, `0` linear multiplies) | 1 CPU core | **96.0%** | **+74.0 pts** | `70,811 cmds/s` (`14.1 us/cmd`) | **`8.1 KB`** (`16.0x` vs FP32) | **PASS** |
| [`04-es-mlx-lora`](04-es-mlx-lora/) | Backprop-free `LOO-ROLL` on **`Qwen3.5-4B-MLX-4bit`** LoRA (`282k` params) vs Backprop Adam (`98.0%`) | Apple Metal MLX (`3.23 GB` peak) | **87.0%** | **+51.0 pts** | 70.63 s (`1.42x` less peak RAM @ b=4) | `1.13 MB` LoRA (`0.007%` of 4B) | **PASS** |

---

## Live site

Deployed at **[train.customer0.dev](https://train.customer0.dev)** (live Cloudflare Durable Object + browser WebGPU demo, `/results.json`, `/llms.txt`).

---

## Reproduce

```bash
node 01-seed-swarm/test.mjs && node 01-seed-swarm/run.mjs
node 02-webgpu-swarm/test.mjs && node 02-webgpu-swarm/run.mjs
node 03-frozen-ternary/test.mjs && node 03-frozen-ternary/run.mjs
MLX_MODEL_PATH=mlx-community/Qwen3.5-4B-MLX-4bit python3 04-es-mlx-lora/test.py
python3 gate.py
```

Read [`CONTRACT.md`](CONTRACT.md) for the gate rules, and [`notes/`](notes/) for honest limits.
