# cf-edge-train

**Train useful small models without data-center GPUs, using Cloudflare primitives and commodity hardware.**

Every experiment here is a falsifiable smoke test against the same frozen benchmark (`bench/`), with every headline number backed by a committed `results.json` and checked by `python3 gate.py`. Null results stay visible under `notes/`.

---

## Frozen benchmark (`bench/`)

A 4-class **Agent Action Risk & Routing** task (`safe_read`, `local_write`, `external_ship`, `destructive`) with adversarial phrasing: risky words inside benign commands (`echo "git push --force ..."`, `rg "DROP TABLE ..."`, `wrangler deploy --dry-run`) versus real wrapped commands (`bash -c "git push ..."`, `psql ... "DROP TABLE ..."`).

- **Split:** 400 train (`bench/train.jsonl`) / 200 held-out test (`bench/test.jsonl`), stratified equally across all 4 classes.
- **Zero leakage:** disjoint entity vocabularies (dirs, files, branches, hosts, tables, DBs, packages) and zero exact string overlap, pinned by SHA-256 in `bench/bench.lock`.

---

## Scoreboard

| Arm | Method | Hardware | Held-out test acc | Delta vs base | Wall time | Wire / step | Verdict |
|---|---|---|---|---|---|---|---|
| Base | Untrained 256→64→4 MLP (`16,708` params) | CPU | **19.5%** | — | — | — | Baseline |
| Random search | 7,680 rank-1 forward evals | 1 CPU | **20.5%** | +1.0 pts | 38.2 s | — | Baseline |
| [`01-seed-swarm`](01-seed-swarm/) | **LOO-ROLL** rank-1 ES + **ZOCheck** seed-replay over a Cloudflare **Durable Object** (zero backprop) | Local `wrangler dev` DO + 8 CPU workers | **92.5%** | **+73.0 pts** | **14.5 s** | **22.3 KB** (`48.0x` less than full sync) | **PASS** |
| `02-webgpu-swarm` | Browser-tab WebGPU workers + DO coordinator | Planned | — | — | — | — | Planned |
| `03-frozen-ternary` | 16 MB frozen 512-bit vocab + BitNet b1.58 specialist | Planned | — | — | — | — | Planned |
| `04-mac-autoresearch` | Overnight 3-min MLX loop on M4 Air (<= 6 GB RSS) | Planned | — | — | — | — | Planned |
| `05-es-inference` | LOO-ROLL over inference-only LoRA (MLX / Workers AI) | Planned | — | — | — | — | Planned |

---

## Reproduce

```bash
node 01-seed-swarm/test.mjs
node 01-seed-swarm/run.mjs
python3 gate.py
```

Read [`CONTRACT.md`](CONTRACT.md) for the hardware and gate rules, and [`notes/01-seed-swarm.md`](notes/01-seed-swarm.md) for limits and next steps.
