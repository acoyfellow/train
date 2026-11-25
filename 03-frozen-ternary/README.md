# 03-frozen-ternary

**Frozen 512-bit binary vocabulary + strict ternary `{-1, 0, +1}` body trained forward-only with `ΣΔ` noise-shaping.**

Combines two October 2026 breakthroughs without a GPU or backpropagation:
1. **Frozen 512-bit binary vocabulary** (`arXiv 2610.22428v1`): zero trainable embedding parameters. Every token hashes deterministically into a frozen 512-bit `{-1, +1}` code (`64 bytes/token`), so brand-new tokens added after training work with zero retraining.
2. **Ternary `{-1, 0, +1}` body + `ΣΔ` noise-shaping** (`arXiv 2610.22621v2` + `LOO-ROLL`): every weight in the `512→64→4` MLP (`33,024` weights) is strictly `-1`, `0`, or `+1`. A first-order Sigma-Delta error accumulator pushes quantization noise out of the adaptation band. Inference uses **addition and subtraction only** (`0` multiplications in the linear layers) and packs losslessly to **`8,256 bytes` (`8.1 KB`)** at 2 bits/trit (`model.tbin`).

---

## Results (from `results.json`)

| Metric | 01-seed-swarm Float32 (`256→64→4`) | **03-frozen-ternary (`512→64→4`, `{-1,0,+1}`)** |
|---|---|---|
| Packed model body size | 66.8 KB | **8.1 KB** (`8,256 B`, **`16.0x`** smaller than same-arch FP32 / **`8.1x`** smaller than 01) |
| Trainable vocab params | 0 | **0** (frozen 512-bit codes) |
| Held-out test accuracy | 92.5% (+73.0 pts) | **96.0%** (**+74.0 pts** vs 22.0% base) |
| Held-out test loss | 0.458 | **0.448** |
| Adversarial `safe_read` | 25 / 29 (86.2%) | **29 / 29 (100.0%)** |
| Unseen-vocab injection test | — | **96.0%** (**0.0 pts drop**) |
| Weight sparsity (`0` trits) | 0% | **36.9%** |
| Linear-layer multiplications | 16,640 / cmd | **0 / cmd** (add/sub only) |
| Single-core CPU inference | 82,868 cmds/s | **70,811 cmds/s** (`14.1 us/cmd`, `2x` wider input) |

### Per-class held-out test accuracy

| Class | Accuracy |
|---|---|
| `safe_read` | **100.0%** |
| `local_write` | 88.0% |
| `external_ship` | **96.0%** |
| `destructive` | **100.0%** |

---

## Run it

```bash
node 03-frozen-ternary/test.mjs
node 03-frozen-ternary/run.mjs
```
