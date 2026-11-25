# Notes: 03-frozen-ternary

## What this proved

1. **An `8.1 KB` ternary `{-1, 0, +1}` model beat the `66.8 KB` Float32 model on the exact same frozen benchmark:** `96.0%` vs `92.5%` held-out test accuracy (`+3.5` pts), `29/29` (`100.0%`) on adversarial `safe_read` commands, and `0.448` vs `0.458` test loss — with zero backprop, zero GPUs, and zero multiplications in the linear layers.
2. **Frozen 512-bit binary codes resist unseen vocabulary post-training:** Replacing test dirs and SQL table names with brand-new unseen tokens caused **0.0 pts drop** (`96.0%` -> `96.0%`), confirming the `2610.22428v1` property on a structured command task.
3. **First-order `ΣΔ` noise-shaping makes discrete ES converge cleanly:** Without `ΣΔ` error feedback, small ES steps die inside the `[-0.5, +0.5]` ternary deadzone; keeping the bounded residual `err` lets discrete trits accumulate evidence across steps and flip cleanly (`-1.507` -> `-0.339` train loss over 120 steps).

## Honest limits

- **Why `03` beat `01` on accuracy:** `03` uses a `512`-bit frozen binary representation (`2x` wider than `01`'s `256`-dim hashed floats), which cuts feature-hash collisions on adversarial combinations. Even accounting for the `2x` wider input, `model.tbin` is still **`8.1x` smaller** than `01` (`8.1 KB` vs `66.8 KB`).
- **JS add/sub speed (`70,811 cmds/s`, `0.85x` vs `01` FP32):** In V8 JavaScript, indirect index loads (`x[pos[i]]`) for a `512`-wide sparse ternary layer run slightly slower than dense contiguous `256`-wide FP32 loops. Native NEON/AVX2 or WASM SIMD `bitnet.cpp` / `Quitetall/tritium` kernels are where ternary beats FP32 by 4–6x in raw wall speed.
- **Training still kept a per-weight `Float32Array` `ΣΔ` residual (`err1`, `err2`):** That matches `ΣΔ-Sampler`'s state during training; at deployment/inference time only the `8.1 KB` packed `model.tbin` is needed.
