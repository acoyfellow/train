# 04-es-mlx-lora

**Backprop-free `LOO-ROLL` over a real 4B-parameter LLM LoRA (`Qwen3.5-4B-MLX-4bit`) on Apple Silicon Metal — compared head-to-head against standard Backprop LoRA.**

Attaches `rank=8` LoRA adapters (`282,624` trainable params, `0.007%` of the 4B model) to `layers[31].mlp.{gate_proj, up_proj, down_proj}` of `Qwen3.5-4B-MLX-4bit` and trains them on the frozen `bench/` (`400` train / `200` held-out test) with zero `mx.grad` / `value_and_grad` / optimizer state, then verifies the trained LoRA end-to-end through all 32 layers from raw token IDs.

---

## Results (from `results.json`)

| Method (`Qwen3.5-4B-MLX-4bit`, `layers[31].mlp` rank-8 LoRA) | Test acc | Delta vs base | Test loss | Adversarial `safe_read` | Wall time | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|
| Zero-shot (`enable_thinking=False`) | 36.0% | — | 1.333 | 4 / 29 (13.8%) | — | — |
| **Backprop-free `LOO-ROLL` LoRA** (`240` steps, `64` pop) | **87.0%** | **+51.0 pts** | **0.534** | 15 / 29 (51.7%) | 70.63 s | **3.225 GB** |
| **Standard Backprop LoRA** (`nn.value_and_grad` + Adam, `80` steps) | **98.0%** | **+62.0 pts** | **0.060** | 29 / 29 (100.0%) | **1.49 s** | 2.614 GB |

- **End-to-end 32-layer verification:** cached post-attention training path matched full 32-layer end-to-end `model(input_ids)` evaluation with `loss_diff = 0.001864`.

### Two real hardware/autograd findings

1. **Fused `CustomKernel` VJP block (`Qwen3.5-4B` DeltaNet layers):** 24 of `Qwen3.5-4B`'s 32 layers are Gated DeltaNet linear-attention layers (`is_linear=True`). Putting LoRA on `layer[29]` upstream of `layer[30]`:
   - **Forward-only ES:** succeeds natively.
   - **Backprop (`nn.value_and_grad`):** crashes with `ValueError: [Primitive::vjp] Not implemented for CustomKernel.`
2. **Full-sequence Metal peak memory (`seq_len=256, vocab=248,320`):**
   - At `batch=4`: Forward-only ES peak **`3.755 GB`** vs Backprop LoRA+Adam **`5.323 GB`** (**`1.568 GB` saved**, **`1.42x`** lower peak memory).
   - At `batch=8`: Both exceed 6 GB (`7.465 GB` vs `7.092 GB`) because materializing the `[8, 256, 248320]` full-vocab logit tensor dominates peak memory before backprop even starts.

---

## Run it

```bash
MLX_MODEL_PATH=mlx-community/Qwen3.5-4B-MLX-4bit python3 04-es-mlx-lora/test.py
MLX_MODEL_PATH=mlx-community/Qwen3.5-4B-MLX-4bit python3 04-es-mlx-lora/run.py
```
