# Notes: 04-es-mlx-lora

## What this proved

1. **Backprop-free `LOO-ROLL` trains a real 4B-parameter LLM LoRA from `36.0%` to `87.0%` (`+51.0` pts) on Apple Silicon Metal under `3.23 GB` peak GPU memory:** No `mx.grad`, no `nn.value_and_grad`, no Adam state. Verified end-to-end through all 32 layers of `Qwen3.5-4B-MLX-4bit` (`cached_vs_full32_loss_diff = 0.001864`).
2. **Dimensional scaling of rank-1 perturbations is mandatory on LLM layers:** Our first unnormalized run (`sigma=0.04`, raw `N(0,1)` outer products on `2560 x 9216`) immediately exploded logits and diverged (`36.0% -> 26.5%`). Scaling `u` by `1/sqrt(in_dim)` and `v` by `1/sqrt(out_dim)` fixed convergence completely (`-1.324 -> -0.438` monotonic descent over 240 steps).
3. **Real-world autograd advantage — fused `CustomKernel` layers:** `24/32` layers of `Qwen3.5-4B` use a fused Metal DeltaNet `CustomKernel` that lacks a backward VJP in MLX (`ValueError: [Primitive::vjp] Not implemented for CustomKernel`). Forward-only ES trains right through non-differentiable or custom-kernel blocks without writing backward passes.
4. **Real memory savings at `batch=4, seq=256`:** Forward-only ES peaked at **`3.755 GB`** vs **`5.323 GB`** for Backprop+Adam (**`1.568 GB` saved**, `1.42x` less peak RAM).

## Honest limits (where backprop wins decisively)

- **On a differentiable supervised single-layer LoRA, Backprop+Adam crushed ES:** `98.0%` vs `87.0%` test accuracy (`29/29` vs `15/29` adversarial `safe_read`), `0.060` vs `0.534` test loss, and **`1.49 s` vs `70.63 s`** (`47x` faster wall clock!). When exact gradients exist and fit in RAM, use backprop.
- **Full-vocab logits dominate memory at larger batches:** At `batch=8, seq=256, vocab=248,320`, both ES (`7.465 GB`) and Backprop (`7.092 GB`) exceed the `6 GB` budget unless chunked cross-entropy is used (and `batch=8` ES suffered a `599s` wall spike during the run due to macOS memory/sleep pressure).
- **Where ES over MLX LoRA actually wins:** non-differentiable rewards (test pass/fail, compiler exit codes, agent tool-use trajectories), layers with custom Metal/CUDA kernels lacking VJP, or distributed seed-replay across many consumer laptops where gradients cannot be centralized.
- **Hardware note:** Home LAN (`10.0.0.123` M4 Air / `10.0.0.158` iMac) was offline during this run, so `04-es-mlx-lora` ran against the existing local read-only `Qwen3.5-4B-MLX-4bit` model on M4 Pro Metal while enforcing the same `<= 6 GB` peak GPU cap (`3.225 GB` peak).
