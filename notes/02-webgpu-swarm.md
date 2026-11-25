# Notes: 02-webgpu-swarm

## What this proved

1. **Browser tabs can train a real model with WGSL compute shaders over a Cloudflare Durable Object:** 4 headless Chrome `metal-3` tabs trained the frozen `bench/` MLP from `19.5%` to **`92.5%`** (`+73.0` pts) in **`2.31 s`** (`3330.4 evals/s`, `6.3x` faster than 8 CPU Node workers), matching CPU `01-seed-swarm` to `4.092e-7` loss diff.
2. **Heterogeneous CPU + WebGPU swarms work out of the box:** 2 Apple `metal-3` tabs and 2 Node.js CPU workers joined the exact same DO run simultaneously and completed all `1,536/1,536` reports in `1.07 s` with natural dynamic load balancing (`~89%` GPU / `~11%` CPU).

## Honest limits

- **Single-GPU multi-tab contention (`0.84x` for 4 tabs vs 1 tab on one laptop):** Opening 4 tabs on the same Mac splits one physical Metal GPU across 4 contexts and increases HTTP round-trips. Real multi-tab speedup requires distinct physical machines (e.g., team laptops/phones).
- **Hidden/background browser tabs throttle timers:** Just like `requestAnimationFrame`, browsers aggressively throttle background tabs unless compute runs inside a dedicated Web Worker / active tab.
- **Weight replay on CPU in tab:** Currently `applyStepLedger` runs in JS between steps and uploads `66.8 KB` to GPU (`device.queue.writeBuffer`). For `> 10M`-param models, the rank-1 outer-product update itself should run as a 3rd WGSL compute shader so weights never leave VRAM.
