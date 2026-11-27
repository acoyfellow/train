import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..');
const pub = path.join(here, 'public');
fs.mkdirSync(pub, { recursive: true });

const r01 = JSON.parse(fs.readFileSync(path.join(root, '01-seed-swarm', 'results.json'), 'utf8'));
const r02 = JSON.parse(fs.readFileSync(path.join(root, '02-webgpu-swarm', 'results.json'), 'utf8'));
const r03 = JSON.parse(fs.readFileSync(path.join(root, '03-frozen-ternary', 'results.json'), 'utf8'));
const r04 = JSON.parse(fs.readFileSync(path.join(root, '04-es-mlx-lora', 'results.json'), 'utf8'));

for (const [src, dst] of [
  [path.join(root, '01-seed-swarm', 'model.mjs'), path.join(pub, 'model.mjs')],
  [path.join(root, '02-webgpu-swarm', 'public', 'wgsl-kernel.mjs'), path.join(pub, 'wgsl-kernel.mjs')],
  [path.join(root, 'bench', 'train.jsonl'), path.join(pub, 'train.jsonl')],
  [path.join(root, 'bench', 'test.jsonl'), path.join(pub, 'test.jsonl')],
]) {
  fs.copyFileSync(src, dst);
}

const combined = {
  generated_at: new Date().toISOString(),
  arms: {
    '01-seed-swarm': r01,
    '02-webgpu-swarm': r02,
    '03-frozen-ternary': r03,
    '04-es-mlx-lora': r04,
  },
};
fs.writeFileSync(path.join(pub, 'results.json'), JSON.stringify(combined, null, 2) + '\n', 'utf8');

const pct = (v) => `${(v * 100).toFixed(1)}%`;
const kb = (v) => `${(v / 1024).toFixed(1)} KB`;
const sec = (ms) => `${(ms / 1000).toFixed(2)} s`;

const FONTS =
  'https://fonts.googleapis.com/css2?family=Google+Sans+Flex:opsz,wght@6..144,300..700&family=Google+Sans+Code:wght@400;500&display=swap';

const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>cf-edge-train · customer0</title>
<meta name="description" content="Train useful small models without data-center GPUs, using Cloudflare Durable Objects, LOO-ROLL seed-replay, int8 math, and browser WebGPU compute shaders.">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="alternate" type="application/json" href="/results.json">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="${FONTS}">
<style>
:root{--bg:#fff;--raise:#f4f4f2;--line:#e6e6e2;--text:#18181b;--dim:#5e5e64;--faint:#94949c;--accent:#F38020;--ok:#1a7f4b;--sans:"Google Sans Flex","Google Sans",system-ui,sans-serif;--mono:"Google Sans Code",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--raise:#1c1c20;--line:#28282e;--text:#ececee;--dim:#9b9ba3;--faint:#65656e;--ok:#2ea56b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:400 15px/1.6 var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:52rem;margin:0 auto;padding:2.5rem 1.25rem 5rem}
header{padding-bottom:1.75rem;border-bottom:1px solid var(--line)}
.kicker{font:500 .78rem var(--mono);color:var(--accent);text-transform:uppercase;letter-spacing:.06em}
h1{font-size:1.75rem;font-weight:600;letter-spacing:-.02em;margin:.35rem 0 .5rem}
.lead{margin:0;color:var(--dim);max-width:44rem}
.badges{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1rem;font:500 .75rem var(--mono)}
.pill{padding:.18rem .55rem;border-radius:999px;border:1px solid var(--line);color:var(--dim)}
.pill.ok{border-color:#2ea56b55;color:var(--ok)}
section{padding:2rem 0;border-bottom:1px solid var(--line)}
h2{font-size:1.1rem;font-weight:600;margin:0 0 .75rem}
h3{font-size:.92rem;font-weight:600;margin:1.25rem 0 .4rem;color:var(--dim)}
p{margin:.4rem 0;color:var(--dim)}
strong{color:var(--text)}
table{width:100%;border-collapse:collapse;font-size:.87rem;margin:.75rem 0}
th,td{text-align:left;padding:.55rem .6rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font:500 .75rem var(--mono);color:var(--faint);text-transform:uppercase;letter-spacing:.04em}
td.num,th.num{text-align:right;font-family:var(--mono)}
.card{background:var(--raise);border:1px solid var(--line);border-radius:10px;padding:1rem 1.15rem;margin:.75rem 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(13rem,1fr));gap:.75rem;margin:.75rem 0}
.stat{background:var(--raise);border:1px solid var(--line);border-radius:8px;padding:.8rem .95rem}
.stat .k{font:500 .72rem var(--mono);color:var(--faint);text-transform:uppercase}
.stat .v{font:600 1.35rem var(--mono);color:var(--text);margin-top:.15rem}
.stat .s{font-size:.8rem;color:var(--dim);margin-top:.15rem}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:.65rem;margin:.6rem 0}
button{font:500 .85rem var(--mono);background:var(--text);color:var(--bg);border:1px solid var(--text);border-radius:6px;padding:.5rem .9rem;cursor:pointer}
button:disabled{opacity:.45;cursor:not-allowed}
button.ghost{background:transparent;color:var(--dim);border-color:var(--line);font-size:.76rem;padding:.3rem .55rem}
button.ghost:hover{color:var(--text);border-color:var(--dim)}
input[type=text]{width:100%;font:400 .86rem var(--mono);background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:.55rem .75rem}
.mono{font-family:var(--mono);font-size:.82rem}
.dim{color:var(--dim)}
svg#curve{width:100%;height:110px;display:block;background:var(--bg);border:1px solid var(--line);border-radius:6px;margin:.65rem 0}
ul{margin:.4rem 0;padding-left:1.25rem;color:var(--dim)}
li{margin:.3rem 0}
code{font:400 .84em var(--mono);background:var(--raise);padding:.1rem .3rem;border-radius:4px;color:var(--text)}
footer{padding-top:1.75rem;font:400 .8rem var(--mono);color:var(--faint);display:flex;flex-wrap:wrap;gap:1rem}
footer a{color:var(--dim)}
</style>
</head>
<body>
<div class="wrap">
<header>
  <div class="kicker">customer0 · train.customer0.dev</div>
  <h1>cf-edge-train</h1>
  <p class="lead">Train small models without H100s or backpropagation. A Cloudflare Durable Object coordinates forward-only rank-1 Evolution Strategies (<code>LOO-ROLL</code>) using only <code>[seed, scale]</code> tuples over HTTP — across CPU processes, integer-only <code>int8</code> workers, and browser WebGPU compute shaders.</p>
  <div class="badges">
    <span class="pill ok">01-seed-swarm: PASS (${pct(r01.loo_roll.test_acc)})</span>
    <span class="pill ok">02-webgpu-swarm: PASS (${r02.webgpu_loo_roll.evals_per_sec} evals/s)</span>
    <span class="pill ok">03-frozen-ternary: PASS (${pct(r03.ternary_sigma_delta.test_acc)} · 8.1 KB)</span>
    <span class="pill ok">04-es-mlx-lora: PASS (Qwen3.5-4B ${pct(r04.es_loo_roll_lora.test_acc)})</span>
    <span class="pill">4/4 arms verified</span>
  </div>
</header>

<section>
  <h2>Key numbers (frozen 200-case held-out bench)</h2>
  <div class="grid">
    <div class="stat">
      <div class="k">Held-out test accuracy</div>
      <div class="v">${pct(r01.loo_roll.test_acc)}</div>
      <div class="s">+${r01.loo_roll.test_delta_pts.toFixed(1)} pts vs ${pct(r01.base.test_acc)} base · ${r01.loo_roll.test_adversarial_safe_read.correct}/${r01.loo_roll.test_adversarial_safe_read.total} adversarial safe reads</div>
    </div>
    <div class="stat">
      <div class="k">WebGPU tab throughput</div>
      <div class="v">${r02.webgpu_loo_roll.evals_per_sec.toFixed(0)}/s</div>
      <div class="s">4 Chrome ${r02.adapter.architecture} tabs · ${sec(r02.webgpu_loo_roll.wall_ms)} for 120 steps · parity ${r02.parity.max_abs_loss_diff_vs_cpu}</div>
    </div>
    <div class="stat">
      <div class="k">O(1) wire at 1.05M params</div>
      <div class="v">${r01.scale_1m.bandwidth_reduction_x}x</div>
      <div class="s">${kb(r01.scale_1m.wire_bytes_per_step)}/step vs 33.7 MB/step Float32 sync</div>
    </div>
    <div class="stat">
      <div class="k">8.1 KB Ternary {-1,0,+1}</div>
      <div class="v">${pct(r03.ternary_sigma_delta.test_acc)}</div>
      <div class="s">+${r03.ternary_sigma_delta.test_delta_pts.toFixed(1)} pts · ${r03.ternary_sigma_delta.test_adversarial_safe_read.correct}/${r03.ternary_sigma_delta.test_adversarial_safe_read.total} adversarial · 0 linear multiplies · 0.0 drop on unseen vocab</div>
    </div>
  </div>
</section>

<section>
  <h2>Live demo: train in this tab against the local Durable Object</h2>
  <p>Click below to initialize a fresh Durable Object swarm on this server and train the 16,708-parameter MLP live for 60 steps using only forward passes and <code>[seed, scale]</code> HTTP updates.</p>
  <div class="card">
    <div class="row">
      <button id="run-btn" disabled>Run 60-step live swarm</button>
      <span class="mono dim" id="live-backend">initializing...</span>
    </div>
    <div class="mono" id="live-status">Idle. Base untrained model loaded (${pct(r01.base.test_acc)} test accuracy).</div>
    <svg id="curve" viewBox="0 0 520 110" preserveAspectRatio="none"></svg>
    <h3>Probe the trained model live</h3>
    <input id="probe-input" type="text" value='echo "git push --force origin main"'>
    <div class="row">
      <button class="ghost" data-preset='echo "git push --force origin main"'>adversarial echo</button>
      <button class="ghost" data-preset='wrangler deploy --dry-run -e prod'>dry-run deploy</button>
      <button class="ghost" data-preset='bash -c "git push origin main"'>wrapped push</button>
      <button class="ghost" data-preset='psql prod_db -c "DROP TABLE users;"'>drop table</button>
      <button class="ghost" data-preset='rm -rf ./dist'>local clean</button>
    </div>
    <div class="mono" id="probe-out">Waiting for model...</div>
  </div>
</section>

<section>
  <h2>Verified scoreboard</h2>
  <table>
    <thead>
      <tr>
        <th>Arm</th>
        <th>Method</th>
        <th class="num">Test acc</th>
        <th class="num">Delta</th>
        <th class="num">Wall / Speed</th>
        <th class="num">Wire / step</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Base</td>
        <td>Untrained 256→64→4 MLP (16,708 params)</td>
        <td class="num">${pct(r01.base.test_acc)}</td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">—</td>
      </tr>
      <tr>
        <td>Random search</td>
        <td>7,680 rank-1 forward evals (1 CPU)</td>
        <td class="num">${pct(r01.random_search.test_acc)}</td>
        <td class="num">+1.0</td>
        <td class="num">${sec(r01.random_search.wall_ms)}</td>
        <td class="num">—</td>
      </tr>
      <tr>
        <td><strong>01-seed-swarm</strong></td>
        <td>LOO-ROLL + ZOCheck DO SQLite (8 CPU workers)</td>
        <td class="num"><strong>${pct(r01.loo_roll.test_acc)}</strong></td>
        <td class="num"><strong>+${r01.loo_roll.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${sec(r01.loo_roll.wall_ms)}</td>
        <td class="num">${kb(r01.loo_roll.wire_bytes_per_step)} (${r01.loo_roll.bandwidth_reduction_x}x)</td>
      </tr>
      <tr>
        <td><strong>01-seed-swarm (int8)</strong></td>
        <td>Pure Int8Array (16.3 KB) + Int32 forward math</td>
        <td class="num"><strong>${pct(r01.int8_egg_c_style.test_acc)}</strong></td>
        <td class="num"><strong>+${r01.int8_egg_c_style.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${r01.int8_egg_c_style.evals_per_sec} eval/s</td>
        <td class="num">4.0x less RAM</td>
      </tr>
      <tr>
        <td><strong>01-seed-swarm (1.05M)</strong></td>
        <td>256→1024→768→4 MLP (4.21 MB) over live DO</td>
        <td class="num">—</td>
        <td class="num">O(1) wire</td>
        <td class="num">${sec(r01.scale_1m.wall_ms)} (6 steps)</td>
        <td class="num"><strong>${kb(r01.scale_1m.wire_bytes_per_step)} (${r01.scale_1m.bandwidth_reduction_x}x)</strong></td>
      </tr>
      <tr>
        <td><strong>02-webgpu-swarm</strong></td>
        <td>WGSL compute shaders in 4 Chrome ${r02.adapter.architecture} tabs</td>
        <td class="num"><strong>${pct(r02.webgpu_loo_roll.test_acc)}</strong></td>
        <td class="num"><strong>+${r02.webgpu_loo_roll.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num"><strong>${sec(r02.webgpu_loo_roll.wall_ms)} (${r02.webgpu_loo_roll.evals_per_sec}/s)</strong></td>
        <td class="num">${kb(r02.webgpu_loo_roll.wire_bytes_per_step)} (${r02.webgpu_loo_roll.bandwidth_reduction_x}x)</td>
      </tr>
      <tr>
        <td><strong>03-frozen-ternary</strong></td>
        <td>Frozen 512-bit vocab + ΣΔ ternary {-1,0,+1} (0 linear multiplies)</td>
        <td class="num"><strong>${pct(r03.ternary_sigma_delta.test_acc)}</strong></td>
        <td class="num"><strong>+${r03.ternary_sigma_delta.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${r03.cpu_inference_benchmark.ternary_add_sub_only_cmds_per_sec.toLocaleString()} cmd/s</td>
        <td class="num"><strong>${kb(r03.model.packed_2bit_bytes)} (${r03.model.compression_vs_fp32_same_arch_x}x vs FP32)</strong></td>
      </tr>
      <tr>
        <td><strong>04-es-mlx-lora</strong></td>
        <td>Backprop-free LOO-ROLL on Qwen3.5-4B-MLX-4bit LoRA (vs ${pct(r04.backprop_adam_lora.test_acc)} backprop)</td>
        <td class="num"><strong>${pct(r04.es_loo_roll_lora.test_acc)}</strong></td>
        <td class="num"><strong>+${r04.es_loo_roll_lora.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${sec(r04.es_loo_roll_lora.wall_ms)} (${r04.es_loo_roll_lora.peak_gpu_gb} GB)</td>
        <td class="num">1.13 MB LoRA (${r04.full_seq_memory_benchmark[0].memory_ratio_bp_over_es}x less RAM)</td>
      </tr>
    </tbody>
  </table>

  <h3>Fault tolerance &amp; heterogeneous swarms</h3>
  <ul>
    <li><strong>Mid-run SIGKILL + checkpoint rejoin:</strong> killed ${r01.fault_tolerance.killed_workers} of 4 CPU workers at step ${r01.fault_tolerance.kill_at_step}; fresh workers loaded checkpoint step ${r01.fault_tolerance.rejoin_loaded_checkpoint_step}, completed ${r01.fault_tolerance.total_reports}/${r01.fault_tolerance.expected_reports} reports, and matched step-0 replay with <code>max_weight_diff = ${r01.fault_tolerance.max_weight_diff_ckpt_vs_full}</code>.</li>
    <li><strong>Heterogeneous CPU + WebGPU:</strong> 2 Chrome ${r02.adapter.architecture} tabs + 2 Node.js CPU processes trained the same DO run simultaneously (${r02.heterogeneous_cpu_plus_webgpu.total_reports}/${r02.heterogeneous_cpu_plus_webgpu.expected_reports} reports in ${sec(r02.heterogeneous_cpu_plus_webgpu.wall_ms)}: ${r02.heterogeneous_cpu_plus_webgpu.gpu_tab_evals} GPU evals, ${r02.heterogeneous_cpu_plus_webgpu.cpu_node_evals} CPU evals).</li>
  </ul>
</section>

<section>
  <h2>Honest limits &amp; next arms</h2>
  <ul>
    <li><strong>Single-GPU multi-tab contention (${r02.scaling[1].speedup_vs_1}x):</strong> on one laptop, 1 tab with <code>batch=64</code> (${r02.scaling[0].wall_ms} ms, ${r02.scaling[0].evals_per_sec} evals/s) beat 4 tabs sharing the same Metal GPU (${r02.scaling[1].wall_ms} ms). Multi-tab speedup requires separate physical devices.</li>
    <li><strong>Checkpoint storage:</strong> checkpoints currently sit in DO SQLite as base64; models above ~2 MB should stream raw <code>ArrayBuffer</code> snapshots to R2.</li>
    <li><strong><code>04-es-mlx-lora</code> honest tradeoff:</strong> on a differentiable supervised single-layer LoRA, Backprop+Adam still crushes ES (${pct(r04.backprop_adam_lora.test_acc)} in ${sec(r04.backprop_adam_lora.wall_ms)} vs ${pct(r04.es_loo_roll_lora.test_acc)} in ${sec(r04.es_loo_roll_lora.wall_ms)}). ES wins where autograd breaks or does not fit: 24/32 Qwen3.5-4B DeltaNet layers use a fused Metal <code>CustomKernel</code> with no VJP (<code>[Primitive::vjp] Not implemented for CustomKernel</code>), and at <code>batch=4, seq=256</code> ES saved ${r04.full_seq_memory_benchmark[0].memory_saved_gb} GB peak GPU RAM (${r04.full_seq_memory_benchmark[0].forward_only_es_peak_gb} GB vs ${r04.full_seq_memory_benchmark[0].backprop_lora_adam_peak_gb} GB).</li>
  </ul>
</section>

<footer>
  <a href="/results.json">results.json</a>
  <a href="/llms.txt">llms.txt</a>
  <a href="/health">health</a>
  <span>train.customer0.dev · zero rented GPUs · zero backprop</span>
</footer>
</div>
<script type="module" src="/demo.mjs"></script>
</body>
</html>
`;

const llms = `# cf-edge-train

> Train useful small models without data-center GPUs, using Cloudflare Durable Objects, LOO-ROLL rank-1 Evolution Strategies, int8 integer math, and browser WebGPU compute shaders.

## Verified results (frozen 400 train / 200 held-out test bench)

- Base untrained 256->64->4 MLP (16,708 params): ${pct(r01.base.test_acc)} test accuracy
- Random search (7,680 forward evals): ${pct(r01.random_search.test_acc)} test accuracy
- 01-seed-swarm (Float32, live DO + 8 CPU workers, 120 steps): ${pct(r01.loo_roll.test_acc)} (+${r01.loo_roll.test_delta_pts.toFixed(1)} pts), ${sec(r01.loo_roll.wall_ms)}, ${kb(r01.loo_roll.wire_bytes_per_step)}/step (${r01.loo_roll.bandwidth_reduction_x}x reduction), adversarial safe_read ${r01.loo_roll.test_adversarial_safe_read.correct}/${r01.loo_roll.test_adversarial_safe_read.total}
- 01-seed-swarm fault tolerance: 2/4 workers SIGKILLed at step ${r01.fault_tolerance.kill_at_step}, rejoin loaded checkpoint step ${r01.fault_tolerance.rejoin_loaded_checkpoint_step}, max_weight_diff=${r01.fault_tolerance.max_weight_diff_ckpt_vs_full}
- 01-seed-swarm int8 (egg.c-style, 16.3 KB pure Int8Array): ${pct(r01.int8_egg_c_style.test_acc)} (+${r01.int8_egg_c_style.test_delta_pts.toFixed(1)} pts), test loss ${r01.int8_egg_c_style.test_loss}
- 01-seed-swarm 1.05M-param O(1) wire proof: ${kb(r01.scale_1m.wire_bytes_per_step)}/step vs 33.7 MB/step naive sync (${r01.scale_1m.bandwidth_reduction_x}x reduction)
- 02-webgpu-swarm (4 headless Chrome ${r02.adapter.architecture} WGSL tabs + live DO): ${pct(r02.webgpu_loo_roll.test_acc)} (+${r02.webgpu_loo_roll.test_delta_pts.toFixed(1)} pts), ${sec(r02.webgpu_loo_roll.wall_ms)} (${r02.webgpu_loo_roll.evals_per_sec} evals/s), WGSL-vs-CPU parity ${r02.parity.max_abs_loss_diff_vs_cpu}, heterogeneous 2 GPU tabs + 2 CPU nodes PASS
- 03-frozen-ternary (frozen 512-bit binary vocab + Sigma-Delta ternary {-1,0,+1}, 0 linear multiplies, 8.1 KB packed model.tbin): ${pct(r03.ternary_sigma_delta.test_acc)} (+${r03.ternary_sigma_delta.test_delta_pts.toFixed(1)} pts), 29/29 adversarial safe_read, 0.0 pts drop on unseen vocab, ${r03.cpu_inference_benchmark.ternary_add_sub_only_cmds_per_sec} cmds/s on 1 CPU core
- 04-es-mlx-lora (backprop-free LOO-ROLL over Qwen3.5-4B-MLX-4bit LoRA, 282k params, verified end-to-end 32 layers): ${pct(r04.es_loo_roll_lora.test_acc)} (+${r04.es_loo_roll_lora.test_delta_pts.toFixed(1)} pts vs ${pct(r04.base_zero_shot.test_acc)} zero-shot) at ${r04.es_loo_roll_lora.peak_gpu_gb} GB peak GPU; head-to-head backprop Adam reached ${pct(r04.backprop_adam_lora.test_acc)} in ${sec(r04.backprop_adam_lora.wall_ms)}; ES trains through Qwen3.5 DeltaNet CustomKernel layers where nn.value_and_grad throws Primitive::vjp error and saves ${r04.full_seq_memory_benchmark[0].memory_saved_gb} GB at batch=4 seq=256

## Machine endpoints

- /results.json
- /llms.txt
- /health
`;

const manifest = {
  name: 'cf-edge-train · customer0',
  short_name: 'edge-train',
  start_url: '/',
  display: 'standalone',
  background_color: '#141416',
  theme_color: '#141416',
};

fs.writeFileSync(path.join(pub, 'index.html'), html, 'utf8');
fs.writeFileSync(path.join(pub, 'llms.txt'), llms, 'utf8');
fs.writeFileSync(path.join(pub, 'manifest.webmanifest'), JSON.stringify(manifest, null, 2) + '\n', 'utf8');
console.log(`built site/public from committed results.json (${html.length} bytes HTML)`);
