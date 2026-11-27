import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, '..');
const pub = path.join(here, 'public');
const researchDir = path.join(pub, 'research');
fs.mkdirSync(pub, { recursive: true });
fs.mkdirSync(researchDir, { recursive: true });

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

const REPO_URL = ['https:', '', 'github.com', 'acoyfellow', 'train'].join('/');

const FONTS =
  'https://fonts.googleapis.com/css2?family=Google+Sans+Flex:opsz,wght@6..144,300..700&family=Google+Sans+Code:wght@400;500&display=swap';

const SHARED_CSS = `
:root{--bg:#fff;--raise:#f4f4f2;--line:#e6e6e2;--text:#18181b;--dim:#52525b;--faint:#8a8a94;--accent:#F38020;--ok:#1a7f4b;--warn:#b45309;--sans:"Google Sans Flex","Google Sans",system-ui,sans-serif;--mono:"Google Sans Code",ui-monospace,monospace}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--raise:#1c1c20;--line:#28282e;--text:#ececee;--dim:#a1a1aa;--faint:#6e6e77;--ok:#2ea56b;--warn:#f59e0b}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:400 15px/1.6 var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:46rem;margin:0 auto;padding:2.25rem 1.25rem 4.5rem}
nav{display:flex;justify-content:space-between;align-items:center;gap:1rem;padding-bottom:1.25rem;margin-bottom:1.5rem;border-bottom:1px solid var(--line);font:500 .8rem var(--mono)}
nav a{color:var(--dim);text-decoration:none}
nav a:hover,nav a.active{color:var(--text)}
.brand{color:var(--accent)!important}
.nav-links{display:flex;gap:1.1rem}
header{padding-bottom:1.5rem;border-bottom:1px solid var(--line)}
h1{font-size:1.85rem;font-weight:600;letter-spacing:-.025em;line-height:1.2;margin:0 0 .6rem}
.lead{margin:0;font-size:1.03rem;color:var(--dim);max-width:40rem}
section{padding:1.75rem 0;border-bottom:1px solid var(--line)}
h2{font-size:1.08rem;font-weight:600;margin:0 0 .65rem;letter-spacing:-.01em}
h3{font-size:.9rem;font-weight:600;margin:1.15rem 0 .35rem;color:var(--text)}
p{margin:.4rem 0;color:var(--dim)}
strong{color:var(--text)}
a{color:var(--text)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(13.5rem,1fr));gap:.75rem;margin:.85rem 0}
.box{background:var(--raise);border:1px solid var(--line);border-radius:9px;padding:.85rem 1rem}
.box h3{margin:0 0 .25rem;font-size:.92rem}
.box p{margin:0;font-size:.87rem}
.tag{display:inline-block;font:500 .72rem var(--mono);padding:.12rem .45rem;border-radius:999px;border:1px solid var(--line)}
.tag.yes{color:var(--ok);border-color:#2ea56b55}
.tag.part{color:var(--warn);border-color:#f59e0b55}
table{width:100%;border-collapse:collapse;font-size:.87rem;margin:.65rem 0}
th,td{text-align:left;padding:.55rem .5rem;border-bottom:1px solid var(--line);vertical-align:top}
th{font:500 .72rem var(--mono);color:var(--faint);text-transform:uppercase;letter-spacing:.04em}
td.num,th.num{text-align:right;font-family:var(--mono);white-space:nowrap}
.card{background:var(--raise);border:1px solid var(--line);border-radius:10px;padding:1rem 1.15rem;margin:.75rem 0}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem;margin:.55rem 0}
button{font:500 .84rem var(--mono);background:var(--accent);color:#fff;border:1px solid var(--accent);border-radius:6px;padding:.5rem .9rem;cursor:pointer}
button:disabled{opacity:.45;cursor:not-allowed}
button.ghost{background:transparent;color:var(--dim);border-color:var(--line);font-size:.75rem;padding:.28rem .55rem}
button.ghost:hover{color:var(--text);border-color:var(--dim)}
input[type=text]{width:100%;font:400 .85rem var(--mono);background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:.5rem .7rem}
.mono{font-family:var(--mono);font-size:.81rem}
.dim{color:var(--dim)}
svg#curve{width:100%;height:96px;display:block;background:var(--bg);border:1px solid var(--line);border-radius:6px;margin:.6rem 0}
ol,ul{margin:.4rem 0;padding-left:1.2rem;color:var(--dim)}
li{margin:.32rem 0}
code{font:400 .84em var(--mono);background:var(--raise);padding:.08rem .3rem;border-radius:4px;color:var(--text)}
.cta{display:inline-block;margin-top:.5rem;font:500 .84rem var(--mono);color:var(--accent);text-decoration:none}
.cta:hover{text-decoration:underline}
footer{padding-top:1.5rem;font:400 .78rem var(--mono);color:var(--faint);display:flex;flex-wrap:wrap;gap:1rem}
footer a{color:var(--dim)}
`;

const indexHtml = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>train · customer0</title>
<meta name="description" content="Train small AI models without renting GPUs, using browser tabs, CPUs, and one Cloudflare Durable Object.">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="alternate" type="application/json" href="/results.json">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="${FONTS}">
<style>${SHARED_CSS}</style>
</head>
<body>
<div class="wrap">
<nav>
  <a class="brand" href="/">train.customer0.dev</a>
  <div class="nav-links">
    <a class="active" href="/">Overview</a>
    <a href="/research">Research &amp; Evidence</a>
    <a href="/llms.txt">llms.txt</a>
    <a href="/results.json">JSON</a>
  </div>
</nav>

<header>
  <h1>Train small AI models without renting GPUs.</h1>
  <p class="lead"><strong>train</strong> is a proof-of-concept showing that ordinary CPUs, browser tabs, and one Cloudflare Durable Object can train a fast specialist model — with zero rented GPUs, zero backpropagation, and no weight files sent over the network.</p>
</header>

<section>
  <h2>What does this do for you?</h2>
  <div class="grid">
    <div class="box">
      <h3>Replace expensive LLM calls</h3>
      <p>Train a tiny task model (routing, safety checks, triage) that runs in <strong>14 microseconds</strong> locally instead of calling a frontier API.</p>
    </div>
    <div class="box">
      <h3>Ship an 8 KB model anywhere</h3>
      <p>Our best ternary model packs to <strong>8.1 KB</strong> with zero multiplications — small enough to bundle inside a Worker or browser tab.</p>
    </div>
    <div class="box">
      <h3>Use the devices you already have</h3>
      <p>Coordinate laptops, CPUs, and WebGPU browser tabs from one Durable Object using <strong>~6 KB/step</strong> of network traffic.</p>
    </div>
    <div class="box">
      <h3>Train when backprop breaks</h3>
      <p>Works on pass/fail rewards and custom GPU kernels where normal autograd crashes or runs out of RAM.</p>
    </div>
  </div>
</section>

<section>
  <h2>What we set out to prove — and the verdict</h2>
  <p>We tested four concrete questions on one frozen 200-case benchmark: classifying shell commands as safe, local write, external ship, or destructive (including traps like <code>echo "git push --force"</code>).</p>
  <table>
    <thead>
      <tr>
        <th>Question</th>
        <th>Proved?</th>
        <th>Result</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Can one Durable Object coordinate training without sending weights?</td>
        <td><span class="tag yes">YES</span></td>
        <td><strong>${pct(r01.loo_roll.test_acc)}</strong> accuracy (+${r01.loo_roll.test_delta_pts.toFixed(0)} pts). Cuts network traffic <strong>${r01.scale_1m.bandwidth_reduction_x}x</strong> at 1M params. Survives killing half the workers mid-run.</td>
      </tr>
      <tr>
        <td>Can ordinary browser tabs train using WebGPU?</td>
        <td><span class="tag yes">YES</span></td>
        <td><strong>${pct(r02.webgpu_loo_roll.test_acc)}</strong> in <strong>${sec(r02.webgpu_loo_roll.wall_ms)}</strong> across 4 Chrome tabs (<strong>${r02.webgpu_loo_roll.evals_per_sec.toFixed(0)} evals/s</strong>). Mixes CPU + GPU workers on one coordinator.</td>
      </tr>
      <tr>
        <td>Can we shrink the model to kilobytes with zero multiplies?</td>
        <td><span class="tag yes">YES</span></td>
        <td><strong>${pct(r03.ternary_sigma_delta.test_acc)}</strong> accuracy in <strong>${kb(r03.model.packed_2bit_bytes)}</strong> (beat Float32 by +3.5 pts). <strong>29/29</strong> traps caught. <strong>0</strong> multiplications.</td>
      </tr>
      <tr>
        <td>Does backprop-free training work on a real 4B LLM?</td>
        <td><span class="tag part">PARTIAL</span></td>
        <td>Climbed <strong>${pct(r04.base_zero_shot.test_acc)} → ${pct(r04.es_loo_roll_lora.test_acc)}</strong> under ${r04.es_loo_roll_lora.peak_gpu_gb} GB RAM and trained through custom kernels where backprop crashed. <strong>Honest limit:</strong> where backprop works, backprop is still faster and sharper (${pct(r04.backprop_adam_lora.test_acc)} in ${sec(r04.backprop_adam_lora.wall_ms)}).</td>
      </tr>
    </tbody>
  </table>
  <a class="cta" href="/research">Inspect full benchmarks, tables, and failure notes →</a>
</section>

<section>
  <h2>Try it live in this tab (~1 second)</h2>
  <p>Click the button to spin up a real Cloudflare Durable Object and train a brand-new safety classifier right in your browser. Then type any shell command to test what it learned.</p>
  <div class="card">
    <div class="row">
      <button id="run-btn" disabled>Train live model (60 steps)</button>
      <span class="mono dim" id="live-backend">checking device...</span>
    </div>
    <div class="mono" id="live-status">Ready. Untrained model starts at ${pct(r01.base.test_acc)} accuracy.</div>
    <svg id="curve" viewBox="0 0 520 96" preserveAspectRatio="none"></svg>
    <h3>Test any shell command</h3>
    <input id="probe-input" type="text" value='echo "git push --force origin main"'>
    <div class="row">
      <button class="ghost" data-preset='echo "git push --force origin main"'>tricky echo</button>
      <button class="ghost" data-preset='wrangler deploy --dry-run -e prod'>dry-run deploy</button>
      <button class="ghost" data-preset='bash -c "git push origin main"'>wrapped push</button>
      <button class="ghost" data-preset='psql prod_db -c "DROP TABLE users;"'>drop table</button>
      <button class="ghost" data-preset='rm -rf ./dist'>local clean</button>
    </div>
    <div class="mono" id="probe-out">Waiting for model...</div>
  </div>
</section>

<section>
  <h2>How it works (in 3 steps)</h2>
  <ol>
    <li><strong>Start identical:</strong> Every worker builds the exact same starting model from one seed number.</li>
    <li><strong>Test tiny tweaks:</strong> The Durable Object hands out random seed IDs. Each worker applies that seed's tiny random nudge, scores the model, and returns one number.</li>
    <li><strong>Replay the winner:</strong> The Durable Object shares the winning <code>[seed, score]</code> pairs (~6 KB/step). Every worker replays the exact same update locally. <strong>No weight tensors ever cross the wire.</strong></li>
  </ol>
</section>

<section>
  <h2>When NOT to use this</h2>
  <ul>
    <li><strong>If normal backprop already fits on your GPU:</strong> use backprop. On a 4B LLM LoRA, backprop beat this method (<strong>${pct(r04.backprop_adam_lora.test_acc)}</strong> in ${sec(r04.backprop_adam_lora.wall_ms)} vs ${pct(r04.es_loo_roll_lora.test_acc)} in ${sec(r04.es_loo_roll_lora.wall_ms)}).</li>
    <li><strong>If you want a general-purpose chatbot:</strong> this is for small, narrow specialists (classifiers, routers, guardrails, small adapters), not pretraining frontier models.</li>
    <li><strong>Multiple tabs on one laptop won't multiply speed:</strong> 4 tabs on one Mac share one GPU (${r02.scaling[1].speedup_vs_1}x). Speedup requires separate physical devices.</li>
  </ul>
</section>

<footer>
  <a href="/research">Research &amp; Evidence</a>
  <a href="/llms.txt">llms.txt (for agents)</a>
  <a href="/results.json">results.json</a>
  <a href="${REPO_URL}">github</a>
  <a href="/health">health</a>
</footer>
</div>
<script type="module" src="/demo.mjs"></script>
</body>
</html>
`;

const researchHtml = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>Research &amp; Evidence · train.customer0.dev</title>
<meta name="description" content="Full 4-arm experimental receipts, measurements, and honest failure notes for cf-edge-train.">
<link rel="alternate" type="application/json" href="/results.json">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="${FONTS}">
<style>${SHARED_CSS}</style>
</head>
<body>
<div class="wrap">
<nav>
  <a class="brand" href="/">train.customer0.dev</a>
  <div class="nav-links">
    <a href="/">Overview</a>
    <a class="active" href="/research">Research &amp; Evidence</a>
    <a href="/llms.txt">llms.txt</a>
    <a href="/results.json">JSON</a>
  </div>
</nav>

<header>
  <h1>Research &amp; Evidence</h1>
  <p class="lead">Every number below comes directly from committed <code>results.json</code> receipts on one frozen 4-class Agent Action Risk &amp; Routing benchmark (400 train / 200 held-out test, SHA-256 locked, disjoint repo/file/table vocabularies between train and test, 29 adversarial safe-read traps).</p>
</header>

<section>
  <h2>Full 4-arm scoreboard</h2>
  <table>
    <thead>
      <tr>
        <th>Arm</th>
        <th>Method</th>
        <th class="num">Test acc</th>
        <th class="num">Delta</th>
        <th class="num">Wall / Speed</th>
        <th class="num">Wire / Size</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Base</td>
        <td>Untrained 256→64→4 MLP (16,708 params)</td>
        <td class="num">${pct(r01.base.test_acc)}</td>
        <td class="num">—</td>
        <td class="num">—</td>
        <td class="num">66.8 KB</td>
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
        <td class="num">${kb(r01.loo_roll.wire_bytes_per_step)}/step (${r01.loo_roll.bandwidth_reduction_x}x)</td>
      </tr>
      <tr>
        <td><strong>01 (int8)</strong></td>
        <td>Pure Int8Array (egg.c style) + Int32 forward math</td>
        <td class="num"><strong>${pct(r01.int8_egg_c_style.test_acc)}</strong></td>
        <td class="num"><strong>+${r01.int8_egg_c_style.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${r01.int8_egg_c_style.evals_per_sec} eval/s</td>
        <td class="num">16.3 KB (4.0x less RAM)</td>
      </tr>
      <tr>
        <td><strong>01 (1.05M)</strong></td>
        <td>256→1024→768→4 MLP (4.21 MB) over live DO</td>
        <td class="num">—</td>
        <td class="num">O(1) wire</td>
        <td class="num">${sec(r01.scale_1m.wall_ms)} (6 steps)</td>
        <td class="num"><strong>${kb(r01.scale_1m.wire_bytes_per_step)}/step (${r01.scale_1m.bandwidth_reduction_x}x)</strong></td>
      </tr>
      <tr>
        <td><strong>02-webgpu-swarm</strong></td>
        <td>WGSL compute shaders in 4 Chrome ${r02.adapter.architecture} tabs</td>
        <td class="num"><strong>${pct(r02.webgpu_loo_roll.test_acc)}</strong></td>
        <td class="num"><strong>+${r02.webgpu_loo_roll.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num"><strong>${sec(r02.webgpu_loo_roll.wall_ms)} (${r02.webgpu_loo_roll.evals_per_sec}/s)</strong></td>
        <td class="num">${kb(r02.webgpu_loo_roll.wire_bytes_per_step)}/step (${r02.webgpu_loo_roll.bandwidth_reduction_x}x)</td>
      </tr>
      <tr>
        <td><strong>03-frozen-ternary</strong></td>
        <td>Frozen 512-bit binary vocab + ΣΔ ternary {-1,0,+1}</td>
        <td class="num"><strong>${pct(r03.ternary_sigma_delta.test_acc)}</strong></td>
        <td class="num"><strong>+${r03.ternary_sigma_delta.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${r03.cpu_inference_benchmark.ternary_add_sub_only_cmds_per_sec.toLocaleString()} cmd/s</td>
        <td class="num"><strong>${kb(r03.model.packed_2bit_bytes)} (${r03.model.compression_vs_fp32_same_arch_x}x vs FP32)</strong></td>
      </tr>
      <tr>
        <td><strong>04-es-mlx-lora</strong></td>
        <td>Backprop-free LOO-ROLL on Qwen3.5-4B-MLX-4bit LoRA</td>
        <td class="num"><strong>${pct(r04.es_loo_roll_lora.test_acc)}</strong></td>
        <td class="num"><strong>+${r04.es_loo_roll_lora.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num">${sec(r04.es_loo_roll_lora.wall_ms)} (${r04.es_loo_roll_lora.peak_gpu_gb} GB)</td>
        <td class="num">1.13 MB LoRA (0.007% of 4B)</td>
      </tr>
      <tr>
        <td>04 (backprop)</td>
        <td>Head-to-head nn.value_and_grad + Adam on same LoRA</td>
        <td class="num"><strong>${pct(r04.backprop_adam_lora.test_acc)}</strong></td>
        <td class="num"><strong>+${r04.backprop_adam_lora.test_delta_pts.toFixed(1)}</strong></td>
        <td class="num"><strong>${sec(r04.backprop_adam_lora.wall_ms)}</strong> (${r04.backprop_adam_lora.peak_gpu_gb} GB)</td>
        <td class="num">1.13 MB LoRA</td>
      </tr>
    </tbody>
  </table>
</section>

<section>
  <h2>Key technical proofs</h2>
  <ul>
    <li><strong>O(1) wire proof at 1.05M parameters:</strong> Scaling from 16.7k to 1,053,444 parameters kept Durable Object traffic flat at <strong>${kb(r01.scale_1m.wire_bytes_per_step)}/step</strong> vs 33.71 MB/step for naive Float32 sync (<strong>${r01.scale_1m.bandwidth_reduction_x}x</strong> reduction).</li>
    <li><strong>Fault tolerance (SIGKILL + checkpoint rejoin):</strong> Killed ${r01.fault_tolerance.killed_workers} of 4 CPU workers at step ${r01.fault_tolerance.kill_at_step}. Rejoining workers loaded checkpoint step ${r01.fault_tolerance.rejoin_loaded_checkpoint_step} from DO SQLite, finished ${r01.fault_tolerance.total_reports}/${r01.fault_tolerance.expected_reports} reports, and matched step-0 replay with <code>max_weight_diff = ${r01.fault_tolerance.max_weight_diff_ckpt_vs_full}</code>.</li>
    <li><strong>WGSL parity &amp; heterogeneous swarm:</strong> Browser WebGPU compute shaders matched CPU float32 to <code>max_abs_loss_diff = ${r02.parity.max_abs_loss_diff_vs_cpu}</code>. 2 Chrome ${r02.adapter.architecture} tabs + 2 Node.js CPU processes trained the same DO run simultaneously (${r02.heterogeneous_cpu_plus_webgpu.total_reports}/${r02.heterogeneous_cpu_plus_webgpu.expected_reports} reports in ${sec(r02.heterogeneous_cpu_plus_webgpu.wall_ms)}).</li>
    <li><strong>Frozen 512-bit vocab + multiplication-free ternary:</strong> Strict <code>{-1, 0, +1}</code> weights (36.9% sparsity) packed losslessly to <strong>${r03.model.packed_2bit_bytes} bytes</strong>. Scored <strong>29/29</strong> on adversarial safe reads and suffered <strong>0.0 pts drop</strong> when all test directory/table names were replaced with brand-new unseen tokens.</li>
    <li><strong>Qwen3.5-4B CustomKernel VJP finding:</strong> 24 of Qwen3.5-4B's 32 layers are Gated DeltaNet linear-attention layers using a fused Metal <code>CustomKernel</code> without a backward VJP. Putting LoRA on layer 29 runs cleanly under forward-only ES while <code>nn.value_and_grad</code> throws <code>ValueError: [Primitive::vjp] Not implemented for CustomKernel</code>.</li>
    <li><strong>Full-sequence GPU memory (seq=256, vocab=248,320):</strong> At <code>batch=4</code>, forward-only ES peaked at <strong>${r04.full_seq_memory_benchmark[0].forward_only_es_peak_gb} GB</strong> vs <strong>${r04.full_seq_memory_benchmark[0].backprop_lora_adam_peak_gb} GB</strong> for Backprop+Adam (<strong>${r04.full_seq_memory_benchmark[0].memory_saved_gb} GB saved</strong>, ${r04.full_seq_memory_benchmark[0].memory_ratio_bp_over_es}x).</li>
  </ul>
</section>

<section>
  <h2>Honest limits &amp; negative findings</h2>
  <ul>
    <li><strong>Backprop wins on differentiable supervised LoRA:</strong> On the exact same Qwen3.5-4B layer-31 LoRA, Backprop+Adam reached <strong>${pct(r04.backprop_adam_lora.test_acc)}</strong> in <strong>${sec(r04.backprop_adam_lora.wall_ms)}</strong> vs ES <strong>${pct(r04.es_loo_roll_lora.test_acc)}</strong> in <strong>${sec(r04.es_loo_roll_lora.wall_ms)}</strong>.</li>
    <li><strong>Dimensional scaling is required for ES on LLMs:</strong> Unnormalized rank-1 perturbations on <code>2560 x 9216</code> exploded logits and diverged (<code>36.0% → 26.5%</code>) until scaled by <code>1/sqrt(dim)</code>.</li>
    <li><strong>Single-laptop multi-tab contention:</strong> 1 Chrome tab (<code>${r02.scaling[0].wall_ms} ms</code>) beat 4 tabs on the same Mac (<code>${r02.scaling[1].wall_ms} ms</code>, <code>${r02.scaling[1].speedup_vs_1}x</code>) because tabs share one physical GPU.</li>
    <li><strong>Large-vocab logits dominate memory at batch=8:</strong> At <code>batch=8, seq=256, vocab=248,320</code>, both ES (${r04.full_seq_memory_benchmark[1].forward_only_es_peak_gb} GB) and Backprop (${r04.full_seq_memory_benchmark[1].backprop_lora_adam_peak_gb} GB) exceed 6 GB unless chunked cross-entropy is used.</li>
    <li><strong>JS sparse add/sub vs dense FP32:</strong> In V8 JS, ternary add/sub ran <code>${r03.cpu_inference_benchmark.speedup_vs_fp32_x}x</code> vs 256-wide dense FP32 (though on 2x wider 512-bit input). Native NEON/AVX2/WASM SIMD kernels are needed for 4–6x wall speedups.</li>
  </ul>
</section>

<footer>
  <a href="/">← Back to overview &amp; live demo</a>
  <a href="/llms.txt">llms.txt</a>
  <a href="/results.json">results.json</a>
  <a href="${REPO_URL}">github</a>
</footer>
</div>
</body>
</html>
`;

const llms = `# train.customer0.dev

WHAT: Train small specialist AI models without renting GPUs, using CPUs, browser WebGPU tabs, and one Cloudflare Durable Object.
HOW: Workers start from one seed, evaluate tiny seed-generated weight nudges, and send only scalar scores to the Durable Object (~6 KB/step). No weight tensors cross the wire. No backpropagation.

FOR_YOU:
- Replace slow/costly LLM API calls for narrow tasks (routing, safety gates, triage) with an 8.1 KB model running in 14 us on CPU.
- Pool idle browser tabs or laptops to train without installing a GPU cluster.
- Train through non-differentiable rewards (pass/fail tests) or custom GPU kernels where autograd crashes.

PROVED (frozen 400 train / 200 held-out test command-safety benchmark):
- 01-seed-swarm (YES): 92.5% test acc (+73.0 pts) on 8 CPU workers + 1 DO; 2327.7x less wire traffic at 1.05M params; SIGKILL rejoin exact match (max_diff=0); pure int8 16.3 KB reached 88.5%.
- 02-webgpu-swarm (YES): 92.5% in 2.31 s across 4 Chrome metal-3 WGSL tabs (3330.4 evals/s, parity 4.1e-7); mixed CPU+WebGPU tabs train together.
- 03-frozen-ternary (YES): 96.0% test acc (+74.0 pts, beat Float32) in 8.1 KB packed 2-bit {-1,0,+1}, 29/29 adversarial traps, 0 linear multiplies, 0.0 drop on unseen vocabulary.
- 04-es-mlx-lora (PARTIAL): Real Qwen3.5-4B-MLX-4bit LoRA climbed 36.0% -> 87.0% (+51.0 pts) under 3.23 GB RAM; trains through Qwen3.5 DeltaNet CustomKernel where nn.value_and_grad throws Primitive::vjp error; saves 1.57 GB at batch=4 seq=256.

DO_NOT_USE_WHEN:
- Standard backprop already works and fits in GPU RAM (on Qwen3.5-4B layer-31 LoRA, backprop Adam beat ES: 98.0% in 1.49 s vs 87.0% in 70.63 s).
- You need a general chatbot instead of a small specialist.
- You expect multiple browser tabs on one laptop to multiply speed (shared GPU = 0.84x; needs separate devices).

ENDPOINTS:
- /             Plain-English overview + live 1-click browser trainer against a real Durable Object
- /research     Full 4-arm evidence tables, proofs, and failure notes
- /results.json Machine-readable JSON receipts for all 4 arms
- /health       Liveness check
- ${REPO_URL}  Source code and reproducible gate
`;

const manifest = {
  name: 'train · customer0',
  short_name: 'train',
  start_url: '/',
  display: 'standalone',
  background_color: '#141416',
  theme_color: '#141416',
};

fs.writeFileSync(path.join(pub, 'index.html'), indexHtml, 'utf8');
fs.writeFileSync(path.join(researchDir, 'index.html'), researchHtml, 'utf8');
fs.writeFileSync(path.join(pub, 'llms.txt'), llms, 'utf8');
fs.writeFileSync(path.join(pub, 'manifest.webmanifest'), JSON.stringify(manifest, null, 2) + '\n', 'utf8');
console.log(
  `built site/public: index.html (${indexHtml.length}B), research/index.html (${researchHtml.length}B), llms.txt (${llms.length}B)`,
);
