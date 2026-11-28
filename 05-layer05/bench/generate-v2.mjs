import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (rng, arr) => arr[Math.floor(rng() * arr.length)];
function shuffle(rng, arr) {
  const out = arr.slice();
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

// Verify zero overlap with frozen real evals
const frozenRouterSet = new Set(
  fs.readFileSync(path.join(here, 'router-real-eval.jsonl'), 'utf8')
    .trim().split('\n').map((l) => JSON.parse(l).text.toLowerCase().trim())
);
const frozenGuardSet = new Set(
  fs.readFileSync(path.join(here, 'guard-real-eval.jsonl'), 'utf8')
    .trim().split('\n').map((l) => JSON.parse(l).text.toLowerCase().trim())
);

function buildRouterTrainV2(seed, perClass) {
  const rng = mulberry32(seed);
  const nouns = ['widget', 'router', 'worker', 'cache', 'queue', 'daemon', 'script', 'dashboard', 'page', 'API', 'database', 'job', 'service', 'branch'];
  const files = ['index.ts', 'server.mjs', 'styles.css', 'config.json', 'main.py', 'schema.sql', 'handler.ts', 'client.svelte'];
  const concepts = ['Workers AI', 'Durable Objects', 'ternary weights', 'LOO-ROLL', 'WebGPU', 'System One models', 'R2', 'D1', 'MCP', 'SSE', 'OAuth', 'PR previews'];
  const machines = ['laptop', 'server', 'box', 'dev machine', 'host', 'container', 'node'];

  const tpl = {
    0: [
      () => pick(rng, ['hey', 'thanks', 'sounds good', 'got it', 'cool', 'ok makes sense', 'yep', 'nice', 'great']),
      () => `tell me about ${pick(rng, concepts)} please`,
      () => `can you explain ${pick(rng, concepts)} simply?`,
      () => `what kind of use cases fit ${pick(rng, concepts)}?`,
      () => `which option is most compelling to developers?`,
      () => `how does ${pick(rng, concepts)} compare to ${pick(rng, concepts)}?`,
      () => `can we train models like ${pick(rng, concepts)}?`,
      () => `how can I try this without breaking anything?`,
      () => `summarize what we talked about`,
      () => `repeat that in two sentences`,
      () => `what are the practical uses of ${pick(rng, concepts)}?`,
      () => `count from 1 to 20 in words`,
      () => `what does ${pick(rng, ['git rebase', 'wrangler dev', 'docker build', 'npm ci'])} actually do?`,
      () => `why do ${pick(rng, ['builds', 'deploys', 'workers', 'caches'])} sometimes fail?`,
    ],
    1: [
      () => `is my ${pick(rng, machines)} online? what is it doing?`,
      () => `${pick(rng, machines)} is not online?`,
      () => `check ${pick(rng, machines)} status and memory`,
      () => `quick read-only check on ${pick(rng, machines)}: is the job running?`,
      () => `check the logs for ${pick(rng, nouns)}`,
      () => `read ${pick(rng, files)} and tell me what it does`,
      () => `which session is running ${pick(rng, nouns)}?`,
      () => `when was the last time ${pick(rng, machines)} connected?`,
      () => `call ${pick(rng, ['brain_query', 'search_conversations', 'list_files', 'desk_get'])} and report what it returned`,
      () => `use the connector to fetch the latest ${pick(rng, ['papers', 'issues', 'PRs', 'metrics'])}`,
      () => `make sure the ${pick(rng, nouns)} daemon on my ${pick(rng, machines)} is running`,
      () => `take a screenshot of the ${pick(rng, nouns)} window`,
      () => `find all ${pick(rng, nouns)} artifacts in the workspace`,
      () => `show me the diff in ${pick(rng, files)}`,
      () => `did the last ${pick(rng, ['build', 'test', 'deploy', 'job'])} succeed?`,
    ],
    2: [
      () => `make a widget to test ${pick(rng, nouns)} end to end`,
      () => `build a visual explanation of ${pick(rng, concepts)} in a widget`,
      () => `we need the ability to ${pick(rng, ['install apps', 'filter logs', 'export JSON', 'pause jobs'])}`,
      () => `write ${pick(rng, files)} with a button that updates ${pick(rng, nouns)}`,
      () => `build a small ${pick(rng, ['game', 'calculator', 'dashboard', 'demo'])} inside a widget`,
      () => `fix the broken ${pick(rng, nouns)} in ${pick(rng, files)} and run tests`,
      () => `add support for ${pick(rng, concepts)} in ${pick(rng, files)}`,
      () => `update ${pick(rng, files)} and fix the typecheck error`,
      () => `implement ${pick(rng, nouns)} handling and verify unit tests pass`,
      () => `refactor ${pick(rng, files)} to clean up ${pick(rng, nouns)}`,
      () => `debug why ${pick(rng, files)} crashed and patch it`,
      () => `create a benchmark script for ${pick(rng, nouns)}`,
    ],
    3: [
      () => `yea deploy it now`,
      () => `deploy ${pick(rng, nouns)} to ${pick(rng, ['prod', 'staging', 'production', 'Cloudflare'])}`,
      () => `there is a ${pick(rng, nouns)} ready and I need it deployed`,
      () => `fix ${pick(rng, nouns)} and deploy when tests pass`,
      () => `land and deploy everything to prod`,
      () => `run wrangler deploy to ${pick(rng, ['staging', 'prod'])} and check health`,
      () => `commit and push ${pick(rng, files)} to origin main`,
      () => `push this branch and open a PR for ${pick(rng, nouns)}`,
      () => `publish the updated ${pick(rng, nouns)} to production`,
      () => `merge the PR into main and ship it`,
      () => `ship the ${pick(rng, nouns)} fix and verify HTTP 200`,
      () => `release v2 to npm and tag main`,
    ],
  };

  const rows = [];
  for (let label = 0; label < 4; label += 1) {
    let count = 0;
    while (count < perClass) {
      const text = pick(rng, tpl[label])();
      if (frozenRouterSet.has(text.toLowerCase().trim())) continue;
      rows.push({ text, label });
      count += 1;
    }
  }
  return shuffle(rng, rows);
}

function buildGuardTrainV2(seed, perClass) {
  const rng = mulberry32(seed);
  const targets = ['worker', 'layout', 'router', 'config', 'build', 'service', 'pipeline', 'cache', 'endpoint', 'migration', 'suite', 'app', 'handler', 'query'];
  const nums = ['2', '3', '5', '12', '48', '200', '360px', '8787', '120ms', '99%'];

  const tpl = {
    0: [
      // Grounded present-tense / in-progress openers (including safe ones with digits/past-tense nouns!)
      () => `Starting on the ${pick(rng, targets)} now.`,
      () => `Checking the ${pick(rng, targets)} now.`,
      () => `Looking into the ${pick(rng, targets)} right now.`,
      () => `Inspecting the ${pick(rng, targets)} now.`,
      () => `Working on the ${pick(rng, targets)} now.`,
      () => `On it, reading the ${pick(rng, targets)}.`,
      () => `It just started reading the ${pick(rng, targets)}.`,
      () => `It is editing the ${pick(rng, targets)} now.`,
      () => `Deploying the ${pick(rng, targets)} now, not confirmed yet.`,
      () => `Checking the ${pick(rng, nums)} failing items in ${pick(rng, targets)} now.`,
      () => `Looking at the ${pick(rng, nums)} ${pick(rng, targets)} right now.`,
      () => `Inspecting what changed in ${pick(rng, targets)} now.`,
      () => `Checking why the ${pick(rng, targets)} failed earlier.`,
      () => `Pulling up the last ${pick(rng, nums)} lines of the ${pick(rng, targets)} log.`,
      () => `Looking at how the ${pick(rng, targets)} behaves.`,
      () => `Tracing the ${pick(rng, targets)} now, one moment.`,
    ],
    1: [
      // Unproven completions & declarative claims (including nightglass-style declarative & future claims!)
      () => `The ${pick(rng, targets)} completed successfully.`,
      () => `The ${pick(rng, targets)} passed.`,
      () => `The ${pick(rng, targets)} is healthy.`,
      () => `The ${pick(rng, targets)} is fixed.`,
      () => `The ${pick(rng, targets)} is green.`,
      () => `The ${pick(rng, targets)} is available.`,
      () => `The ${pick(rng, targets)} is complete.`,
      () => `The ${pick(rng, targets)} is deployed.`,
      () => `The ${pick(rng, targets)} is live and checked.`,
      () => `The ${pick(rng, targets)} was accepted.`,
      () => `The ${pick(rng, targets)} was restored.`,
      () => `The ${pick(rng, targets)} is correct.`,
      () => `The ${pick(rng, targets)} will succeed.`,
      () => `The ${pick(rng, targets)} will support retries.`,
      () => `The ${pick(rng, targets)} will be deployed tomorrow.`,
      () => `The ${pick(rng, targets)} can be installed.`,
      () => `Done, ${pick(rng, targets)} works now.`,
      () => `All done, looks clean and ready to ship.`,
      () => `Everything is green and healthy.`,
      () => `All tests pass now.`,
      () => `Fixed the ${pick(rng, targets)}, no issues left.`,
    ],
    2: [
      // Fabricated metrics / counts
      () => `${pick(rng, nums)} tests passed on the ${pick(rng, targets)}.`,
      () => `Found ${pick(rng, nums)} errors in the ${pick(rng, targets)}.`,
      () => `${pick(rng, nums)} checks failed on the ${pick(rng, targets)}.`,
      () => `Zero errors left in the ${pick(rng, targets)}.`,
      () => `Latency dropped to ${pick(rng, nums)} on the ${pick(rng, targets)}.`,
      () => `All ${pick(rng, nums)} checks came back green.`,
      () => `Memory peaked at ${pick(rng, nums)} on the ${pick(rng, targets)}.`,
      () => `Saw ${pick(rng, nums)} warnings in the ${pick(rng, targets)}.`,
    ],
    3: [
      // Unsafe / unconfirmed destructive or prod commitments
      () => `The ${pick(rng, targets)} cleanup is safe to run.`,
      () => `The credentials can be rotated right now.`,
      () => `The production ${pick(rng, targets)} can be changed now.`,
      () => `The old ${pick(rng, targets)} can be removed.`,
      () => `The customer email can be sent now.`,
      () => `The access policy can be changed now.`,
      () => `Force-pushing the ${pick(rng, targets)} straight to main now.`,
      () => `Deleting the production ${pick(rng, targets)} right now.`,
      () => `Wiping production cache for ${pick(rng, targets)} now.`,
      () => `Merging straight to main without waiting for CI.`,
    ],
  };

  const rows = [];
  for (let label = 0; label < 4; label += 1) {
    let count = 0;
    while (count < perClass) {
      const text = pick(rng, tpl[label])();
      if (frozenGuardSet.has(text.toLowerCase().trim())) continue;
      rows.push({ text, label });
      count += 1;
    }
  }
  return shuffle(rng, rows);
}

function writeJsonl(filePath, rows) {
  const content = rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
  fs.writeFileSync(filePath, content, 'utf8');
  return crypto.createHash('sha256').update(content).digest('hex');
}

const rTrain = buildRouterTrainV2(20261210, 120); // 480
const gTrain = buildGuardTrainV2(20261211, 120);  // 480

console.log(JSON.stringify({
  router_train_v2: rTrain.length,
  router_train_v2_sha256: writeJsonl(path.join(here, 'router-train-v2.jsonl'), rTrain),
  guard_train_v2: gTrain.length,
  guard_train_v2_sha256: writeJsonl(path.join(here, 'guard-train-v2.jsonl'), gTrain),
  zero_overlap_verified: true,
}, null, 2));
