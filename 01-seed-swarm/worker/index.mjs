import { DurableObject } from 'cloudflare:workers';

function stepSeeds(baseSeed, step, populationSize) {
  const out = [];
  let h = (baseSeed ^ Math.imul(step + 1, 2654435761)) >>> 0;
  for (let i = 0; i < populationSize; i += 1) {
    h = Math.imul(h ^ (h >>> 15), 2246822519) >>> 0;
    h = (h + Math.imul(i + 1, 3266489917)) >>> 0;
    out.push(h >>> 0);
  }
  return out;
}

function computeLooRollEntries(seeds, rewardMap, lr, sigma) {
  const k = seeds.length;
  const rewards = seeds.map((s) => rewardMap.get(s));
  let sum = 0;
  let best = -Infinity;
  for (let i = 0; i < k; i += 1) {
    sum += rewards[i];
    if (rewards[i] > best) best = rewards[i];
  }
  const mean = sum / k;
  const advantages = new Array(k);
  let varSum = 0;
  for (let i = 0; i < k; i += 1) {
    const looBaseline = (sum - rewards[i]) / (k - 1);
    const adv = rewards[i] - looBaseline;
    advantages[i] = adv;
    varSum += adv * adv;
  }
  const std = Math.sqrt(varSum / k) + 1e-8;
  const coeff = lr / (sigma * k);
  const entries = new Array(k);
  for (let i = 0; i < k; i += 1) {
    const scale = coeff * (advantages[i] / std);
    entries[i] = [seeds[i], Math.round(scale * 1e7) / 1e7];
  }
  return { entries, meanReward: mean, bestReward: best };
}

export class SwarmCoordinator extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        val TEXT NOT NULL
      );
      CREATE TABLE IF NOT EXISTS ledger (
        step INTEGER PRIMARY KEY,
        payload TEXT NOT NULL
      );
    `);
    this.config = null;
    this.step = 0;
    this.seeds = [];
    this.assigned = new Set();
    this.rewards = new Map();
    this.totalBytesIn = 0;
    this.totalBytesOut = 0;
    this.totalReports = 0;
    this.restore();
  }

  restore() {
    const rows = this.sql.exec('SELECT key, val FROM meta').toArray();
    for (const row of rows) {
      if (row.key === 'config') this.config = JSON.parse(row.val);
      if (row.key === 'step') this.step = Number(row.val);
      if (row.key === 'bytesIn') this.totalBytesIn = Number(row.val);
      if (row.key === 'bytesOut') this.totalBytesOut = Number(row.val);
      if (row.key === 'reports') this.totalReports = Number(row.val);
    }
    if (this.config !== null && this.step < this.config.totalSteps) {
      this.seeds = stepSeeds(this.config.baseSeed, this.step, this.config.populationSize);
    }
  }

  saveMeta(key, val) {
    this.sql.exec(
      'INSERT INTO meta (key, val) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET val = excluded.val',
      key,
      String(val),
    );
  }

  respond(obj, status = 200) {
    const text = JSON.stringify(obj);
    this.totalBytesOut += text.length;
    this.saveMeta('bytesOut', this.totalBytesOut);
    return new Response(text, {
      status,
      headers: { 'content-type': 'application/json' },
    });
  }

  missedUpdates(sinceStep) {
    const rows = this.sql
      .exec('SELECT step, payload FROM ledger WHERE step >= ? ORDER BY step ASC', sinceStep)
      .toArray();
    return rows.map((row) => JSON.parse(row.payload));
  }

  async fetch(request) {
    const url = new URL(request.url);
    const path = url.pathname;
    let bodyText = '';
    if (request.method === 'POST') {
      bodyText = await request.text();
      this.totalBytesIn += bodyText.length;
      this.saveMeta('bytesIn', this.totalBytesIn);
    }

    if (path === '/init' && request.method === 'POST') {
      const cfg = JSON.parse(bodyText);
      this.sql.exec('DELETE FROM meta');
      this.sql.exec('DELETE FROM ledger');
      this.config = {
        initSeed: cfg.initSeed ?? 1337,
        baseSeed: cfg.baseSeed ?? 424242,
        populationSize: cfg.populationSize ?? 64,
        totalSteps: cfg.totalSteps ?? 100,
        sigma: cfg.sigma ?? 0.08,
        lr: cfg.lr ?? 0.04,
      };
      this.step = 0;
      this.seeds = stepSeeds(this.config.baseSeed, 0, this.config.populationSize);
      this.assigned = new Set();
      this.rewards = new Map();
      this.totalBytesIn = bodyText.length;
      this.totalBytesOut = 0;
      this.totalReports = 0;
      this.saveMeta('config', JSON.stringify(this.config));
      this.saveMeta('step', 0);
      this.saveMeta('bytesIn', this.totalBytesIn);
      this.saveMeta('bytesOut', 0);
      this.saveMeta('reports', 0);
      return this.respond({ ok: true, config: this.config });
    }

    if (this.config === null) {
      return this.respond({ error: 'not initialized' }, 400);
    }

    if (path === '/claim' && request.method === 'POST') {
      const req = JSON.parse(bodyText);
      const sinceStep = Number(req.sinceStep ?? 0);
      const batchSize = Math.max(1, Math.min(Number(req.batchSize ?? 8), this.config.populationSize));
      const updates = this.missedUpdates(sinceStep);
      const done = this.step >= this.config.totalSteps;
      if (done) {
        return this.respond({ done: true, step: this.step, seeds: [], updates });
      }
      const picked = [];
      for (const seed of this.seeds) {
        if (!this.rewards.has(seed) && !this.assigned.has(seed)) {
          this.assigned.add(seed);
          picked.push(seed);
          if (picked.length >= batchSize) break;
        }
      }
      if (picked.length === 0) {
        for (const seed of this.seeds) {
          if (!this.rewards.has(seed)) {
            picked.push(seed);
            if (picked.length >= batchSize) break;
          }
        }
      }
      return this.respond({
        done: false,
        step: this.step,
        sigma: this.config.sigma,
        seeds: picked,
        updates,
      });
    }

    if (path === '/report' && request.method === 'POST') {
      const req = JSON.parse(bodyText);
      const reportStep = Number(req.step);
      let advanced = false;
      if (reportStep === this.step && this.step < this.config.totalSteps) {
        for (const item of req.results ?? []) {
          const seed = Number(item.seed);
          if (!this.rewards.has(seed)) {
            this.rewards.set(seed, Number(item.reward));
            this.totalReports += 1;
          }
        }
        this.saveMeta('reports', this.totalReports);
        if (this.rewards.size >= this.seeds.length) {
          const update = computeLooRollEntries(
            this.seeds,
            this.rewards,
            this.config.lr,
            this.config.sigma,
          );
          const record = {
            step: this.step,
            meanReward: update.meanReward,
            bestReward: update.bestReward,
            entries: update.entries,
          };
          this.sql.exec(
            'INSERT OR REPLACE INTO ledger (step, payload) VALUES (?, ?)',
            this.step,
            JSON.stringify(record),
          );
          this.step += 1;
          this.saveMeta('step', this.step);
          this.assigned = new Set();
          this.rewards = new Map();
          this.seeds =
            this.step < this.config.totalSteps
              ? stepSeeds(this.config.baseSeed, this.step, this.config.populationSize)
              : [];
          advanced = true;
        }
      }
      return this.respond({
        ok: true,
        step: this.step,
        done: this.step >= this.config.totalSteps,
        advanced,
      });
    }

    if (path === '/status' && request.method === 'GET') {
      const ledger = this.missedUpdates(0);
      return this.respond({
        config: this.config,
        step: this.step,
        done: this.step >= this.config.totalSteps,
        totalReports: this.totalReports,
        totalBytesIn: this.totalBytesIn,
        totalBytesOut: this.totalBytesOut,
        history: ledger.map((item) => ({
          step: item.step,
          meanReward: item.meanReward,
          bestReward: item.bestReward,
        })),
        ledger,
      });
    }

    return this.respond({ error: 'not found' }, 404);
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/health') {
      return new Response('ok', { status: 200 });
    }
    const match = /^\/swarm\/([^/]+)(\/.*)$/.exec(url.pathname);
    if (match === null) {
      return new Response(JSON.stringify({ error: 'expected /swarm/<runId>/<action>' }), {
        status: 404,
        headers: { 'content-type': 'application/json' },
      });
    }
    const id = env.SWARM.idFromName(match[1]);
    const stub = env.SWARM.get(id);
    const forwardUrl = new URL(request.url);
    forwardUrl.pathname = match[2];
    return stub.fetch(new Request(forwardUrl.toString(), request));
  },
};
