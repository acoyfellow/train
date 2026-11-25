import { DurableObject } from 'cloudflare:workers';
import { SwarmCoordinator } from '../../01-seed-swarm/worker/index.mjs';

export { SwarmCoordinator };

export class AssetStore extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS blobs (
        name TEXT PRIMARY KEY,
        content_type TEXT NOT NULL,
        body TEXT NOT NULL
      );
    `);
  }

  async fetch(request) {
    const url = new URL(request.url);
    const name = url.pathname.replace(/^\/+/, '');
    if (request.method === 'PUT') {
      const contentType = request.headers.get('content-type') ?? 'text/plain; charset=utf-8';
      const body = await request.text();
      this.sql.exec(
        'INSERT INTO blobs (name, content_type, body) VALUES (?, ?, ?) ON CONFLICT(name) DO UPDATE SET content_type = excluded.content_type, body = excluded.body',
        name,
        contentType,
        body,
      );
      return new Response('ok', { status: 200 });
    }
    if (request.method === 'GET') {
      const rows = this.sql
        .exec('SELECT content_type, body FROM blobs WHERE name = ?', name)
        .toArray();
      if (rows.length === 0) {
        return new Response('not found', { status: 404 });
      }
      return new Response(rows[0].body, {
        status: 200,
        headers: { 'content-type': rows[0].content_type },
      });
    }
    return new Response('method not allowed', { status: 405 });
  }
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/health') {
      return new Response('ok', { status: 200 });
    }
    if (url.pathname.startsWith('/assets/')) {
      const id = env.ASSET_STORE.idFromName('shared');
      const stub = env.ASSET_STORE.get(id);
      const forward = new URL(request.url);
      forward.pathname = url.pathname.slice('/assets/'.length);
      return stub.fetch(new Request(forward.toString(), request));
    }
    const match = /^\/swarm\/([^/]+)(\/.*)$/.exec(url.pathname);
    if (match !== null) {
      const id = env.SWARM.idFromName(match[1]);
      const stub = env.SWARM.get(id);
      const forward = new URL(request.url);
      forward.pathname = match[2];
      return stub.fetch(new Request(forward.toString(), request));
    }
    if (url.pathname === '/train') {
      const rewritten = new URL(request.url);
      rewritten.pathname = '/train.html';
      return env.ASSETS.fetch(new Request(rewritten.toString(), request));
    }
    return env.ASSETS.fetch(request);
  },
};
