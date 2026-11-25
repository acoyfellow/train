import { SwarmCoordinator } from '../../01-seed-swarm/worker/index.mjs';

export { SwarmCoordinator };

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === '/health') {
      return new Response('ok', { status: 200 });
    }
    const match = /^\/swarm\/([^/]+)(\/.*)$/.exec(url.pathname);
    if (match !== null) {
      const id = env.SWARM.idFromName(match[1]);
      const stub = env.SWARM.get(id);
      const forward = new URL(request.url);
      forward.pathname = match[2];
      return stub.fetch(new Request(forward.toString(), request));
    }
    return env.ASSETS.fetch(request);
  },
};
