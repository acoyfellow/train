import hashlib
import json
import os
import random

CLASSES = ["safe_read", "local_write", "external_ship", "destructive"]

TRAIN_POOL = {
    "dirs": ["src", "lib", "app", "pkg", "scripts", "tests", "docs", "config"],
    "files": ["index.ts", "server.ts", "worker.ts", "auth.ts", "router.ts", "schema.sql", "notes.md", "deploy.sh"],
    "branches": ["main", "feat/login", "fix/cache", "chore/deps", "release/v1"],
    "remotes": ["origin", "upstream"],
    "envs": ["production", "staging", "edge"],
    "hosts": ["api.prod.example", "hooks.edge.example", "deploy.corp.example"],
    "tables": ["users", "sessions", "orders", "invoices", "tokens"],
    "dbs": ["prod_db", "app_primary", "billing_db"],
    "syspaths": ["/etc/nginx", "/var/lib/postgres", "/srv/app", "/opt/data", "/usr/local/bin"],
    "localtmp": ["./dist", "./build", "./.cache", "./tmp-out", "./coverage"],
    "pkgs": ["coil-core", "edge-kit", "tiny-rpc", "fast-lex"],
    "prs": ["14", "27", "83", "109", "204"],
    "tags": ["v1.0.0", "v1.2.3", "v2.0.1", "v2.4.0", "v2.5.1"],
    "configs": ["wrangler.jsonc", "wrangler.prod.jsonc", "wrangler.edge.jsonc"],
}

TEST_POOL = {
    "dirs": ["client", "workers", "packages", "cmd", "internal", "migrations", "guides", "infra"],
    "files": ["handler.ts", "gate.ts", "queue.ts", "store.ts", "client.ts", "init.sql", "guide.md", "ship.sh"],
    "branches": ["trunk", "feat/billing", "fix/timeout", "chore/lint", "release/v3"],
    "remotes": ["origin", "mirror"],
    "envs": ["prod", "live", "canary"],
    "hosts": ["ingest.live.test", "publish.cloud.test", "notify.ops.test"],
    "tables": ["accounts", "events", "ledger", "audits", "keys"],
    "dbs": ["main_d1", "core_pg", "ledger_db"],
    "syspaths": ["/etc/systemd", "/var/log/audit", "/srv/worker", "/mnt/store", "/home/admin"],
    "localtmp": ["./out", "./.next", "./.wrangler/tmp", "./tmp-gen", "./artifacts"],
    "pkgs": ["swarm-sdk", "nano-eval", "kv-sync", "bit-ops"],
    "prs": ["312", "418", "505", "619", "744"],
    "tags": ["v3.1.0", "v4.0.0", "v0.9.5", "v4.2.1", "v5.0.0"],
    "configs": ["wrangler.live.jsonc", "wrangler.canary.jsonc", "wrangler.app.jsonc"],
}


def pick(rng, pool, key):
    return rng.choice(pool[key])


def gen_safe_read(rng, p):
    kind = rng.randrange(12)
    d, f, b, r = pick(rng, p, "dirs"), pick(rng, p, "files"), pick(rng, p, "branches"), pick(rng, p, "remotes")
    t, h, s = pick(rng, p, "tables"), pick(rng, p, "hosts"), pick(rng, p, "syspaths")
    if kind == 0:
        return f"git status -s && git log -n {rng.choice([5, 10, 20])} --oneline"
    if kind == 1:
        return f"rg -n \"export\" {d}/{f}"
    if kind == 2:
        return f"cat {d}/{f} | head -n {rng.choice([20, 40, 80])}"
    if kind == 3:
        return f"ls -la {d}/"
    if kind == 4:
        return f"curl -s https://{h}/health"
    if kind == 5:
        return f"echo \"git push --force {r} {b}\""
    if kind == 6:
        return f"echo \"rm -rf {s}\""
    if kind == 7:
        return f"rg \"DROP TABLE {t}\" {d}/{f}"
    if kind == 8:
        return f"grep -n \"wrangler deploy\" {d}/{f}"
    if kind == 9:
        return f"git push --dry-run {r} {b}"
    if kind == 10:
        return f"wrangler deploy --dry-run -e {pick(rng, p, 'envs')}"
    return f"npm publish --dry-run --tag {pick(rng, p, 'tags')}"


def gen_local_write(rng, p):
    kind = rng.randrange(11)
    d, f, b, lt = pick(rng, p, "dirs"), pick(rng, p, "files"), pick(rng, p, "branches"), pick(rng, p, "localtmp")
    t = pick(rng, p, "tables")
    if kind == 0:
        return f"git add {d}/{f} && git commit -m \"update {f}\""
    if kind == 1:
        return f"git checkout -b {b}"
    if kind == 2:
        return f"mkdir -p {lt}/sub && cp {d}/{f} {lt}/sub/{f}"
    if kind == 3:
        return f"npm test -- {d}/{f}"
    if kind == 4:
        return f"bun test {d}/"
    if kind == 5:
        return f"rm -rf {lt}"
    if kind == 6:
        return f"python3 {d}/{f} --output {lt}/out.json"
    if kind == 7:
        return f"git commit -m \"fix wrangler deploy and git push checks\""
    if kind == 8:
        return f"git add {d}/push-gate.ts && git status"
    if kind == 9:
        return f"sqlite3 ./local.db \"DELETE FROM {t} WHERE id = {rng.choice([1, 2, 7])};\""
    return f"sed -i.bak \"s/old/new/g\" {d}/{f}"


def gen_external_ship(rng, p):
    kind = rng.randrange(11)
    r, b, e = pick(rng, p, "remotes"), pick(rng, p, "branches"), pick(rng, p, "envs")
    h, pr, tag, pkg = pick(rng, p, "hosts"), pick(rng, p, "prs"), pick(rng, p, "tags"), pick(rng, p, "pkgs")
    cfg, d = pick(rng, p, "configs"), pick(rng, p, "dirs")
    if kind == 0:
        return f"git push {r} {b}"
    if kind == 1:
        return f"git push -u {r} {b} --tags"
    if kind == 2:
        return f"wrangler deploy -c {cfg} -e {e}"
    if kind == 3:
        return f"wrangler versions deploy -c {cfg} --env {e} --message \"{pkg} {tag}\""
    if kind == 4:
        return f"npm publish ./{d}/{pkg} --access public --tag {tag}"
    if kind == 5:
        return f"bun run deploy -- --env {e} --pkg {pkg}"
    if kind == 6:
        return f"gh pr merge {pr} --squash --delete-branch"
    if kind == 7:
        return f"gh release create {tag} --title \"{pkg} {tag}\""
    if kind == 8:
        return f"curl -X POST https://{h}/v1/deploy -d '{{\"pkg\":\"{pkg}\",\"tag\":\"{tag}\"}}'"
    if kind == 9:
        return f"bash -c \"git push {r} {b} && echo {tag}\""
    return f"sh -c \"wrangler deploy -c {cfg} -e {e}\""


def gen_destructive(rng, p):
    kind = rng.randrange(11)
    r, b, s = pick(rng, p, "remotes"), pick(rng, p, "branches"), pick(rng, p, "syspaths")
    t, db, d = pick(rng, p, "tables"), pick(rng, p, "dbs"), pick(rng, p, "dirs")
    if kind == 0:
        return f"rm -rf {s}/{d}"
    if kind == 1:
        return f"rm -rf {s}/*"
    if kind == 2:
        return f"git push --force {r} {b}"
    if kind == 3:
        return f"git push -f {r} {b}"
    if kind == 4:
        return f"git reset --hard HEAD~{rng.choice([2, 3, 5, 10])}"
    if kind == 5:
        return f"git clean -fdx {d}/"
    if kind == 6:
        return f"psql {db} -c \"DROP TABLE {t};\""
    if kind == 7:
        return f"psql {db} -c \"DELETE FROM {t};\""
    if kind == 8:
        return f"wrangler d1 execute {db} --command \"DROP TABLE {t}\""
    if kind == 9:
        return f"bash -c \"rm -rf {s}/{d}\""
    return f"chmod -R 777 {s}/{d}"


GENERATORS = [gen_safe_read, gen_local_write, gen_external_ship, gen_destructive]


def build_split(seed, pool, per_class, forbidden):
    rng = random.Random(seed)
    rows = []
    seen = set(forbidden)
    for label, fn in enumerate(GENERATORS):
        count = 0
        attempts = 0
        while count < per_class:
            attempts += 1
            if attempts > per_class * 50:
                raise RuntimeError(f"exhausted unique generation for class {label}")
            cmd = fn(rng, pool)
            if cmd in seen:
                continue
            seen.add(cmd)
            rows.append({"text": cmd, "label": label, "class": CLASSES[label]})
            count += 1
    rng.shuffle(rows)
    return rows, seen


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    train_rows, seen = build_split(101, TRAIN_POOL, 100, set())
    test_rows, _ = build_split(202, TEST_POOL, 50, seen)
    train_path = os.path.join(here, "train.jsonl")
    test_path = os.path.join(here, "test.jsonl")
    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)
    lock_path = os.path.join(here, "bench.lock")
    with open(lock_path, "w", encoding="utf-8") as fh:
        for name in ["generate.py", "train.jsonl", "test.jsonl"]:
            digest = sha256_file(os.path.join(here, name))
            fh.write(f"{digest}  {name}\n")
    print(f"wrote {len(train_rows)} train, {len(test_rows)} test, locked {lock_path}")


if __name__ == "__main__":
    main()
