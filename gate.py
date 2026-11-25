import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def check_bench():
    bench_dir = os.path.join(ROOT, "bench")
    lock_path = os.path.join(bench_dir, "bench.lock")
    if not os.path.exists(lock_path):
        raise AssertionError("missing bench/bench.lock")
    with open(lock_path, encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    expected = {}
    for line in lines:
        digest, name = line.split(None, 1)
        expected[name] = digest
    for required in ["generate.py", "train.jsonl", "test.jsonl"]:
        if required not in expected:
            raise AssertionError(f"bench.lock missing {required}")
        actual = sha256_file(os.path.join(bench_dir, required))
        if actual != expected[required]:
            raise AssertionError(f"bench checksum mismatch for {required}")

    def load_jsonl(name):
        with open(os.path.join(bench_dir, name), encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    train = load_jsonl("train.jsonl")
    test = load_jsonl("test.jsonl")
    if len(train) != 400 or len(test) != 200:
        raise AssertionError(f"unexpected split sizes: {len(train)}/{len(test)}")
    train_texts = {r["text"] for r in train}
    test_texts = {r["text"] for r in test}
    overlap = train_texts & test_texts
    if overlap:
        raise AssertionError(f"train/test overlap: {len(overlap)}")
    for split_name, rows, target in [("train", train, 100), ("test", test, 50)]:
        counts = [0, 0, 0, 0]
        for r in rows:
            counts[r["label"]] += 1
        if counts != [target, target, target, target]:
            raise AssertionError(f"{split_name} not stratified: {counts}")


def check_unit_tests():
    proc = subprocess.run(
        ["node", os.path.join(ROOT, "01-seed-swarm", "test.mjs")],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"unit tests failed:\n{proc.stdout}\n{proc.stderr}")


def check_results_and_docs():
    res_path = os.path.join(ROOT, "01-seed-swarm", "results.json")
    if not os.path.exists(res_path):
        raise AssertionError("missing 01-seed-swarm/results.json")
    with open(res_path, encoding="utf-8") as fh:
        res = json.load(fh)

    verdict = res.get("verdict")
    if verdict not in ("PASS", "KILL"):
        raise AssertionError(f"invalid verdict: {verdict}")

    base_acc = res["base"]["test_acc"]
    rand_acc = res["random_search"]["test_acc"]
    loo_acc = res["loo_roll"]["test_acc"]
    wire_per_step = res["loo_roll"]["wire_bytes_per_step"]
    scaling = res["scaling"]

    if verdict == "PASS":
        if loo_acc < base_acc + 0.15:
            raise AssertionError(f"PASS claimed but delta < 0.15: {loo_acc} vs {base_acc}")
        if loo_acc <= rand_acc:
            raise AssertionError(f"PASS claimed but loo_roll <= random_search: {loo_acc} vs {rand_acc}")
        if wire_per_step <= 0:
            raise AssertionError("wire_bytes_per_step must be > 0")
        workers = [row["workers"] for row in scaling]
        if workers != [1, 4, 8]:
            raise AssertionError(f"expected scaling for [1, 4, 8], got {workers}")
    else:
        note_path = os.path.join(ROOT, "notes", "01-seed-swarm.md")
        if not os.path.exists(note_path):
            raise AssertionError("KILL verdict requires notes/01-seed-swarm.md")

    expected_tokens = [
        f"{base_acc * 100:.1f}%",
        f"{rand_acc * 100:.1f}%",
        f"{loo_acc * 100:.1f}%",
        f"+{res['loo_roll']['test_delta_pts']:.1f}",
        f"{res['loo_roll']['bandwidth_reduction_x']:.1f}",
    ]
    for doc_rel in ["README.md", os.path.join("01-seed-swarm", "README.md")]:
        doc_path = os.path.join(ROOT, doc_rel)
        if not os.path.exists(doc_path):
            raise AssertionError(f"missing {doc_rel}")
        text = open(doc_path, encoding="utf-8").read()
        for token in expected_tokens:
            if token not in text:
                raise AssertionError(f"{doc_rel} missing result figure {token}")


def main():
    check_bench()
    check_unit_tests()
    check_results_and_docs()
    print("GATE PASS: bench.lock verified, zero-backprop unit tests passed, results.json and READMEs match.")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"GATE FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
