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
    overlap = {r["text"] for r in train} & {r["text"] for r in test}
    if overlap:
        raise AssertionError(f"train/test overlap: {len(overlap)}")
    for split_name, rows, target in [("train", train, 100), ("test", test, 50)]:
        counts = [0, 0, 0, 0]
        for r in rows:
            counts[r["label"]] += 1
        if counts != [target, target, target, target]:
            raise AssertionError(f"{split_name} not stratified: {counts}")


def run_node_test(rel_path):
    proc = subprocess.run(
        ["node", os.path.join(ROOT, rel_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"{rel_path} failed:\n{proc.stdout}\n{proc.stderr}")


def check_arm_01():
    run_node_test(os.path.join("01-seed-swarm", "test.mjs"))
    res_path = os.path.join(ROOT, "01-seed-swarm", "results.json")
    if not os.path.exists(res_path):
        raise AssertionError("missing 01-seed-swarm/results.json")
    res = json.load(open(res_path, encoding="utf-8"))
    verdict = res.get("verdict")
    if verdict not in ("PASS", "KILL"):
        raise AssertionError(f"01 invalid verdict: {verdict}")

    base_acc = res["base"]["test_acc"]
    rand_acc = res["random_search"]["test_acc"]
    loo_acc = res["loo_roll"]["test_acc"]
    ft = res["fault_tolerance"]
    int8 = res["int8_egg_c_style"]
    s1m = res["scale_1m"]

    if verdict == "PASS":
        if loo_acc < base_acc + 0.15 or loo_acc <= rand_acc:
            raise AssertionError("01 PASS accuracy gate failed")
        if [row["workers"] for row in res["scaling"]] != [1, 4, 8]:
            raise AssertionError("01 scaling workers mismatch")
        if not ft.get("passed") or ft["max_weight_diff_ckpt_vs_full"] >= 1e-6:
            raise AssertionError("01 fault_tolerance gate failed")
        if int8["test_acc"] < int8["base_test_acc"] + 0.15 or int8["weight_bytes"] != 16708:
            raise AssertionError("01 int8 gate failed")
        if s1m["param_count"] < 1_000_000 or s1m["bandwidth_reduction_x"] < 1000:
            raise AssertionError("01 1M-param O(1) bandwidth gate failed")

    tokens = [
        f"{base_acc * 100:.1f}%",
        f"{rand_acc * 100:.1f}%",
        f"{loo_acc * 100:.1f}%",
        f"+{res['loo_roll']['test_delta_pts']:.1f}",
        f"{int8['test_acc'] * 100:.1f}%",
        f"{s1m['bandwidth_reduction_x']:.1f}",
    ]
    for doc_rel in ["README.md", os.path.join("01-seed-swarm", "README.md")]:
        text = open(os.path.join(ROOT, doc_rel), encoding="utf-8").read()
        for tok in tokens:
            if tok not in text:
                raise AssertionError(f"{doc_rel} missing 01 figure {tok}")


def check_arm_02():
    run_node_test(os.path.join("02-webgpu-swarm", "test.mjs"))
    res_path = os.path.join(ROOT, "02-webgpu-swarm", "results.json")
    if not os.path.exists(res_path):
        raise AssertionError("missing 02-webgpu-swarm/results.json")
    res = json.load(open(res_path, encoding="utf-8"))
    verdict = res.get("verdict")
    if verdict not in ("PASS", "KILL"):
        raise AssertionError(f"02 invalid verdict: {verdict}")

    parity = res["parity"]
    webgpu = res["webgpu_loo_roll"]
    hetero = res["heterogeneous_cpu_plus_webgpu"]

    if verdict == "PASS":
        if not parity.get("passed") or parity["max_abs_loss_diff_vs_cpu"] >= 1e-4:
            raise AssertionError("02 WGSL parity gate failed")
        if webgpu["test_acc"] < res["base"]["test_acc"] + 0.50:
            raise AssertionError("02 WebGPU test accuracy gate failed")
        if [row["tabs"] for row in res["scaling"]] != [1, 4]:
            raise AssertionError("02 tab scaling mismatch")
        if not hetero.get("passed"):
            raise AssertionError("02 heterogeneous CPU+WebGPU gate failed")
    else:
        if not os.path.exists(os.path.join(ROOT, "notes", "02-webgpu-swarm.md")):
            raise AssertionError("02 KILL requires notes/02-webgpu-swarm.md")

    tokens = [
        f"{webgpu['test_acc'] * 100:.1f}%",
        f"+{webgpu['test_delta_pts']:.1f}",
        f"{webgpu['evals_per_sec']:.1f}",
        res["adapter"]["architecture"],
    ]
    for doc_rel in ["README.md", os.path.join("02-webgpu-swarm", "README.md")]:
        text = open(os.path.join(ROOT, doc_rel), encoding="utf-8").read()
        for tok in tokens:
            if tok not in text:
                raise AssertionError(f"{doc_rel} missing 02 figure {tok}")


def check_arm_03():
    run_node_test(os.path.join("03-frozen-ternary", "test.mjs"))
    res_path = os.path.join(ROOT, "03-frozen-ternary", "results.json")
    tbin_path = os.path.join(ROOT, "03-frozen-ternary", "model.tbin")
    if not os.path.exists(res_path):
        raise AssertionError("missing 03-frozen-ternary/results.json")
    if not os.path.exists(tbin_path):
        raise AssertionError("missing 03-frozen-ternary/model.tbin")
    res = json.load(open(res_path, encoding="utf-8"))
    verdict = res.get("verdict")
    if verdict not in ("PASS", "KILL"):
        raise AssertionError(f"03 invalid verdict: {verdict}")
    t = res["ternary_sigma_delta"]
    m = res["model"]
    inf = res["cpu_inference_benchmark"]
    if os.path.getsize(tbin_path) != m["packed_2bit_bytes"]:
        raise AssertionError("03 model.tbin size mismatch")
    if verdict == "PASS":
        if t["test_acc"] < res["base"]["test_acc"] + 0.50:
            raise AssertionError("03 ternary accuracy gate failed")
        if inf["multiplications_in_linear_layers"] != 0:
            raise AssertionError("03 linear multiplications must be 0")
        if m["trainable_vocab_params"] != 0:
            raise AssertionError("03 vocab must have 0 trainable params")
    tokens = [
        f"{t['test_acc'] * 100:.1f}%",
        f"+{t['test_delta_pts']:.1f}",
        f"{m['compression_vs_fp32_same_arch_x']:.1f}x",
    ]
    for doc_rel in ["README.md", os.path.join("03-frozen-ternary", "README.md")]:
        text = open(os.path.join(ROOT, doc_rel), encoding="utf-8").read()
        for tok in tokens:
            if tok not in text:
                raise AssertionError(f"{doc_rel} missing 03 figure {tok}")


def check_arm_04():
    res_path = os.path.join(ROOT, "04-es-mlx-lora", "results.json")
    adapter_path = os.path.join(ROOT, "04-es-mlx-lora", "adapter_es.npz")
    if not os.path.exists(res_path):
        raise AssertionError("missing 04-es-mlx-lora/results.json")
    if not os.path.exists(adapter_path):
        raise AssertionError("missing 04-es-mlx-lora/adapter_es.npz")
    mlx_py = "/Users/jcoeyman/cloudflare/cf4b/.local/venv/bin/python"
    if os.path.exists(mlx_py):
        proc = subprocess.run(
            [mlx_py, os.path.join(ROOT, "04-es-mlx-lora", "test.py")],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(f"04 test.py failed:\n{proc.stdout}\n{proc.stderr}")
    res = json.load(open(res_path, encoding="utf-8"))
    verdict = res.get("verdict")
    if verdict not in ("PASS", "KILL"):
        raise AssertionError(f"04 invalid verdict: {verdict}")
    es = res["es_loo_roll_lora"]
    bp = res["backprop_adam_lora"]
    if verdict == "PASS":
        if es["test_acc"] < res["base_zero_shot"]["test_acc"] + 0.30:
            raise AssertionError("04 ES accuracy gate failed")
        if es["peak_gpu_gb"] > 6.0:
            raise AssertionError("04 ES peak GPU exceeded 6 GB cap")
        if es["cached_vs_full32_loss_diff"] >= 0.02:
            raise AssertionError("04 cached vs full 32-layer loss diff too high")
    tokens = [
        f"{es['test_acc'] * 100:.1f}%",
        f"+{es['test_delta_pts']:.1f}",
        f"{bp['test_acc'] * 100:.1f}%",
    ]
    for doc_rel in ["README.md", os.path.join("04-es-mlx-lora", "README.md")]:
        text = open(os.path.join(ROOT, doc_rel), encoding="utf-8").read()
        for tok in tokens:
            if tok not in text:
                raise AssertionError(f"{doc_rel} missing 04 figure {tok}")


def main():
    check_bench()
    check_arm_01()
    check_arm_02()
    check_arm_03()
    check_arm_04()
    print(
        "GATE PASS: bench.lock verified, all 4 arms (01-seed-swarm, 02-webgpu-swarm, 03-frozen-ternary, 04-es-mlx-lora) verified and READMEs match."
    )


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"GATE FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
