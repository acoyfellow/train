import datetime
import json
import os
import mlx.core as mx
from mlx_lm import load
from backprop_compare import (
    benchmark_full_seq_memory,
    probe_custom_kernel_vjp,
    train_backprop_lora,
)
from lora_es import (
    MODEL_PATH,
    attach_last_mlp_lora,
    eval_end_to_end_32_layers,
    eval_from_cached_h,
    extract_post_attn_states,
    get_answer_token_ids,
    get_answer_weight_rows,
    restore_last_mlp,
    train_loo_roll_lora,
)

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, "..")
train_rows = [
    json.loads(line)
    for line in open(os.path.join(root, "bench", "train.jsonl"), encoding="utf-8")
]
test_rows = [
    json.loads(line)
    for line in open(os.path.join(root, "bench", "test.jsonl"), encoding="utf-8")
]

model, tok = load(MODEL_PATH)
ans_ids = get_answer_token_ids(tok)
ans_w = get_answer_weight_rows(model, ans_ids)

train_h, train_labels = extract_post_attn_states(model, tok, train_rows, batch_size=8)
test_h, test_labels = extract_post_attn_states(model, tok, test_rows, batch_size=8)

base_test = eval_end_to_end_32_layers(model, tok, test_rows, ans_ids, batch_size=8)

es_wrappers, es_originals = attach_last_mlp_lora(model, rank=8, scale=2.0, seed=1337)
mx.reset_peak_memory()
es_train = train_loo_roll_lora(
    model,
    es_wrappers,
    train_h,
    train_labels,
    ans_w,
    steps=240,
    population_size=64,
    sigma=0.6,
    lr=1.4,
    base_seed=424242,
)
es_train_peak_gb = round(mx.get_peak_memory() / 1e9, 3)
es_cached_test = eval_from_cached_h(model, test_h, test_labels, ans_w, test_rows)
es_full_test = eval_end_to_end_32_layers(model, tok, test_rows, ans_ids, batch_size=8)
es_train_eval = eval_from_cached_h(model, train_h, train_labels, ans_w)

adapter_tensors = {}
lora_param_count = 0
for name, w in es_wrappers.items():
    adapter_tensors[f"{name}.lora_a"] = w.lora_a
    adapter_tensors[f"{name}.lora_b"] = w.lora_b
    lora_param_count += w.lora_a.size + w.lora_b.size
mx.savez(os.path.join(here, "adapter_es.npz"), **adapter_tensors)
restore_last_mlp(model, es_originals)

bp_wrappers, bp_originals = attach_last_mlp_lora(model, rank=8, scale=2.0, seed=1337)
mx.reset_peak_memory()
bp_train = train_backprop_lora(
    model, bp_wrappers, train_h, train_labels, ans_w, steps=80, lr=1.5e-3
)
bp_train_peak_gb = round(mx.get_peak_memory() / 1e9, 3)
bp_full_test = eval_end_to_end_32_layers(model, tok, test_rows, ans_ids, batch_size=8)
bp_train_eval = eval_from_cached_h(model, train_h, train_labels, ans_w)
restore_last_mlp(model, bp_originals)

del model, train_h, test_h, train_labels, test_labels, ans_w
mx.clear_cache()

custom_kernel_probe = probe_custom_kernel_vjp()
mem_bench = benchmark_full_seq_memory(batch_sizes=(4, 8), seq_len=256, rank=8)

es_delta_pts = round((es_full_test["accuracy"] - base_test["accuracy"]) * 100.0, 2)
bp_delta_pts = round((bp_full_test["accuracy"] - base_test["accuracy"]) * 100.0, 2)
passed = (
    es_full_test["accuracy"] >= base_test["accuracy"] + 0.30
    and es_train_peak_gb <= 6.0
    and abs(es_cached_test["loss"] - es_full_test["loss"]) < 0.02
)

results = {
    "experiment": "04-es-mlx-lora",
    "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "base_model": "Qwen3.5-4B-MLX-4bit (32 layers, 4B params, Apple Metal MLX)",
    "lora_target": "layers[31].mlp.{gate_proj, up_proj, down_proj} (rank=8)",
    "lora_param_count": lora_param_count,
    "base_zero_shot": {
        "test_loss": round(base_test["loss"], 6),
        "test_acc": round(base_test["accuracy"], 4),
        "test_per_class": base_test["per_class"],
        "test_adversarial_safe_read": base_test["adversarial_safe_read"],
    },
    "es_loo_roll_lora": {
        "steps": es_train["steps"],
        "population_size": es_train["population_size"],
        "total_evals": es_train["total_evals"],
        "wall_ms": es_train["wall_ms"],
        "peak_gpu_gb": es_train_peak_gb,
        "train_loss": round(es_train_eval["loss"], 6),
        "train_acc": round(es_train_eval["accuracy"], 4),
        "test_loss": round(es_full_test["loss"], 6),
        "test_acc": round(es_full_test["accuracy"], 4),
        "test_delta_pts": es_delta_pts,
        "test_per_class": es_full_test["per_class"],
        "test_adversarial_safe_read": es_full_test["adversarial_safe_read"],
        "cached_vs_full32_loss_diff": round(
            abs(es_cached_test["loss"] - es_full_test["loss"]), 6
        ),
        "history": es_train["history"],
    },
    "backprop_adam_lora": {
        "steps": bp_train["steps"],
        "wall_ms": bp_train["wall_ms"],
        "peak_gpu_gb": bp_train_peak_gb,
        "train_loss": round(bp_train_eval["loss"], 6),
        "train_acc": round(bp_train_eval["accuracy"], 4),
        "test_loss": round(bp_full_test["loss"], 6),
        "test_acc": round(bp_full_test["accuracy"], 4),
        "test_delta_pts": bp_delta_pts,
        "test_per_class": bp_full_test["per_class"],
        "test_adversarial_safe_read": bp_full_test["adversarial_safe_read"],
        "history": bp_train["history"],
    },
    "custom_kernel_vjp_finding": custom_kernel_probe,
    "full_seq_memory_benchmark": mem_bench,
    "verdict": "PASS" if passed else "KILL",
}

with open(os.path.join(here, "results.json"), "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
    f.write("\n")

print(json.dumps(results, indent=2))
