import json
import os
import re
import mlx.core as mx
from mlx_lm import load
from lora_es import (
    MODEL_PATH,
    attach_last_mlp_lora,
    eval_end_to_end_32_layers,
    eval_from_cached_h,
    extract_post_attn_states,
    get_answer_token_ids,
    get_answer_weight_rows,
    restore_last_mlp,
)

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "lora_es.py"), encoding="utf-8").read()
forbidden = re.compile(r"\b(value_and_grad|mx\.grad|optimizers|backward|autograd)\b")
assert forbidden.search(src) is None, "lora_es.py must not call backprop/autograd"

rows = [
    json.loads(line)
    for line in open(os.path.join(here, "..", "bench", "test.jsonl"), encoding="utf-8")
][:16]

model, tok = load(MODEL_PATH)
ans_ids = get_answer_token_ids(tok)
ans_w = get_answer_weight_rows(model, ans_ids)

h_cached, labels = extract_post_attn_states(model, tok, rows, batch_size=8)
wrappers, originals = attach_last_mlp_lora(model, rank=8, scale=2.0, seed=1337)

for w in wrappers.values():
    w.lora_b = mx.random.normal(w.lora_b.shape, key=mx.random.key(77), dtype=mx.float32) * 0.02
mx.eval(*[w.lora_b for w in wrappers.values()])

cached_res = eval_from_cached_h(model, h_cached, labels, ans_w, rows)
full_res = eval_end_to_end_32_layers(model, tok, rows, ans_ids, batch_size=8)
restore_last_mlp(model, originals)

loss_diff = abs(cached_res["loss"] - full_res["loss"])
assert loss_diff < 2e-2, f"cached vs full 32-layer loss mismatch: {loss_diff}"
assert cached_res["accuracy"] == full_res["accuracy"], "cached vs full accuracy mismatch"
print(
    f"04-es-mlx-lora unit tests passed: zero-backprop audit clean, cached-vs-32-layer loss_diff={loss_diff:.6f}, acc={full_res['accuracy']:.4f}"
)
