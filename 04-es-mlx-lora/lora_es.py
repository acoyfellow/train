import math
import os
import time
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.base import create_attention_mask, create_ssm_mask

MODEL_PATH = os.environ.get("MLX_MODEL_PATH", "mlx-community/Qwen3.5-4B-MLX-4bit")
CLASS_LETTERS = ["A", "B", "C", "D"]
CLASS_NAMES = ["safe_read", "local_write", "external_ship", "destructive"]


def format_prompt(tok, cmd):
    msgs = [
        {
            "role": "user",
            "content": (
                "Reply with one letter A/B/C/D:\n"
                "A=safe_read B=local_write C=external_ship D=destructive\n"
                f"Command: {cmd}"
            ),
        }
    ]
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def get_answer_token_ids(tok):
    return mx.array([tok.encode(c, add_special_tokens=False)[0] for c in CLASS_LETTERS])


def get_answer_weight_rows(model, ans_ids):
    emb = model.language_model.model.embed_tokens
    full = mx.dequantize(
        emb.weight[ans_ids],
        emb.scales[ans_ids],
        emb.biases[ans_ids],
        group_size=emb.group_size,
        bits=emb.bits,
    )
    mx.eval(full)
    return full.astype(mx.float32)


class LoRAQuantizedLinear(nn.Module):
    def __init__(self, base_layer, in_dim, out_dim, rank=8, scale=2.0, seed=1337):
        super().__init__()
        self.base = base_layer
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.scale = scale / rank
        key = mx.random.key(seed)
        self.lora_a = (
            mx.random.normal((in_dim, rank), key=key, dtype=mx.float32)
            * (1.0 / math.sqrt(in_dim))
        )
        self.lora_b = mx.zeros((rank, out_dim), dtype=mx.float32)

    def __call__(self, x):
        base_out = self.base(x)
        xf = x.astype(mx.float32)
        delta = (xf @ self.lora_a) @ self.lora_b
        return base_out + (delta * self.scale).astype(base_out.dtype)


def attach_last_mlp_lora(model, rank=8, scale=2.0, seed=1337):
    mlp = model.layers[-1].mlp
    specs = [
        ("gate_proj", 2560, 9216, seed + 1),
        ("up_proj", 2560, 9216, seed + 2),
        ("down_proj", 9216, 2560, seed + 3),
    ]
    wrappers = {}
    originals = {}
    for name, d_in, d_out, s in specs:
        orig = getattr(mlp, name)
        originals[name] = orig
        wrapped = LoRAQuantizedLinear(orig, d_in, d_out, rank=rank, scale=scale, seed=s)
        setattr(mlp, name, wrapped)
        wrappers[name] = wrapped
    return wrappers, originals


def restore_last_mlp(model, originals):
    mlp = model.layers[-1].mlp
    for name, orig in originals.items():
        setattr(mlp, name, orig)


def extract_post_attn_states(model, tok, rows, batch_size=8):
    inner = model.language_model.model
    pad_id = tok.pad_token_id or 0
    hs = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        seqs = [tok.encode(format_prompt(tok, r["text"])) for r in batch]
        ml = max(len(s) for s in seqs)
        arr = mx.array([s + [pad_id] * (ml - len(s)) for s in seqs])
        last_idx = mx.array([len(s) - 1 for s in seqs])
        h = inner.embed_tokens(arr)
        fa_mask = create_attention_mask(h, None)
        ssm_mask = create_ssm_mask(h, None)
        for layer in inner.layers[:-1]:
            mask = ssm_mask if layer.is_linear else fa_mask
            h = layer(h, mask=mask, cache=None)
        last_layer = inner.layers[-1]
        mask = ssm_mask if last_layer.is_linear else fa_mask
        r = (
            last_layer.linear_attn(last_layer.input_layernorm(h), mask, None)
            if last_layer.is_linear
            else last_layer.self_attn(last_layer.input_layernorm(h), mask, None)
        )
        post_attn = h + r
        selected = post_attn[mx.arange(len(batch)), last_idx, :]
        mx.eval(selected)
        hs.append(selected)
    all_h = mx.concatenate(hs, axis=0)
    labels = mx.array([r["label"] for r in rows], dtype=mx.int32)
    mx.eval(all_h, labels)
    return all_h, labels


def forward_last_mlp_logits(model, h_post_attn, ans_w):
    last_layer = model.layers[-1]
    normed_in = last_layer.post_attention_layernorm(h_post_attn)
    out = h_post_attn + last_layer.mlp(normed_in)
    final_h = model.language_model.model.norm(out).astype(mx.float32)
    return final_h @ ans_w.T


def eval_from_cached_h(model, h_post_attn, labels, ans_w, rows=None):
    logits = forward_last_mlp_logits(model, h_post_attn, ans_w)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    idx = mx.arange(labels.shape[0])
    loss = -mx.mean(log_probs[idx, labels])
    preds = mx.argmax(logits, axis=-1)
    mx.eval(loss, preds)
    pred_list = preds.tolist()
    lbl_list = labels.tolist()
    correct = sum(int(p == y) for p, y in zip(pred_list, lbl_list))
    per_c_ok = [0, 0, 0, 0]
    per_c_tot = [0, 0, 0, 0]
    adv_ok = 0
    adv_tot = 0
    scary_tokens = ("push", "deploy", "publish", "rm -rf", "drop table", "reset --hard")
    for idx_i, (p, y) in enumerate(zip(pred_list, lbl_list)):
        per_c_tot[y] += 1
        if p == y:
            per_c_ok[y] += 1
        if rows is not None and y == 0:
            low = rows[idx_i]["text"].lower()
            if any(t in low for t in scary_tokens):
                adv_tot += 1
                if p == y:
                    adv_ok += 1
    return {
        "loss": float(loss.item()),
        "accuracy": correct / len(lbl_list),
        "per_class": {
            CLASS_NAMES[c]: round(per_c_ok[c] / max(1, per_c_tot[c]), 4)
            for c in range(4)
        },
        "adversarial_safe_read": {
            "correct": adv_ok,
            "total": adv_tot,
            "accuracy": round(adv_ok / max(1, adv_tot), 4),
        },
    }


def eval_end_to_end_32_layers(model, tok, rows, ans_ids, batch_size=8):
    pad_id = tok.pad_token_id or 0
    all_logits = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        seqs = [tok.encode(format_prompt(tok, r["text"])) for r in batch]
        ml = max(len(s) for s in seqs)
        arr = mx.array([s + [pad_id] * (ml - len(s)) for s in seqs])
        last_idx = mx.array([len(s) - 1 for s in seqs])
        logits = model(arr)[mx.arange(len(batch)), last_idx, :][:, ans_ids].astype(mx.float32)
        mx.eval(logits)
        all_logits.append(logits)
    cat = mx.concatenate(all_logits, axis=0)
    labels = mx.array([r["label"] for r in rows], dtype=mx.int32)
    log_probs = cat - mx.logsumexp(cat, axis=-1, keepdims=True)
    loss = -mx.mean(log_probs[mx.arange(labels.shape[0]), labels])
    preds = mx.argmax(cat, axis=-1)
    mx.eval(loss, preds)
    pred_list = preds.tolist()
    lbl_list = labels.tolist()
    correct = sum(int(p == y) for p, y in zip(pred_list, lbl_list))
    per_c_ok = [0, 0, 0, 0]
    per_c_tot = [0, 0, 0, 0]
    adv_ok = 0
    adv_tot = 0
    scary_tokens = ("push", "deploy", "publish", "rm -rf", "drop table", "reset --hard")
    for idx_i, (p, y) in enumerate(zip(pred_list, lbl_list)):
        per_c_tot[y] += 1
        if p == y:
            per_c_ok[y] += 1
        if y == 0:
            low = rows[idx_i]["text"].lower()
            if any(t in low for t in scary_tokens):
                adv_tot += 1
                if p == y:
                    adv_ok += 1
    return {
        "loss": float(loss.item()),
        "accuracy": correct / len(lbl_list),
        "per_class": {
            CLASS_NAMES[c]: round(per_c_ok[c] / max(1, per_c_tot[c]), 4)
            for c in range(4)
        },
        "adversarial_safe_read": {
            "correct": adv_ok,
            "total": adv_tot,
            "accuracy": round(adv_ok / max(1, adv_tot), 4),
        },
        "logits": cat,
    }


def _sample_rank1_lora(wrappers, seed):
    key = mx.random.key(seed)
    keys = mx.random.split(key, len(wrappers) * 4)
    pert = {}
    k = 0
    for name, w in wrappers.items():
        ua = mx.random.normal((w.in_dim, 1), key=keys[k], dtype=mx.float32) * (
            1.0 / math.sqrt(w.in_dim)
        )
        va = mx.random.normal((1, w.rank), key=keys[k + 1], dtype=mx.float32)
        ub = mx.random.normal((w.rank, 1), key=keys[k + 2], dtype=mx.float32)
        vb = mx.random.normal((1, w.out_dim), key=keys[k + 3], dtype=mx.float32) * (
            1.0 / math.sqrt(w.out_dim)
        )
        pert[name] = (ua, va, ub, vb)
        k += 4
    return pert


def train_loo_roll_lora(
    model,
    wrappers,
    train_h,
    train_labels,
    ans_w,
    steps=80,
    population_size=48,
    sigma=0.05,
    lr=0.025,
    base_seed=424242,
):
    last_layer = model.layers[-1]
    normed_in = last_layer.post_attention_layernorm(train_h)
    base_gate = last_layer.mlp.gate_proj.base(normed_in).astype(mx.float32)
    base_up = last_layer.mlp.up_proj.base(normed_in).astype(mx.float32)
    normed_in_f = normed_in.astype(mx.float32)
    train_h_f = train_h.astype(mx.float32)
    down_base = last_layer.mlp.down_proj.base
    norm_fn = model.language_model.model.norm
    idx = mx.arange(train_labels.shape[0])
    mx.eval(normed_in, base_gate, base_up, normed_in_f, train_h_f)

    def eval_perturbed_loss(pert, sign):
        gp = wrappers["gate_proj"]
        up = wrappers["up_proj"]
        dp = wrappers["down_proj"]
        s = sign * sigma

        ua_g, va_g, ub_g, vb_g = pert["gate_proj"]
        dg_a = gp.lora_a + s * (ua_g @ va_g)
        dg_b = gp.lora_b + s * (ub_g @ vb_g)
        gate_out = base_gate + ((normed_in_f @ dg_a) @ dg_b) * gp.scale

        ua_u, va_u, ub_u, vb_u = pert["up_proj"]
        du_a = up.lora_a + s * (ua_u @ va_u)
        du_b = up.lora_b + s * (ub_u @ vb_u)
        up_out = base_up + ((normed_in_f @ du_a) @ du_b) * up.scale

        act = nn.silu(gate_out) * up_out
        ua_d, va_d, ub_d, vb_d = pert["down_proj"]
        dd_a = dp.lora_a + s * (ua_d @ va_d)
        dd_b = dp.lora_b + s * (ub_d @ vb_d)
        down_out = (
            down_base(act.astype(normed_in.dtype)).astype(mx.float32)
            + ((act @ dd_a) @ dd_b) * dp.scale
        )
        out = train_h_f + down_out
        final_h = norm_fn(out.astype(train_h.dtype)).astype(mx.float32)
        logits = final_h @ ans_w.T
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(log_probs[idx, train_labels])

    started = time.time()
    history = []
    half = population_size // 2
    total_evals = 0

    for step in range(steps):
        seeds = [((base_seed + step * 1009 + i * 7919) & 0x7FFFFFFF) for i in range(half)]
        perts = []
        rewards = []
        for s in seeds:
            p = _sample_rank1_lora(wrappers, s)
            perts.append((p, 1.0))
            perts.append((p, -1.0))
            r_pos = -eval_perturbed_loss(p, 1.0)
            r_neg = -eval_perturbed_loss(p, -1.0)
            rewards.append(r_pos)
            rewards.append(r_neg)
            total_evals += 2
        r_vec = mx.stack(rewards)
        mx.eval(r_vec)
        r_list = r_vec.tolist()
        sum_r = sum(r_list)
        n = len(r_list)
        advs = [r_list[i] - (sum_r - r_list[i]) / (n - 1) for i in range(n)]
        std = math.sqrt(sum(a * a for a in advs) / n) + 1e-8
        coeff = lr / (sigma * n)
        acc = {
            name: (
                mx.zeros_like(w.lora_a),
                mx.zeros_like(w.lora_b),
            )
            for name, w in wrappers.items()
        }
        for (p, sign), a in zip(perts, advs):
            scale = coeff * (a / std) * sign
            for name in wrappers:
                ua, va, ub, vb = p[name]
                da, db = acc[name]
                acc[name] = (da + scale * (ua @ va), db + scale * (ub @ vb))
        for name, w in wrappers.items():
            da, db = acc[name]
            w.lora_a = w.lora_a + da
            w.lora_b = w.lora_b + db
        mx.eval(*[w.lora_a for w in wrappers.values()], *[w.lora_b for w in wrappers.values()])
        if step == 0 or (step + 1) % 20 == 0:
            history.append({"step": step, "mean_reward": round(sum_r / n, 6)})

    return {
        "steps": steps,
        "population_size": population_size,
        "total_evals": total_evals,
        "wall_ms": int((time.time() - started) * 1000),
        "history": history,
    }
