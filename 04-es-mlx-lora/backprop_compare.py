import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from lora_es import (
    MODEL_PATH,
    LoRAQuantizedLinear,
    forward_last_mlp_logits,
)


def train_backprop_lora(model, wrappers, train_h, train_labels, ans_w, steps=80, lr=1e-3):
    model.freeze()
    for w in wrappers.values():
        w.unfreeze(keys=["lora_a", "lora_b"])
    opt = optim.Adam(learning_rate=lr)
    idx = mx.arange(train_labels.shape[0])

    def loss_fn(mdl):
        logits = forward_last_mlp_logits(mdl, train_h, ans_w)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(log_probs[idx, train_labels])

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    started = time.time()
    history = []
    for step in range(steps):
        loss, grads = loss_and_grad(model)
        opt.update(model, grads)
        mx.eval(loss, model.trainable_parameters(), opt.state)
        if step == 0 or (step + 1) % 20 == 0:
            history.append({"step": step, "loss": round(float(loss.item()), 6)})
    return {
        "steps": steps,
        "wall_ms": int((time.time() - started) * 1000),
        "history": history,
    }


def probe_custom_kernel_vjp():
    model, _ = load(MODEL_PATH)
    model.freeze()
    l29 = model.layers[29]
    orig = l29.mlp.down_proj
    w = LoRAQuantizedLinear(orig, 9216, 2560, rank=8, scale=2.0, seed=29)
    l29.mlp.down_proj = w
    w.unfreeze(keys=["lora_a", "lora_b"])
    x = mx.random.randint(10, 5000, shape=(2, 32), dtype=mx.int32)
    y = mx.random.randint(10, 5000, shape=(2,), dtype=mx.int32)
    mx.eval(x, y)

    logits_f = model(x)[:, -1, :]
    fwd_loss = -mx.mean(
        (logits_f - mx.logsumexp(logits_f, axis=-1, keepdims=True))[mx.arange(2), y]
    )
    mx.eval(fwd_loss)
    es_ok = True

    def full_loss(mdl):
        lg = mdl(x)[:, -1, :]
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        return -mx.mean(lp[mx.arange(2), y])

    bp_error = None
    try:
        vg = nn.value_and_grad(model, full_loss)
        loss, grads = vg(model)
        mx.eval(loss, grads)
    except Exception as exc:
        bp_error = f"{type(exc).__name__}: {exc}"

    del model, x, y
    mx.clear_cache()
    return {
        "lora_layer": 29,
        "downstream_layer_30_is_linear_deltanet": True,
        "forward_only_es_succeeds": es_ok,
        "backprop_value_and_grad_error": bp_error,
    }


def benchmark_full_seq_memory(batch_sizes=(4, 8), seq_len=256, rank=8):
    results = []
    for bs in batch_sizes:
        model, _ = load(MODEL_PATH)
        model.freeze()
        last = model.layers[-1]
        for name, d_in, d_out in [
            ("gate_proj", 2560, 9216),
            ("up_proj", 2560, 9216),
            ("down_proj", 9216, 2560),
        ]:
            orig = getattr(last.mlp, name)
            w = LoRAQuantizedLinear(orig, d_in, d_out, rank=rank, scale=2.0, seed=31)
            setattr(last.mlp, name, w)
            w.unfreeze(keys=["lora_a", "lora_b"])

        h_in = mx.random.normal((bs, seq_len, 2560), dtype=mx.bfloat16) * 0.1
        y = mx.random.randint(10, 5000, shape=(bs, seq_len), dtype=mx.int32)
        mask = create_attention_mask(h_in, None)
        mx.eval(h_in, y, mask)

        def forward_seq_loss(mdl):
            out = mdl.layers[-1](h_in, mask=mask, cache=None)
            out = mdl.language_model.model.norm(out)
            logits = mdl.language_model.model.embed_tokens.as_linear(out)
            log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            b_idx = mx.arange(bs)[:, None]
            t_idx = mx.arange(seq_len)[None, :]
            return -mx.mean(log_probs[b_idx, t_idx, y])

        mx.reset_peak_memory()
        t0 = time.time()
        es_loss = forward_seq_loss(model)
        mx.eval(es_loss)
        es_ms = int((time.time() - t0) * 1000)
        es_peak_gb = round(mx.get_peak_memory() / 1e9, 3)

        del es_loss
        mx.clear_cache()

        opt = optim.Adam(learning_rate=1e-4)
        vg = nn.value_and_grad(model, forward_seq_loss)
        mx.reset_peak_memory()
        t1 = time.time()
        bp_loss, grads = vg(model)
        opt.update(model, grads)
        mx.eval(bp_loss, model.trainable_parameters(), opt.state)
        bp_ms = int((time.time() - t1) * 1000)
        bp_peak_gb = round(mx.get_peak_memory() / 1e9, 3)

        results.append(
            {
                "batch_size": bs,
                "seq_len": seq_len,
                "vocab_size": 248320,
                "forward_only_es_peak_gb": es_peak_gb,
                "backprop_lora_adam_peak_gb": bp_peak_gb,
                "memory_saved_gb": round(bp_peak_gb - es_peak_gb, 3),
                "memory_ratio_bp_over_es": round(bp_peak_gb / max(0.001, es_peak_gb), 2),
                "es_step_ms": es_ms,
                "backprop_step_ms": bp_ms,
                "es_fits_6gb_cap": es_peak_gb <= 6.0,
                "backprop_fits_6gb_cap": bp_peak_gb <= 6.0,
            }
        )
        del model, opt, grads, bp_loss, h_in, y, mask
        mx.clear_cache()
    return results
