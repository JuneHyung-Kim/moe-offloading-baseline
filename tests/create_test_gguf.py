#!/usr/bin/env python3
"""Generate a tiny qwen3moe GGUF fixture plus a numpy reference for tests.

The model is intentionally minuscule (a few layers, tiny dims) with deterministic
random F32 weights. Its hyperparameters mirror the real Qwen3 MoE structure
(routed-only experts, per-head q/k norm, GQA), so the parser, expert-offset
arithmetic, and forward graph can be exercised without a multi-GB download.

Note head_dim is chosen so n_heads*head_dim != n_embd, matching the real model
(e.g. 32*128=4096 vs hidden 2048) — this catches any confusion between the
attention dimension and the embedding dimension.

Alongside the GGUF, a sidecar text file (`tiny_qwen3moe.ref`) holds a numpy
reference for a single-token "attention + router" pass (Graph A) from a fixed
input hidden state: the post-attention hidden, and the selected experts +
normalized combine weights. With a single token the attention output reduces to
the V/O path (softmax over one key is 1), so the reference is exact and free of
RoPE/score subtleties; full multi-token attention numerics are validated
end-to-end against a reference engine later.

    pip install gguf numpy
    python3 tests/create_test_gguf.py            # writes tests/tiny_qwen3moe.{gguf,ref}
"""

import argparse
import os

import numpy as np
from gguf import GGUFWriter

ARCH = "qwen3moe"

# --- fixture hyperparameters (kept in sync with tests/test_main.cpp) ---
N_LAYERS = 2
N_EMBD = 32
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = 12          # n_heads*head_dim = 48 != n_embd (32), as in the real model
N_EXPERT = 8
N_EXPERT_USED = 2
N_FF_EXP = 16
VOCAB_SIZE = 64
CONTEXT_LENGTH = 128
ROPE_THETA = 1000000.0
RMS_EPS = 1e-6


def rnd(*shape):
    # Small-magnitude weights keep the reference forward numerically tame.
    return (np.random.randn(*shape) * 0.02).astype(np.float32)


def rnd_norm(*shape):
    # RMSNorm gains are ~1.0 in real models. Using 0.02 here would shrink the
    # normalized activations to noise and make the expert output negligible
    # (then a wrong expert selection could not be detected by the test).
    return (1.0 + 0.1 * np.random.randn(*shape)).astype(np.float32)


def rms_norm(x, weight, eps):
    # Matches ggml_rms_norm (normalize over the last axis) followed by a
    # learned elementwise scale.
    var = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)).astype(np.float32) * weight


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def silu(x):
    return x / (1.0 + np.exp(-x))


def layer_reference(T, layer, h_in):
    """Single-token full layer (attention -> router -> experts) from h_in.

    With one token, attention (softmax over a single key) returns V, so q/k norm
    and RoPE do not affect the result; the attention output is purely the V/O
    path. Returns (sa_out, selected_experts, combine_weights, layer_out)."""
    p = f"blk.{layer}."
    eps = RMS_EPS

    normed = rms_norm(h_in, T[p + "attn_norm.weight"], eps)        # [n_embd]
    v = T[p + "attn_v.weight"] @ normed                            # [n_kv*head_dim]
    v = v.reshape(N_KV_HEADS, HEAD_DIM)

    heads_per_kv = N_HEADS // N_KV_HEADS
    attn = np.concatenate([v[h // heads_per_kv] for h in range(N_HEADS)])  # [n_head*head_dim]
    attn_out = T[p + "attn_output.weight"] @ attn                  # [n_embd]
    sa_out = (h_in + attn_out).astype(np.float32)

    ffn_normed = rms_norm(sa_out, T[p + "ffn_norm.weight"], eps)   # [n_embd]
    logits = T[p + "ffn_gate_inp.weight"] @ ffn_normed            # [n_expert]
    probs = softmax(logits)
    order = np.argsort(probs)[::-1]
    selected = order[:N_EXPERT_USED]
    weights = probs[selected]
    weights = weights / np.sum(weights)                            # expert_weights_norm

    # SwiGLU expert FFN for each selected expert, combined by router weights.
    gate_w = T[p + "ffn_gate_exps.weight"]   # [n_expert, n_ff_exp, n_embd]
    up_w = T[p + "ffn_up_exps.weight"]       # [n_expert, n_ff_exp, n_embd]
    down_w = T[p + "ffn_down_exps.weight"]   # [n_expert, n_embd, n_ff_exp]
    moe = np.zeros(N_EMBD, dtype=np.float32)
    for e, wgt in zip(selected, weights):
        g = gate_w[e] @ ffn_normed           # [n_ff_exp]
        u = up_w[e] @ ffn_normed             # [n_ff_exp]
        d = down_w[e] @ (silu(g) * u)        # [n_embd]
        moe += wgt * d
    layer_out = (sa_out + moe).astype(np.float32)
    return sa_out, selected.astype(np.int32), weights.astype(np.float32), layer_out


def logits_reference(T, token_id):
    """Single-token full-model forward -> logits. With one token at position 0,
    attention reduces to the V/O path in every layer (no RoPE effect), so the
    whole forward is the layer chain applied to the embedding row, then the LM
    head. Exact and free of RoPE/causal subtleties."""
    h = T["token_embd.weight"][token_id].astype(np.float32)
    for l in range(N_LAYERS):
        _, _, _, h = layer_reference(T, l, h)
    normed = rms_norm(h, T["output_norm.weight"], RMS_EPS)
    return (T["output.weight"] @ normed).astype(np.float32)


def write_ref(path, h_in, refs, logits_token, logits):
    # One line per entry: "label val0 val1 ...". The C++ test reads label +
    # values uniformly (scalars are just single-value lines).
    def line(f, label, vals):
        f.write(label + " " + " ".join(repr(float(v)) for v in vals) + "\n")

    def line_i(f, label, vals):
        f.write(label + " " + " ".join(str(int(v)) for v in vals) + "\n")

    with open(path, "w") as f:
        line_i(f, "n_embd", [N_EMBD])
        line_i(f, "n_expert", [N_EXPERT])
        line_i(f, "n_expert_used", [N_EXPERT_USED])
        line(f, "input_hidden", h_in)
        for layer, (sa_out, selected, weights, layer_out) in refs.items():
            line(f, f"layer{layer}_sa_out", sa_out)
            line_i(f, f"layer{layer}_selected", selected)
            line(f, f"layer{layer}_weights", weights)
            line(f, f"layer{layer}_out", layer_out)
        line_i(f, "logits_token", [logits_token])
        line(f, "logits", logits)


def main():
    ap = argparse.ArgumentParser()
    base = os.path.join(os.path.dirname(__file__), "tiny_qwen3moe")
    ap.add_argument("--out", default=base + ".gguf")
    ap.add_argument("--ref", default=base + ".ref")
    args = ap.parse_args()

    np.random.seed(0)

    q_dim = N_HEADS * HEAD_DIM
    kv_dim = N_KV_HEADS * HEAD_DIM

    # Build every tensor as a numpy array first (orientation = PyTorch Linear:
    # weight is [out, in], so y = W @ x). GGUFWriter reverses the numpy shape to
    # form ggml's `ne`, giving ne = [in, out] — exactly what ggml_mul_mat wants.
    T = {}
    T["token_embd.weight"] = rnd(VOCAB_SIZE, N_EMBD)
    T["output_norm.weight"] = rnd_norm(N_EMBD)
    T["output.weight"] = rnd(VOCAB_SIZE, N_EMBD)
    for l in range(N_LAYERS):
        p = f"blk.{l}."
        T[p + "attn_norm.weight"] = rnd_norm(N_EMBD)
        T[p + "attn_q.weight"] = rnd(q_dim, N_EMBD)
        T[p + "attn_k.weight"] = rnd(kv_dim, N_EMBD)
        T[p + "attn_v.weight"] = rnd(kv_dim, N_EMBD)
        T[p + "attn_output.weight"] = rnd(N_EMBD, q_dim)
        T[p + "attn_q_norm.weight"] = rnd_norm(HEAD_DIM)
        T[p + "attn_k_norm.weight"] = rnd_norm(HEAD_DIM)
        T[p + "ffn_norm.weight"] = rnd_norm(N_EMBD)
        # Router weights are O(1) (not 0.02) so the top-k logit gaps are well
        # separated — otherwise near-tied probabilities would make expert
        # selection flip under the F16 KV-cache rounding in the engine.
        T[p + "ffn_gate_inp.weight"] = np.random.randn(N_EXPERT, N_EMBD).astype(np.float32)
        # Expert stacks: (n_expert, ff, embd) -> ne with expert dim outermost,
        # so each expert is a contiguous trailing slice. Scaled up (0.3, not
        # 0.02) so the combined expert output is significant relative to the
        # residual — otherwise a wrong expert selection would barely move the
        # layer output and the test would not catch it.
        T[p + "ffn_gate_exps.weight"] = (np.random.randn(N_EXPERT, N_FF_EXP, N_EMBD) * 0.3).astype(np.float32)
        T[p + "ffn_up_exps.weight"] = (np.random.randn(N_EXPERT, N_FF_EXP, N_EMBD) * 0.3).astype(np.float32)
        T[p + "ffn_down_exps.weight"] = (np.random.randn(N_EXPERT, N_EMBD, N_FF_EXP) * 0.3).astype(np.float32)

    w = GGUFWriter(args.out, ARCH)
    w.add_string("general.name", "tiny-qwen3moe")
    w.add_uint32(f"{ARCH}.block_count", N_LAYERS)
    w.add_uint32(f"{ARCH}.context_length", CONTEXT_LENGTH)
    w.add_uint32(f"{ARCH}.embedding_length", N_EMBD)
    w.add_uint32(f"{ARCH}.attention.head_count", N_HEADS)
    w.add_uint32(f"{ARCH}.attention.head_count_kv", N_KV_HEADS)
    w.add_uint32(f"{ARCH}.attention.key_length", HEAD_DIM)
    w.add_uint32(f"{ARCH}.attention.value_length", HEAD_DIM)
    w.add_float32(f"{ARCH}.attention.layer_norm_rms_epsilon", RMS_EPS)
    w.add_float32(f"{ARCH}.rope.freq_base", ROPE_THETA)
    w.add_uint32(f"{ARCH}.expert_count", N_EXPERT)
    w.add_uint32(f"{ARCH}.expert_used_count", N_EXPERT_USED)
    w.add_uint32(f"{ARCH}.expert_feed_forward_length", N_FF_EXP)
    w.add_bool(f"{ARCH}.expert_weights_norm", True)
    w.add_uint32(f"{ARCH}.vocab_size", VOCAB_SIZE)
    for name, arr in T.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}")

    # Numpy reference for single-token Graph A from a fixed input hidden.
    rng = np.random.RandomState(123)
    h_in = (rng.randn(N_EMBD)).astype(np.float32)
    refs = {l: layer_reference(T, l, h_in) for l in range(N_LAYERS)}
    logits_token = 7
    logits = logits_reference(T, logits_token)
    write_ref(args.ref, h_in, refs, logits_token, logits)
    print(f"wrote {args.ref}")


if __name__ == "__main__":
    main()
