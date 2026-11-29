"""PyTorch reference for verifying the native kernel (development only).

Builds ``transformers.Qwen3ForCausalLM`` from the GGUF's dequantized ternary
weights (exactly the values the kernel uses) and evaluates logits in fp32.
Requires ``torch`` and ``transformers``; the app itself does not.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .gguf import GGUFFile

_MAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def hf_config_from_gguf(g: GGUFFile):
    from transformers import Qwen3Config

    md = g.metadata
    a = md["general.architecture"]
    rope_scaling = None
    if md.get(f"{a}.rope.scaling.type") == "yarn":
        rope_scaling = {
            "rope_type": "yarn",
            "factor": float(md[f"{a}.rope.scaling.factor"]),
            "original_max_position_embeddings": int(md[f"{a}.rope.scaling.original_context_length"]),
        }
    return Qwen3Config(
        vocab_size=len(md["tokenizer.ggml.tokens"]),
        hidden_size=md[f"{a}.embedding_length"],
        intermediate_size=md[f"{a}.feed_forward_length"],
        num_hidden_layers=md[f"{a}.block_count"],
        num_attention_heads=md[f"{a}.attention.head_count"],
        num_key_value_heads=md[f"{a}.attention.head_count_kv"],
        head_dim=md[f"{a}.attention.key_length"],
        rms_norm_eps=float(md[f"{a}.attention.layer_norm_rms_epsilon"]),
        rope_theta=float(md[f"{a}.rope.freq_base"]),
        rope_scaling=rope_scaling,
        max_position_embeddings=md[f"{a}.context_length"],
        tie_word_embeddings="output.weight" not in g.tensors,
        attention_bias=False,
        torch_dtype="float32",
    )


def build_reference(gguf_path: str | Path, dtype=None, device: str = "cpu"):
    import torch
    from transformers import Qwen3ForCausalLM

    dtype = dtype or torch.float32
    g = GGUFFile(gguf_path)
    cfg = hf_config_from_gguf(g)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    sd = {}
    for name in g.tensors:
        w = g.dequantize(name)
        if name == "token_embd.weight":
            key = "model.embed_tokens.weight"
        elif name == "output_norm.weight":
            key = "model.norm.weight"
        elif name == "output.weight":
            key = "lm_head.weight"
        else:
            _, i, kind, _ = name.split(".")
            key = f"model.layers.{i}.{_MAP[kind]}.weight"
        t = torch.from_numpy(w)
        if t.shape[0] == 1:
            t = t.reshape(-1)
        sd[key] = t.to(dtype)
    if cfg.tie_word_embeddings:
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    model.load_state_dict(sd, assign=True, strict=True)
    if cfg.tie_word_embeddings:
        model.tie_weights()
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)
    model = model.to(device).eval()
    g.close()
    return model, cfg


def main():
    import argparse

    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--prompts", required=True, help="JSON list of token-id lists")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    model, _ = build_reference(args.gguf)
    prompts = json.loads(Path(args.prompts).read_text())
    out = {}
    for i, ids in enumerate(prompts):
        x = torch.tensor([ids])
        logits = model(x).logits[0].float().numpy()
        out[f"logits_{i}"] = logits[-8:]
        out[f"ids_{i}"] = np.array(ids)
        gen = model.generate(x, max_new_tokens=32, do_sample=False)
        out[f"greedy_{i}"] = gen[0, len(ids):].numpy()
    np.savez(args.out, **out)


if __name__ == "__main__":
    main()
