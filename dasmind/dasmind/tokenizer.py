"""Tokenizer + Qwen3 ChatML prompt formatting."""
from __future__ import annotations

from pathlib import Path

IM_START, IM_END, ENDOFTEXT = "<|im_start|>", "<|im_end|>", "<|endoftext|>"


class Tokenizer:
    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer as _T

        self.tk = _T.from_file(str(tokenizer_json))
        self.im_start = self.tk.token_to_id(IM_START)
        self.im_end = self.tk.token_to_id(IM_END)
        self.eot = self.tk.token_to_id(ENDOFTEXT)
        self.stop_ids = {i for i in (self.im_end, self.eot) if i is not None}

    def encode(self, text: str) -> list[int]:
        return self.tk.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special: bool = False) -> str:
        return self.tk.decode(list(ids), skip_special_tokens=skip_special)

    @property
    def vocab_size(self) -> int:
        return self.tk.get_vocab_size()


THINK_EMPTY = "<think>\n\n</think>\n\n"


def render_chat(messages: list[dict], add_generation_prompt: bool = True, history_think: bool = False) -> str:
    """Render messages exactly like Ternary-Bonsai's ``chat_template.jinja`` (no tools).

    Bonsai v1 is a non-thinking model: the template always opens the assistant
    turn with an empty ``<think>`` block and strips reasoning from history.
    ``history_think=True`` keeps that empty block on earlier assistant turns so
    the rendered history equals the tokens that are already in the KV cache
    (enables full prefix reuse across turns; a small deviation from the template).
    """
    out = []
    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if role == "assistant" and "</think>" in content:
            content = content.split("</think>")[-1].lstrip("\n")
        if role == "assistant" and history_think:
            content = THINK_EMPTY + content
        out.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    if add_generation_prompt:
        out.append(f"{IM_START}assistant\n{THINK_EMPTY}")
    return "".join(out)
