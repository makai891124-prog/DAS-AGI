import pytest

from dasmind import models
from dasmind.tokenizer import render_chat

MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "<think>\nhmm\n</think>\n\na1"}, {"role": "user", "content": "q2"}]


def test_matches_official_template():
    jinja2 = pytest.importorskip("jinja2")
    path = models.models_dir() / "bonsai-tok-chat_template.jinja"
    if not path.exists():
        pytest.skip("chat template not downloaded")
    tpl = jinja2.Environment().from_string(path.read_text())
    assert render_chat(MSGS) == tpl.render(messages=MSGS, add_generation_prompt=True)


def test_history_think_keeps_kv_prefix():
    plain, kv = render_chat(MSGS), render_chat(MSGS, history_think=True)
    assert "a1" in plain and "<think>\n\n</think>\n\na1" in kv
    turn1 = render_chat(MSGS[:2]) + "a1<|im_end|>\n"
    assert kv.startswith(turn1)  # what the model generated is a prefix of the next prompt
