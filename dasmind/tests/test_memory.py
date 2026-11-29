import numpy as np

from conftest import needs_kernel
from dasmind.memory import WORDS, Store, encode, features, overlap

FACTS = ["我叫李明，是一名研究生，住在杭州。", "我最喜欢的编程语言是 Rust 和 Python。",
         "My cat's name is Mochi and she is three years old.", "下周三下午三点要和导师讨论论文的实验部分。",
         "I am allergic to peanuts.", "The M4 Mac mini has 16 GB of unified memory.", "我不喜欢吃香菜。"]
QUERIES = [("我住在哪里？", 0), ("我喜欢什么编程语言", 1), ("what is my cat called?", 2), ("和导师的讨论是什么时候", 3),
           ("Am I allergic to anything?", 4), ("how much memory does the mac mini have", 5), ("香菜可以吗", 6)]


def test_features_normalise_and_overlap():
    f = features("My cat's toys")
    assert "w:cat" in f and "w:toy" in f and "w:my" not in f
    assert "c2:杭州" in features("住在杭州")
    assert overlap(features("今天天气很好"), features("今天天气不错")) > overlap(features("今天天气很好"), features("量子计算"))


def test_codes_are_locality_sensitive():
    a, b, c = (encode(features(t)) for t in ("我最喜欢的编程语言是 Rust", "我最喜欢的编程语言是 Python", "明天去公园散步"))
    assert a.shape == (WORDS,) and a.dtype == np.uint64
    ham = lambda x, y: int(np.bitwise_count(x ^ y).sum())
    assert ham(a, b) < ham(a, c)


def test_store_recall_dedupe_persist(tmp_path):
    st = Store(tmp_path / "m.db")
    ids = [st.add_memory(t, kind="fact", importance=0.9) for t in FACTS]
    assert st.add_memory(FACTS[0], kind="fact") == ids[0]  # near-duplicate is merged
    assert st.count_memories() == len(FACTS)
    for q, want in QUERIES:
        res = st.search(q, k=3)
        assert res and res[0]["text"] == FACTS[want], q
    assert st.search("今天天气怎么样") == []
    sid = st.create_session("t")["id"]
    st.add_memory("我的车是红色的特斯拉。", kind="fact", session=sid)
    assert st.search("我的车是什么颜色", exclude_session=sid) == []
    st.close()
    st = Store(tmp_path / "m.db")
    assert st.count_memories() == len(FACTS) + 1
    assert st.search("peanuts allergy")[0]["text"] == FACTS[4]
    assert st.delete_memory(ids[4]) and not any(m["id"] == ids[4] for m in st.search("peanuts allergy"))


def test_sessions_messages_settings(tmp_path):
    st = Store(tmp_path / "s.db")
    s = st.create_session("hello")
    st.add_message(s["id"], "user", "hi", model_content="[mem] hi")
    st.add_message(s["id"], "assistant", "hey", stats={"gen_tokens": 1})
    msgs = st.messages(s["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"] and msgs[1]["stats"] == {"gen_tokens": 1}
    assert st.list_sessions()[0]["n_messages"] == 2
    st.set_setting("x", {"a": 1})
    assert st.get_setting("x") == {"a": 1} and st.get_setting("missing", 5) == 5
    assert st.delete_session(s["id"]) and st.messages(s["id"]) == []


@needs_kernel
def test_neon_hamming_matches_numpy():
    import ctypes

    from dasmind.engine import build_kernel, hamming_topk
    lib = ctypes.CDLL(str(build_kernel()))
    ip = ctypes.POINTER(ctypes.c_int)
    lib.dm_hamming_topk.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ip, ip]
    rng = np.random.default_rng(1)
    db = rng.integers(0, 2 ** 63, size=(5000, WORDS), dtype=np.uint64)
    q = rng.integers(0, 2 ** 63, size=WORDS, dtype=np.uint64)
    _, dist = hamming_topk(lib, db, q, 32)
    d = np.bitwise_count(db ^ q).sum(1)
    assert sorted(np.asarray(dist).tolist()) == sorted(np.sort(d)[:32].tolist())
