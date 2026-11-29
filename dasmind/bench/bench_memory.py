"""Long-term memory benchmark: recall@k and latency vs. store size.

40 facts (20 Chinese, 20 English) about a fictional user are stored together with N
template-generated distractor "episode" memories.  Each fact has two queries:
  * lexical   - a natural question sharing some words with the fact
  * paraphrase- the same question with (almost) no shared words, which a lexical/
                SimHash retriever is expected to miss (reported honestly)
Latency is measured for the NEON popcount path and the numpy fallback.

  python3 bench/bench_memory.py --sizes 0,1000,10000,50000 --out memory.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import random
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dasmind.memory import Store  # noqa: E402

FACTS = [
    ("我叫林晓，今年二十八岁。", "我叫什么名字？", "怎么称呼我？"),
    ("我住在杭州西湖区。", "我住在哪个城市？", "我家在什么地方？"),
    ("我在一家做机器人的公司当算法工程师。", "我在什么公司工作？", "我的职业是什么？"),
    ("我最喜欢的编程语言是 Rust。", "我最喜欢哪种编程语言？", "写代码我偏爱用什么？"),
    ("我对花生过敏。", "我对什么过敏？", "有什么食物我不能吃？"),
    ("我的猫叫豆豆，是一只橘猫。", "我的猫叫什么？", "我养的宠物名字是？"),
    ("我每天早上六点半起床跑步。", "我每天几点起床？", "我早晨的锻炼习惯是什么？"),
    ("我的生日是三月十四日。", "我的生日是哪天？", "我哪天出生？"),
    ("我正在学习日语，准备明年去东京旅行。", "我在学习什么语言？", "我明年有什么出行计划？"),
    ("我不喝咖啡，只喝绿茶。", "我喝咖啡吗？", "我平时的饮品偏好？"),
    ("我的导师是王教授，研究方向是强化学习。", "我的导师是谁？", "谁在指导我的研究？"),
    ("我开的车是一辆白色的比亚迪。", "我开什么车？", "我的座驾是什么品牌？"),
    ("我妹妹在北京读大学，学的是医学。", "我妹妹在哪里读大学？", "我家小妹的学业情况？"),
    ("我最喜欢的电影是《星际穿越》。", "我最喜欢的电影是什么？", "哪部片子我最爱看？"),
    ("我的论文截止日期是十二月二十日。", "我的论文什么时候截止？", "我的学位稿件最晚哪天交？"),
    ("我周末喜欢去爬山和拍照。", "我周末喜欢做什么？", "休息日我的爱好？"),
    ("我的电脑是 Mac mini M4，内存 16GB。", "我的电脑是什么配置？", "我用的机器性能怎样？"),
    ("我讨厌香菜，点菜时不要放香菜。", "点菜时我有什么忌口？", "哪种调味绿叶我不吃？"),
    ("我的家乡是四川成都。", "我的家乡是哪里？", "我是哪里人？"),
    ("我养了两盆多肉植物在阳台上。", "我在阳台上养了什么？", "我种了哪些绿植？"),
    ("My best friend is called Daniel and he lives in Berlin.", "Who is my best friend?", "Which buddy of mine is in Germany?"),
    ("I am training for a marathon in April.", "What am I training for?", "Which long-distance race is coming up?"),
    ("My favourite food is ramen with extra egg.", "What is my favourite food?", "Which dish do I love most?"),
    ("I work remotely on Mondays and Fridays.", "Which days do I work remotely?", "When am I home-office?"),
    ("My laptop password hint is the name of my first school.", "What is my laptop password hint?", "How do I remember my login?"),
    ("I play the cello in a community orchestra.", "Which instrument do I play?", "What music do I perform?"),
    ("My daughter Emma starts kindergarten in September.", "When does my daughter start kindergarten?", "When does my kid begin preschool?"),
    ("I prefer dark mode in every editor.", "Do I prefer dark mode?", "Which colour theme do I like?"),
    ("My dentist appointment is on the 3rd of next month.", "When is my dentist appointment?", "When must I see the tooth doctor?"),
    ("I am vegetarian but I eat eggs and cheese.", "Am I vegetarian?", "Do I consume meat?"),
    ("My favourite programming book is Structure and Interpretation of Computer Programs.", "What is my favourite programming book?", "Which SICP-like text do I love?"),
    ("I drive a blue Volvo station wagon.", "What car do I drive?", "Which vehicle do I own?"),
    ("My home Wi-Fi network is called OrangeFox.", "What is my Wi-Fi network called?", "What's the name of my wireless SSID?"),
    ("I studied physics at the University of Toronto.", "Where did I study physics?", "Which college did I graduate from?"),
    ("My mother's birthday is on July 9.", "When is my mother's birthday?", "When was mum born?"),
    ("I keep my bicycle in the basement storage room.", "Where do I keep my bicycle?", "Where is my bike parked?"),
    ("My favourite band is Radiohead.", "What is my favourite band?", "Which group do I listen to most?"),
    ("I am learning to bake sourdough bread.", "What am I learning to bake?", "Which kitchen skill am I practising?"),
    ("My team stand-up meeting is at 9:30 every morning.", "When is my team stand-up meeting?", "What time is the daily sync?"),
    ("I am allergic to cats, so I have a dog named Biscuit.", "What is my dog's name?", "What do I call my pet?"),
]

ZH_TOPICS = ["天气", "股票", "菜谱", "旅行", "电影", "编程", "论文", "健身", "音乐", "游戏", "历史", "物理", "数学", "新闻", "购物",
             "装修", "教育", "医疗", "法律", "汽车"]
ZH_ACTS = ["讨论了", "询问了", "整理了", "比较了", "总结了", "翻译了", "规划了", "调试了"]
ZH_OBJS = ["相关资料", "一些问题", "几个方案", "注意事项", "最新进展", "基础概念", "常见误区", "优缺点"]
EN_TOPICS = ["weather", "stocks", "recipes", "travel", "movies", "python", "papers", "fitness", "music", "games", "history",
             "physics", "algebra", "news", "shopping", "gardening", "school", "health", "law", "cars"]
EN_ACTS = ["discussed", "asked about", "summarised", "compared", "translated", "planned", "debugged", "reviewed"]
EN_OBJS = ["some options", "the basics", "recent updates", "common mistakes", "pros and cons", "a few examples", "the details"]


def distractor(rng: random.Random, i: int) -> str:
    if rng.random() < 0.5:
        return (f"用户在第{i}次对话中{rng.choice(ZH_ACTS)}{rng.choice(ZH_TOPICS)}的{rng.choice(ZH_OBJS)}，"
                f"并提到{rng.choice(ZH_TOPICS)}。")
    return (f"In chat {i} the user {rng.choice(EN_ACTS)} {rng.choice(EN_TOPICS)}, {rng.choice(EN_OBJS)}, "
            f"and mentioned {rng.choice(EN_TOPICS)}.")


def evaluate(st: Store, ids: list[int], key: int, k: int = 4):
    hits1 = hitsk = 0
    lat = []
    for (fact, *queries), mid in zip(FACTS, ids):
        q = queries[key]
        t = time.perf_counter()
        res = st.search(q, k=k, touch=False)
        lat.append((time.perf_counter() - t) * 1e3)
        got = [r["id"] for r in res]
        hits1 += bool(got) and got[0] == mid
        hitsk += mid in got
    n = len(FACTS)
    return hits1 / n, hitsk / n, float(np.median(lat)), float(np.percentile(lat, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="0,1000,10000,50000")
    ap.add_argument("--out")
    args = ap.parse_args()
    lib = None
    try:
        from dasmind.engine import build_kernel
        lib = ctypes.CDLL(str(build_kernel()))
        ip = ctypes.POINTER(ctypes.c_int)
        lib.dm_hamming_topk.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ip, ip]
    except Exception as e:
        print("NEON kernel unavailable, numpy only:", e)
    rng = random.Random(0)
    rows = []
    with tempfile.TemporaryDirectory() as d:
        st = Store(Path(d) / "bench.db")
        ids = [st.add_memory(f[0], kind="fact", importance=0.9) for f in FACTS]
        have = 0
        for n in sorted(int(x) for x in args.sizes.split(",")):
            t = time.perf_counter()
            for i in range(have, n):
                st.add_memory(distractor(rng, i), kind="episode", importance=0.3, dedupe=False)
            add_ms = (time.perf_counter() - t) * 1e3 / max(1, n - have)
            have = n
            row = {"distractors": n, "total": st.count_memories(), "add_ms_per_memory": round(add_ms, 3),
                   "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10), 1)}
            for backend, L in (("neon", lib), ("numpy", None)):
                if backend == "neon" and lib is None:
                    continue
                st.lib = L
                evaluate(st, ids, 0), evaluate(st, ids, 1)  # warm caches so backends are timed alike
                for key, qname in ((0, "lexical"), (1, "paraphrase")):
                    r1, rk, p50, p95 = evaluate(st, ids, key)
                    if backend == "neon" or lib is None:
                        row[f"{qname}_recall@1"] = round(r1, 3)
                        row[f"{qname}_recall@4"] = round(rk, 3)
                    row[f"{backend}_{qname}_p50_ms"] = round(p50, 3)
                    row[f"{backend}_{qname}_p95_ms"] = round(p95, 3)
            print(json.dumps(row), flush=True)
            rows.append(row)
        st.close()
    if args.out:
        Path(args.out).write_text(json.dumps({"facts": len(FACTS), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
