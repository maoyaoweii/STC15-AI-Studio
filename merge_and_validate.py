# -*- coding: utf-8 -*-
"""
合并并校验：本地生成数据集 + DeepSeek/ChatGPT 合成数据集 (dataset/extra_llm.jsonl)
检查项：
1. 合法 JSON & messages 结构完整
2. 过滤掉明显违反 Keil C51 (C89) 规范的脏样本（如 `for (int i` / `for (unsigned`）
3. 按 user prompt 去重
4. 输出最终训练集：dataset/stc89c52_sft_merged.jsonl
"""
import json
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset")
BASE_FILE = os.path.join(DATA_DIR, "stc15w4k32s4_sft.jsonl")
BOOST_FILE = os.path.join(DATA_DIR, "weak_area_boost.jsonl")
V5_FILE = os.path.join(DATA_DIR, "v5_multiturn_fix.jsonl")
V6_FACTORY_FILE = os.path.join(DATA_DIR, "v6_factory_full.jsonl")
V6_GITHUB_FILE = os.path.join(DATA_DIR, "v6_github_drivers.jsonl")
V7_BOOST_FILE = os.path.join(DATA_DIR, "v7_boost_peripherals.jsonl")
V7_MEGA_FILE = os.path.join(DATA_DIR, "v7_mega_expand.jsonl")
EXTRA_FILE = os.path.join(DATA_DIR, "extra_llm.jsonl")
OUT_FILE = os.path.join(DATA_DIR, "stc15w4k32s4_sft_merged.jsonl")

BAD_C99_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|char|uchar|uint)\s+")


def load_jsonl(path):
    items = []
    if not os.path.exists(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw or raw.startswith("```"):
                continue
            try:
                obj = json.loads(raw)
                msgs = obj.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                assistant = msgs[-1].get("content", "")
                if BAD_C99_RE.search(assistant):
                    print(f"[SKIP C99] {os.path.basename(path)}:{lineno}")
                    continue
                items.append(obj)
            except Exception as e:
                print(f"[SKIP JSON ERROR] {os.path.basename(path)}:{lineno} -> {e}")
    return items


def main():
    base_items = load_jsonl(BASE_FILE)
    boost_items = load_jsonl(BOOST_FILE)
    v5_items = load_jsonl(V5_FILE)
    v6_factory_items = load_jsonl(V6_FACTORY_FILE)
    v6_github_items = load_jsonl(V6_GITHUB_FILE)
    v7_boost_items = load_jsonl(V7_BOOST_FILE)
    v7_mega_items = load_jsonl(V7_MEGA_FILE)
    extra_items = load_jsonl(EXTRA_FILE)
    seen = set()
    merged = []
    for obj in base_items + boost_items + v5_items + v6_factory_items + v6_github_items + v7_boost_items + v7_mega_items + extra_items:
        # 用所有 user 消息拼接作为去重键，避免不同程序的多轮报错提示冲突
        user_turns = "||".join(m.get("content", "").strip() for m in obj["messages"] if m.get("role") == "user")
        key = user_turns + f"__len{len(obj['messages'])}"
        if key in seen:
            continue
        seen.add(key)
        merged.append(obj)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        for obj in merged:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(
        f"Base: {len(base_items)} | Boost: {len(boost_items)} | V5: {len(v5_items)} | "
        f"V6_Factory: {len(v6_factory_items)} | V6_GitHub: {len(v6_github_items)} | "
        f"V7_Boost: {len(v7_boost_items)} | V7_Mega: {len(v7_mega_items)} | "
        f"Extra: {len(extra_items)} | Final Merged: {len(merged)} -> {OUT_FILE}"
    )


if __name__ == "__main__":
    main()
