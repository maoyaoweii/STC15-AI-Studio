# -*- coding: utf-8 -*-
"""
构建 0.5B 专属 v9 黄金均衡数据集 (v9_05b_golden_sft.jsonl ~2,900 条 + v9_05b_golden_dpo.jsonl 400 对)
核心目标：
1. 彻底解决 35K 大包里 uart(11K)+adc(9K) 占比 60% 导致 0.5B 灾难性遗忘与模板幻觉的问题；
2. 对 35K 大包按 8 大外设类别严格分层限额抽样（共 1,500 条），并经过 C89 / 括号 / 头文件严格质检；
3. 与我们 1,027 条自然语言 FM-15 + 8大外设 + GitHub开源驱动 + 多轮修Bug 样本 1:1 黄金配比混合；
4. 统一全部样本的 System Prompt 与 ```c 代码块格式，杜绝格式割裂；
5. 构造 400 对均衡 DPO 偏好对（200 对硬件防坑 + 200 对 35K 包精准逻辑纠错）。
"""
import os
import re
import sys
import json
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "agent"))
from stc15_checker import check_stc15_code

random.seed(20261128)

UNIFIED_SYS = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

PACK_SFT = os.path.join(ROOT, "dataset", "fm15_user_pack", "Qwen_0p5B_SFT_train.jsonl")
PACK_DPO = os.path.join(ROOT, "dataset", "fm15_user_pack", "STC15_DPO_train.jsonl")
V7_SFT = os.path.join(ROOT, "dataset", "stc15w4k32s4_sft_merged.jsonl")
V7_DPO = os.path.join(ROOT, "dataset", "v7_dpo_pairs.jsonl")

OUT_SFT = os.path.join(ROOT, "dataset", "v9_05b_golden_sft.jsonl")
OUT_DPO = os.path.join(ROOT, "dataset", "v9_05b_golden_dpo.jsonl")

BAD_C99 = re.compile(r"for\s*\(\s*(?:int|unsigned|signed|char|long|short)\s+")


def wrap_c(text):
    t = text.strip()
    if t.startswith("```"):
        return t
    return f"```c\n{t}\n```"


def extract_c(text):
    m = re.search(r"```(?:c|C|cpp)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def is_clean_c89_module(code):
    if len(code) < 80 or len(code) > 4500:
        return False
    if not re.search(r"#include\s*<STC15\.H>", code, re.I):
        return False
    if BAD_C99.search(code):
        return False
    if code.count("{") != code.count("}") or code.count("{") == 0:
        return False
    if re.search(r"\b(TRIS[0-9]|T0->|trace_on)\b", code):
        return False
    return True


def classify(user_text):
    if "数码管" in user_text or "COM" in user_text:
        return "seg"
    if "串口" in user_text or "帧头" in user_text or "UART" in user_text:
        return "uart"
    if "外部中断" in user_text or "INT0" in user_text or "INT1" in user_text:
        return "exti"
    if "RGB" in user_text or "红" in user_text or "绿" in user_text or "蓝" in user_text:
        return "rgb"
    if "Timer" in user_text or "定时" in user_text:
        return "timer"
    if any(k in user_text for k in ("S2", "S3", "S4", "S5", "按键")):
        return "key"
    if "采样" in user_text or "ADC" in user_text:
        return "adc"
    return "other"


def main():
    # 1. 从 35K 大包中按 8 大类严格分层抽样（共 1,500 条高质量样本）
    quotas = {
        "seg": 220,
        "uart": 220,
        "timer": 220,
        "rgb": 180,
        "key": 180,
        "exti": 180,
        "adc": 160,
        "other": 140,
    }
    buckets = {k: [] for k in quotas}
    with open(PACK_SFT, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj["messages"]
            # 优先单轮与 2 轮，验证最后一轮代码干净无 C99 错误
            final_c = extract_c(msgs[-1]["content"])
            if not is_clean_c89_module(final_c):
                continue
            cat = classify(msgs[1]["content"])
            buckets[cat].append(msgs)

    pack_selected = []
    for cat, q in quotas.items():
        pool = buckets[cat]
        random.shuffle(pool)
        picked = pool[:q]
        for msgs in picked:
            new_msgs = [{"role": "system", "content": UNIFIED_SYS}]
            for m in msgs[1:]:
                if m["role"] == "assistant":
                    new_msgs.append({"role": "assistant", "content": wrap_c(m["content"])})
                else:
                    new_msgs.append({"role": m["role"], "content": m["content"]})
            pack_selected.append({"messages": new_msgs})
        print(f"  [35K Stratified] {cat:<6}: picked {len(picked)} / {len(pool)} clean candidates")

    # 2. 载入我们 1,027 条自然语言 FM-15 + 8大外设 + GitHub驱动 + 多轮修Bug 样本，统一 System Prompt
    v7_all = []
    v7_single_core = []
    with open(V7_SFT, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = obj["messages"]
            new_msgs = [{"role": "system", "content": UNIFIED_SYS}]
            for m in msgs[1:]:
                if m["role"] == "assistant":
                    new_msgs.append({"role": "assistant", "content": wrap_c(m["content"])})
                else:
                    new_msgs.append({"role": m["role"], "content": m["content"]})
            item = {"messages": new_msgs}
            v7_all.append(item)
            # 对自然语言核心单轮样本额外加权 ~450 条，确保自然语言提问占比 >= 50%
            if len(new_msgs) == 3 and len(new_msgs[2]["content"]) < 3500:
                v7_single_core.append(item)

    random.shuffle(v7_single_core)
    v7_boost = v7_single_core[:450]
    print(f"  [V7 Natural + MultiTurn + GitHub] base={len(v7_all)}, core_upsample={len(v7_boost)}")

    merged_sft = pack_selected + v7_all + v7_boost
    random.shuffle(merged_sft)

    with open(OUT_SFT, "w", encoding="utf-8") as f:
        for s in merged_sft:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\n[DONE SFT] Saved {len(merged_sft)} golden balanced samples -> {OUT_SFT}")

    # 3. 构造 400 对均衡 DPO 偏好对（200 对 V7 硬件防坑 + 200 对 35K 精准逻辑纠错）
    dpo_out = []
    with open(V7_DPO, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            p = json.loads(line)
            dpo_out.append({
                "system": UNIFIED_SYS,
                "prompt": p["prompt"],
                "chosen": wrap_c(p["chosen"]),
                "rejected": wrap_c(p["rejected"]),
            })

    pack_dpo_pool = []
    with open(PACK_DPO, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            msgs = obj["messages"]
            if len(msgs) != 3:
                continue
            ch = extract_c(msgs[2]["content"])
            rj = extract_c(obj["rejected_response"])
            if is_clean_c89_module(ch) and ch != rj and len(rj) >= 80:
                pack_dpo_pool.append({
                    "system": UNIFIED_SYS,
                    "prompt": msgs[1]["content"],
                    "chosen": wrap_c(ch),
                    "rejected": wrap_c(rj),
                })
    random.shuffle(pack_dpo_pool)
    dpo_out.extend(pack_dpo_pool[:200])
    random.shuffle(dpo_out)

    with open(OUT_DPO, "w", encoding="utf-8") as f:
        for p in dpo_out:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[DONE DPO] Saved {len(dpo_out)} golden balanced DPO pairs (200 HW + {min(200, len(pack_dpo_pool))} Logic) -> {OUT_DPO}")


if __name__ == "__main__":
    main()
