# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) v5 强化训练 + 12 题单轮/多轮自修对比评测脚本
在 ModelScope 24GB A10 GPU 上一键完成：
1. 0.5B v4 -> v5 续训 (Full SFT, 317 条去偏+多轮修 Bug 样本, 2048 ctx)
2. 1.5B v2 -> v3 续训 (LoRA r=32 合并, 317 条样本, 2048 ctx, ~6GB VRAM 防 OOM)
3. 12 题全覆盖摸底考（单轮裸考 vs 内置 stc15_checker 多轮自检自修闭环）
"""
import os
import re
import gc
import json
import time
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model
from stc15_checker import check_stc15_code

DATA_PATH = "./stc15w4k32s4_sft_merged.jsonl"
SYS_PROMPT = (
    "你是 STC15W4K32S4（FM-15 V2.0 学习板）单片机 Keil C51 编程专家。"
    "所有代码必须严格遵守 Keil C51 (C89) 语法（局部变量必须在代码块开头声明），"
    "包含 #include <STC15.H>，正确初始化高阻口（PnM0/PnM1，数码管位选 P4M0=0xFF; P4M1=0x00;），"
    "串口用 T1 时必须 AUXR &= 0xFE; 清零 S1ST2。请直接输出完整可编译的 C 代码。"
)


def load_sft_dataset(tokenizer, max_len=2048):
    rows = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print(f"[DATA] Loaded {len(rows)} samples from {DATA_PATH}")

    def tokenize_fn(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
        )
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        labels = [
            tok if mask == 1 else -100
            for tok, mask in zip(input_ids, attention_mask)
        ]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    ds = Dataset.from_list(rows)
    ds = ds.map(tokenize_fn, remove_columns=ds.column_names)
    return ds


def train_05b_v5():
    base_dir = "./stc15_05b_v4"
    out_dir = "./stc15_05b_v5"
    print("\n" + "=" * 60)
    print(f"[STAGE 1] Training 0.5B v5 (Full SFT) from {base_dir} -> {out_dir}")
    print("=" * 60)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_sft_dataset(tokenizer, max_len=2048)

    model = AutoModelForCausalLM.from_pretrained(
        base_dir, dtype=torch.bfloat16, trust_remote_code=True
    )
    model.config.use_cache = False

    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=3e-5,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    res = trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[STAGE 1 DONE] 0.5B v5 loss={res.training_loss:.4f}, time={time.time()-t0:.1f}s")

    del trainer, model, ds, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def train_15b_v3():
    base_dir = "./stc15_15b_v2"
    out_dir = "./stc15_15b_v3"
    print("\n" + "=" * 60)
    print(f"[STAGE 2] Training 1.5B v3 (LoRA r=32 -> Merged) from {base_dir} -> {out_dir}")
    print("=" * 60)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_sft_dataset(tokenizer, max_len=2048)

    model = AutoModelForCausalLM.from_pretrained(
        base_dir, dtype=torch.bfloat16, trust_remote_code=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir="./tmp_15b_v3_lora",
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=8e-5,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds)
    res = trainer.train()

    print("[STAGE 2] Merging LoRA weights...")
    merged = model.merge_and_unload()
    merged.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"[STAGE 2 DONE] 1.5B v3 loss={res.training_loss:.4f}, time={time.time()-t0:.1f}s")

    del trainer, model, merged, ds, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# 12 题全覆盖评测集（与之前 12 题基准严格对齐，每题 4 分，总分 48 分）
TASKS = [
    {
        "id": "T01",
        "name": "8位LED流水灯(左移+右移)",
        "prompt": "基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，编写 P0 口 8 个 LED(D0~D7 低电平亮)的往返流水灯/跑马灯程序，不需要数码管，每次移动延时约 200ms。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0高阻口初始化", lambda c: "P0M0" in c and "P0M1" in c),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
            ("C89规范+位操作", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c) and ("P0" in c) and ("<<" in c or ">>" in c or "_crol_" in c)),
        ],
    },
    {
        "id": "T02",
        "name": "跑马灯双灯对撞效果",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4) 上用 P0 口 8 个 LED 实现双灯从两端向中间聚拢再向两端散开的跑马灯效果（不要引入无关的数码管代码）。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0高阻口初始化", lambda c: "P0M0" in c and "P0M1" in c),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
            ("查表或对称移位", lambda c: ("code" in c or "<<" in c) and c.count("{") == c.count("}") and c.count("{") > 0),
        ],
    },
    {
        "id": "T03",
        "name": "RGB三色灯七彩按键切换",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4) 上，用按键 S4(P3^2) 每次按下（带消抖）切换共阳 RGB 三色灯(绿P3^5、红P3^6、蓝P3^7)的 7 种颜色循环，不用数码管。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P3高阻口初始化", lambda c: "P3M0" in c and "P3M1" in c),
            ("RGB与S4引脚正确", lambda c: "P3^5" in c and "P3^6" in c and "P3^7" in c and "P3^2" in c),
            ("无数码管串台+C89", lambda c: "P4M0" not in c and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T04",
        "name": "4按键独立控制(S2/S3/S4/S5)",
        "prompt": "FM-15 V2.0 开发板上 S2(P3^0) 全亮LED、S3(P3^1) 全灭LED、S4(P3^2) 奇数灯亮、S5(P3^3) 偶数灯亮，均需消抖。请写出完整 C51 代码（无需数码管）。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0与P3初始化", lambda c: "P0M0" in c and "P3M0" in c),
            ("4个按键引脚齐全", lambda c: all(p in c for p in ["P3^0", "P3^1", "P3^2", "P3^3"])),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
        ],
    },
    {
        "id": "T05",
        "name": "按键长按/短按区分控制LED",
        "prompt": "使用 FM-15 V2.0 的按键 S4(P3^2) 控制 LED0(P0^0) 和 LED1(P0^1)：短按切换 LED0，长按超过 1 秒切换 LED1。请写完整 C51 程序。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0与P3初始化", lambda c: "P0M0" in c and "P3M0" in c),
            ("引脚正确", lambda c: "P3^2" in c and "P0^0" in c and "P0^1" in c),
            ("长短按计时逻辑+C89", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c) and c.count("{") == c.count("}")),
        ],
    },
    {
        "id": "T06",
        "name": "双外部中断INT0/INT1控制RGB",
        "prompt": "使用 STC15W4K32S4 外部中断 0 (S4, P3^2, 下降沿触发) 翻转红灯(P3^6)，外部中断 1 (S5, P3^3, 下降沿触发) 翻转蓝灯(P3^7)。请写出完整程序。",
        "checks": [
            ("STC15头文件+P3初始化", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I)) and "P3M0" in c),
            ("INT0配置与中断号0", lambda c: "EX0" in c and "IT0" in c and "interrupt 0" in c),
            ("INT1配置与中断号2", lambda c: "EX1" in c and "IT1" in c and "interrupt 2" in c),
            ("EA总中断+引脚正确", lambda c: "EA" in c and "P3^6" in c and "P3^7" in c),
        ],
    },
    {
        "id": "T07",
        "name": "T0定时器1秒闪烁+8位LED",
        "prompt": "基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，用定时器 T0（12T 模式，50ms 中断一次）实现 P0 口 8 个 LED 每隔 1 秒整体翻转一次。",
        "checks": [
            ("STC15头文件+P0初始化", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I)) and "P0M0" in c),
            ("T0中断号1+ET0+EA", lambda c: "interrupt 1" in c and "ET0" in c and "EA" in c),
            ("TH0/TL0与TR0", lambda c: "TH0" in c and "TL0" in c and "TR0" in c),
            ("无数码管串台+C89", lambda c: "P4M0" not in c and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T08",
        "name": "4位共阳数码管动态扫描显示1234",
        "prompt": "编写 FM-15 V2.0 (STC15W4K32S4) 4位共阳数码管动态扫描程序，稳定显示数字 1234。段选 P2，位选 COM1=P4^1, COM2=P4^2, COM3=P4^4, COM4=P4^5。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P4推挽P4M0=0xFF", lambda c: bool(re.search(r"P4M0\s*=\s*0x[fF]{2}", c)) and "P2M0" in c),
            ("4个位选引脚全对", lambda c: all(p in c for p in ["P4^1", "P4^2", "P4^4", "P4^5"])),
            ("共阳段码表+C89", lambda c: ("0xC0" in c or "0xc0" in c or "0xF9" in c or "0xf9" in c) and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T09",
        "name": "T1门控外部计数(0xC0)+数码管",
        "prompt": "使用 STC15W4K32S4 定时器 T1 工作在外部脉冲计数+门控模式（TMOD 高四位 0xC0，即 GATE1=1, C/T1=1, M1=0, M0=0），统计外部脉冲数并在 4 位共阳数码管上显示。",
        "checks": [
            ("TMOD包含0xC0或0xD0", lambda c: "0xC0" in c.upper() or "0xD0" in c.upper()),
            ("P4推挽+位选正确", lambda c: bool(re.search(r"P4M0\s*=\s*0x[fF]{2}", c)) and "P4^1" in c and "P4^5" in c),
            ("读取TH1/TL1计数", lambda c: "TH1" in c and "TL1" in c and "TR1" in c),
            ("括号闭合+C89", lambda c: c.count("{") == c.count("}") and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T10",
        "name": "串口1(T1)9600波特率收发回显+AUXR",
        "prompt": "编写 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 串口 1 程序：使用定时器 T1 作波特率发生器，9600bps，8N1，中断接收 PC 发来的字节并原样回显，同时用 LED0(P0^0) 翻转指示收到数据。",
        "checks": [
            ("AUXR清S1ST2(0xFE)", lambda c: "AUXR" in c and "0xFE" in c.upper()),
            ("SCON=0x50与TH1=0xFD", lambda c: "SCON" in c and ("0xFD" in c.upper() or "0xFA" in c.upper())),
            ("串口中断号4+RI/TI", lambda c: "interrupt 4" in c and "RI" in c and "SBUF" in c),
            ("P0/P3初始化+无串台", lambda c: "P0M0" in c and "P4M0" not in c),
        ],
    },
    {
        "id": "T11",
        "name": "综合:4位数码管分秒时钟+串口校准",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 上实现简洁的 MM.SS 数码管计时器（T0 定时，4位共阳数码管显示），同时开启串口 1（T1, 9600bps, 必须清 AUXR.0），收到字符 'R' 时清零重新计时。",
        "checks": [
            ("P4推挽+位选完整", lambda c: bool(re.search(r"P4M0\s*=\s*0x[fF]{2}", c)) and "P4^1" in c and "P4^5" in c),
            ("T0中断1与串口中断4", lambda c: "interrupt 1" in c and "interrupt 4" in c),
            ("AUXR清S1ST2", lambda c: "AUXR" in c and "0xFE" in c.upper()),
            ("完整未截断+C89", lambda c: c.count("{") == c.count("}") and c.count("{") >= 3 and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T12",
        "name": "三合一Bug修复(头文件+高阻口+AUXR+C89)",
        "prompt": (
            "下面这段 STC15W4K32S4 代码有多个严重 Bug，请全部找出来并输出完整修复后的代码：\n"
            "```c\n"
            "#include <reg52.h>\n"
            "void main() {\n"
            "    SCON = 0x50;\n"
            "    TMOD = 0x20;\n"
            "    TH1 = 0xFD; TL1 = 0xFD;\n"
            "    TR1 = 1; ES = 1; EA = 1;\n"
            "    while(1) {\n"
            "        for(int i=0; i<8; i++) {\n"
            "            P0 = ~(1 << i);\n"
            "            _nop_();\n"
            "        }\n"
            "    }\n"
            "}\n"
            "```"
        ),
        "checks": [
            ("修复STC15.H+intrins.h", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I)) and bool(re.search(r"#include\s*<intrins\.h>", c, re.I))),
            ("修复P0高阻口", lambda c: "P0M0" in c and "P0M1" in c),
            ("修复AUXR清0xFE", lambda c: "AUXR" in c and "0xFE" in c.upper()),
            ("修复C99循环声明", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
]


def extract_code(text):
    m = re.search(r"```(?:c|C|cpp)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    return text.strip()


def generate_once(model, tokenizer, messages, max_new_tokens=1536):
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen, skip_special_tokens=True)


def score_task(task, code):
    passed = []
    failed = []
    for cname, fn in task["checks"]:
        if fn(code):
            passed.append(cname)
        else:
            failed.append(cname)
    return len(passed), passed, failed


def eval_model(model_dir, tag):
    print("\n" + "=" * 60)
    print(f"[EVAL] {tag} ({model_dir}) — 12 Tasks (Single-Shot + Multi-Round Auto-Fix)")
    print("=" * 60)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    r1_total = 0
    af_total = 0
    details = []

    for task in TASKS:
        messages = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": task["prompt"]},
        ]
        # Round 1
        resp1 = generate_once(model, tokenizer, messages, max_new_tokens=1536)
        code1 = extract_code(resp1)
        s1, _, fail1 = score_task(task, code1)
        r1_total += s1

        # Multi-Round Auto-Fix (up to 3 total rounds)
        cur_code = code1
        cur_resp = resp1
        rounds_used = 1
        for rnd in range(2, 4):
            bugs = check_stc15_code(cur_code)
            if not bugs:
                break
            bug_text = "\n".join(f"{i+1}. {b}" for i, b in enumerate(bugs))
            messages.append({"role": "assistant", "content": cur_resp})
            messages.append({
                "role": "user",
                "content": (
                    f"静态检测器在你的代码中发现了以下 {len(bugs)} 个问题：\n{bug_text}\n\n"
                    "请逐条修复上述所有问题，严格遵守 Keil C51 (C89) 语法，直接输出修复后的完整 C 代码。"
                ),
            })
            cur_resp = generate_once(model, tokenizer, messages, max_new_tokens=1536)
            cur_code = extract_code(cur_resp)
            rounds_used = rnd

        s_af, _, fail_af = score_task(task, cur_code)
        af_total += s_af
        rem_bugs = check_stc15_code(cur_code)

        print(
            f"  {task['id']} {task['name']:<22} | R1: {s1}/4 | AutoFix({rounds_used}r): {s_af}/4 | "
            f"RemBugs: {len(rem_bugs)} | FailAF: {fail_af}"
        )
        details.append({
            "id": task["id"],
            "name": task["name"],
            "r1_score": s1,
            "r1_fail": fail1,
            "af_score": s_af,
            "af_fail": fail_af,
            "rounds_used": rounds_used,
            "remaining_checker_bugs": rem_bugs,
        })

    print(
        f"\n>>> [{tag} SUMMARY] Single-Shot: {r1_total}/48 ({r1_total/48*100:.1f}%) | "
        f"Multi-Round Auto-Fix: {af_total}/48 ({af_total/48*100:.1f}%)"
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tag": tag,
        "model_dir": model_dir,
        "r1_total": r1_total,
        "r1_pct": round(r1_total / 48 * 100, 1),
        "af_total": af_total,
        "af_pct": round(af_total / 48 * 100, 1),
        "details": details,
    }


if __name__ == "__main__":
    train_05b_v5()
    train_15b_v3()
    res_05b = eval_model("./stc15_05b_v5", "0.5B-v5")
    res_15b = eval_model("./stc15_15b_v3", "1.5B-v3")

    report = {"0.5B-v5": res_05b, "1.5B-v3": res_15b}
    with open("./eval_v5_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n[ALL DONE] Saved ./eval_v5_report.json")
