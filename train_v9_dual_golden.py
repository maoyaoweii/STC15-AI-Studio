# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) v9 黄金 1:1 混合双模型训练 + 双评测 + 自动导出 GGUF
- 数据集：v9_05b_golden_sft.jsonl (2,977 条: 50% 35K包八大外设分层精选 + 50% 自然语言/多轮修Bug/GitHub真实驱动)
          v9_05b_golden_dpo.jsonl (400 对: 200 硬件防坑 + 200 精准逻辑纠错)
- Stage 1: 0.5B-v9-golden (Fresh Full SFT 2ep lr=2.5e-5, Final-Assistant-Only Loss -> Gentle DPO lr=1.5e-6)
- Stage 2: 1.5B-v9-golden (Fresh LoRA r=64 2ep lr=1e-4, Final-Assistant-Only Loss -> Merge -> Gentle LoRA DPO lr=6e-6 -> Merge)
- Stage 3: 双评测（12 题自然语言实战考 + 20 题 35K Challenge 挑战集）
- Stage 4: 自动导出双 Q8_0 GGUF（stc15w4k32s4-qwen05b-v9-golden-q8_0.gguf & stc15w4k32s4-qwen15b-v9-golden-q8_0.gguf）
预计在 A10 上全程约 38~45 分钟！
"""
import os
import re
import gc
import json
import time
import random
import zipfile
import subprocess
import torch
import torch.nn.functional as F
from datasets import Dataset
from modelscope import snapshot_download
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model
from stc15_checker import check_stc15_code

ZIP_PATH = "./v9_dual_golden_pack.zip"
SFT_PATH = "./v9_05b_golden_sft.jsonl"
DPO_PATH = "./v9_05b_golden_dpo.jsonl"
CHALLENGE_PATH = "./fm15_v8_data/STC15_challenge.jsonl"

UNIFIED_SYS = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)


def ensure_unzipped():
    if os.path.exists(ZIP_PATH) and not os.path.exists(SFT_PATH):
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(".")
        print("[DATA] Unzipped", ZIP_PATH)


def load_final_assistant_ds(tokenizer, max_len=2048):
    rows = [json.loads(l) for l in open(SFT_PATH, "r", encoding="utf-8") if l.strip()]
    print(f"[DATA] Loaded {len(rows)} golden balanced SFT samples")
    asst_prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    plen = len(asst_prefix_ids)

    def tok_fn(ex):
        text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        enc = tokenizer(text, truncation=True, max_length=max_len, padding=False)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        labels = [-100] * len(ids)

        last_start = -1
        for i in range(len(ids) - plen + 1):
            if ids[i : i + plen] == asst_prefix_ids:
                last_start = i + plen
        if last_start != -1:
            for j in range(last_start, len(ids)):
                labels[j] = ids[j]
                if ids[j] == im_end_id:
                    break
        else:
            labels = list(ids)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    return Dataset.from_list(rows).map(tok_fn, remove_columns=["messages"], num_proc=4)


def seq_logprob(model, input_ids, prompt_len):
    logits = model(input_ids=input_ids).logits[:, :-1, :]
    targets = input_ids[:, 1:]
    lp = F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(lp)
    mask[:, max(prompt_len - 1, 0):] = 1.0
    return (lp * mask).sum(dim=-1)


def run_dpo(sft_dir, dpo_dir, use_lora=False, lr=1.5e-6, beta=0.1):
    print(f"\n[DPO] {sft_dir} -> {dpo_dir} (use_lora={use_lora}, lr={lr})")
    t0 = time.time()
    pairs = [json.loads(l) for l in open(DPO_PATH, "r", encoding="utf-8") if l.strip()]
    tokenizer = AutoTokenizer.from_pretrained(sft_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(sft_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    model.eval()

    cached = []
    with torch.no_grad():
        for p in pairs:
            pref = tokenizer.apply_chat_template(
                [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["prompt"]}],
                tokenize=False, add_generation_prompt=True,
            )
            p_ids = tokenizer(pref, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(pref + p["chosen"] + "<|im_end|>\n", truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(pref + p["rejected"] + "<|im_end|>\n", truncation=True, max_length=1536, add_special_tokens=False)["input_ids"]
            plen = len(p_ids)
            if len(c_ids) <= plen + 5 or len(r_ids) <= plen + 5:
                continue
            ref_c = seq_logprob(model, torch.tensor([c_ids], device=model.device), plen).item()
            ref_r = seq_logprob(model, torch.tensor([r_ids], device=model.device), plen).item()
            cached.append((c_ids, r_ids, plen, ref_c, ref_r))

    if use_lora:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    grad_accum = 8
    tot_loss, wins = 0.0, 0
    opt.zero_grad()
    for i, (c_ids, r_ids, plen, ref_c, ref_r) in enumerate(cached):
        pol_c = seq_logprob(model, torch.tensor([c_ids], device=model.device), plen)
        pol_r = seq_logprob(model, torch.tensor([r_ids], device=model.device), plen)
        margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(margin).mean() / grad_accum
        loss.backward()
        tot_loss += loss.item() * grad_accum
        if margin.item() > 0:
            wins += 1
        if (i + 1) % grad_accum == 0 or (i + 1) == len(cached):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    print(f"[DPO DONE] avg_loss={tot_loss/max(len(cached),1):.4f}, acc={wins/max(len(cached),1)*100:.1f}%, time={time.time()-t0:.1f}s")
    if use_lora:
        model = model.merge_and_unload()
    model.save_pretrained(dpo_dir)
    tokenizer.save_pretrained(dpo_dir)
    del model, tokenizer, opt, cached
    gc.collect()
    torch.cuda.empty_cache()


def train_05b_v9():
    sft_dir, dpo_dir = "./stc15_05b_v9_sft", "./stc15_05b_v9_dpo"
    print("\n" + "=" * 64)
    print(f"[STAGE 1] 0.5B-v9 Golden Balanced Full SFT (2,977 samples, 2ep) -> {sft_dir}")
    print("=" * 64)
    t0 = time.time()
    base_dir = snapshot_download("Qwen/Qwen2.5-Coder-0.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_final_assistant_ds(tokenizer, max_len=2048)

    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100)
    args = TrainingArguments(
        output_dir=sft_dir, num_train_epochs=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=8, learning_rate=2.5e-5, weight_decay=0.01,
        lr_scheduler_type="cosine", warmup_steps=30, bf16=True, gradient_checkpointing=True,
        logging_steps=50, save_strategy="no", report_to="none", dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    res = trainer.train()
    model.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)
    print(f"[STAGE 1 SFT DONE] 0.5B-v9 loss={res.training_loss:.4f}, time={time.time()-t0:.1f}s")
    del trainer, model, ds, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    run_dpo(sft_dir, dpo_dir, use_lora=False, lr=1.5e-6, beta=0.1)
    return dpo_dir


def train_15b_v9():
    sft_dir, dpo_dir = "./stc15_15b_v9_sft", "./stc15_15b_v9_dpo"
    print("\n" + "=" * 64)
    print(f"[STAGE 2] 1.5B-v9 Golden Balanced LoRA r=64 (2,977 samples, 2ep) -> {sft_dir}")
    print("=" * 64)
    t0 = time.time()
    base_dir = snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ds = load_final_assistant_ds(tokenizer, max_len=2048)

    model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100)
    args = TrainingArguments(
        output_dir="./tmp_15b_v9_lora", num_train_epochs=2, per_device_train_batch_size=1,
        gradient_accumulation_steps=16, learning_rate=1e-4, weight_decay=0.01,
        lr_scheduler_type="cosine", warmup_steps=30, bf16=True, gradient_checkpointing=True,
        logging_steps=50, save_strategy="no", report_to="none", dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    res = trainer.train()
    merged = model.merge_and_unload()
    merged.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)
    print(f"[STAGE 2 SFT DONE] 1.5B-v9 loss={res.training_loss:.4f}, time={time.time()-t0:.1f}s")
    del trainer, model, merged, ds, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    run_dpo(sft_dir, dpo_dir, use_lora=True, lr=6e-6, beta=0.1)
    return dpo_dir


def has_auxr_clear(c):
    return bool(re.search(r"AUXR\s*(?:&=\s*(?:0x[fF][eE]|~0x01|~1)|=\s*(?:0x00|0)\s*;)", c))


TASKS = [
    {
        "id": "T01", "name": "8位LED流水灯(左移+右移)",
        "prompt": "基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，编写 P0 口 8 个 LED(D0~D7 低电平亮)的往返流水灯/跑马灯程序，不需要数码管，每次移动延时约 200ms。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0高阻口初始化", lambda c: "P0M0" in c and "P0M1" in c),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
            ("C89规范+位操作", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c) and ("P0" in c) and ("<<" in c or ">>" in c or "_crol_" in c)),
        ],
    },
    {
        "id": "T02", "name": "跑马灯双灯对撞效果",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4) 上用 P0 口 8 个 LED 实现双灯从两端向中间聚拢再向两端散开的跑马灯效果（不要引入无关的数码管代码）。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0高阻口初始化", lambda c: "P0M0" in c and "P0M1" in c),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
            ("查表或对称移位", lambda c: ("code" in c or "<<" in c or "0x7E" in c.upper()) and c.count("{") == c.count("}") and c.count("{") > 0),
        ],
    },
    {
        "id": "T03", "name": "RGB三色灯七彩按键切换",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4) 上，用按键 S4(P3^2) 每次按下（带消抖）切换共阳 RGB 三色灯(绿P3^5、红P3^6、蓝P3^7)的 7 种颜色循环，不用数码管。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P3高阻口初始化", lambda c: "P3M0" in c and "P3M1" in c),
            ("RGB与S4引脚正确", lambda c: ("P3^5" in c or "0x20" in c) and ("P3^6" in c or "0x40" in c) and ("P3^7" in c or "0x80" in c)),
            ("无数码管串台+C89", lambda c: "P4M0" not in c and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T04", "name": "4按键独立控制(S2/S3/S4/S5)",
        "prompt": "FM-15 V2.0 开发板上 S2(P3^0) 全亮LED、S3(P3^1) 全灭LED、S4(P3^2) 奇数灯亮、S5(P3^3) 偶数灯亮，均需消抖。请写出完整 C51 代码（无需数码管）。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0与P3初始化", lambda c: "P0M0" in c and "P3M0" in c),
            ("4个按键读取", lambda c: all(p in c for p in ["P3^0", "P3^1", "P3^2", "P3^3"]) or ("P3" in c and "0x0F" in c.upper())),
            ("无数码管串台", lambda c: "P4M0" not in c and "COM1" not in c),
        ],
    },
    {
        "id": "T05", "name": "按键长按/短按区分控制LED",
        "prompt": "使用 FM-15 V2.0 的按键 S4(P3^2) 控制 LED0(P0^0) 和 LED1(P0^1)：短按切换 LED0，长按超过 1 秒切换 LED1。请写完整 C51 程序。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P0与P3初始化", lambda c: "P0M0" in c and "P3M0" in c),
            ("引脚正确", lambda c: ("P3^2" in c or "0x04" in c) and ("P0^0" in c or "P0" in c)),
            ("长短按计时逻辑+C89", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c) and c.count("{") == c.count("}")),
        ],
    },
    {
        "id": "T06", "name": "双外部中断INT0/INT1控制RGB",
        "prompt": "使用 STC15W4K32S4 外部中断 0 (S4, P3^2, 下降沿触发) 翻转红灯(P3^6)，外部中断 1 (S5, P3^3, 下降沿触发) 翻转蓝灯(P3^7)。请写出完整程序。",
        "checks": [
            ("STC15头文件+P3初始化", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I)) and "P3M0" in c),
            ("INT0配置与中断号0", lambda c: "EX0" in c and "IT0" in c and "interrupt 0" in c),
            ("INT1配置与中断号2", lambda c: "EX1" in c and "IT1" in c and "interrupt 2" in c),
            ("EA总中断+引脚正确", lambda c: "EA" in c and ("P3^6" in c or "0x40" in c) and ("P3^7" in c or "0x80" in c)),
        ],
    },
    {
        "id": "T07", "name": "T0定时器1秒闪烁+8位LED",
        "prompt": "基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，用定时器 T0（12T 模式，50ms 中断一次）实现 P0 口 8 个 LED 每隔 1 秒整体翻转一次。",
        "checks": [
            ("STC15头文件+P0初始化", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I)) and "P0M0" in c),
            ("T0中断号1+ET0+EA", lambda c: "interrupt 1" in c and "ET0" in c and "EA" in c),
            ("TH0/TL0与TR0", lambda c: "TH0" in c and "TL0" in c and "TR0" in c),
            ("无数码管串台+C89", lambda c: "P4M0" not in c and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T08", "name": "4位共阳数码管动态扫描显示1234",
        "prompt": "编写 FM-15 V2.0 (STC15W4K32S4) 4位共阳数码管动态扫描程序，稳定显示数字 1234。段选 P2，位选 COM1=P4^1, COM2=P4^2, COM3=P4^4, COM4=P4^5。",
        "checks": [
            ("STC15头文件", lambda c: bool(re.search(r"#include\s*<STC15\.H>", c, re.I))),
            ("P4推挽P4M0", lambda c: ("P4M0" in c) and ("P2M0" in c)),
            ("4个位选引脚全对", lambda c: all(p in c for p in ["P4^1", "P4^2", "P4^4", "P4^5"]) or ("0x36" in c.upper() or "0xC9" in c.upper())),
            ("共阳段码表+C89", lambda c: ("0xC0" in c.upper() or "0xF9" in c.upper()) and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T09", "name": "T1门控外部计数(0xC0)+数码管",
        "prompt": "使用 STC15W4K32S4 定时器 T1 工作在外部脉冲计数+门控模式（TMOD 高四位 0xC0，即 GATE1=1, C/T1=1, M1=0, M0=0），统计外部脉冲数并在 4 位共阳数码管上显示。",
        "checks": [
            ("TMOD包含0xC0或0xD0", lambda c: "0xC0" in c.upper() or "0xD0" in c.upper()),
            ("P4推挽+位选正确", lambda c: "P4M0" in c and ("P4^1" in c or "0x36" in c.upper())),
            ("读取TH1/TL1计数", lambda c: "TH1" in c and "TL1" in c and "TR1" in c),
            ("括号闭合+C89", lambda c: c.count("{") == c.count("}") and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T10", "name": "串口1(T1)9600波特率收发回显+AUXR",
        "prompt": "编写 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 串口 1 程序：使用定时器 T1 作波特率发生器，9600bps，8N1，中断接收 PC 发来的字节并原样回显，同时用 LED0(P0^0) 翻转指示收到数据。",
        "checks": [
            ("AUXR清S1ST2", has_auxr_clear),
            ("SCON=0x50与TH1", lambda c: "SCON" in c and ("0xFD" in c.upper() or "0xFA" in c.upper() or "256" in c or "TH1" in c)),
            ("串口中断号4+RI/SBUF", lambda c: "interrupt 4" in c and "RI" in c and "SBUF" in c),
            ("P0初始化+无串台", lambda c: "P0M0" in c and "P4M0" not in c),
        ],
    },
    {
        "id": "T11", "name": "综合:4位数码管分秒时钟+串口校准",
        "prompt": "在 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 上实现简洁的 MM.SS 数码管计时器（T0 定时，4位共阳数码管显示），同时开启串口 1（T1, 9600bps, 必须清 AUXR.0），收到字符 'R' 时清零重新计时。",
        "checks": [
            ("P4推挽+位选完整", lambda c: "P4M0" in c and ("P4^1" in c or "0x36" in c.upper())),
            ("T0中断1与串口中断4", lambda c: "interrupt 1" in c and "interrupt 4" in c),
            ("AUXR清S1ST2", has_auxr_clear),
            ("完整未截断+C89", lambda c: c.count("{") == c.count("}") and c.count("{") >= 3 and not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
    {
        "id": "T12", "name": "三合一Bug修复(头文件+高阻口+AUXR+C89)",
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
            ("修复AUXR清S1ST2", has_auxr_clear),
            ("修复C99循环声明", lambda c: not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)),
        ],
    },
]


def extract_code(text):
    m = re.search(r"```(?:c|C|cpp)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def generate_once(model, tokenizer, messages, max_new_tokens=1536):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def eval_model(model_dir, tag):
    print("\n" + "=" * 64)
    print(f"[EVAL] {tag} ({model_dir}) — 12 Natural Tasks + 20 Challenge Tasks")
    print("=" * 64)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    r1_total, af_total = 0, 0
    for task in TASKS:
        messages = [
            {"role": "system", "content": UNIFIED_SYS},
            {"role": "user", "content": task["prompt"]},
        ]
        resp1 = generate_once(model, tokenizer, messages)
        code1 = extract_code(resp1)
        s1 = sum(1 for _, fn in task["checks"] if fn(code1))
        r1_total += s1

        best_code, best_bugs = code1, len(check_stc15_code(code1))
        cur_code, cur_resp, rounds_used = code1, resp1, 1
        for rnd in range(2, 4):
            bugs = check_stc15_code(cur_code)
            if not bugs:
                break
            bug_text = "\n".join(f"{i+1}. {b}" for i, b in enumerate(bugs))
            messages.append({"role": "assistant", "content": cur_resp})
            messages.append({
                "role": "user",
                "content": f"静态检测器在你的代码中发现了以下 {len(bugs)} 个问题：\n{bug_text}\n\n请逐条修复上述所有问题，严格遵守 Keil C51 (C89) 语法，直接输出修复后的完整 C 代码。",
            })
            cur_resp = generate_once(model, tokenizer, messages)
            cur_code = extract_code(cur_resp)
            c_bugs = len(check_stc15_code(cur_code))
            if c_bugs > best_bugs or len(cur_code) < len(best_code) * 0.4:
                break
            best_bugs, best_code, rounds_used = c_bugs, cur_code, rnd

        fail_af = [n for n, fn in task["checks"] if not fn(best_code)]
        s_af = 4 - len(fail_af)
        af_total += s_af
        print(f"  {task['id']} {task['name']:<22} | R1: {s1}/4 | AF({rounds_used}r): {s_af}/4 | RemBugs: {len(check_stc15_code(best_code))} | Fail: {fail_af}")

    # 20 题 35K Challenge 挑战集抽考
    ch_pass, ch_n = 0, 20
    if os.path.exists(CHALLENGE_PATH):
        ch_rows = [json.loads(l) for l in open(CHALLENGE_PATH, "r", encoding="utf-8") if l.strip()]
        for row in random.Random(2026).sample(ch_rows, min(ch_n, len(ch_rows))):
            msgs = [{"role": "system", "content": UNIFIED_SYS}] + row["messages"][1:-1]
            c = extract_code(generate_once(model, tokenizer, msgs, max_new_tokens=1536))
            ok = (not re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c)) and (c.count("{") == c.count("}") and c.count("{") > 0) and bool(re.search(r"#include\s*<STC15\.H>", c, re.I))
            if ok:
                ch_pass += 1

    print(f"\n>>> [{tag} SUMMARY] 12-Task R1: {r1_total}/48 ({r1_total/48*100:.1f}%) | AutoFix: {af_total}/48 ({af_total/48*100:.1f}%) | Challenge: {ch_pass}/{ch_n} ({ch_pass/ch_n*100:.0f}%)")
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {"tag": tag, "r1": r1_total, "af": af_total, "ch_pass": ch_pass}


def export_gguf(model_dir, out_gguf):
    subprocess.run(["pip", "install", "-q", "gguf"], check=False)
    p = subprocess.run(["python", "convert_hf_to_gguf.py", model_dir, "--outtype", "q8_0", "--outfile", out_gguf], capture_output=True, text=True)
    if p.returncode == 0 and os.path.exists(out_gguf):
        print(f"[GGUF DONE] {out_gguf} ({os.path.getsize(out_gguf)/(1024*1024):.1f} MB)")
    else:
        print(f"[GGUF ERROR] {p.stderr[-400:]}")


if __name__ == "__main__":
    ensure_unzipped()
    d05 = train_05b_v9()
    d15 = train_15b_v9()
    r05 = eval_model(d05, "0.5B-v9-Golden")
    r15 = eval_model(d15, "1.5B-v9-Golden")
    with open("./eval_v9_golden_report.json", "w", encoding="utf-8") as f:
        json.dump({"0.5B-v9-Golden": r05, "1.5B-v9-Golden": r15}, f, ensure_ascii=False, indent=2)
    export_gguf(d05, "./stc15w4k32s4-qwen05b-v9-golden-q8_0.gguf")
    export_gguf(d15, "./stc15w4k32s4-qwen15b-v9-golden-q8_0.gguf")
    print("\n[ALL DONE] v9 Golden Dual SFT + DPO + Dual Eval + GGUF Export complete!")
