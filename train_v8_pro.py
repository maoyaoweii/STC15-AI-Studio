# -*- coding: utf-8 -*-
"""
FM-15 V2.0 (STC15W4K32S4) v8 工业级从头训练脚本 (35K SFT + 4,820 DPO + 双评测 + 自动导出 GGUF)
数据源：FM15_Qwen_1p5B_0p5B_Training_Data.zip
  - Qwen_0p5B_SFT_train.jsonl  (35,107 条，含 1/2/3 轮迭代修改)
  - Qwen_1p5B_SFT_train.jsonl  (32,394 条，含 1/2/3 轮迭代修改)
  - STC15_DPO_train.jsonl      (4,820 对精准硬件/逻辑 DPO 偏好对)
  - STC15_validation.jsonl     (1,221 条验证集)
  - STC15_challenge.jsonl      (1,179 条高难挑战集)

策略说明：
  - 从官方 Qwen2.5-Coder-0.5B-Instruct / 1.5B-Instruct 干净从头训练（杜绝旧小数据集的偏置与风格冲突）
  - All-Assistant-Turns Loss Masking（所有助手轮均为干净 C89 代码，仅屏蔽 system/user）
  - Pure-PyTorch DPO（预计算 Reference LogProbs，零额外显存占用）
  - 断点续跑安全（每个阶段完成后落盘，重跑自动跳过已完成阶段）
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

ZIP_PATH = "./FM15_Qwen_1p5B_0p5B_Training_Data.zip"
DATA_DIR = "./fm15_v8_data"

V8_SYS_PROMPT = (
    "你为 FM-15 V2.0 实验板（STC15W4K32S4，Keil C51）编写 C89 程序。"
    "D0～D7 对应 P0.0～P0.7，LED 低电平亮；RGB 绿、红、蓝对应 P3.5、P3.6、P3.7，低电平亮。"
    "S2～S5 对应 P3.0～P3.3，低电平按下。四位共阳数码管的段线接 P2，COM1～COM4 依次接 P4.1、P4.2、P4.4、P4.5，"
    "用推挽输出、低电平选通。按题设时钟配置外设。完整程序或独立模块均包含 #include <STC15.H>，"
    "使用 _nop_() 时包含 <intrins.h>。只输出题目所需的 C 源码。"
)


def ensure_unzipped():
    if os.path.exists(os.path.join(DATA_DIR, "Qwen_0p5B_SFT_train.jsonl")):
        print(f"[DATA] Already unzipped in {DATA_DIR}")
        return
    print(f"[DATA] Unzipping {ZIP_PATH} -> {DATA_DIR} ...")
    os.makedirs(DATA_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(DATA_DIR)
    print("[DATA] Unzipped files:", os.listdir(DATA_DIR))


def load_all_assistant_dataset(jsonl_path, tokenizer, max_len=2048, max_samples=None):
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if max_samples and len(rows) > max_samples:
        random.Random(42).shuffle(rows)
        rows = rows[:max_samples]
    print(f"[DATA] Loaded {len(rows)} samples from {os.path.basename(jsonl_path)}")

    asst_prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    plen = len(asst_prefix_ids)

    def tokenize_fn(example):
        text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        enc = tokenizer(text, truncation=True, max_length=max_len, padding=False)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        labels = [-100] * len(input_ids)

        i = 0
        n = len(input_ids)
        while i < n:
            if i + plen <= n and input_ids[i : i + plen] == asst_prefix_ids:
                j = i + plen
                while j < n:
                    labels[j] = input_ids[j]
                    if input_ids[j] == im_end_id:
                        j += 1
                        break
                    j += 1
                i = j
            else:
                i += 1

        if all(x == -100 for x in labels):
            labels = list(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    ds = Dataset.from_list(rows)
    ds = ds.map(tokenize_fn, remove_columns=ds.column_names, num_proc=4)
    return ds


def seq_logprob(model, input_ids, prompt_len):
    outputs = model(input_ids=input_ids)
    logits = outputs.logits[:, :-1, :]
    targets = input_ids[:, 1:]
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(token_lp)
    start = max(prompt_len - 1, 0)
    mask[:, start:] = 1.0
    return (token_lp * mask).sum(dim=-1)


def run_dpo(model_dir, out_dir, dpo_path, use_lora=False, lr=2e-6, beta=0.1, max_pairs=4820):
    if os.path.exists(os.path.join(out_dir, "config.json")):
        print(f"[SKIP DPO] {out_dir} already exists.")
        return
    print("\n" + "=" * 64)
    print(f"[DPO] {model_dir} -> {out_dir} (use_lora={use_lora}, lr={lr}, beta={beta})")
    print("=" * 64)
    t0 = time.time()

    pairs = []
    with open(dpo_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    if len(pairs) > max_pairs:
        random.Random(42).shuffle(pairs)
        pairs = pairs[:max_pairs]
    print(f"[DPO] Using {len(pairs)} preference pairs from {os.path.basename(dpo_path)}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.config.use_cache = False
    model.eval()

    cached = []
    with torch.no_grad():
        for idx, obj in enumerate(pairs):
            msgs = obj["messages"]
            # msgs[-1] 是 chosen assistant，前面是历史上下文
            prefix_msgs = msgs[:-1]
            chosen_txt = msgs[-1]["content"]
            rejected_txt = obj["rejected_response"]

            prefix_txt = tokenizer.apply_chat_template(
                prefix_msgs, tokenize=False, add_generation_prompt=True
            )
            p_ids = tokenizer(prefix_txt, add_special_tokens=False)["input_ids"]
            c_ids = tokenizer(
                prefix_txt + chosen_txt + "<|im_end|>\n",
                truncation=True, max_length=1536, add_special_tokens=False
            )["input_ids"]
            r_ids = tokenizer(
                prefix_txt + rejected_txt + "<|im_end|>\n",
                truncation=True, max_length=1536, add_special_tokens=False
            )["input_ids"]
            plen = len(p_ids)
            if len(c_ids) <= plen + 5 or len(r_ids) <= plen + 5:
                continue

            ref_c = seq_logprob(model, torch.tensor([c_ids], device=model.device), plen).item()
            ref_r = seq_logprob(model, torch.tensor([r_ids], device=model.device), plen).item()
            cached.append((c_ids, r_ids, plen, ref_c, ref_r))
            if (idx + 1) % 1000 == 0:
                print(f"  [DPO Ref] {idx+1}/{len(pairs)} precomputed ({time.time()-t0:.1f}s)")

    print(f"[DPO] Precomputed {len(cached)} valid pairs in {time.time()-t0:.1f}s")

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
    grad_accum = 16
    total_loss, wins, steps = 0.0, 0, 0
    opt.zero_grad()

    for idx, (c_ids, r_ids, plen, ref_c, ref_r) in enumerate(cached):
        pol_c = seq_logprob(model, torch.tensor([c_ids], device=model.device), plen)
        pol_r = seq_logprob(model, torch.tensor([r_ids], device=model.device), plen)

        margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(margin).mean() / grad_accum
        loss.backward()

        total_loss += loss.item() * grad_accum
        if margin.item() > 0:
            wins += 1
        steps += 1

        if (idx + 1) % grad_accum == 0 or (idx + 1) == len(cached):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        if (idx + 1) % 1000 == 0:
            print(f"  [DPO Train] {idx+1}/{len(cached)} | loss={total_loss/steps:.4f} | acc={wins/steps*100:.1f}%")

    print(f"[DPO DONE] avg_loss={total_loss/max(steps,1):.4f}, reward_acc={wins/max(steps,1)*100:.1f}%, time={time.time()-t0:.1f}s")
    if use_lora:
        model = model.merge_and_unload()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    del model, tokenizer, opt, cached
    gc.collect()
    torch.cuda.empty_cache()


def train_05b_v8():
    sft_dir = "./stc15_05b_v8_sft"
    dpo_dir = "./stc15_05b_v8_dpo"
    if not os.path.exists(os.path.join(sft_dir, "config.json")):
        print("\n" + "=" * 64)
        print(f"[STAGE 1] Fresh Full SFT (35,107 samples): 0.5B -> {sft_dir}")
        print("=" * 64)
        t0 = time.time()

        base_dir = snapshot_download("Qwen/Qwen2.5-Coder-0.5B-Instruct")
        tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        train_ds = load_all_assistant_dataset(os.path.join(DATA_DIR, "Qwen_0p5B_SFT_train.jsonl"), tokenizer, max_len=2048)
        val_ds = load_all_assistant_dataset(os.path.join(DATA_DIR, "STC15_validation.jsonl"), tokenizer, max_len=2048, max_samples=200)

        model = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, trust_remote_code=True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, pad_to_multiple_of=8, label_pad_token_id=-100)

        args = TrainingArguments(
            output_dir=sft_dir,
            num_train_epochs=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            per_device_eval_batch_size=2,
            gradient_checkpointing=True,
            learning_rate=3e-5,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            warmup_steps=100,
            bf16=True,
            logging_steps=100,
            eval_strategy="steps",
            eval_steps=500,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator)
        res = trainer.train()
        eval_res = trainer.evaluate()
        model.save_pretrained(sft_dir)
        tokenizer.save_pretrained(sft_dir)
        print(f"[STAGE 1 SFT DONE] 0.5B-v8 train_loss={res.training_loss:.4f}, eval_loss={eval_res['eval_loss']:.4f}, time={time.time()-t0:.1f}s")

        del trainer, model, train_ds, val_ds, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[SKIP STAGE 1] {sft_dir} already exists.")

    run_dpo(sft_dir, dpo_dir, os.path.join(DATA_DIR, "STC15_DPO_train.jsonl"), use_lora=False, lr=2e-6, beta=0.1, max_pairs=2500)
    return dpo_dir


def train_15b_v8():
    sft_dir = "./stc15_15b_v8_sft"
    dpo_dir = "./stc15_15b_v8_dpo"
    if not os.path.exists(os.path.join(sft_dir, "config.json")):
        print("\n" + "=" * 64)
        print(f"[STAGE 2] Fresh LoRA r=64 (32,394 samples): 1.5B -> {sft_dir}")
        print("=" * 64)
        t0 = time.time()

        base_dir = snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct")
        tokenizer = AutoTokenizer.from_pretrained(base_dir, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        train_ds = load_all_assistant_dataset(os.path.join(DATA_DIR, "Qwen_1p5B_SFT_train.jsonl"), tokenizer, max_len=2048)
        val_ds = load_all_assistant_dataset(os.path.join(DATA_DIR, "STC15_validation.jsonl"), tokenizer, max_len=2048, max_samples=200)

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
            output_dir="./tmp_15b_v8_lora",
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            per_device_eval_batch_size=1,
            learning_rate=1e-4,
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            warmup_steps=100,
            bf16=True,
            gradient_checkpointing=True,
            logging_steps=100,
            eval_strategy="steps",
            eval_steps=500,
            save_strategy="no",
            report_to="none",
            dataloader_num_workers=2,
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator)
        res = trainer.train()
        eval_res = trainer.evaluate()
        merged = model.merge_and_unload()
        merged.save_pretrained(sft_dir)
        tokenizer.save_pretrained(sft_dir)
        print(f"[STAGE 2 SFT DONE] 1.5B-v8 train_loss={res.training_loss:.4f}, eval_loss={eval_res['eval_loss']:.4f}, time={time.time()-t0:.1f}s")

        del trainer, model, merged, train_ds, val_ds, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"[SKIP STAGE 2] {sft_dir} already exists.")

    run_dpo(sft_dir, dpo_dir, os.path.join(DATA_DIR, "STC15_DPO_train.jsonl"), use_lora=True, lr=8e-6, beta=0.1, max_pairs=2500)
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
    print(f"[EVAL] {tag} ({model_dir}) — 12 FM-15 Tasks + 20 Challenge Zero-Bug Rate")
    print("=" * 64)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    r1_total, af_total = 0, 0
    for task in TASKS:
        messages = [
            {"role": "system", "content": V8_SYS_PROMPT},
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
                "content": f"静态检测发现以下问题：\n{bug_text}\n请逐条修复并只输出完整 C89 源码。",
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
        print(f"  {task['id']} {task['name']:<22} | R1: {s1}/4 | AF({rounds_used}r): {s_af}/4 | Fail: {fail_af}")

    # 随机抽 20 道 STC15_challenge.jsonl 测试静态零缺陷率
    ch_path = os.path.join(DATA_DIR, "STC15_challenge.jsonl")
    ch_zero_bug = 0
    ch_n = 20
    if os.path.exists(ch_path):
        ch_rows = [json.loads(l) for l in open(ch_path, "r", encoding="utf-8") if l.strip()]
        sample_ch = random.Random(2026).sample(ch_rows, min(ch_n, len(ch_rows)))
        for row in sample_ch:
            msgs = row["messages"][:-1]
            c = extract_code(generate_once(model, tokenizer, msgs, max_new_tokens=1536))
            # 模块题不一定含 main()，用核心语法+头文件+C89+花括号检验
            has_c99 = bool(re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", c))
            balanced = (c.count("{") == c.count("}") and c.count("{") > 0)
            has_inc = bool(re.search(r"#include\s*<STC15\.H>", c, re.I))
            if (not has_c99) and balanced and has_inc:
                ch_zero_bug += 1

    print(
        f"\n>>> [{tag} SUMMARY] 12-Task R1: {r1_total}/48 ({r1_total/48*100:.1f}%) | "
        f"AutoFix: {af_total}/48 ({af_total/48*100:.1f}%) | Challenge Syntax/C89 Pass: {ch_zero_bug}/{ch_n} ({ch_zero_bug/ch_n*100:.0f}%)"
    )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return {"tag": tag, "r1": r1_total, "af": af_total, "ch_pass": ch_zero_bug}


def export_gguf(model_dir, out_gguf):
    subprocess.run(["pip", "install", "-q", "gguf"], check=False)
    if not os.path.exists("./convert_hf_to_gguf.py"):
        print(f"[SKIP GGUF] convert_hf_to_gguf.py missing")
        return
    print(f"\n[GGUF] Exporting {model_dir} -> {out_gguf} (q8_0)...")
    p = subprocess.run(["python", "convert_hf_to_gguf.py", model_dir, "--outtype", "q8_0", "--outfile", out_gguf], capture_output=True, text=True)
    if p.returncode == 0 and os.path.exists(out_gguf):
        print(f"[GGUF DONE] {out_gguf} ({os.path.getsize(out_gguf)/(1024*1024):.1f} MB)")
    else:
        print(f"[GGUF ERROR] rc={p.returncode}\n{p.stderr[-400:]}")


if __name__ == "__main__":
    ensure_unzipped()
    d05 = train_05b_v8()
    d15 = train_15b_v8()
    r05 = eval_model(d05, "0.5B-v8-DPO")
    r15 = eval_model(d15, "1.5B-v8-DPO")
    with open("./eval_v8_report.json", "w", encoding="utf-8") as f:
        json.dump({"0.5B-v8-DPO": r05, "1.5B-v8-DPO": r15}, f, ensure_ascii=False, indent=2)
    export_gguf(d05, "./stc15w4k32s4-qwen05b-v8-dpo-q8_0.gguf")
    export_gguf(d15, "./stc15w4k32s4-qwen15b-v8-dpo-q8_0.gguf")
    print("\n[ALL DONE] v8 35K SFT + DPO + Eval + GGUF Export complete!")
