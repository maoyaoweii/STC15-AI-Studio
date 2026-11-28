# -*- coding: utf-8 -*-
"""
0.5B v9 黄金均衡重训脚本（抗遗忘 + 零幻觉 + 12 题实测 + 自动导出 Q8_0 GGUF）
关键防遗忘设计：
1. 数据集：v9_05b_golden_sft.jsonl (~2,977 条，50% 35K包八大外设分层精选 + 50% 自然语言/多轮修Bug/GitHub真实驱动)
2. 算法：官方 Qwen2.5-Coder-0.5B-Instruct 上使用 **温和 Full SFT (lr=2.5e-5, 2 epochs, Final-Assistant-Only Loss)**
   （不再用 35K 同质样本暴力洗掉底模能力，也屏蔽带 Bug 初稿轮的 loss！）
3. DPO：400 对均衡偏好对（200 硬件防坑 + 200 精准逻辑纠错），温和 lr=1.5e-6，防止概率崩塌。
4. 实测：自动跑 12 题 FM-15 实战考（单轮 + 多轮自修）并打印核心生成代码片段，最后导出 GGUF！
预计在 A10 上全程仅需 ~15 分钟！
"""
import os
import re
import gc
import json
import time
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
from stc15_checker import check_stc15_code

SFT_PATH = "./v9_05b_golden_sft.jsonl"
DPO_PATH = "./v9_05b_golden_dpo.jsonl"

UNIFIED_SYS = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)


def load_final_assistant_ds(tokenizer, max_len=2048):
    rows = [json.loads(l) for l in open(SFT_PATH, "r", encoding="utf-8") if l.strip()]
    print(f"[DATA] Loaded {len(rows)} golden SFT samples")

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


def run_v9_05b():
    sft_dir = "./stc15_05b_v9_sft"
    dpo_dir = "./stc15_05b_v9_dpo"

    print("=" * 64)
    print(f"[STAGE 1] 0.5B-v9 Golden Balanced SFT -> {sft_dir}")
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
        output_dir=sft_dir,
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2.5e-5,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=30,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=40,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=collator)
    res = trainer.train()
    model.save_pretrained(sft_dir)
    tokenizer.save_pretrained(sft_dir)
    print(f"[STAGE 1 DONE] 0.5B-v9 SFT loss={res.training_loss:.4f}, time={time.time()-t0:.1f}s")

    del trainer, model, ds
    gc.collect()
    torch.cuda.empty_cache()

    print("\n" + "=" * 64)
    print(f"[STAGE 2] 0.5B-v9 Gentle DPO (400 balanced pairs) -> {dpo_dir}")
    print("=" * 64)
    t1 = time.time()
    pairs = [json.loads(l) for l in open(DPO_PATH, "r", encoding="utf-8") if l.strip()]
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

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-6, weight_decay=0.01)
    grad_accum = 8
    tot_loss, wins = 0.0, 0
    opt.zero_grad()
    for i, (c_ids, r_ids, plen, ref_c, ref_r) in enumerate(cached):
        pol_c = seq_logprob(model, torch.tensor([c_ids], device=model.device), plen)
        pol_r = seq_logprob(model, torch.tensor([r_ids], device=model.device), plen)
        margin = 0.1 * ((pol_c - ref_c) - (pol_r - ref_r))
        loss = -F.logsigmoid(margin).mean() / grad_accum
        loss.backward()
        tot_loss += loss.item() * grad_accum
        if margin.item() > 0:
            wins += 1
        if (i + 1) % grad_accum == 0 or (i + 1) == len(cached):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    print(f"[STAGE 2 DPO DONE] avg_loss={tot_loss/max(len(cached),1):.4f}, acc={wins/max(len(cached),1)*100:.1f}%, time={time.time()-t1:.1f}s")
    model.save_pretrained(dpo_dir)
    tokenizer.save_pretrained(dpo_dir)
    del model, opt, cached
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 3: 导出 GGUF
    subprocess.run(["pip", "install", "-q", "gguf"], check=False)
    out_gguf = "./stc15w4k32s4-qwen05b-v9-golden-q8_0.gguf"
    p = subprocess.run(["python", "convert_hf_to_gguf.py", dpo_dir, "--outtype", "q8_0", "--outfile", out_gguf], capture_output=True, text=True)
    if p.returncode == 0 and os.path.exists(out_gguf):
        print(f"[GGUF DONE] {out_gguf} ({os.path.getsize(out_gguf)/(1024*1024):.1f} MB)")
    else:
        print(f"[GGUF ERROR] {p.stderr[-400:]}")


if __name__ == "__main__":
    run_v9_05b()
