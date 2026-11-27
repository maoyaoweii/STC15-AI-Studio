# -*- coding: utf-8 -*-
"""
魔搭 A10 GPU 专用：0.5B (防过拟合 Full SFT) vs 1.5B (高秩 LoRA + Merge) 同卷对比训练与严格盲测脚本
"""
import gc
import json
import os
import random
import re
import time
import torch
from datasets import Dataset
from modelscope import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer

DATA_PATH = "./stc15w4k32s4_sft_merged.jsonl"
SYS_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

# 5 道严格盲测题（带逻辑级防作弊检查项）
TESTS = [
    (
        "T1_RGB_Key_Switch",
        "IRC 11.0592MHz。用按键 S4(P3^2) 切换 RGB 全彩灯的红、绿、蓝、灭四种状态，带 20ms 消抖。",
        ["P3M0", "P3^5", "P3^6", "P3^7"],
        []
    ),
    (
        "T2_Seg_Countdown",
        "在 FM-15 学习板 4 位数码管上实现 60 秒倒计时（显示 0060 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后红灯常亮。",
        ["P4M0", "0xFF", "P2", "AUXR", "interrupt 1"],
        []
    ),
    (
        "T3_UART1_T1_Fix",
        "下面 STC15 串口 1 用 T1 产生 9600bps (@11.0592MHz) 却收发无波形，请修复 AUXR 并用串口中断实现收到字符 'A' 点亮 LED0(P0^0)：\n"
        "```c\n#include <STC15.H>\nvoid main(){ SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1; while(1); }\n```",
        ["AUXR", "0xFE", "SCON", "RI", "interrupt 4"],
        []
    ),
    (
        "T4_ExtInt_Priority",
        "配置 INT0(S4) 和 INT1(S5) 为下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0(P0^0)，INT1 翻转 LED7(P0^7)。",
        ["IT0", "IT1", "PX1 = 1", "interrupt 0", "interrupt 2", "P0M0"],
        ["P7"]
    ),
    (
        "T5_T1_Gated_Counter",
        "用 STC15 定时器 1 模式 0 对 P3^5 外部脉冲做门控计数（S5/INT1 门控），低 8 位计数值取反显示到 P0 口 LED。",
        ["TMOD", "0xC0", "TL1", "P0"],
        []
    ),
]

BAD_C99_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|char)\s+")


def load_samples():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    random.seed(42)
    random.shuffle(items)
    print(f"Loaded {len(items)} balanced STC15W4K32S4 samples from {DATA_PATH}")
    return items


def eval_model(model, tok, tag):
    model.eval()
    total_sc, total_mx = 0, 0
    print(f"\n==================== EVAL: {tag} ====================")
    for name, q, must_have, forbid in TESTS:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=512, temperature=0.1, do_sample=True)
        resp = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"```(?:c|C)?\s*\n(.*?)```", resp, re.S)
        code = m.group(1).strip() if m else resp.strip()

        norm = re.sub(r"\s+", " ", code)
        has_h = bool(re.search(r"#include\s*<STC15\.H>", code, re.I))
        no_c99 = not bool(BAD_C99_RE.search(code))
        bal = code.count("{") == code.count("}") and code.count("{") > 0
        missing = [k for k in must_have if k.lower().replace(" ", "") not in norm.lower().replace(" ", "")]
        bad_hit = [k for k in forbid if re.search(r"\b" + re.escape(k) + r"\b", code)]
        kw_ok = (len(missing) == 0 and len(bad_hit) == 0)

        sc = int(has_h) + int(no_c99) + int(bal) + int(kw_ok)
        total_sc += sc
        total_mx += 4
        print(f"[{name}] {sc}/4 | missing={missing} | forbid_hit={bad_hit}")
    pct = total_sc * 100.0 / total_mx
    print(f">>> {tag} TOTAL SCORE: {total_sc}/{total_mx} ({pct:.1f}%) <<<")
    return total_sc, total_mx


def train_and_eval(model_id, out_dir, samples, use_lora=False, epochs=4, lr=1.5e-5):
    t0 = time.time()
    print(f"\n>>> Downloading/Loading {model_id} ...")
    model_dir = snapshot_download(model_id, cache_dir="./models")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    if use_lora:
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    ds = Dataset.from_list([
        {"text": tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=False)}
        for it in samples
    ])

    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        logging_steps=10,
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
    )

    trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)
    res = trainer.train()
    print(f"Finished {model_id} in {time.time() - t0:.1f}s | train_loss={res.training_loss:.4f}")

    if use_lora:
        model = model.merge_and_unload()

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    sc, mx = eval_model(model, tok, out_dir)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return sc, mx, res.training_loss


def main():
    samples = load_samples()
    # B: 0.5B 防过拟合 Full SFT (4 epochs, lr=1.5e-5)
    s05, m05, l05 = train_and_eval(
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "./stc15_05b_v2",
        samples,
        use_lora=False,
        epochs=4,
        lr=1.5e-5,
    )
    # A: 1.5B 高秩 LoRA (r=32, 4 epochs, lr=1.5e-4) + 自动合并保存
    s15, m15, l15 = train_and_eval(
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "./stc15_15b_v2",
        samples,
        use_lora=True,
        epochs=4,
        lr=1.5e-4,
    )
    print("\n================ FINAL COMPARISON ================")
    print(f"0.5B v2 (Full SFT, 4ep): loss={l05:.4f} | eval={s05}/{m05} ({s05*100.0/m05:.1f}%)")
    print(f"1.5B v2 (LoRA r32, 4ep): loss={l15:.4f} | eval={s15}/{m15} ({s15*100.0/m15:.1f}%)")


if __name__ == "__main__":
    main()
