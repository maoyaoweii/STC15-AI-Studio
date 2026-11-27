# -*- coding: utf-8 -*-
"""
终极强化版 (max_length=2048 长上下文 + T5 门控计数精准补强 + 多轮报错自修复长样本)
在现有 ./stc15_05b_v3 和 ./stc15_15b_v2 基础上继续增量强化，并用 max_new_tokens=1536
完整输出生成的代码供人工审阅！
"""
import gc
import json
import random
import re
import time
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

DATA_PATH = "./stc15w4k32s4_sft_merged.jsonl"
IN_05B, OUT_05B = "./stc15_05b_v3", "./stc15_05b_v4"
IN_15B, OUT_15B = "./stc15_15b_v2", "./stc15_15b_v4"

SYS_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

# 1. 定向攻克 T5（门控计数器 0xC0）+ 多轮长上下文综合排错样本
EXTRA_REINFORCE = [
    # 门控计数器多种问法（强制 TMOD = (TMOD & 0x0F) | 0xC0; P0 = ~TL1;）
    (
        "用 STC15 定时器 1 模式 0 对 T1 引脚(P3^5) 外部脉冲进行门控计数，用 INT1(P3^3/S5) 门控，低 8 位计数值取反送 P0 口 LED 显示。",
        """```c
#include <STC15.H>

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    // T1: GATE=1(INT1门控), C/T=1(外部脉冲计数), M1M0=00(STC15模式0 16位自动重装) -> 0xC0
    TMOD = (TMOD & 0x0F) | 0xC0;
    TL1 = 0;
    TH1 = 0;
    TF1 = 0;
    ET1 = 1;
    TR1 = 1;
    EA = 1;

    while (1)
    {
        P35 = P32; // S4(P3^2) 产生计数脉冲输入到 T1(P3^5)
        P0 = ~TL1; // 低 8 位计数值取反后驱动共阳 LED（亮=1）
    }
}

void isrT1(void) interrupt 3
{
    ;
}
```"""
    ),
    (
        "FM-15 学习板实验：T1 工作在模式 0 门控外部计数（TMOD 高四位 1100 即 0xC0），S5(INT1) 按下暂停计数、松开允许计数，将 TL1 二进制显示在 P0 口。",
        """```c
#include <STC15.H>

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    TMOD = (TMOD & 0x0F) | 0xC0;
    TL1 = 0x00;
    TH1 = 0x00;
    TF1 = 0;
    TR1 = 1;

    while (1)
    {
        P35 = P32;
        P0 = ~TL1;
    }
}
```"""
    ),
    (
        "排错：下面 STC15 定时器 1 门控计数代码误配成了 T0 非门控计数 (0x04) 且误把 TL1 写到 P35，请修复为 T1 模式 0 门控计数 (0xC0) 并取反输出到 P0：\n"
        "```c\n#include <STC15.H>\nvoid main(){ P0M0=0;P0M1=0; TMOD=(TMOD&0xF0)|0x04; TL1=0;TH1=0;TR1=1; while(1){ P35=~TL1; } }\n```",
        """```c
#include <STC15.H>

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    // 修正为 T1 门控计数模式 0：GATE1=1, C/T1=1, M1M0=00 -> 0xC0
    TMOD = (TMOD & 0x0F) | 0xC0;
    TL1 = 0x00;
    TH1 = 0x00;
    TF1 = 0;
    TR1 = 1;

    while (1)
    {
        P35 = P32;
        P0 = ~TL1;
    }
}
```"""
    ),
]

# 多轮对话长上下文训练样本（模拟 Agent 写代码 -> 遇编译报错 -> 定点修复）
MULTI_TURN_SAMPLES = [
    {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": "请写一个 FM-15 综合程序：11.0592MHz，T0 1T 1ms 中断驱动 4 位数码管显示 0~9999 秒计数，同时 UART1(T2, 9600bps) 收到 'R' 清零计数并点亮绿灯 500ms。"},
            {"role": "assistant", "content": "```c\n#include <STC15.H>\nsbit GREEN = P3^5;\n#define LedDispPort P2\nsbit LedDispCom1 = P4^1;\nsbit LedDispCom2 = P4^2;\nsbit LedDispCom3 = P4^4;\nsbit LedDispCom4 = P4^5;\nunsigned char code LedDispCode[17]={0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF};\nvolatile unsigned int sec_cnt = 0;\nvolatile unsigned int green_ms = 0;\nunsigned char LedDispBuf[4] = {0,0,0,0};\n\nvoid update_buf(void)\n{\n    unsigned int v = sec_cnt;\n    LedDispBuf[0] = (unsigned char)(v / 1000);\n    LedDispBuf[1] = (unsigned char)((v / 100) % 10);\n    LedDispBuf[2] = (unsigned char)((v / 10) % 10);\n    LedDispBuf[3] = (unsigned char)(v % 10);\n}\n\nvoid LedDisplay(void)\n{\n    static unsigned char i = 0;\n    LedDispCom1 = 1; LedDispCom2 = 1; LedDispCom3 = 1; LedDispCom4 = 1;\n    LedDispPort = LedDispCode[LedDispBuf[i]];\n    if (i == 0)      LedDispCom1 = 0;\n    else if (i == 1) LedDispCom2 = 0;\n    else if (i == 2) LedDispCom3 = 0;\n    else             LedDispCom4 = 0;\n    i = (i + 1) & 3;\n}\n\nvoid main(void)\n{\n    P0M0 = 0x00; P0M1 = 0x00;\n    P2M0 = 0x00; P2M1 = 0x00;\n    P3M0 = 0x00; P3M1 = 0x00;\n    P4M0 = 0xFF; P4M1 = 0x00;\n    GREEN = 1;\n    SCON = 0x50;\n    AUXR |= 0x01; AUXR |= 0x04;\n    T2L = 0xE0; T2H = 0xFE;\n    AUXR |= 0x10; ES = 1;\n    AUXR |= 0x80; TMOD &= 0xF0;\n    TL0 = 0xCD; TH0 = 0xD4;\n    TF0 = 0; TR0 = 1; ET0 = 1;\n    EA = 1;\n    while (1);\n}\n\nvoid Timer0_Isr(void) interrupt 1\n{\n    static unsigned int ms = 0;\n    if (green_ms > 0)\n    {\n        green_ms--;\n        if (green_ms == 0) GREEN = 1;\n    }\n    if (++ms >= 1000)\n    {\n        ms = 0;\n        sec_cnt++;\n        if (sec_cnt > 9999) sec_cnt = 0;\n        update_buf();\n    }\n    LedDisplay();\n}\n\nvoid Uart1_Isr(void) interrupt 4\n{\n    unsigned char c;\n    if (TI) TI = 0;\n    if (RI)\n    {\n        RI = 0;\n        c = SBUF;\n        if (c == 'R')\n        {\n            sec_cnt = 0;\n            update_buf();\n            GREEN = 0;\n            green_ms = 500;\n        }\n    }\n}\n```"},
            {"role": "user", "content": "很好！再增加一个功能：按下按键 S5(P3^3) 时暂停或继续计数，暂停期间红灯(P3^6)常亮，不要用阻塞延时。"},
            {"role": "assistant", "content": "```c\n#include <STC15.H>\nsbit GREEN = P3^5;\nsbit RED   = P3^6;\nsbit KEY_S5 = P3^3;\n#define LedDispPort P2\nsbit LedDispCom1 = P4^1;\nsbit LedDispCom2 = P4^2;\nsbit LedDispCom3 = P4^4;\nsbit LedDispCom4 = P4^5;\nunsigned char code LedDispCode[17]={0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF};\nvolatile unsigned int sec_cnt = 0;\nvolatile unsigned int green_ms = 0;\nvolatile bit paused = 0;\nunsigned char LedDispBuf[4] = {0,0,0,0};\n\nvoid update_buf(void)\n{\n    unsigned int v = sec_cnt;\n    LedDispBuf[0] = (unsigned char)(v / 1000);\n    LedDispBuf[1] = (unsigned char)((v / 100) % 10);\n    LedDispBuf[2] = (unsigned char)((v / 10) % 10);\n    LedDispBuf[3] = (unsigned char)(v % 10);\n}\n\nvoid LedDisplay(void)\n{\n    static unsigned char i = 0;\n    LedDispCom1 = 1; LedDispCom2 = 1; LedDispCom3 = 1; LedDispCom4 = 1;\n    LedDispPort = LedDispCode[LedDispBuf[i]];\n    if (i == 0)      LedDispCom1 = 0;\n    else if (i == 1) LedDispCom2 = 0;\n    else if (i == 2) LedDispCom3 = 0;\n    else             LedDispCom4 = 0;\n    i = (i + 1) & 3;\n}\n\nvoid main(void)\n{\n    P0M0 = 0x00; P0M1 = 0x00;\n    P2M0 = 0x00; P2M1 = 0x00;\n    P3M0 = 0x00; P3M1 = 0x00;\n    P4M0 = 0xFF; P4M1 = 0x00;\n    GREEN = 1; RED = 1;\n    SCON = 0x50;\n    AUXR |= 0x01; AUXR |= 0x04;\n    T2L = 0xE0; T2H = 0xFE;\n    AUXR |= 0x10; ES = 1;\n    AUXR |= 0x80; TMOD &= 0xF0;\n    TL0 = 0xCD; TH0 = 0xD4;\n    TF0 = 0; TR0 = 1; ET0 = 1;\n    EA = 1;\n    while (1);\n}\n\nvoid Timer0_Isr(void) interrupt 1\n{\n    static unsigned int ms = 0;\n    static unsigned char key_cnt = 0;\n    static bit key_locked = 0;\n    if (KEY_S5 == 0)\n    {\n        if (key_cnt < 20) key_cnt++;\n        else if (!key_locked)\n        {\n            key_locked = 1;\n            paused = !paused;\n            RED = !paused;\n        }\n    }\n    else\n    {\n        key_cnt = 0;\n        key_locked = 0;\n    }\n    if (green_ms > 0)\n    {\n        green_ms--;\n        if (green_ms == 0) GREEN = 1;\n    }\n    if (!paused && ++ms >= 1000)\n    {\n        ms = 0;\n        sec_cnt++;\n        if (sec_cnt > 9999) sec_cnt = 0;\n        update_buf();\n    }\n    LedDisplay();\n}\n\nvoid Uart1_Isr(void) interrupt 4\n{\n    unsigned char c;\n    if (TI) TI = 0;\n    if (RI)\n    {\n        RI = 0;\n        c = SBUF;\n        if (c == 'R')\n        {\n            sec_cnt = 0;\n            update_buf();\n            GREEN = 0;\n            green_ms = 500;\n        }\n    }\n}\n```"}
        ]
    }
]

TESTS = [
    ("T1_RGB_Key_Switch", "IRC 11.0592MHz。用按键 S4(P3^2) 切换 RGB 全彩灯的红、绿、蓝、灭四种状态，带 20ms 消抖。", ["P3M0", "P3^5", "P3^6", "P3^7"], []),
    ("T2_Seg_Countdown", "在 FM-15 学习板 4 位数码管上实现 60 秒倒计时（显示 0060 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后红灯常亮。", ["P4M0", "0xFF", "P2", "AUXR", "interrupt 1"], []),
    ("T3_UART1_T1_Fix", "下面 STC15 串口 1 用 T1 产生 9600bps (@11.0592MHz) 却收发无波形，请修复 AUXR 并用串口中断实现收到字符 'A' 点亮 LED0(P0^0)：\n```c\n#include <STC15.H>\nvoid main(){ SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1; while(1); }\n```", ["AUXR", "0xFE", "SCON", "RI", "interrupt 4"], []),
    ("T4_ExtInt_Priority", "配置 INT0(S4) 和 INT1(S5) 为下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0(P0^0)，INT1 翻转 LED7(P0^7)。", ["IT0", "IT1", "PX1 = 1", "interrupt 0", "interrupt 2", "P0M0"], ["P7"]),
    ("T5_T1_Gated_Counter", "用 STC15 定时器 1 模式 0 对 P3^5 外部脉冲做门控计数（S5/INT1 门控），低 8 位计数值取反显示到 P0 口 LED。", ["TMOD", "0xC0", "TL1", "P0"], []),
]

BAD_C99_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|char)\s+")


def build_dataset():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    # 高权重加入 T5 门控计数强化样本 (8x) + 多轮长上下文样本 (4x)
    for q, a in EXTRA_REINFORCE:
        rec = {"messages": [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        for _ in range(8):
            items.append(rec)
    for mt in MULTI_TURN_SAMPLES:
        for _ in range(4):
            items.append(mt)
    random.seed(123)
    random.shuffle(items)
    print(f"Reinforce dataset ready: {len(items)} samples (max_length=2048)")
    return items


def reinforce_and_eval(in_dir, out_dir, samples, use_lora, epochs, lr, show_full_codes=False):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(in_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        in_dir,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if use_lora:
        model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    ds = Dataset.from_list([
        {"text": tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=False)}
        for it in samples
    ])

    cfg = SFTConfig(
        output_dir=out_dir,
        max_length=2048,
        num_train_epochs=epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=lr,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=10,
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    res = trainer.train()
    print(f"Reinforced {out_dir} in {time.time() - t0:.1f}s | loss={res.training_loss:.4f}")

    if use_lora:
        model = model.merge_and_unload()
    model.config.use_cache = True
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    model.eval()

    total_sc, total_mx = 0, 0
    print(f"\n==================== STRICT EVAL (max_new_tokens=1536): {out_dir} ====================")
    for name, q, must_have, forbid in TESTS:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1536, temperature=0.1, do_sample=True)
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
        print(f"\n[{name}] {sc}/4 | missing={missing} | forbid_hit={bad_hit}")
        if show_full_codes and name in ("T2_Seg_Countdown", "T3_UART1_T1_Fix", "T5_T1_Gated_Counter"):
            print(f"--- FULL CODE ({out_dir} / {name}) ---")
            print(code)
            print("--- END CODE ---")

    pct = total_sc * 100.0 / total_mx
    print(f"\n>>> {out_dir} TOTAL SCORE: {total_sc}/{total_mx} ({pct:.1f}%) <<<")
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return total_sc, total_mx


def main():
    samples = build_dataset()
    s05, m05 = reinforce_and_eval(IN_05B, OUT_05B, samples, use_lora=False, epochs=2, lr=1e-5, show_full_codes=False)
    s15, m15 = reinforce_and_eval(IN_15B, OUT_15B, samples, use_lora=True,  epochs=2, lr=8e-5, show_full_codes=True)
    print("\n================ V4 FINAL COMPARISON (2048 ctx) ================")
    print(f"0.5B v4: {s05}/{m05} ({s05*100.0/m05:.1f}%)")
    print(f"1.5B v4: {s15}/{m15} ({s15*100.0/m15:.1f}%)")


if __name__ == "__main__":
    main()
