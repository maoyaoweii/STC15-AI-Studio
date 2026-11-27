# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) 0.5B 微调模型综合盲测与规则打分脚本
用于检查模型在未见过的综合题上的：
1. #include <STC15.H>
2. PWM 高阻态 PnM0/PnM1 初始化
3. Keil C51 (C89) 规范（严禁 for(int i...)）
4. FM-15 V2.0 硬件引脚/寄存器准确性
5. 括号平衡与代码完整性
"""
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "./stc15w4k32s4_qwen05b_sft"
SYS_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

TESTS = [
    (
        "T1_RGB_Key_Switch",
        "IRC 11.0592MHz。用按键 S4(P3^2) 切换 RGB 全彩灯的红、绿、蓝、灭四种状态，带 20ms 消抖。",
        ["STC15", "P3M0", "P3^5", "P3^6", "P3^7"]
    ),
    (
        "T2_Seg_Countdown",
        "在 FM-15 学习板 4 位数码管上实现 60 秒倒计时（显示 0060 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后红灯常亮。",
        ["STC15", "P4M0", "P2", "AUXR", "interrupt 1"]
    ),
    (
        "T3_UART1_T1_Fix",
        "下面 STC15 串口 1 用 T1 产生 9600bps (@11.0592MHz) 却收发无波形，请修复 AUXR 并实现收到字符 'A' 点亮 LED0(P0^0)：\n"
        "```c\n#include <STC15.H>\nvoid main(){ SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1; while(1); }\n```",
        ["AUXR", "0xFE", "RI", "P0"]
    ),
    (
        "T4_ExtInt_Priority",
        "配置 INT0(S4) 和 INT1(S5) 为下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0，INT1 翻转 LED7。",
        ["IT0", "IT1", "PX1", "interrupt 0", "interrupt 2", "P0M0"]
    ),
    (
        "T5_T1_Gated_Counter",
        "用 STC15 定时器 1 模式 0 对 P3^5 外部脉冲做门控计数（S5/INT1 门控），低 8 位计数值取反显示到 P0 口 LED。",
        ["TMOD", "0xC0", "TL1", "P0"]
    ),
]

BAD_C99_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|char)\s+")


def score_code(code, must_have):
    checks = {}
    checks["has_stc15_h"] = bool(re.search(r"#include\s*<STC15\.H>", code, re.I))
    checks["no_c99_for"] = not bool(BAD_C99_RE.search(code))
    checks["brace_balanced"] = code.count("{") == code.count("}") and code.count("{") > 0
    missing = [k for k in must_have if k.lower() not in code.lower()]
    checks["keywords_ok"] = len(missing) == 0
    score = sum(checks.values())
    return score, len(checks), checks, missing


def main():
    print("Loading model from", MODEL_DIR)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    total_score = 0
    total_max = 0
    for name, q, must_have in TESTS:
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

        sc, mx, checks, missing = score_code(code, must_have)
        total_score += sc
        total_max += mx
        print(f"\n================ {name}: {sc}/{mx} ================")
        print("Checks:", checks, "| Missing:", missing)
        print(code[:400] + ("\n... (truncated)" if len(code) > 400 else ""))

    print(f"\n>>> OVERALL SCORE: {total_score}/{total_max} ({total_score*100.0/total_max:.1f}%) <<<")


if __name__ == "__main__":
    main()
