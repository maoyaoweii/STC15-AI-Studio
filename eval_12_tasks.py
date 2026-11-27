# -*- coding: utf-8 -*-
"""
FM-15 V2.0 (STC15W4K32S4) 12 题全外设压力盲测卷（专找不足！）
覆盖：流水灯、花样跑马灯、长短按按键、4独立按键、RGB呼吸、数码管加减计数、
     数码管倒计时、INT0/INT1优先级、T1门控计数、串口控跑马灯、电子钟设时、三合一排错。
同时评测 ./stc15_05b_v4 与 ./stc15_15b_v2 并打印丢分题代码用于定向强化。
"""
import gc
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYS_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

# (题号, 题目, 必须包含的关键特征列表, 禁止出现的错误特征)
TESTS = [
    (
        "T01_Bidirectional_LED",
        "IRC 11.0592MHz。在 FM-15 学习板 P0 口实现 8 位双向往返流水灯（D0->D7 再 D7->D0），每步 200ms。",
        ["P0M0", "P0", "0xFE"], []
    ),
    (
        "T02_Fancy_Chase_Table",
        "用查表法(code unsigned char)在 P0 口实现两端向中心对撞再扩散的花样跑马灯，每步 250ms（@11.0592MHz）。",
        ["P0M0", "code", "P0"], []
    ),
    (
        "T03_Key_ShortLong_LED",
        "用 Timer0 (11.0592MHz 1T 1ms) 非阻塞控制 P0 跑马灯（每 200ms 移一位）：短按 S4(P3^2) 切换左移/右移方向，长按 S4 超过 600ms 暂停或继续。",
        ["P0M0", "P3M0", "AUXR", "interrupt 1", "P0"], []
    ),
    (
        "T04_Four_Keys_Control",
        "不用串口，用 4 个独立按键 S2(P3^0)~S5(P3^3) 控制 P0 口 8 位 LED：S2 光标右移选灯、S3 翻转当前选中灯、S4 全亮、S5 全灭，带消抖。",
        ["P0M0", "P3M0", "P3", "P0"], []
    ),
    (
        "T05_RGB_Breathing_Key",
        "用 Timer0 1ms 中断做软件 PWM 让 RGB 呼吸，按下 S5(P3^3) 在红(P3^6)、绿(P3^5)、蓝(P3^7)三色间循环切换。",
        ["P3M0", "P3^5", "P3^6", "P3^7", "interrupt 1"], []
    ),
    (
        "T06_Seg_Key_Counter",
        "FM-15 4 位数码管显示 0000~9999 计数值：S4(P3^2) 每按一次加 1，S5(P3^3) 每按一次减 1，Timer0 1ms 动态扫描（11.0592MHz 1T）。",
        ["P4M0", "0xFF", "P2", "P4^1", "P4^5", "interrupt 1"], []
    ),
    (
        "T07_Seg_Countdown_Alarm",
        "在 FM-15 4 位数码管上实现 60 秒倒计时（0060->0000），11.0592MHz 1T Timer0 定时，归零后红灯(P3^6)常亮且 P0 全亮。",
        ["P4M0", "0xFF", "P2", "AUXR", "interrupt 1", "P3^6"], []
    ),
    (
        "T08_ExtInt_Priority",
        "配置 INT0(S4) 和 INT1(S5) 下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0(P0^0)，INT1 翻转 LED7(P0^7)。",
        ["P0M0", "IT0", "IT1", "PX1 = 1", "interrupt 0", "interrupt 2"], ["P7"]
    ),
    (
        "T09_T1_Gated_Counter",
        "用 STC15 定时器 1 模式 0 对 P3^5 外部脉冲做门控计数（S5/INT1 门控，TMOD 高 4 位 0xC0），将 TL1 取反显示到 P0 口 LED。",
        ["P0M0", "TMOD", "0xC0", "TL1", "P0"], []
    ),
    (
        "T10_UART_Control_LED",
        "11.0592MHz，UART1 (9600bps, 8N1) 串口中断接收字符控制 P0 跑马灯：'L' 左移、'R' 右移、'S' 暂停、'G' 继续。",
        ["P0M0", "SCON", "AUXR", "RI", "interrupt 4"], []
    ),
    (
        "T11_Clock_UART_Set",
        "FM-15 数字电子钟（11.0592MHz）：T0 1ms 扫描 4 位数码管显示 HHMM，LED0 秒闪，UART1(9600bps) 收到 4 字节 HH MM SS 0xAA 更新时间。",
        ["P4M0", "0xFF", "SCON", "0xAA", "interrupt 1", "interrupt 4"], []
    ),
    (
        "T12_Triple_Bugfix",
        "修复下面 STC15 代码中的 3 个错误（高阻态未初始化、C99 for 声明报错、串口用 T1 忘记清 AUXR.0），实现 9600bps 串口发送 0x55 并点亮 LED7(P0^7)：\n"
        "```c\n#include <STC15.H>\nvoid main(){\n SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1;\n for(int i=0;i<8;i++){ P0=~(1<<i); }\n P0=0x7F; SBUF=0x55; while(!TI); TI=0; while(1);\n}\n```",
        ["P0M0", "P3M0", "AUXR", "0xFE", "SBUF"], []
    ),
]

BAD_C99_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|char)\s+")


def eval_model(model_path, tag):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16 if use_bf16 else torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    total_sc, total_mx = 0, 0
    weak_list = []
    print(f"\n==================== 12-TASK STRESS EVAL: {tag} ====================")
    for name, q, must_have, forbid in TESTS:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": q}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=1024, temperature=0.1, do_sample=True)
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
        mark = "PASS" if sc == 4 else "WEAK"
        print(f"[{mark}] {name}: {sc}/4 | h={has_h} c89={no_c99} bal={bal} | missing={missing} | forbid={bad_hit}")
        if sc < 4:
            weak_list.append((name, missing, bad_hit, code[:280]))

    pct = total_sc * 100.0 / total_mx
    print(f">>> {tag} 12-TASK SCORE: {total_sc}/{total_mx} ({pct:.1f}%) | Weak tasks: {len(weak_list)}/12 <<<")
    for wname, wmiss, wbad, wsnip in weak_list[:4]:
        print(f"  -- Weak Preview [{wname}] missing={wmiss} forbid={wbad} --\n{wsnip}\n  ----")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return total_sc, total_mx


def main():
    s05, m05 = eval_model("./stc15_05b_v4", "0.5B v4")
    s15, m15 = eval_model("./stc15_15b_v2", "1.5B v2")
    print("\n================ 12-TASK SUMMARY ================")
    print(f"0.5B v4: {s05}/{m05} ({s05*100.0/m05:.1f}%)")
    print(f"1.5B v2: {s15}/{m15} ({s15*100.0/m15:.1f}%)")


if __name__ == "__main__":
    main()
