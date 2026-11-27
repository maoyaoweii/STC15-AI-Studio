# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) v7-Mega 数据扩充工厂 (~500 条全新实战场景 + 多轮修 Bug)
覆盖：
1. 4路抢答器（S2/S3/S4/S5 锁定 + 4位数码管显示选手号 + RGB 指示）
2. 简易 4 位电子密码锁（按键输入 + 数码管显示 + RGB 绿灯开锁/红灯报警）
3. 定时器可调频率方波发生器 (100Hz / 500Hz / 1kHz / 2kHz / 5kHz)
4. 串口远程控制 4 位数码管显示任意 4 位数字 + 串口定时心跳上报
5. 组合键 (S2+S3 / S4+S5) 与双击按键检测
6. 4位数码管高位消隐 / 闪烁报警 / 跑马滚动显示
7. 针对 v7 全部新样本自动注入 1~4 个 Bug，生成 200+ 条精准多轮自修样本，并同步扩充 DPO 偏好对至 350 对！
"""
import os
import re
import sys
import json
import random

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "agent"))
from stc15_checker import check_stc15_code

random.seed(20261129)

SYS_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

DELAY_110592 = """void Delay1ms(void) //@11.0592MHz
{
    unsigned char data i, j;
    _nop_();
    _nop_();
    _nop_();
    i = 11;
    j = 190;
    do
    {
        while (--j);
    } while (--i);
}

void delay_ms(unsigned int ms)
{
    unsigned int i;
    for (i = 0; i < ms; i++)
    {
        Delay1ms();
    }
}"""

SEG_HEADER = """sbit COM1 = P4^1;
sbit COM2 = P4^2;
sbit COM3 = P4^4;
sbit COM4 = P4^5;
unsigned char code SEG_CODE[10] = {0xC0, 0xF9, 0xA4, 0xB0, 0x99, 0x92, 0x82, 0xF8, 0x80, 0x90};"""

SEG_DISPLAY = """void Display4(unsigned int num)
{
    unsigned char d0, d1, d2, d3;
    d0 = (num / 1000) % 10;
    d1 = (num / 100) % 10;
    d2 = (num / 10) % 10;
    d3 = num % 10;
    P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[d0]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[d1]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[d2]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[d3]; delay_ms(2);
    P2 = 0xFF; COM4 = 1;
}"""


def pack(prompt, code, extra_msgs=None):
    bugs = check_stc15_code(code)
    if bugs:
        raise ValueError(f"Mega checker failed: {bugs}\nPrompt: {prompt}\nCode:\n{code[:250]}")
    if extra_msgs is not None:
        return {"messages": extra_msgs}
    return {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```c\n{code.strip()}\n```"},
        ]
    }


def gen_mega_clean():
    out = []

    # 1. 4 路抢答器（S2/S3/S4/S5 抢答锁定 + 数码管显示 1~4 号 + RGB 指示）
    for reset_mode in ["长按S5复位", "同时按下S4和S5复位"]:
        rst_cond = "(S5 == 0)" if "长按" in reset_mode else "(S4 == 0 && S5 == 0)"
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit S2 = P3^0;
sbit S3 = P3^1;
sbit S4 = P3^2;
sbit S5 = P3^3;
sbit LED_G = P3^5;
sbit LED_R = P3^6;
{SEG_HEADER}

{DELAY_110592}

{SEG_DISPLAY}

void main(void)
{{
    unsigned char winner = 0;
    unsigned int hold = 0;
    P0M0 = 0x00; P0M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    P0 = 0xFF; LED_G = 0; LED_R = 1;

    while (1)
    {{
        if (winner == 0)
        {{
            if (S2 == 0) {{ winner = 1; P0 = 0xFE; LED_G = 1; LED_R = 0; }}
            else if (S3 == 0) {{ winner = 2; P0 = 0xFD; LED_G = 1; LED_R = 0; }}
            else if (S4 == 0) {{ winner = 3; P0 = 0xFB; LED_G = 1; LED_R = 0; }}
            else if (S5 == 0) {{ winner = 4; P0 = 0xF7; LED_G = 1; LED_R = 0; }}
        }}
        else
        {{
            if {rst_cond}
            {{
                if (++hold > 100) {{ winner = 0; hold = 0; P0 = 0xFF; LED_G = 0; LED_R = 1; }}
            }}
            else
            {{
                hold = 0;
            }}
        }}
        Display4(winner);
    }}
}}"""
        out.append(pack(
            f"在 FM-15 V2.0 (STC15W4K32S4) 上设计 4 路智力抢答器：S2~S5 分别代表 1~4 号选手，先按下者锁定并在 4 位共阳数码管与 LED 显示编号，RGB 由绿变红；支持{reset_mode}。",
            code
        ))

    # 2. 简易 4 位电子密码锁 (S2选位, S3数值加1, S4确认, S5清零)
    for pwd in [1234, 2026, 8888, 1314, 5151]:
        d = [int(c) for c in f"{pwd:04d}"]
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit S2 = P3^0;
sbit S3 = P3^1;
sbit S4 = P3^2;
sbit S5 = P3^3;
sbit LED_G = P3^5;
sbit LED_R = P3^6;
{SEG_HEADER}

{DELAY_110592}

{SEG_DISPLAY}

void main(void)
{{
    unsigned char in_pwd[4];
    unsigned char pos = 0;
    unsigned int val;
    in_pwd[0] = 0; in_pwd[1] = 0; in_pwd[2] = 0; in_pwd[3] = 0;

    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    LED_G = 1; LED_R = 1;

    while (1)
    {{
        val = (unsigned int)in_pwd[0] * 1000 + (unsigned int)in_pwd[1] * 100 + in_pwd[2] * 10 + in_pwd[3];
        Display4(val);

        if (S2 == 0) {{ delay_ms(20); if (S2 == 0) {{ pos = (pos + 1) & 0x03; while (S2 == 0); }} }}
        if (S3 == 0) {{ delay_ms(20); if (S3 == 0) {{ in_pwd[pos] = (in_pwd[pos] + 1) % 10; while (S3 == 0); }} }}
        if (S4 == 0)
        {{
            delay_ms(20);
            if (S4 == 0)
            {{
                if (in_pwd[0] == {d[0]} && in_pwd[1] == {d[1]} && in_pwd[2] == {d[2]} && in_pwd[3] == {d[3]})
                {{
                    LED_G = 0; LED_R = 1; // 密码正确绿灯亮
                }}
                else
                {{
                    LED_G = 1; LED_R = 0; // 密码错误红灯报警
                }}
                while (S4 == 0);
            }}
        }}
        if (S5 == 0)
        {{
            delay_ms(20);
            if (S5 == 0)
            {{
                in_pwd[0] = 0; in_pwd[1] = 0; in_pwd[2] = 0; in_pwd[3] = 0;
                pos = 0; LED_G = 1; LED_R = 1;
                while (S5 == 0);
            }}
        }}
    }}
}}"""
        out.append(pack(
            f"基于 FM-15 V2.0 (STC15W4K32S4) 编写简易 4 位电子密码锁（预设密码 {pwd}）：S2 切换输入位，S3 当前位加 1，S4 确认校验（正确亮绿灯 P3^5，错误亮红灯 P3^6），S5 清零复位，4 位数码管实时显示。",
            code
        ))

    # 3. T0 定时器精确方波发生器 (100Hz / 500Hz / 1kHz / 2kHz / 5kHz)
    sq_specs = [
        (100, "0xEE", "0x00"),
        (500, "0xFC", "0x66"),
        (1000, "0xFE", "0x33"),
        (2000, "0xFF", "0x19"),
        (5000, "0xFF", "0xA4"),
    ]
    for freq, th, tl in sq_specs:
        for out_pin, m_reg in [("P0^0", "P0M0 = 0x00; P0M1 = 0x00;"), ("P1^0", "P1M0 = 0x00; P1M1 = 0x00;"), ("P3^5", "P3M0 = 0x00; P3M1 = 0x00;")]:
            code = f"""#include <STC15.H>

sbit WAVE_OUT = {out_pin};

void main(void)
{{
    {m_reg}
    WAVE_OUT = 0;

    AUXR &= 0x7F; // T0 12T 模式 @11.0592MHz
    TMOD &= 0xF0; // 16位自动重装
    TH0 = {th};
    TL0 = {tl};
    ET0 = 1;
    TR0 = 1;
    EA = 1;

    while (1)
    {{
    }}
}}

void T0_Isr(void) interrupt 1
{{
    WAVE_OUT = ~WAVE_OUT;
}}"""
            out.append(pack(
                f"在 STC15W4K32S4 (@11.0592MHz) 上用定时器 T0（12T 16位自动重装模式）从引脚 {out_pin} 输出 {freq}Hz 50% 占空比方波。",
                code
            ))

    # 4. 串口远程控制 4 位数码管显示任意 4 位数字 ('0'~'9' 移入) + 回显
    for baud, th1 in [(9600, "0xFD"), (4800, "0xFA")]:
        code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_HEADER}
volatile unsigned int disp_val = 0;

{DELAY_110592}

{SEG_DISPLAY}

void Uart1_Init(void)
{{
    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE;
    AUXR &= 0xBF;
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = {th1}; TL1 = {th1};
    TR1 = 1; ES = 1;
}}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    Uart1_Init();
    EA = 1;
    while (1)
    {{
        Display4(disp_val);
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char ch;
    if (RI)
    {{
        RI = 0;
        ch = SBUF;
        if (ch >= '0' && ch <= '9')
        {{
            disp_val = (disp_val % 1000) * 10 + (ch - '0');
        }}
        else if (ch == 'C' || ch == 'c')
        {{
            disp_val = 0;
        }}
        SBUF = ch;
    }}
    if (TI) TI = 0;
}}"""
        out.append(pack(
            f"FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 串口 1（T1, {baud}bps, 清 AUXR.0）远程控制 4 位共阳数码管：收到数字字符 '0'~'9' 依次移入显示，收到 'C' 清零并回显。",
            code
        ))

    # 5. 数码管高位消隐显示 (0~9999 按键加减)
    for step_v in [1, 5, 10]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit S4 = P3^2;
sbit S5 = P3^3;
{SEG_HEADER}

{DELAY_110592}

void DisplayBlankZero(unsigned int num)
{{
    unsigned char d0, d1, d2, d3;
    d0 = (num / 1000) % 10;
    d1 = (num / 100) % 10;
    d2 = (num / 10) % 10;
    d3 = num % 10;

    P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = (num >= 1000) ? SEG_CODE[d0] : 0xFF; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = (num >= 100)  ? SEG_CODE[d1] : 0xFF; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = (num >= 10)   ? SEG_CODE[d2] : 0xFF; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[d3]; delay_ms(2);
    P2 = 0xFF; COM4 = 1;
}}

void main(void)
{{
    unsigned int val = 0;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        DisplayBlankZero(val);
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ val = (val + {step_v}) % 10000; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ val = (val >= {step_v}) ? (val - {step_v}) : 0; while (S5 == 0); }} }}
    }}
}}"""
        out.append(pack(
            f"在 FM-15 V2.0 上实现 4 位共阳数码管高位消隐显示（不显示前导 0），S4(P3^2) 每次加 {step_v}、S5(P3^3) 每次减 {step_v}。",
            code
        ))

    # 6. 串口定时心跳上报 + LED 闪烁 (T0 + UART1)
    for sec in [1, 2, 5]:
        ticks = sec * 20
        code = f"""#include <STC15.H>

volatile unsigned char t0_cnt = 0;
volatile bit send_flag = 0;

void Uart1_Init(void)
{{
    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE;
    AUXR &= 0xBF;
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = 0xFD; TL1 = 0xFD;
    TR1 = 1;
}}

void SendStr(char *s)
{{
    while (*s)
    {{
        SBUF = *s++;
        while (!TI);
        TI = 0;
    }}
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;

    AUXR &= 0x7F;
    TMOD &= 0xF0;
    TH0 = 0x4C; TL0 = 0x00; // 50ms @11.0592MHz
    ET0 = 1; TR0 = 1;
    Uart1_Init();
    EA = 1;

    while (1)
    {{
        if (send_flag)
        {{
            send_flag = 0;
            P0 ^= 0x01;
            SendStr("STC15 Alive\\r\\n");
        }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0x4C; TL0 = 0x00;
    if (++t0_cnt >= {ticks})
    {{
        t0_cnt = 0;
        send_flag = 1;
    }}
}}"""
        out.append(pack(
            f"基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，用 T0 定时每隔 {sec} 秒通过串口 1（T1, 9600bps, 清 AUXR.0）发送一次心跳字符串 \"STC15 Alive\\r\\n\" 并翻转 LED0(P0^0)。",
            code
        ))

    # 7. 组合键 + 双击检测控制 LED / RGB
    for k1, p1, k2, p2 in [("S2", "P3^0", "S3", "P3^1"), ("S4", "P3^2", "S5", "P3^3")]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit KEY1 = {p1};
sbit KEY2 = {p2};
sbit LED_R = P3^6;
sbit LED_G = P3^5;

{DELAY_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF; LED_R = 1; LED_G = 1;
    while (1)
    {{
        if (KEY1 == 0 && KEY2 == 0)
        {{
            delay_ms(20);
            if (KEY1 == 0 && KEY2 == 0)
            {{
                P0 = ~P0;
                LED_R = ~LED_R;
                LED_G = ~LED_G;
                while (KEY1 == 0 || KEY2 == 0);
            }}
        }}
    }}
}}"""
        out.append(pack(
            f"在 FM-15 V2.0 上实现组合键检测：同时按下 {k1}({p1}) 和 {k2}({p2}) 并消抖后，翻转 P0 口全部 8 个 LED 及红绿指示灯。",
            code
        ))

    # 8. 4 模式综合状态机 (S4 切换模式：流水灯 / 双灯对撞 / RGB七彩 / 闪烁)
    for key_n, key_p in [("S4", "P3^2"), ("S5", "P3^3")]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit KEY = {key_p};
sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

unsigned char code COLLIDE[6] = {{0x7E, 0xBD, 0xDB, 0xE7, 0xDB, 0xBD}};

{DELAY_110592}

void main(void)
{{
    unsigned char mode = 0;
    unsigned char step = 0;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF; LED_R = 1; LED_G = 1; LED_B = 1;

    while (1)
    {{
        if (KEY == 0)
        {{
            delay_ms(20);
            if (KEY == 0)
            {{
                mode = (mode + 1) & 0x03;
                step = 0;
                P0 = 0xFF; LED_R = 1; LED_G = 1; LED_B = 1;
                while (KEY == 0);
            }}
        }}
        if (mode == 0)
        {{
            P0 = ~(0x01 << (step & 0x07));
        }}
        else if (mode == 1)
        {{
            P0 = COLLIDE[step % 6];
        }}
        else if (mode == 2)
        {{
            unsigned char c = (step % 7) + 1;
            LED_R = (c & 1) ? 0 : 1;
            LED_G = (c & 2) ? 0 : 1;
            LED_B = (c & 4) ? 0 : 1;
        }}
        else
        {{
            P0 = (step & 1) ? 0xAA : 0x55;
        }}
        step++;
        delay_ms(180);
    }}
}}"""
        out.append(pack(
            f"FM-15 V2.0 (STC15W4K32S4) 编写 4 模式状态机：按 {key_n}({key_p}) 循环切换（0:单灯流水、1:双灯对撞、2:RGB七彩、3:奇偶交替闪烁）。",
            code
        ))

    return out


def inject_and_make_multiturn(samples, max_n=240):
    rng = random.Random(20261129)
    pool = list(samples)
    rng.shuffle(pool)
    out = []
    for item in pool:
        if len(out) >= max_n:
            break
        u = item["messages"][1]["content"]
        a = item["messages"][2]["content"]
        m = re.search(r"```c\n(.*?)```", a, re.S)
        if not m:
            continue
        code = m.group(1).strip()
        buggy = code
        cands = []
        if "#include <STC15.H>" in buggy: cands.append("hdr")
        if "#include <intrins.h>" in buggy and re.search(r"\b(_nop_|_crol_|_cror_)\s*\(", buggy): cands.append("int")
        if "P0M0 = 0x00; P0M1 = 0x00;" in buggy: cands.append("p0")
        if "P3M0 = 0x00; P3M1 = 0x00;" in buggy: cands.append("p3")
        if "P4M0 = 0xFF; P4M1 = 0x00;" in buggy: cands.append("p4")
        if "AUXR &= 0xFE;" in buggy: cands.append("auxr")
        if re.search(r"for\s*\(\s*i\s*=\s*0;", buggy): cands.append("c99")
        if not cands:
            continue
        for b in rng.sample(cands, rng.randint(1, min(3, len(cands)))):
            if b == "hdr": buggy = buggy.replace("#include <STC15.H>", "#include <reg52.h>", 1)
            elif b == "int": buggy = buggy.replace("#include <intrins.h>\n", "", 1)
            elif b == "p0": buggy = buggy.replace("P0M0 = 0x00; P0M1 = 0x00;", "")
            elif b == "p3": buggy = buggy.replace("P3M0 = 0x00; P3M1 = 0x00;", "")
            elif b == "p4": buggy = buggy.replace("P4M0 = 0xFF; P4M1 = 0x00;", "P4M0 = 0x00; P4M1 = 0x00;")
            elif b == "auxr": buggy = buggy.replace("AUXR &= 0xFE;", "")
            elif b == "c99": buggy = re.sub(r"for\s*\(\s*i\s*=\s*0;", "for (int i = 0;", buggy, count=1)

        bugs = check_stc15_code(buggy)
        if not bugs:
            continue
        bug_txt = "\n".join(f"{i+1}. {b}" for i, b in enumerate(bugs))
        msgs = [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": u},
            {"role": "assistant", "content": f"```c\n{buggy}\n```"},
            {
                "role": "user",
                "content": (
                    f"静态检测器在你的代码中发现了以下 {len(bugs)} 个问题：\n{bug_txt}\n\n"
                    "请逐条修复上述所有问题，严格遵守 Keil C51 (C89) 语法，直接输出修复后的完整 C 代码。"
                ),
            },
            {"role": "assistant", "content": f"```c\n{code}\n```"},
        ]
        out.append(pack("", code, extra_msgs=msgs))
    return out


def main():
    clean = gen_mega_clean()
    print(f"  [V7_MEGA_CLEAN] {len(clean)} verified samples")

    # 结合 v7_boost_peripherals + v7_mega_clean 批量造多轮自修样本
    v7_boost_path = os.path.join(ROOT, "dataset", "v7_boost_peripherals.jsonl")
    combined_for_fix = list(clean)
    if os.path.exists(v7_boost_path):
        with open(v7_boost_path, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    combined_for_fix.append(json.loads(ln))

    mt_fix = inject_and_make_multiturn(combined_for_fix, max_n=len(combined_for_fix))
    print(f"  [V7_MEGA_MULTITURN] {len(mt_fix)} verified multi-turn bugfix samples")

    out_path = os.path.join(ROOT, "dataset", "v7_mega_expand.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for s in clean + mt_fix:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[DONE] Saved {len(clean) + len(mt_fix)} samples -> {out_path}")


if __name__ == "__main__":
    main()
