# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) 千条级全外设组合 + 自动注 Bug 多轮自修数据工厂 (v6)
覆盖：
  A. 8位LED花样流水灯/跑马灯/对撞/二进制计数/呼吸灯
  B. RGB全彩三色灯 (P3^5绿, P3^6红, P3^7蓝)
  C. 4独立按键 (S2=P3^0, S3=P3^1, S4=P3^2, S5=P3^3) 单击/长短按/组合键/计数
  D. 外部中断 (INT0 interrupt 0, INT1 interrupt 2, 双外部中断组合, 优先级)
  E. 定时器与计数器 (T0/T1/T2, 12T/1T, 双定时器, 软PWM, T1外部脉冲计数 & 门控计数0xC0/0xD0)
  F. 4位共阳数码管 (P2段选, P4^1/2/4/5推挽位选, 静态/动态/小数点/跑马/秒表/倒计时/计数器)
  G. 串口1 (T1 AUXR&=0xFE 与 T2 AUXR|=0x01, 多波特率, 回显, 字符串, 命令解析控制外设)
  H. STC15 片内进阶外设 (10位ADC, IAP/EEPROM掉电存储, PCA/PWM硬件调光, 看门狗WDT, 4x4矩阵键盘)
  I. 多外设综合系统 (MM.SS电子钟+串口校准, 交通灯+数码管倒计时+紧急中断, 状态机)
  J. 自动注 Bug + 真实 stc15_checker 诊断 -> 批量生成 350+ 条多轮自修与单轮纠错样本

所有输出样本必须通过 check_stc15_code(code) == [] 零缺陷验收！
"""
import os
import re
import sys
import json
import random
import hashlib

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "agent"))
from stc15_checker import check_stc15_code

random.seed(20261128)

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

DELAY_12000 = """void Delay1ms(void) //@12.000MHz
{
    unsigned char data i, j;
    _nop_();
    _nop_();
    i = 12;
    j = 169;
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

SEG_TABLE_DEF = "unsigned char code SEG_CODE[10] = {0xC0, 0xF9, 0xA4, 0xB0, 0x99, 0x92, 0x82, 0xF8, 0x80, 0x90};"

SEG_PINS_DEF = """sbit COM1 = P4^1;
sbit COM2 = P4^2;
sbit COM3 = P4^4;
sbit COM4 = P4^5;"""

SEG_SHOW_FUNC = """void Display4(unsigned int num)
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

PROMPT_PREFIXES = [
    "基于 FM-15 V2.0 (STC15W4K32S4)，请编写完整 Keil C51 程序：",
    "请用 Keil C51 (#include <STC15.H>) 为 FM-15 V2.0 学习板实现：",
    "在 STC15W4K32S4 单片机上编写完整代码：",
    "帮我写一个 FM-15 V2.0 (STC15W4K32S4) 的 C51 程序：",
]


def make_sample(prompt, code, extra_msgs=None):
    bugs = check_stc15_code(code)
    if bugs:
        raise ValueError(f"Generated code failed checker: {bugs}\nPrompt: {prompt}\nCode:\n{code[:300]}")
    if extra_msgs is not None:
        return {"messages": extra_msgs}
    return {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```c\n{code.strip()}\n```"},
        ]
    }


def delay_block(fosc):
    return DELAY_110592 if fosc == "11.0592MHz" else DELAY_12000


# =====================================================================
# A. 8位 LED 流水灯 / 跑马灯 / 花样灯 (~130 条)
# =====================================================================
def gen_led_patterns():
    out = []
    # 1. 单灯左移/右移/往返 (_crol_ / 位移)
    for fosc in ["11.0592MHz", "12.000MHz"]:
        for ms in [80, 150, 200, 300, 500]:
            for mode in ["left", "right", "pingpong", "crol", "cror"]:
                if mode == "left":
                    desc = f"(@{fosc}) 实现 P0 口 8 个 LED(D0~D7 低电平亮)从 D0 到 D7 循环左移流水灯，间隔 {ms}ms，不要数码管代码。"
                    loop = f"""        for (i = 0; i < 8; i++)
        {{
            P0 = ~(0x01 << i);
            delay_ms({ms});
        }}"""
                elif mode == "right":
                    desc = f"(@{fosc}) 实现 P0 口 8 个 LED 从 D7 到 D0 循环右移流水灯，间隔 {ms}ms（仅用 LED）。"
                    loop = f"""        for (i = 0; i < 8; i++)
        {{
            P0 = ~(0x80 >> i);
            delay_ms({ms});
        }}"""
                elif mode == "pingpong":
                    desc = f"(@{fosc}) 实现 P0 口 8 个 LED(D0~D7) 往返跑马灯（先从左向右再从右向左），每次延时 {ms}ms，无需数码管。"
                    loop = f"""        for (i = 0; i < 8; i++)
        {{
            P0 = ~(0x01 << i);
            delay_ms({ms});
        }}
        for (i = 6; i > 0; i--)
        {{
            P0 = ~(0x01 << i);
            delay_ms({ms});
        }}"""
                elif mode == "crol":
                    desc = f"(@{fosc}) 使用 intrins.h 的 _crol_ 函数实现 P0 口 8 位 LED 循环左移跑马灯，延时 {ms}ms。"
                    loop = f"""        P0 = dat;
        delay_ms({ms});
        dat = _crol_(dat, 1);"""
                else:
                    desc = f"(@{fosc}) 使用 _cror_ 函数实现 P0 口 8 位 LED 循环右移跑马灯，延时 {ms}ms。"
                    loop = f"""        P0 = dat;
        delay_ms({ms});
        dat = _cror_(dat, 1);"""

                var_decl = "    unsigned char i;\n" if mode in ["left", "right", "pingpong"] else "    unsigned char dat = 0xFE;\n"
                code = f"""#include <STC15.H>
#include <intrins.h>

{delay_block(fosc)}

void main(void)
{{
{var_decl}    P0M0 = 0x00; P0M1 = 0x00;
    P0 = 0xFF;
    while (1)
    {{
{loop}
    }}
}}"""
                out.append(make_sample(random.choice(PROMPT_PREFIXES) + desc, code))

    # 2. 花式跑马灯：双灯对撞、中间向两边扩散、2灯/3灯连亮、奇偶交替、二进制递增/递减、渐亮填充
    patterns = [
        (
            "双灯从两端向中间聚拢再向两端散开的跑马灯效果（不要数码管）",
            "unsigned char code PAT[] = {0x7E, 0xBD, 0xDB, 0xE7, 0xDB, 0xBD};",
            6,
        ),
        (
            "双灯从中间(D3/D4)向两端(D0/D7)扩散再聚拢的对称跑马灯",
            "unsigned char code PAT[] = {0xE7, 0xDB, 0xBD, 0x7E, 0xBD, 0xDB};",
            6,
        ),
        (
            "相邻 2 个 LED 同时点亮并循环左移的跑马灯",
            "unsigned char code PAT[] = {0xFC, 0xF9, 0xF3, 0xE7, 0xCF, 0x9F, 0x3F, 0x7E};",
            8,
        ),
        (
            "连续 3 个 LED 点亮并循环移动的跑马灯",
            "unsigned char code PAT[] = {0xF8, 0xF1, 0xE3, 0xC7, 0x8F, 0x1F, 0x3E, 0x7C};",
            8,
        ),
        (
            "8 位 LED 奇数灯(D1/D3/D5/D7)与偶数灯(D0/D2/D4/D6)交替闪烁",
            "unsigned char code PAT[] = {0xAA, 0x55};",
            2,
        ),
        (
            "8 位 LED 逐个点亮直到全亮、再逐个熄灭的进度条流水灯",
            "unsigned char code PAT[] = {0xFE, 0xFC, 0xF8, 0xF0, 0xE0, 0xC0, 0x80, 0x00, 0x80, 0xC0, 0xE0, 0xF0, 0xF8, 0xFC, 0xFE, 0xFF};",
            16,
        ),
        (
            "高 4 位 LED 与低 4 位 LED 交替闪烁（P0^0~P0^3 与 P0^4~P0^7）",
            "unsigned char code PAT[] = {0xF0, 0x0F};",
            2,
        ),
        (
            "8 位 LED 交替闪烁 3 次后全亮再全灭的告警灯花样",
            "unsigned char code PAT[] = {0xAA, 0x55, 0xAA, 0x55, 0xAA, 0x55, 0x00, 0xFF};",
            8,
        ),
    ]
    for desc_base, tbl, length in patterns:
        for ms in [120, 200, 350]:
            code = f"""#include <STC15.H>
#include <intrins.h>

{tbl}

{DELAY_110592}

void main(void)
{{
    unsigned char i;
    P0M0 = 0x00; P0M1 = 0x00;
    P0 = 0xFF;
    while (1)
    {{
        for (i = 0; i < {length}; i++)
        {{
            P0 = PAT[i];
            delay_ms({ms});
        }}
    }}
}}"""
            out.append(make_sample(f"在 FM-15 V2.0 (STC15W4K32S4) 上用 P0 口 8 个 LED 实现{desc_base}，间隔 {ms}ms。", code))

    # 3. 8位 LED 二进制递增/递减计数 & 软件 PWM 呼吸灯
    for direction, op in [("递增(0~255)", "cnt++"), ("递减(255~0)", "cnt--")]:
        for ms in [100, 250, 500]:
            code = f"""#include <STC15.H>
#include <intrins.h>

{DELAY_110592}

void main(void)
{{
    unsigned char cnt = 0;
    P0M0 = 0x00; P0M1 = 0x00;
    while (1)
    {{
        P0 = ~cnt;
        {op};
        delay_ms({ms});
    }}
}}"""
            out.append(make_sample(f"FM-15 V2.0 (STC15W4K32S4) 用 P0 口 8 个 LED 显示 8 位二进制{direction}计数，每 {ms}ms 变化一次。", code))

    for led_idx in [0, 3, 7]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED = P0^{led_idx};

void DelayUs(unsigned int t)
{{
    while (t--);
}}

void main(void)
{{
    unsigned char duty;
    unsigned char cycle;
    P0M0 = 0x00; P0M1 = 0x00;
    P0 = 0xFF;
    while (1)
    {{
        for (duty = 1; duty < 100; duty++)
        {{
            for (cycle = 0; cycle < 4; cycle++)
            {{
                LED = 0; DelayUs(duty * 10);
                LED = 1; DelayUs((100 - duty) * 10);
            }}
        }}
        for (duty = 99; duty > 1; duty--)
        {{
            for (cycle = 0; cycle < 4; cycle++)
            {{
                LED = 0; DelayUs(duty * 10);
                LED = 1; DelayUs((100 - duty) * 10);
            }}
        }}
    }}
}}"""
        out.append(make_sample(f"基于 FM-15 V2.0 (STC15W4K32S4)，用软件 PWM 实现 LED{led_idx} (P0^{led_idx}) 渐亮渐暗的呼吸灯效果。", code))

    return out


# =====================================================================
# B. RGB 全彩三色灯 (P3^5绿, P3^6红, P3^7蓝) (~75 条)
# =====================================================================
def gen_rgb_programs():
    out = []
    # 1. 自动 7 色循环
    for ms in [300, 500, 800, 1000]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

{DELAY_110592}

void SetRGB(unsigned char color)
{{
    LED_R = (color & 0x01) ? 0 : 1;
    LED_G = (color & 0x02) ? 0 : 1;
    LED_B = (color & 0x04) ? 0 : 1;
}}

void main(void)
{{
    unsigned char c;
    P3M0 = 0x00; P3M1 = 0x00;
    LED_R = 1; LED_G = 1; LED_B = 1;
    while (1)
    {{
        for (c = 1; c <= 7; c++)
        {{
            SetRGB(c);
            delay_ms({ms});
        }}
    }}
}}"""
        out.append(make_sample(f"在 FM-15 V2.0 (STC15W4K32S4) 上实现共阳 RGB 三色灯(绿P3^5、红P3^6、蓝P3^7)自动 7 色循环切换，每色持续 {ms}ms，不要数码管。", code))

    # 2. 按键 S2/S3/S4/S5 切换 RGB 7 色（带消抖）
    for key_name, key_pin in [("S2", "P3^0"), ("S3", "P3^1"), ("S4", "P3^2"), ("S5", "P3^3")]:
        for include_off in [False, True]:
            max_c = 8 if include_off else 7
            start_c = 0 if include_off else 1
            mode_txt = "灭+7色共8种状态" if include_off else "7种颜色循环"
            code = f"""#include <STC15.H>
#include <intrins.h>

sbit KEY   = {key_pin};
sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

{DELAY_110592}

void SetRGB(unsigned char idx)
{{
    LED_R = (idx & 0x01) ? 0 : 1;
    LED_G = (idx & 0x02) ? 0 : 1;
    LED_B = (idx & 0x04) ? 0 : 1;
}}

void main(void)
{{
    unsigned char color = {start_c};
    P3M0 = 0x00; P3M1 = 0x00;
    SetRGB(color);
    while (1)
    {{
        if (KEY == 0)
        {{
            delay_ms(20);
            if (KEY == 0)
            {{
                color++;
                if (color >= {max_c}) color = {start_c};
                SetRGB(color);
                while (KEY == 0);
                delay_ms(20);
            }}
        }}
    }}
}}"""
            out.append(make_sample(f"在 FM-15 V2.0 (STC15W4K32S4) 上，用按键 {key_name}({key_pin}) 每次按下（带消抖）切换共阳 RGB 三色灯(绿P3^5、红P3^6、蓝P3^7)的 {mode_txt}，不用数码管。", code))

    # 3. 3 个按键分别独立翻转 红/绿/蓝，第 4 个按键全灭
    code_4k_rgb = f"""#include <STC15.H>
#include <intrins.h>

sbit S2 = P3^0;
sbit S3 = P3^1;
sbit S4 = P3^2;
sbit S5 = P3^3;
sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

{DELAY_110592}

void main(void)
{{
    P3M0 = 0x00; P3M1 = 0x00;
    LED_R = 1; LED_G = 1; LED_B = 1;
    while (1)
    {{
        if (S2 == 0) {{ delay_ms(20); if (S2 == 0) {{ LED_R = ~LED_R; while (S2 == 0); }} }}
        if (S3 == 0) {{ delay_ms(20); if (S3 == 0) {{ LED_G = ~LED_G; while (S3 == 0); }} }}
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ LED_B = ~LED_B; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ LED_R = 1; LED_G = 1; LED_B = 1; while (S5 == 0); }} }}
    }}
}}"""
    out.append(make_sample("FM-15 V2.0 上使用 S2(P3^0)翻转红灯(P3^6)、S3(P3^1)翻转绿灯(P3^5)、S4(P3^2)翻转蓝灯(P3^7)、S5(P3^3)全部熄灭，带按键消抖。", code_4k_rgb))

    # 4. RGB 模拟红绿黄交通灯
    for g_s, y_s, r_s in [(5, 2, 5), (10, 3, 10), (3, 1, 3)]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

{DELAY_110592}

void main(void)
{{
    P3M0 = 0x00; P3M1 = 0x00;
    LED_B = 1;
    while (1)
    {{
        /* 绿灯 */
        LED_R = 1; LED_G = 0; delay_ms({g_s * 1000});
        /* 黄灯(红+绿) */
        LED_R = 0; LED_G = 0; delay_ms({y_s * 1000});
        /* 红灯 */
        LED_R = 0; LED_G = 1; delay_ms({r_s * 1000});
    }}
}}"""
        out.append(make_sample(f"用 FM-15 V2.0 的 RGB 三色灯(绿P3^5、红P3^6、蓝P3^7)模拟红绿灯：绿灯 {g_s} 秒、黄灯(红+绿) {y_s} 秒、红灯 {r_s} 秒循环。", code))

    return out


# =====================================================================
# C. 4 独立按键 (S2=P3^0, S3=P3^1, S4=P3^2, S5=P3^3) (~100 条)
# =====================================================================
def gen_key_programs():
    out = []
    # 1. 4按键独立控制 P0 LED 各种组合
    combos = [
        ("S2全亮、S3全灭、S4奇数灯亮、S5偶数灯亮", "P0 = 0x00;", "P0 = 0xFF;", "P0 = 0xAA;", "P0 = 0x55;"),
        ("S2高4位亮、S3低4位亮、S4全部翻转、S5全灭", "P0 = 0x0F;", "P0 = 0xF0;", "P0 = ~P0;", "P0 = 0xFF;"),
        ("S2流水灯左移一步、S3流水灯右移一步、S4全亮、S5复位LED0亮", "val = _crol_(val, 1); P0 = val;", "val = _cror_(val, 1); P0 = val;", "P0 = 0x00;", "val = 0xFE; P0 = val;"),
        ("S2计数值加1、S3计数值减1、S4计数值加10、S5清零（二进制显示在P0口LED）", "cnt++; P0 = ~cnt;", "cnt--; P0 = ~cnt;", "cnt += 10; P0 = ~cnt;", "cnt = 0; P0 = ~cnt;"),
    ]
    for desc, a2, a3, a4, a5 in combos:
        extra_var = ""
        if "val" in a2:
            extra_var = "    unsigned char val = 0xFE;\n"
        elif "cnt" in a2:
            extra_var = "    unsigned char cnt = 0;\n"
        for prefix in PROMPT_PREFIXES[:3]:
            code = f"""#include <STC15.H>
#include <intrins.h>

sbit S2 = P3^0;
sbit S3 = P3^1;
sbit S4 = P3^2;
sbit S5 = P3^3;

{DELAY_110592}

void main(void)
{{
{extra_var}    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    while (1)
    {{
        if (S2 == 0) {{ delay_ms(20); if (S2 == 0) {{ {a2} while (S2 == 0); }} }}
        if (S3 == 0) {{ delay_ms(20); if (S3 == 0) {{ {a3} while (S3 == 0); }} }}
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ {a4} while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ {a5} while (S5 == 0); }} }}
    }}
}}"""
            out.append(make_sample(f"{prefix}使用 4 个独立按键 S2(P3^0)/S3(P3^1)/S4(P3^2)/S5(P3^3) 控制 P0 口 LED：{desc}，带软件消抖（不要数码管）。", code))

    # 2. 按键长按/短按区分控制 LED
    for key_name, key_pin in [("S2", "P3^0"), ("S3", "P3^1"), ("S4", "P3^2"), ("S5", "P3^3")]:
        for l1, l2 in [(0, 1), (2, 3), (6, 7)]:
            for hold_ms in [1000, 1500, 2000]:
                ticks = hold_ms // 10
                code = f"""#include <STC15.H>
#include <intrins.h>

sbit KEY  = {key_pin};
sbit LEDA = P0^{l1};
sbit LEDB = P0^{l2};

{DELAY_110592}

void main(void)
{{
    unsigned int hold_cnt;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    while (1)
    {{
        if (KEY == 0)
        {{
            delay_ms(20);
            if (KEY == 0)
            {{
                hold_cnt = 0;
                while (KEY == 0 && hold_cnt < {ticks})
                {{
                    delay_ms(10);
                    hold_cnt++;
                }}
                if (hold_cnt >= {ticks})
                {{
                    LEDB = ~LEDB;
                    while (KEY == 0);
                }}
                else
                {{
                    LEDA = ~LEDA;
                }}
                delay_ms(20);
            }}
        }}
    }}
}}"""
                out.append(make_sample(
                    f"使用 FM-15 V2.0 的按键 {key_name}({key_pin}) 控制 LED{l1}(P0^{l1}) 和 LED{l2}(P0^{l2})：短按切换 LED{l1}，长按超过 {hold_ms}ms 切换 LED{l2}。",
                    code
                ))

    # 3. 按键控制流水灯启停与方向/速度
    for speed_fast, speed_slow in [(80, 300), (100, 400), (150, 500)]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit S2 = P3^0;
sbit S3 = P3^1;
sbit S4 = P3^2;
sbit S5 = P3^3;

{DELAY_110592}

void main(void)
{{
    unsigned char val = 0xFE;
    bit running = 1;
    bit dir = 0;
    unsigned int spd = {speed_slow};
    unsigned int t;

    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = val;
    while (1)
    {{
        if (S2 == 0) {{ delay_ms(20); if (S2 == 0) {{ running = ~running; while (S2 == 0); }} }}
        if (S3 == 0) {{ delay_ms(20); if (S3 == 0) {{ dir = ~dir; while (S3 == 0); }} }}
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ spd = {speed_fast}; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ spd = {speed_slow}; while (S5 == 0); }} }}

        if (running)
        {{
            val = dir ? _cror_(val, 1) : _crol_(val, 1);
            P0 = val;
            for (t = 0; t < spd; t += 10)
            {{
                delay_ms(10);
                if (S2 == 0 || S3 == 0 || S4 == 0 || S5 == 0) break;
            }}
        }}
    }}
}}"""
        out.append(make_sample(
            f"FM-15 V2.0 上实现按键控制跑马灯：S2(P3^0)启停、S3(P3^1)换向、S4(P3^2)加速({speed_fast}ms)、S5(P3^3)减速({speed_slow}ms)。",
            code
        ))

    return out


# =====================================================================
# D. 外部中断 (INT0 interrupt 0, INT1 interrupt 2, 双中断) (~90 条)
# =====================================================================
def gen_exti_programs():
    out = []
    # 1. 双外部中断 INT0/INT1 控制 RGB / LED 组合
    dual_cases = [
        ("翻转红灯(P3^6)", "翻转蓝灯(P3^7)", "sbit LED_R = P3^6;\nsbit LED_B = P3^7;", "LED_R = 1; LED_B = 1;", "LED_R = ~LED_R;", "LED_B = ~LED_B;", False),
        ("翻转绿灯(P3^5)", "翻转红灯(P3^6)", "sbit LED_G = P3^5;\nsbit LED_R = P3^6;", "LED_G = 1; LED_R = 1;", "LED_G = ~LED_G;", "LED_R = ~LED_R;", False),
        ("翻转绿灯(P3^5)", "翻转蓝灯(P3^7)", "sbit LED_G = P3^5;\nsbit LED_B = P3^7;", "LED_G = 1; LED_B = 1;", "LED_G = ~LED_G;", "LED_B = ~LED_B;", False),
        ("翻转LED0(P0^0)", "翻转LED7(P0^7)", "sbit LED0 = P0^0;\nsbit LED7 = P0^7;", "P0 = 0xFF;", "LED0 = ~LED0;", "LED7 = ~LED7;", True),
        ("点亮全部LED(P0=0x00)", "熄灭全部LED(P0=0xFF)", "", "P0 = 0xFF;", "P0 = 0x00;", "P0 = 0xFF;", True),
        ("让P0口LED二进制计数加1", "让P0口LED二进制计数减1", "volatile unsigned char cnt = 0;", "P0 = 0xFF;", "cnt++; P0 = ~cnt;", "cnt--; P0 = ~cnt;", True),
        ("使流水灯左移一步", "使流水灯右移一步", "volatile unsigned char val = 0xFE;", "P0 = val;", "val = _crol_(val, 1); P0 = val;", "val = _cror_(val, 1); P0 = val;", True),
    ]
    for a0_txt, a1_txt, decls, init_extra, isr0_body, isr1_body, uses_p0 in dual_cases:
        for trig_txt, it_val in [("下降沿触发", 1), ("低电平触发", 0)]:
            for prio_txt, prio_line in [("", ""), ("，且设置 INT0 为高优先级", "    PX0 = 1;\n    PX1 = 0;\n")]:
                p0_init = "    P0M0 = 0x00; P0M1 = 0x00;\n" if uses_p0 else ""
                inc_intrins = "#include <intrins.h>\n" if "_crol_" in isr0_body else ""
                code = f"""#include <STC15.H>
{inc_intrins}
{decls}

void main(void)
{{
{p0_init}    P3M0 = 0x00; P3M1 = 0x00;
    {init_extra}

    IT0 = {it_val};
    IE0 = 0;
    EX0 = 1;

    IT1 = {it_val};
    IE1 = 0;
    EX1 = 1;
{prio_line}    EA = 1;

    while (1)
    {{
    }}
}}

void Int0_Isr(void) interrupt 0
{{
    {isr0_body}
}}

void Int1_Isr(void) interrupt 2
{{
    {isr1_body}
}}"""
                out.append(make_sample(
                    f"使用 STC15W4K32S4 外部中断 0 (S4, P3^2, {trig_txt}) {a0_txt}，外部中断 1 (S5, P3^3, {trig_txt}) {a1_txt}{prio_txt}。请写出完整程序。",
                    code
                ))

    # 2. 单外部中断 INT0 / INT1 控制流水灯启停/换向
    for int_no, pin, isr_no, ex_reg, it_reg, ie_reg in [
        ("INT0", "S4/P3^2", 0, "EX0", "IT0", "IE0"),
        ("INT1", "S5/P3^3", 2, "EX1", "IT1", "IE1"),
    ]:
        for action_desc, var_init, isr_op, loop_cond in [
            ("控制 P0 口 8 位流水灯暂停/继续", "volatile bit run_flag = 1;", "run_flag = ~run_flag;", "if (run_flag) { val = _crol_(val, 1); P0 = val; }"),
            ("切换 P0 口 8 位流水灯左移/右移方向", "volatile bit dir_flag = 0;", "dir_flag = ~dir_flag;", "val = dir_flag ? _cror_(val, 1) : _crol_(val, 1); P0 = val;"),
        ]:
            code = f"""#include <STC15.H>
#include <intrins.h>

{var_init}

{DELAY_110592}

void main(void)
{{
    unsigned char val = 0xFE;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = val;

    {it_reg} = 1;
    {ie_reg} = 0;
    {ex_reg} = 1;
    EA = 1;

    while (1)
    {{
        {loop_cond}
        delay_ms(200);
    }}
}}

void Exti_Isr(void) interrupt {isr_no}
{{
    {isr_op}
}}"""
            out.append(make_sample(f"FM-15 V2.0 (STC15W4K32S4) 使用外部中断 {int_no} ({pin}, 下降沿触发) {action_desc}。", code))

    return out


# =====================================================================
# E. 定时器与计数器 (T0/T1/T2, 12T/1T, T1 门控计数 0xC0/0xD0) (~120 条)
# =====================================================================
def gen_timer_programs():
    out = []
    # 1. T0 12T 50ms 精确定时 (11.0592MHz: 46080 -> 0x4C00; 12MHz: 50000 -> 0x3CB0)
    for fosc, th, tl in [("11.0592MHz", "0x4C", "0x00"), ("12.000MHz", "0x3C", "0xB0")]:
        for sec_txt, cnt_max in [("0.5秒", 10), ("1秒", 20), ("2秒", 40)]:
            for target_txt, action in [
                ("P0 口 8 个 LED 整体翻转一次", "P0 = ~P0;"),
                ("LED0(P0^0) 闪烁一次", "P0 ^= 0x01;"),
                ("P0 口 8 个 LED 循环左移一位", "val = _crol_(val, 1); P0 = val;"),
                ("红灯(P3^6) 闪烁一次", "P3 ^= 0x40;"),
            ]:
                uses_crol = "_crol_" in action
                inc = "#include <intrins.h>\n" if uses_crol else ""
                extra_g = "unsigned char val = 0xFE;\n" if uses_crol else ""
                p3_init = "    P3M0 = 0x00; P3M1 = 0x00;\n" if "P3" in action else ""
                p0_init = "    P0M0 = 0x00; P0M1 = 0x00;\n    P0 = 0xFE;\n" if uses_crol else ("    P0M0 = 0x00; P0M1 = 0x00;\n    P0 = 0xFF;\n" if "P0" in action else "")
                code = f"""#include <STC15.H>
{inc}
unsigned char t0_cnt = 0;
{extra_g}
void Timer0_Init(void)
{{
    AUXR &= 0x7F;          // T0 为 12T 模式
    TMOD &= 0xF0;          // T0 16位自动重装(模式0)
    TH0 = {th};
    TL0 = {tl};
    TF0 = 0;
    TR0 = 1;
    ET0 = 1;
}}

void main(void)
{{
{p0_init}{p3_init}    Timer0_Init();
    EA = 1;
    while (1)
    {{
    }}
}}

void Timer0_Isr(void) interrupt 1
{{
    TH0 = {th};
    TL0 = {tl};
    t0_cnt++;
    if (t0_cnt >= {cnt_max})
    {{
        t0_cnt = 0;
        {action}
    }}
}}"""
                out.append(make_sample(
                    f"基于 FM-15 V2.0 (STC15W4K32S4, {fosc})，用定时器 T0（12T 模式，50ms 中断一次）实现每隔 {sec_txt} {target_txt}（不要数码管）。",
                    code
                ))

    # 2. T0 + T1 双定时器同时驱动不同频率 LED
    for c0, c1 in [(5, 20), (10, 30), (4, 15)]:
        code = f"""#include <STC15.H>

sbit LED0 = P0^0;
sbit LED1 = P0^1;
unsigned char cnt0 = 0;
unsigned char cnt1 = 0;

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P0 = 0xFF;

    AUXR &= 0x7F;
    AUXR &= 0xBF;
    TMOD = 0x00;
    TH0 = 0x4C; TL0 = 0x00;
    TH1 = 0x4C; TL1 = 0x00;
    ET0 = 1; TR0 = 1;
    ET1 = 1; TR1 = 1;
    EA = 1;

    while (1)
    {{
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0x4C; TL0 = 0x00;
    if (++cnt0 >= {c0}) {{ cnt0 = 0; LED0 = ~LED0; }}
}}

void T1_Isr(void) interrupt 3
{{
    TH1 = 0x4C; TL1 = 0x00;
    if (++cnt1 >= {c1}) {{ cnt1 = 0; LED1 = ~LED1; }}
}}"""
        out.append(make_sample(
            f"在 FM-15 V2.0 (@11.0592MHz) 上同时使用 T0 和 T1（均为 50ms 中断）：LED0(P0^0) 每 {c0*50}ms 翻转，LED1(P0^1) 每 {c1*50}ms 翻转。",
            code
        ))

    # 3. T1 外部脉冲计数 & T1 门控外部计数 (TMOD 0xC0 / 0xD0 / 0x50) + 数码管显示
    t1_modes = [
        ("0xC0", "外部脉冲计数+门控模式（TMOD 高四位 0xC0，即 GATE1=1, C/T1=1, M1=0, M0=0）"),
        ("0xD0", "16位不自动重装门控外部脉冲计数模式（TMOD = 0xD0，即 GATE1=1, C/T1=1, M1=0, M0=1）"),
        ("0x50", "16位外部脉冲计数模式（TMOD = 0x50，即 GATE1=0, C/T1=1, M1=0, M0=1）"),
    ]
    for tmod_hex, mode_desc in t1_modes:
        for with_reset in [False, True]:
            reset_txt = "，并支持按 S4(P3^2) 清零计数值" if with_reset else ""
            reset_decl = "sbit S4 = P3^2;\n" if with_reset else ""
            p3_init = "    P3M0 = 0x00; P3M1 = 0x00;\n" if with_reset else ""
            reset_chk = """        if (S4 == 0)
        {
            delay_ms(20);
            if (S4 == 0)
            {
                TR1 = 0; TH1 = 0; TL1 = 0; TR1 = 1;
                while (S4 == 0);
            }
        }
""" if with_reset else ""
            code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{reset_decl}{SEG_TABLE_DEF}

{DELAY_110592}

{SEG_SHOW_FUNC}

void main(void)
{{
    unsigned int pulse_cnt;
    P2M0 = 0x00; P2M1 = 0x00;
{p3_init}    P4M0 = 0xFF; P4M1 = 0x00;

    TMOD = (TMOD & 0x0F) | {tmod_hex};
    TH1 = 0x00;
    TL1 = 0x00;
    TR1 = 1;

    while (1)
    {{
        pulse_cnt = ((unsigned int)TH1 << 8) | TL1;
        Display4(pulse_cnt % 10000);
{reset_chk}    }}
}}"""
            out.append(make_sample(
                f"使用 STC15W4K32S4 定时器 T1 工作在{mode_desc}，统计外部脉冲数并在 FM-15 4 位共阳数码管上实时显示{reset_txt}。",
                code
            ))

    # 4. T0 定时器产生可调占空比 PWM 驱动 LED0
    for steps in [5, 10]:
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED0 = P0^0;
sbit S4 = P3^2;
sbit S5 = P3^3;

unsigned char pwm_cnt = 0;
unsigned char pwm_duty = {steps // 2};

{DELAY_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;

    AUXR |= 0x80; // T0 1T 模式
    TMOD &= 0xF0;
    TH0 = 0xFB; TL0 = 0xAE; // ~100us @11.0592MHz
    ET0 = 1; TR0 = 1; EA = 1;

    while (1)
    {{
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ if (pwm_duty < {steps}) pwm_duty++; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ if (pwm_duty > 0) pwm_duty--; while (S5 == 0); }} }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    pwm_cnt++;
    if (pwm_cnt >= {steps}) pwm_cnt = 0;
    LED0 = (pwm_cnt < pwm_duty) ? 0 : 1;
}}"""
        out.append(make_sample(
            f"在 FM-15 V2.0 上用 T0 定时中断产生 {steps} 级可调占空比 PWM 调节 LED0(P0^0) 亮度，S4(P3^2)增亮、S5(P3^3)减暗。",
            code
        ))

    return out


# =====================================================================
# F. 4 位共阳数码管 (P2段选, P4^1/2/4/5推挽位选) (~120 条)
# =====================================================================
def gen_seg_programs():
    out = []
    # 1. 稳定显示任意 4 位数字
    for num in [1234, 2026, 5151, 8888, 1024, 9876, 4321, 5678]:
        code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

{DELAY_110592}

{SEG_SHOW_FUNC}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        Display4({num});
    }}
}}"""
        out.append(make_sample(
            f"编写 FM-15 V2.0 (STC15W4K32S4) 4位共阳数码管动态扫描程序，稳定显示数字 {num}。段选 P2，位选 COM1=P4^1, COM2=P4^2, COM3=P4^4, COM4=P4^5。",
            code
        ))

    # 2. 带小数点显示 (如 12.34, 36.50, 03.14)
    for num_str, d0, d1, d2, d3, dp_pos in [
        ("12.34", 1, 2, 3, 4, 2),
        ("03.14", 0, 3, 1, 4, 2),
        ("36.50", 3, 6, 5, 0, 2),
        ("9.876", 9, 8, 7, 6, 1),
    ]:
        p1 = " & 0x7F" if dp_pos == 1 else ""
        p2 = " & 0x7F" if dp_pos == 2 else ""
        code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

{DELAY_110592}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[{d0}]{p1}; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[{d1}]{p2}; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[{d2}]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[{d3}]; delay_ms(2);
        P2 = 0xFF; COM4 = 1;
    }}
}}"""
        out.append(make_sample(f"FM-15 V2.0 4位共阳数码管动态显示带小数点的数值 {num_str}。", code))

    # 3. 倒计时器 (30s / 60s / 99s / 180s) + 按键启停复位
    for init_sec in [30, 60, 99, 120, 180]:
        code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
sbit S2 = P3^0;
sbit S4 = P3^2;
sbit S5 = P3^3;
{SEG_TABLE_DEF}

volatile unsigned int sec_left = {init_sec};
volatile unsigned char t0_ticks = 0;
volatile bit running = 1;

{DELAY_110592}

{SEG_SHOW_FUNC}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    AUXR &= 0x7F;
    TMOD &= 0xF0;
    TH0 = 0x4C; TL0 = 0x00; // 50ms @11.0592MHz
    ET0 = 1; TR0 = 1; EA = 1;

    while (1)
    {{
        Display4(sec_left);
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ running = ~running; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ sec_left = {init_sec}; running = 0; while (S5 == 0); }} }}
        if (S2 == 0) {{ delay_ms(20); if (S2 == 0) {{ if (sec_left < 9999) sec_left += 10; while (S2 == 0); }} }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0x4C; TL0 = 0x00;
    if (running && sec_left > 0)
    {{
        if (++t0_ticks >= 20)
        {{
            t0_ticks = 0;
            sec_left--;
        }}
    }}
}}"""
        out.append(make_sample(
            f"基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz)，用 T0 定时器和 4 位共阳数码管实现 {init_sec} 秒倒计时器，S4(P3^2)启停、S5(P3^3)复位、S2(P3^0)加10秒。",
            code
        ))

    # 4. 外部中断 INT0 加 1 / INT1 减 1 并在 4 位数码管显示
    for max_val in [99, 999, 9999]:
        code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

volatile unsigned int count = 0;

{DELAY_110592}

{SEG_SHOW_FUNC}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    IT0 = 1; EX0 = 1;
    IT1 = 1; EX1 = 1;
    EA = 1;

    while (1)
    {{
        Display4(count);
    }}
}}

void Int0_Isr(void) interrupt 0
{{
    if (count < {max_val}) count++;
    else count = 0;
}}

void Int1_Isr(void) interrupt 2
{{
    if (count > 0) count--;
    else count = {max_val};
}}"""
        out.append(make_sample(
            f"FM-15 V2.0 上使用外部中断 INT0(S4, P3^2) 加 1、INT1(S5, P3^3) 减 1（范围 0~{max_val}），在 4 位共阳数码管上实时动态显示。",
            code
        ))

    # 5. 数码管秒表 (00.00 ~ 99.99, 10ms 分辨率)
    code_sw = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
sbit S4 = P3^2;
sbit S5 = P3^3;
{SEG_TABLE_DEF}

volatile unsigned int cs = 0;
volatile bit running = 0;

{DELAY_110592}

void DisplayStopwatch(unsigned int val)
{{
    unsigned char d0, d1, d2, d3;
    d0 = (val / 1000) % 10;
    d1 = (val / 100) % 10;
    d2 = (val / 10) % 10;
    d3 = val % 10;
    P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[d0]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[d1] & 0x7F; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[d2]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[d3]; delay_ms(2);
    P2 = 0xFF; COM4 = 1;
}}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    AUXR &= 0x7F;
    TMOD &= 0xF0;
    TH0 = 0xDC; TL0 = 0x00; // 10ms @11.0592MHz
    ET0 = 1; TR0 = 1; EA = 1;

    while (1)
    {{
        DisplayStopwatch(cs);
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ running = ~running; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ running = 0; cs = 0; while (S5 == 0); }} }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0xDC; TL0 = 0x00;
    if (running)
    {{
        cs++;
        if (cs >= 10000) cs = 0;
    }}
}}"""
    out.append(make_sample("基于 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 编写高精度数码管秒表（SS.dd 格式，0.01秒分辨率），S4 启停、S5 清零。", code_sw))

    return out


# =====================================================================
# G. 串口 1 (T1 AUXR&=0xFE 与 T2 AUXR|=0x01, 多波特率, 协议控制) (~110 条)
# =====================================================================
def gen_uart_programs():
    out = []
    # 1. T1 作波特率发生器 (4800/9600/19200 @11.0592MHz) 收发回显 + LED指示
    t1_bauds = [
        (4800, "0xFA", "PCON &= 0x7F;"),
        (9600, "0xFD", "PCON &= 0x7F;"),
        (19200, "0xFD", "PCON |= 0x80;"),
    ]
    for baud, th1_hex, pcon_line in t1_bauds:
        for indicator_desc, led_op in [
            ("LED0(P0^0) 翻转指示收到数据", "P0 ^= 0x01;"),
            ("将收到的字节取反显示到 P0 口 8 个 LED", "P0 = ~dat;"),
            ("LED7(P0^7) 翻转指示收到数据", "P0 ^= 0x80;"),
        ]:
            code = f"""#include <STC15.H>

void Uart1_Init(void)
{{
    SCON = 0x50;               // 8位数据，可变波特率，允许接收
    {pcon_line}
    AUXR &= 0xFE;              // S1ST2=0，选择 T1 作波特率发生器
    AUXR &= 0xBF;              // T1 为 12T 模式
    TMOD = (TMOD & 0x0F) | 0x20; // T1 8位自动重装
    TH1 = {th1_hex};
    TL1 = {th1_hex};
    ET1 = 0;
    TR1 = 1;
    ES = 1;
}}

void Uart1_SendByte(unsigned char dat)
{{
    SBUF = dat;
    while (!TI);
    TI = 0;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    Uart1_Init();
    EA = 1;
    while (1)
    {{
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char dat;
    if (RI)
    {{
        RI = 0;
        dat = SBUF;
        {led_op}
        SBUF = dat;
    }}
    if (TI)
    {{
        TI = 0;
    }}
}}"""
            out.append(make_sample(
                f"编写 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 串口 1 程序：使用定时器 T1 作波特率发生器，{baud}bps，8N1，中断接收 PC 发来的字节并原样回显，同时用 {indicator_desc}（不要数码管）。",
                code
            ))

    # 2. 串口 1 命令解析控制 RGB / LED
    for baud, th1_hex in [(9600, "0xFD"), (4800, "0xFA")]:
        code_cmd = f"""#include <STC15.H>

sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;

void Uart1_Init(void)
{{
    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE;
    AUXR &= 0xBF;
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = {th1_hex};
    TL1 = {th1_hex};
    TR1 = 1;
    ES = 1;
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
    LED_R = 1; LED_G = 1; LED_B = 1;
    Uart1_Init();
    EA = 1;
    SendStr("FM-15 UART Ready\\r\\n");
    while (1)
    {{
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char cmd;
    if (RI)
    {{
        RI = 0;
        cmd = SBUF;
        if (cmd == 'R') {{ LED_R = 0; LED_G = 1; LED_B = 1; }}
        else if (cmd == 'G') {{ LED_R = 1; LED_G = 0; LED_B = 1; }}
        else if (cmd == 'B') {{ LED_R = 1; LED_G = 1; LED_B = 0; }}
        else if (cmd == 'O') {{ LED_R = 1; LED_G = 1; LED_B = 1; }}
        else if (cmd >= '0' && cmd <= '7') {{ P0 = ~(1 << (cmd - '0')); }}
        SBUF = cmd;
    }}
    if (TI) TI = 0;
}}"""
        out.append(make_sample(
            f"在 FM-15 V2.0 (@11.0592MHz) 上编写串口 1（T1, {baud}bps, 清 AUXR.0）远程控制程序：收到 'R'/'G'/'B'/'O' 控制 RGB 灯，收到 '0'~'7' 点亮对应 P0 口 LED，并回显命令字符。",
            code_cmd
        ))

    # 3. 串口 1 使用 T2 作波特率发生器 (115200 / 9600bps)
    for baud, t2h, t2l in [(115200, "0xFF", "0xE8"), (9600, "0xFE", "0xE0")]:
        code_t2 = f"""#include <STC15.H>

void Uart1_T2_Init(void)
{{
    SCON = 0x50;
    AUXR |= 0x01; // S1ST2=1，选择 T2 作串口1波特率发生器
    AUXR |= 0x04; // T2 为 1T 模式
    T2H = {t2h};
    T2L = {t2l};
    AUXR |= 0x10; // 启动 T2
    ES = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    Uart1_T2_Init();
    EA = 1;
    while (1)
    {{
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char ch;
    if (RI)
    {{
        RI = 0;
        ch = SBUF;
        P0 = ~ch;
        SBUF = ch;
    }}
    if (TI) TI = 0;
}}"""
        out.append(make_sample(
            f"基于 STC15W4K32S4 (@11.0592MHz)，使用定时器 T2（1T 模式）作串口 1 波特率发生器实现 {baud}bps 收发回显，并将接收字节取反显示到 P0 口 LED。",
            code_t2
        ))

    return out


# =====================================================================
# H. STC15 进阶片内外设 (ADC / IAP EEPROM / PCA PWM / WDT / 4x4 矩阵键盘)
# =====================================================================
def gen_stc15_advanced():
    out = []
    # 1. STC15 10位 ADC 采集 P1.x 并在数码管显示 / 串口发送
    for ch in [0, 1, 2, 5]:
        code_adc = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

{DELAY_110592}

{SEG_SHOW_FUNC}

void ADC_Init(void)
{{
    P1ASF = (1 << {ch});
    ADC_RES = 0;
    ADC_RESL = 0;
    ADC_CONTR = 0x80; // 打开 ADC 电源
    delay_ms(2);
}}

unsigned int ADC_Read(unsigned char ch)
{{
    unsigned int val;
    ADC_CONTR = 0x80 | 0x08 | (ch & 0x07); // 启动转换
    _nop_(); _nop_(); _nop_(); _nop_();
    while (!(ADC_CONTR & 0x10));           // 等待 ADC_FLAG
    ADC_CONTR &= ~0x10;                    // 清标志
    val = ((unsigned int)ADC_RES << 2) | (ADC_RESL & 0x03);
    return val;
}}

void main(void)
{{
    unsigned int adc_val = 0;
    unsigned char loop = 0;
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    ADC_Init();
    while (1)
    {{
        if (++loop >= 20)
        {{
            loop = 0;
            adc_val = ADC_Read({ch});
        }}
        Display4(adc_val);
    }}
}}"""
        out.append(make_sample(
            f"在 STC15W4K32S4 (FM-15 V2.0) 上编写片内 10 位 ADC 采集通道 P1^{ch} 的程序，并将 0~1023 转换结果实时显示在 4 位共阳数码管上。",
            code_adc
        ))

    # 2. STC15 内部 EEPROM (IAP) 掉电保存计数
    for sector_addr in ["0x0000", "0x0200"]:
        code_iap = f"""#include <STC15.H>
#include <intrins.h>

sbit S4 = P3^2;
#define IAP_EN 0x83

{DELAY_110592}

void IapIdle(void)
{{
    IAP_CONTR = 0;
    IAP_CMD = 0;
    IAP_TRIG = 0;
    IAP_ADDRH = 0x80;
    IAP_ADDRL = 0;
}}

unsigned char IapRead(unsigned int addr)
{{
    unsigned char dat;
    IAP_CONTR = IAP_EN;
    IAP_CMD = 1;
    IAP_ADDRL = addr;
    IAP_ADDRH = addr >> 8;
    IAP_TRIG = 0x5A;
    IAP_TRIG = 0xA5;
    _nop_();
    dat = IAP_DATA;
    IapIdle();
    return dat;
}}

void IapErase(unsigned int addr)
{{
    IAP_CONTR = IAP_EN;
    IAP_CMD = 3;
    IAP_ADDRL = addr;
    IAP_ADDRH = addr >> 8;
    IAP_TRIG = 0x5A;
    IAP_TRIG = 0xA5;
    _nop_();
    IapIdle();
}}

void IapWrite(unsigned int addr, unsigned char dat)
{{
    IAP_CONTR = IAP_EN;
    IAP_CMD = 2;
    IAP_ADDRL = addr;
    IAP_ADDRH = addr >> 8;
    IAP_DATA = dat;
    IAP_TRIG = 0x5A;
    IAP_TRIG = 0xA5;
    _nop_();
    IapIdle();
}}

void main(void)
{{
    unsigned char cnt;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    cnt = IapRead({sector_addr});
    if (cnt == 0xFF) cnt = 0;
    P0 = ~cnt;

    while (1)
    {{
        if (S4 == 0)
        {{
            delay_ms(20);
            if (S4 == 0)
            {{
                cnt++;
                P0 = ~cnt;
                IapErase({sector_addr});
                IapWrite({sector_addr}, cnt);
                while (S4 == 0);
            }}
        }}
    }}
}}"""
        out.append(make_sample(
            f"基于 STC15W4K32S4 内部 EEPROM (IAP, 扇区地址 {sector_addr}) 实现掉电记忆按键计数器：每按一次 S4(P3^2) 计数加 1 显示在 P0 口 LED 并写入 EEPROM，重新上电自动恢复。",
            code_iap
        ))

    # 3. STC15 看门狗 WDT 示例
    code_wdt = f"""#include <STC15.H>
#include <intrins.h>

sbit S4 = P3^2;

{DELAY_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    /* 上电快闪 LED0 指示复位 */
    P0 = 0xFE; delay_ms(200); P0 = 0xFF; delay_ms(200);
    /* 开启看门狗：EN_WDT=1, CLR_WDT=1, 64分频 */
    WDT_CONTR = 0x35;

    while (1)
    {{
        P0 ^= 0x02;
        delay_ms(200);
        if (S4 == 1)
        {{
            WDT_CONTR |= 0x10; // 正常喂狗
        }}
        /* 按住 S4 不喂狗将触发看门狗复位 */
    }}
}}"""
    out.append(make_sample("编写 STC15W4K32S4 片内看门狗 (WDT_CONTR) 演示程序：正常运行定时喂狗并闪烁 LED1，按住 S4(P3^2) 停止喂狗触发系统复位。", code_wdt))

    # 4. 4x4 矩阵键盘 (P1) 扫描 + 4 位共阳数码管显示键值 0~15
    code_mat = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

{DELAY_110592}

{SEG_SHOW_FUNC}

unsigned char MatrixKeyScan(void)
{{
    unsigned char col, row, key = 0xFF;
    P1 = 0x0F;
    if ((P1 & 0x0F) != 0x0F)
    {{
        delay_ms(15);
        if ((P1 & 0x0F) != 0x0F)
        {{
            switch (P1 & 0x0F)
            {{
                case 0x0E: col = 0; break;
                case 0x0D: col = 1; break;
                case 0x0B: col = 2; break;
                case 0x07: col = 3; break;
                default: return 0xFF;
            }}
            P1 = 0xF0;
            switch (P1 & 0xF0)
            {{
                case 0xE0: row = 0; break;
                case 0xD0: row = 1; break;
                case 0xB0: row = 2; break;
                case 0x70: row = 3; break;
                default: return 0xFF;
            }}
            key = row * 4 + col;
            while ((P1 & 0xF0) != 0xF0);
        }}
    }}
    return key;
}}

void main(void)
{{
    unsigned char k;
    unsigned int val = 0;
    P1M0 = 0x00; P1M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        k = MatrixKeyScan();
        if (k != 0xFF) val = k;
        Display4(val);
    }}
}}"""
    out.append(make_sample("基于 STC15W4K32S4 (FM-15 V2.0) 编写 P1 口 4x4 矩阵键盘扫描程序，按下按键后将键值 0~15 实时显示在 4 位共阳数码管上。", code_mat))

    return out


# =====================================================================
# I. 综合多外设系统 (MM.SS 电子钟 + 串口校准 / 交通灯+倒计时+中断)
# =====================================================================
def gen_comprehensive():
    out = []
    # 1. MM.SS 分秒电子钟 + 串口校准 ('R'清零 / 'P'暂停 / 'S'启动)
    for rst_ch, pause_ch in [('R', 'P'), ('C', 'S'), ('0', '1')]:
        code_clk = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
{SEG_TABLE_DEF}

volatile unsigned char minute = 0;
volatile unsigned char second = 0;
volatile unsigned char t0_cnt = 0;
volatile bit running = 1;

{DELAY_110592}

void DisplayTime(void)
{{
    P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[minute / 10]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[minute % 10] & 0x7F; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[second / 10]; delay_ms(2);
    P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[second % 10]; delay_ms(2);
    P2 = 0xFF; COM4 = 1;
}}

void InitAll(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    /* T0: 12T 50ms 定时 */
    AUXR &= 0x7F;
    /* UART1 使用 T1 12T 9600bps, 清 S1ST2 */
    AUXR &= 0xFE;
    AUXR &= 0xBF;
    TMOD = 0x20;
    TH0 = 0x4C; TL0 = 0x00;
    ET0 = 1; TR0 = 1;

    SCON = 0x50;
    PCON &= 0x7F;
    TH1 = 0xFD; TL1 = 0xFD;
    TR1 = 1; ES = 1;
    EA = 1;
}}

void main(void)
{{
    InitAll();
    while (1)
    {{
        DisplayTime();
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0x4C; TL0 = 0x00;
    if (running && ++t0_cnt >= 20)
    {{
        t0_cnt = 0;
        second++;
        if (second >= 60)
        {{
            second = 0;
            minute++;
            if (minute >= 60) minute = 0;
        }}
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char ch;
    if (RI)
    {{
        RI = 0;
        ch = SBUF;
        if (ch == '{rst_ch}') {{ minute = 0; second = 0; t0_cnt = 0; }}
        else if (ch == '{pause_ch}') {{ running = ~running; }}
        SBUF = ch;
    }}
    if (TI) TI = 0;
}}"""
        out.append(make_sample(
            f"在 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 上实现 MM.SS 数码管计时器（T0 定时，4位共阳数码管显示），同时开启串口 1（T1, 9600bps, 必须清 AUXR.0），收到字符 '{rst_ch}' 清零、收到 '{pause_ch}' 暂停/继续。",
            code_clk
        ))

    # 2. 交通灯 (RGB) + 4位数码管倒计时 + INT0 紧急全红中断
    for g_t, r_t in [(15, 15), (20, 20), (30, 30)]:
        code_tl = f"""#include <STC15.H>
#include <intrins.h>

{SEG_PINS_DEF}
sbit LED_G = P3^5;
sbit LED_R = P3^6;
sbit LED_B = P3^7;
{SEG_TABLE_DEF}

volatile unsigned char state = 0; // 0:绿 1:黄 2:红
volatile unsigned char sec_left = {g_t};
volatile unsigned char t0_cnt = 0;
volatile bit emergency = 0;

{DELAY_110592}

{SEG_SHOW_FUNC}

void UpdateLights(void)
{{
    LED_B = 1;
    if (emergency || state == 2) {{ LED_R = 0; LED_G = 1; }}
    else if (state == 0) {{ LED_R = 1; LED_G = 0; }}
    else {{ LED_R = 0; LED_G = 0; }}
}}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    AUXR &= 0x7F;
    TMOD &= 0xF0;
    TH0 = 0x4C; TL0 = 0x00;
    ET0 = 1; TR0 = 1;

    IT0 = 1; EX0 = 1;
    EA = 1;

    while (1)
    {{
        UpdateLights();
        Display4(sec_left);
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0x4C; TL0 = 0x00;
    if (!emergency && ++t0_cnt >= 20)
    {{
        t0_cnt = 0;
        if (sec_left > 1) sec_left--;
        else
        {{
            if (state == 0) {{ state = 1; sec_left = 3; }}
            else if (state == 1) {{ state = 2; sec_left = {r_t}; }}
            else {{ state = 0; sec_left = {g_t}; }}
        }}
    }}
}}

void Int0_Isr(void) interrupt 0
{{
    emergency = ~emergency;
}}"""
        out.append(make_sample(
            f"基于 FM-15 V2.0 (STC15W4K32S4) 设计智能交通灯：RGB 灯按绿({g_t}s)→黄(3s)→红({r_t}s)循环，4位共阳数码管倒计时显示剩余秒数，外部中断 INT0(S4, P3^2) 一键切换紧急红灯锁定状态。",
            code_tl
        ))

    return out


# =====================================================================
# J. 自动注 Bug + 真实 stc15_checker 诊断 -> 批量生成多轮自修样本 (~360 条)
# =====================================================================
def inject_bugs(code, rng):
    """随机注入 1~3 个真实 STC15/Keil C89 Bug，返回 (buggy_code, injected_list)"""
    buggy = code
    injected = []
    candidates = []

    if re.search(r"#include\s*<STC15\.H>", buggy, re.I):
        candidates.append("header")
    if re.search(r"#include\s*<intrins\.h>", buggy, re.I) and re.search(r"\b(_nop_|_crol_|_cror_)\s*\(", buggy):
        candidates.append("intrins")
    if "P0M0 = 0x00; P0M1 = 0x00;" in buggy:
        candidates.append("p0m")
    if "P3M0 = 0x00; P3M1 = 0x00;" in buggy:
        candidates.append("p3m")
    if "P4M0 = 0xFF; P4M1 = 0x00;" in buggy:
        candidates.append("p4m")
    if "AUXR &= 0xFE;" in buggy:
        candidates.append("auxr")
    if re.search(r"for\s*\(\s*i\s*=\s*0;", buggy):
        candidates.append("c99_for")

    if not candidates:
        return None, []

    k = rng.randint(1, min(3, len(candidates)))
    chosen = rng.sample(candidates, k)

    for b in chosen:
        if b == "header":
            buggy = re.sub(r"#include\s*<STC15\.H>", "#include <reg52.h>", buggy, count=1, flags=re.I)
            injected.append("header")
        elif b == "intrins":
            buggy = re.sub(r"#include\s*<intrins\.h>\s*\n?", "", buggy, count=1, flags=re.I)
            injected.append("intrins")
        elif b == "p0m":
            buggy = buggy.replace("P0M0 = 0x00; P0M1 = 0x00;", "// 漏配 P0 高阻口")
            injected.append("p0m")
        elif b == "p3m":
            buggy = buggy.replace("P3M0 = 0x00; P3M1 = 0x00;", "// 漏配 P3 高阻口")
            injected.append("p3m")
        elif b == "p4m":
            buggy = buggy.replace("P4M0 = 0xFF; P4M1 = 0x00;", "P4M0 = 0x00; P4M1 = 0x00;")
            injected.append("p4m")
        elif b == "auxr":
            buggy = buggy.replace("AUXR &= 0xFE;", "// 漏清 AUXR.0")
            injected.append("auxr")
        elif b == "c99_for":
            buggy = re.sub(r"for\s*\(\s*i\s*=\s*0;", "for (int i = 0;", buggy, count=1)
            injected.append("c99_for")

    return buggy, injected


def gen_multiturn_bugfix(clean_samples, target_count=320):
    rng = random.Random(20261128)
    pool = list(clean_samples)
    rng.shuffle(pool)
    out = []

    for item in pool:
        if len(out) >= target_count:
            break
        user_prompt = item["messages"][1]["content"]
        clean_reply = item["messages"][2]["content"]
        m = re.search(r"```c\n(.*?)```", clean_reply, re.S)
        if not m:
            continue
        clean_code = m.group(1).strip()

        buggy_code, injected = inject_bugs(clean_code, rng)
        if not buggy_code:
            continue
        bugs = check_stc15_code(buggy_code)
        if not bugs:
            continue
        bug_txt = "\n".join(f"{i+1}. {b}" for i, b in enumerate(bugs))

        if len(out) % 3 == 0:
            # 单轮直接修 Bug 任务（对齐 T12 及用户直接贴报错代码）
            p = (
                f"下面这段 STC15W4K32S4 (FM-15 V2.0) 代码存在 {len(bugs)} 个严重 Bug，请全部修复并直接输出完整可编译的 C51 代码：\n"
                f"```c\n{buggy_code}\n```"
            )
            out.append(make_sample(p, clean_code))
        else:
            # 多轮软件端 AutoFix 对话（完全对齐桌面 App & 安卓 App 的真实提示格式！）
            msgs = [
                {"role": "system", "content": SYS_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": f"```c\n{buggy_code}\n```"},
                {
                    "role": "user",
                    "content": (
                        f"静态检测器在你的代码中发现了以下 {len(bugs)} 个问题：\n{bug_txt}\n\n"
                        "请逐条修复上述所有问题，严格遵守 Keil C51 (C89) 语法，直接输出修复后的完整 C 代码。"
                    ),
                },
                {"role": "assistant", "content": f"```c\n{clean_code}\n```"},
            ]
            out.append(make_sample("", clean_code, extra_msgs=msgs))

    return out


def main():
    cats = [
        ("A_LED", gen_led_patterns()),
        ("B_RGB", gen_rgb_programs()),
        ("C_KEY", gen_key_programs()),
        ("D_EXTI", gen_exti_programs()),
        ("E_TIMER", gen_timer_programs()),
        ("F_SEG", gen_seg_programs()),
        ("G_UART", gen_uart_programs()),
        ("H_ADV", gen_stc15_advanced()),
        ("I_COMP", gen_comprehensive()),
    ]
    clean_all = []
    for name, items in cats:
        print(f"  [{name}] generated {len(items)} clean verified samples")
        clean_all.extend(items)

    # 生成多轮自动修 Bug 样本（按 clean 池生成 ~260 条，使多轮占比约 25%~30%）
    bugfix_samples = gen_multiturn_bugfix(clean_all, target_count=min(280, len(clean_all)))
    print(f"  [J_MULTITURN_FIX] generated {len(bugfix_samples)} auto-injected bugfix samples")

    all_samples = clean_all + bugfix_samples

    # 按完整对话哈希去重
    seen = set()
    deduped = []
    for s in all_samples:
        h = hashlib.md5(json.dumps(s, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            deduped.append(s)

    out_path = os.path.join(ROOT, "dataset", "v6_factory_full.jsonl")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\n[DONE] Saved {len(deduped)} zero-defect verified samples -> {out_path}")


if __name__ == "__main__":
    main()
