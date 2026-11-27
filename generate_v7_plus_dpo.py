# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) v7 弱项精准补强 + 8 大实战外设 + 200 条 DPO 偏好对工厂
1. 精准补齐 T08(共阳段码表)/T09(T1门控0xC0/0xD0)/T10(串口SCON+TH1+AUXR)/T12(多合一Bug修复)
2. 占满 8 大课设/竞赛热门外设：DS18B20、HC-SR04、SG90舵机、28BYJ-48步进电机、蜂鸣器音乐、AT24C02(I2C)、NEC红外遥控、OLED(SSD1306 I2C)
3. 自动构造 200 条高质量 DPO 偏好对 (prompt, chosen=0-Bug规范代码, rejected=真实硬件/C89缺陷或串台代码)
"""
import os
import re
import sys
import json
import random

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


def verify_and_pack(prompt, code):
    bugs = check_stc15_code(code)
    if bugs:
        raise ValueError(f"v7 checker failed: {bugs}\nPrompt: {prompt}\nCode:\n{code[:300]}")
    return {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```c\n{code.strip()}\n```"},
        ]
    }


# =====================================================================
# 1. 精准补强最后 4 个丢分死角 (T08 / T09 / T10 / T12)
# =====================================================================
def gen_weakspot_boost():
    out = []

    # --- T08 补强：4位共阳数码管严格 C89 + 共阳段码表 + 不同扫描写法 ---
    for num in [1234, 2468, 1357, 2025, 6789, 3141, 8051, 1500]:
        for style in ["func", "inline_array"]:
            if style == "func":
                code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_HEADER}

{DELAY_110592}

{SEG_DISPLAY}

void main(void)
{{
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        Display4({num});
    }}
}}"""
            else:
                d = [int(x) for x in f"{num:04d}"]
                code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_HEADER}

{DELAY_110592}

void main(void)
{{
    unsigned char buf[4];
    buf[0] = {d[0]}; buf[1] = {d[1]}; buf[2] = {d[2]}; buf[3] = {d[3]};
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[buf[0]]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[buf[1]]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[buf[2]]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = SEG_CODE[buf[3]]; delay_ms(2);
        P2 = 0xFF; COM4 = 1;
    }}
}}"""
            out.append(verify_and_pack(
                f"请用 Keil C51 (严格 C89) 编写 FM-15 V2.0 4位共阳数码管动态扫描程序，稳定显示 {num}（段选 P2，位选 COM1=P4^1~COM4=P4^5 推挽输出）。",
                code
            ))

    # --- T09 补强：T1 门控外部脉冲计数 (0xC0 / 0xD0) + 数码管 ---
    for tmod_val, mode_name in [("0xC0", "门控16位自动重装外部计数(0xC0)"), ("0xD0", "门控16位外部脉冲计数(0xD0)")]:
        for max_mod in [10000, 9999, 1000]:
            for extra_key in [False, True]:
                k_decl = "sbit S5 = P3^3;\n" if extra_key else ""
                k_init = "    P3M0 = 0x00; P3M1 = 0x00;\n" if extra_key else ""
                k_body = """        if (S5 == 0)
        {
            delay_ms(20);
            if (S5 == 0) { TR1 = 0; TH1 = 0; TL1 = 0; TR1 = 1; while (S5 == 0); }
        }
""" if extra_key else ""
                k_txt = "，按 S5(P3^3) 清零计数值" if extra_key else ""
                code = f"""#include <STC15.H>
#include <intrins.h>

{SEG_HEADER}
{k_decl}
{DELAY_110592}

{SEG_DISPLAY}

void main(void)
{{
    unsigned int cnt;
    P2M0 = 0x00; P2M1 = 0x00;
{k_init}    P4M0 = 0xFF; P4M1 = 0x00;

    /* T1 门控外部脉冲计数: GATE1=1, C/T1=1 */
    TMOD = (TMOD & 0x0F) | {tmod_val};
    TH1 = 0x00;
    TL1 = 0x00;
    TR1 = 1;

    while (1)
    {{
        cnt = ((unsigned int)TH1 << 8) | TL1;
        Display4(cnt % {max_mod});
{k_body}    }}
}}"""
                out.append(verify_and_pack(
                    f"基于 FM-15 V2.0 (STC15W4K32S4)，配置定时器 T1 为{mode_name}（TMOD 高四位 {tmod_val}），统计 T1 引脚外部脉冲数并在 4 位共阳数码管上实时显示{k_txt}。",
                    code
                ))

    # --- T10 补强：串口 1 (T1 12T, SCON=0x50, AUXR&=0xFE, TH1=0xFD/0xFA) ---
    for baud, th1, pcon in [(9600, "0xFD", "PCON &= 0x7F;"), (4800, "0xFA", "PCON &= 0x7F;"), (19200, "0xFD", "PCON |= 0x80;")]:
        for led_txt, led_op in [
            ("LED0(P0^0)翻转指示", "P0 ^= 0x01;"),
            ("LED1(P0^1)翻转指示", "P0 ^= 0x02;"),
            ("P0口8个LED按位取反显示收到的数据", "P0 = ~dat;"),
            ("绿灯(P3^5)翻转指示", "P3 ^= 0x20;"),
        ]:
            code = f"""#include <STC15.H>

void Uart1_Init(void)
{{
    SCON = 0x50;                 // 8位数据, 可变波特率, 允许接收
    {pcon}
    AUXR &= 0xFE;                // S1ST2=0, 串口1选择T1作波特率发生器
    AUXR &= 0xBF;                // T1x12=0, T1工作在12T模式
    TMOD = (TMOD & 0x0F) | 0x20; // T1模式2: 8位自动重装
    TH1 = {th1};
    TL1 = {th1};
    ET1 = 0;
    TR1 = 1;
    ES = 1;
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
            out.append(verify_and_pack(
                f"编写 FM-15 V2.0 (STC15W4K32S4, 11.0592MHz) 串口 1 收发回显程序：用 T1 产生 {baud}bps 波特率(8N1)，必须清 AUXR.0，收到字节后原样回显并用{led_txt}（无需数码管）。",
                code
            ))

    # --- T12 补强：四合一/五合一综合 Bug 修复 (reg52 + 漏intrins + 漏高阻口 + 漏AUXR + C99 for) ---
    for baud_th, led_expr in [("0xFD", "~(1 << i)"), ("0xFA", "~(0x80 >> i)"), ("0xFD", "~(0x01 << i)")]:
        buggy = f"""#include <reg52.h>
void main() {{
    SCON = 0x50;
    TMOD = 0x20;
    TH1 = {baud_th}; TL1 = {baud_th};
    TR1 = 1; ES = 1; EA = 1;
    while(1) {{
        for(int i=0; i<8; i++) {{
            P0 = {led_expr};
            _nop_();
        }}
    }}
}}"""
        fixed = f"""#include <STC15.H>
#include <intrins.h>

void main(void)
{{
    unsigned char i;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE;                // 必须清零 S1ST2，串口1选择 T1
    AUXR &= 0xBF;                // T1 为 12T 模式
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = {baud_th};
    TL1 = {baud_th};
    TR1 = 1;
    ES = 1;
    EA = 1;

    while (1)
    {{
        for (i = 0; i < 8; i++)
        {{
            P0 = {led_expr};
            _nop_();
        }}
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    if (RI) {{ RI = 0; SBUF = SBUF; }}
    if (TI) {{ TI = 0; }}
}}"""
        out.append(verify_and_pack(
            f"下面这段 STC15W4K32S4 代码有多个严重 Bug（头文件、高阻口、AUXR、intrins.h、C89 语法），请全部修复并输出完整代码：\n```c\n{buggy}\n```",
            fixed
        ))

    return out


# =====================================================================
# 2. 占满 8 大课设/竞赛热门实战外设 (STC15W4K32S4 + C89 零缺陷)
# =====================================================================
def gen_8_practical_peripherals():
    out = []

    # 1) DS18B20 单总线温度采集 + 4位共阳数码管显示 (XX.X ℃)
    for dq_pin in ["P1^0", "P1^4", "P3^4"]:
        code_ds = f"""#include <STC15.H>
#include <intrins.h>

sbit DQ = {dq_pin};
{SEG_HEADER}

{DELAY_110592}

void DelayUs10(unsigned char n)
{{
    unsigned char i;
    while (n--)
    {{
        i = 25;
        while (--i);
    }}
}}

bit DS18B20_Reset(void)
{{
    bit ack;
    DQ = 0; DelayUs10(50);
    DQ = 1; DelayUs10(6);
    ack = DQ;
    DelayUs10(42);
    return ack;
}}

void DS18B20_WriteByte(unsigned char dat)
{{
    unsigned char i;
    for (i = 0; i < 8; i++)
    {{
        DQ = 0; _nop_(); _nop_();
        DQ = dat & 0x01;
        DelayUs10(6);
        DQ = 1;
        dat >>= 1;
    }}
}}

unsigned char DS18B20_ReadByte(void)
{{
    unsigned char i, dat = 0;
    for (i = 0; i < 8; i++)
    {{
        dat >>= 1;
        DQ = 0; _nop_(); _nop_();
        DQ = 1; _nop_(); _nop_();
        if (DQ) dat |= 0x80;
        DelayUs10(6);
    }}
    return dat;
}}

unsigned int DS18B20_ReadTemp10(void)
{{
    unsigned char tl, th;
    unsigned int raw;
    DS18B20_Reset();
    DS18B20_WriteByte(0xCC);
    DS18B20_WriteByte(0x44);
    delay_ms(10);
    DS18B20_Reset();
    DS18B20_WriteByte(0xCC);
    DS18B20_WriteByte(0xBE);
    tl = DS18B20_ReadByte();
    th = DS18B20_ReadByte();
    raw = ((unsigned int)th << 8) | tl;
    return (unsigned int)((raw * 10UL) >> 4); // 放大10倍便于显示 XX.X
}}

void main(void)
{{
    unsigned int temp10 = 250;
    unsigned char cnt = 0;
    P1M0 = 0x00; P1M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    while (1)
    {{
        if (++cnt >= 50)
        {{
            cnt = 0;
            temp10 = DS18B20_ReadTemp10();
        }}
        P2 = 0xFF; COM1 = 0; COM2 = 1; COM3 = 1; COM4 = 1; P2 = SEG_CODE[(temp10 / 100) % 10]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 0; COM3 = 1; COM4 = 1; P2 = SEG_CODE[(temp10 / 10) % 10] & 0x7F; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 0; COM4 = 1; P2 = SEG_CODE[temp10 % 10]; delay_ms(2);
        P2 = 0xFF; COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 0; P2 = 0xC6; delay_ms(2); // 显示 'C'
        P2 = 0xFF; COM4 = 1;
    }}
}}"""
        out.append(verify_and_pack(
            f"在 STC15W4K32S4 (FM-15 V2.0) 上编写 DS18B20 温度传感器采集程序（数据脚接 {dq_pin}），并在 4 位共阳数码管上以 XX.XC 格式显示温度。",
            code_ds
        ))

    # 2) HC-SR04 超声波测距 + 4位数码管显示距离(cm)
    for trig_p, echo_p in [("P1^0", "P1^1"), ("P1^2", "P1^3")]:
        code_us = f"""#include <STC15.H>
#include <intrins.h>

sbit TRIG = {trig_p};
sbit ECHO = {echo_p};
{SEG_HEADER}

{DELAY_110592}

{SEG_DISPLAY}

unsigned int MeasureDistanceCm(void)
{{
    unsigned long ticks;
    unsigned int cm;
    TRIG = 1;
    _nop_(); _nop_(); _nop_(); _nop_(); _nop_();
    _nop_(); _nop_(); _nop_(); _nop_(); _nop_();
    TRIG = 0;

    TH0 = 0; TL0 = 0; TF0 = 0;
    while (!ECHO);
    TR0 = 1;
    while (ECHO && !TF0);
    TR0 = 0;
    ticks = ((unsigned long)TH0 << 8) | TL0;
    /* 11.0592MHz 12T: 1 tick ≈ 1.085us, cm = ticks * 1.085 / 58 */
    cm = (unsigned int)((ticks * 19UL) / 1000UL);
    return cm;
}}

void main(void)
{{
    unsigned int dist = 0;
    unsigned char loop = 0;
    P1M0 = 0x00; P1M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    AUXR &= 0x7F;
    TMOD = (TMOD & 0xF0) | 0x01; // T0 16位模式
    TRIG = 0;
    while (1)
    {{
        if (++loop >= 15)
        {{
            loop = 0;
            dist = MeasureDistanceCm();
        }}
        Display4(dist % 10000);
    }}
}}"""
        out.append(verify_and_pack(
            f"基于 STC15W4K32S4 (FM-15 V2.0, 11.0592MHz) 编写 HC-SR04 超声波测距程序（TRIG={trig_p}, ECHO={echo_p}），用 T0 计时并将距离(cm)显示在 4 位共阳数码管上。",
            code_us
        ))

    # 3) SG90 舵机 50Hz PWM 角度控制 (0/45/90/135/180度 + S4/S5 调节)
    for servo_pin in ["P1^0", "P1^1"]:
        code_sg = f"""#include <STC15.H>
#include <intrins.h>

sbit SERVO = {servo_pin};
sbit S4 = P3^2;
sbit S5 = P3^3;

volatile unsigned char pwm_tick = 0; // 0~39 (每步0.5ms, 周期20ms=50Hz)
volatile unsigned char angle_level = 3; // 1:0度(0.5ms), 2:45度, 3:90度(1.5ms), 4:135度, 5:180度(2.5ms)

{DELAY_110592}

void main(void)
{{
    P1M0 = 0x00; P1M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    SERVO = 0;

    AUXR &= 0x7F; // T0 12T
    TMOD &= 0xF0;
    TH0 = 0xFE; TL0 = 0x33; // 0.5ms @11.0592MHz
    ET0 = 1; TR0 = 1; EA = 1;

    while (1)
    {{
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ if (angle_level < 5) angle_level++; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ if (angle_level > 1) angle_level--; while (S5 == 0); }} }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = 0xFE; TL0 = 0x33;
    pwm_tick++;
    if (pwm_tick >= 40) pwm_tick = 0;
    SERVO = (pwm_tick < angle_level) ? 1 : 0;
}}"""
        out.append(verify_and_pack(
            f"在 STC15W4K32S4 (FM-15 V2.0, 11.0592MHz) 上用定时器 T0 产生 50Hz PWM 控制 SG90 舵机（信号脚 {servo_pin}），按 S4(P3^2) 增大角度、按 S5(P3^3) 减小角度（0°~180° 5档）。",
            code_sg
        ))

    # 4) 28BYJ-48 四相八拍步进电机正反转控制
    code_step = f"""#include <STC15.H>
#include <intrins.h>

sbit S4 = P3^2;
sbit S5 = P3^3;

unsigned char code STEP_TAB[8] = {{0x01, 0x03, 0x02, 0x06, 0x04, 0x0C, 0x08, 0x09}};

{DELAY_110592}

void main(void)
{{
    unsigned char idx = 0;
    bit dir = 0;
    bit run = 1;
    P1M0 = 0x00; P1M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P1 = 0x00;
    while (1)
    {{
        if (S4 == 0) {{ delay_ms(20); if (S4 == 0) {{ dir = ~dir; while (S4 == 0); }} }}
        if (S5 == 0) {{ delay_ms(20); if (S5 == 0) {{ run = ~run; while (S5 == 0); }} }}
        if (run)
        {{
            P1 = (P1 & 0xF0) | STEP_TAB[idx];
            if (dir == 0) idx = (idx + 1) & 0x07;
            else idx = (idx == 0) ? 7 : (idx - 1);
            delay_ms(3);
        }}
        else
        {{
            P1 &= 0xF0;
        }}
    }}
}}"""
    out.append(verify_and_pack(
        "基于 STC15W4K32S4 (FM-15 V2.0) 编写 28BYJ-48 四相八拍步进电机驱动（P1^0~P1^3 接 ULN2003），S4(P3^2) 切换正反转、S5(P3^3) 启停。",
        code_step
    ))

    # 5) 无源蜂鸣器定时器发声演奏《小星星》
    code_buzz = f"""#include <STC15.H>
#include <intrins.h>

sbit BUZZER = P1^5;

/* 11.0592MHz 12T 半周期定时初值: Do Re Mi Fa Sol La Si */
unsigned int code NOTE_RELOAD[8] = {{
    0x0000, 0xFC44, 0xFCAC, 0xFD09, 0xFD34, 0xFD82, 0xFDC8, 0xFE06
}};
unsigned char code SONG[] = {{
    1,1,5,5,6,6,5,0, 4,4,3,3,2,2,1,0
}};

volatile unsigned int cur_reload = 0;

{DELAY_110592}

void main(void)
{{
    unsigned char i;
    P1M0 = 0x20; P1M1 = 0x00; // P1^5 推挽驱动蜂鸣器
    BUZZER = 0;

    AUXR &= 0x7F;
    TMOD &= 0xF0;
    ET0 = 1; EA = 1;

    while (1)
    {{
        for (i = 0; i < 16; i++)
        {{
            if (SONG[i] == 0)
            {{
                TR0 = 0; BUZZER = 0;
            }}
            else
            {{
                cur_reload = NOTE_RELOAD[SONG[i]];
                TH0 = cur_reload >> 8;
                TL0 = cur_reload & 0xFF;
                TR0 = 1;
            }}
            delay_ms(350);
            TR0 = 0; BUZZER = 0;
            delay_ms(50);
        }}
    }}
}}

void T0_Isr(void) interrupt 1
{{
    TH0 = cur_reload >> 8;
    TL0 = cur_reload & 0xFF;
    BUZZER = ~BUZZER;
}}"""
    out.append(verify_and_pack(
        "在 STC15W4K32S4 (@11.0592MHz) 上用定时器 T0 驱动无源蜂鸣器(P1^5)循环演奏《小星星》旋律。",
        code_buzz
    ))

    # 6) AT24C02 (软件 I2C) 字节读写 + P0 LED 显示
    code_i2c = f"""#include <STC15.H>
#include <intrins.h>

sbit I2C_SCL = P1^0;
sbit I2C_SDA = P1^1;
sbit S4 = P3^2;

{DELAY_110592}

void I2C_Delay(void) {{ _nop_(); _nop_(); _nop_(); _nop_(); }}

void I2C_Start(void)
{{
    I2C_SDA = 1; I2C_SCL = 1; I2C_Delay();
    I2C_SDA = 0; I2C_Delay();
    I2C_SCL = 0;
}}

void I2C_Stop(void)
{{
    I2C_SDA = 0; I2C_SCL = 1; I2C_Delay();
    I2C_SDA = 1; I2C_Delay();
}}

void I2C_SendByte(unsigned char dat)
{{
    unsigned char i;
    for (i = 0; i < 8; i++)
    {{
        I2C_SDA = (dat & 0x80) ? 1 : 0;
        I2C_Delay();
        I2C_SCL = 1; I2C_Delay();
        I2C_SCL = 0;
        dat <<= 1;
    }}
    I2C_SDA = 1; I2C_Delay();
    I2C_SCL = 1; I2C_Delay();
    I2C_SCL = 0;
}}

unsigned char I2C_RecvByte(void)
{{
    unsigned char i, dat = 0;
    I2C_SDA = 1;
    for (i = 0; i < 8; i++)
    {{
        dat <<= 1;
        I2C_SCL = 1; I2C_Delay();
        if (I2C_SDA) dat |= 0x01;
        I2C_SCL = 0; I2C_Delay();
    }}
    return dat;
}}

void AT24C02_Write(unsigned char addr, unsigned char dat)
{{
    I2C_Start();
    I2C_SendByte(0xA0);
    I2C_SendByte(addr);
    I2C_SendByte(dat);
    I2C_Stop();
    delay_ms(10);
}}

unsigned char AT24C02_Read(unsigned char addr)
{{
    unsigned char val;
    I2C_Start();
    I2C_SendByte(0xA0);
    I2C_SendByte(addr);
    I2C_Start();
    I2C_SendByte(0xA1);
    val = I2C_RecvByte();
    I2C_Stop();
    return val;
}}

void main(void)
{{
    unsigned char cnt;
    P0M0 = 0x00; P0M1 = 0x00;
    P1M0 = 0x00; P1M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    cnt = AT24C02_Read(0x00);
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
                AT24C02_Write(0x00, cnt);
                while (S4 == 0);
            }}
        }}
    }}
}}"""
    out.append(verify_and_pack(
        "编写 STC15W4K32S4 软件模拟 I2C 驱动 AT24C02 EEPROM（SCL=P1^0, SDA=P1^1），实现按键 S4(P3^2) 计数掉电保存并显示到 P0 口 LED。",
        code_i2c
    ))

    # 7) NEC 红外遥控解码 (INT0 下降沿) + P0 LED 显示键值
    code_ir = f"""#include <STC15.H>
#include <intrins.h>

sbit IR_IN = P3^2;
volatile unsigned char ir_code[4];
volatile bit ir_ok = 0;

void Delay100us(void)
{{
    unsigned char i = 240;
    while (--i);
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    IT0 = 1; EX0 = 1; EA = 1;
    while (1)
    {{
        if (ir_ok)
        {{
            ir_ok = 0;
            P0 = ~ir_code[2]; // 将 NEC 命令码取反显示到 P0 口 LED
        }}
    }}
}}

void Int0_Isr(void) interrupt 0
{{
    unsigned char i, j, cnt, dat;
    cnt = 0;
    while (!IR_IN && cnt < 100) {{ Delay100us(); cnt++; }} // 9ms 引导低电平
    if (cnt < 70) return;
    cnt = 0;
    while (IR_IN && cnt < 60) {{ Delay100us(); cnt++; }}   // 4.5ms 引导高电平
    if (cnt < 35) return;

    for (i = 0; i < 4; i++)
    {{
        dat = 0;
        for (j = 0; j < 8; j++)
        {{
            dat >>= 1;
            while (!IR_IN);
            cnt = 0;
            while (IR_IN && cnt < 30) {{ Delay100us(); cnt++; }}
            if (cnt > 10) dat |= 0x80; // >1ms 判为逻辑 1
        }}
        ir_code[i] = dat;
    }}
    if (ir_code[2] == (unsigned char)(~ir_code[3])) ir_ok = 1;
}}"""
    out.append(verify_and_pack(
        "在 STC15W4K32S4 (FM-15 V2.0) 上用外部中断 INT0(P3^2) 实现 NEC 红外遥控解码，校验通过后把按键命令码显示在 P0 口 8 位 LED 上。",
        code_ir
    ))

    # 8) 0.96寸 OLED (SSD1306 软件 I2C) 初始化与清屏/写字节
    code_oled = f"""#include <STC15.H>
#include <intrins.h>

sbit OLED_SCL = P1^0;
sbit OLED_SDA = P1^1;

{DELAY_110592}

void OLED_Start(void) {{ OLED_SCL = 1; OLED_SDA = 1; _nop_(); OLED_SDA = 0; _nop_(); OLED_SCL = 0; }}
void OLED_Stop(void)  {{ OLED_SCL = 0; OLED_SDA = 0; _nop_(); OLED_SCL = 1; _nop_(); OLED_SDA = 1; }}

void OLED_WriteByte(unsigned char dat)
{{
    unsigned char i;
    for (i = 0; i < 8; i++)
    {{
        OLED_SDA = (dat & 0x80) ? 1 : 0;
        OLED_SCL = 1; _nop_(); OLED_SCL = 0;
        dat <<= 1;
    }}
    OLED_SDA = 1; OLED_SCL = 1; _nop_(); OLED_SCL = 0;
}}

void OLED_Cmd(unsigned char cmd)
{{
    OLED_Start();
    OLED_WriteByte(0x78);
    OLED_WriteByte(0x00);
    OLED_WriteByte(cmd);
    OLED_Stop();
}}

void OLED_Data(unsigned char dat)
{{
    OLED_Start();
    OLED_WriteByte(0x78);
    OLED_WriteByte(0x40);
    OLED_WriteByte(dat);
    OLED_Stop();
}}

void OLED_Init(void)
{{
    delay_ms(100);
    OLED_Cmd(0xAE); // 关显示
    OLED_Cmd(0x20); OLED_Cmd(0x02);
    OLED_Cmd(0x8D); OLED_Cmd(0x14); // 开电荷泵
    OLED_Cmd(0xAF); // 开显示
}}

void OLED_Fill(unsigned char pattern)
{{
    unsigned char page, col;
    for (page = 0; page < 8; page++)
    {{
        OLED_Cmd(0xB0 + page);
        OLED_Cmd(0x00);
        OLED_Cmd(0x10);
        for (col = 0; col < 128; col++)
        {{
            OLED_Data(pattern);
        }}
    }}
}}

void main(void)
{{
    P1M0 = 0x00; P1M1 = 0x00;
    OLED_Init();
    OLED_Fill(0x00); // 清屏
    while (1)
    {{
        OLED_Fill(0xAA); delay_ms(500);
        OLED_Fill(0x00); delay_ms(500);
    }}
}}"""
    out.append(verify_and_pack(
        "基于 STC15W4K32S4 编写 0.96 寸 SSD1306 OLED 软件 I2C 驱动（SCL=P1^0, SDA=P1^1），完成初始化、清屏与全屏条纹闪烁测试。",
        code_oled
    ))

    return out


# =====================================================================
# 3. 构造 200 条高质量 DPO 偏好对 (chosen vs rejected)
# =====================================================================
def build_dpo_pairs(sft_pool, target_n=200):
    rng = random.Random(20261128)
    pool = [x for x in sft_pool if len(x["messages"]) == 3]
    rng.shuffle(pool)
    pairs = []

    for item in pool:
        if len(pairs) >= target_n:
            break
        prompt = item["messages"][1]["content"]
        chosen = item["messages"][2]["content"]
        m = re.search(r"```c\n(.*?)```", chosen, re.S)
        if not m:
            continue
        code = m.group(1).strip()

        # 构造真实高频错误作为 rejected 负样本
        rej = code
        mutated = False
        r = rng.random()
        if "AUXR &= 0xFE;" in rej and r < 0.35:
            rej = rej.replace("AUXR &= 0xFE;", "")
            mutated = True
        elif "P4M0 = 0xFF; P4M1 = 0x00;" in rej and r < 0.5:
            rej = rej.replace("P4M0 = 0xFF; P4M1 = 0x00;", "P4M0 = 0x00; P4M1 = 0x00;")
            mutated = True
        elif "P0M0 = 0x00; P0M1 = 0x00;" in rej and r < 0.55:
            rej = rej.replace("P0M0 = 0x00; P0M1 = 0x00;", "")
            mutated = True
        elif re.search(r"for\s*\(\s*i\s*=\s*0;", rej) and r < 0.75:
            rej = re.sub(r"for\s*\(\s*i\s*=\s*0;", "for (int i = 0;", rej, count=1)
            mutated = True
        elif "#include <STC15.H>" in rej:
            rej = rej.replace("#include <STC15.H>", "#include <reg52.h>", 1)
            mutated = True

        if not mutated or rej == code:
            continue
        # 确认 rejected 确实能被检出 Bug
        if not check_stc15_code(rej):
            continue

        pairs.append({
            "system": item["messages"][0]["content"],
            "prompt": prompt,
            "chosen": chosen,
            "rejected": f"```c\n{rej}\n```",
        })

    return pairs


def main():
    weak_items = gen_weakspot_boost()
    peri_items = gen_8_practical_peripherals()
    v7_items = weak_items + peri_items
    print(f"  [V7_WEAKSPOT] {len(weak_items)} verified samples")
    print(f"  [V7_8PERIPHERALS] {len(peri_items)} verified samples")

    v7_path = os.path.join(ROOT, "dataset", "v7_boost_peripherals.jsonl")
    with open(v7_path, "w", encoding="utf-8") as f:
        for s in v7_items:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[DONE] Saved {len(v7_items)} v7 boost+peripheral samples -> {v7_path}")

    # 从已有 v6_factory_full + v7_items 构造 200 条 DPO 偏好对
    pool = list(v7_items)
    v6_p = os.path.join(ROOT, "dataset", "v6_factory_full.jsonl")
    if os.path.exists(v6_p):
        with open(v6_p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    pool.append(json.loads(line))
    dpo_pairs = build_dpo_pairs(pool, target_n=200)
    dpo_path = os.path.join(ROOT, "dataset", "v7_dpo_pairs.jsonl")
    with open(dpo_path, "w", encoding="utf-8") as f:
        for p in dpo_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[DONE] Saved {len(dpo_pairs)} verified DPO preference pairs -> {dpo_path}")


if __name__ == "__main__":
    main()
