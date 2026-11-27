# -*- coding: utf-8 -*-
"""
生成 v5 精准治病 + 多轮“检错 -> 修复”样本集 (dataset/v5_multiturn_fix.jsonl)：
专门针对 12 题压力测试暴露的 3 大不足：
1. 去偏纯外设样本（纯流水灯、花样跑马灯、单键长短按、四键独立控灯、RGB呼吸 — 零无关数码管代码）
2. 紧凑版 (<90行) 电子钟 + 串口 HH MM SS AA 设时（杜绝超长截断）
3. 三合一复合排错 & 多轮 Agent“初版有错 -> 静态/Keil 检出 Bug 列表 -> 一次性修全”样本
"""
import json
import os

SYSTEM_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)


def mk_single(u, a):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": u},
        {"role": "assistant", "content": f"```c\n{a.strip()}\n```"},
    ]}


def mk_multiturn(u1, bad_code, bug_report, fixed_code):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": u1},
        {"role": "assistant", "content": f"```c\n{bad_code.strip()}\n```"},
        {"role": "user", "content": f"代码检测发现以下问题，请一次性全部修复并输出完整 C51 代码：\n{bug_report}"},
        {"role": "assistant", "content": f"```c\n{fixed_code.strip()}\n```"},
    ]}


def build_v5():
    records = []

    # 1. 纯双向往返流水灯（零数码管代码）
    for spd in [150, 200, 300, 500]:
        records.append(mk_single(
            f"IRC 11.0592MHz。在 FM-15 学习板 P0 口实现 8 位双向往返流水灯（D0->D7 再 D7->D0），每步 {spd}ms。",
            f"""#include <STC15.H>
#include <intrins.h>

void Delay1ms(void)
{{
    unsigned char i, j;
    _nop_(); _nop_(); _nop_();
    i = 11; j = 190;
    do {{ while (--j); }} while (--i);
}}

void delay(unsigned int ms)
{{
    unsigned int k;
    for (k = 0; k < ms; k++) Delay1ms();
}}

void main(void)
{{
    unsigned char i, v;
    P0M0 = 0x00; P0M1 = 0x00;
    v = 0xFE;
    while (1)
    {{
        for (i = 0; i < 7; i++) {{ P0 = v; delay({spd}); v = _crol_(v, 1); }}
        for (i = 0; i < 7; i++) {{ P0 = v; delay({spd}); v = _cror_(v, 1); }}
    }}
}}"""
        ))

    # 2. 纯查表法花样跑马灯（零数码管代码）
    for pname, tab in [
        ("两端向中心对撞再扩散", "0x7E,0xBD,0xDB,0xE7,0xDB,0xBD,0x7E,0xFF"),
        ("能量条逐格蓄力与释放", "0xFE,0xFC,0xF8,0xF0,0xE0,0xC0,0x80,0x00"),
        ("奇偶交替与中心波纹", "0x55,0xAA,0xE7,0xC3,0x81,0x00,0x81,0xC3"),
    ]:
        for spd in [200, 250, 400]:
            records.append(mk_single(
                f"用查表法(code unsigned char)在 P0 口实现{pname}的花样跑马灯，每步 {spd}ms（@11.0592MHz）。",
                f"""#include <STC15.H>
#include <intrins.h>

code unsigned char pat[8] = {{{tab}}};

void Delay1ms(void)
{{
    unsigned char i, j;
    _nop_(); _nop_(); _nop_();
    i = 11; j = 190;
    do {{ while (--j); }} while (--i);
}}

void delay(unsigned int ms)
{{
    unsigned int k;
    for (k = 0; k < ms; k++) Delay1ms();
}}

void main(void)
{{
    unsigned char i;
    P0M0 = 0x00; P0M1 = 0x00;
    while (1)
    {{
        for (i = 0; i < 8; i++)
        {{
            P0 = pat[i];
            delay({spd});
        }}
    }}
}}"""
            ))

    # 3. 单键长短按非阻塞控跑马灯（零数码管代码，严格 C89）
    for key_s, pin in [("S4", "P3^2"), ("S5", "P3^3")]:
        records.append(mk_single(
            f"用 Timer0 (11.0592MHz 1T 1ms) 非阻塞控制 P0 跑马灯（每 200ms 移一位）：短按 {key_s}({pin}) 切换左移/右移方向，长按 {key_s} 超过 600ms 暂停或继续。",
            f"""#include <STC15.H>
#include <intrins.h>

sbit KEY = {pin};
volatile bit dir_right = 0;
volatile bit paused = 0;

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFE;
    AUXR |= 0x80;
    TMOD &= 0xF0;
    TL0 = 0xCD;
    TH0 = 0xD4;
    TF0 = 0;
    TR0 = 1;
    ET0 = 1;
    EA = 1;
    while (1);
}}

void Timer0_Isr(void) interrupt 1
{{
    static unsigned int hold = 0, ms = 0;
    static unsigned char led = 0xFE;
    static bit long_done = 0;

    if (KEY == 0)
    {{
        if (hold < 1000) hold++;
        if (hold == 600 && !long_done)
        {{
            long_done = 1;
            paused = !paused;
        }}
    }}
    else
    {{
        if (hold >= 20 && !long_done) dir_right = !dir_right;
        hold = 0;
        long_done = 0;
    }}

    if (!paused && ++ms >= 200)
    {{
        ms = 0;
        led = dir_right ? _cror_(led, 1) : _crol_(led, 1);
        P0 = led;
    }}
}}"""
        ))

    # 4. S2~S5 四独立按键控 P0 8位 LED（零数码管代码，严格 C89）
    records.append(mk_single(
        "不用串口，用 4 个独立按键 S2(P3^0)~S5(P3^3) 控制 P0 口 8 位 LED：S2 光标右移选灯、S3 翻转当前选中灯、S4 全亮、S5 全灭，带消抖。",
        """#include <STC15.H>

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P0 = 0xFF;
    AUXR |= 0x80;
    TMOD &= 0xF0;
    TL0 = 0xCD; TH0 = 0xD4;
    TF0 = 0; TR0 = 1; ET0 = 1; EA = 1;
    while (1);
}

void Timer0_Isr(void) interrupt 1
{
    static unsigned char seen = 0x0F, stable = 0x0F, cnt = 0;
    static unsigned char pos = 0, mask = 0x00;
    unsigned char raw, edge;

    raw = P3 & 0x0F;
    if (raw != seen) { seen = raw; cnt = 0; }
    else if (cnt < 20 && ++cnt == 20)
    {
        edge = stable & (unsigned char)(~raw);
        stable = raw;
        if (edge == 0x01)      pos = (pos + 1) & 7;
        else if (edge == 0x02) mask ^= (unsigned char)(1U << pos);
        else if (edge == 0x04) mask = 0xFF;
        else if (edge == 0x08) mask = 0x00;
        P0 = (unsigned char)(~mask);
    }
}"""
    ))

    # 5. 纯 RGB 软件 PWM 呼吸 + S5 切色（零数码管代码）
    records.append(mk_single(
        "用 Timer0 1ms 中断做软件 PWM 让 RGB 呼吸，按下 S5(P3^3) 在红(P3^6)、绿(P3^5)、蓝(P3^7)三色间循环切换。",
        """#include <STC15.H>

sbit GREEN = P3^5;
sbit RED   = P3^6;
sbit BLUE  = P3^7;
sbit KEY   = P3^3;

void main(void)
{
    P3M0 = 0x00; P3M1 = 0x00;
    RED = 1; GREEN = 1; BLUE = 1;
    AUXR |= 0x80;
    TMOD &= 0xF0;
    TL0 = 0xCD; TH0 = 0xD4;
    TF0 = 0; TR0 = 1; ET0 = 1; EA = 1;
    while (1);
}

void Timer0_Isr(void) interrupt 1
{
    static unsigned char phase = 0, duty = 0, step_cnt = 0, color = 0, hold = 0;
    static bit up = 1, locked = 0;

    if (KEY == 0)
    {
        if (hold < 20) hold++;
        else if (!locked) { locked = 1; color = (color + 1) % 3; }
    }
    else { hold = 0; locked = 0; }

    RED   = (color != 0 || phase >= duty);
    GREEN = (color != 1 || phase >= duty);
    BLUE  = (color != 2 || phase >= duty);

    if (++phase >= 10)
    {
        phase = 0;
        if (++step_cnt >= 6)
        {
            step_cnt = 0;
            if (up) { if (++duty >= 10) up = 0; }
            else    { if (--duty == 0)  up = 1; }
        }
    }
}"""
    ))

    # 6. 紧凑版电子钟 + 串口 HH MM SS 0xAA 设时（绝不超长截断！）
    for init_h, init_m in [(12, 0), (8, 30), (20, 15)]:
        records.append(mk_single(
            f"FM-15 数字电子钟（11.0592MHz，初始 {init_h:02d}:{init_m:02d}）：T0 1ms 扫描 4 位数码管显示 HHMM，LED0 秒闪，UART1(9600bps) 收到 4 字节 HH MM SS 0xAA 更新时间。",
            f"""#include <STC15.H>

#define LedDispPort P2
sbit COM1 = P4^1; sbit COM2 = P4^2; sbit COM3 = P4^4; sbit COM4 = P4^5;
sbit LED0 = P0^0;

code unsigned char seg[17] = {{0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF}};
volatile unsigned char HH = {init_h}, MM = {init_m}, SS = 0;
unsigned char rx[4], rx_i = 0;

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;
    SCON = 0x50; AUXR |= 0x05; T2L = 0xE0; T2H = 0xFE; AUXR |= 0x10; ES = 1;
    AUXR |= 0x80; TMOD &= 0xF0; TL0 = 0xCD; TH0 = 0xD4; TF0 = 0; TR0 = 1; ET0 = 1;
    EA = 1;
    while (1);
}}

void Timer0_Isr(void) interrupt 1
{{
    static unsigned int ms = 0;
    static unsigned char pos = 0;
    unsigned char d;
    if (++ms == 500) LED0 = 1;
    if (ms >= 1000)
    {{
        ms = 0; LED0 = 0;
        if (++SS >= 60) {{ SS = 0; if (++MM >= 60) {{ MM = 0; if (++HH >= 24) HH = 0; }} }}
    }}
    COM1 = 1; COM2 = 1; COM3 = 1; COM4 = 1;
    if (pos == 0)      {{ d = HH / 10; LedDispPort = seg[d]; COM1 = 0; }}
    else if (pos == 1) {{ d = HH % 10; LedDispPort = seg[d]; COM2 = 0; }}
    else if (pos == 2) {{ d = MM / 10; LedDispPort = seg[d]; COM3 = 0; }}
    else               {{ d = MM % 10; LedDispPort = seg[d]; COM4 = 0; }}
    pos = (pos + 1) & 3;
}}

void Uart1_Isr(void) interrupt 4
{{
    if (TI) TI = 0;
    if (RI)
    {{
        RI = 0;
        rx[rx_i++] = SBUF;
        if (rx_i >= 4)
        {{
            if (rx[3] == 0xAA && rx[0] < 24 && rx[1] < 60 && rx[2] < 60)
            {{
                HH = rx[0]; MM = rx[1]; SS = rx[2];
            }}
            rx_i = 0;
        }}
    }}
}}"""
        ))

    # 7. 三合一复合排错（单轮 + 多轮 Agent 修复轨迹！）
    for send_byte, led_mask in [("0x55", "0x7F"), ("0xAA", "0xFE"), ("0x33", "0x00")]:
        bad = f"""#include <STC15.H>
void main(){{
 SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1;
 for(int i=0;i<8;i++){{ P0=~(1<<i); }}
 P0={led_mask}; SBUF={send_byte}; while(!TI); TI=0; while(1);
}}"""
        fixed = f"""#include <STC15.H>

void main(void)
{{
    unsigned char i;
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE;
    AUXR &= 0xBF;
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = 0xFD;
    TL1 = 0xFD;
    TR1 = 1;
    for (i = 0; i < 8; i++)
    {{
        P0 = (unsigned char)(~(1U << i));
    }}
    P0 = {led_mask};
    SBUF = {send_byte};
    while (!TI);
    TI = 0;
    while (1);
}}"""
        # 单轮排错样本
        records.append(mk_single(
            f"修复下面 STC15 代码中的 3 个错误（高阻态未初始化、C99 for 声明报错、串口用 T1 忘记清 AUXR.0），实现 9600bps 串口发送 {send_byte} 并输出 P0={led_mask}：\n```c\n{bad}\n```",
            fixed
        ))
        # 多轮 Agent 检错 -> 修复轨迹样本
        records.append(mk_multiturn(
            f"在 STC15W4K32S4 (@11.0592MHz) 上用 T1 初始化 9600bps 串口发送 {send_byte} 并设置 P0={led_mask}。",
            bad,
            "1. 违反 Keil C51 (C89) 语法：禁止在 for(...) 循环内声明变量。\n"
            "2. 使用了 P0 口但未初始化 P0M0 = 0x00; P0M1 = 0x00;。\n"
            "3. 使用了 P3 口但未初始化 P3M0 = 0x00; P3M1 = 0x00;。\n"
            "4. 串口 1 使用 T1 必须执行 AUXR &= 0xFE; 清零 S1ST2！",
            fixed
        ))

    out_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "v5_multiturn_fix.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated {len(records)} v5 de-biased + multi-turn bugfix samples -> {out_path}")


if __name__ == "__main__":
    build_v5()
