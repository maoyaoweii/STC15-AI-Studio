# -*- coding: utf-8 -*-
"""
专门针对盲测暴露的 4 大弱项生成的补强样本（追加进 dataset/weak_area_boost.jsonl）：
1. FM-15 4 位数码管倒计时/计数（强制 P4M0=0xFF; P4M1=0x00; 且个十百千位顺序正确）
2. 串口 1 T1/T2 排错与指令收发（强制 SCON=0x50 + AUXR + interrupt 4 + RI/SBUF）
3. 外部中断 INT0/INT1 优先级抢占（明确 PX1 > PX0 与 PX0 > PX1，且明确 LED7=P0^7）
4. T0/T1 门控计数器（TMOD |= 0xC0 / 0x0C，TL1/TL0 取反送 P0）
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

SEG_DEF = (
    "unsigned char code LedDispCode[17] = {\n"
    "    0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,\n"
    "    0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF\n"
    "};"
)


def wrap_c(c):
    return f"```c\n{c.strip()}\n```"


def build_boost_samples():
    out = []

    # 1. 弱项 1：数码管倒计时 & 计数器（强化 P4M0=0xFF 与千百十个位对齐）
    for start_sec in [10, 30, 45, 60, 99, 120]:
        for end_led, led_pin, led_cn in [("RED", "P3^6", "红灯"), ("GREEN", "P3^5", "绿灯"), ("BLUE", "P3^7", "蓝灯")]:
            q = f"在 FM-15 学习板 4 位数码管上实现 {start_sec} 秒倒计时（显示 {start_sec:04d} 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后{led_cn}({led_pin})常亮。"
            code = f"""#include <STC15.H>

#define LedDispPort P2
sbit LedDispCom1 = P4^1;
sbit LedDispCom2 = P4^2;
sbit LedDispCom3 = P4^4;
sbit LedDispCom4 = P4^5;
sbit {end_led}_LED = {led_pin};

{SEG_DEF}
unsigned int sec_left = {start_sec};
unsigned char LedDispBuf[4];

void update_buf(void)
{{
    LedDispBuf[0] = (unsigned char)(sec_left / 1000);
    LedDispBuf[1] = (unsigned char)((sec_left / 100) % 10);
    LedDispBuf[2] = (unsigned char)((sec_left / 10) % 10);
    LedDispBuf[3] = (unsigned char)(sec_left % 10);
}}

void LedDisplay(void)
{{
    static unsigned char i = 0;
    LedDispCom1 = 1; LedDispCom2 = 1; LedDispCom3 = 1; LedDispCom4 = 1;
    LedDispPort = LedDispCode[LedDispBuf[i]];
    if (i == 0)      LedDispCom1 = 0;
    else if (i == 1) LedDispCom2 = 0;
    else if (i == 2) LedDispCom3 = 0;
    else             LedDispCom4 = 0;
    i++;
    if (i >= 4) i = 0;
}}

void Timer0_Init(void) // 1ms @11.0592MHz (1T)
{{
    AUXR |= 0x80;
    TMOD &= 0xF0;
    TL0 = 0xCD;
    TH0 = 0xD4;
    TF0 = 0;
    TR0 = 1;
    ET0 = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00; // P4 推挽输出，驱动数码管位选 PNP
    {end_led}_LED = 1;
    update_buf();
    Timer0_Init();
    EA = 1;
    while (1);
}}

void Timer0_Isr(void) interrupt 1
{{
    static unsigned int ms = 0;
    ms++;
    if (ms >= 1000)
    {{
        ms = 0;
        if (sec_left > 0)
        {{
            sec_left--;
            update_buf();
            if (sec_left == 0) {end_led}_LED = 0;
        }}
    }}
    LedDisplay();
}}"""
            out.append((q, wrap_c(code)))

    # 2. 弱项 2：串口 1 T1/T2 排错 + 收字符控制 LED/RGB（强化 SCON=0x50 + AUXR + interrupt 4 + RI/SBUF）
    for ch_on, ch_off, led_idx in [('A', 'B', 0), ('1', '0', 1), ('O', 'C', 7), ('R', 'S', 3)]:
        q = (
            f"下面 STC15 串口 1 用 T1 产生 9600bps (@11.0592MHz) 却收发无波形，请修复 AUXR 并用串口中断(interrupt 4)实现收到字符 '{ch_on}' 点亮 LED{led_idx}(P0^{led_idx})、收到 '{ch_off}' 熄灭：\n"
            f"```c\n#include <STC15.H>\nvoid main(){{ SCON=0x50; TMOD=0x20; TH1=TL1=0xFD; TR1=1; while(1); }}\n```"
        )
        code = f"""#include <STC15.H>

sbit TARGET_LED = P0^{led_idx};

void InitUART1_9600(void)
{{
    SCON = 0x50;                 // 模式 1，8位可变，允许接收
    PCON &= 0x7F;                // SMOD = 0
    AUXR &= 0xFE;                // S1ST2 = 0，串口 1 选择 T1 作波特率发生器
    AUXR &= 0xBF;                // T1x12 = 0，T1 为 12T 模式
    TMOD = (TMOD & 0x0F) | 0x20; // T1 模式 2（8位自动重装）
    TH1 = 0xFD;                  // 9600bps @11.0592MHz
    TL1 = 0xFD;
    TR1 = 1;
    ET1 = 0;
    ES = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    TARGET_LED = 1;
    InitUART1_9600();
    EA = 1;
    while (1);
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char ch;
    if (TI) TI = 0;
    if (RI)
    {{
        RI = 0;
        ch = SBUF;
        if (ch == '{ch_on}')      TARGET_LED = 0;
        else if (ch == '{ch_off}') TARGET_LED = 1;
    }}
}}"""
        out.append((q, wrap_c(code)))

    # 3. 弱项 3：INT0 / INT1 优先级精确配置（强化 PX0/PX1 方向与 sbit LED7 = P0^7）
    prio_cases = [
        ("INT1 优先级高于 INT0", 0, 1, 0, 7),
        ("INT0 优先级高于 INT1", 1, 0, 0, 7),
        ("INT1 优先级高于 INT0", 0, 1, 1, 6),
        ("INT0 优先级高于 INT1", 1, 0, 2, 5),
        ("INT0 与 INT1 同级（均低优先级）", 0, 0, 0, 7),
    ]
    for pdesc, px0, px1, l0, l1 in prio_cases:
        q = f"在 FM-15 (STC15W4K32S4) 上配置外部中断 INT0(S4/P3^2) 和 INT1(S5/P3^3) 为下降沿触发，要求 {pdesc}；INT0 翻转 LED{l0}(P0^{l0})，INT1 翻转 LED{l1}(P0^{l1})。"
        code = f"""#include <STC15.H>

sbit LED_A = P0^{l0};
sbit LED_B = P0^{l1};

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00; // 含 P0.6/P0.7 解除高阻态
    P3M0 = 0x00; P3M1 = 0x00;

    IT0 = 1; IE0 = 0; PX0 = {px0}; EX0 = 1;
    IT1 = 1; IE1 = 0; PX1 = {px1}; EX1 = 1;
    EA = 1;
    while (1);
}}

void isrINT0(void) interrupt 0
{{
    LED_A = ~LED_A;
}}

void isrINT1(void) interrupt 2
{{
    LED_B = ~LED_B;
}}"""
        out.append((q, wrap_c(code)))

    # 4. 弱项 4：T0 / T1 门控与非门控外部脉冲计数器（强化 TMOD 0xC0 / 0x40 / 0x0C / 0x04 与 P0 = ~TL1）
    counter_cases = [
        ("定时器 1 模式 0 对 T1(P3^5) 做门控计数（S5/INT1 门控），低 8 位取反显示到 P0", "TMOD = (TMOD & 0x0F) | 0xC0;", "TL1 = 0; TH1 = 0; TF1 = 0; TR1 = 1;", "P35 = P32;\n        P0 = ~TL1;"),
        ("定时器 1 模式 0 对 T1(P3^5) 做非门控外部脉冲计数，低 8 位 TL1 取反显示到 P0 口 LED", "TMOD = (TMOD & 0x0F) | 0x40;", "TL1 = 0; TH1 = 0; TF1 = 0; TR1 = 1;", "P0 = ~TL1;"),
        ("定时器 0 模式 0 对 T0(P3^4) 做门控计数（S4/INT0 门控），低 8 位 TL0 取反显示到 P0", "TMOD = (TMOD & 0xF0) | 0x0C;", "TL0 = 0; TH0 = 0; TF0 = 0; TR0 = 1;", "P0 = ~TL0;"),
        ("定时器 0 模式 0 对 T0(P3^4) 做非门控外部脉冲计数，低 8 位 TL0 取反显示到 P0 口 LED", "TMOD = (TMOD & 0xF0) | 0x04;", "TL0 = 0; TH0 = 0; TF0 = 0; TR0 = 1;", "P0 = ~TL0;"),
    ]
    for desc, tmod_line, init_line, loop_line in counter_cases:
        for pref in ["", "在 STC15W4K32S4 (FM-15 V2.0) 上，用 ", "请编写 STC15 计数器代码："]:
            q = f"{pref}{desc}。"
            code = f"""#include <STC15.H>

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    {tmod_line}
    {init_line}
    while (1)
    {{
        {loop_line}
    }}
}}"""
            out.append((q, wrap_c(code)))

    out_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "weak_area_boost.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for q, a in out:
            f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }, ensure_ascii=False) + "\n")
    print(f"Generated {len(out)} targeted weak-area boost samples -> {out_path}")


if __name__ == "__main__":
    build_boost_samples()
