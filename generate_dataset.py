# -*- coding: utf-8 -*-
"""
FM-15 V2.0 (STC15W4K32S4 Series) 专属高纯度 SFT 训练集生成器
严格适配 FM-15 V2.0 学习板原理图与《单片机原理及应用》实验 1~5 全部要求：
- 芯片：STC15W4K32S4 (1T 增强型 8051，内部 IRC 11.0592MHz / 12.000MHz)
- IO 初始化规范：PWM 相关口上电高阻，必须显式配置 P0M0/P0M1 ~ P4M0/P4M1
- 外设：
  * 8位 LED: P0^0 ~ P0^7 (低电平亮)
  * RGB 全彩 LED: GREEN=P3^5, RED=P3^6, BLUE=P3^7 (低电平亮)
  * 4独立按键: S2=P3^0, S3=P3^1, S4=P3^2(INT0), S5=P3^3(INT1) (低电平按下)
  * 4位共阳数码管: 段选 P2, 位选 COM1=P4^1, COM2=P4^2, COM3=P4^4, COM4=P4^5 (PNP 低导通, P4M0=0xFF推挽)
  * 串口 1: P3^0/RxD, P3^1/TxD (interrupt 4), AUXR 复位值为 0x01 (S1ST2=1)
- 覆盖：实验1(IO/流水灯/RGB七色/状态机按键)、实验2(INT0/INT1/优先级抢占/去抖)、
       实验3(T0 1ms/12T/1T/模式0 16位自动重装/T1门控计数器)、
       实验4(串口模式0/模式1 InitUART1/收发显示P0)、
       实验5(完整数字电子钟: 上电学号2s + HHMM/SS切换 + 串口 HH MM SS AA 设时)、
       以及 STC15 专属排错与 Keil C51 报错自修复样本。
"""
import json
import os
import random

SYSTEM_PROMPT = (
    "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
    "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
    "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
    "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
    "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
    "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
)

SEG_CODE_DEF = (
    "unsigned char code LedDispCode[17] = {\n"
    "    0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,\n"
    "    0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF\n"
    "};"
)

DELAY1MS_110592 = """void Delay1ms(void) //@11.0592MHz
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

void delay(unsigned int n)
{
    unsigned int i;
    for (i = 0; i < n; i++)
    {
        Delay1ms();
    }
}"""


def wrap_c(code):
    return f"```c\n{code.strip()}\n```"


def gen_exp1_io():
    """实验 1：LED 闪烁、P0 流水灯、RGB 七色跳变、按键状态机控制"""
    samples = []

    # 1.1 单颗 LED 闪烁（不同引脚和间隔）
    for bit_idx in [0, 1, 3, 7]:
        for ms in [100, 200, 500, 1000]:
            q = f"在 FM-15 学习板 (STC15W4K32S4 @11.0592MHz) 上，让 LED{bit_idx} (P0^{bit_idx}) 以 {ms}ms 间隔闪烁。"
            code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED_OUT = P0^{bit_idx};

{DELAY1MS_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    LED_OUT = 1;
    while (1)
    {{
        LED_OUT = 0;
        delay({ms});
        LED_OUT = 1;
        delay({ms});
    }}
}}"""
            samples.append((q, wrap_c(code)))

    # 1.2 P0 口流水灯（左移、右移、往返、对撞）
    for mode_cn, fn in [("左移", "_crol_"), ("右移", "_cror_")]:
        for ms in [100, 200, 300, 500]:
            q = f"在 STC15W4K32S4 上使用 P0 口实现 8 位 LED {mode_cn}流水灯，间隔 {ms}ms（@11.0592MHz）。"
            code = f"""#include <STC15.H>
#include <intrins.h>

{DELAY1MS_110592}

void main(void)
{{
    unsigned char val = 0xFE;
    P0M0 = 0x00; P0M1 = 0x00;
    while (1)
    {{
        P0 = val;
        delay({ms});
        val = {fn}(val, 1);
    }}
}}"""
            samples.append((q, wrap_c(code)))

    # 1.3 RGB 全彩 LED 七色跳变（红-绿-蓝-黄-品-青-白）
    for ms in [300, 500, 1000]:
        q = f"在 FM-15 学习板上用 RGB 全彩 LED（绿P3^5、红P3^6、蓝P3^7，低电平亮）实现红-绿-蓝-黄-品-青-白七色跳变，每种颜色保持 {ms}ms。"
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit GREEN = P3^5;
sbit RED   = P3^6;
sbit BLUE  = P3^7;

{DELAY1MS_110592}

void set_rgb(bit r, bit g, bit b)
{{
    RED = !r;
    GREEN = !g;
    BLUE = !b;
}}

void main(void)
{{
    P3M0 = 0x00; P3M1 = 0x00; // P3.7 上电高阻，必须设为准双向口
    while (1)
    {{
        set_rgb(1, 0, 0); delay({ms}); // 红
        set_rgb(0, 1, 0); delay({ms}); // 绿
        set_rgb(0, 0, 1); delay({ms}); // 蓝
        set_rgb(1, 1, 0); delay({ms}); // 黄
        set_rgb(1, 0, 1); delay({ms}); // 品红
        set_rgb(0, 1, 1); delay({ms}); // 青
        set_rgb(1, 1, 1); delay({ms}); // 白
    }}
}}"""
        samples.append((q, wrap_c(code)))

    # 1.4 按键直接控制 LED（按住亮、释放灭） & 按键切换 LED（按一次翻转，带消抖）
    for key_name, key_pin in [("S2", "P3^0"), ("S4", "P3^2"), ("S5", "P3^3")]:
        for led_idx in [0, 7]:
            q1 = f"用按键 {key_name} ({key_pin}) 直接控制 LED{led_idx} (P0^{led_idx})：按住亮、释放灭，带软件消抖。"
            code1 = f"""#include <STC15.H>
#include <intrins.h>

sbit LED_OUT = P0^{led_idx};
sbit KEY_IN  = {key_pin};

{DELAY1MS_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    LED_OUT = 1;
    while (1)
    {{
        if (KEY_IN == 0)
        {{
            delay(20);
            if (KEY_IN == 0) LED_OUT = 0;
        }}
        else
        {{
            LED_OUT = 1;
        }}
    }}
}}"""
            samples.append((q1, wrap_c(code1)))

            q2 = f"用按键 {key_name} ({key_pin}) 切换 LED{led_idx} (P0^{led_idx}) 亮灭：按一下亮、再按一下灭，释放保持状态（带消抖）。"
            code2 = f"""#include <STC15.H>
#include <intrins.h>

sbit LED_OUT = P0^{led_idx};
sbit KEY_IN  = {key_pin};

{DELAY1MS_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    LED_OUT = 1;
    while (1)
    {{
        if (KEY_IN == 0)
        {{
            delay(20);
            if (KEY_IN == 0)
            {{
                LED_OUT = ~LED_OUT;
                while (KEY_IN == 0);
                delay(20);
            }}
        }}
    }}
}}"""
            samples.append((q2, wrap_c(code2)))
    return samples


def gen_exp2_extint():
    """实验 2：外部中断 INT0/INT1、循环点亮 LED、中断优先级抢占、外部中断按键去抖"""
    samples = []

    # 2.1 外部中断基本实验（INT0 / INT1 下降沿触发依次循环点亮 P0 8个LED）
    for int_name, int_num, it_bit, ie_bit, ex_bit, px_bit in [
        ("INT0 (S4/P3^2)", 0, "IT0", "IE0", "EX0", "PX0"),
        ("INT1 (S5/P3^3)", 2, "IT1", "IE1", "EX1", "PX1"),
    ]:
        q = f"外部中断实验：配置 {int_name} 下降沿触发，每按一次按键依次循环点亮 P0 口 8 个 LED 中的一个。"
        code = f"""#include <STC15.H>

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    {it_bit} = 1; // 下降沿触发
    {ie_bit} = 0; // 清标志位
    {ex_bit} = 1; // 中断使能
    {px_bit} = 1; // 优先级设置
    EA = 1;
    while (1);
}}

void isr_ext(void) interrupt {int_num}
{{
    static unsigned char led_val = 0x01;
    P0 = ~led_val;
    led_val <<= 1;
    if (led_val == 0) led_val = 0x01;
}}"""
        samples.append((q, wrap_c(code)))

    # 2.2 外部中断优先级抢占实验（INT0 > INT1 与 INT1 > INT0）
    for prio_desc, px0_val, px1_val in [
        ("INT1 优先级高于 INT0（高优先级可抢占低优先级）", 0, 1),
        ("INT0 优先级高于 INT1（高优先级可抢占低优先级）", 1, 0),
        ("INT0 与 INT1 同级（同级不可互相抢占）", 0, 0),
    ]:
        q = (
            f"外部中断优先级实验：主循环 LED3(P0^3) 以 1Hz 闪烁；INT0(P3^2) 中断以 2Hz 闪烁 LED0(P0^0) 共 5 秒；"
            f"INT1(P3^3) 中断以 10Hz 闪烁 LED7(P0^7) 共 5 秒。请配置为：{prio_desc}。"
        )
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED0 = P0^0;
sbit LED3 = P0^3;
sbit LED7 = P0^7;

{DELAY1MS_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    IT0 = 1; IE0 = 0; PX0 = {px0_val}; EX0 = 1;
    IT1 = 1; IE1 = 0; PX1 = {px1_val}; EX1 = 1;
    EA = 1;

    while (1)
    {{
        LED3 = ~LED3;
        delay(500); // 1Hz
    }}
}}

void isrINT0(void) interrupt 0
{{
    unsigned char i;
    for (i = 0; i < 20; i++)
    {{
        LED0 = ~LED0;
        delay(250); // 2Hz, 共 5 秒
    }}
}}

void isrINT1(void) interrupt 2
{{
    unsigned char i;
    for (i = 0; i < 100; i++)
    {{
        LED7 = ~LED7;
        delay(50); // 10Hz, 共 5 秒
    }}
}}"""
        samples.append((q, wrap_c(code)))

    # 2.3 基于外部中断的按键消抖翻转 LED
    for key_s, pin, int_num, it_b, ie_b, ex_b in [
        ("S4", "P3^2", 0, "IT0", "IE0", "EX0"),
        ("S5", "P3^3", 2, "IT1", "IE1", "EX1"),
    ]:
        q = f"基于外部中断（{key_s}/{pin}）实现按键切换 LED0(P0^0) 亮灭，并在中断服务程序中加入 20ms 防抖与清标志位。"
        code = f"""#include <STC15.H>
#include <intrins.h>

sbit LED0 = P0^0;
sbit KEY  = {pin};

{DELAY1MS_110592}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    LED0 = 1;
    {it_b} = 1;
    {ie_b} = 0;
    {ex_b} = 1;
    EA = 1;
    while (1);
}}

void isr_key(void) interrupt {int_num}
{{
    delay(20);
    {ie_b} = 0;
    if (KEY == 0)
    {{
        LED0 = ~LED0;
    }}
}}"""
        samples.append((q, wrap_c(code)))
    return samples


def gen_exp3_timer_counter():
    """实验 3：STC15 定时器 T0 (12T/1T、模式0 16位自动重装)、方波输出、T1 门控二进制计数器"""
    samples = []

    # 3.1 STC15 T0 1ms 定时中断 @12.000MHz (12T) & @11.0592MHz (1T)
    timer_cfgs = [
        ("12.000MHz", "12T", "AUXR &= 0x7F;", "0xFC", "0x18"),
        ("11.0592MHz", "1T",  "AUXR |= 0x80;", "0xD4", "0xCD"),
        ("12.000MHz", "1T",  "AUXR |= 0x80;", "0xD1", "0x20"),
    ]
    for fosc, mode_t, auxr_line, th, tl in timer_cfgs:
        for slow_ms in [100, 250, 500, 1000]:
            q = f"利用 STC15W4K32S4 的定时器 0（{fosc}，{mode_t} 模式 0 16位自动重装）设计 1ms 定时中断：P3^5 每 1ms 翻转一次，P0^0 每 {slow_ms}ms 翻转一次。"
            code = f"""#include <STC15.H>

void Timer0_Init(void) // 1ms @{fosc} ({mode_t})
{{
    {auxr_line}
    TMOD &= 0xF0; // STC15 模式 0: 16 位自动重装
    TL0 = {tl};
    TH0 = {th};
    TF0 = 0;
    TR0 = 1;
    ET0 = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    Timer0_Init();
    EA = 1;
    while (1);
}}

void Timer0_Isr(void) interrupt 1
{{
    static unsigned int n = 0;
    P35 = ~P35;
    n++;
    if (n >= {slow_ms})
    {{
        n = 0;
        P00 = ~P00;
    }}
}}"""
            samples.append((q, wrap_c(code)))

    # 3.2 仿真方波：T0 模式 1（16位）与模式 2（8位自动重装）输出方波
    for period_us, half_us in [(200, 100), (400, 200), (100, 50)]:
        q = f"利用定时器 0 模式 2（8 位自动重装，12MHz 12T）在 P0^0 输出周期 {period_us}us、占空比 50% 的方波。"
        code = f"""#include <STC15.H>

sbit P00_OUT = P0^0;

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    AUXR &= 0x7F; // 12T
    TMOD = (TMOD & 0xF0) | 0x02; // 8 位自动重装
    TL0 = 256 - {half_us};
    TH0 = 256 - {half_us};
    TF0 = 0;
    ET0 = 1;
    TR0 = 1;
    EA = 1;
    while (1);
}}

void isrT0(void) interrupt 1
{{
    P00_OUT = ~P00_OUT;
}}"""
        samples.append((q, wrap_c(code)))

    # 3.3 计数器基本实验：T1 模式 0 门控计数（S4/P3^2 -> P3^5，S5/P3^3 门控，P0 二进制显示 ~TL1）
    q_cnt = (
        "计数器基本实验：利用 STC15 定时器 1 模式 0 对 T1 引脚(P3^5，软件将 P3^2 按键 S4 连到 P3^5)进行计数，"
        "用 INT1(P3^3 按键 S5) 做门控（按下停止计数、释放正常计数），计数结果低 8 位 TL1 在 P0 口 LED 上二进制显示（亮=1）。"
    )
    code_cnt = """#include <STC15.H>

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;

    // T1: GATE=1(门控), C/T=1(计数), 模式 0(16位自动重装) -> TMOD 高4位 1100
    TMOD = (TMOD & 0x0F) | 0xC0;
    TL1 = 0;
    TH1 = 0;
    TF1 = 0;
    ET1 = 1;
    TR1 = 1;
    EA = 1;

    while (1)
    {
        P35 = P32;
        P0 = ~TL1;
    }
}

void isrT1(void) interrupt 3
{
    ;
}"""
    samples.append((q_cnt, wrap_c(code_cnt)))
    return samples


def gen_exp4_uart():
    """实验 4：串口 1 模式 0 同步移位输出、模式 1 可变波特率 InitUART1(bps)、按键发送与接收显示到 P0"""
    samples = []

    # 4.1 串口模式 0 同步移位输出
    for val_hex in ["0x55", "0xAA", "0xF0"]:
        q = f"设置 STC15 串口 1 为工作模式 0（同步移位输出，@12MHz），每 10ms 查询法发送字节 {val_hex}。"
        code = f"""#include <STC15.H>

void Delay10ms(void) //@12.000MHz
{{
    unsigned char data i, j;
    i = 117;
    j = 184;
    do
    {{
        while (--j);
    }} while (--i);
}}

void main(void)
{{
    P3M0 = 0x00; P3M1 = 0x00;
    SCON = 0x00; // 串口模式 0
    EA = 0;
    while (1)
    {{
        SBUF = {val_hex};
        while (TI == 0);
        TI = 0;
        Delay10ms();
    }}
}}"""
        samples.append((q, wrap_c(code)))

    # 4.2 串口模式 1：InitUART1(bps) + S5 按键发送递增字节 + 中断接收显示 ~SBUF 到 P0
    for bps in [4800, 9600, 19200]:
        q = (
            f"在 STC15W4K32S4 (@11.0592MHz) 上编写串口 1 初始化函数 InitUART1({bps})（模式 1，8N1，用 T1 方式 2 产生波特率，注意清 AUXR.0）："
            f"按一次 S5(P3^3) 发送递增字节 0x00~0xFF；中断接收上位机 1 字节并取反显示到 P0 口 LED。"
        )
        code = f"""#include <STC15.H>
#include <intrins.h>

#define FOSC 11059200L
sbit S5 = P3^3;
unsigned char byteToSend = 0x00;

{DELAY1MS_110592}

void InitUART1(unsigned int bps)
{{
    SCON = 0x50;               // 模式 1，8位可变，允许接收
    PCON &= 0x7F;              // SMOD = 0
    ES = 1;
    PS = 0;
    AUXR &= 0xFE;              // S1ST2=0，选择 T1 作波特率发生器
    AUXR &= 0xBF;              // T1x12=0，T1 为 12T 模式
    TMOD = (TMOD & 0x0F) | 0x20; // T1 模式 2（8位自动重装）
    TH1 = 256 - FOSC / 12 / 32 / bps;
    TL1 = TH1;
    TR1 = 1;
    ET1 = 0;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    InitUART1({bps});
    EA = 1;
    while (1)
    {{
        if (S5 == 0)
        {{
            delay(20);
            if (S5 == 0)
            {{
                SBUF = byteToSend;
                byteToSend++;
                while (S5 == 0);
            }}
        }}
    }}
}}

void Uart1_Isr(void) interrupt 4
{{
    if (TI) TI = 0;
    if (RI)
    {{
        RI = 0;
        P0 = ~SBUF;
    }}
}}"""
        samples.append((q, wrap_c(code)))

    # 4.3 用 STC15 默认的定时器 T2 作串口 1 波特率发生器（支持 115200 / 9600）
    for bps, t2_val in [(9600, "65536 - (11059200L / 4 / 9600)"), (115200, "65536 - (11059200L / 4 / 115200)")]:
        q = f"使用 STC15 定时器 2 (T2, 1T模式, AUXR.0=1) 作为串口 1 波特率发生器（{bps}bps @11.0592MHz），实现串口中断回显并在 P0 显示收到的数据。"
        code = f"""#include <STC15.H>

void UART1_T2_Init(void)
{{
    SCON = 0x50;
    AUXR |= 0x01; // S1ST2=1: 串口1使用 T2
    AUXR |= 0x04; // T2x12=1: T2 为 1T 模式
    T2L = (unsigned char)({t2_val});
    T2H = (unsigned char)(({t2_val}) >> 8);
    AUXR |= 0x10; // T2R=1: 启动 T2
    ES = 1;
    EA = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    UART1_T2_Init();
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
        P0 = ~ch;
        SBUF = ch;
    }}
}}"""
        samples.append((q, wrap_c(code)))
    return samples


def gen_exp5_clock_and_seg():
    """实验 5：FM-15 数码管动态扫描 (P2段选 + P4.1/4.2/4.4/4.5位选) + 完整数字电子钟（含串口 HH MM SS AA 设时！）"""
    samples = []

    # 5.1 4 位数码管显示任意 4 位数字（如学号后4位）
    for d0, d1, d2, d3 in [(0, 1, 0, 8), (2, 0, 2, 6), (1, 5, 4, 8), (8, 8, 8, 8)]:
        q = f"在 FM-15 学习板 4 位共阳数码管（段选 P2，位选 P4^1/P4^2/P4^4/P4^5 推挽低导通）上用 Timer0 1ms 动态扫描显示 {d0}{d1}{d2}{d3}。"
        code = f"""#include <STC15.H>

#define LedDispPort P2
sbit LedDispCom1 = P4^1;
sbit LedDispCom2 = P4^2;
sbit LedDispCom3 = P4^4;
sbit LedDispCom4 = P4^5;

{SEG_CODE_DEF}
unsigned char LedDispBuf[4] = {{{d0}, {d1}, {d2}, {d3}}};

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
    P2M0 = 0x00; P2M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00; // P4 推挽驱动 PNP 三极管
    Timer0_Init();
    EA = 1;
    while (1);
}}

void Timer0_Isr(void) interrupt 1
{{
    LedDisplay();
}}"""
        samples.append((q, wrap_c(code)))

    # 5.2 实验 5 完整数字电子钟（补全串口 HH MM SS AA 设置时间：HEX 版 & BCD 版）
    for enc_name, parse_expr in [
        ("HEX 十六进制格式（如 13 12 06 AA -> 19:18:06）", "rx_buf[0]; m = rx_buf[1]; s = rx_buf[2];"),
        ("压缩 BCD 码格式（如 13 12 06 AA -> 13:12:06）", "(rx_buf[0] >> 4) * 10 + (rx_buf[0] & 0x0F); m = (rx_buf[1] >> 4) * 10 + (rx_buf[1] & 0x0F); s = (rx_buf[2] >> 4) * 10 + (rx_buf[2] & 0x0F);"),
    ]:
        q = (
            f"在 FM-15 V2.0 (STC15W4K32S4 @11.0592MHz) 上设计完整数字电子钟："
            f"(1) 上电显示学号后 4 位 0108 约 2 秒；(2) 24小时制走时，LED0(P0^0) 秒闪；"
            f"(3) 按键 S5(P3^3) 在时分(HHMM)与秒(__SS)间切换；"
            f"(4) 串口 1 (9600bps) 接收 4 字节帧 HH MM SS AA 设置时间，编码采用 {enc_name}。"
        )
        code = f"""#include <STC15.H>
#include <intrins.h>

#define FOSC 11059200L
#define LedDispPort P2
sbit LedDispCom1 = P4^1;
sbit LedDispCom2 = P4^2;
sbit LedDispCom3 = P4^4;
sbit LedDispCom4 = P4^5;
sbit LED_Blink   = P0^0;
sbit Key_S5      = P3^3;

{SEG_CODE_DEF}
unsigned char LedDispBuf[4] = {{0, 1, 0, 8}};
unsigned char dispMode = 0; // 0:学号 1:HHMM 2:__SS
unsigned char HH = 12, MM = 0, SS = 0;
unsigned char rx_buf[4];
unsigned char rx_idx = 0;

{DELAY1MS_110592}

void LedDisplay(void)
{{
    static unsigned char i = 0;
    if (dispMode == 0)
    {{
        LedDispBuf[0] = 0; LedDispBuf[1] = 1; LedDispBuf[2] = 0; LedDispBuf[3] = 8;
    }}
    else if (dispMode == 1)
    {{
        LedDispBuf[0] = HH / 10; LedDispBuf[1] = HH % 10;
        LedDispBuf[2] = MM / 10; LedDispBuf[3] = MM % 10;
    }}
    else
    {{
        LedDispBuf[0] = 16; LedDispBuf[1] = 16;
        LedDispBuf[2] = SS / 10; LedDispBuf[3] = SS % 10;
    }}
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

void UART1_Init(void) // 9600bps @11.0592MHz (T2 1T)
{{
    SCON = 0x50;
    AUXR |= 0x01; // S1ST2=1: 串口1使用 T2
    AUXR |= 0x04; // T2x12=1: 1T
    T2L = 0xE0;
    T2H = 0xFE;
    AUXR |= 0x10; // T2R=1
    ES = 1;
}}

void main(void)
{{
    P0M0 = 0x00; P0M1 = 0x00;
    P2M0 = 0x00; P2M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    P4M0 = 0xFF; P4M1 = 0x00;

    Timer0_Init();
    UART1_Init();
    EA = 1;

    dispMode = 0;
    delay(2000);
    dispMode = 1;

    while (1)
    {{
        if (Key_S5 == 0)
        {{
            delay(20);
            if (Key_S5 == 0)
            {{
                dispMode = (dispMode == 1) ? 2 : 1;
                while (Key_S5 == 0);
            }}
        }}
    }}
}}

void Timer0_Isr(void) interrupt 1
{{
    static unsigned int cnt = 0;
    cnt++;
    if (cnt == 500) LED_Blink = 1;
    if (cnt >= 1000)
    {{
        cnt = 0;
        LED_Blink = 0;
        SS++;
        if (SS >= 60)
        {{
            SS = 0;
            MM++;
            if (MM >= 60)
            {{
                MM = 0;
                HH++;
                if (HH >= 24) HH = 0;
            }}
        }}
    }}
    LedDisplay();
}}

void Uart1_Isr(void) interrupt 4
{{
    unsigned char dat, h, m, s;
    if (TI) TI = 0;
    if (RI)
    {{
        RI = 0;
        dat = SBUF;
        rx_buf[rx_idx++] = dat;
        if (rx_idx >= 4)
        {{
            if (rx_buf[3] == 0xAA)
            {{
                h = {parse_expr}
                if (h < 24 && m < 60 && s < 60)
                {{
                    HH = h; MM = m; SS = s;
                }}
            }}
            rx_idx = 0;
        }}
    }}
}}"""
        samples.append((q, wrap_c(code)))
    return samples


def gen_stc15_bugfixes():
    """STC15W4K32S4 专属常见坑 & Keil C51 报错修复样本"""
    bugs = [
        # 1. P0.6/P0.7 或 P3.7 高阻态导致 LED7 / 蓝灯不亮
        (
            "在 STC15W4K32S4 上运行下面代码，发现 LED7(P0^7) 和 RGB 蓝灯(P3^7) 完全不亮，请找出原因并修复：\n"
            "```c\n#include <STC15.H>\nsbit LED7=P0^7;\nsbit BLUE=P3^7;\nvoid main(){\n LED7=0;\n BLUE=0;\n while(1);\n}\n```",
            """#include <STC15.H>

sbit LED7 = P0^7;
sbit BLUE = P3^7;

void main(void)
{
    // STC15W4K32S4 上电后 PWM 相关 IO (含 P0.7, P3.7) 默认为高阻态，必须设为准双向或推挽
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    LED7 = 0;
    BLUE = 0;
    while (1);
}"""
        ),
        # 2. 串口 1 用 T1 作波特率发生器忘记清 AUXR.0 (S1ST2)
        (
            "下面 STC15 串口 1 代码配置了 Timer1 产生 9600 波特率，但串口完全收发乱码/无数据，请修复 AUXR 配置：\n"
            "```c\n#include <STC15.H>\nvoid InitUART1(){\n SCON=0x50;\n TMOD=(TMOD&0x0F)|0x20;\n TH1=0xFD; TL1=0xFD;\n TR1=1; ES=1; EA=1;\n}\nvoid main(){ InitUART1(); while(1); }\n```",
            """#include <STC15.H>

void InitUART1(void)
{
    SCON = 0x50;
    PCON &= 0x7F;
    AUXR &= 0xFE; // 关键：AUXR 复位值为 0x01(S1ST2=1 默认T2)，用 T1 必须清零 S1ST2
    AUXR &= 0xBF; // T1x12=0，设 T1 为 12T 模式
    TMOD = (TMOD & 0x0F) | 0x20;
    TH1 = 0xFD;   // 9600bps @11.0592MHz 12T
    TL1 = 0xFD;
    TR1 = 1;
    ET1 = 0;
    ES = 1;
    EA = 1;
}

void main(void)
{
    P3M0 = 0x00; P3M1 = 0x00;
    InitUART1();
    while (1);
}"""
        ),
        # 3. 外部中断 INT0/INT1 中断号写反
        (
            "下面代码中 INT0 和 INT1 中断号写反导致程序异常，请修复为 INT0(interrupt 0) 控制 LED0、INT1(interrupt 2) 控制 LED7：\n"
            "```c\n#include <STC15.H>\nsbit LED0=P0^0;\nsbit LED7=P0^7;\nvoid main(){ P0M0=0;P0M1=0; IT0=1;EX0=1; IT1=1;EX1=1; EA=1; while(1); }\nvoid isr0() interrupt 2 { LED0=~LED0; }\nvoid isr1() interrupt 0 { LED7=~LED7; }\n```",
            """#include <STC15.H>

sbit LED0 = P0^0;
sbit LED7 = P0^7;

void main(void)
{
    P0M0 = 0x00; P0M1 = 0x00;
    P3M0 = 0x00; P3M1 = 0x00;
    IT0 = 1; IE0 = 0; EX0 = 1;
    IT1 = 1; IE1 = 0; EX1 = 1;
    EA = 1;
    while (1);
}

void isrINT0(void) interrupt 0
{
    LED0 = ~LED0;
}

void isrINT1(void) interrupt 2
{
    LED7 = ~LED7;
}"""
        ),
        # 4. Keil C51 C141: for 循环内声明 int i
        (
            "Keil C51 编译报错：\n*** ERROR C141 IN LINE 5 OF main.c: syntax error near 'int'\n请修复为标准 Keil C51 代码：\n"
            "```c\n#include <STC15.H>\nvoid main(){\n P0M0=0; P0M1=0;\n for(int i=0;i<8;i++){ P0=~(1<<i); }\n while(1);\n}\n```",
            """#include <STC15.H>

void main(void)
{
    unsigned char i;
    P0M0 = 0x00; P0M1 = 0x00;
    for (i = 0; i < 8; i++)
    {
        P0 = ~(1 << i);
    }
    while (1);
}"""
        ),
        # 5. Keil C51 缺少 intrins.h 导致 _nop_ 报错
        (
            "Keil C51 编译报错：\n*** WARNING C206: '_nop_': missing function-prototype\n*** ERROR C267: '_nop_': requires ANSI-style prototype\n请修复：\n"
            "```c\n#include <STC15.H>\nvoid Delay1ms(){\n unsigned char i=11,j=190;\n _nop_();\n do{ while(--j); }while(--i);\n}\nvoid main(){ while(1) Delay1ms(); }\n```",
            """#include <STC15.H>
#include <intrins.h>

void Delay1ms(void)
{
    unsigned char i = 11, j = 190;
    _nop_();
    do
    {
        while (--j);
    } while (--i);
}

void main(void)
{
    while (1)
    {
        Delay1ms();
    }
}"""
        ),
        # 6. P4 口未设为推挽且 P4.2/P4.4/P4.5 上电高阻导致数码管不亮
        (
            "FM-15 学习板上 4 位数码管位选接在 P4^1/P4^2/P4^4/P4^5，下面代码烧进去后后 3 位数码管完全不亮，请修复：\n"
            "```c\n#include <STC15.H>\nvoid main(){\n P2M0=0; P2M1=0;\n P2=0xC0;\n P4=0x00;\n while(1);\n}\n```",
            """#include <STC15.H>

void main(void)
{
    P2M0 = 0x00; P2M1 = 0x00;
    // P4.2/P4.4/P4.5 上电默认为高阻态，且需驱动 PNP 三极管，必须配置为推挽输出
    P4M0 = 0xFF; P4M1 = 0x00;
    P2 = 0xC0;
    P4 &= ~0x36; // 拉低 P4.1, P4.2, P4.4, P4.5 导通 4 位共阳数码管
    while (1);
}"""
        ),
    ]
    return [(q, wrap_c(a)) for q, a in bugs]


def main():
    all_raw = []
    all_raw.extend(gen_exp1_io())
    all_raw.extend(gen_exp2_extint())
    all_raw.extend(gen_exp3_timer_counter())
    all_raw.extend(gen_exp4_uart())
    all_raw.extend(gen_exp5_clock_and_seg())
    all_raw.extend(gen_stc15_bugfixes())

    prefixes = [
        "",
        "针对 FM-15 V2.0 (STC15W4K32S4) 学习板，",
        "请用 Keil C51 (#include <STC15.H>) 编写完整代码：",
    ]
    seen = set()
    records = []
    for q, a in all_raw:
        use_prefs = [""] if ("报错" in q or "修复" in q or "不亮" in q or "乱码" in q) else prefixes[:3]
        for pref in use_prefs:
            full_q = pref + q
            if full_q in seen:
                continue
            seen.add(full_q)
            records.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": full_q},
                    {"role": "assistant", "content": a},
                ]
            })

    random.seed(42)
    random.shuffle(records)

    out_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "stc15w4k32s4_sft.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(records)} unique STC15W4K32S4 (FM-15 V2.0) SFT samples -> {out_path}")


if __name__ == "__main__":
    main()
