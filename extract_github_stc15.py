# -*- coding: utf-8 -*-
"""
从 GitHub 优质开源 STC15 仓库 (shuai132/STC15_LIB, leidawt/stc15_libs, wzsnb/STC15W4K32S4_595displayed)
提取高质量真实外设驱动代码（DHT11/DHT22/DS1302/LCD1602/LCD12864/PWM/PCA/EEPROM/ADC/SoftUART/74HC595），
清洗编码（GBK/UTF-8）、过滤过长/无效文件，生成通用的 STC15 外设驱动微调样本（不污染 FM-15 V2.0 板级引脚定义）。
"""
import os
import re
import json

ROOT = os.path.dirname(os.path.abspath(__file__))
GH_DIR = r"C:\Users\maoyaowei\.gemini\antigravity\brain\87e3b74a-921e-418a-8422-b2476fe17ac0\scratch\gh_stc15"

GH_SYS_PROMPT = (
    "你是专精 STC15 系列单片机（STC15W4K32S4 / STC15F2K60S2，Keil C51）的嵌入式驱动开发专家。"
    "擅长编写规范的 C89 外设驱动模块（ADC、PWM、PCA、EEPROM/IAP、UART、DHT11/DHT22、DS1302、LCD1602/12864、74HC595 等）。"
    "请直接输出清晰、结构完整、符合 Keil C51 规范的 C 代码。"
)

TARGETS = [
    ("stc15_libs/DHT11/DHT11.c", "请提供 STC15 单片机读取 DHT11 温湿度传感器的 Keil C51 驱动代码实现。"),
    ("stc15_libs/DHT22/DHT22.c", "请提供 STC15 单片机读取 DHT22(AM2302) 温湿度传感器的 Keil C51 驱动代码实现。"),
    ("stc15_libs/DS1302/DS1302.c", "请提供 STC15 单片机驱动 DS1302 实时时钟芯片（读写 BCD 时间）的 Keil C51 驱动代码。"),
    ("stc15_libs/LCD1602/LCD1602.c", "请提供 STC15 单片机驱动 LCD1602 字符液晶屏（写命令/写数据/显示字符串）的 Keil C51 驱动代码。"),
    ("stc15_libs/LCD12864/lcd12864.c", "请提供 STC15 单片机驱动 LCD12864 液晶屏的 Keil C51 驱动代码。"),
    ("stc15_libs/PWM/PWM.c", "请提供 STC15 系列单片机片内增强型硬件 PWM 模块初始化与占空比配置的 Keil C51 驱动代码。"),
    ("stc15_libs/ADC/ADC.c", "请提供 STC15 系列单片机片内 ADC 模块初始化与通道采样的 Keil C51 驱动代码。"),
    ("stc15_libs/KEY/key.c", "请提供 STC15 单片机独立按键状态机/消抖检测的 Keil C51 驱动代码。"),
    ("stc15_libs/SYS/GPIO.c", "请提供 STC15 系列单片机通用 GPIO 模式（准双向/推挽/高阻/开漏，PnM0/PnM1）配置库函数的 C51 代码。"),
    ("stc15_libs/SYS/delay.c", "请提供 STC15 单片机通用毫秒延时函数库（兼容不同主频）的 Keil C51 代码。"),
    ("stc15_libs/Runtime/timer.c", "请提供 STC15 系列单片机定时器 T0/T1/T2 通用配置库函数的 Keil C51 代码。"),
    ("stc15_libs/USART/USART1.C", "请提供 STC15 系列单片机串口 1（带环形缓冲/中断收发）的 Keil C51 驱动库代码。"),
    ("STC15_LIB/工程模版（库函数+UART）/Lib/src/STC15xx_EEPROM.c", "请提供 STC15 官方库风格的内部 EEPROM/IAP 扇区擦除与字节读写驱动代码（Keil C51）。"),
    ("STC15_LIB/工程模版（库函数+UART）/Lib/src/STC15xx_PCA.c", "请提供 STC15 官方库风格的 PCA 模块（捕获/高速输出/PWM）配置与中断驱动代码（Keil C51）。"),
    ("STC15_LIB/工程模版（库函数+UART）/Lib/src/STC15xx_Soft_UART.c", "请提供 STC15 单片机基于普通 IO 模拟软件串口发送（Soft UART）的 Keil C51 驱动代码。"),
    ("STC15_LIB/工程模版（库函数+UART）/Lib/src/STC15xx_Exti.c", "请提供 STC15 官方库风格的外部中断 INT0~INT4 通用初始化驱动代码（Keil C51）。"),
    ("STC15W4K32S4_595displayed/main.c", "请提供 STC15W4K32S4 + 74HC595 8位数码管与矩阵键盘秒表的主程序框架（Keil C51）。"),
    ("STC15W4K32S4_595displayed/fun.c", "请提供 STC15W4K32S4 驱动 74HC595 串转并数码管及 4x4 矩阵键盘扫描的功能函数代码（Keil C51）。"),
]


def read_text_auto(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8", "gb18030", "gbk", "latin1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def main():
    samples = []
    for rel, prompt in TARGETS:
        full = os.path.join(GH_DIR, rel.replace("/", os.sep))
        if not os.path.exists(full):
            print(f"  [SKIP] Not found: {rel}")
            continue
        code = read_text_auto(full).replace("\r\n", "\n").strip()
        if len(code) < 120 or len(code) > 5500:
            print(f"  [SKIP] Length out of range ({len(code)}): {rel}")
            continue
        # 过滤 C99 写法，确保 C89 规范
        if re.search(r"for\s*\(\s*(?:int|unsigned|char)\s+", code):
            print(f"  [SKIP] Has C99 for-init: {rel}")
            continue

        samples.append({
            "messages": [
                {"role": "system", "content": GH_SYS_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"```c\n{code}\n```"},
            ]
        })
        print(f"  [OK] {rel} ({len(code)} chars)")

    out_path = os.path.join(ROOT, "dataset", "v6_github_drivers.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"\n[DONE] Extracted {len(samples)} high-quality GitHub STC15 driver samples -> {out_path}")


if __name__ == "__main__":
    main()
