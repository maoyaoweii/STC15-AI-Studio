# -*- coding: utf-8 -*-
"""
STC15W4K32S4 (FM-15 V2.0) 零依赖静态硬件 & Keil C51 (C89) Bug 检测器
无需安装 Keil 也能毫秒级查出 STC15 最致命的 9 类软硬件 Bug，供桌面 App / 命令行 Agent 多轮自动修复！
"""
import re

BAD_C99_FOR_RE = re.compile(r"for\s*\(\s*(?:int|unsigned|signed|char|long|short)\s+")


def check_stc15_code(code):
    """返回发现的所有 Bug 列表（空列表表示静态检测 100% 通过）"""
    bugs = []
    if not code or len(code.strip()) < 20:
        return ["代码为空或过短，请输出完整 C51 源码。"]

    # 1. 必须包含 STC15.H
    if not re.search(r"#include\s*<STC15\.H>", code, re.I):
        bugs.append("缺少头文件 #include <STC15.H>。")

    # 2. Keil C51 严格 C89：禁止在 for() 中声明变量
    if BAD_C99_FOR_RE.search(code):
        bugs.append("违反 Keil C51 (C89) 语法：禁止在 for(...) 循环内声明变量，请将循环变量声明移到函数或代码块最开头。")

    # 3. 括号平衡（防止长代码截断）
    if code.count("{") != code.count("}") or code.count("{") == 0:
        bugs.append(f"花括号不匹配（左括号 {code.count('{')} 个，右括号 {code.count('}')} 个），代码可能被截断。")

    # 4. 使用 _nop_ / _crol_ / _cror_ 必须包含 intrins.h
    if re.search(r"\b(_nop_|_crol_|_cror_)\s*\(", code) and not re.search(r"#include\s*<intrins\.h>", code, re.I):
        bugs.append("调用了 _nop_/_crol_/_cror_ 但缺少头文件 #include <intrins.h>。")

    # 5. PWM 高阻态防护：使用 P0 必须配置 P0M0 / P0M1
    if re.search(r"\bP0\b|P0\^", code) and not ("P0M0" in code and "P0M1" in code):
        bugs.append("使用了 P0 口（P0.6/P0.7 上电高阻态），但未在 main() 中初始化 P0M0 = 0x00; P0M1 = 0x00;。")

    # 6. PWM 高阻态防护：使用 P3^7 (蓝灯) 或 P3 必须配置 P3M0 / P3M1
    if re.search(r"\bP3\b|P3\^", code) and not ("P3M0" in code and "P3M1" in code):
        bugs.append("使用了 P3 口（P3.7 上电高阻态），但未在 main() 中初始化 P3M0 = 0x00; P3M1 = 0x00;。")

    # 7. FM-15 数码管位选 P4^1/2/4/5 必须推挽 P4M0 = 0xFF
    if re.search(r"\bP4\b|P4\^", code) and not re.search(r"P4M0\s*=\s*0x[fF]{2}", code):
        bugs.append("使用了 P4 口驱动 FM-15 数码管 PNP 位选，必须配置强推挽输出 P4M0 = 0xFF; P4M1 = 0x00;。")

    # 8. 串口 1 使用 T1 (TH1/TL1 + SCON) 必须清 AUXR.0 (S1ST2=0)
    if "SCON" in code and ("TH1" in code or "TL1" in code):
        has_auxr_clear = bool(re.search(
            r"AUXR\s*(?:&=\s*(?:0x[fF][eE]|~0x01|~1)|=\s*(?:0x00|0)\s*;)", code
        ))
        if not has_auxr_clear:
            bugs.append("串口 1 使用 T1 作波特率发生器时，因 STC15 的 AUXR 复位值为 0x01(默认 T2)，必须执行 AUXR &= 0xFE; 清零 S1ST2！")

    # 9. 禁止编造不存在的 P7 端口
    if re.search(r"\bP7\b", code):
        bugs.append("STC15W4K32S4 PDIP40 封装没有 P7 口，请勿使用 P7（LED7 应为 P0^7）。")

    # 10. 必须包含 main 函数
    if not re.search(r"\bmain\s*\(", code):
        bugs.append("缺少主函数 void main(void)，请输出完整的 C51 源程序。")

    return bugs
