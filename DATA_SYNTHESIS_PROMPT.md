# DeepSeek / ChatGPT 高质量 STC15W4K32S4 (FM-15 V2.0) 训练数据合成提示词

将下面整段提示词直接发给 **DeepSeek-R1 / DeepSeek-V3 / ChatGPT**，每次批量生成 **20~30 条**纯 JSONL 样本，粘贴保存到 `e:\实验2026\ExpC2021\mcu_agent\dataset\extra_llm.jsonl`，然后运行：
```powershell
python e:\实验2026\ExpC2021\mcu_agent\merge_and_validate.py
```
即可自动校验 C51 语法、去重并合并进 `dataset\stc15w4k32s4_sft_merged.jsonl`！

---

## 直接复制以下提示词发给 DeepSeek / ChatGPT：

```text
你是资深 STC15 单片机嵌入式专家，现在请为我批量合成高质量的微调数据（严格 JSONL 格式，每行一个合法 JSON 对象，不要用 Markdown 代码块包裹，直接输出纯 JSONL 行）。

【目标硬件严格约束：FM-15 V2.0 (STC15W4K32S4 Series)】
- 芯片：STC15W4K32S4（PDIP40，1T 增强型 8051，头文件 #include <STC15.H>，使用 _nop_() 需 #include <intrins.h>）
- 常用内部 IRC 时钟：11.0592MHz（或 12.000MHz）
  - 1ms 延时 @11.0592MHz：i=11; j=190; do{ while(--j); }while(--i);
  - Timer0 1ms (1T模式0, @11.0592MHz)：AUXR |= 0x80; TMOD &= 0xF0; TL0 = 0xCD; TH0 = 0xD4; TF0 = 0; TR0 = 1; ET0 = 1;
  - Timer0 1ms (12T模式0, @12.000MHz)：AUXR &= 0x7F; TMOD &= 0xF0; TL0 = 0x18; TH0 = 0xFC; TF0 = 0; TR0 = 1; ET0 = 1;
- IO 端口模式铁律（绝对不能漏！）：
  - STC15W4K32S4 上电后所有 PWM 相关口（P0.6/P0.7/P1.6/P1.7/P2.1/P2.2/P2.3/P2.7/P3.7/P4.2/P4.4/P4.5）默认为高阻态，必须在 main 开头显式初始化 PnM0/PnM1！
  - P0/P1/P2/P3 准双向：PnM0=0x00; PnM1=0x00;
  - P4 驱动数码管 PNP 三极管：推挽输出 P4M0=0xFF; P4M1=0x00;
- FM-15 V2.0 外设引脚：
  1. 8 位 LED (D0~D7)：P0^0~P0^7（低电平亮）
  2. RGB 全彩 LED（共阳）：GREEN=P3^5，RED=P3^6，BLUE=P3^7（低电平亮）
  3. 4 个独立按键（低电平按下）：S2=P3^0(RxD)、S3=P3^1(TxD)、S4=P3^2(INT0, interrupt 0)、S5=P3^3(INT1, interrupt 2)
  4. 4 位共阳数码管 (DG1)：段选 P2（0~9,A~F,灭：{0xC0,0xF9,0xA4,0xB0,0x99,0x92,0x82,0xF8,0x80,0x90,0x88,0x83,0xC6,0xA1,0x86,0x8E,0xFF}），位选 COM1=P4^1、COM2=P4^2、COM3=P4^4、COM4=P4^5（PNP 低电平导通）
  5. 串口 1 (UART1)：P3^0/RxD, P3^1/TxD, interrupt 4；AUXR 复位值为 0x01（S1ST2=1 默认用 T2，若用 T1 必须 AUXR &= 0xFE; AUXR &= 0xBF;）
- 编译器规范：Keil C51（严格 C89，局部变量必须在函数/代码块最开头声明，严禁 `for (int i=0; ...)`！）

【输出格式要求】
每行严格按如下 OpenAI messages 格式输出 1 条完整样本（请本次一次性生成 20 条）：
{"messages": [{"role": "system", "content": "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"}, {"role": "user", "content": "具体的单片机编程需求或 Keil C51/STC15 报错修复问题"}, {"role": "assistant", "content": "```c\n完整可直接用 Keil C51 编译的 C 代码\n```"}]}

【本批次主题（覆盖 20 条不同题目）】
- 综合应用（12 条）：例如 S4/S5 按键控制 RGB 切色+数码管显示颜色编号、电子秒表（S4启停/S5清零+数码管显示分秒）、串口命令控制 P0 流水灯方向与速度、串口设置倒计时并数码管显示、T0 1ms 非阻塞多任务（RGB 呼吸 + 流水灯 + 数码管计数）、STC15 内部 10 位 ADC 读取电位器并在数码管显示电压/数值、STC15 硬件 PWM 调光等。
- STC15 & Keil C51 排错修复（8 条）：忘记配置高阻态 PnM0/PnM1 导致 P0.7/P3.7/P4.5 不亮、忘记清 AUXR.0 导致串口 T1 不工作、C141 变量声明报错、缺 intrins.h、INT0/INT1 中断号写反、Timer0 1T/12T 初值算错、串口未软件清 RI/TI 导致死循环等。

现在开始直接输出 20 行纯 JSONL：
```
