# STC15 AI Studio (FM-15 V2.0 / STC15W4K32S4 本地离线单片机编程 Agent)

面向 **Win7 4GB 老电脑** 与 **Win10/11** 的超轻量本地单片机 AI 编程助手与微调框架，专为 **STC15W4K32S4 系列（FM-15 V2.0 学习板）** 定制后训练。

## 核心亮点
- **极致轻量离线运行**：基于 `Qwen2.5-Coder-0.5B-Instruct`（全量微调 `v4`，导出 `Q8_0` 仅 ~531 MB）与 `Qwen2.5-Coder-1.5B-Instruct`（高秩 LoRA `r=32`），在 **Win7 4GB 纯 CPU 老电脑**上即可流畅离线运行。
- **95% 严格盲测准确率（19/20）**：深度掌握 FM-15 V2.0 硬件规范（`#include <STC15.H>`、PWM 高阻态 `PnM0/PnM1` 初始化、P4 推挽驱动共阳数码管、1T/12T 定时器、AUXR 串口 T1/T2 切换、Keil C89 语法）。
- **轻量桌面 App（仅 ~20MB 内存）**：纯 `tkinter` 深色桌面端 `app/stc15_studio_app.py`，集成 **AI 生成代码 → Keil C51 静默编译 → 报错自动循环自修复 → `stcgal` 一键烧录** 全闭环。

## 目录结构
- `app/stc15_studio_app.py` — 桌面端 App 主程序（双击 `run_app.bat` 启动）
- `agent/mcu_agent.py` — 纯命令行版编译+烧录闭环 Agent（4GB 老机最省内存）
- `board_profile.json` — FM-15 V2.0 (`STC15W4K32S4`) 硬件引脚、Keil 与烧录参数
- `generate_dataset.py` / `generate_boost_samples.py` / `merge_and_validate.py` — 专属 SFT 数据集构建与校验脚本
- `dataset/stc15w4k32s4_sft_merged.jsonl` — 293 条高纯度 STC15W4K32S4 微调数据集
- `DATA_SYNTHESIS_PROMPT.md` — 供 DeepSeek / ChatGPT 批量合成高质量 STC15 样本的提示词模板
- `train_qwen05b_modelscope.ipynb` / `train_15b_only.py` / `reinforce_v4_2048ctx.py` — 魔搭社区 GPU 一键微调、强化与评测脚本

## 快速使用
1. 将导出的 `stc15w4k32s4-qwen05b-v4-q8_0.gguf`（或 `1.5B` 版）与 `llama-server.exe` 放在项目根目录；
2. 双击 `run_app.bat` 打开 **STC15 AI Studio**；
3. 点击顶部 **▶ 启动本地引擎**，选择左侧快捷实验模板或输入你的单片机需求，点击 **🔁 生成+编译+自动修错**，通过后点击 **⚡ 烧录到板子** 即可！
