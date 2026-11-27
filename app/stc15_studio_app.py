# -*- coding: utf-8 -*-
"""
STC15 AI Studio — 面向 Win7 4GB 老电脑 & Win10/11 的超轻量本地单片机 AI 编程桌面 App
技术栈：Python 标准库 tkinter + urllib + subprocess（内存占用仅 ~20MB，零重依赖）
核心功能：
  1. 一键管理本地 llama-server.exe（加载微调后的 STC15W4K32S4 0.5B/1.5B GGUF 模型）
  2. 自然语言生成 FM-15 V2.0 (STC15W4K32S4) 规范 Keil C51 代码
  3. 一键 Keil C51 静默编译，报错自动喂回本地模型循环自修复（最多 3 轮）
  4. 一键 stcgal (-P stc15) 烧录到开发板
"""
import json
import os
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
import urllib.request

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from agent.stc15_checker import check_stc15_code
PROFILE_PATH = os.path.join(ROOT_DIR, "board_profile.json")
BUILD_DIR = os.path.join(ROOT_DIR, "build_tmp")

QUICK_TEMPLATES = [
    ("RGB 七色跳变", "在 FM-15 学习板上用 RGB 全彩 LED（绿P3^5、红P3^6、蓝P3^7）实现红-绿-蓝-黄-品-青-白七色跳变，每种颜色保持 500ms。"),
    ("P0 流水灯", "在 STC15W4K32S4 上使用 P0 口实现 8 位 LED 左移流水灯，间隔 200ms（@11.0592MHz）。"),
    ("60s 数码管倒计时", "在 FM-15 学习板 4 位数码管上实现 60 秒倒计时（显示 0060 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后红灯常亮。"),
    ("INT0/INT1 优先级", "配置 INT0(S4) 和 INT1(S5) 为下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0(P0^0)，INT1 翻转 LED7(P0^7)。"),
    ("串口 9600 控制", "在 STC15W4K32S4 (@11.0592MHz) 上初始化串口 1 (9600bps, T1模式2, 清AUXR.0)，用串口中断收到 'A' 点亮 LED0(P0^0)，收到 'B' 熄灭。"),
    ("数字电子钟", "在 FM-15 V2.0 上设计数字电子钟：上电显示 2026 两秒，24小时制走时，LED0 秒闪，S5 切换时分/秒，串口 9600 接收 HH MM SS AA (BCD) 设时。"),
]


class STC15StudioApp:
    def __init__(self, root):
        self.root = root
        self.root.title("STC15 AI Studio — FM-15 V2.0 本地离线单片机编程助手")
        self.root.geometry("1120x720")
        self.root.configure(bg="#1E1E2E")

        self.profile = self._load_profile()
        self.server_proc = None
        self.last_hex_path = None
        self.is_busy = False

        self._setup_styles()
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _load_profile(self):
        if os.path.exists(PROFILE_PATH):
            with open(PROFILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return {
            "board_name": "FM-15 V2.0 (STC15W4K32S4)",
            "mcu": "STC15W4K32S4",
            "header": "#include <STC15.H>",
            "compiler": {
                "c51_path": "C:\\Keil_v5\\C51\\BIN\\C51.exe",
                "bl51_path": "C:\\Keil_v5\\C51\\BIN\\BL51.exe",
                "oh51_path": "C:\\Keil_v5\\C51\\BIN\\OH51.exe",
            },
            "flasher": {"protocol": "stc15", "port": "COM5", "baudrate": 115200, "auto_reset": False},
            "peripherals": {
                "led_8bit": "P0^0~P0^7(低亮)",
                "rgb_led": "绿P3^5/红P3^6/蓝P3^7(低亮)",
                "keys_4": "S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)",
                "seg_4digit": "段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4M0=0xFF,P4M1=0x00)",
                "uart1": "P3^0/P3^1(interrupt 4, AUXR复位值0x01默认T2)",
            },
        }

    def _system_prompt(self):
        return (
            "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。"
            "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；"
            "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；"
            "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；"
            "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。"
            "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
        )

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#1E1E2E")
        style.configure("TLabel", background="#1E1E2E", foreground="#CDD6F4", font=("Microsoft YaHei UI", 9))
        style.configure("Header.TLabel", background="#181825", foreground="#89B4FA", font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("TButton", background="#313244", foreground="#CDD6F4", borderwidth=0, padding=5, font=("Microsoft YaHei UI", 9))
        style.map("TButton", background=[("active", "#45475A")])
        style.configure("Accent.TButton", background="#89B4FA", foreground="#11111B", font=("Microsoft YaHei UI", 9, "bold"))
        style.map("Accent.TButton", background=[("active", "#B4BEFE")])
        style.configure("Success.TButton", background="#A6E3A1", foreground="#11111B", font=("Microsoft YaHei UI", 9, "bold"))
        style.map("Success.TButton", background=[("active", "#94E2D5")])

    def _build_ui(self):
        # 顶部配置栏
        top = tk.Frame(self.root, bg="#181825", padx=10, pady=8)
        top.pack(fill=tk.X)

        tk.Label(top, text="STC15 AI Studio", bg="#181825", fg="#89B4FA", font=("Microsoft YaHei UI", 12, "bold")).pack(side=tk.LEFT, padx=(0, 14))

        tk.Label(top, text="模型(.gguf):", bg="#181825", fg="#BAC2DE", font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value=os.path.join(ROOT_DIR, "stc15w4k32s4-qwen05b-v4-q8_0.gguf"))
        tk.Entry(top, textvariable=self.model_var, width=32, bg="#313244", fg="#CDD6F4", insertbackground="#CDD6F4", relief=tk.FLAT).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="选择", command=self._pick_model).pack(side=tk.LEFT, padx=(0, 8))

        self.srv_btn = ttk.Button(top, text="▶ 启动本地引擎", style="Accent.TButton", command=self._toggle_server)
        self.srv_btn.pack(side=tk.LEFT, padx=(0, 12))

        tk.Label(top, text="串口:", bg="#181825", fg="#BAC2DE", font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.port_var = tk.StringVar(value=self.profile.get("flasher", {}).get("port", "COM5"))
        tk.Entry(top, textvariable=self.port_var, width=7, bg="#313244", fg="#CDD6F4", insertbackground="#CDD6F4", relief=tk.FLAT).pack(side=tk.LEFT, padx=4)

        tk.Label(top, text="波特率:", bg="#181825", fg="#BAC2DE", font=("Microsoft YaHei UI", 9)).pack(side=tk.LEFT)
        self.baud_var = tk.StringVar(value=str(self.profile.get("flasher", {}).get("baudrate", 115200)))
        tk.Entry(top, textvariable=self.baud_var, width=8, bg="#313244", fg="#CDD6F4", insertbackground="#CDD6F4", relief=tk.FLAT).pack(side=tk.LEFT, padx=4)

        self.status_lbl = tk.Label(top, text="● 引擎未启动", bg="#181825", fg="#F38BA8", font=("Microsoft YaHei UI", 9, "bold"))
        self.status_lbl.pack(side=tk.RIGHT, padx=6)

        # 中间主区域（左右分栏）
        main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#1E1E2E", sashwidth=5, sashrelief=tk.FLAT)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # 左侧：需求输入 + 快捷实验模板
        left = tk.Frame(main_pane, bg="#1E1E2E")
        main_pane.add(left, minsize=320, width=380)

        tk.Label(left, text="FM-15 V2.0 快捷实验模板", bg="#1E1E2E", fg="#A6E3A1", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(0, 4))
        tpl_frame = tk.Frame(left, bg="#1E1E2E")
        tpl_frame.pack(fill=tk.X, pady=(0, 8))
        for idx, (label, prompt_text) in enumerate(QUICK_TEMPLATES):
            btn = ttk.Button(tpl_frame, text=label, command=lambda p=prompt_text: self._fill_prompt(p))
            btn.grid(row=idx // 2, column=idx % 2, sticky="ew", padx=3, pady=3)
        tpl_frame.columnconfigure(0, weight=1)
        tpl_frame.columnconfigure(1, weight=1)

        tk.Label(left, text="输入单片机编程需求（或粘贴 Keil 报错）:", bg="#1E1E2E", fg="#CDD6F4", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(4, 4))
        self.prompt_box = scrolledtext.ScrolledText(left, height=10, bg="#181825", fg="#CDD6F4", insertbackground="#CDD6F4", font=("Microsoft YaHei UI", 10), relief=tk.FLAT, padx=8, pady=8)
        self.prompt_box.pack(fill=tk.BOTH, expand=True)

        action_bar = tk.Frame(left, bg="#1E1E2E", pady=8)
        action_bar.pack(fill=tk.X)
        self.gen_btn = ttk.Button(action_bar, text="✨ AI 生成 C51 代码", style="Accent.TButton", command=self._on_generate)
        self.gen_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        self.auto_btn = ttk.Button(action_bar, text="🔁 生成+编译+自动修错", style="Success.TButton", command=self._on_auto_loop)
        self.auto_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        # 右侧：代码编辑器 + 底部编译/烧录日志
        right = tk.PanedWindow(main_pane, orient=tk.VERTICAL, bg="#1E1E2E", sashwidth=5)
        main_pane.add(right, minsize=500)

        code_frame = tk.Frame(right, bg="#1E1E2E")
        right.add(code_frame, height=430)

        code_bar = tk.Frame(code_frame, bg="#1E1E2E")
        code_bar.pack(fill=tk.X, pady=(0, 4))
        tk.Label(code_bar, text="C51 源码编辑器 (STC15W4K32S4)", bg="#1E1E2E", fg="#89B4FA", font=("Microsoft YaHei UI", 9, "bold")).pack(side=tk.LEFT)
        ttk.Button(code_bar, text="💾 保存 .c", command=self._save_code).pack(side=tk.RIGHT, padx=3)
        ttk.Button(code_bar, text="⚡ 烧录到板子 (stcgal)", command=self._on_flash).pack(side=tk.RIGHT, padx=3)
        ttk.Button(code_bar, text="🛠 Keil C51 编译", command=self._on_compile_only).pack(side=tk.RIGHT, padx=3)

        self.code_box = scrolledtext.ScrolledText(code_frame, bg="#11111B", fg="#A6E3A1", insertbackground="#CDD6F4", font=("Consolas", 10), relief=tk.FLAT, padx=10, pady=8)
        self.code_box.pack(fill=tk.BOTH, expand=True)

        log_frame = tk.Frame(right, bg="#1E1E2E")
        right.add(log_frame, height=180)
        tk.Label(log_frame, text="编译 / 烧录 / 引擎输出日志", bg="#1E1E2E", fg="#F9E2AF", font=("Microsoft YaHei UI", 9, "bold")).pack(anchor=tk.W, pady=(2, 2))
        self.log_box = scrolledtext.ScrolledText(log_frame, bg="#181825", fg="#BAC2DE", font=("Consolas", 9), relief=tk.FLAT, padx=8, pady=6)
        self.log_box.pack(fill=tk.BOTH, expand=True)

        self._log("欢迎使用 STC15 AI Studio！请先点击上方【▶ 启动本地引擎】加载 .gguf 模型，或直接点击左侧快捷模板。")

    def _log(self, msg):
        def _append():
            self.log_box.insert(tk.END, msg + "\n")
            self.log_box.see(tk.END)
        self.root.after(0, _append)

    def _fill_prompt(self, text):
        self.prompt_box.delete("1.0", tk.END)
        self.prompt_box.insert("1.0", text)

    def _pick_model(self):
        p = filedialog.askopenfilename(title="选择 GGUF 模型文件", filetypes=[("GGUF Model", "*.gguf"), ("All Files", "*.*")])
        if p:
            self.model_var.set(p)

    def _toggle_server(self):
        if self.server_proc and self.server_proc.poll() is None:
            self.server_proc.terminate()
            self.server_proc = None
            self.srv_btn.config(text="▶ 启动本地引擎")
            self.status_lbl.config(text="● 引擎已停止", fg="#F38BA8")
            self._log("[Engine] 已停止本地 llama-server。")
            return

        model_path = self.model_var.get().strip()
        server_exe = os.path.join(ROOT_DIR, "llama-server.exe")
        if not os.path.exists(server_exe):
            messagebox.showwarning("缺少引擎", f"未在 {ROOT_DIR} 找到 llama-server.exe。\n如果你已在后台手动启动了 8080 端口服务，可直接点击生成。")
            return
        if not os.path.exists(model_path):
            messagebox.showwarning("未找到模型", f"未找到模型文件：\n{model_path}")
            return

        cmd = [server_exe, "-m", model_path, "-c", "2048", "-ctk", "q8_0", "-ctv", "q8_0", "--port", "8080"]
        try:
            self.server_proc = subprocess.Popen(cmd, cwd=ROOT_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.srv_btn.config(text="■ 停止引擎")
            self.status_lbl.config(text="● 引擎运行中 (:8080)", fg="#A6E3A1")
            self._log(f"[Engine] 已启动本地引擎 (Win7 4GB 省内存模式): {os.path.basename(model_path)}")
        except Exception as e:
            messagebox.showerror("启动失败", str(e))

    def _call_llm(self, messages):
        url = os.environ.get("MCU_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
        payload = json.dumps({
            "model": "stc15w4k32s4",
            "messages": messages,
            "temperature": 0.15,
            "max_tokens": 1280,
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    @staticmethod
    def _extract_code(text):
        m = re.search(r"```(?:c|C)?\s*\n(.*?)```", text, re.S)
        return m.group(1).strip() if m else text.strip()

    def _set_code(self, code):
        def _upd():
            self.code_box.delete("1.0", tk.END)
            self.code_box.insert("1.0", code)
        self.root.after(0, _upd)

    def _compile_code(self, code):
        os.makedirs(BUILD_DIR, exist_ok=True)
        c_path = os.path.join(BUILD_DIR, "main.c")
        with open(c_path, "w", encoding="gbk", errors="ignore") as f:
            f.write(code)
        comp = self.profile["compiler"]
        if not os.path.exists(comp["c51_path"]):
            return False, f"未找到 Keil 编译器: {comp['c51_path']}（请在 board_profile.json 中修改路径）", None

        cmds = [
            [comp["c51_path"], c_path],
            [comp["bl51_path"], os.path.join(BUILD_DIR, "main.obj"), "TO", os.path.join(BUILD_DIR, "main")],
            [comp["oh51_path"], os.path.join(BUILD_DIR, "main")],
        ]
        logs = []
        for cmd in cmds:
            p = subprocess.run(cmd, cwd=BUILD_DIR, capture_output=True, text=True, errors="ignore")
            logs.append(p.stdout + "\n" + p.stderr)
            if p.returncode >= 2:
                return False, "\n".join(logs), None
        hex_p = os.path.join(BUILD_DIR, "main.hex")
        if os.path.exists(hex_p):
            self.last_hex_path = hex_p
            return True, "\n".join(logs), hex_p
        return False, "\n".join(logs), None

    def _on_generate(self):
        if self.is_busy:
            return
        req = self.prompt_box.get("1.0", tk.END).strip()
        if not req:
            messagebox.showinfo("提示", "请先输入编程需求或点击左侧快捷模板。")
            return
        self.is_busy = True
        threading.Thread(target=self._worker_generate, args=(req, False), daemon=True).start()

    def _on_auto_loop(self):
        if self.is_busy:
            return
        req = self.prompt_box.get("1.0", tk.END).strip()
        if not req:
            messagebox.showinfo("提示", "请先输入编程需求或点击左侧快捷模板。")
            return
        self.is_busy = True
        threading.Thread(target=self._worker_generate, args=(req, True), daemon=True).start()

    def _worker_generate(self, req, with_compile_loop):
        try:
            messages = [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": req},
            ]
            max_rounds = 4 if with_compile_loop else 1
            best_code = ""
            best_bugs = 999
            for r in range(1, max_rounds + 1):
                self._log(f"\n[AI 第 {r}/{max_rounds} 轮] 正在生成/修复 STC15W4K32S4 代码...")
                reply = self._call_llm(messages)
                code = self._extract_code(reply)
                self._log(f"[AI] 生成完成 ({len(code)} 字符)。")

                # 第 1 层：内置 STC15 静态硬件 & C89 规范检测（无需 Keil 也能秒检 10 类致命 Bug）
                static_bugs = check_stc15_code(code)

                # 防退化回滚：若本轮修完后 Bug 反而变多或代码异常变短，自动回退保留历史最佳版本
                if best_code and (len(static_bugs) > best_bugs or len(code) < len(best_code) * 0.4):
                    self._log(f"[回滚保护] 第 {r} 轮修复发生退化（Bug {best_bugs}->{len(static_bugs)}），已自动回滚保留最佳代码。")
                    code = best_code
                    static_bugs = check_stc15_code(code)
                    self._set_code(code)
                    break
                if len(static_bugs) <= best_bugs:
                    best_bugs = len(static_bugs)
                    best_code = code
                self._set_code(code)
                if static_bugs:
                    bug_txt = "\n".join(f"{i+1}. {b}" for i, b in enumerate(static_bugs))
                    self._log(f"[静态检错] 发现 {len(static_bugs)} 个 STC15 规范/硬件问题：\n{bug_txt}")
                    if with_compile_loop and r < max_rounds:
                        messages.append({"role": "assistant", "content": f"```c\n{code}\n```"})
                        messages.append({"role": "user", "content": f"代码检测发现以下问题，请一次性全部修复并输出完整 C51 代码：\n{bug_txt}"})
                        continue
                else:
                    self._log("[静态检错] ✅ STC15 高阻态/引脚/AUXR/C89 规范全部通过！")

                if not with_compile_loop:
                    break

                # 第 2 层：真实 Keil C51 编译检查（若本机已安装 Keil）
                comp_path = self.profile.get("compiler", {}).get("c51_path", "")
                if not os.path.exists(comp_path):
                    self._log("[INFO] 当前电脑未安装 Keil C51，静态检测已通过，跳过 Keil 编译。")
                    break

                self._log("[Keil C51] 正在自动编译检查...")
                ok, log_txt, hex_p = self._compile_code(code)
                if ok:
                    self._log(f"[SUCCESS] 0 Error 编译成功！HEX 已生成: {hex_p}")
                    break

                err_lines = [ln for ln in log_txt.splitlines() if "ERROR" in ln or "WARNING" in ln]
                summary = "\n".join(err_lines[:10]) if err_lines else log_txt[-400:]
                self._log(f"[WARN] Keil 编译报错，自动喂回本地模型修复：\n{summary}")
                messages.append({"role": "assistant", "content": f"```c\n{code}\n```"})
                messages.append({"role": "user", "content": f"Keil C51 编译报错如下，请修复并输出完整 C51 代码：\n{summary}"})
        except Exception as e:
            self._log(f"[ERROR] 调用失败：{e}")
        finally:
            self.is_busy = False

    def _on_compile_only(self):
        code = self.code_box.get("1.0", tk.END).strip()
        if not code:
            return
        self._log("\n[Keil C51] 开始编译当前编辑器代码...")
        ok, log_txt, hex_p = self._compile_code(code)
        if ok:
            self._log(f"[SUCCESS] 编译通过！生成 HEX: {hex_p}")
        else:
            self._log(f"[FAIL] 编译失败：\n{log_txt[-600:]}")

    def _on_flash(self):
        if not self.last_hex_path or not os.path.exists(self.last_hex_path):
            messagebox.showinfo("提示", "请先点击【Keil C51 编译】生成 .hex 文件。")
            return
        port = self.port_var.get().strip()
        baud = self.baud_var.get().strip()
        cmd = ["python", "-m", "stcgal", "-P", "stc15", "-p", port, "-b", baud, self.last_hex_path]
        self._log(f"\n[Flash] 正在调用 stcgal 烧录 ({port}, {baud}bps)，若提示 Waiting for MCU 请冷启动板子...")

        def _run_flash():
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, errors="ignore")
                self._log(p.stdout + "\n" + p.stderr)
                if p.returncode == 0:
                    self._log("[SUCCESS] 烧录成功！")
                else:
                    self._log(f"[FAIL] 烧录退出码: {p.returncode}")
            except Exception as e:
                self._log(f"[ERROR] 烧录异常: {e}")

        threading.Thread(target=_run_flash, daemon=True).start()

    def _save_code(self):
        code = self.code_box.get("1.0", tk.END).strip()
        if not code:
            return
        p = filedialog.asksaveasfilename(defaultextension=".c", filetypes=[("C Source", "*.c")])
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(code)
            self._log(f"[Save] 已保存源码至: {p}")

    def _on_close(self):
        if self.server_proc and self.server_proc.poll() is None:
            self.server_proc.terminate()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = STC15StudioApp(root)
    root.mainloop()
