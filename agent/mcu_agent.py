# -*- coding: utf-8 -*-
"""
Win7 4GB 老电脑专用：STC89C52RC 极简确定性编译+烧录闭环 Agent
原理：
  1. 对接本地 llama-server.exe (OpenAI 兼容接口 http://127.0.0.1:8080/v1/chat/completions)
  2. 读取 board_profile.json 注入精准硬件约束
  3. 确定性管线：生成 C51 代码 -> 自动调用 Keil C51 编译 -> 报错自动定点修复(最多 3 轮) -> 可选一键 stcgal 烧录
零第三方重依赖，仅需标准库 urllib + subprocess + json（兼容 Python 3.8 / Win7）。
"""
import json
import os
import re
import subprocess
import urllib.request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE_PATH = os.path.join(BASE_DIR, "board_profile.json")
WORK_DIR = os.path.join(BASE_DIR, "build_tmp")
LLM_API_URL = os.environ.get("MCU_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions")
MAX_FIX_ROUNDS = 3


def load_profile():
    with open(PROFILE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_system_prompt(profile):
    p = profile["peripherals"]
    return (
        f"你是专精 {profile['mcu']} 系列（{profile['board_name']}，Keil C51，{profile['header']}）的嵌入式编程助手。"
        f"硬件参数：8位LED={p['led_8bit']}；RGB全彩LED={p['rgb_led']}；独立按键={p['keys_4']}；"
        f"4位共阳数码管={p['seg_4digit']}；串口1={p['uart1']}。"
        "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"
    )


def call_local_llm(messages, temperature=0.15, max_tokens=768):
    payload = json.dumps({
        "model": "stc89c52-qwen05b",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        LLM_API_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def extract_c_code(text):
    m = re.search(r"```(?:c|C)?\s*\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()


def compile_keil_c51(c_path, profile):
    comp = profile["compiler"]
    os.makedirs(WORK_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(c_path))[0]
    obj_path = os.path.join(WORK_DIR, stem + ".obj")
    out_path = os.path.join(WORK_DIR, stem)
    hex_path = os.path.join(WORK_DIR, stem + ".hex")

    cmds = [
        [comp["c51_path"], c_path],
        [comp["bl51_path"], obj_path, "TO", out_path],
        [comp["oh51_path"], out_path],
    ]
    logs = []
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=WORK_DIR, capture_output=True, text=True, errors="ignore")
        logs.append(proc.stdout + "\n" + proc.stderr)
        # Keil C51: exit code 0=ok, 1=warnings only, >=2=error
        if proc.returncode >= 2:
            return False, "\n".join(logs), None
    if os.path.exists(hex_path):
        return True, "\n".join(logs), hex_path
    return False, "\n".join(logs), None


def flash_stc89(hex_path, profile):
    fl = profile["flasher"]
    cmd = [
        "python", "-m", "stcgal",
        "-P", fl["protocol"],
        "-p", fl["port"],
        "-b", str(fl["baudrate"]),
    ]
    if fl.get("auto_reset"):
        cmd.append("-a")
    cmd.append(hex_path)
    print(f"\n[Flash] Running: {' '.join(cmd)}")
    return subprocess.call(cmd) == 0


def run_agent():
    profile = load_profile()
    sys_prompt = build_system_prompt(profile)
    os.makedirs(WORK_DIR, exist_ok=True)

    print("============================================================")
    print(f"  Local MCU Agent ({profile['mcu']} @ {profile['crystal_mhz']}MHz)")
    print(f"  LLM Server: {LLM_API_URL}")
    print("  Type 'exit' to quit.")
    print("============================================================")

    while True:
        user_req = input("\n请输入单片机需求 > ").strip()
        if not user_req or user_req.lower() in ("exit", "quit"):
            break

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_req},
        ]

        c_path = os.path.join(WORK_DIR, "main.c")
        hex_path = None

        for round_idx in range(1, MAX_FIX_ROUNDS + 1):
            print(f"\n[Round {round_idx}/{MAX_FIX_ROUNDS}] 正在生成代码...")
            try:
                reply = call_local_llm(messages)
            except Exception as e:
                print(f"[ERROR] 无法连接本地模型服务 {LLM_API_URL}: {e}")
                break

            code = extract_c_code(reply)
            with open(c_path, "w", encoding="gbk", errors="ignore") as f:
                f.write(code)
            print(f"[Code] 已写入 {c_path} ({len(code)} bytes)")

            print("[Compile] 正在调用 Keil C51 编译...")
            ok, log, hex_path = compile_keil_c51(c_path, profile)
            if ok:
                print(f"[SUCCESS] 编译成功！生成 HEX: {hex_path}")
                break

            print("[WARN] 编译失败，提取报错喂回 0.5B 自动修复...")
            err_lines = [ln for ln in log.splitlines() if "ERROR" in ln or "WARNING" in ln]
            err_summary = "\n".join(err_lines[:10]) if err_lines else log[-400:]
            print(err_summary)

            messages.append({"role": "assistant", "content": f"```c\n{code}\n```"})
            messages.append({
                "role": "user",
                "content": f"Keil C51 编译报错如下：\n{err_summary}\n请修复错误并输出完整 C 代码。",
            })

        if hex_path:
            ans = input("\n是否立刻烧录到 COM4 (y/N)? ").strip().lower()
            if ans == "y":
                flash_stc89(hex_path, profile)


if __name__ == "__main__":
    run_agent()
