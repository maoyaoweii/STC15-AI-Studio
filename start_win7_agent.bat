@echo off
cd /d "%~dp0"
echo [1/2] Starting local 0.5B GGUF server (Win7 4GB low-RAM mode)...
start "MCU-LLM-Server" /min llama-server.exe -m stc15w4k32s4-qwen05b-q8_0.gguf -c 1536 -ctk q8_0 -ctv q8_0 --port 8080
timeout /t 3 /nobreak >nul
echo [2/2] Starting STC89C52RC Compile+Flash Agent...
python agent\mcu_agent.py
