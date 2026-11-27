# STC15 AI Studio Mobile (Android ARM64 原生双模型离线 App)

基于 **Kotlin + Jetpack Compose + Material 3 + `llama.cpp` ARM64 原生 JNI** 打造的手机端离线单片机编程助手，原生内置管理两套已微调好的 **FM-15 V2.0 (`STC15W4K32S4`)** 模型：

- **`STC15-0.5B v4`**（`stc15w4k32s4-qwen05b-v4-q8_0.gguf`，507 MB，95% 盲测分 — 手机极速秒出代码）
- **`STC15-1.5B v2`**（`stc15w4k32s4-qwen15b-v2-q8_0.gguf`，1.6 GB，95% 盲测分 — 复杂综合题更稳）

## 两种使用方式

### 方式 1（最推荐）：直接下载 GitHub Actions 自动编译的 APK + 导入/下载模型
1. 打开 GitHub 仓库的 **Actions** → `Build Android APK (ARM64 + llama.cpp)` → 下载 `STC15-AI-Studio-arm64-apk` 安装到手机；
2. 将从魔搭导出的两个 `.gguf` 文件传到手机，打开 App 点击 **「导入GGUF」**（或将两个 `.gguf` 上传到本仓库 Release `v1.0.0` 后在 App 内点 **「下载」**）；
3. 随时点击顶部双模型卡片一键切换 `0.5B` / `1.5B` 纯离线生成 STC15W4K32S4 代码！

### 方式 2：直接打出“内置双模型”的纯离线巨型 APK（本地编译）
如果你想把两个 `.gguf` 直接打包进 APK 安装包内（首次打开 App 会自动从 `assets/models/` 解压并加载）：
1. 把两个 `.gguf` 文件放到 `mobile_app/app/src/main/assets/models/`；
2. 克隆 `llama.cpp` 到 `mobile_app/third_party/llama.cpp`；
3. 在 `mobile_app/` 目录下运行 `gradle assembleDebug` 即可在 `app/build/outputs/apk/debug/` 得到内置双模型的离线 APK。
