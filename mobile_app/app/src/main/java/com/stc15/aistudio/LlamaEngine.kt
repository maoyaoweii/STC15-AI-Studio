package com.stc15.aistudio

import android.content.Context
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL

data class ModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val sizeDesc: String,
    val tag: String,
    val downloadUrl: String
)

interface TokenCallback {
    fun onToken(token: String)
}

object LlamaEngine {
    init {
        System.loadLibrary("stc15_llama")
    }

    val MODELS = listOf(
        ModelSpec(
            id = "0.5b",
            displayName = "STC15-0.5B v9-Golden (极速离线)",
            fileName = "stc15w4k32s4-qwen05b-v9-golden-q8_0.gguf",
            sizeDesc = "507 MB · Q8_0 · 87.5%自然/100%挑战",
            tag = "推荐老机/秒出代码",
            downloadUrl = "https://github.com/maoyaoweii/STC15-AI-Studio/releases/download/v9-golden/stc15w4k32s4-qwen05b-v9-golden-q8_0.gguf"
        ),
        ModelSpec(
            id = "1.5b",
            displayName = "STC15-1.5B v9-Golden (主力旗舰)",
            fileName = "stc15w4k32s4-qwen15b-v9-golden-q8_0.gguf",
            sizeDesc = "1.6 GB · Q8_0 · 91.7%单轮最高",
            tag = "复杂综合题首选",
            downloadUrl = "https://github.com/maoyaoweii/STC15-AI-Studio/releases/download/v9-golden/stc15w4k32s4-qwen15b-v9-golden-q8_0.gguf"
        )
    )

    const val SYSTEM_PROMPT =
        "你是专精 STC15W4K32S4 系列（FM-15 V2.0 学习板，Keil C51，#include <STC15.H>）的嵌入式编程助手。" +
        "硬件参数：8位LED=P0^0~P0^7(低亮)；RGB全彩LED=绿P3^5/红P3^6/蓝P3^7(低亮)；" +
        "独立按键=S2(P3^0)/S3(P3^1)/S4(P3^2,INT0)/S5(P3^3,INT1)(低按下)；" +
        "4位共阳数码管段选=P2，位选COM1=P4^1/COM2=P4^2/COM3=P4^4/COM4=P4^5(PNP低导通,P4需设推挽P4M0=0xFF,P4M1=0x00)；" +
        "串口1=P3^0/P3^1(interrupt 4，AUXR复位值0x01默认T2)。" +
        "注意：STC15上电后PWM相关IO为高阻态，必须初始化PnM0/PnM1；严格遵守Keil C51(C89)语法，只输出可直接编译的完整C代码。"

    private external fun nativeLoadModel(path: String, nCtx: Int, nThreads: Int): Boolean
    private external fun nativeGenerate(prompt: String, maxTokens: Int, callback: TokenCallback): String
    external fun nativeStop()
    external fun nativeFree()

    var loadedModelId: String? = null
        private set

    fun modelFile(context: Context, spec: ModelSpec): File {
        val dir = File(context.filesDir, "models")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, spec.fileName)
    }

    /** 检查是否已就绪（或已打包在 APK assets/models/ 中） */
    fun isModelReady(context: Context, spec: ModelSpec): Boolean {
        val f = modelFile(context, spec)
        if (f.exists() && f.length() > 10_000_000L) return true
        return try {
            context.assets.list("models")?.contains(spec.fileName) == true
        } catch (_: Exception) {
            false
        }
    }

    /** 如果模型打包在 APK assets/models/ 里，首次自动提取到 filesDir 供 mmap 极速加载 */
    suspend fun ensureExtractedFromAssets(context: Context, spec: ModelSpec): File? = withContext(Dispatchers.IO) {
        val dst = modelFile(context, spec)
        if (dst.exists() && dst.length() > 10_000_000L) return@withContext dst
        try {
            val assetsList = context.assets.list("models") ?: return@withContext null
            if (!assetsList.contains(spec.fileName)) return@withContext null
            context.assets.open("models/${spec.fileName}").use { input ->
                FileOutputStream(dst).use { output -> input.copyTo(output, 1024 * 1024) }
            }
            dst
        } catch (_: Exception) {
            null
        }
    }

    /** 从手机文件选择器导入本地已下载的 .gguf */
    suspend fun importModelFromUri(context: Context, spec: ModelSpec, uri: Uri): Boolean = withContext(Dispatchers.IO) {
        try {
            val dst = modelFile(context, spec)
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(dst).use { output -> input.copyTo(output, 1024 * 1024) }
            } ?: return@withContext false
            dst.exists() && dst.length() > 10_000_000L
        } catch (_: Exception) {
            false
        }
    }

    /** 在线下载模型到本地离线目录（支持进度回调） */
    suspend fun downloadModel(context: Context, spec: ModelSpec, onProgress: (Int) -> Unit): Boolean = withContext(Dispatchers.IO) {
        val dst = modelFile(context, spec)
        val tmp = File(dst.parentFile, "${spec.fileName}.tmp")
        try {
            val conn = URL(spec.downloadUrl).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = true
            conn.connectTimeout = 15000
            conn.readTimeout = 30000
            val total = conn.contentLengthLong.coerceAtLeast(1L)
            conn.inputStream.use { input ->
                FileOutputStream(tmp).use { output ->
                    val buf = ByteArray(256 * 1024)
                    var read: Int
                    var done = 0L
                    while (input.read(buf).also { read = it } != -1) {
                        output.write(buf, 0, read)
                        done += read
                        onProgress(((done * 100) / total).toInt().coerceIn(0, 100))
                    }
                }
            }
            if (dst.exists()) dst.delete()
            tmp.renameTo(dst)
        } catch (_: Exception) {
            tmp.delete()
            false
        }
    }

    suspend fun loadModel(context: Context, spec: ModelSpec): Boolean = withContext(Dispatchers.IO) {
        val file = ensureExtractedFromAssets(context, spec) ?: modelFile(context, spec)
        if (!file.exists()) return@withContext false
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
        val ok = nativeLoadModel(file.absolutePath, 2048, threads)
        if (ok) loadedModelId = spec.id
        ok
    }

    /** 手机端内置 STC15 静态硬件与 Keil C89 Bug 检测器（支持多轮自动自修复） */
    fun checkStc15Bugs(code: String): List<String> {
        val bugs = mutableListOf<String>()
        if (!Regex("#include\\s*<STC15\\.H>", RegexOption.IGNORE_CASE).containsMatchIn(code)) {
            bugs.add("缺少 #include <STC15.H>")
        }
        if (Regex("for\\s*\\(\\s*(int|unsigned|char)\\s+").containsMatchIn(code)) {
            bugs.add("违反 Keil C51 (C89)：禁止在 for() 内声明变量")
        }
        if (code.count { it == '{' } != code.count { it == '}' } || !code.contains('{')) {
            bugs.add("花括号不匹配，代码可能被截断")
        }
        if (Regex("\\b(P0|P0\\^)").containsMatchIn(code) && !(code.contains("P0M0") && code.contains("P0M1"))) {
            bugs.add("使用了 P0 口但未初始化 P0M0=0x00; P0M1=0x00;")
        }
        if (Regex("\\b(P3|P3\\^)").containsMatchIn(code) && !(code.contains("P3M0") && code.contains("P3M1"))) {
            bugs.add("使用了 P3 口但未初始化 P3M0=0x00; P3M1=0x00;")
        }
        if (Regex("\\b(P4|P4\\^)").containsMatchIn(code) && !Regex("P4M0\\s*=\\s*0x[fF]{2}").containsMatchIn(code)) {
            bugs.add("使用了 P4 数码管位选但未设推挽 P4M0=0xFF; P4M1=0x00;")
        }
        if (code.contains("SCON") && (code.contains("TH1") || code.contains("TL1"))) {
            val hasAuxr = Regex("AUXR\\s*(&=\\s*(0x[fF][eE]|~0x01|~1)|=\\s*(0x00|0)\\s*;)").containsMatchIn(code)
            if (!hasAuxr) {
                bugs.add("串口 1 用 T1 必须清 AUXR.0 (AUXR &= 0xFE;)")
            }
        }
        if (Regex("\\bP7\\b").containsMatchIn(code)) {
            bugs.add("STC15W4K32S4 无 P7 口（LED7 应为 P0^7）")
        }
        if (!Regex("\\bmain\\s*\\(").containsMatchIn(code)) {
            bugs.add("缺少主函数 void main(void)")
        }
        return bugs
    }

    suspend fun generateWithAutoFix(
        userPrompt: String,
        maxRounds: Int = 3,
        onStatus: (String) -> Unit,
        onCodeChunk: (String, Boolean) -> Unit
    ): String = withContext(Dispatchers.IO) {
        val history = StringBuilder("<|im_start|>system\n$SYSTEM_PROMPT<|im_end|>\n")
        var currentUser = userPrompt
        var bestCode = ""
        var bestBugCount = 999
        for (r in 1..maxRounds) {
            onStatus("⚡ 第 $r/$maxRounds 轮：正在离线生成并检测 Bug...")
            history.append("<|im_start|>user\n$currentUser<|im_end|>\n<|im_start|>assistant\n")
            onCodeChunk("", true)
            val reply = nativeGenerate(history.toString(), 1280, object : TokenCallback {
                override fun onToken(token: String) {
                    onCodeChunk(token, false)
                }
            })
            history.append(reply).append("<|im_end|>\n")
            val match = Regex("```(?:c|C)?\\s*\\n([\\s\\S]*?)```").find(reply)
            val code = match?.groupValues?.get(1)?.trim() ?: reply.trim()

            val bugs = checkStc15Bugs(code)
            // 防退化回滚：若修完 Bug 变多或代码异常缩短，保留历史最佳代码
            if (bestCode.isNotEmpty() && (bugs.size > bestBugCount || code.length < bestCode.length * 0.4)) {
                onStatus("🛡️ 第 $r 轮检测到修复退化，已自动回滚至最佳版本（剩余 ${bestBugCount} 个提示）")
                onCodeChunk(bestCode, true)
                return@withContext bestCode
            }
            if (bugs.size <= bestBugCount) {
                bestBugCount = bugs.size
                bestCode = code
            }
            if (bugs.isEmpty()) {
                onStatus("✅ 第 $r 轮检测 0 Bug 通过！")
                return@withContext bestCode
            }
            val bugReport = bugs.mapIndexed { idx, s -> "${idx + 1}. $s" }.joinToString("\n")
            onStatus("🔧 发现 ${bugs.size} 个问题，第 ${r + 1} 轮自动修复中...")
            currentUser = "代码检测发现以下问题，请一次性全部修复并输出完整 C51 代码：\n$bugReport"
        }
        onStatus("⚠️ 已达最大修复轮数，已保留最佳版本")
        onCodeChunk(bestCode, true)
        bestCode
    }

    suspend fun generateCode(userPrompt: String, onToken: (String) -> Unit): String = withContext(Dispatchers.IO) {
        val chatml = "<|im_start|>system\n$SYSTEM_PROMPT<|im_end|>\n" +
            "<|im_start|>user\n$userPrompt<|im_end|>\n" +
            "<|im_start|>assistant\n"
        nativeGenerate(chatml, 1280, object : TokenCallback {
            override fun onToken(token: String) {
                onToken(token)
            }
        })
    }
}
