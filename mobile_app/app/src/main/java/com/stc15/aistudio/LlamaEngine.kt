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
            displayName = "STC15-0.5B v4 (极速离线)",
            fileName = "stc15w4k32s4-qwen05b-v4-q8_0.gguf",
            sizeDesc = "507 MB · Q8_0 · 95%盲测",
            tag = "推荐老机/秒出代码",
            downloadUrl = "https://github.com/maoyaoweii/STC15-AI-Studio/releases/download/v1.0.0/stc15w4k32s4-qwen05b-v4-q8_0.gguf"
        ),
        ModelSpec(
            id = "1.5b",
            displayName = "STC15-1.5B v2 (高精离线)",
            fileName = "stc15w4k32s4-qwen15b-v2-q8_0.gguf",
            sizeDesc = "1.6 GB · Q8_0 · 95%盲测",
            tag = "复杂综合题更稳",
            downloadUrl = "https://github.com/maoyaoweii/STC15-AI-Studio/releases/download/v1.0.0/stc15w4k32s4-qwen15b-v2-q8_0.gguf"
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
