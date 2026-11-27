package com.stc15.aistudio

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.Bundle
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

private val BgDark = Color(0xFF11111B)
private val CardDark = Color(0xFF1E1E2E)
private val AccentBlue = Color(0xFF89B4FA)
private val AccentGreen = Color(0xFFA6E3A1)
private val TextMain = Color(0xFFCDD6F4)
private val TextSub = Color(0xFFA6ADC8)

private val QUICK_PROMPTS = listOf(
    "RGB七色" to "在 FM-15 学习板上用 RGB 全彩 LED（绿P3^5、红P3^6、蓝P3^7）实现红-绿-蓝-黄-品-青-白七色跳变，每种颜色保持 500ms。",
    "60s倒计时" to "在 FM-15 学习板 4 位数码管上实现 60 秒倒计时（显示 0060 到 0000），使用 Timer0 1T 模式 1ms 定时（11.0592MHz），归零后红灯常亮。",
    "串口9600" to "在 STC15W4K32S4 (@11.0592MHz) 上初始化串口 1 (9600bps, T1模式2, 清AUXR.0)，用串口中断收到 'A' 点亮 LED0(P0^0)，收到 'B' 熄灭。",
    "中断优先级" to "配置 INT0(S4) 和 INT1(S5) 为下降沿触发，且 INT1 优先级高于 INT0；INT0 翻转 LED0(P0^0)，INT1 翻转 LED7(P0^7)。",
    "数字电子钟" to "在 FM-15 V2.0 上设计数字电子钟：上电显示 2026 两秒，24小时制走时，LED0 秒闪，S5 切换时分/秒，串口 9600 接收 HH MM SS AA (BCD) 设时。"
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = AccentBlue, background = BgDark, surface = CardDark)) {
                STC15MobileScreen()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        LlamaEngine.nativeFree()
    }
}

@Composable
fun STC15MobileScreen() {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()

    var selectedModel by remember { mutableStateOf(LlamaEngine.MODELS[0]) }
    var modelReadyMap by remember {
        mutableStateOf(LlamaEngine.MODELS.associate { it.id to LlamaEngine.isModelReady(context, it) })
    }
    var statusText by remember { mutableStateOf("请选择并加载 0.5B / 1.5B 离线模型") }
    var isLoadingModel by remember { mutableStateOf(false) }
    var isGenerating by remember { mutableStateOf(false) }
    var downloadProgress by remember { mutableStateOf(-1) }
    var promptInput by remember { mutableStateOf(QUICK_PROMPTS[0].second) }
    var outputCode by remember { mutableStateOf("// 生成的 STC15W4K32S4 Keil C51 代码将实时显示在这里...\n") }

    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            scope.launch {
                statusText = "正在导入 ${selectedModel.fileName}..."
                val ok = LlamaEngine.importModelFromUri(context, selectedModel, uri)
                modelReadyMap = modelReadyMap.toMutableMap().apply { put(selectedModel.id, ok) }
                statusText = if (ok) "✅ 导入成功！点击【加载模型】即可离线运行" else "❌ 导入失败，请确认选择的是 .gguf 文件"
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BgDark)
            .padding(14.dp)
    ) {
        // 顶部标题与状态
        Text("STC15 AI Studio", color = AccentBlue, fontSize = 20.sp, fontWeight = FontWeight.Bold)
        Text("FM-15 V2.0 (STC15W4K32S4) 双模型离线编程助手", color = TextSub, fontSize = 12.sp)
        Spacer(Modifier.height(10.dp))

        // 双模型切换卡片
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            LlamaEngine.MODELS.forEach { spec ->
                val isSelected = selectedModel.id == spec.id
                val ready = modelReadyMap[spec.id] == true
                val loaded = LlamaEngine.loadedModelId == spec.id
                Card(
                    onClick = { selectedModel = spec },
                    colors = CardDefaults.cardColors(containerColor = if (isSelected) Color(0xFF313244) else CardDark),
                    shape = RoundedCornerShape(10.dp),
                    modifier = Modifier.weight(1f)
                ) {
                    Column(Modifier.padding(10.dp)) {
                        Text(
                            spec.displayName,
                            color = if (isSelected) AccentBlue else TextMain,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold
                        )
                        Text(spec.sizeDesc, color = TextSub, fontSize = 11.sp)
                        Text(
                            when {
                                loaded -> "● 已加载运行中"
                                ready -> "● 本地已就绪"
                                else -> "○ 未下载/未导入"
                            },
                            color = if (loaded || ready) AccentGreen else Color(0xFFF9E2AF),
                            fontSize = 11.sp
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(8.dp))

        // 模型加载 / 导入 / 下载按钮行
        val currentReady = modelReadyMap[selectedModel.id] == true
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = {
                    scope.launch {
                        isLoadingModel = true
                        statusText = "正在加载 ${selectedModel.displayName}..."
                        val ok = LlamaEngine.loadModel(context, selectedModel)
                        isLoadingModel = false
                        statusText = if (ok) "✅ ${selectedModel.displayName} 已就绪（纯离线）" else "❌ 加载失败，请先导入或下载模型"
                    }
                },
                enabled = currentReady && !isLoadingModel && !isGenerating,
                modifier = Modifier.weight(1f)
            ) {
                Text(if (isLoadingModel) "加载中..." else "加载当前模型")
            }

            OutlinedButton(
                onClick = { importLauncher.launch("*/*") },
                enabled = !isLoadingModel && !isGenerating
            ) {
                Text("导入GGUF")
            }

            if (!currentReady) {
                OutlinedButton(
                    onClick = {
                        scope.launch {
                            downloadProgress = 0
                            statusText = "正在下载 ${selectedModel.fileName}..."
                            val ok = LlamaEngine.downloadModel(context, selectedModel) { p -> downloadProgress = p }
                            downloadProgress = -1
                            modelReadyMap = modelReadyMap.toMutableMap().apply { put(selectedModel.id, ok) }
                            statusText = if (ok) "✅ 下载完成！点击【加载当前模型】" else "❌ 下载失败（请先将 GGUF 上传到 GitHub Release 或手动导入）"
                        }
                    },
                    enabled = downloadProgress < 0
                ) {
                    Text(if (downloadProgress >= 0) "$downloadProgress%" else "下载")
                }
            }
        }

        Text(statusText, color = AccentGreen, fontSize = 12.sp, modifier = Modifier.padding(vertical = 6.dp))

        // 快捷实验模板芯片
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            QUICK_PROMPTS.forEach { (title, prompt) ->
                SuggestionChip(
                    onClick = { promptInput = prompt },
                    label = { Text(title, fontSize = 12.sp) }
                )
            }
        }

        Spacer(Modifier.height(6.dp))

        // 需求输入框
        OutlinedTextField(
            value = promptInput,
            onValueChange = { promptInput = it },
            label = { Text("输入 STC15W4K32S4 需求或 Keil 报错") },
            modifier = Modifier.fillMaxWidth(),
            maxLines = 3
        )

        Spacer(Modifier.height(8.dp))

        // 生成 / 停止 / 复制按钮
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(
                onClick = {
                    if (LlamaEngine.loadedModelId == null) {
                        Toast.makeText(context, "请先点击【加载当前模型】", Toast.LENGTH_SHORT).show()
                        return@Button
                    }
                    scope.launch {
                        isGenerating = true
                        outputCode = ""
                        LlamaEngine.generateWithAutoFix(
                            userPrompt = promptInput,
                            maxRounds = 3,
                            onStatus = { st -> statusText = st },
                            onCodeChunk = { tok, reset ->
                                if (reset) outputCode = "" else outputCode += tok
                            }
                        )
                        isGenerating = false
                    }
                },
                enabled = !isGenerating && !isLoadingModel,
                modifier = Modifier.weight(1f)
            ) {
                Text(if (isGenerating) "生成中..." else "✨ 生成 STC15 代码")
            }

            if (isGenerating) {
                OutlinedButton(onClick = { LlamaEngine.nativeStop() }) {
                    Text("停止")
                }
            } else {
                OutlinedButton(onClick = {
                    val cb = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                    cb.setPrimaryClip(ClipData.newPlainText("STC15_Code", outputCode))
                    Toast.makeText(context, "已复制 C51 代码", Toast.LENGTH_SHORT).show()
                }) {
                    Text("复制代码")
                }
            }
        }

        Spacer(Modifier.height(8.dp))

        // 代码展示区
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .background(CardDark, RoundedCornerShape(10.dp))
                .padding(10.dp)
                .verticalScroll(rememberScrollState())
        ) {
            Text(
                text = outputCode,
                color = AccentGreen,
                fontFamily = FontFamily.Monospace,
                fontSize = 12.sp,
                lineHeight = 17.sp
            )
        }
    }
}
