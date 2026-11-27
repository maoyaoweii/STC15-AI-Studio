#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <android/log.h>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "STC15Llama", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "STC15Llama", __VA_ARGS__)

#ifdef HAS_LLAMA_CPP
#include "llama.h"

static llama_model * g_model = nullptr;
static llama_context * g_ctx = nullptr;
static std::atomic<bool> g_stop{false};

extern "C" JNIEXPORT jboolean JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeLoadModel(
        JNIEnv * env, jobject, jstring jpath, jint nCtx, jint nThreads) {
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    const char * path = env->GetStringUTFChars(jpath, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jpath, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nCtx > 0 ? nCtx : 2048;
    cparams.n_threads = nThreads > 0 ? nThreads : 4;
    cparams.n_threads_batch = cparams.n_threads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        LOGE("Failed to create llama_context");
        return JNI_FALSE;
    }
    LOGI("Loaded GGUF model successfully (n_ctx=%d, threads=%d)", cparams.n_ctx, cparams.n_threads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeStop(JNIEnv *, jobject) {
    g_stop.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeFree(JNIEnv *, jobject) {
    g_stop.store(true);
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeGenerate(
        JNIEnv * env, jobject, jstring jprompt, jint maxTokens, jobject callback) {
    if (!g_model || !g_ctx) {
        return env->NewStringUTF("[ERROR] Model not loaded.");
    }
    g_stop.store(false);

    const char * prompt_c = env->GetStringUTFChars(jprompt, nullptr);
    std::string prompt(prompt_c);
    env->ReleaseStringUTFChars(jprompt, prompt_c);

    const llama_vocab * vocab = llama_model_get_vocab(g_model);
    std::vector<llama_token> tokens(prompt.size() + 32);
    int n_prompt = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                                  tokens.data(), (int)tokens.size(), true, true);
    if (n_prompt < 0) {
        tokens.resize(-n_prompt);
        n_prompt = llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(),
                                  tokens.data(), (int)tokens.size(), true, true);
    }
    tokens.resize(n_prompt);

    llama_memory_clear(llama_get_memory(g_ctx), true);
    llama_batch batch = llama_batch_get_one(tokens.data(), n_prompt);
    if (llama_decode(g_ctx, batch) != 0) {
        return env->NewStringUTF("[ERROR] llama_decode failed on prompt.");
    }

    auto * sparams = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sparams, llama_sampler_init_temp(0.15f));
    llama_sampler_chain_add(sparams, llama_sampler_init_dist(42));

    jclass cbClass = callback ? env->GetObjectClass(callback) : nullptr;
    jmethodID onTokenMid = cbClass ? env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V") : nullptr;

    std::string result;
    char buf[256];
    for (int i = 0; i < maxTokens && !g_stop.load(); ++i) {
        llama_token tok = llama_sampler_sample(sparams, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, tok)) break;

        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            std::string piece(buf, n);
            result += piece;
            if (callback && onTokenMid) {
                jstring jpiece = env->NewStringUTF(piece.c_str());
                env->CallVoidMethod(callback, onTokenMid, jpiece);
                env->DeleteLocalRef(jpiece);
            }
        }
        llama_batch next = llama_batch_get_one(&tok, 1);
        if (llama_decode(g_ctx, next) != 0) break;
    }

    llama_sampler_free(sparams);
    return env->NewStringUTF(result.c_str());
}

#else
extern "C" JNIEXPORT jboolean JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeLoadModel(JNIEnv *, jobject, jstring, jint, jint) {
    return JNI_FALSE;
}
extern "C" JNIEXPORT void JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeStop(JNIEnv *, jobject) {}
extern "C" JNIEXPORT void JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeFree(JNIEnv *, jobject) {}
extern "C" JNIEXPORT jstring JNICALL
Java_com_stc15_aistudio_LlamaEngine_nativeGenerate(JNIEnv * env, jobject, jstring, jint, jobject) {
    return env->NewStringUTF("[INFO] Native llama.cpp engine not linked in this stub build.");
}
#endif
