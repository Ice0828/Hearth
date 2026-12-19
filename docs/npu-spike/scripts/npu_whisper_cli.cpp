// Minimal Whisper-Small (w8a16) on Hexagon HTP v69 via ONNX Runtime QNN EP.
//
// Standalone arm64 Android CLI derived from thedevguy/whisper-htp-android
// (MIT): htp_whisper.cpp's fixed-shape KV-cache decode loop and QNN session
// setup, plus whisper_mel.cpp's log-mel front end (ported 1:1 from HF
// WhisperFeatureExtractor). Differences from the app:
//   - no JNI; reads a 16 kHz mono PCM16 WAV from a path
//   - CLI flags for lib dir / model paths / prompt / repeats / perf mode
//   - prints timings and detokenized text to stdout
//   - loads whisper_vocab.json directly (base64 token bytes)
//
// Model contract (Qualcomm AI Hub Whisper-Small-Quantized w8a16):
//   12 layers, 12 KV heads, head_dim 64, 80 mel bins, vocab 51865
//   encoder input: input_features uint16 [1,80,3000] (scale 4.677007018472068e-05, zp 32072)
//   encoder outputs: k_cache_cross_0..11 [12,1,64,1500] uint8,
//                    v_cache_cross_0..11 [12,1,1500,64] uint8
//   decoder inputs: input_ids int32 [1,1], attention_mask uint16 [1,1,1,200],
//                   k/v_cache_self_0..11_in uint8 [12,1,64,199]/[12,1,199,64],
//                   k/v_cache_cross_0..11, position_ids int32 [1]
//   decoder outputs: logits uint16 [1,51865,1,1],
//                    k/v_cache_self_0..11_out uint8
//   right-aligned attention window of 200 (199 cache slots + current token)

#include <dlfcn.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <string>
#include <thread>
#include <vector>

#include "onnxruntime_c_api.h"

namespace {

constexpr int WINDOW = 200;
constexpr int CACHE = 199;
constexpr int HEAD_DIM = 64;
constexpr int MAX_LAYERS = 24;
constexpr int EOT = 50257;
constexpr int VOCAB = 51865;
constexpr int SMALL_LAYERS = 12;
constexpr int SMALL_KV_HEADS = 12;
constexpr int SMALL_MEL_BINS = 80;

// Defaults are Whisper-Small-Quantized w8a16; overridable via CLI flags
// (used for Whisper-Medium-Quantized w8a16, see metadata.json).
double g_melScale = 4.677007018472068e-05;
int g_melZp = 32072;
float g_logitsScale = 0.0012925398768857121f;
constexpr uint16_t MASK_ATTEND_U16 = 65535;  // dequantizes to 0.0
constexpr uint16_t MASK_OFF_U16 = 0;         // dequantizes to -100.0
constexpr uint8_t KV_ZP_U8 = 128;

constexpr int SAMPLES_30S = 480000;
constexpr int N_FFT = 400;
constexpr int N_BINS = N_FFT / 2 + 1;  // 201
constexpr int HOP = 160;
constexpr int N_FRAMES = 3000;

struct Args {
    std::string libDir;
    std::string encPath;
    std::string decPath;
    std::string filtersPath;
    std::string vocabPath;
    std::string wavPath;
    std::string perfMode = "high_performance";
    std::vector<int32_t> prompt = {50258, 50259, 50359, 50363};  // SOT, en, transcribe, notimestamps
    int runs = 1;
    int maxTokens = WINDOW - 1;
    int layers = SMALL_LAYERS;
    int kvHeads = SMALL_KV_HEADS;
    int eot = EOT;
    int noSpeechId = 50362;
    int vocabSize = VOCAB;
    bool verbose = false;
};

double nowMs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

void logErr(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

bool check(const OrtApi* api, OrtStatus* st, const char* what) {
    if (!st) return true;
    logErr("%s failed: %s", what, api->GetErrorMessage(st));
    api->ReleaseStatus(st);
    return false;
}

// ---------------------------------------------------------------- base64/vocab
std::vector<uint8_t> b64decode(const std::string& s) {
    static int8_t tbl[256];
    static bool init = false;
    if (!init) {
        memset(tbl, -1, sizeof(tbl));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) tbl[(unsigned char)a[i]] = (int8_t)i;
        init = true;
    }
    std::vector<uint8_t> out;
    out.reserve(s.size() * 3 / 4);
    int val = 0, bits = 0;
    for (unsigned char c : s) {
        int8_t d = tbl[c];
        if (d < 0) continue;
        val = (val << 6) | d;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((val >> bits) & 0xFF));
        }
    }
    return out;
}

std::vector<std::string> loadVocab(const std::string& path) {
    std::vector<std::string> entries;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        logErr("cannot open vocab: %s", path.c_str());
        return entries;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::string buf(sz > 0 ? (size_t)sz : 0, '\0');
    if (sz > 0 && fread(&buf[0], 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        logErr("short read on vocab");
        return entries;
    }
    fclose(f);
    size_t i = 0;
    while (i < buf.size()) {
        while (i < buf.size() && buf[i] != '"') i++;
        if (i >= buf.size()) break;
        i++;
        size_t start = i;
        while (i < buf.size() && buf[i] != '"') {
            if (buf[i] == '\\' && i + 1 < buf.size()) i++;
            i++;
        }
        if (i >= buf.size()) break;
        entries.emplace_back(buf.data() + start, i - start);
        i++;
    }
    return entries;
}

// ------------------------------------------------------------------ log-mel
std::vector<float> g_filters;
float g_hann[N_FFT];

void fft(const float* in, int n, int stride, float* out) {
    if (n == 1) {
        out[0] = in[0];
        out[1] = 0.0f;
        return;
    }
    if (n % 2 == 1) {
        for (int k = 0; k < n; k++) {
            double re = 0, im = 0;
            for (int t = 0; t < n; t++) {
                double a = -2.0 * M_PI * k * t / n;
                re += in[t * stride] * cos(a);
                im += in[t * stride] * sin(a);
            }
            out[2 * k] = (float)re;
            out[2 * k + 1] = (float)im;
        }
        return;
    }
    int half = n / 2;
    std::vector<float> even(2 * half), odd(2 * half);
    fft(in, half, stride * 2, even.data());
    fft(in + stride, half, stride * 2, odd.data());
    for (int k = 0; k < half; k++) {
        double a = -2.0 * M_PI * k / n;
        double wr = cos(a), wi = sin(a);
        double or_ = odd[2 * k], oi = odd[2 * k + 1];
        double tr = wr * or_ - wi * oi;
        double ti = wr * oi + wi * or_;
        out[2 * k] = even[2 * k] + (float)tr;
        out[2 * k + 1] = even[2 * k + 1] + (float)ti;
        out[2 * (k + half)] = even[2 * k] - (float)tr;
        out[2 * (k + half) + 1] = even[2 * k + 1] - (float)ti;
    }
}

bool loadFilters(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        logErr("cannot open mel filters: %s", path.c_str());
        return false;
    }
    g_filters.resize((size_t)SMALL_MEL_BINS * N_BINS);
    size_t got = fread(g_filters.data(), 4, g_filters.size(), f);
    fclose(f);
    if (got != g_filters.size()) {
        logErr("mel filters short read: %zu != %zu", got, g_filters.size());
        return false;
    }
    for (int i = 0; i < N_FFT; i++)
        g_hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / N_FFT));
    return true;
}

std::vector<uint16_t> computeMel(const std::vector<float>& pcm) {
    size_t n = pcm.size();
    if (n > (size_t)SAMPLES_30S) n = SAMPLES_30S;
    const int PAD = N_FFT / 2;
    std::vector<float> x(SAMPLES_30S + 2 * PAD, 0.0f);
    memcpy(x.data() + PAD, pcm.data(), n * sizeof(float));
    for (int i = 0; i < PAD; i++) {
        x[PAD - 1 - i] = x[PAD + 1 + i];
        x[PAD + SAMPLES_30S + i] = x[PAD + SAMPLES_30S - 2 - i];
    }
    std::vector<float> mel((size_t)SMALL_MEL_BINS * N_FRAMES);
    const int nThreads = 4;
    std::vector<std::thread> pool;
    for (int ti = 0; ti < nThreads; ti++) {
        pool.emplace_back([&, ti] {
            std::vector<float> frame(N_FFT), spec(2 * N_FFT), power(N_BINS);
            for (int t = ti; t < N_FRAMES; t += nThreads) {
                const float* src = x.data() + t * HOP;
                for (int i = 0; i < N_FFT; i++) frame[i] = src[i] * g_hann[i];
                fft(frame.data(), N_FFT, 1, spec.data());
                for (int k = 0; k < N_BINS; k++)
                    power[k] = spec[2 * k] * spec[2 * k] + spec[2 * k + 1] * spec[2 * k + 1];
                for (int m = 0; m < SMALL_MEL_BINS; m++) {
                    const float* filt = g_filters.data() + m * N_BINS;
                    double acc = 0;
                    for (int k = 0; k < N_BINS; k++) acc += filt[k] * power[k];
                    if (acc < 1e-10) acc = 1e-10;
                    mel[m * N_FRAMES + t] = (float)log10(acc);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    float mmax = mel[0];
    for (float v : mel)
        if (v > mmax) mmax = v;
    float lo = mmax - 8.0f;
    std::vector<uint16_t> q((size_t)SMALL_MEL_BINS * N_FRAMES);
    for (size_t i = 0; i < mel.size(); i++) {
        float v = mel[i] < lo ? lo : mel[i];
        v = (v + 4.0f) / 4.0f;
        long qi = lround(v / g_melScale) + g_melZp;
        if (qi < 0) qi = 0;
        if (qi > 65535) qi = 65535;
        q[i] = (uint16_t)qi;
    }
    return q;
}

// -------------------------------------------------------------------- wav
bool readWav16kMono(const std::string& path, std::vector<float>* out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        logErr("cannot open wav: %s", path.c_str());
        return false;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b(sz > 0 ? (size_t)sz : 0);
    if (sz <= 0 || fread(b.data(), 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        logErr("short read on wav");
        return false;
    }
    fclose(f);
    if (b.size() <= 44 || memcmp(b.data(), "RIFF", 4) != 0) {
        logErr("not a RIFF WAV: %s", path.c_str());
        return false;
    }
    int channels = 0, rate = 0, bits = 0;
    size_t pos = 12;
    bool haveFmt = false, haveData = false;
    while (pos + 8 <= b.size()) {
        uint32_t csize;
        memcpy(&csize, b.data() + pos + 4, 4);
        if (memcmp(b.data() + pos, "fmt ", 4) == 0 && pos + 8 + 16 <= b.size()) {
            uint16_t tag, ch, blockAlign;
            uint32_t r, byteRate;
            memcpy(&tag, b.data() + pos + 8, 2);
            memcpy(&ch, b.data() + pos + 10, 2);
            memcpy(&r, b.data() + pos + 12, 4);
            memcpy(&byteRate, b.data() + pos + 16, 4);
            memcpy(&blockAlign, b.data() + pos + 20, 2);
            memcpy(&bits, b.data() + pos + 22, 2);
            (void)byteRate;
            channels = ch;
            rate = (int)r;
            haveFmt = true;
            if (tag != 1 || bits != 16) {
                logErr("need PCM16 wav, got tag=%u bits=%d", tag, bits);
                return false;
            }
        } else if (memcmp(b.data() + pos, "data", 4) == 0) {
            if (!haveFmt || channels != 1 || rate != 16000) {
                logErr("need 16kHz mono, got %dHz %dch", rate, channels);
                return false;
            }
            size_t avail = b.size() - pos - 8;
            size_t n = (csize < avail ? csize : avail) / 2;
            out->resize(n);
            const int16_t* p = (const int16_t*)(b.data() + pos + 8);
            for (size_t i = 0; i < n; i++) (*out)[i] = (float)p[i] / 32768.0f;
            haveData = true;
            break;
        }
        pos += 8 + (size_t)csize + (csize & 1);
    }
    if (!haveData) {
        logErr("no data chunk in wav");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------- model
struct Model {
    void* ortLib = nullptr;
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* mem = nullptr;
    OrtSession* enc = nullptr;
    OrtSession* dec = nullptr;
    int layers = SMALL_LAYERS;
    int kvHeads = SMALL_KV_HEADS;
    OrtValue* cross[2 * MAX_LAYERS] = {};
    std::vector<uint8_t> selfKV[2 * MAX_LAYERS];
    uint16_t mask[WINDOW] = {};
    int32_t inputId = 0;
    int32_t positionId = 0;
    size_t kvBytes() const { return (size_t)kvHeads * CACHE * HEAD_DIM; }
};

OrtSession* createQnnSession(Model* m, const char* modelPath, const std::string& libDir,
                            const std::string& perfMode) {
    const OrtApi* api = m->api;
    OrtSessionOptions* opts = nullptr;
    if (!check(api, api->CreateSessionOptions(&opts), "CreateSessionOptions")) return nullptr;
    api->SetSessionGraphOptimizationLevel(opts, ORT_DISABLE_ALL);
    std::string backend = libDir + "/libQnnHtp.so";
    const char* keys[] = {"backend_path", "htp_performance_mode"};
    const char* vals[] = {backend.c_str(), perfMode.c_str()};
    if (!check(api, api->SessionOptionsAppendExecutionProvider(opts, "QNN", keys, vals, 2),
               "AppendExecutionProvider(QNN)")) {
        api->ReleaseSessionOptions(opts);
        return nullptr;
    }
    OrtSession* session = nullptr;
    bool ok = check(api, api->CreateSession(m->env, modelPath, opts, &session), modelPath);
    api->ReleaseSessionOptions(opts);
    return ok ? session : nullptr;
}

bool initModel(const Args& args, Model* m) {
    std::string ortPath = args.libDir + "/libonnxruntime.so";
    m->ortLib = dlopen(ortPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!m->ortLib) {
        logErr("dlopen(%s): %s", ortPath.c_str(), dlerror());
        return false;
    }
    auto getApiBase = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(m->ortLib, "OrtGetApiBase"));
    if (!getApiBase) {
        logErr("dlsym OrtGetApiBase: %s", dlerror());
        return false;
    }
    m->api = getApiBase()->GetApi(ORT_API_VERSION);
    if (!m->api) {
        logErr("GetApi(%d) returned null", ORT_API_VERSION);
        return false;
    }
    const OrtApi* api = m->api;
    m->layers = args.layers;
    m->kvHeads = args.kvHeads;
    if (!check(api, api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "NpuWhisper", &m->env), "CreateEnv") ||
        !check(api, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &m->mem),
               "CreateCpuMemoryInfo"))
        return false;
    double t0 = nowMs();
    m->enc = createQnnSession(m, args.encPath.c_str(), args.libDir, args.perfMode);
    if (!m->enc) return false;
    m->dec = createQnnSession(m, args.decPath.c_str(), args.libDir, args.perfMode);
    if (!m->dec) return false;
    fprintf(stdout, "INIT_MS=%.1f\n", nowMs() - t0);
    fflush(stdout);
    return true;
}

void destroyModel(Model* m) {
    if (!m) return;
    if (m->api) {
        for (auto*& v : m->cross)
            if (v) m->api->ReleaseValue(v);
        if (m->mem) m->api->ReleaseMemoryInfo(m->mem);
        if (m->dec) m->api->ReleaseSession(m->dec);
        if (m->enc) m->api->ReleaseSession(m->enc);
        if (m->env) m->api->ReleaseEnv(m->env);
    }
    if (m->ortLib) dlclose(m->ortLib);
}

struct RunResult {
    double encMs = 0;
    double decMs = 0;
    double melMs = 0;
    int steps = 0;
    int generated = 0;
    float avgProb = 0;
    float noSpeechProb = 0;
    std::vector<int32_t> tokens;
    bool ok = false;
};

bool runOnce(Model* m, const Args& args, const std::vector<float>& pcm,
             const std::vector<std::string>& vocab, RunResult* res) {
    const OrtApi* api = m->api;
    const int L = m->layers;
    const size_t kvBytes = m->kvBytes();
    const size_t kvElem = 1;  // uint8 for w8a16

    double tMel0 = nowMs();
    std::vector<uint16_t> mel = computeMel(pcm);
    res->melMs = nowMs() - tMel0;

    for (auto*& v : m->cross) {
        if (v) api->ReleaseValue(v);
        v = nullptr;
    }
    int64_t melShape[] = {1, SMALL_MEL_BINS, N_FRAMES};
    OrtValue* melVal = nullptr;
    if (!check(api,
               api->CreateTensorWithDataAsOrtValue(m->mem, mel.data(), mel.size() * 2, melShape, 3,
                                                   ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, &melVal),
               "create mel tensor"))
        return false;
    std::vector<std::string> encOutStore;
    for (int i = 0; i < L; i++) encOutStore.push_back("k_cache_cross_" + std::to_string(i));
    for (int i = 0; i < L; i++) encOutStore.push_back("v_cache_cross_" + std::to_string(i));
    std::vector<const char*> encOut;
    for (auto& s : encOutStore) encOut.push_back(s.c_str());
    const char* encIn[] = {"input_features"};

    double tEnc0 = nowMs();
    OrtStatus* st = api->Run(m->enc, nullptr, encIn, (const OrtValue* const*)&melVal, 1,
                             encOut.data(), encOut.size(), m->cross);
    res->encMs = nowMs() - tEnc0;
    api->ReleaseValue(melVal);
    if (!check(api, st, "encoder Run")) return false;

    // Reset self KV to zero-point, mask to -100.
    for (int i = 0; i < 2 * L; i++) m->selfKV[i].assign(kvBytes, KV_ZP_U8);
    for (auto& x : m->mask) x = MASK_OFF_U16;

    std::vector<std::string> inNameStore;
    inNameStore.push_back("input_ids");
    inNameStore.push_back("attention_mask");
    for (int i = 0; i < L; i++) {
        inNameStore.push_back("k_cache_self_" + std::to_string(i) + "_in");
        inNameStore.push_back("v_cache_self_" + std::to_string(i) + "_in");
    }
    for (int i = 0; i < L; i++) {
        inNameStore.push_back("k_cache_cross_" + std::to_string(i));
        inNameStore.push_back("v_cache_cross_" + std::to_string(i));
    }
    inNameStore.push_back("position_ids");
    std::vector<const char*> inNames;
    for (auto& s : inNameStore) inNames.push_back(s.c_str());

    int64_t idShape[] = {1, 1};
    int64_t maskShape[] = {1, 1, 1, WINDOW};
    int64_t kShape[] = {m->kvHeads, 1, HEAD_DIM, CACHE};
    int64_t vShape[] = {m->kvHeads, 1, CACHE, HEAD_DIM};
    int64_t posShape[] = {1};

    std::vector<OrtValue*> inVals;
    bool ok = true;
    OrtValue* val = nullptr;
    ok = ok && check(api, api->CreateTensorWithDataAsOrtValue(m->mem, &m->inputId, 4, idShape, 2,
                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &val),
                     "input_ids tensor");
    inVals.push_back(val);
    ok = ok && check(api, api->CreateTensorWithDataAsOrtValue(m->mem, m->mask, WINDOW * 2, maskShape, 4,
                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, &val),
                     "mask tensor");
    inVals.push_back(val);
    for (int i = 0; i < L && ok; i++) {
        ok = ok && check(api,
                         api->CreateTensorWithDataAsOrtValue(m->mem, m->selfKV[2 * i].data(), kvBytes,
                                                             kShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                                             &val),
                         "self k tensor");
        inVals.push_back(val);
        ok = ok && check(api,
                         api->CreateTensorWithDataAsOrtValue(m->mem, m->selfKV[2 * i + 1].data(), kvBytes,
                                                             vShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8,
                                                             &val),
                         "self v tensor");
        inVals.push_back(val);
    }
    if (ok) {
        for (int i = 0; i < L; i++) {
            inVals.push_back(m->cross[i]);
            inVals.push_back(m->cross[L + i]);
        }
        ok = check(api, api->CreateTensorWithDataAsOrtValue(m->mem, &m->positionId, 4, posShape, 1,
                                                            ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, &val),
                   "position_ids tensor");
        inVals.push_back(val);
    }

    std::vector<std::string> outNameStore;
    outNameStore.push_back("logits");
    for (int i = 0; i < L; i++) {
        outNameStore.push_back("k_cache_self_" + std::to_string(i) + "_out");
        outNameStore.push_back("v_cache_self_" + std::to_string(i) + "_out");
    }
    std::vector<const char*> outNamesC;
    for (auto& s : outNameStore) outNamesC.push_back(s.c_str());

    const int promptLen = (int)args.prompt.size();
    double probSum = 0;
    int probCount = 0;
    float noSpeechProb = 0;
    int steps = 0;

    if (ok) {
        double tDec0 = nowMs();
        for (int step = 0; step < args.maxTokens && step < WINDOW - 1; step++) {
            m->inputId = (step < promptLen) ? args.prompt[step]
                                            : res->tokens.back();
            m->positionId = step;
            m->mask[WINDOW - 1 - step] = MASK_ATTEND_U16;

            std::vector<OrtValue*> outs(1 + 2 * L, nullptr);
            st = api->Run(m->dec, nullptr, inNames.data(), (const OrtValue* const*)inVals.data(),
                          inVals.size(), outNamesC.data(), outNamesC.size(), outs.data());
            if (!check(api, st, "decoder Run")) {
                ok = false;
                break;
            }
            steps++;
            for (int i = 0; i < 2 * L; i++) {
                void* data = nullptr;
                api->GetTensorMutableData(outs[1 + i], &data);
                memcpy(m->selfKV[i].data(), data, kvBytes);
            }
            if (step == 0) {
                void* ldata = nullptr;
                api->GetTensorMutableData(outs[0], &ldata);
                auto* logits = static_cast<uint16_t*>(ldata);
                uint16_t mx = logits[0];
                for (int i = 1; i < args.vocabSize; i++)
                    if (logits[i] > mx) mx = logits[i];
                double denom = 0;
                for (int i = 0; i < args.vocabSize; i++)
                    denom += exp(((int)logits[i] - (int)mx) * g_logitsScale);
                noSpeechProb = (float)(exp(((int)logits[args.noSpeechId] - (int)mx) * g_logitsScale) / denom);
            }
            if (step >= promptLen - 1) {
                void* ldata = nullptr;
                api->GetTensorMutableData(outs[0], &ldata);
                auto* logits = static_cast<uint16_t*>(ldata);
                int best = 0;
                for (int i = 1; i <= args.eot; i++)
                    if (logits[i] > logits[best]) best = i;
                double denom = 0;
                for (int i = 0; i <= args.eot; i++)
                    denom += exp(((int)logits[i] - (int)logits[best]) * g_logitsScale);
                probSum += 1.0 / denom;
                probCount++;
                for (auto* o : outs) api->ReleaseValue(o);
                if (best == args.eot) break;
                res->tokens.push_back(best);
            } else {
                for (auto* o : outs) api->ReleaseValue(o);
            }
        }
        res->decMs = nowMs() - tDec0;
    }

    for (size_t i = 0; i < inVals.size(); i++) {
        bool isCross = i >= (size_t)(2 + 2 * L) && i < (size_t)(2 + 4 * L);
        if (!isCross && inVals[i]) api->ReleaseValue(inVals[i]);
    }
    res->steps = steps;
    res->generated = (int)res->tokens.size();
    res->avgProb = probCount ? (float)(probSum / probCount) : 0.0f;
    res->noSpeechProb = noSpeechProb;
    res->ok = ok;
    (void)kvElem;
    (void)vocab;
    return ok;
}

std::string decodeTokens(const std::vector<std::string>& vocab,
                         const std::vector<int32_t>& tokens) {
    std::string out;
    for (int32_t id : tokens) {
        if (id < 0 || id >= (int32_t)vocab.size()) continue;
        if (vocab[id].empty()) continue;
        std::vector<uint8_t> b = b64decode(vocab[id]);
        out.append((const char*)b.data(), b.size());
    }
    return out;
}

void usage() {
    fprintf(stderr,
            "usage: npu_whisper_cli --lib-dir DIR --enc encoder.onnx --dec decoder.onnx\n"
            "       --filters mel_filters.bin --wav audio.wav [--vocab whisper_vocab.json]\n"
            "       [--prompt 50258,50259,50359,50363] [--perf high_performance] [--runs 1]\n"
            "       [--max-tokens 199] [--layers 12] [--kv-heads 12]\n"
            "       [--mel-scale F] [--mel-zp N] [--logits-scale F] [--eot 50257]\n"
            "       [--no-speech-id 50362] [--vocab-size 51865]\n");
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                logErr("missing value for %s", name);
                exit(2);
            }
            return argv[++i];
        };
        if (k == "--lib-dir") args.libDir = need("--lib-dir");
        else if (k == "--enc") args.encPath = need("--enc");
        else if (k == "--dec") args.decPath = need("--dec");
        else if (k == "--filters") args.filtersPath = need("--filters");
        else if (k == "--vocab") args.vocabPath = need("--vocab");
        else if (k == "--wav") args.wavPath = need("--wav");
        else if (k == "--perf") args.perfMode = need("--perf");
        else if (k == "--runs") args.runs = atoi(need("--runs"));
        else if (k == "--max-tokens") args.maxTokens = atoi(need("--max-tokens"));
        else if (k == "--layers") args.layers = atoi(need("--layers"));
        else if (k == "--kv-heads") args.kvHeads = atoi(need("--kv-heads"));
        else if (k == "--mel-scale") g_melScale = atof(need("--mel-scale"));
        else if (k == "--mel-zp") g_melZp = atoi(need("--mel-zp"));
        else if (k == "--logits-scale") g_logitsScale = (float)atof(need("--logits-scale"));
        else if (k == "--eot") args.eot = atoi(need("--eot"));
        else if (k == "--no-speech-id") args.noSpeechId = atoi(need("--no-speech-id"));
        else if (k == "--vocab-size") args.vocabSize = atoi(need("--vocab-size"));
        else if (k == "--prompt") {
            const char* s = need("--prompt");
            args.prompt.clear();
            const char* p = s;
            while (*p) {
                char* end = nullptr;
                long v = strtol(p, &end, 10);
                if (end == p) break;
                args.prompt.push_back((int32_t)v);
                p = end;
                if (*p == ',') p++;
            }
        } else if (k == "--verbose") args.verbose = true;
        else if (k == "--help" || k == "-h") {
            usage();
            return 0;
        } else {
            logErr("unknown arg: %s", k.c_str());
            usage();
            return 2;
        }
    }
    if (args.libDir.empty() || args.encPath.empty() || args.decPath.empty() ||
        args.filtersPath.empty() || args.wavPath.empty()) {
        usage();
        return 2;
    }
    args.encPath = args.encPath;
    if (args.runs < 1) args.runs = 1;

    if (!loadFilters(args.filtersPath)) return 3;
    std::vector<float> pcm;
    if (!readWav16kMono(args.wavPath, &pcm)) return 3;
    std::vector<std::string> vocab;
    if (!args.vocabPath.empty()) {
        vocab = loadVocab(args.vocabPath);
        if (vocab.empty()) logErr("warning: empty vocab");
    }
    fprintf(stdout, "AUDIO_SAMPLES=%zu DURATION_S=%.3f\n", pcm.size(), pcm.size() / 16000.0);
    fflush(stdout);

    Model model;
    if (!initModel(args, &model)) {
        destroyModel(&model);
        return 4;
    }

    int rc = 0;
    for (int r = 0; r < args.runs; r++) {
        RunResult res;
        if (!runOnce(&model, args, pcm, vocab, &res)) {
            logErr("RUN %d FAILED", r);
            rc = 5;
            break;
        }
        fprintf(stdout,
                "RESULT run=%d mel_ms=%.1f enc_ms=%.1f dec_ms=%.1f dec_steps=%d dec_ms_per_tok=%.2f "
                "tokens=%d avg_p=%.3f no_speech=%.4f\n",
                r, res.melMs, res.encMs, res.decMs, res.steps,
                res.steps ? res.decMs / res.steps : 0.0, res.generated, res.avgProb,
                res.noSpeechProb);
        fflush(stdout);
        if (!vocab.empty()) {
            std::string text = decodeTokens(vocab, res.tokens);
            fprintf(stdout, "TEXT run=%d ", r);
            fwrite(text.data(), 1, text.size(), stdout);
            fputc('\n', stdout);
            fflush(stdout);
        }
        fprintf(stdout, "TOKENS run=%d ", r);
        for (size_t i = 0; i < res.tokens.size(); i++)
            fprintf(stdout, "%s%ld", i ? "," : "", (long)res.tokens[i]);
        fputc('\n', stdout);
        fflush(stdout);
    }
    destroyModel(&model);
    return rc;
}
