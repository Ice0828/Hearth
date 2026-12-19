// Device/engine probe for the production WhisperEngine streaming path.
//
// Build with the Android NDK against whisper_engine.cpp + engine_interface.cpp
// + json_utils.cpp + logging.cpp (whisper C API symbols below are only used by
// the CPU fallback; NPU/Vulkan come from the staged DSOs). Usage:
//
//   engine_probe MODEL MODEL_SHA WAV MODE [lang] [stream_ms] [vad on|off] [overlap_ms] [tail_ms]
//
// MODE: auto | npu | vulkan | cpu. stream_ms=0 runs batch transcription.
// Streaming feeds 50 ms frames at 1x real time (sleep 50 ms per frame), then
// sleeps tail_ms before finalize(). With enableVad=true (vad on) the engine
// uses VAD pause-commit; vad off keeps the legacy fixed-window rolling path.
#include "whisper_engine.h"
#include "whisper.h"
#include "whisper_runtime_api.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__ANDROID__)
// The production logger uses __android_log_print (logcat). Mirror every line
// to stderr as well so device runs keep the geometry/inference log in the
// captured probe output without a separate logcat pull.
extern "C" int __android_log_print(int priority, const char* tag, const char* fmt, ...) {
    (void)priority;
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "%s: ", tag ? tag : "");
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
    va_end(args);
    return 0;
}
#endif

struct whisper_context { int dummy = 0; };

extern "C" {
whisper_context_params whisper_context_default_params() { return {}; }
whisper_full_params whisper_full_default_params(enum whisper_sampling_strategy) { return {}; }
whisper_context * whisper_init_with_params(whisper_model_loader *, whisper_context_params) { return nullptr; }
void whisper_free(whisper_context *) {}
void whisper_log_set(ggml_log_callback, void *) {}
int whisper_full(whisper_context *, whisper_full_params, const float *, int) { return -1; }
int whisper_full_n_segments(whisper_context *) { return 0; }
int whisper_full_lang_id(whisper_context *) { return 0; }
int64_t whisper_full_get_segment_t0(whisper_context *, int) { return 0; }
int64_t whisper_full_get_segment_t1(whisper_context *, int) { return 0; }
const char * whisper_full_get_segment_text(whisper_context *, int) { return ""; }
int whisper_full_n_tokens(whisper_context *, int) { return 0; }
whisper_token_data whisper_full_get_token_data(whisper_context *, int, int) { return {}; }
int whisper_lang_id(const char * language) {
    if (!language) return -1;
    static const char * const langs[] = {"en","zh","de","es","ru","ko","fr","ja","pt","tr","pl","ca","nl","ar","sv","it","id","hi","fi","vi","he","uk","el","ms","cs","ro","da","hu","ta","no","th","ur","hr","bg","lt","la","mi","ml","cy","sk","te","fa","lv","bn","sr","az","sl","kn","et","mk","br","eu","is","hy","ne","mn","bs","kk","sq","sw","gl","mr","pa","si","km","sn","yo","so","af","oc","ka","be","tg","sd","gu","am","yi","lo","uz","fo","ht","ps","tk","nn","mt","sa","lb","my","bo","tl","mg","as","tt","haw","ln","ha","ba","jw","su","yue"};
    for (size_t i = 0; i < sizeof(langs)/sizeof(langs[0]); ++i) if (std::strcmp(language, langs[i]) == 0) return (int) i;
    return -1;
}
int whisper_lang_max_id() { return 98; }
const char * whisper_lang_str(int) { return "en"; }
int whisper_model_type(whisper_context *) { return 0; }
int whisper_pcm_to_mel(whisper_context *, const float *, int, int) { return -1; }
int whisper_lang_auto_detect(whisper_context *, int, int, float * p) { if (p) p[0] = 1.0f; return 0; }
int whisper_token_lang(whisper_context *, int) { return 0; }
}

static std::vector<int16_t> readWav(const char * path, int * rateOut) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open wav");
    std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    if (b.size() < 44 || std::memcmp(b.data(), "RIFF", 4) || std::memcmp(b.data() + 8, "WAVE", 4))
        throw std::runtime_error("bad wav header");
    size_t off = 12, dataOff = 0, dataBytes = 0;
    int rate = 16000, channels = 1, bits = 16, format = 1;
    while (off + 8 <= b.size()) {
        uint32_t len; std::memcpy(&len, b.data() + off + 4, 4);
        if (!std::memcmp(b.data() + off, "fmt ", 4) && len >= 16 && off + 8 + len <= b.size()) {
            std::memcpy(&format, b.data() + off + 8, 2);
            std::memcpy(&channels, b.data() + off + 10, 2);
            std::memcpy(&rate, b.data() + off + 12, 4);
            std::memcpy(&bits, b.data() + off + 22, 2);
        } else if (!std::memcmp(b.data() + off, "data", 4)) {
            dataOff = off + 8; dataBytes = len; break;
        }
        off += 8 + len + (len & 1);
    }
    if (!dataOff || !dataBytes || dataOff + dataBytes > b.size()) throw std::runtime_error("missing data chunk");
    if (format != 1 || bits != 16 || channels < 1) throw std::runtime_error("expected PCM16");
    const size_t frames = dataBytes / (2 * channels);
    std::vector<int16_t> pcm(frames);
    const int16_t * raw = reinterpret_cast<const int16_t *>(b.data() + dataOff);
    for (size_t i = 0; i < frames; ++i) pcm[i] = raw[i * channels];
    *rateOut = rate;
    return pcm;
}

int main(int argc, char ** argv) {
    // Line-buffer stdout so large RESULT JSON lines never interleave with
    // engine log lines on stderr when both are merged into one captured file.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) {
        std::fprintf(stderr,
            "usage: %s MODEL MODEL_SHA WAV MODE [lang] [stream_ms] [vad on|off] [overlap_ms] [tail_ms]\n",
            argv[0]);
        return 2;
    }
    try {
        const std::string model = argv[1], sha = argv[2], wav = argv[3], mode = argv[4];
        const std::string lang = argc > 5 ? argv[5] : "en";
        const int streamChunkMs = argc > 6 ? std::atoi(argv[6]) : 0;
        const std::string vadArg = argc > 7 ? argv[7] : "off";
        const bool enableVad = vadArg == "on" || vadArg == "1" || vadArg == "true";
        const int overlapMs = argc > 8 ? std::atoi(argv[8]) : 1000;
        const int tailMs = argc > 9 ? std::atoi(argv[9]) : 1200;
        int rate = 16000;
        auto pcm = readWav(wav.c_str(), &rate);
        stt::EngineConfig config;
        config.modelPath = model;
        config.modelSha256 = sha;
        config.language = lang;
        config.numThreads = 4;
        config.whisperAcceleration = mode;
        config.enableTimestamps = true;
        config.enableVad = enableVad;
        config.chunkDurationMs = streamChunkMs > 0 ? streamChunkMs : 30000;
        config.contextDurationMs = overlapMs;
        config.audioProcessingMode = streamChunkMs > 0 ? stt::AudioProcessingMode::STREAMING : stt::AudioProcessingMode::BATCH;
        stt::WhisperEngine engine;
        auto initStart = std::chrono::steady_clock::now();
        bool ok = engine.initialize(config);
        auto initEnd = std::chrono::steady_clock::now();
        std::printf("INIT=%s INIT_MS=%.1f RUNTIME=%s\n", ok ? "ok" : "failed",
                    std::chrono::duration<double, std::milli>(initEnd - initStart).count(),
                    engine.getRuntimeDescription().c_str());
        std::fflush(stdout);
        if (!ok) {
            std::printf("ERR=%s\n", engine.getLastError().c_str());
            return 1;
        }
        if (streamChunkMs > 0) {
            std::printf("CONFIG chunk_ms=%d vad=%s overlap_ms=%d tail_ms=%d\n",
                        streamChunkMs, enableVad ? "on" : "off", overlapMs, tailMs);
            std::fflush(stdout);
            const size_t chunk = (size_t) rate * 50 / 1000; // 1x realtime 50 ms frames
            auto start = std::chrono::steady_clock::now();
            std::string lastPartialShown;
            for (size_t off = 0; off < pcm.size(); off += chunk) {
                const size_t n = std::min(chunk, pcm.size() - off);
                if (engine.pushAudio(pcm.data() + off, (int) n, rate) != 0) {
                    std::printf("PUSH_ERR=%s\n", engine.getLastError().c_str());
                    return 1;
                }
                const std::string partial = engine.getPartial();
                const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start).count();
                if (!partial.empty() && partial != lastPartialShown) {
                    lastPartialShown = partial;
                    std::printf("PARTIAL_MS=%lld\n", static_cast<long long>(elapsed));
                    std::printf("PARTIAL=%s\n", partial.c_str());
                    std::fflush(stdout);
                } else if (partial.empty() && !lastPartialShown.empty()) {
                    lastPartialShown.clear();
                    std::printf("PARTIAL_CLEAR_MS=%lld\n", static_cast<long long>(elapsed));
                    std::fflush(stdout);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if (tailMs > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(tailMs));
            }
            const std::string finalPartial = engine.getPartial();
            if (!finalPartial.empty() && finalPartial != lastPartialShown) {
                std::printf("PARTIAL=%s\n", finalPartial.c_str());
            }
            std::string out = engine.finalize();
            auto end = std::chrono::steady_clock::now();
            std::printf("ELAPSED_MS=%.1f\n", std::chrono::duration<double, std::milli>(end - start).count());
            std::printf("RESULT=%s\n", out.c_str());
            std::fflush(stdout);
            if (!out.empty()) {
                std::printf("ERR=%s\n", engine.getLastError().c_str());
                return 0;
            }
            std::printf("ERR=%s\n", engine.getLastError().c_str());
            return 1;
        }
        auto start = std::chrono::steady_clock::now();
        std::string out = engine.transcribeBatch(pcm.data(), (int) pcm.size(), rate);
        auto end = std::chrono::steady_clock::now();
        std::printf("ELAPSED_MS=%.1f\n", std::chrono::duration<double, std::milli>(end - start).count());
        std::printf("RESULT=%s\n", out.c_str());
        std::fflush(stdout);
        std::printf("ERR=%s\n", engine.getLastError().c_str());
        return out.empty() ? 1 : 0;
    } catch (const std::exception & e) {
        std::printf("EXCEPTION=%s\n", e.what());
        return 1;
    }
}
