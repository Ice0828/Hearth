// Hexagon NPU Whisper backend for Hearth (llama.cpp PR #34082 / Hexagon v69).
//
// Implements the HearthWhisperApi C ABI over ggml-backend + ggml-hexagon.
// The model is read directly from whisper.cpp legacy ggml .bin format through
// a verified-model loader callback (no preprocessing / cache conversion).
// Mel spectrogram, tokenizer, logit filters and windowing mirror whisper.cpp.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-hexagon.h"
#include "whisper_runtime_api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#define WHISPER_SAMPLE_RATE 16000
#define WHISPER_N_FFT       400
#define WHISPER_HOP_LENGTH  160
#define WHISPER_CHUNK_SIZE  30
#define SIN_COS_N_COUNT     WHISPER_N_FFT
#define GRAPH_SIZE          4096
#define MAX_MEL_THREADS     8
#define PROMPT_CHUNK_TOKENS 64
#define PROMPT_MAX_TOKENS   256

namespace {

using hex_token = int32_t;

// ----------------------------------------------------------------------------
// logging
// ----------------------------------------------------------------------------

struct HexLogSink {
    std::mutex mutex;
    ggml_log_callback callback = nullptr;
    void * user_data = nullptr;
};

HexLogSink & logSink() {
    static HexLogSink sink;
    return sink;
}

void forwardGgmlLog(enum ggml_log_level level, const char * text, void * /* user_data */) {
    ggml_log_callback cb = nullptr;
    void * ud = nullptr;
    {
        std::lock_guard<std::mutex> lock(logSink().mutex);
        cb = logSink().callback;
        ud = logSink().user_data;
    }
    if (cb) cb(level, text, ud);
}

void pluginLog(enum ggml_log_level level, const char * fmt, ...) {
    char buffer[2048];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    ggml_log_callback cb = nullptr;
    void * ud = nullptr;
    {
        std::lock_guard<std::mutex> lock(logSink().mutex);
        cb = logSink().callback;
        ud = logSink().user_data;
    }
    if (cb) cb(level, buffer, ud);
}

void setLogCallback(ggml_log_callback cb, void * user_data) {
    {
        std::lock_guard<std::mutex> lock(logSink().mutex);
        logSink().callback = cb;
        logSink().user_data = user_data;
    }
    ggml_log_set(forwardGgmlLog, nullptr);
}

[[noreturn]] void fail(const std::string & message) {
    throw std::runtime_error(message);
}

// ----------------------------------------------------------------------------
// log-mel spectrogram (port of whisper.cpp, MIT)
// ----------------------------------------------------------------------------

namespace mel {

static float sin_vals[SIN_COS_N_COUNT];
static float cos_vals[SIN_COS_N_COUNT];
static float hann_window[WHISPER_N_FFT];
static std::once_flag init_once;

static void fill_sin_cos_table() {
    for (int i = 0; i < SIN_COS_N_COUNT; i++) {
        double theta = (2 * M_PI * i) / SIN_COS_N_COUNT;
        sin_vals[i] = sinf(theta);
        cos_vals[i] = cosf(theta);
    }
}

static void fill_hann_window(int length, bool periodic, float * output) {
    int offset = periodic ? 0 : -1;
    for (int i = 0; i < length; i++) {
        output[i] = 0.5f * (1.0f - cosf((2.0f * M_PI * i) / (length + offset)));
    }
}

static void init() {
    std::call_once(init_once, []() {
        fill_sin_cos_table();
        fill_hann_window(WHISPER_N_FFT, true, hann_window);
    });
}

static void dft(const float * in, int N, float * out) {
    const int sin_cos_step = SIN_COS_N_COUNT / N;
    for (int k = 0; k < N; k++) {
        float re = 0;
        float im = 0;
        for (int n = 0; n < N; n++) {
            int idx = (k * n * sin_cos_step) % SIN_COS_N_COUNT;
            re += in[n] * cos_vals[idx];
            im -= in[n] * sin_vals[idx];
        }
        out[k * 2 + 0] = re;
        out[k * 2 + 1] = im;
    }
}

static void fft(float * in, int N, float * out) {
    if (N == 1) {
        out[0] = in[0];
        out[1] = 0;
        return;
    }
    const int half_N = N / 2;
    if (N - half_N * 2 == 1) {
        dft(in, N, out);
        return;
    }
    float * even = in + N;
    for (int i = 0; i < half_N; ++i) even[i] = in[2 * i];
    float * even_fft = out + 2 * N;
    fft(even, half_N, even_fft);

    float * odd = even;
    for (int i = 0; i < half_N; ++i) odd[i] = in[2 * i + 1];
    float * odd_fft = even_fft + N;
    fft(odd, half_N, odd_fft);

    const int sin_cos_step = SIN_COS_N_COUNT / N;
    for (int k = 0; k < half_N; k++) {
        int idx = k * sin_cos_step;
        float re = cos_vals[idx];
        float im = -sin_vals[idx];

        float re_odd = odd_fft[2 * k + 0];
        float im_odd = odd_fft[2 * k + 1];

        out[2 * k + 0] = even_fft[2 * k + 0] + re * re_odd - im * im_odd;
        out[2 * k + 1] = even_fft[2 * k + 1] + re * im_odd + im * re_odd;

        out[2 * (k + half_N) + 0] = even_fft[2 * k + 0] - re * re_odd + im * im_odd;
        out[2 * (k + half_N) + 1] = even_fft[2 * k + 1] - re * im_odd - im * re_odd;
    }
}

struct filters_t {
    int n_mel = 0;
    int n_fft = 0;
    std::vector<float> data;
};

struct mel_t {
    int n_mel = 0;
    int n_len = 0;
    int n_len_org = 0;
    std::vector<float> data; // [n_mel][n_len]
};

static void worker(int ith, const std::vector<float> & samples, int n_samples,
                   int n_threads, const filters_t & filters, mel_t & out) {
    const int frame_size = WHISPER_N_FFT;
    const int frame_step = WHISPER_HOP_LENGTH;
    std::vector<float> fft_in(frame_size * 2, 0.0f);
    std::vector<float> fft_out(frame_size * 2 * 2 * 2);
    const int n_fft = filters.n_fft;

    int i = ith;
    for (; i < std::min(n_samples / frame_step + 1, out.n_len); i += n_threads) {
        const int offset = i * frame_step;
        for (int j = 0; j < std::min(frame_size, n_samples - offset); j++) {
            fft_in[j] = hann_window[j] * samples[offset + j];
        }
        if (n_samples - offset < frame_size) {
            std::fill(fft_in.begin() + (n_samples - offset), fft_in.end(), 0.0f);
        }
        fft(fft_in.data(), frame_size, fft_out.data());
        for (int j = 0; j < n_fft; j++) {
            fft_out[j] = fft_out[2 * j + 0] * fft_out[2 * j + 0] + fft_out[2 * j + 1] * fft_out[2 * j + 1];
        }
        for (int j = 0; j < out.n_mel; j++) {
            double sum = 0.0;
            int k = 0;
            for (; k < n_fft - 3; k += 4) {
                sum +=
                    fft_out[k + 0] * filters.data[j * n_fft + k + 0] +
                    fft_out[k + 1] * filters.data[j * n_fft + k + 1] +
                    fft_out[k + 2] * filters.data[j * n_fft + k + 2] +
                    fft_out[k + 3] * filters.data[j * n_fft + k + 3];
            }
            for (; k < n_fft; k++) {
                sum += fft_out[k] * filters.data[j * n_fft + k];
            }
            sum = log10(std::max(sum, 1e-10));
            out.data[j * out.n_len + i] = (float) sum;
        }
    }
    const float zero = log10f(1e-10f);
    for (; i < out.n_len; i += n_threads) {
        for (int j = 0; j < out.n_mel; j++) {
            out.data[j * out.n_len + i] = zero;
        }
    }
}

static mel_t compute(const float * samples, int n_samples, const filters_t & filters, int n_threads) {
    init();
    if (!samples || n_samples <= 0) fail("mel: invalid audio input");
    const int frame_size = WHISPER_N_FFT;
    const int frame_step = WHISPER_HOP_LENGTH;
    const int64_t stage_1_pad = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SIZE;
    const int64_t stage_2_pad = frame_size / 2;

    std::vector<float> samples_padded((size_t) n_samples + stage_1_pad + stage_2_pad * 2, 0.0f);
    std::copy(samples, samples + n_samples, samples_padded.begin() + stage_2_pad);
    std::reverse_copy(samples + 1, samples + 1 + stage_2_pad, samples_padded.begin());

    mel_t out;
    out.n_mel = filters.n_mel;
    out.n_len = (int) (((int64_t) samples_padded.size() - frame_size) / frame_step);
    out.n_len_org = 1 + (int) (((int64_t) n_samples + stage_2_pad - frame_size) / frame_step);
    if (out.n_len_org < 0) out.n_len_org = 0;
    out.data.resize((size_t) out.n_mel * out.n_len);

    int n_pad_samples = n_samples + (int) stage_2_pad;
    if (n_threads > MAX_MEL_THREADS) n_threads = MAX_MEL_THREADS;
    if (n_threads < 1) n_threads = 1;

    std::vector<std::thread> workers;
    for (int iw = 1; iw < n_threads; ++iw) {
        workers.emplace_back(worker, iw, std::cref(samples_padded), n_pad_samples, n_threads,
                             std::cref(filters), std::ref(out));
    }
    worker(0, samples_padded, n_pad_samples, n_threads, filters, out);
    for (auto & w : workers) w.join();

    double mmax = -1e20;
    for (float v : out.data) {
        if (v > mmax) mmax = v;
    }
    mmax -= 8.0;
    for (float & v : out.data) {
        double d = v;
        if (d < mmax) d = mmax;
        d = (d + 4.0) / 4.0;
        v = (float) d;
    }
    return out;
}

} // namespace mel

// ----------------------------------------------------------------------------
// language table (mirrors whisper.cpp g_lang)
// ----------------------------------------------------------------------------

struct LangEntry { const char * code; int id; const char * full; };
static const LangEntry kLanguages[] = {
    {"en",0,"english"}, {"zh",1,"chinese"}, {"de",2,"german"}, {"es",3,"spanish"},
    {"ru",4,"russian"}, {"ko",5,"korean"}, {"fr",6,"french"}, {"ja",7,"japanese"},
    {"pt",8,"portuguese"}, {"tr",9,"turkish"}, {"pl",10,"polish"}, {"ca",11,"catalan"},
    {"nl",12,"dutch"}, {"ar",13,"arabic"}, {"sv",14,"swedish"}, {"it",15,"italian"},
    {"id",16,"indonesian"}, {"hi",17,"hindi"}, {"fi",18,"finnish"}, {"vi",19,"vietnamese"},
    {"he",20,"hebrew"}, {"uk",21,"ukrainian"}, {"el",22,"greek"}, {"ms",23,"malay"},
    {"cs",24,"czech"}, {"ro",25,"romanian"}, {"da",26,"danish"}, {"hu",27,"hungarian"},
    {"ta",28,"tamil"}, {"no",29,"norwegian"}, {"th",30,"thai"}, {"ur",31,"urdu"},
    {"hr",32,"croatian"}, {"bg",33,"bulgarian"}, {"lt",34,"lithuanian"}, {"la",35,"latin"},
    {"mi",36,"maori"}, {"ml",37,"malayalam"}, {"cy",38,"welsh"}, {"sk",39,"slovak"},
    {"te",40,"telugu"}, {"fa",41,"persian"}, {"lv",42,"latvian"}, {"bn",43,"bengali"},
    {"sr",44,"serbian"}, {"az",45,"azerbaijani"}, {"sl",46,"slovenian"}, {"kn",47,"kannada"},
    {"et",48,"estonian"}, {"mk",49,"macedonian"}, {"br",50,"breton"}, {"eu",51,"basque"},
    {"is",52,"icelandic"}, {"hy",53,"armenian"}, {"ne",54,"nepali"}, {"mn",55,"mongolian"},
    {"bs",56,"bosnian"}, {"kk",57,"kazakh"}, {"sq",58,"albanian"}, {"sw",59,"swahili"},
    {"gl",60,"galician"}, {"mr",61,"marathi"}, {"pa",62,"punjabi"}, {"si",63,"sinhala"},
    {"km",64,"khmer"}, {"sn",65,"shona"}, {"yo",66,"yoruba"}, {"so",67,"somali"},
    {"af",68,"afrikaans"}, {"oc",69,"occitan"}, {"ka",70,"georgian"}, {"be",71,"belarusian"},
    {"tg",72,"tajik"}, {"sd",73,"sindhi"}, {"gu",74,"gujarati"}, {"am",75,"amharic"},
    {"yi",76,"yiddish"}, {"lo",77,"lao"}, {"uz",78,"uzbek"}, {"fo",79,"faroese"},
    {"ht",80,"haitian creole"}, {"ps",81,"pashto"}, {"tk",82,"turkmen"}, {"nn",83,"nynorsk"},
    {"mt",84,"maltese"}, {"sa",85,"sanskrit"}, {"lb",86,"luxembourgish"}, {"my",87,"myanmar"},
    {"bo",88,"tibetan"}, {"tl",89,"tagalog"}, {"mg",90,"malagasy"}, {"as",91,"assamese"},
    {"tt",92,"tatar"}, {"haw",93,"hawaiian"}, {"ln",94,"lingala"}, {"ha",95,"hausa"},
    {"ba",96,"bashkir"}, {"jw",97,"javanese"}, {"su",98,"sundanese"}, {"yue",99,"cantonese"},
};
static constexpr int kLanguageCount = (int) (sizeof(kLanguages) / sizeof(kLanguages[0]));
static constexpr int kLangMaxId = 99;

int langIdFromString(const char * language) {
    if (!language) return -1;
    for (const auto & l : kLanguages) {
        if (std::strcmp(l.code, language) == 0) return l.id;
    }
    for (const auto & l : kLanguages) {
        if (std::strcmp(l.full, language) == 0) return l.id;
    }
    return -1;
}

const char * langStrFromId(int id) {
    for (const auto & l : kLanguages) {
        if (l.id == id) return l.code;
    }
    return nullptr;
}

// ----------------------------------------------------------------------------
// model / context structures
// ----------------------------------------------------------------------------

struct HexHparams {
    int32_t n_vocab = 0;
    int32_t n_audio_ctx = 0;
    int32_t n_audio_state = 0;
    int32_t n_audio_head = 0;
    int32_t n_audio_layer = 0;
    int32_t n_text_ctx = 0;
    int32_t n_text_state = 0;
    int32_t n_text_head = 0;
    int32_t n_text_layer = 0;
    int32_t n_mels = 0;
    int32_t ftype = 0;
    int32_t n_fft = 0;
    float eps = 1e-5f;
};

struct HexEncLayer {
    ggml_tensor * attn_ln_0_w = nullptr, * attn_ln_0_b = nullptr;
    ggml_tensor * attn_q_w = nullptr, * attn_q_b = nullptr;
    ggml_tensor * attn_k_w = nullptr;
    ggml_tensor * attn_v_w = nullptr, * attn_v_b = nullptr;
    ggml_tensor * attn_ln_1_w = nullptr, * attn_ln_1_b = nullptr;
    ggml_tensor * mlp_ln_w = nullptr, * mlp_ln_b = nullptr;
    ggml_tensor * mlp_0_w = nullptr, * mlp_0_b = nullptr;
    ggml_tensor * mlp_1_w = nullptr, * mlp_1_b = nullptr;
};

struct HexDecLayer {
    ggml_tensor * attn_ln_0_w = nullptr, * attn_ln_0_b = nullptr;
    ggml_tensor * attn_q_w = nullptr, * attn_q_b = nullptr;
    ggml_tensor * attn_k_w = nullptr;
    ggml_tensor * attn_v_w = nullptr, * attn_v_b = nullptr;
    ggml_tensor * attn_ln_1_w = nullptr, * attn_ln_1_b = nullptr;
    ggml_tensor * cross_attn_ln_0_w = nullptr, * cross_attn_ln_0_b = nullptr;
    ggml_tensor * cross_attn_q_w = nullptr, * cross_attn_q_b = nullptr;
    ggml_tensor * cross_attn_k_w = nullptr;
    ggml_tensor * cross_attn_v_w = nullptr, * cross_attn_v_b = nullptr;
    ggml_tensor * cross_attn_ln_1_w = nullptr, * cross_attn_ln_1_b = nullptr;
    ggml_tensor * mlp_ln_w = nullptr, * mlp_ln_b = nullptr;
    ggml_tensor * mlp_0_w = nullptr, * mlp_0_b = nullptr;
    ggml_tensor * mlp_1_w = nullptr, * mlp_1_b = nullptr;
};

struct HexModel {
    HexHparams hp;
    mel::filters_t filters;
    std::vector<std::string> tokens;
    std::unordered_map<std::string, int> token_to_id;
    int model_type = 0;
    int token_eot = 50256;
    int token_sot = 50257;
    int token_translate = 50357;
    int token_transcribe = 50358;
    int token_solm = 50359;
    int token_prev = 50360;
    int token_nosp = 50361;
    int token_not = 50362;
    int token_beg = 50363;
    int num_languages = 0;
    bool multilingual = false;
    int n_ctx_self = 0;

    ggml_tensor * e_pe = nullptr;
    ggml_tensor * e_conv_1_w = nullptr, * e_conv_1_b = nullptr;
    ggml_tensor * e_conv_2_w = nullptr, * e_conv_2_b = nullptr;
    ggml_tensor * e_ln_w = nullptr, * e_ln_b = nullptr;

    ggml_tensor * d_pe = nullptr;
    ggml_tensor * d_te = nullptr;
    ggml_tensor * d_te_cpu = nullptr;
    ggml_tensor * d_ln_w = nullptr, * d_ln_b = nullptr;

    std::vector<HexEncLayer> enc;
    std::vector<HexDecLayer> dec;

    ggml_tensor * mel_in = nullptr;
    ggml_tensor * embd_conv = nullptr;
    ggml_tensor * embd_enc = nullptr;
    ggml_tensor * kv_self_k = nullptr, * kv_self_v = nullptr;
    ggml_tensor * kv_cross_k = nullptr, * kv_cross_v = nullptr;
    ggml_tensor * kv_pad_k = nullptr, * kv_pad_v = nullptr;

    ggml_context * w_ctx = nullptr;
    ggml_backend_buffer_t w_buf = nullptr;
    ggml_context * pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_context * te_cpu_ctx = nullptr;
    ggml_backend_buffer_t te_cpu_buf = nullptr;
    std::vector<uint8_t> te_cpu_mem;
    std::vector<uint8_t> p_mem;
    std::vector<uint8_t> w_mem;
    size_t loaded_weight_bytes = 0;
    int loaded_tensors = 0;
    int expected_tensors = 0;

    std::vector<int> nst_suppressed;
};

struct HexMel {
    int n_mel = 0;
    int n_len = 0;
    int n_len_org = 0;
    std::vector<float> data;
};

struct HexSched {
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> meta;
};

struct HexSegment {
    int64_t t0 = 0;
    int64_t t1 = 0;
    std::string text;
    float no_speech_prob = 0.0f;
    std::vector<whisper_token_data> tokens;
    bool speaker_turn_next = false;
};

} // namespace

struct whisper_context {
    HexModel m;
    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    ggml_backend_t cpu_backend = nullptr;
    ggml_backend_t htp_backend = nullptr;
    ggml_backend_buffer_type_t cpu_buft = nullptr;
    ggml_backend_buffer_type_t htp_buft = nullptr;
    HexSched sched_conv;
    HexSched sched_enc;
    HexSched sched_cross;
    HexSched sched_prompt;
    HexSched sched_step;
    HexMel mel;
    bool has_mel = false;
    std::vector<HexSegment> segments;
    std::vector<int32_t> prompt_past1;
    int lang_id = 0;
    std::string last_error;
};

namespace {

// ----------------------------------------------------------------------------
// model loading (legacy whisper.cpp ggml .bin)
// ----------------------------------------------------------------------------

uint32_t readU32(whisper_model_loader * loader, const char * what) {
    uint32_t value = 0;
    if (!loader || !loader->read || loader->read(loader->context, &value, sizeof(value)) != sizeof(value)) {
        fail(std::string("legacy model: short read while reading ") + what);
    }
    return value;
}

int32_t readI32(whisper_model_loader * loader, const char * what) {
    int32_t value = 0;
    if (!loader || !loader->read || loader->read(loader->context, &value, sizeof(value)) != sizeof(value)) {
        fail(std::string("legacy model: short read while reading ") + what);
    }
    return value;
}

void readExact(whisper_model_loader * loader, void * dst, size_t bytes, const char * what) {
    if (bytes == 0) return;
    if (!loader || !loader->read || loader->read(loader->context, dst, bytes) != bytes) {
        fail(std::string("legacy model: short read while reading ") + what);
    }
}

ggml_tensor * newTensor1(ggml_context * ctx, ggml_type type, int64_t n0, const char * name) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, type, n0);
    ggml_set_name(t, name);
    return t;
}

ggml_tensor * newTensor2(ggml_context * ctx, ggml_type type, int64_t n0, int64_t n1, const char * name) {
    ggml_tensor * t = ggml_new_tensor_2d(ctx, type, n0, n1);
    ggml_set_name(t, name);
    return t;
}

ggml_tensor * newTensor3(ggml_context * ctx, ggml_type type, int64_t n0, int64_t n1, int64_t n2, const char * name) {
    ggml_tensor * t = ggml_new_tensor_3d(ctx, type, n0, n1, n2);
    ggml_set_name(t, name);
    return t;
}

void initSpecialTokens(HexModel & m) {
    m.multilingual = m.hp.n_vocab >= 51865;
    m.num_languages = m.hp.n_vocab - 51765 - (m.multilingual ? 1 : 0);
    m.token_eot = 50256;
    m.token_sot = 50257;
    m.token_translate = 50357;
    m.token_transcribe = 50358;
    m.token_solm = 50359;
    m.token_prev = 50360;
    m.token_nosp = 50361;
    m.token_not = 50362;
    m.token_beg = 50363;
    if (m.multilingual) {
        m.token_eot++;
        m.token_sot++;
        const int dt = m.num_languages - 98;
        m.token_translate += dt;
        m.token_transcribe += dt;
        m.token_solm += dt;
        m.token_prev += dt;
        m.token_nosp += dt;
        m.token_not += dt;
        m.token_beg += dt;
    }
    if (m.hp.n_audio_layer == 4) m.model_type = 1;
    else if (m.hp.n_audio_layer == 6) m.model_type = 2;
    else if (m.hp.n_audio_layer == 12) m.model_type = 3;
    else if (m.hp.n_audio_layer == 24) m.model_type = 4;
    else if (m.hp.n_audio_layer == 32) m.model_type = 5;
    else m.model_type = 0;
}

void addLegacyToken(HexModel & m, int id, const std::string & word) {
    if (id >= 0 && id < (int) m.tokens.size()) m.tokens[id] = word;
    m.token_to_id[word] = id;
}

// Synthesize token strings for ids not present in the legacy file, mirroring
// whisper.cpp's whisper_vocab initialisation. Also populates token_to_id for
// all existing tokens.
void finishVocab(HexModel & m, int file_vocab) {
    m.tokens.resize((size_t) m.hp.n_vocab);
    for (int i = file_vocab; i < m.hp.n_vocab; i++) {
        std::string word;
        if (i > m.token_beg) {
            word = "[_TT_" + std::to_string(i - m.token_beg) + "]";
        } else if (i == m.token_eot) {
            word = "[_EOT_]";
        } else if (i == m.token_sot) {
            word = "[_SOT_]";
        } else if (i == m.token_translate) {
            word = "[_TRANSLATE_]";
        } else if (i == m.token_transcribe) {
            word = "[_TRANSCRIBE_]";
        } else if (i == m.token_solm) {
            word = "[_SOLM_]";
        } else if (i == m.token_prev) {
            word = "[_PREV_]";
        } else if (i == m.token_nosp) {
            word = "[_NOSP_]";
        } else if (i == m.token_not) {
            word = "[_NOT_]";
        } else if (i == m.token_beg) {
            word = "[_BEG_]";
        } else if (i > m.token_sot && i <= m.token_sot + m.num_languages) {
            const char * code = langStrFromId(i - m.token_sot - 1);
            word = "[_LANG_" + std::string(code ? code : "?") + "]";
        } else {
            word = "[_extra_token_" + std::to_string(i) + "]";
        }
        m.tokens[i] = word;
        m.token_to_id[word] = i;
    }
}

const char * kNonSpeechTokens[] = {
    "\"", "#", "(", ")", "*", "+", "/", ":", ";", "<", "=", ">", "@", "[", "\\", "]", "^",
    "_", "`", "{", "|", "}", "~", "「", "」", "『", "』", "<<", ">>", "<<<", ">>>", "--",
    "---", "-(", "-[", "('", "(\"", "((", "))", "(((", ")))", "[[", "]]", "{{", "}}", "♪♪",
    "♪♪♪", "♩", "♪", "♫", "♬", "♭", "♮", "♯"
};

void buildNonSpeechMask(HexModel & m) {
    m.nst_suppressed.assign(m.hp.n_vocab, 0);
    auto suppress = [&](const std::string & key) {
        auto it = m.token_to_id.find(key);
        if (it != m.token_to_id.end() && it->second >= 0 && it->second < m.hp.n_vocab) {
            m.nst_suppressed[it->second] = 1;
        }
    };
    for (const char * token : kNonSpeechTokens) {
        suppress(token);
        suppress(std::string(" ") + token);
    }
    suppress(" -");
    suppress(" '");
}

ggml_type legacyWeightType(int32_t raw_ftype) {
    const int ftype = raw_ftype % GGML_QNT_VERSION_FACTOR;
    switch (ftype) {
        case GGML_FTYPE_ALL_F32: return GGML_TYPE_F32;
        case GGML_FTYPE_MOSTLY_F16: return GGML_TYPE_F16;
        case GGML_FTYPE_MOSTLY_Q4_0: return GGML_TYPE_Q4_0;
        case GGML_FTYPE_MOSTLY_Q4_1: return GGML_TYPE_Q4_1;
        case GGML_FTYPE_MOSTLY_Q5_0: return GGML_TYPE_Q5_0;
        case GGML_FTYPE_MOSTLY_Q5_1: return GGML_TYPE_Q5_1;
        case GGML_FTYPE_MOSTLY_Q8_0: return GGML_TYPE_Q8_0;
        default:
            fail("legacy model: unsupported ftype " + std::to_string(raw_ftype));
    }
}

void loadLegacyModel(whisper_context & ctx, whisper_model_loader * loader) {
    HexModel & m = ctx.m;
    const uint32_t magic = readU32(loader, "magic");
    if (magic != 0x67676d6c) {
        fail("legacy model: invalid magic (expected ggml .bin whisper model)");
    }
    m.hp.n_vocab        = readI32(loader, "n_vocab");
    m.hp.n_audio_ctx    = readI32(loader, "n_audio_ctx");
    m.hp.n_audio_state  = readI32(loader, "n_audio_state");
    m.hp.n_audio_head   = readI32(loader, "n_audio_head");
    m.hp.n_audio_layer  = readI32(loader, "n_audio_layer");
    m.hp.n_text_ctx     = readI32(loader, "n_text_ctx");
    m.hp.n_text_state   = readI32(loader, "n_text_state");
    m.hp.n_text_head    = readI32(loader, "n_text_head");
    m.hp.n_text_layer   = readI32(loader, "n_text_layer");
    m.hp.n_mels         = readI32(loader, "n_mels");
    m.hp.ftype          = readI32(loader, "ftype");

    const HexHparams & hp = m.hp;
    if (hp.n_vocab <= 0 || hp.n_vocab > 200000 ||
        hp.n_audio_ctx <= 0 || hp.n_audio_ctx > 8192 ||
        hp.n_audio_state <= 0 || hp.n_audio_state > 8192 ||
        hp.n_audio_head <= 0 || hp.n_audio_state % hp.n_audio_head != 0 ||
        hp.n_audio_layer <= 0 || hp.n_audio_layer > 64 ||
        hp.n_text_ctx <= 0 || hp.n_text_ctx > 4096 ||
        hp.n_text_state != hp.n_audio_state ||
        hp.n_text_head <= 0 || hp.n_text_state % hp.n_text_head != 0 ||
        hp.n_text_layer <= 0 || hp.n_text_layer > 64 ||
        hp.n_mels <= 0 || hp.n_mels > 256) {
        fail("legacy model: invalid or unsupported hyperparameters");
    }

    const int32_t n_mel = readI32(loader, "filter n_mel");
    const int32_t n_fft = readI32(loader, "filter n_fft");
    if (n_mel != hp.n_mels || n_fft != 201) {
        fail("legacy model: unsupported mel filter shape");
    }
    m.filters.n_mel = n_mel;
    m.filters.n_fft = n_fft;
    m.filters.data.resize((size_t) n_mel * n_fft);
    readExact(loader, m.filters.data.data(), m.filters.data.size() * sizeof(float), "mel filters");
    m.hp.n_fft = n_fft;

    const int32_t file_vocab = readI32(loader, "vocab count");
    if (file_vocab <= 0 || file_vocab > hp.n_vocab) {
        fail("legacy model: invalid vocabulary size");
    }
    m.tokens.resize((size_t) hp.n_vocab);
    for (int i = 0; i < file_vocab; i++) {
        const uint32_t len = readU32(loader, "token length");
        if (len > 65536) fail("legacy model: token too long");
        std::string word(len, '\0');
        readExact(loader, &word[0], len, "token");
        m.tokens[i] = word;
        m.token_to_id[word] = i;
    }
    initSpecialTokens(m);
    finishVocab(m, file_vocab);
    buildNonSpeechMask(m);

    const ggml_type wtype = legacyWeightType(m.hp.ftype);
    const ggml_type vtype = wtype == GGML_TYPE_F32 ? GGML_TYPE_F32 : GGML_TYPE_F16;

    auto newW = [&](std::initializer_list<int64_t> dims, ggml_type type, const char * name) -> ggml_tensor * {
        std::vector<int64_t> d(dims);
        if (d.size() == 1) return newTensor1(m.w_ctx, type, d[0], name);
        if (d.size() == 2) return newTensor2(m.w_ctx, type, d[0], d[1], name);
        if (d.size() == 3) return newTensor3(m.w_ctx, type, d[0], d[1], d[2], name);
        fail("internal: bad tensor dims");
    };

    // reserve metadata context for all model tensors
    const int expected = 11 + 15 * hp.n_audio_layer + 24 * hp.n_text_layer;
    m.expected_tensors = expected;
    m.w_mem.resize((size_t) (expected + 64) * ggml_tensor_overhead() + 1024 * 1024);
    ggml_init_params wip = { m.w_mem.size(), m.w_mem.data(), true };
    m.w_ctx = ggml_init(wip);
    if (!m.w_ctx) fail("failed to initialize weight metadata context");

    const std::string enc_pfx = "encoder.blocks.";
    const std::string dec_pfx = "decoder.blocks.";
    m.e_pe = newW({hp.n_audio_state, hp.n_audio_ctx}, GGML_TYPE_F32, "encoder.positional_embedding");
    m.e_conv_1_w = newW({3, hp.n_mels, hp.n_audio_state}, vtype, "encoder.conv1.weight");
    m.e_conv_1_b = newW({1, hp.n_audio_state}, GGML_TYPE_F32, "encoder.conv1.bias");
    m.e_conv_2_w = newW({3, hp.n_audio_state, hp.n_audio_state}, vtype, "encoder.conv2.weight");
    m.e_conv_2_b = newW({1, hp.n_audio_state}, GGML_TYPE_F32, "encoder.conv2.bias");
    m.e_ln_w = newW({hp.n_audio_state}, GGML_TYPE_F32, "encoder.ln_post.weight");
    m.e_ln_b = newW({hp.n_audio_state}, GGML_TYPE_F32, "encoder.ln_post.bias");

    m.d_pe = newW({hp.n_text_state, hp.n_text_ctx}, GGML_TYPE_F32, "decoder.positional_embedding");
    m.d_te = newW({hp.n_text_state, hp.n_vocab}, wtype, "decoder.token_embedding.weight");
    m.d_ln_w = newW({hp.n_text_state}, GGML_TYPE_F32, "decoder.ln.weight");
    m.d_ln_b = newW({hp.n_text_state}, GGML_TYPE_F32, "decoder.ln.bias");

    m.enc.resize(hp.n_audio_layer);
    for (int il = 0; il < hp.n_audio_layer; il++) {
        auto & l = m.enc[il];
        const std::string p = enc_pfx + std::to_string(il) + ".";
        const std::string n_attn_ln_w = p + "attn_ln.weight";
        const std::string n_attn_ln_b = p + "attn_ln.bias";
        const std::string n_q_w = p + "attn.query.weight";
        const std::string n_q_b = p + "attn.query.bias";
        const std::string n_k_w = p + "attn.key.weight";
        const std::string n_v_w = p + "attn.value.weight";
        const std::string n_v_b = p + "attn.value.bias";
        const std::string n_out_w = p + "attn.out.weight";
        const std::string n_out_b = p + "attn.out.bias";
        const std::string n_mlp_ln_w = p + "mlp_ln.weight";
        const std::string n_mlp_ln_b = p + "mlp_ln.bias";
        const std::string n_mlp_0_w = p + "mlp.0.weight";
        const std::string n_mlp_0_b = p + "mlp.0.bias";
        const std::string n_mlp_2_w = p + "mlp.2.weight";
        const std::string n_mlp_2_b = p + "mlp.2.bias";
        l.attn_ln_0_w = newW({hp.n_audio_state}, GGML_TYPE_F32, n_attn_ln_w.c_str());
        l.attn_ln_0_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_attn_ln_b.c_str());
        l.attn_q_w = newW({hp.n_audio_state, hp.n_audio_state}, wtype, n_q_w.c_str());
        l.attn_q_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_q_b.c_str());
        l.attn_k_w = newW({hp.n_audio_state, hp.n_audio_state}, wtype, n_k_w.c_str());
        l.attn_v_w = newW({hp.n_audio_state, hp.n_audio_state}, wtype, n_v_w.c_str());
        l.attn_v_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_v_b.c_str());
        l.attn_ln_1_w = newW({hp.n_audio_state, hp.n_audio_state}, wtype, n_out_w.c_str());
        l.attn_ln_1_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_out_b.c_str());
        l.mlp_ln_w = newW({hp.n_audio_state}, GGML_TYPE_F32, n_mlp_ln_w.c_str());
        l.mlp_ln_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_mlp_ln_b.c_str());
        l.mlp_0_w = newW({hp.n_audio_state, 4 * (int64_t) hp.n_audio_state}, wtype, n_mlp_0_w.c_str());
        l.mlp_0_b = newW({4 * (int64_t) hp.n_audio_state}, GGML_TYPE_F32, n_mlp_0_b.c_str());
        l.mlp_1_w = newW({4 * (int64_t) hp.n_audio_state, hp.n_audio_state}, wtype, n_mlp_2_w.c_str());
        l.mlp_1_b = newW({hp.n_audio_state}, GGML_TYPE_F32, n_mlp_2_b.c_str());
    }

    m.dec.resize(hp.n_text_layer);
    for (int il = 0; il < hp.n_text_layer; il++) {
        auto & l = m.dec[il];
        const std::string p = dec_pfx + std::to_string(il) + ".";
        const std::string n_attn_ln_w = p + "attn_ln.weight";
        const std::string n_attn_ln_b = p + "attn_ln.bias";
        const std::string n_q_w = p + "attn.query.weight";
        const std::string n_q_b = p + "attn.query.bias";
        const std::string n_k_w = p + "attn.key.weight";
        const std::string n_v_w = p + "attn.value.weight";
        const std::string n_v_b = p + "attn.value.bias";
        const std::string n_out_w = p + "attn.out.weight";
        const std::string n_out_b = p + "attn.out.bias";
        const std::string n_ca_ln_w = p + "cross_attn_ln.weight";
        const std::string n_ca_ln_b = p + "cross_attn_ln.bias";
        const std::string n_cq_w = p + "cross_attn.query.weight";
        const std::string n_cq_b = p + "cross_attn.query.bias";
        const std::string n_ck_w = p + "cross_attn.key.weight";
        const std::string n_cv_w = p + "cross_attn.value.weight";
        const std::string n_cv_b = p + "cross_attn.value.bias";
        const std::string n_cout_w = p + "cross_attn.out.weight";
        const std::string n_cout_b = p + "cross_attn.out.bias";
        const std::string n_mlp_ln_w = p + "mlp_ln.weight";
        const std::string n_mlp_ln_b = p + "mlp_ln.bias";
        const std::string n_mlp_0_w = p + "mlp.0.weight";
        const std::string n_mlp_0_b = p + "mlp.0.bias";
        const std::string n_mlp_2_w = p + "mlp.2.weight";
        const std::string n_mlp_2_b = p + "mlp.2.bias";

        l.attn_ln_0_w = newW({hp.n_text_state}, GGML_TYPE_F32, n_attn_ln_w.c_str());
        l.attn_ln_0_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_attn_ln_b.c_str());
        l.attn_q_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_q_w.c_str());
        l.attn_q_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_q_b.c_str());
        l.attn_k_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_k_w.c_str());
        l.attn_v_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_v_w.c_str());
        l.attn_v_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_v_b.c_str());
        l.attn_ln_1_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_out_w.c_str());
        l.attn_ln_1_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_out_b.c_str());
        l.cross_attn_ln_0_w = newW({hp.n_text_state}, GGML_TYPE_F32, n_ca_ln_w.c_str());
        l.cross_attn_ln_0_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_ca_ln_b.c_str());
        l.cross_attn_q_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_cq_w.c_str());
        l.cross_attn_q_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_cq_b.c_str());
        l.cross_attn_k_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_ck_w.c_str());
        l.cross_attn_v_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_cv_w.c_str());
        l.cross_attn_v_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_cv_b.c_str());
        l.cross_attn_ln_1_w = newW({hp.n_text_state, hp.n_text_state}, wtype, n_cout_w.c_str());
        l.cross_attn_ln_1_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_cout_b.c_str());
        l.mlp_ln_w = newW({hp.n_text_state}, GGML_TYPE_F32, n_mlp_ln_w.c_str());
        l.mlp_ln_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_mlp_ln_b.c_str());
        l.mlp_0_w = newW({hp.n_text_state, 4 * (int64_t) hp.n_text_state}, wtype, n_mlp_0_w.c_str());
        l.mlp_0_b = newW({4 * (int64_t) hp.n_text_state}, GGML_TYPE_F32, n_mlp_0_b.c_str());
        l.mlp_1_w = newW({4 * (int64_t) hp.n_text_state, hp.n_text_state}, wtype, n_mlp_2_w.c_str());
        l.mlp_1_b = newW({hp.n_text_state}, GGML_TYPE_F32, n_mlp_2_b.c_str());
    }

    // allocate weight tensor storage on HTP
    m.w_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.w_ctx, ctx.htp_buft);
    if (!m.w_buf) fail("failed to allocate Hexagon weight buffer (out of device memory)");
    ggml_backend_buffer_set_usage(m.w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // CPU copy of token embeddings (Q5_0 GET_ROWS is not supported on HTP)
    m.te_cpu_mem.resize(64 * 1024);
    ggml_init_params teip = { m.te_cpu_mem.size(), m.te_cpu_mem.data(), true };
    m.te_cpu_ctx = ggml_init(teip);
    if (!m.te_cpu_ctx) fail("failed to initialize token embedding metadata context");
    m.d_te_cpu = newTensor2(m.te_cpu_ctx, m.d_te->type, hp.n_text_state, hp.n_vocab,
                            "decoder.token_embedding.weight.cpu");
    m.te_cpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.te_cpu_ctx, ctx.cpu_buft);
    if (!m.te_cpu_buf) fail("failed to allocate CPU token embedding copy");
    ggml_backend_buffer_set_usage(m.te_cpu_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // persistent tensors: mel input, encoder handoff, KV caches
    m.n_ctx_self = GGML_PAD(hp.n_text_ctx, 256);
    m.p_mem.resize(64 * 1024);
    ggml_init_params pip = { m.p_mem.size(), m.p_mem.data(), true };
    m.pctx = ggml_init(pip);
    if (!m.pctx) fail("failed to initialize persistent metadata context");
    const ggml_type kv_type = GGML_TYPE_F16;
    m.mel_in = newTensor2(m.pctx, GGML_TYPE_F32, 2 * hp.n_audio_ctx, hp.n_mels, "mel");
    m.embd_conv = newTensor2(m.pctx, GGML_TYPE_F32, hp.n_audio_ctx, hp.n_audio_state, "embd_conv");
    m.embd_enc = newTensor2(m.pctx, GGML_TYPE_F32, hp.n_text_state, hp.n_audio_ctx, "embd_enc");
    m.kv_self_k = newTensor2(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * m.n_ctx_self, "kv_self_k");
    m.kv_self_v = newTensor2(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * m.n_ctx_self, "kv_self_v");
    m.kv_cross_k = newTensor2(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * hp.n_audio_ctx, "kv_cross_k");
    m.kv_cross_v = newTensor2(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * hp.n_audio_ctx, "kv_cross_v");
    m.kv_pad_k = newTensor2(m.pctx, kv_type, hp.n_audio_state, hp.n_audio_ctx, "kv_pad_k");
    m.kv_pad_v = newTensor2(m.pctx, kv_type, hp.n_audio_state, hp.n_audio_ctx, "kv_pad_v");
    m.pbuf = ggml_backend_alloc_ctx_tensors_from_buft(m.pctx, ctx.htp_buft);
    if (!m.pbuf) fail("failed to allocate persistent Hexagon buffer (out of device memory)");
    ggml_backend_buffer_clear(m.pbuf, 0);

    // read tensor payloads
    std::vector<uint8_t> tmp;
    std::vector<uint8_t> te_bytes;
    while (true) {
        uint8_t header[12];
        const size_t got = loader->read(loader->context, header, sizeof(header));
        if (got == 0) break;
        if (got != sizeof(header)) {
            fail("legacy model: truncated tensor header");
        }
        int32_t n_dims = 0, name_len = 0, ttype = 0;
        std::memcpy(&n_dims, header + 0, 4);
        std::memcpy(&name_len, header + 4, 4);
        std::memcpy(&ttype, header + 8, 4);
        if (n_dims < 1 || n_dims > 4 || name_len <= 0 || name_len > 1024) {
            fail("legacy model: invalid tensor header");
        }
        std::vector<int32_t> ne((size_t) n_dims, 1);
        readExact(loader, ne.data(), (size_t) n_dims * sizeof(int32_t), "tensor dims");
        std::string name((size_t) name_len, '\0');
        readExact(loader, &name[0], (size_t) name_len, "tensor name");
        ggml_tensor * t = ggml_get_tensor(m.w_ctx, name.c_str());
        if (!t) {
            fail("legacy model: unknown tensor '" + name + "'");
        }
        if ((int32_t) t->type != ttype ||
            t->ne[0] != ne[0] ||
            t->ne[1] != (n_dims > 1 ? ne[1] : 1) ||
            t->ne[2] != (n_dims > 2 ? ne[2] : 1) ||
            t->ne[3] != (n_dims > 3 ? ne[3] : 1)) {
            fail("legacy model: tensor '" + name + "' has unexpected type or shape");
        }
        const size_t nbytes = ggml_nbytes(t);
        tmp.resize(nbytes);
        readExact(loader, tmp.data(), nbytes, "tensor payload");
        if (name == "decoder.token_embedding.weight") {
            te_bytes = tmp;
        }
        ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        m.loaded_weight_bytes += nbytes;
        m.loaded_tensors++;
    }

    if (m.loaded_tensors != expected) {
        fail("legacy model: expected " + std::to_string(expected) + " tensors, loaded " +
             std::to_string(m.loaded_tensors));
    }
    if (te_bytes.empty()) {
        fail("legacy model: missing token embedding weight");
    }
    ggml_backend_tensor_set(m.d_te_cpu, te_bytes.data(), 0, te_bytes.size());
}

// ----------------------------------------------------------------------------
// graphs
// ----------------------------------------------------------------------------

static inline ggml_tensor * layerNorm(ggml_context * ctx, ggml_tensor * x,
                                      ggml_tensor * w, ggml_tensor * b, float eps) {
    x = ggml_norm(ctx, x, eps);
    x = ggml_mul(ctx, x, w);
    x = ggml_add(ctx, x, b);
    return x;
}

static inline ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    x = ggml_mul_mat(ctx, w, x);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

ggml_cgraph * buildConv(ggml_context * ctx0, HexModel & m, int n_ctx) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_state = hp.n_audio_state;
    // The mel window is a graph input so audio_ctx can vary per call (the
    // streaming engine shrinks it to the live window).
    ggml_tensor * mel = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 2 * n_ctx, hp.n_mels);
    ggml_set_name(mel, "mel");
    ggml_set_input(mel);
    ggml_tensor * cur = ggml_conv_1d_ph(ctx0, m.e_conv_1_w, mel, 1, 1);
    cur = ggml_add(ctx0, cur, m.e_conv_1_b);
    cur = ggml_gelu(ctx0, cur);
    cur = ggml_conv_1d_ph(ctx0, m.e_conv_2_w, cur, 2, 1);
    cur = ggml_add(ctx0, cur, m.e_conv_2_b);
    cur = ggml_gelu(ctx0, cur);
    ggml_tensor * dst = ggml_view_2d(ctx0, m.embd_conv, n_ctx, n_state,
                                     ggml_element_size(m.embd_conv) * n_ctx, 0);
    ggml_tensor * out = ggml_cpy(ctx0, cur, dst);
    ggml_set_name(out, "conv_out");
    ggml_build_forward_expand(gf, out);
    return gf;
}

ggml_cgraph * buildEncoder(ggml_context * ctx0, HexModel & m, int n_ctx) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_state = hp.n_audio_state;
    const int n_head = hp.n_audio_head;
    const int n_state_head = n_state / n_head;
    const float kq_scale = 1.0f / sqrtf((float) n_state_head);

    ggml_tensor * cur = ggml_view_2d(ctx0, m.embd_conv, n_ctx, n_state,
                                     ggml_element_size(m.embd_conv) * n_ctx, 0);
    ggml_tensor * e_pe = ggml_view_2d(ctx0, m.e_pe, n_state, n_ctx,
                                      ggml_element_size(m.e_pe) * n_state, 0);
    cur = ggml_add(ctx0, e_pe, ggml_cont(ctx0, ggml_transpose(ctx0, cur)));
    ggml_tensor * inpL = cur;

    for (int il = 0; il < hp.n_audio_layer; ++il) {
        const auto & l = m.enc[il];
        cur = layerNorm(ctx0, inpL, l.attn_ln_0_w, l.attn_ln_0_b, hp.eps);
        ggml_tensor * Qcur = linear(ctx0, l.attn_q_w, l.attn_q_b, cur);
        ggml_tensor * Kcur = linear(ctx0, l.attn_k_w, nullptr, cur);
        ggml_tensor * Vcur = linear(ctx0, l.attn_v_w, l.attn_v_b, cur);
        ggml_tensor * Q = ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_ctx), 0, 2, 1, 3);

        ggml_tensor * kdst = ggml_view_2d(ctx0, m.kv_pad_k, n_state, n_ctx,
                                          ggml_element_size(m.kv_pad_k) * n_state, 0);
        ggml_tensor * vdst = ggml_view_2d(ctx0, m.kv_pad_v, n_state, n_ctx,
                                          ggml_element_size(m.kv_pad_v) * n_state, 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kcur, kdst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vcur, vdst));

        ggml_tensor * K = ggml_view_3d(ctx0, m.kv_pad_k,
                n_state_head, n_ctx, n_head,
                ggml_element_size(m.kv_pad_k) * n_state,
                ggml_element_size(m.kv_pad_k) * n_state_head, 0);
        ggml_tensor * V = ggml_view_3d(ctx0, m.kv_pad_v,
                n_state_head, n_ctx, n_head,
                ggml_element_size(m.kv_pad_v) * n_state,
                ggml_element_size(m.kv_pad_v) * n_state_head, 0);

        cur = ggml_flash_attn_ext(ctx0, Q, K, V, nullptr, kq_scale, 0.0f, 0.0f);
        cur = ggml_reshape_2d(ctx0, cur, n_state, n_ctx);
        cur = linear(ctx0, l.attn_ln_1_w, l.attn_ln_1_b, cur);
        cur = ggml_add(ctx0, cur, inpL);
        ggml_tensor * inpFF = cur;
        cur = layerNorm(ctx0, inpFF, l.mlp_ln_w, l.mlp_ln_b, hp.eps);
        cur = linear(ctx0, l.mlp_0_w, l.mlp_0_b, cur);
        cur = ggml_gelu(ctx0, cur);
        cur = linear(ctx0, l.mlp_1_w, l.mlp_1_b, cur);
        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = layerNorm(ctx0, inpL, m.e_ln_w, m.e_ln_b, hp.eps);
    ggml_tensor * dst = ggml_view_2d(ctx0, m.embd_enc, n_state, n_ctx,
                                     ggml_element_size(m.embd_enc) * n_state, 0);
    ggml_tensor * out = ggml_cpy(ctx0, cur, dst);
    ggml_set_name(out, "encoder_out");
    ggml_build_forward_expand(gf, out);
    return gf;
}

ggml_cgraph * buildCross(ggml_context * ctx0, HexModel & m, int n_ctx) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_state = hp.n_text_state;
    const int max_ctx = hp.n_audio_ctx;
    ggml_tensor * cur = ggml_view_2d(ctx0, m.embd_enc, n_state, n_ctx,
                                     ggml_element_size(m.embd_enc) * n_state, 0);
    for (int il = 0; il < hp.n_text_layer; ++il) {
        const auto & l = m.dec[il];
        ggml_tensor * Kcross = linear(ctx0, l.cross_attn_k_w, nullptr, cur);
        ggml_tensor * Vcross = linear(ctx0, l.cross_attn_v_w, l.cross_attn_v_b, cur);
        const size_t layer_off = (size_t) ggml_element_size(m.kv_cross_k) * n_state * max_ctx * il;
        ggml_tensor * kdst = ggml_view_2d(ctx0, m.kv_cross_k, n_state, n_ctx,
                                          ggml_element_size(m.kv_cross_k) * n_state, layer_off);
        ggml_tensor * vdst = ggml_view_2d(ctx0, m.kv_cross_v, n_state, n_ctx,
                                          ggml_element_size(m.kv_cross_v) * n_state, layer_off);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kcross, kdst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vcross, vdst));
    }
    return gf;
}

ggml_cgraph * buildDecoder(ggml_context * ctx0, HexModel & m,
                           int n_tokens, int n_kv, int kv_head, int n_audio_ctx) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_state = hp.n_text_state;
    const int n_head = hp.n_text_head;
    const int n_state_head = n_state / n_head;
    const int n_ctx = m.n_ctx_self;
    const int max_audio_ctx = hp.n_audio_ctx;
    const float kq_scale = 1.0f / sqrtf((float) n_state_head);

    ggml_tensor * embd = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(embd, "embd");
    ggml_set_input(embd);
    ggml_tensor * position = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_name(position, "position");
    ggml_set_input(position);
    ggml_tensor * mask = ggml_new_tensor_3d(ctx0, GGML_TYPE_F16, n_kv, n_tokens, 1);
    ggml_set_name(mask, "KQ_mask");
    ggml_set_input(mask);

    if (!m.d_te_cpu || !m.d_pe || !embd || !position) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "decoder build: null tensor te_cpu=%p pe=%p embd=%p pos=%p\n",
                  (void*) m.d_te_cpu, (void*) m.d_pe, (void*) embd, (void*) position);
        fail("decoder build: missing tensor");
    }
    ggml_tensor * cur = ggml_add(ctx0,
            ggml_get_rows(ctx0, m.d_te_cpu, embd),
            ggml_get_rows(ctx0, m.d_pe, position));
    ggml_tensor * inpL = cur;

    for (int il = 0; il < hp.n_text_layer; ++il) {
        const auto & l = m.dec[il];
        cur = layerNorm(ctx0, inpL, l.attn_ln_0_w, l.attn_ln_0_b, hp.eps);

        ggml_tensor * Qcur = linear(ctx0, l.attn_q_w, l.attn_q_b, cur);
        ggml_tensor * Kcur = linear(ctx0, l.attn_k_w, nullptr, cur);
        ggml_tensor * Vcur = linear(ctx0, l.attn_v_w, l.attn_v_b, cur);

        const size_t kv_off = (size_t) ggml_element_size(m.kv_self_k) * n_state * (il * n_ctx + kv_head);
        ggml_tensor * kdst = ggml_view_2d(ctx0, m.kv_self_k, n_state, n_tokens,
                                          ggml_element_size(m.kv_self_k) * n_state, kv_off);
        ggml_tensor * vdst = ggml_view_2d(ctx0, m.kv_self_v, n_state, n_tokens,
                                          ggml_element_size(m.kv_self_v) * n_state, kv_off);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kcur, kdst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vcur, vdst));

        ggml_tensor * Q = ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_tokens), 0, 2, 1, 3);
        const size_t layer_kv_off = (size_t) ggml_element_size(m.kv_self_k) * n_state * n_ctx * il;
        ggml_tensor * K = ggml_view_3d(ctx0, m.kv_self_k,
                n_state_head, n_kv, n_head,
                ggml_element_size(m.kv_self_k) * n_state,
                ggml_element_size(m.kv_self_k) * n_state_head, layer_kv_off);
        ggml_tensor * V = ggml_view_3d(ctx0, m.kv_self_v,
                n_state_head, n_kv, n_head,
                ggml_element_size(m.kv_self_v) * n_state,
                ggml_element_size(m.kv_self_v) * n_state_head, layer_kv_off);

        cur = ggml_flash_attn_ext(ctx0, Q, K, V, mask, kq_scale, 0.0f, 0.0f);
        cur = ggml_reshape_2d(ctx0, cur, n_state, n_tokens);
        cur = linear(ctx0, l.attn_ln_1_w, l.attn_ln_1_b, cur);
        ggml_tensor * inpCA = ggml_add(ctx0, cur, inpL);

        cur = layerNorm(ctx0, inpCA, l.cross_attn_ln_0_w, l.cross_attn_ln_0_b, hp.eps);
        Qcur = linear(ctx0, l.cross_attn_q_w, l.cross_attn_q_b, cur);
        Q = ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_tokens), 0, 2, 1, 3);
        const size_t cross_off = (size_t) ggml_element_size(m.kv_cross_k) * n_state * max_audio_ctx * il;
        ggml_tensor * Kcross = ggml_view_3d(ctx0, m.kv_cross_k,
                n_state_head, n_audio_ctx, n_head,
                ggml_element_size(m.kv_cross_k) * n_state,
                ggml_element_size(m.kv_cross_k) * n_state_head, cross_off);
        ggml_tensor * Vcross = ggml_view_3d(ctx0, m.kv_cross_v,
                n_state_head, n_audio_ctx, n_head,
                ggml_element_size(m.kv_cross_v) * n_state,
                ggml_element_size(m.kv_cross_v) * n_state_head, cross_off);

        cur = ggml_flash_attn_ext(ctx0, Q, Kcross, Vcross, nullptr, kq_scale, 0.0f, 0.0f);
        cur = ggml_reshape_2d(ctx0, cur, n_state, n_tokens);
        cur = linear(ctx0, l.cross_attn_ln_1_w, l.cross_attn_ln_1_b, cur);
        cur = ggml_add(ctx0, cur, inpCA);
        ggml_tensor * inpFF = cur;

        cur = layerNorm(ctx0, inpFF, l.mlp_ln_w, l.mlp_ln_b, hp.eps);
        cur = linear(ctx0, l.mlp_0_w, l.mlp_0_b, cur);
        cur = ggml_gelu(ctx0, cur);
        cur = linear(ctx0, l.mlp_1_w, l.mlp_1_b, cur);
        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = layerNorm(ctx0, inpL, m.d_ln_w, m.d_ln_b, hp.eps);
    // Only the last token's logits are needed; projecting all prompt tokens
    // would waste compute and memory on long prompts.
    ggml_tensor * last = ggml_cont(ctx0, ggml_view_2d(ctx0, cur, n_state, 1,
                                                       cur->nb[1],
                                                       (size_t) (n_tokens - 1) * cur->nb[1]));
    ggml_tensor * logits = ggml_mul_mat(ctx0, m.d_te, last);
    ggml_set_name(logits, "logits");
    ggml_build_forward_expand(gf, logits);
    return gf;
}

// ----------------------------------------------------------------------------
// schedulers and graph execution
// ----------------------------------------------------------------------------

enum HexGraphKind { HG_CONV, HG_ENCODER, HG_CROSS, HG_DECODER };

ggml_context * allocMetaCtx(HexSched & sh) {
    if (sh.meta.empty()) {
        sh.meta.resize(ggml_tensor_overhead() * GRAPH_SIZE +
                       ggml_graph_overhead_custom(GRAPH_SIZE, false) + 2 * 1024 * 1024);
    }
    ggml_init_params p = { sh.meta.size(), sh.meta.data(), true };
    ggml_context * ctx = ggml_init(p);
    if (!ctx) fail("failed to initialize graph metadata context");
    return ctx;
}

ggml_cgraph * buildGraph(ggml_context * ctx, HexModel & m, HexGraphKind kind, int n_tokens, int kv_head, int n_audio_ctx) {
    switch (kind) {
        case HG_CONV: return buildConv(ctx, m, n_audio_ctx);
        case HG_ENCODER: return buildEncoder(ctx, m, n_audio_ctx);
        case HG_CROSS: return buildCross(ctx, m, n_audio_ctx);
        case HG_DECODER: return buildDecoder(ctx, m, n_tokens, m.n_ctx_self, kv_head, n_audio_ctx);
    }
    fail("internal: unknown graph kind");
}

void initSched(HexSched & sh, whisper_context & ctx, HexGraphKind kind, int reserve_tokens) {
    sh.sched = ggml_backend_sched_new(ctx.backends.data(), ctx.bufts.data(),
                                       (int) ctx.backends.size(), GRAPH_SIZE, false, true);
    if (!sh.sched) fail("failed to create ggml backend scheduler");
    ggml_context * meta = allocMetaCtx(sh);
    int n_tokens = kind == HG_DECODER ? reserve_tokens : 1;
    ggml_cgraph * gf = buildGraph(meta, ctx.m, kind, n_tokens, 0, ctx.m.hp.n_audio_ctx);
    const bool ok = ggml_backend_sched_reserve(sh.sched, gf);
    ggml_free(meta);
    if (!ok) fail("failed to reserve Hexagon compute buffers");
}

bool runConvGraph(HexSched & sh, HexModel & m, int n_ctx, const float * mel_host,
                  ggml_abort_callback abort_cb, void * abort_data) {
    if (abort_cb && abort_cb(abort_data)) return false;
    ggml_context * meta = allocMetaCtx(sh);
    ggml_cgraph * gf = buildGraph(meta, m, HG_CONV, 1, 0, n_ctx);
    if (!ggml_backend_sched_alloc_graph(sh.sched, gf)) {
        ggml_free(meta);
        fail("Hexagon conv graph allocation failed");
    }
    ggml_tensor * mel = ggml_graph_get_tensor(gf, "mel");
    if (!mel) {
        ggml_backend_sched_reset(sh.sched);
        ggml_free(meta);
        fail("Hexagon conv graph missing mel input");
    }
    ggml_backend_tensor_set(mel, mel_host, 0,
                            sizeof(float) * (size_t) 2 * n_ctx * (size_t) m.hp.n_mels);
    const enum ggml_status st = ggml_backend_sched_graph_compute(sh.sched, gf);
    ggml_backend_sched_synchronize(sh.sched);
    ggml_backend_sched_reset(sh.sched);
    ggml_free(meta);
    if (st != GGML_STATUS_SUCCESS) {
        fail("Hexagon conv graph compute failed with status " + std::to_string((int) st));
    }
    return true;
}

bool runSimpleGraph(HexSched & sh, HexModel & m, HexGraphKind kind, int n_audio_ctx,
                    ggml_abort_callback abort_cb, void * abort_data) {
    if (abort_cb && abort_cb(abort_data)) return false;
    ggml_context * meta = allocMetaCtx(sh);
    ggml_cgraph * gf = buildGraph(meta, m, kind, 1, 0, n_audio_ctx);
    if (!ggml_backend_sched_alloc_graph(sh.sched, gf)) {
        ggml_free(meta);
        fail("Hexagon graph allocation failed");
    }
    const enum ggml_status st = ggml_backend_sched_graph_compute(sh.sched, gf);
    ggml_backend_sched_synchronize(sh.sched);
    ggml_backend_sched_reset(sh.sched);
    ggml_free(meta);
    if (st != GGML_STATUS_SUCCESS) {
        fail("Hexagon graph compute failed with status " + std::to_string((int) st));
    }
    return true;
}

bool runDecoderGraph(HexSched & sh, HexModel & m, int n_tokens, int kv_head,
                     const int32_t * tokens, const int32_t * positions,
                     const uint16_t * mask_host, int n_audio_ctx,
                     std::vector<float> & logits_out,
                     ggml_abort_callback abort_cb, void * abort_data) {
    if (abort_cb && abort_cb(abort_data)) return false;
    if (n_tokens <= 0 || kv_head < 0 || kv_head + n_tokens > m.n_ctx_self) {
        fail("Hexagon decoder: KV cache position out of range");
    }
    ggml_context * meta = allocMetaCtx(sh);
    ggml_cgraph * gf = buildGraph(meta, m, HG_DECODER, n_tokens, kv_head, n_audio_ctx);
    if (!ggml_backend_sched_alloc_graph(sh.sched, gf)) {
        ggml_free(meta);
        fail("Hexagon decoder graph allocation failed");
    }
    ggml_tensor * embd = ggml_graph_get_tensor(gf, "embd");
    ggml_tensor * position = ggml_graph_get_tensor(gf, "position");
    ggml_tensor * mask = ggml_graph_get_tensor(gf, "KQ_mask");
    ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    if (!embd || !position || !mask || !logits) {
        ggml_backend_sched_reset(sh.sched);
        ggml_free(meta);
        fail("Hexagon decoder graph missing required tensors");
    }
    ggml_backend_tensor_set(embd, tokens, 0, sizeof(int32_t) * (size_t) n_tokens);
    ggml_backend_tensor_set(position, positions, 0, sizeof(int32_t) * (size_t) n_tokens);
    ggml_backend_tensor_set(mask, mask_host, 0, sizeof(uint16_t) * (size_t) m.n_ctx_self * (size_t) n_tokens);

    const enum ggml_status st = ggml_backend_sched_graph_compute(sh.sched, gf);
    ggml_backend_sched_synchronize(sh.sched);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_sched_reset(sh.sched);
        ggml_free(meta);
        fail("Hexagon decoder compute failed with status " + std::to_string((int) st));
    }
    logits_out.resize((size_t) m.hp.n_vocab);
    ggml_backend_tensor_get(logits, logits_out.data(), 0, sizeof(float) * (size_t) m.hp.n_vocab);
    ggml_backend_sched_reset(sh.sched);
    ggml_free(meta);
    return true;
}


// ----------------------------------------------------------------------------
// encoding / decoding primitives
// ----------------------------------------------------------------------------

bool encodeWindow(whisper_context & ctx, int seek, int n_ctx, int n_threads,
                  ggml_abort_callback abort_cb, void * abort_data) {
    HexModel & m = ctx.m;
    if (n_ctx <= 0 || n_ctx > m.hp.n_audio_ctx) fail("invalid audio_ctx");
    const int n_mels = m.hp.n_mels;
    const int mel_len = ctx.mel.n_len;
    std::vector<float> mel_in((size_t) 2 * n_ctx * n_mels, 0.0f);
    if (ctx.mel.n_mel == n_mels && seek < mel_len) {
        const int i0 = std::max(0, seek);
        const int i1 = std::min(mel_len, seek + 2 * n_ctx);
        for (int j = 0; j < n_mels; ++j) {
            for (int i = i0; i < i1; ++i) {
                mel_in[(size_t) j * 2 * n_ctx + (i - i0)] =
                    ctx.mel.data[(size_t) j * mel_len + i];
            }
        }
    }
    if (ctx.cpu_backend) {
        ggml_backend_cpu_set_n_threads(ctx.cpu_backend, std::clamp(n_threads, 1, 8));
    }
    if (!runConvGraph(ctx.sched_conv, m, n_ctx, mel_in.data(), abort_cb, abort_data)) return false;
    if (!runSimpleGraph(ctx.sched_enc, m, HG_ENCODER, n_ctx, abort_cb, abort_data)) return false;
    if (!runSimpleGraph(ctx.sched_cross, m, HG_CROSS, n_ctx, abort_cb, abort_data)) return false;
    return true;
}

bool decodePrompt(whisper_context & ctx, const std::vector<int32_t> & prompt,
                  int n_audio_ctx, std::vector<float> & logits_out,
                  ggml_abort_callback abort_cb, void * abort_data) {
    HexModel & m = ctx.m;
    const int n_kv = m.n_ctx_self;
    std::vector<int32_t> positions;
    std::vector<uint16_t> mask;
    int pos = 0;
    const int total = (int) prompt.size();
    if (total <= 0) fail("decoder: empty prompt");
    if (total > m.hp.n_text_ctx / 2 + 8) fail("decoder: prompt exceeds context budget");
    if (total > n_kv) fail("decoder: prompt exceeds KV capacity");
    while (pos < total) {
        const int chunk = std::min(PROMPT_CHUNK_TOKENS, total - pos);
        std::vector<int32_t> tokens(prompt.begin() + pos, prompt.begin() + pos + chunk);
        positions.resize((size_t) chunk);
        for (int j = 0; j < chunk; ++j) positions[j] = pos + j;
        mask.assign((size_t) n_kv * chunk, 0);
        const uint16_t neg_inf = 0xFC00;
        for (int j = 0; j < chunk; ++j) {
            const int qpos = pos + j;
            uint16_t * row = mask.data() + (size_t) j * n_kv;
            for (int i = 0; i < n_kv; ++i) row[i] = (i <= qpos) ? (uint16_t) 0 : neg_inf;
        }
        if (!runDecoderGraph(ctx.sched_prompt, m, chunk, pos, tokens.data(),
                             positions.data(), mask.data(), n_audio_ctx, logits_out,
                             abort_cb, abort_data)) {
            return false;
        }
        pos += chunk;
    }
    return true;
}

bool decodeStep(whisper_context & ctx, int32_t token, int pos, int n_audio_ctx,
                std::vector<float> & logits_out,
                ggml_abort_callback abort_cb, void * abort_data) {
    HexModel & m = ctx.m;
    const int n_kv = m.n_ctx_self;
    if (pos < 0 || pos >= n_kv) fail("decoder: step position out of range");
    const int32_t positions[1] = { pos };
    std::vector<uint16_t> mask((size_t) n_kv, 0);
    const uint16_t neg_inf = 0xFC00;
    for (int i = 0; i < n_kv; ++i) mask[(size_t) i] = (i <= pos) ? (uint16_t) 0 : neg_inf;
    return runDecoderGraph(ctx.sched_step, m, 1, pos, &token, positions, mask.data(),
                           n_audio_ctx, logits_out, abort_cb, abort_data);
}

// ----------------------------------------------------------------------------
// logits / sampling
// ----------------------------------------------------------------------------

void computeLogprobs(const std::vector<float> & logits, int n, std::vector<float> & logprobs) {
    const float logit_max = *std::max_element(logits.begin(), logits.begin() + n);
    float logsumexp = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (logits[i] > -INFINITY) logsumexp += expf(logits[i] - logit_max);
    }
    logsumexp = logf(logsumexp) + logit_max;
    for (int i = 0; i < n; ++i) {
        logprobs[i] = (logits[i] > -INFINITY) ? (logits[i] - logsumexp) : -INFINITY;
    }
}

void computeProbs(const std::vector<float> & logits, int n,
                  const std::vector<float> & logprobs, std::vector<float> & probs) {
    for (int i = 0; i < n; ++i) {
        probs[i] = (logits[i] == -INFINITY) ? 0.0f : expf(logprobs[i]);
    }
}

whisper_token_data sampleNextToken(whisper_context & ctx, const std::vector<float> & raw_logits,
                                   const std::vector<whisper_token_data> & tokens_cur,
                                   const whisper_full_params & params,
                                   int seek_delta, bool has_ts, float temperature) {
    HexModel & m = ctx.m;
    const int n = m.hp.n_vocab;
    std::vector<float> logits(raw_logits.begin(), raw_logits.begin() + n);
    std::vector<float> logprobs((size_t) n);
    std::vector<float> probs((size_t) n);
    const bool is_initial = tokens_cur.empty();

    if (temperature > 0.0f) {
        for (int i = 0; i < n; ++i) logits[i] /= temperature;
    }

    auto suppressId = [&](int id) {
        if (id >= 0 && id < n) logits[(size_t) id] = -INFINITY;
    };
    if (params.suppress_blank && is_initial) {
        suppressId(m.token_eot);
        auto it = m.token_to_id.find(" ");
        if (it != m.token_to_id.end()) suppressId(it->second);
    }
    suppressId(m.token_not);
    if (params.no_timestamps) {
        for (int i = m.token_beg; i < n; ++i) logits[(size_t) i] = -INFINITY;
    }
    suppressId(m.token_sot);
    suppressId(m.token_nosp);
    if (!params.tdrz_enable) suppressId(m.token_solm);
    suppressId(m.token_translate);
    suppressId(m.token_transcribe);
    suppressId(m.token_prev);
    for (int lang = 0; lang <= kLangMaxId; ++lang) {
        suppressId(m.token_sot + 1 + lang);
    }
    if (params.logits_filter_callback) {
        params.logits_filter_callback(&ctx, nullptr, tokens_cur.data(), (int) tokens_cur.size(),
                                      logits.data(), params.logits_filter_callback_user_data);
    }
    if (params.suppress_regex != nullptr) {
        try {
            std::regex re(params.suppress_regex);
            for (const auto & kv : m.token_to_id) {
                if (std::regex_match(kv.first, re)) suppressId(kv.second);
            }
        } catch (const std::regex_error & e) {
            fail(std::string("invalid suppress_regex: ") + e.what());
        }
    }
    if (params.suppress_nst) {
        for (int i = 0; i < n; ++i) {
            if (m.nst_suppressed[(size_t) i]) logits[(size_t) i] = -INFINITY;
        }
    }
    // timestamps must appear in pairs, except directly before EOT
    {
        const bool last_was_timestamp = !tokens_cur.empty() && tokens_cur.back().id >= m.token_beg;
        const bool penultimate_was_timestamp = tokens_cur.size() < 2 ||
            tokens_cur[tokens_cur.size() - 2].id >= m.token_beg;
        if (last_was_timestamp) {
            if (penultimate_was_timestamp) {
                for (int i = m.token_beg; i < n; ++i) logits[(size_t) i] = -INFINITY;
            } else {
                for (int i = 0; i < m.token_eot; ++i) logits[(size_t) i] = -INFINITY;
            }
        }
    }
    if (is_initial && params.max_initial_ts > 0.0f) {
        const float precision = (float) WHISPER_CHUNK_SIZE / (float) m.hp.n_audio_ctx;
        const int tid0 = (int) std::round(params.max_initial_ts / precision);
        for (int i = m.token_beg + tid0 + 1; i < n; ++i) logits[(size_t) i] = -INFINITY;
    }
    if (has_ts) {
        const int tid0 = seek_delta / 2;
        for (int i = m.token_beg; i < m.token_beg + tid0 && i < n; ++i) {
            logits[(size_t) i] = -INFINITY;
        }
    }

    computeLogprobs(logits, n, logprobs);

    // If the summed timestamp probability beats every text token, sample a timestamp.
    {
        float timestamp_logprob = -INFINITY;
        float logsumexp = 0.0f;
        float logprob_max = -INFINITY;
        if (m.token_beg < n) {
            logprob_max = *std::max_element(logprobs.begin() + m.token_beg, logprobs.begin() + n);
            for (int i = m.token_beg; i < n; ++i) {
                if (logprobs[(size_t) i] > -INFINITY) {
                    logsumexp += expf(logprobs[(size_t) i] - logprob_max);
                }
            }
        }
        if (logsumexp > 0.0f) timestamp_logprob = logf(logsumexp) + logprob_max;
        const float max_text_token_logprob = *std::max_element(logprobs.begin(), logprobs.begin() + std::min(n, m.token_beg));
        if (timestamp_logprob > max_text_token_logprob) {
            for (int i = 0; i < std::min(n, m.token_beg); ++i) {
                logits[(size_t) i] = -INFINITY;
                logprobs[(size_t) i] = -INFINITY;
            }
        }
    }
    computeProbs(logits, n, logprobs, probs);

    whisper_token_data result{};
    result.id = 0;
    result.tid = 0;
    result.t0 = result.t1 = result.t_dtw = -1;
    result.vlen = 0.0f;
    {
        double sum_ts = 0.0;
        double max_ts = 0.0;
        for (int i = m.token_beg; i < n; ++i) {
            if (probs[(size_t) i] == -INFINITY) continue;
            sum_ts += probs[(size_t) i];
            if (max_ts < probs[(size_t) i]) {
                max_ts = probs[(size_t) i];
                result.tid = i;
            }
        }
        result.pt = (float) (max_ts / (sum_ts + 1e-10));
        result.ptsum = (float) sum_ts;
    }
    int best = 0;
    float best_p = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (probs[(size_t) i] > best_p) {
            best_p = probs[(size_t) i];
            best = i;
        }
    }
    result.id = best;
    result.p = best_p;
    result.plog = logprobs[(size_t) best];
    if (result.id >= m.token_beg) {
        result.tid = result.id;
        result.pt = result.p;
    }
    return result;
}

float computeNoSpeechProb(const whisper_context & ctx, const std::vector<float> & logits) {
    const int n = ctx.m.hp.n_vocab;
    std::vector<float> logprobs((size_t) n);
    std::vector<float> probs((size_t) n);
    computeLogprobs(logits, n, logprobs);
    computeProbs(logits, n, logprobs, probs);
    if (ctx.m.token_nosp < 0 || ctx.m.token_nosp >= n) return 0.0f;
    return probs[(size_t) ctx.m.token_nosp];
}

// ----------------------------------------------------------------------------
// language detection
// ----------------------------------------------------------------------------

int langAutoDetectImpl(whisper_context & ctx, int offset_ms, int n_threads, int n_audio_ctx,
                       float * lang_probs, ggml_abort_callback abort_cb, void * abort_data) {
    const int seek = offset_ms / 10;
    if (seek < 0) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: offset %dms is before the start of the audio\n", __func__, offset_ms);
        return -1;
    }
    if (!ctx.has_mel || seek >= ctx.mel.n_len_org) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: offset %dms is past the end of the audio (%dms)\n", __func__, offset_ms, ctx.mel.n_len_org * 10);
        return -2;
    }
    if (!encodeWindow(ctx, seek, n_audio_ctx, n_threads, abort_cb, abort_data)) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to encode\n", __func__);
        return -6;
    }
    std::vector<float> logits;
    if (!decodeStep(ctx, ctx.m.token_sot, 0, n_audio_ctx, logits, abort_cb, abort_data)) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to decode\n", __func__);
        return -7;
    }
    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(kLanguageCount);
    for (const auto & l : kLanguages) {
        const int token = ctx.m.token_sot + 1 + l.id;
        const float logit = (token >= 0 && token < (int) logits.size()) ? logits[(size_t) token] : -INFINITY;
        ranked.emplace_back(logit, l.id);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });
    const float max_logit = ranked.empty() ? 0.0f : ranked[0].first;
    double sum = 0.0;
    for (auto & kv : ranked) {
        kv.first = (float) exp((double) kv.first - max_logit);
        sum += kv.first;
    }
    if (sum <= 0.0) sum = 1.0;
    for (const auto & kv : ranked) {
        if (lang_probs && kv.second >= 0 && kv.second <= kLangMaxId) {
            lang_probs[kv.second] = (float) (kv.first / sum);
        }
    }
    if (ranked.empty()) return -1;
    return ranked[0].second;
}

// ----------------------------------------------------------------------------
// full transcription loop (mirrors whisper_full_with_state)
// ----------------------------------------------------------------------------

int runFull(whisper_context & ctx, whisper_full_params params, const float * samples, int n_samples) {
    HexModel & m = ctx.m;
    const HexHparams & hp = m.hp;
    ctx.segments.clear();

    if (params.vad) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: VAD option is not supported by Hexagon Whisper runtime\n", __func__);
        return -1;
    }
    if (params.strategy != WHISPER_SAMPLING_GREEDY) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: only greedy decoding is supported by Hexagon Whisper runtime\n", __func__);
        return -1;
    }
    if (params.grammar_rules && params.n_grammar_rules > 0) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: grammar rules are not supported by Hexagon Whisper runtime\n", __func__);
        return -1;
    }
    if ((params.prompt_tokens && params.prompt_n_tokens > 0) || params.initial_prompt) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: initial prompts are not supported by Hexagon Whisper runtime\n", __func__);
        return -1;
    }
    if (params.audio_ctx > hp.n_audio_ctx) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: audio_ctx is larger than the maximum allowed (%d > %d)\n", __func__, params.audio_ctx, hp.n_audio_ctx);
        return -5;
    }
    const int n_audio_ctx = params.audio_ctx > 0 ? params.audio_ctx : hp.n_audio_ctx;

    const int n_threads = std::clamp(params.n_threads, 1, 8);
    if (n_samples > 0) {
        if (!samples) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: null audio buffer\n", __func__);
            return -2;
        }
        mel::mel_t computed = mel::compute(samples, n_samples, m.filters, n_threads);
        ctx.mel.n_mel = computed.n_mel;
        ctx.mel.n_len = computed.n_len;
        ctx.mel.n_len_org = computed.n_len_org;
        ctx.mel.data = std::move(computed.data);
        ctx.has_mel = true;
    } else if (!ctx.has_mel) {
        pluginLog(GGML_LOG_LEVEL_ERROR, "%s: no audio supplied and no cached mel spectrogram\n", __func__);
        return -2;
    }

    if (params.language == nullptr || params.language[0] == '\0' ||
        std::strcmp(params.language, "auto") == 0 || params.detect_language) {
        std::vector<float> probs((size_t) (kLangMaxId + 1), 0.0f);
        const int lang_id = langAutoDetectImpl(ctx, 0, n_threads, n_audio_ctx, probs.data(),
                                               params.abort_callback, params.abort_callback_user_data);
        if (lang_id < 0) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to auto-detect language\n", __func__);
            return -3;
        }
        ctx.lang_id = lang_id;
        params.language = langStrFromId(lang_id);
        pluginLog(GGML_LOG_LEVEL_INFO, "%s: auto-detected language: %s (p = %f)\n",
                  __func__, params.language ? params.language : "?", probs[(size_t) lang_id]);
        if (params.detect_language) return 0;
        // Re-encode window 0 in the main loop (same as whisper.cpp).
    } else {
        const int lang_id = langIdFromString(params.language);
        if (lang_id < 0) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: unknown language '%s'\n", __func__, params.language);
            return -1;
        }
        ctx.lang_id = lang_id;
    }

    const int seek_start = params.offset_ms / 10;
    const int seek_end = params.duration_ms == 0 ? ctx.mel.n_len_org : seek_start + params.duration_ms / 10;
    const int delta_min = 10;
    if (seek_end < seek_start + delta_min) {
        pluginLog(GGML_LOG_LEVEL_WARN, "%s: input is too short - %d ms < 100 ms\n", __func__, (seek_end - seek_start) * 10);
        return 0;
    }

    if (params.no_context) {
        ctx.prompt_past1.clear();
    }
    const int max_prompt_ctx = std::min(params.n_max_text_ctx, hp.n_text_ctx / 2);

    std::vector<int32_t> prompt_init;
    prompt_init.push_back(m.token_sot);
    if (m.multilingual) {
        const int lang_id = langIdFromString(params.language);
        if (lang_id < 0) return -1;
        ctx.lang_id = lang_id;
        prompt_init.push_back(m.token_sot + 1 + lang_id);
        prompt_init.push_back(params.translate ? m.token_translate : m.token_transcribe);
    }
    {
        const bool is_distil = hp.n_text_layer == 2 && hp.n_vocab != 51866;
        if (is_distil && !params.no_timestamps) params.no_timestamps = true;
    }
    if (params.no_timestamps) prompt_init.push_back(m.token_not);

    int seek = seek_start;
    std::vector<int32_t> prompt;
    prompt.reserve((size_t) hp.n_text_ctx);

    const float temperature = params.temperature;

    while (true) {
        if (params.progress_callback) {
            const int progress_cur = (100 * (seek - seek_start)) / (seek_end - seek_start);
            params.progress_callback(&ctx, nullptr, progress_cur, params.progress_callback_user_data);
        }
        if (seek + delta_min >= seek_end) break;
        if (params.encoder_begin_callback) {
            if (!params.encoder_begin_callback(&ctx, nullptr, params.encoder_begin_callback_user_data)) {
                pluginLog(GGML_LOG_LEVEL_ERROR, "%s: encoder_begin_callback returned false - aborting\n", __func__);
                break;
            }
        }
        if (!encodeWindow(ctx, seek, n_audio_ctx, n_threads, params.abort_callback, params.abort_callback_user_data)) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to encode (aborted)\n", __func__);
            return -6;
        }
        if (seek > seek_start && seek + 500 >= seek_end) {
            ctx.prompt_past1.clear();
        }

        prompt.clear();
        if (params.n_max_text_ctx > 0 && temperature < 0.5f) {
            if (max_prompt_ctx > 0 && !ctx.prompt_past1.empty()) {
                prompt.push_back(m.token_prev);
                const int n_take1 = std::min<int>(max_prompt_ctx - 1, (int) ctx.prompt_past1.size());
                prompt.insert(prompt.end(), ctx.prompt_past1.end() - n_take1, ctx.prompt_past1.end());
            }
        }
        prompt.insert(prompt.end(), prompt_init.begin(), prompt_init.end());
        if ((int) prompt.size() > PROMPT_MAX_TOKENS) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: prompt length %d exceeds Hexagon runtime limit\n", __func__, (int) prompt.size());
            return -8;
        }

        std::vector<float> logits;
        if (!decodePrompt(ctx, prompt, n_audio_ctx, logits, params.abort_callback, params.abort_callback_user_data)) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to decode prompt (aborted)\n", __func__);
            return -8;
        }
        const float no_speech_prob = computeNoSpeechProb(ctx, logits);

        // Opt-in diagnostic dump of the first decoder-step logits (raw f32)
        // for numeric comparison against the CPU whisper.cpp reference.
        {
            static std::atomic<bool> dumped{false};
            const char * dump_path = std::getenv("HEARTH_WHISPER_HEXAGON_DUMP_LOGITS");
            if (dump_path && dump_path[0] != '\0' && !dumped.exchange(true)) {
                std::ofstream out(dump_path, std::ios::binary);
                if (out) out.write(reinterpret_cast<const char *>(logits.data()),
                                   static_cast<std::streamsize>(logits.size() * sizeof(float)));
                pluginLog(GGML_LOG_LEVEL_INFO, "whisper-hexagon: dumped logits0 (%zu) to %s\n",
                          logits.size(), dump_path);
            }
        }

        std::vector<whisper_token_data> tokens_cur;
        tokens_cur.reserve((size_t) hp.n_text_ctx / 2);
        int result_len = 0;
        int seek_delta = 100 * WHISPER_CHUNK_SIZE;
        bool has_ts = false;
        bool failed = false;
        bool completed = false;
        const int n_max = hp.n_text_ctx / 2 - 4;
        const int prompt_len = (int) prompt.size();

        for (int i = 0; i < n_max; ++i) {
            whisper_token_data token = sampleNextToken(ctx, logits, tokens_cur, params,
                                                       seek_delta, has_ts, temperature);
            tokens_cur.push_back(token);

            if (token.id > m.token_beg) {
                const int seek_delta_new = 2 * (token.id - m.token_beg);
                if (has_ts && seek_delta > seek_delta_new && result_len < i) {
                    pluginLog(GGML_LOG_LEVEL_DEBUG, "%s: decoder failed due to seek_delta (%d > %d)\n",
                              __func__, seek_delta, seek_delta_new);
                    failed = true;
                } else {
                    seek_delta = seek_delta_new;
                    result_len = i + 1;
                    has_ts = true;
                }
            }
            if (!failed) {
                const bool eot = token.id == m.token_eot;
                const bool max_reached = params.max_tokens > 0 && i >= params.max_tokens;
                const bool audio_reached = has_ts && seek + seek_delta + delta_min >= seek_end;
                if (eot || max_reached || audio_reached) {
                    if (result_len == 0 && !params.no_timestamps) {
                        if (seek + seek_delta + delta_min >= seek_end) {
                            result_len = i + 1;
                        } else {
                            failed = true;
                        }
                    }
                    if (!failed) {
                        if (params.single_segment || params.no_timestamps) {
                            result_len = i + 1;
                            seek_delta = 100 * WHISPER_CHUNK_SIZE;
                        }
                        completed = true;
                    }
                }
            }
            if (failed || completed) break;
            if (i == n_max - 1 && (result_len == 0 || seek_delta < 100 * WHISPER_CHUNK_SIZE / 2)) {
                failed = true;
                break;
            }

            const int pos = prompt_len + i;
            if (pos >= m.n_ctx_self) {
                pluginLog(GGML_LOG_LEVEL_ERROR, "%s: decoder position exceeds KV capacity\n", __func__);
                return -9;
            }
            if (!decodeStep(ctx, token.id, pos, n_audio_ctx, logits,
                            params.abort_callback, params.abort_callback_user_data)) {
                pluginLog(GGML_LOG_LEVEL_ERROR, "%s: failed to decode token (aborted)\n", __func__);
                return -9;
            }
        }

        if (failed) {
            pluginLog(GGML_LOG_LEVEL_ERROR, "%s: greedy decoder failed (seek_delta/repetition)\n", __func__);
            return -9;
        }
        if ((int) tokens_cur.size() < result_len) result_len = (int) tokens_cur.size();
        tokens_cur.resize((size_t) result_len);

        // Opt-in diagnostic trace used to compare greedy token IDs against
        // the CPU reference without changing the production output.
        if (const char * trace = std::getenv("HEARTH_WHISPER_HEXAGON_TRACE_TOKENS");
            trace && trace[0] != '\0' && trace[0] != '0') {
            std::string ids;
            for (const auto & tk : tokens_cur) {
                if (tk.id >= 0 && tk.id < m.token_eot) {
                    if (!ids.empty()) ids += ' ';
                    ids += std::to_string((int) tk.id);
                }
            }
            pluginLog(GGML_LOG_LEVEL_INFO, "whisper-hexagon: TOKEN_IDS: %s\n", ids.c_str());
        }

        double sum_logprobs = 0.0;
        for (const auto & t : tokens_cur) sum_logprobs += t.plog;
        const double avg_logprobs = result_len > 0 ? (sum_logprobs / result_len) : -INFINITY;
        const bool is_no_speech = (no_speech_prob > params.no_speech_thold &&
                                   avg_logprobs < params.logprob_thold);

        ctx.prompt_past1.clear();
        if (!params.carry_initial_prompt && !prompt.empty() && prompt.front() == m.token_prev) {
            const int end = (int) prompt.size() - (int) prompt_init.size();
            if (end > 1) {
                ctx.prompt_past1.insert(ctx.prompt_past1.end(), prompt.begin() + 1, prompt.begin() + end);
            }
        }
        if (!is_no_speech) {
            for (int i = 0; i < result_len; ++i) ctx.prompt_past1.push_back(tokens_cur[(size_t) i].id);
        }

        if (!tokens_cur.empty() && !is_no_speech) {
            int i0 = 0;
            int64_t t0 = params.no_timestamps
                ? seek
                : seek + 2 * ((int64_t) tokens_cur.front().tid - m.token_beg);
            if (t0 < seek) t0 = seek;
            std::string text;
            bool speaker_turn_next = false;
            for (int i = 0; i < (int) tokens_cur.size(); ++i) {
                const auto & tk = tokens_cur[(size_t) i];
                if (params.print_special || tk.id < m.token_eot) {
                    if (tk.id >= 0 && tk.id < (int) m.tokens.size()) text += m.tokens[(size_t) tk.id];
                }
                if (params.tdrz_enable && tk.id == m.token_solm) speaker_turn_next = true;
                if (tk.id > m.token_beg && !params.single_segment) {
                    const int64_t t1 = seek + 2 * ((int64_t) tk.tid - m.token_beg);
                    if (!text.empty()) {
                        HexSegment seg;
                        seg.t0 = t0;
                        seg.t1 = t1;
                        seg.text = text;
                        seg.no_speech_prob = no_speech_prob;
                        seg.speaker_turn_next = speaker_turn_next;
                        for (int j = i0; j <= i; ++j) seg.tokens.push_back(tokens_cur[(size_t) j]);
                        ctx.segments.push_back(std::move(seg));
                        if (params.new_segment_callback) {
                            params.new_segment_callback(&ctx, nullptr, 1, params.new_segment_callback_user_data);
                        }
                    }
                    text.clear();
                    while (i < (int) tokens_cur.size() && tokens_cur[(size_t) i].id > m.token_beg) ++i;
                    --i;
                    t0 = t1;
                    i0 = i + 1;
                    speaker_turn_next = false;
                }
            }
            if (!text.empty()) {
                const int64_t t1 = seek + seek_delta;
                HexSegment seg;
                seg.t0 = t0;
                seg.t1 = t1;
                seg.text = text;
                seg.no_speech_prob = no_speech_prob;
                seg.speaker_turn_next = speaker_turn_next;
                for (int j = i0; j < (int) tokens_cur.size(); ++j) seg.tokens.push_back(tokens_cur[(size_t) j]);
                ctx.segments.push_back(std::move(seg));
                if (params.new_segment_callback) {
                    params.new_segment_callback(&ctx, nullptr, 1, params.new_segment_callback_user_data);
                }
            }
        }

        const bool single_timestamp_ending = tokens_cur.size() > 1 &&
            tokens_cur[tokens_cur.size() - 2].id < m.token_beg &&
            tokens_cur[tokens_cur.size() - 1].id > m.token_beg;
        if (single_timestamp_ending) {
            seek_delta = std::min(seek_end - seek, WHISPER_CHUNK_SIZE * 100);
        }
        seek += seek_delta;
    }
    return 0;
}

// ----------------------------------------------------------------------------
// lifecycle
// ----------------------------------------------------------------------------

void destroyContext(whisper_context * ctx) {
    if (!ctx) return;
    for (HexSched * sh : { &ctx->sched_conv, &ctx->sched_enc, &ctx->sched_cross, &ctx->sched_prompt, &ctx->sched_step }) {
        if (sh->sched) {
            ggml_backend_sched_free(sh->sched);
            sh->sched = nullptr;
        }
    }
    if (ctx->m.pbuf) { ggml_backend_buffer_free(ctx->m.pbuf); ctx->m.pbuf = nullptr; }
    if (ctx->m.pctx) { ggml_free(ctx->m.pctx); ctx->m.pctx = nullptr; }
    if (ctx->m.w_buf) { ggml_backend_buffer_free(ctx->m.w_buf); ctx->m.w_buf = nullptr; }
    if (ctx->m.w_ctx) { ggml_free(ctx->m.w_ctx); ctx->m.w_ctx = nullptr; }
    if (ctx->m.te_cpu_buf) { ggml_backend_buffer_free(ctx->m.te_cpu_buf); ctx->m.te_cpu_buf = nullptr; }
    if (ctx->m.te_cpu_ctx) { ggml_free(ctx->m.te_cpu_ctx); ctx->m.te_cpu_ctx = nullptr; }
    if (ctx->htp_backend) { ggml_backend_free(ctx->htp_backend); ctx->htp_backend = nullptr; }
    if (ctx->cpu_backend) { ggml_backend_free(ctx->cpu_backend); ctx->cpu_backend = nullptr; }
    // Keep the process-wide HTP0 session alive so the next Whisper/Cohere
    // engine reuses it. Releasing it here makes the next fastrpc open fail in
    // this app process with `apps_dev_init ... File exists` /
    // `ggml-hex: failed to open session` on Redmi K60 because the vendor
    // fastrpc kernel still sees the previous session for the app tgid.
    // Do not re-enable ggml_backend_hexagon_release_session("HTP0") here
    // (item 111).
    delete ctx;
}

} // namespace

// ----------------------------------------------------------------------------
// C API
// ----------------------------------------------------------------------------

extern "C" whisper_context_params whisper_context_default_params() {
    whisper_context_params result{};
    result.use_gpu = true;
    result.flash_attn = true;
    result.gpu_device = 0;
    result.dtw_token_timestamps = false;
    result.dtw_aheads_preset = WHISPER_AHEADS_NONE;
    result.dtw_n_top = -1;
    result.dtw_aheads.n_heads = 0;
    result.dtw_aheads.heads = nullptr;
    result.dtw_mem_size = 1024 * 1024 * 128;
    return result;
}

extern "C" whisper_full_params whisper_full_default_params(whisper_sampling_strategy strategy) {
    whisper_full_params result{};
    result.strategy = strategy;
    result.n_threads = std::min(4, (int32_t) std::thread::hardware_concurrency());
    if (result.n_threads < 1) result.n_threads = 1;
    result.n_max_text_ctx = 16384;
    result.offset_ms = 0;
    result.duration_ms = 0;
    result.translate = false;
    result.no_context = true;
    result.no_timestamps = false;
    result.single_segment = false;
    result.print_special = false;
    result.print_progress = true;
    result.print_realtime = false;
    result.print_timestamps = true;
    result.token_timestamps = false;
    result.thold_pt = 0.01f;
    result.thold_ptsum = 0.01f;
    result.max_len = 0;
    result.split_on_word = false;
    result.max_tokens = 0;
    result.debug_mode = false;
    result.audio_ctx = 0;
    result.tdrz_enable = false;
    result.suppress_regex = nullptr;
    result.initial_prompt = nullptr;
    result.carry_initial_prompt = false;
    result.prompt_tokens = nullptr;
    result.prompt_n_tokens = 0;
    result.language = "en";
    result.detect_language = false;
    result.suppress_blank = true;
    result.suppress_nst = false;
    result.temperature = 0.0f;
    result.max_initial_ts = 1.0f;
    result.length_penalty = -1.0f;
    result.temperature_inc = 0.2f;
    result.entropy_thold = 2.4f;
    result.logprob_thold = -1.0f;
    result.no_speech_thold = 0.6f;
    result.greedy.best_of = -1;
    result.beam_search.beam_size = -1;
    result.beam_search.patience = -1.0f;
    result.new_segment_callback = nullptr;
    result.new_segment_callback_user_data = nullptr;
    result.progress_callback = nullptr;
    result.progress_callback_user_data = nullptr;
    result.encoder_begin_callback = nullptr;
    result.encoder_begin_callback_user_data = nullptr;
    result.abort_callback = nullptr;
    result.abort_callback_user_data = nullptr;
    result.logits_filter_callback = nullptr;
    result.logits_filter_callback_user_data = nullptr;
    result.grammar_rules = nullptr;
    result.n_grammar_rules = 0;
    result.i_start_rule = 0;
    result.grammar_penalty = 100.0f;
    result.vad = false;
    result.vad_model_path = nullptr;
    result.vad_params.threshold = 0.5f;
    result.vad_params.min_speech_duration_ms = 250;
    result.vad_params.min_silence_duration_ms = 100;
    result.vad_params.max_speech_duration_s = std::numeric_limits<float>::max();
    result.vad_params.speech_pad_ms = 30;
    result.vad_params.samples_overlap = 0.1f;
    switch (strategy) {
        case WHISPER_SAMPLING_GREEDY:
            result.greedy.best_of = 5;
            break;
        case WHISPER_SAMPLING_BEAM_SEARCH:
            result.beam_search.beam_size = 5;
            result.beam_search.patience = -1.0f;
            break;
    }
    return result;
}

extern "C" whisper_context * whisper_init_with_params(whisper_model_loader * loader, whisper_context_params params) {
    (void) params;
    if (!loader) fail("Whisper Hexagon runtime: null model loader");
    whisper_context * ctx = new whisper_context();
    try {
        mel::init();
        setenv("GGML_HEXAGON_FA_M1_HVX", "1", 0);
        ctx->cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!ctx->cpu_backend) fail("failed to initialize CPU backend");
        ggml_backend_cpu_set_n_threads(ctx->cpu_backend, 4);
        ggml_backend_dev_t cpu_dev = ggml_backend_get_device(ctx->cpu_backend);
        if (!cpu_dev) fail("failed to query CPU backend device");
        ctx->cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
        ggml_backend_dev_t htp_dev = ggml_backend_dev_by_name("HTP0");
        if (!htp_dev) fail("Hexagon NPU device HTP0 is not available");
        ctx->htp_backend = ggml_backend_init_by_name("HTP0", nullptr);
        if (!ctx->htp_backend) fail("failed to initialize Hexagon NPU backend HTP0");
        ctx->htp_buft = ggml_backend_dev_buffer_type(htp_dev);
        if (!ctx->htp_buft) fail("Hexagon NPU backend returned no buffer type");
        ctx->backends = { ctx->htp_backend, ctx->cpu_backend };
        ctx->bufts = { ctx->htp_buft, ctx->cpu_buft };

        loadLegacyModel(*ctx, loader);
        initSched(ctx->sched_conv, *ctx, HG_CONV, 1);
        initSched(ctx->sched_enc, *ctx, HG_ENCODER, 1);
        initSched(ctx->sched_cross, *ctx, HG_CROSS, 1);
        initSched(ctx->sched_prompt, *ctx, HG_DECODER, PROMPT_CHUNK_TOKENS);
        initSched(ctx->sched_step, *ctx, HG_DECODER, 1);

        if (loader->close) loader->close(loader->context);
        pluginLog(GGML_LOG_LEVEL_INFO,
                  "whisper-hexagon: loaded legacy model: vocab=%d audio=%dL/%dH/%d text=%dL/%dH n_ctx_self=%d weights=%.1f MB\n",
                  ctx->m.hp.n_vocab, ctx->m.hp.n_audio_layer, ctx->m.hp.n_audio_head, ctx->m.hp.n_audio_state,
                  ctx->m.hp.n_text_layer, ctx->m.hp.n_text_head, ctx->m.n_ctx_self,
                  ctx->m.loaded_weight_bytes / 1e6);
        return ctx;
    } catch (...) {
        if (loader->close) loader->close(loader->context);
        destroyContext(ctx);
        throw;
    }
}

extern "C" void whisper_free(whisper_context * ctx) {
    try { destroyContext(ctx); } catch (...) {}
}

extern "C" void whisper_log_set(ggml_log_callback log_callback, void * user_data) {
    setLogCallback(log_callback, user_data);
}

extern "C" int whisper_full(whisper_context * ctx, whisper_full_params params, const float * samples, int n_samples) {
    if (!ctx) return -1;
    try {
        return runFull(*ctx, params, samples, n_samples);
    } catch (const std::exception & e) {
        ctx->last_error = e.what();
        pluginLog(GGML_LOG_LEVEL_ERROR, "whisper-hexagon: whisper_full failed: %s\n", e.what());
        return -1;
    } catch (...) {
        ctx->last_error = "unknown error";
        pluginLog(GGML_LOG_LEVEL_ERROR, "whisper-hexagon: whisper_full failed: unknown error\n");
        return -1;
    }
}

extern "C" int whisper_full_n_segments(struct whisper_context * ctx) {
    return ctx ? (int) ctx->segments.size() : 0;
}

extern "C" int whisper_full_lang_id(struct whisper_context * ctx) {
    return ctx ? ctx->lang_id : -1;
}

extern "C" const char * whisper_full_get_segment_text(struct whisper_context * ctx, int i_segment) {
    if (!ctx || i_segment < 0 || i_segment >= (int) ctx->segments.size()) return "";
    return ctx->segments[(size_t) i_segment].text.c_str();
}

extern "C" int64_t whisper_full_get_segment_t0(struct whisper_context * ctx, int i_segment) {
    if (!ctx || i_segment < 0 || i_segment >= (int) ctx->segments.size()) return 0;
    return ctx->segments[(size_t) i_segment].t0;
}

extern "C" int64_t whisper_full_get_segment_t1(struct whisper_context * ctx, int i_segment) {
    if (!ctx || i_segment < 0 || i_segment >= (int) ctx->segments.size()) return 0;
    return ctx->segments[(size_t) i_segment].t1;
}

extern "C" int whisper_full_n_tokens(struct whisper_context * ctx, int i_segment) {
    if (!ctx || i_segment < 0 || i_segment >= (int) ctx->segments.size()) return 0;
    return (int) ctx->segments[(size_t) i_segment].tokens.size();
}

extern "C" whisper_token_data whisper_full_get_token_data(struct whisper_context * ctx, int i_segment, int i_token) {
    whisper_token_data result{};
    result.t0 = result.t1 = result.t_dtw = -1;
    if (!ctx || i_segment < 0 || i_segment >= (int) ctx->segments.size()) return result;
    const auto & seg = ctx->segments[(size_t) i_segment];
    if (i_token < 0 || i_token >= (int) seg.tokens.size()) return result;
    return seg.tokens[(size_t) i_token];
}

extern "C" int whisper_lang_id(const char * language) {
    return langIdFromString(language);
}

extern "C" int whisper_lang_max_id() {
    return kLangMaxId;
}

extern "C" const char * whisper_lang_str(int id) {
    return langStrFromId(id);
}

extern "C" int whisper_model_type(struct whisper_context * ctx) {
    return ctx ? ctx->m.model_type : 0;
}

extern "C" int whisper_pcm_to_mel(struct whisper_context * ctx, const float * samples, int n_samples, int n_threads) {
    if (!ctx) return -1;
    try {
        mel::mel_t computed = mel::compute(samples, n_samples, ctx->m.filters, n_threads);
        ctx->mel.n_mel = computed.n_mel;
        ctx->mel.n_len = computed.n_len;
        ctx->mel.n_len_org = computed.n_len_org;
        ctx->mel.data = std::move(computed.data);
        ctx->has_mel = true;
        return 0;
    } catch (const std::exception & e) {
        ctx->last_error = e.what();
        pluginLog(GGML_LOG_LEVEL_ERROR, "whisper-hexagon: whisper_pcm_to_mel failed: %s\n", e.what());
        return -1;
    }
}

extern "C" int whisper_lang_auto_detect(struct whisper_context * ctx, int offset_ms, int n_threads, float * lang_probs) {
    if (!ctx) return -1;
    try {
        return langAutoDetectImpl(*ctx, offset_ms, n_threads, ctx->m.hp.n_audio_ctx, lang_probs, nullptr, nullptr);
    } catch (const std::exception & e) {
        ctx->last_error = e.what();
        pluginLog(GGML_LOG_LEVEL_ERROR, "whisper-hexagon: whisper_lang_auto_detect failed: %s\n", e.what());
        return -1;
    }
}

// ----------------------------------------------------------------------------
// exported v1 API table
// ----------------------------------------------------------------------------

namespace {
const char * describeDeviceInternal() {
    static std::mutex mutex;
    static std::string description;
    std::lock_guard<std::mutex> lock(mutex);
    if (!description.empty()) return description.c_str();
    setenv("GGML_HEXAGON_FA_M1_HVX", "1", 0);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    if (!dev) {
        throw std::runtime_error("Hexagon NPU runtime found no HTP0 device. Choose Vulkan or CPU to retry.");
    }
    ggml_backend_t backend = ggml_backend_init_by_name("HTP0", nullptr);
    if (!backend) {
        throw std::runtime_error("Hexagon NPU backend could not initialize HTP0. Choose Vulkan or CPU to retry.");
    }
    const char * dev_name = ggml_backend_dev_name(dev);
    const char * dev_desc = ggml_backend_dev_description(dev);
    if (!dev_name) dev_name = "HTP0";
    if (!dev_desc) dev_desc = "Hexagon";
    description = std::string("Hexagon NPU: ") + dev_name + " (" + dev_desc + ") + CPU";
    ggml_backend_free(backend);
    return description.c_str();
}
}

extern "C" __attribute__((visibility("default")))
const HearthWhisperApi * hearth_whisper_hexagon_api_v1() {
    static const HearthWhisperApi api = {
        1, sizeof(HearthWhisperApi), HEARTH_WHISPER_REVISION,
#define HEARTH_WHISPER_ADDRESS(name) &name,
        HEARTH_WHISPER_FUNCTIONS(HEARTH_WHISPER_ADDRESS)
#undef HEARTH_WHISPER_ADDRESS
        &describeDeviceInternal
    };
    return &api;
}
