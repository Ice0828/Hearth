// whisper_poc.cpp — minimal Whisper runner for the Hearth r5 NPU POC (item 96).
//
// Reads a GGUF converted from a whisper.cpp legacy ggml model (see
// convert_whisper_bin_to_gguf.py), computes the log-mel spectrogram on the CPU,
// and runs the Whisper conv / encoder / cross-KV / decoder graphs through
// ggml_backend_sched on the Hexagon v69 HTP backend (llama.cpp PR #34082),
// with CPU fallback for unsupported ops.
//
// The graph math mirrors whisper.cpp (MIT, ggml-org/whisper.cpp):
//   * conv1 (k=3,s=1,p=1) + bias + GELU, conv2 (k=3,s=2,p=1) + bias + GELU
//   * encoder: 24/32 pre-LN blocks, flash_attn_ext scale 1/sqrt(64)
//   * cross:   precompute K/V for the 4 decoder layers (large-v3-turbo)
//   * decoder: 24/4 blocks, self-attn + cross-attn + MLP, greedy argmax
//   * scaling: whisper prescales q/k by head_dim^-0.25 and uses FA scale
//     head_dim^-0.25; here we use unscaled q/k and FA scale head_dim^-0.5
//     (=0.125, exact in fp16), removing all SCALE nodes from the graph.
//   * KV caches are preallocated in the same backend buffer as the weights and
//     written in-graph via CPY into views (no host round trip).
//
// Only the old ggml (not GGUF) Whisper models are targeted because the Hearth
// fixtures are whisper.cpp ggml-format .bin files; Q5_0 / F16 / F32 only.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define WHISPER_SAMPLE_RATE 16000
#define WHISPER_N_FFT       400
#define WHISPER_HOP_LENGTH  160
#define WHISPER_CHUNK_SIZE  30
#define SIN_COS_N_COUNT     WHISPER_N_FFT
#define GRAPH_SIZE          4096
#define MAX_MEL_THREADS     8

static int64_t now_us() { return ggml_time_us(); }
static double  us_to_ms(int64_t us) { return (double) us / 1000.0; }

[[noreturn]] static void die(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    exit(1);
}

// ----------------------------------------------------------------------------
// log-mel spectrogram (exact port of whisper.cpp's implementation)
// ----------------------------------------------------------------------------

namespace mel {

static float sin_vals[SIN_COS_N_COUNT];
static float cos_vals[SIN_COS_N_COUNT];
static float hann_window[WHISPER_N_FFT];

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
    fill_sin_cos_table();
    fill_hann_window(WHISPER_N_FFT, true, hann_window);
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
    for (int i = 0; i < half_N; ++i) {
        even[i] = in[2 * i];
    }
    float * even_fft = out + 2 * N;
    fft(even, half_N, even_fft);

    float * odd = even;
    for (int i = 0; i < half_N; ++i) {
        odd[i] = in[2 * i + 1];
    }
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

// Computes the same 30 s padded mel as whisper.cpp log_mel_spectrogram().
static mel_t compute(const std::vector<float> & samples, const filters_t & filters, int n_threads) {
    const int n_samples = (int) samples.size();
    const int frame_size = WHISPER_N_FFT;
    const int frame_step = WHISPER_HOP_LENGTH;
    const int64_t stage_1_pad = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SIZE; // 30 s
    const int64_t stage_2_pad = frame_size / 2;                            // 200

    std::vector<float> samples_padded(n_samples + stage_1_pad + stage_2_pad * 2, 0.0f);
    std::copy(samples.begin(), samples.end(), samples_padded.begin() + stage_2_pad);
    std::reverse_copy(samples.begin() + 1, samples.begin() + 1 + stage_2_pad, samples_padded.begin());

    mel_t out;
    out.n_mel = filters.n_mel;
    out.n_len = (int) ((samples_padded.size() - frame_size) / frame_step);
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
// WAV reader (16-bit PCM, 16 kHz mono)
// ----------------------------------------------------------------------------

static std::vector<float> read_wav(const char * path, int * sample_rate_out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open wav %s", path);
    auto rd32 = [&](void) -> uint32_t { uint32_t v; f.read((char *) &v, 4); return v; };
    auto rd16 = [&](void) -> uint16_t { uint16_t v; f.read((char *) &v, 2); return v; };

    char riff[4]; f.read(riff, 4);
    if (memcmp(riff, "RIFF", 4) != 0) die("not a RIFF wav: %s", path);
    (void) rd32();
    char wave[4]; f.read(wave, 4);
    if (memcmp(wave, "WAVE", 4) != 0) die("not a WAVE wav: %s", path);

    int channels = 0, rate = 0, bits = 0, format = 0;
    std::vector<float> samples;
    while (f && !f.eof()) {
        char id[4];
        f.read(id, 4);
        if (!f) break;
        uint32_t size = rd32();
        if (memcmp(id, "fmt ", 4) == 0) {
            format = (int) rd16();
            channels = (int) rd16();
            rate = (int) rd32();
            (void) rd32(); // byte rate
            (void) rd16(); // block align
            bits = (int) rd16();
            for (uint32_t i = 20; i < size; i++) (void) rd16();
        } else if (memcmp(id, "data", 4) == 0) {
            if (format != 1 || bits != 16) die("only 16-bit PCM wav supported (fmt=%d bits=%d)", format, bits);
            if (channels != 1) die("only mono wav supported (channels=%d)", channels);
            if (rate != WHISPER_SAMPLE_RATE) die("expected 16 kHz wav, got %d", rate);
            size_t n = size / 2;
            samples.resize(n);
            std::vector<int16_t> raw(n);
            f.read((char *) raw.data(), (std::streamsize) (n * 2));
            for (size_t i = 0; i < n; i++) samples[i] = (float) raw[i] / 32768.0f;
            *sample_rate_out = rate;
            return samples;
        } else {
            f.seekg(size, std::ios::cur);
        }
    }
    die("no data chunk in %s", path);
}

// ----------------------------------------------------------------------------
// GGUF model
// ----------------------------------------------------------------------------

struct hparams_t {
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
    int32_t n_fft = 0;
    int32_t vocab_from_file = 0;
    float eps = 1e-5f;
};

struct enc_layer_t {
    ggml_tensor * attn_ln_0_w, * attn_ln_0_b;
    ggml_tensor * attn_q_w, * attn_q_b;
    ggml_tensor * attn_k_w;
    ggml_tensor * attn_v_w, * attn_v_b;
    ggml_tensor * attn_ln_1_w, * attn_ln_1_b;
    ggml_tensor * mlp_ln_w, * mlp_ln_b;
    ggml_tensor * mlp_0_w, * mlp_0_b;
    ggml_tensor * mlp_1_w, * mlp_1_b;
};

struct dec_layer_t {
    ggml_tensor * attn_ln_0_w, * attn_ln_0_b;
    ggml_tensor * attn_q_w, * attn_q_b;
    ggml_tensor * attn_k_w;
    ggml_tensor * attn_v_w, * attn_v_b;
    ggml_tensor * attn_ln_1_w, * attn_ln_1_b;
    ggml_tensor * cross_attn_ln_0_w, * cross_attn_ln_0_b;
    ggml_tensor * cross_attn_q_w, * cross_attn_q_b;
    ggml_tensor * cross_attn_k_w;
    ggml_tensor * cross_attn_v_w, * cross_attn_v_b;
    ggml_tensor * cross_attn_ln_1_w, * cross_attn_ln_1_b;
    ggml_tensor * mlp_ln_w, * mlp_ln_b;
    ggml_tensor * mlp_0_w, * mlp_0_b;
    ggml_tensor * mlp_1_w, * mlp_1_b;
};

struct model_t {
    hparams_t hp;
    mel::filters_t filters;
    std::vector<std::string> tokens; // tokens loaded from model file (vocab_from_file)

    ggml_tensor * e_pe = nullptr;
    ggml_tensor * e_conv_1_w = nullptr, * e_conv_1_b = nullptr;
    ggml_tensor * e_conv_2_w = nullptr, * e_conv_2_b = nullptr;
    ggml_tensor * e_ln_w = nullptr, * e_ln_b = nullptr;

    ggml_tensor * d_pe = nullptr;
    ggml_tensor * d_te = nullptr;      // weight buffer (HTP in NPU mode)
    ggml_tensor * d_te_cpu = nullptr;  // CPU-resident copy for GET_ROWS (== d_te on CPU)
    ggml_tensor * d_ln_w = nullptr, * d_ln_b = nullptr;

    std::vector<enc_layer_t> enc;
    std::vector<dec_layer_t> dec;

    // persistent tensors (same buffer as weights)
    ggml_tensor * mel = nullptr;       // [2*n_audio_ctx, n_mels] F32
    ggml_tensor * embd_conv = nullptr; // [n_audio_ctx, n_audio_state] F32
    ggml_tensor * embd_enc = nullptr;  // [n_text_state, n_audio_ctx] F32
    ggml_tensor * kv_self_k = nullptr, * kv_self_v = nullptr;
    ggml_tensor * kv_cross_k = nullptr, * kv_cross_v = nullptr;
    ggml_tensor * kv_pad_k = nullptr, * kv_pad_v = nullptr;

    int n_ctx_self = 0; // padded text ctx (KV capacity)
    int n_ctx_audio = 0;

    // vocab special ids (whisper.cpp whisper_vocab)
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

    std::map<std::string, int> token_to_id;

    // owns
    ggml_context * w_ctx = nullptr;
    ggml_backend_buffer_t w_buf = nullptr;
    gguf_context * gguf = nullptr;
    ggml_context * pctx = nullptr;
    ggml_backend_buffer_t pbuf = nullptr;
    ggml_context * te_cpu_ctx = nullptr;
    ggml_backend_buffer_t te_cpu_buf = nullptr;
    std::vector<uint8_t> te_cpu_mem;
    std::vector<uint8_t> p_mem;
    void * mmap_ptr = nullptr;
    size_t mmap_size = 0;
};

static uint32_t gguf_u32(gguf_context * g, const char * key) {
    int64_t id = gguf_find_key(g, key);
    if (id < 0) die("missing GGUF key %s", key);
    return gguf_get_val_u32(g, id);
}

static void init_special_tokens(model_t & m) {
    m.multilingual = m.hp.n_vocab >= 51865;
    m.num_languages = m.hp.n_vocab - 51765 - (m.multilingual ? 1 : 0);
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
}

static ggml_tensor * must_get(ggml_context * ctx, const std::string & name) {
    ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
    if (!t) die("missing tensor %s", name.c_str());
    return t;
}

static void check_shape(const std::string & name, ggml_tensor * t, std::initializer_list<int64_t> ne) {
    int i = 0;
    for (int64_t d : ne) {
        if (t->ne[i] != d) {
            die("tensor %s ne[%d] = %lld, expected %lld", name.c_str(), i, (long long) t->ne[i], (long long) d);
        }
        i++;
    }
}

static void load_model(model_t & m, const char * path, ggml_backend_buffer_type_t weight_buft,
                       ggml_backend_buffer_type_t cpu_buft, bool npu_mode) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die("cannot open model %s", path);
    struct stat st;
    if (fstat(fd, &st) != 0) die("fstat failed");
    m.mmap_size = (size_t) st.st_size;
    m.mmap_ptr = mmap(nullptr, m.mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m.mmap_ptr == MAP_FAILED) die("mmap failed");
    close(fd);

    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &m.w_ctx };
    m.gguf = gguf_init_from_file(path, gp);
    if (!m.gguf || !m.w_ctx) die("gguf_init_from_file failed for %s", path);

    m.hp.n_vocab           = (int32_t) gguf_u32(m.gguf, "whisper.n_vocab");
    m.hp.n_audio_ctx       = (int32_t) gguf_u32(m.gguf, "whisper.n_audio_ctx");
    m.hp.n_audio_state     = (int32_t) gguf_u32(m.gguf, "whisper.n_audio_state");
    m.hp.n_audio_head      = (int32_t) gguf_u32(m.gguf, "whisper.n_audio_head");
    m.hp.n_audio_layer     = (int32_t) gguf_u32(m.gguf, "whisper.n_audio_layer");
    m.hp.n_text_ctx        = (int32_t) gguf_u32(m.gguf, "whisper.n_text_ctx");
    m.hp.n_text_state      = (int32_t) gguf_u32(m.gguf, "whisper.n_text_state");
    m.hp.n_text_head       = (int32_t) gguf_u32(m.gguf, "whisper.n_text_head");
    m.hp.n_text_layer      = (int32_t) gguf_u32(m.gguf, "whisper.n_text_layer");
    m.hp.n_mels            = (int32_t) gguf_u32(m.gguf, "whisper.n_mels");
    m.hp.n_fft             = (int32_t) gguf_u32(m.gguf, "whisper.n_fft");
    m.hp.vocab_from_file   = (int32_t) gguf_u32(m.gguf, "whisper.vocab_from_file");

    init_special_tokens(m);

    // mel filters
    {
        int64_t id = gguf_find_key(m.gguf, "whisper.mel_filters");
        if (id < 0) die("missing mel_filters");
        if (gguf_get_arr_type(m.gguf, id) != GGUF_TYPE_FLOAT32) die("mel_filters not f32");
        size_t n = gguf_get_arr_n(m.gguf, id);
        if (n != (size_t) m.hp.n_mels * m.hp.n_fft) die("mel_filters size %zu", n);
        const float * data = (const float *) gguf_get_arr_data(m.gguf, id);
        m.filters.n_mel = m.hp.n_mels;
        m.filters.n_fft = m.hp.n_fft;
        m.filters.data.assign(data, data + n);
    }

    // tokens
    {
        int64_t id_c = gguf_find_key(m.gguf, "whisper.token_count");
        int64_t id_d = gguf_find_key(m.gguf, "whisper.token_data");
        if (id_c < 0 || id_d < 0) die("missing token metadata");
        uint32_t count = gguf_get_val_u32(m.gguf, id_c);
        const uint8_t * data = (const uint8_t *) gguf_get_arr_data(m.gguf, id_d);
        size_t n = gguf_get_arr_n(m.gguf, id_d);
        size_t off = 0;
        m.tokens.reserve(count);
        for (uint32_t i = 0; i < count; i++) {
            if (off + 4 > n) die("token blob truncated");
            uint32_t len;
            memcpy(&len, data + off, 4);
            off += 4;
            if (off + len > n) die("token blob truncated");
            m.tokens.emplace_back((const char *) data + off, len);
            m.token_to_id[m.tokens.back()] = (int) i;
            off += len;
        }
        if (off != n) die("token blob has trailing bytes");
    }

    // allocate all weight tensors in the device buffer
    m.w_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.w_ctx, weight_buft);
    if (!m.w_buf) die("failed to allocate weight buffer (out of HTP vmem?)");
    ggml_backend_buffer_set_usage(m.w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t data_off = gguf_get_data_offset(m.gguf);
    const int64_t n_tensors = gguf_get_n_tensors(m.gguf);
    size_t loaded = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(m.w_ctx); t != nullptr; t = ggml_get_next_tensor(m.w_ctx, t)) {
        int64_t id = gguf_find_tensor(m.gguf, t->name);
        if (id < 0) die("tensor %s not in gguf index", t->name);
        size_t off = data_off + gguf_get_tensor_offset(m.gguf, id);
        size_t size = ggml_nbytes(t);
        if (off + size > m.mmap_size) die("tensor %s out of bounds", t->name);
        ggml_backend_tensor_set(t, (const uint8_t *) m.mmap_ptr + off, 0, size);
        loaded += size;
    }
    (void) n_tensors;

    // resolve tensors
    const auto & hp = m.hp;
    m.e_pe       = must_get(m.w_ctx, "encoder.positional_embedding");
    m.e_conv_1_w = must_get(m.w_ctx, "encoder.conv1.weight");
    m.e_conv_1_b = must_get(m.w_ctx, "encoder.conv1.bias");
    m.e_conv_2_w = must_get(m.w_ctx, "encoder.conv2.weight");
    m.e_conv_2_b = must_get(m.w_ctx, "encoder.conv2.bias");
    m.e_ln_w     = must_get(m.w_ctx, "encoder.ln_post.weight");
    m.e_ln_b     = must_get(m.w_ctx, "encoder.ln_post.bias");
    check_shape("e_pe", m.e_pe, {hp.n_audio_state, hp.n_audio_ctx});
    check_shape("e_conv_1_w", m.e_conv_1_w, {3, hp.n_mels, hp.n_audio_state});
    check_shape("e_conv_2_w", m.e_conv_2_w, {3, hp.n_audio_state, hp.n_audio_state});

    m.d_pe       = must_get(m.w_ctx, "decoder.positional_embedding");
    m.d_te       = must_get(m.w_ctx, "decoder.token_embedding.weight");
    m.d_ln_w     = must_get(m.w_ctx, "decoder.ln.weight");
    m.d_ln_b     = must_get(m.w_ctx, "decoder.ln.bias");
    check_shape("d_pe", m.d_pe, {hp.n_text_state, hp.n_text_ctx});
    check_shape("d_te", m.d_te, {hp.n_text_state, hp.n_vocab});

    m.enc.resize(hp.n_audio_layer);
    for (int il = 0; il < hp.n_audio_layer; il++) {
        auto & l = m.enc[il];
        const std::string p = "encoder.blocks." + std::to_string(il) + ".";
        l.attn_ln_0_w  = must_get(m.w_ctx, p + "attn_ln.weight");
        l.attn_ln_0_b  = must_get(m.w_ctx, p + "attn_ln.bias");
        l.attn_q_w     = must_get(m.w_ctx, p + "attn.query.weight");
        l.attn_q_b     = must_get(m.w_ctx, p + "attn.query.bias");
        l.attn_k_w     = must_get(m.w_ctx, p + "attn.key.weight");
        l.attn_v_w     = must_get(m.w_ctx, p + "attn.value.weight");
        l.attn_v_b     = must_get(m.w_ctx, p + "attn.value.bias");
        l.attn_ln_1_w  = must_get(m.w_ctx, p + "attn.out.weight");
        l.attn_ln_1_b  = must_get(m.w_ctx, p + "attn.out.bias");
        l.mlp_ln_w     = must_get(m.w_ctx, p + "mlp_ln.weight");
        l.mlp_ln_b     = must_get(m.w_ctx, p + "mlp_ln.bias");
        l.mlp_0_w      = must_get(m.w_ctx, p + "mlp.0.weight");
        l.mlp_0_b      = must_get(m.w_ctx, p + "mlp.0.bias");
        l.mlp_1_w      = must_get(m.w_ctx, p + "mlp.2.weight");
        l.mlp_1_b      = must_get(m.w_ctx, p + "mlp.2.bias");
    }

    m.dec.resize(hp.n_text_layer);
    for (int il = 0; il < hp.n_text_layer; il++) {
        auto & l = m.dec[il];
        const std::string p = "decoder.blocks." + std::to_string(il) + ".";
        l.attn_ln_0_w       = must_get(m.w_ctx, p + "attn_ln.weight");
        l.attn_ln_0_b       = must_get(m.w_ctx, p + "attn_ln.bias");
        l.attn_q_w          = must_get(m.w_ctx, p + "attn.query.weight");
        l.attn_q_b          = must_get(m.w_ctx, p + "attn.query.bias");
        l.attn_k_w          = must_get(m.w_ctx, p + "attn.key.weight");
        l.attn_v_w          = must_get(m.w_ctx, p + "attn.value.weight");
        l.attn_v_b          = must_get(m.w_ctx, p + "attn.value.bias");
        l.attn_ln_1_w       = must_get(m.w_ctx, p + "attn.out.weight");
        l.attn_ln_1_b       = must_get(m.w_ctx, p + "attn.out.bias");
        l.cross_attn_ln_0_w = must_get(m.w_ctx, p + "cross_attn_ln.weight");
        l.cross_attn_ln_0_b = must_get(m.w_ctx, p + "cross_attn_ln.bias");
        l.cross_attn_q_w    = must_get(m.w_ctx, p + "cross_attn.query.weight");
        l.cross_attn_q_b    = must_get(m.w_ctx, p + "cross_attn.query.bias");
        l.cross_attn_k_w    = must_get(m.w_ctx, p + "cross_attn.key.weight");
        l.cross_attn_v_w    = must_get(m.w_ctx, p + "cross_attn.value.weight");
        l.cross_attn_v_b    = must_get(m.w_ctx, p + "cross_attn.value.bias");
        l.cross_attn_ln_1_w = must_get(m.w_ctx, p + "cross_attn.out.weight");
        l.cross_attn_ln_1_b = must_get(m.w_ctx, p + "cross_attn.out.bias");
        l.mlp_ln_w          = must_get(m.w_ctx, p + "mlp_ln.weight");
        l.mlp_ln_b          = must_get(m.w_ctx, p + "mlp_ln.bias");
        l.mlp_0_w           = must_get(m.w_ctx, p + "mlp.0.weight");
        l.mlp_0_b           = must_get(m.w_ctx, p + "mlp.0.bias");
        l.mlp_1_w           = must_get(m.w_ctx, p + "mlp.2.weight");
        l.mlp_1_b           = must_get(m.w_ctx, p + "mlp.2.bias");
    }

    // CPU copy of token embedding for GET_ROWS (Q5_0 GET_ROWS is not supported
    // on the Hexagon backend; a CPU-resident copy avoids a per-token D2H copy).
    if (npu_mode) {
        std::vector<uint8_t> te_bytes((size_t) ggml_nbytes(m.d_te));
        ggml_backend_tensor_get(m.d_te, te_bytes.data(), 0, te_bytes.size());
        m.te_cpu_mem.resize(32 * 1024);
        ggml_init_params p = { m.te_cpu_mem.size(), m.te_cpu_mem.data(), true };
        m.te_cpu_ctx = ggml_init(p);
        m.d_te_cpu = ggml_new_tensor_2d(m.te_cpu_ctx, m.d_te->type, hp.n_text_state, hp.n_vocab);
        ggml_set_name(m.d_te_cpu, "decoder.token_embedding.weight.cpu");
        m.te_cpu_buf = ggml_backend_alloc_ctx_tensors_from_buft(m.te_cpu_ctx, cpu_buft);
        if (!m.te_cpu_buf) die("failed to allocate CPU token embedding copy");
        ggml_backend_buffer_set_usage(m.te_cpu_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(m.d_te_cpu, te_bytes.data(), 0, te_bytes.size());
    } else {
        m.d_te_cpu = m.d_te;
    }

    // persistent tensors: mel input, embd handoff, KV caches
    m.n_ctx_audio = hp.n_audio_ctx;
    m.n_ctx_self = GGML_PAD(hp.n_text_ctx, 256);
    const size_t p_ctx_size = 32 * ggml_tensor_overhead();
    m.p_mem.resize(p_ctx_size);
    ggml_init_params pp = { m.p_mem.size(), m.p_mem.data(), true };
    m.pctx = ggml_init(pp);

    const ggml_type kv_type = GGML_TYPE_F16;
    m.mel       = ggml_new_tensor_2d(m.pctx, GGML_TYPE_F32, 2 * hp.n_audio_ctx, hp.n_mels);
    m.embd_conv = ggml_new_tensor_2d(m.pctx, GGML_TYPE_F32, hp.n_audio_ctx, hp.n_audio_state);
    m.embd_enc  = ggml_new_tensor_2d(m.pctx, GGML_TYPE_F32, hp.n_text_state, hp.n_audio_ctx);
    m.kv_self_k = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * m.n_ctx_self);
    m.kv_self_v = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * m.n_ctx_self);
    m.kv_cross_k = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * hp.n_audio_ctx);
    m.kv_cross_v = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_text_state, hp.n_text_layer * hp.n_audio_ctx);
    m.kv_pad_k  = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_audio_state, hp.n_audio_ctx);
    m.kv_pad_v  = ggml_new_tensor_2d(m.pctx, kv_type, hp.n_audio_state, hp.n_audio_ctx);
    ggml_set_name(m.mel, "mel");
    ggml_set_name(m.embd_conv, "embd_conv");
    ggml_set_name(m.embd_enc, "embd_enc");
    ggml_set_name(m.kv_self_k, "kv_self_k");
    ggml_set_name(m.kv_self_v, "kv_self_v");
    ggml_set_name(m.kv_cross_k, "kv_cross_k");
    ggml_set_name(m.kv_cross_v, "kv_cross_v");
    ggml_set_name(m.kv_pad_k, "kv_pad_k");
    ggml_set_name(m.kv_pad_v, "kv_pad_v");

    m.pbuf = ggml_backend_alloc_ctx_tensors_from_buft(m.pctx, weight_buft);
    if (!m.pbuf) die("failed to allocate persistent HTP buffer");
    ggml_backend_buffer_clear(m.pbuf, 0);

    fprintf(stderr, "model: %s | vocab=%d (file %d) audio=%dL/%dH/%d mels=%d text=%dL/%dH n_ctx_self=%d | weights=%.1f MB loaded=%zu MB tensors=%lld\n",
            path, hp.n_vocab, hp.vocab_from_file, hp.n_audio_layer, hp.n_audio_head, hp.n_audio_state,
            hp.n_mels, hp.n_text_layer, hp.n_text_head, m.n_ctx_self, ggml_nbytes(m.d_te) / 1e6, loaded / 1000000,
            (long long) gguf_get_n_tensors(m.gguf));
}

// ----------------------------------------------------------------------------
// Graphs
// ----------------------------------------------------------------------------

static inline ggml_tensor * encoder_layer_norm(ggml_context * ctx, ggml_tensor * x,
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

// conv graph: mel [3000, n_mels] -> embd_conv [1500, n_state]
static ggml_cgraph * build_conv(ggml_context * ctx0, model_t & m) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;

    ggml_tensor * mel = ggml_view_tensor(ctx0, m.mel);
    ggml_tensor * cur = ggml_conv_1d_ph(ctx0, m.e_conv_1_w, mel, 1, 1);
    cur = ggml_add(ctx0, cur, m.e_conv_1_b);
    cur = ggml_gelu(ctx0, cur);
    cur = ggml_conv_1d_ph(ctx0, m.e_conv_2_w, cur, 2, 1);
    cur = ggml_add(ctx0, cur, m.e_conv_2_b);
    cur = ggml_gelu(ctx0, cur);

    ggml_tensor * dst = ggml_view_2d(ctx0, m.embd_conv, hp.n_audio_ctx, hp.n_audio_state,
                                     ggml_element_size(m.embd_conv) * hp.n_audio_ctx, 0);
    ggml_tensor * out = ggml_cpy(ctx0, cur, dst);
    ggml_set_name(out, "conv_out");
    ggml_build_forward_expand(gf, out);
    return gf;
}

// encoder graph: embd_conv [1500, n_state] -> embd_enc [n_state, 1500]
static ggml_cgraph * build_encoder(ggml_context * ctx0, model_t & m) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_ctx = hp.n_audio_ctx;
    const int n_state = hp.n_audio_state;
    const int n_head = hp.n_audio_head;
    const int n_layer = hp.n_audio_layer;
    const int n_state_head = n_state / n_head;
    const float kq_scale = 1.0f / sqrtf((float) n_state_head);

    ggml_tensor * cur = ggml_view_tensor(ctx0, m.embd_conv);
    ggml_tensor * e_pe = ggml_view_2d(ctx0, m.e_pe, n_state, n_ctx,
                                      ggml_element_size(m.e_pe) * n_state, 0);
    cur = ggml_add(ctx0, e_pe, ggml_cont(ctx0, ggml_transpose(ctx0, cur)));
    ggml_tensor * inpL = cur;

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = m.enc[il];

        cur = encoder_layer_norm(ctx0, inpL, l.attn_ln_0_w, l.attn_ln_0_b, hp.eps);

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

        cur = encoder_layer_norm(ctx0, inpFF, l.mlp_ln_w, l.mlp_ln_b, hp.eps);
        cur = linear(ctx0, l.mlp_0_w, l.mlp_0_b, cur);
        cur = ggml_gelu(ctx0, cur);
        cur = linear(ctx0, l.mlp_1_w, l.mlp_1_b, cur);
        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = encoder_layer_norm(ctx0, inpL, m.e_ln_w, m.e_ln_b, hp.eps);

    ggml_tensor * dst = ggml_view_2d(ctx0, m.embd_enc, n_state, n_ctx,
                                     ggml_element_size(m.embd_enc) * n_state, 0);
    ggml_tensor * out = ggml_cpy(ctx0, cur, dst);
    ggml_set_name(out, "encoder_out");
    ggml_build_forward_expand(gf, out);
    return gf;
}

// cross graph: embd_enc [n_state, 1500] -> kv_cross_k/v (all text layers)
static ggml_cgraph * build_cross(ggml_context * ctx0, model_t & m) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_ctx = hp.n_audio_ctx;
    const int n_state = hp.n_text_state;

    ggml_tensor * cur = ggml_view_tensor(ctx0, m.embd_enc);
    for (int il = 0; il < hp.n_text_layer; ++il) {
        const auto & l = m.dec[il];
        ggml_tensor * Kcross = linear(ctx0, l.cross_attn_k_w, nullptr, cur);
        ggml_tensor * Vcross = linear(ctx0, l.cross_attn_v_w, l.cross_attn_v_b, cur);
        const size_t layer_off = (size_t) ggml_element_size(m.kv_cross_k) * n_state * n_ctx * il;
        ggml_tensor * kdst = ggml_view_2d(ctx0, m.kv_cross_k, n_state, n_ctx,
                                          ggml_element_size(m.kv_cross_k) * n_state, layer_off);
        ggml_tensor * vdst = ggml_view_2d(ctx0, m.kv_cross_v, n_state, n_ctx,
                                          ggml_element_size(m.kv_cross_v) * n_state, layer_off);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Kcross, kdst));
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, Vcross, vdst));
    }
    return gf;
}

// decoder graph: token/pos/mask + kv caches -> logits
static ggml_cgraph * build_decoder(ggml_context * ctx0, model_t & m,
                                   int n_tokens, int n_kv, int kv_head) {
    ggml_cgraph * gf = ggml_new_graph_custom(ctx0, GRAPH_SIZE, false);
    const auto & hp = m.hp;
    const int n_state = hp.n_text_state;
    const int n_head = hp.n_text_head;
    const int n_layer = hp.n_text_layer;
    const int n_state_head = n_state / n_head;
    const int n_ctx = m.n_ctx_self;
    const int n_audio_ctx = hp.n_audio_ctx;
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

    ggml_tensor * cur = ggml_add(ctx0,
            ggml_get_rows(ctx0, m.d_te_cpu, embd),
            ggml_get_rows(ctx0, m.d_pe, position));
    ggml_tensor * inpL = cur;

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = m.dec[il];

        cur = encoder_layer_norm(ctx0, inpL, l.attn_ln_0_w, l.attn_ln_0_b, hp.eps);

        // self-attention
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

        // cross-attention
        cur = encoder_layer_norm(ctx0, inpCA, l.cross_attn_ln_0_w, l.cross_attn_ln_0_b, hp.eps);
        Qcur = linear(ctx0, l.cross_attn_q_w, l.cross_attn_q_b, cur);
        Q = ggml_permute(ctx0,
                ggml_reshape_3d(ctx0, Qcur, n_state_head, n_head, n_tokens), 0, 2, 1, 3);
        const size_t cross_off = (size_t) ggml_element_size(m.kv_cross_k) * n_state * n_audio_ctx * il;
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

        // MLP
        cur = encoder_layer_norm(ctx0, inpFF, l.mlp_ln_w, l.mlp_ln_b, hp.eps);
        cur = linear(ctx0, l.mlp_0_w, l.mlp_0_b, cur);
        cur = ggml_gelu(ctx0, cur);
        cur = linear(ctx0, l.mlp_1_w, l.mlp_1_b, cur);
        inpL = ggml_add(ctx0, cur, inpFF);
    }

    cur = encoder_layer_norm(ctx0, inpL, m.d_ln_w, m.d_ln_b, hp.eps);
    ggml_tensor * logits = ggml_mul_mat(ctx0, m.d_te, cur);
    ggml_set_name(logits, "logits");
    ggml_build_forward_expand(gf, logits);
    return gf;
}

// ----------------------------------------------------------------------------
// Schedulers and execution
// ----------------------------------------------------------------------------

struct sched_t {
    ggml_backend_sched_t sched = nullptr;
    std::vector<uint8_t> meta;
    std::vector<ggml_backend_t> * backends = nullptr;
    std::vector<ggml_backend_buffer_type_t> * bufts = nullptr;
};

static ggml_context * alloc_meta_ctx(sched_t & sg) {
    if (sg.meta.empty()) {
        sg.meta.resize(ggml_tensor_overhead() * GRAPH_SIZE + ggml_graph_overhead_custom(GRAPH_SIZE, false) + 1024 * 1024);
    }
    ggml_init_params p = { sg.meta.size(), sg.meta.data(), true };
    ggml_context * ctx = ggml_init(p);
    if (!ctx) die("ggml_init(meta) failed");
    return ctx;
}

enum graph_kind_t { GK_CONV, GK_ENCODER, GK_CROSS, GK_DEC_PROMPT, GK_DEC_STEP };

struct sched_set_t {
    sched_t conv, encoder, cross, dec_prompt, dec_step;
    int n_prompt_tokens = 4;
};

static ggml_cgraph * build_by_kind(ggml_context * ctx, model_t & m, graph_kind_t kind, int prompt_tokens, int n_tokens, int n_kv, int kv_head);

static void init_sched(sched_t & sg, model_t & m, graph_kind_t kind, std::vector<ggml_backend_t> & backends,
                       std::vector<ggml_backend_buffer_type_t> & bufts, int prompt_tokens) {
    sg.backends = &backends;
    sg.bufts = &bufts;
    sg.sched = ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(), GRAPH_SIZE, false, true);
    if (!sg.sched) die("ggml_backend_sched_new failed");
    ggml_context * ctx = alloc_meta_ctx(sg);
    int n_tokens = 1, n_kv = 1, kv_head = 0;
    switch (kind) {
        case GK_CONV:
        case GK_ENCODER:
        case GK_CROSS:
            break;
        case GK_DEC_PROMPT:
            n_tokens = prompt_tokens;
            n_kv = m.n_ctx_self; // reserve max KV length
            kv_head = 0;
            break;
        case GK_DEC_STEP:
            n_tokens = 1;
            n_kv = m.n_ctx_self;
            kv_head = 0;
            break;
    }
    ggml_cgraph * gf = build_by_kind(ctx, m, kind, prompt_tokens, n_tokens, n_kv, kv_head);
    bool ok = ggml_backend_sched_reserve(sg.sched, gf);
    if (!ok) die("scheduler reserve failed for kind %d", (int) kind);
    ggml_free(ctx);
}

static ggml_cgraph * build_by_kind(ggml_context * ctx, model_t & m, graph_kind_t kind, int prompt_tokens,
                                   int n_tokens, int n_kv, int kv_head) {
    switch (kind) {
        case GK_CONV:    return build_conv(ctx, m);
        case GK_ENCODER: return build_encoder(ctx, m);
        case GK_CROSS:   return build_cross(ctx, m);
        case GK_DEC_PROMPT:
        case GK_DEC_STEP: return build_decoder(ctx, m, n_tokens, n_kv, kv_head);
    }
    die("bad graph kind");
}

// runs a graph without inputs (conv/encoder/cross)
static void run_simple_graph(sched_t & sg, model_t & m, graph_kind_t kind, int prompt_tokens,
                             double * ms_out) {
    ggml_context * ctx = alloc_meta_ctx(sg);
    ggml_cgraph * gf = build_by_kind(ctx, m, kind, prompt_tokens, 1, 1, 0);
    int64_t t0 = now_us();
    if (!ggml_backend_sched_alloc_graph(sg.sched, gf)) die("alloc_graph failed (kind %d)", (int) kind);
    enum ggml_status st = ggml_backend_sched_graph_compute(sg.sched, gf);
    ggml_backend_sched_synchronize(sg.sched);
    int64_t t1 = now_us();
    if (st != GGML_STATUS_SUCCESS) die("graph compute failed (kind %d): status %d", (int) kind, (int) st);
    ggml_backend_sched_reset(sg.sched);
    ggml_free(ctx);
    if (ms_out) *ms_out = us_to_ms(t1 - t0);
}

// nested arrays for incremental scheduler debug are avoided: plain decode call
struct decode_result_t {
    double ms = 0.0;
};

static void run_decoder_graph(sched_t & sg, model_t & m, graph_kind_t kind, int prompt_tokens,
                              const int32_t * tokens, const int32_t * positions, int n_tokens,
                              int n_kv, int kv_head, const uint16_t * mask_host,
                              std::vector<float> & logits_out, double * ms_out) {
    ggml_context * ctx = alloc_meta_ctx(sg);
    ggml_cgraph * gf = build_by_kind(ctx, m, kind, prompt_tokens, n_tokens, n_kv, kv_head);
    int64_t t0 = now_us();
    if (!ggml_backend_sched_alloc_graph(sg.sched, gf)) die("alloc_graph failed (decoder)");

    ggml_tensor * embd = ggml_graph_get_tensor(gf, "embd");
    ggml_tensor * position = ggml_graph_get_tensor(gf, "position");
    ggml_tensor * mask = ggml_graph_get_tensor(gf, "KQ_mask");
    ggml_tensor * logits = ggml_graph_get_tensor(gf, "logits");
    if (!embd || !position || !mask || !logits) die("decoder graph tensor lookup failed");

    ggml_backend_tensor_set(embd, tokens, 0, sizeof(int32_t) * n_tokens);
    ggml_backend_tensor_set(position, positions, 0, sizeof(int32_t) * n_tokens);
    ggml_backend_tensor_set(mask, mask_host, 0, sizeof(uint16_t) * (size_t) n_kv * n_tokens);

    enum ggml_status st = ggml_backend_sched_graph_compute(sg.sched, gf);
    ggml_backend_sched_synchronize(sg.sched);
    int64_t t1 = now_us();
    if (st != GGML_STATUS_SUCCESS) die("decoder graph compute failed: status %d", (int) st);

    // copy last token row of logits
    const int n_vocab = m.hp.n_vocab;
    logits_out.resize(n_vocab);
    ggml_backend_tensor_get(logits, logits_out.data(),
                            (size_t) (n_tokens - 1) * n_vocab * sizeof(float),
                            (size_t) n_vocab * sizeof(float));

    ggml_backend_sched_reset(sg.sched);
    ggml_free(ctx);
    if (ms_out) *ms_out = us_to_ms(t1 - t0);
}

// ----------------------------------------------------------------------------
// Token post-processing (greedy, mirrors whisper.cpp defaults)
// ----------------------------------------------------------------------------

static const char * k_non_speech_tokens[] = {
    "\"", "#", "(", ")", "*", "+", "/", ":", ";", "<", "=", ">", "@", "[", "\\", "]", "^",
    "_", "`", "{", "|", "}", "~", "「", "」", "『", "』", "<<", ">>", "<<<", ">>>", "--",
    "---", "-(", "-[", "('", "(\"", "((", "))", "(((", ")))", "[[", "]]", "{{", "}}", "♪♪",
    "♪♪♪", "♩", "♪", "♫", "♬", "♭", "♮", "♯"
};

struct logit_filter_t {
    std::vector<uint8_t> suppressed; // per token
};

static logit_filter_t make_filter(const model_t & m) {
    logit_filter_t f;
    f.suppressed.assign(m.hp.n_vocab, 0);
    auto sup = [&](int id) {
        if (id >= 0 && id < m.hp.n_vocab) f.suppressed[id] = 1;
    };
    sup(m.token_not);
    sup(m.token_sot);
    sup(m.token_nosp);
    sup(m.token_solm);
    sup(m.token_translate);
    sup(m.token_transcribe);
    sup(m.token_prev);
    for (int i = 0; i <= m.num_languages; ++i) sup(m.token_sot + 1 + i);
    for (int i = m.token_beg; i < m.hp.n_vocab; ++i) sup(i);
    sup(m.token_eot); // suppress at initial step only, handled dynamically
    // remove eot from static suppression: keep separate mask below
    f.suppressed[m.token_eot] = 0;

    for (const char * tok : k_non_speech_tokens) {
        for (const std::string & key : { std::string(tok), std::string(" ") + tok }) {
            auto it = m.token_to_id.find(key);
            if (it != m.token_to_id.end()) sup(it->second);
        }
    }
    for (const char * key : { " -", " '" }) {
        auto it = m.token_to_id.find(key);
        if (it != m.token_to_id.end()) sup(it->second);
    }
    auto it_space = m.token_to_id.find(" ");
    if (it_space != m.token_to_id.end()) f.suppressed[it_space->second] = 0; // only initial step
    return f;
}

static int pick_token(const model_t & m, const logit_filter_t & filt, const std::vector<float> & logits,
                      bool is_initial, float * prob_out) {
    int best = 0;
    float best_v = -INFINITY;
    const int n = m.hp.n_vocab;

    static thread_local int space_id = -2;
    if (space_id == -2) {
        auto it = m.token_to_id.find(" ");
        space_id = (it != m.token_to_id.end()) ? it->second : -1;
    }

    for (int i = 0; i < n; i++) {
        if (filt.suppressed[i]) continue;
        if (is_initial && (i == m.token_eot || i == space_id)) continue;
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    if (prob_out) {
        float maxv = -INFINITY;
        for (int i = 0; i < n; i++) if (logits[i] > maxv) maxv = logits[i];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            if (logits[i] > -INFINITY) sum += exp((double) logits[i] - maxv);
        }
        *prob_out = (float) exp((double) logits[best] - maxv) / (float) sum;
    }
    return best;
}

// ----------------------------------------------------------------------------
// End-to-end run
// ----------------------------------------------------------------------------

struct run_timing_t {
    double mel_ms = 0;
    double conv_ms = 0;
    double encoder_ms = 0;
    double cross_ms = 0;
    double prefill_ms = 0;
    double decode_ms = 0; // sum of single-token steps
    int n_decode_steps = 0;
    int n_prompt_tokens = 0;
    double total_ms = 0;
    double audio_sec = 0;
    double mean_logprob = 0;
    std::string text;
    std::vector<int> token_ids;
    std::vector<float> logits0;
};

static run_timing_t run_once(model_t & m, const std::vector<float> & samples, int n_threads,
                             int max_tokens, bool prefill_steps, bool dump_embd, const char * dump_prefix,
                             sched_set_t & ss, const logit_filter_t & filt) {
    run_timing_t rt;
    rt.audio_sec = (double) samples.size() / WHISPER_SAMPLE_RATE;

    int64_t t_all = now_us();

    // 1) mel
    int64_t t0 = now_us();
    mel::mel_t mel = mel::compute(samples, m.filters, n_threads);
    const int n_mel_ctx = 2 * m.hp.n_audio_ctx;
    std::vector<float> mel_in((size_t) n_mel_ctx * m.hp.n_mels, 0.0f);
    {
        const int i1 = std::min(mel.n_len, n_mel_ctx);
        for (int j = 0; j < m.hp.n_mels; j++) {
            for (int i = 0; i < i1; i++) {
                mel_in[(size_t) j * n_mel_ctx + i] = mel.data[(size_t) j * mel.n_len + i];
            }
        }
    }
    ggml_backend_tensor_set(m.mel, mel_in.data(), 0, mel_in.size() * sizeof(float));
    rt.mel_ms = us_to_ms(now_us() - t0);

    // 2) conv
    run_simple_graph(ss.conv, m, GK_CONV, 4, &rt.conv_ms);
    // 3) encoder
    run_simple_graph(ss.encoder, m, GK_ENCODER, 4, &rt.encoder_ms);
    // 4) cross
    run_simple_graph(ss.cross, m, GK_CROSS, 4, &rt.cross_ms);

    if (dump_embd && dump_prefix) {
        std::string p = std::string(dump_prefix) + ".embd_enc.f32";
        FILE * f = fopen(p.c_str(), "wb");
        if (!f) die("cannot open %s", p.c_str());
        std::vector<float> buf(ggml_nelements(m.embd_enc));
        ggml_backend_tensor_get(m.embd_enc, buf.data(), 0, buf.size() * sizeof(float));
        fwrite(buf.data(), sizeof(float), buf.size(), f);
        fclose(f);
    }

    // 5) prompt prefill
    const int sot = m.token_sot;
    std::vector<int32_t> prompt = { sot, sot + 1 + 0 /* en */, m.token_transcribe, m.token_not };
    rt.n_prompt_tokens = (int) prompt.size();

    std::vector<float> logits;
    auto make_mask = [](int n_kv, int n_tokens, int pos0, bool causal, std::vector<uint16_t> & out) {
        out.assign((size_t) n_kv * n_tokens, 0);
        const uint16_t zero = 0;       // 0.0h
        const uint16_t neg_inf = 0xFC00; // -inf
        if (!causal) {
            std::fill(out.begin(), out.end(), zero);
            return;
        }
        // mask[j*n_kv + i] : query j (position pos0+j) attends key i (position i)
        for (int j = 0; j < n_tokens; j++) {
            int qpos = pos0 + j;
            for (int i = 0; i < n_kv; i++) {
                out[(size_t) j * n_kv + i] = (i <= qpos) ? zero : neg_inf;
            }
        }
    };

    auto decode_call = [&](graph_kind_t kind, const std::vector<int32_t> & toks, const std::vector<int32_t> & poss,
                           int n_kv, int kv_head, const std::vector<uint16_t> & mask, double * ms_out) {
        run_decoder_graph(kind == GK_DEC_PROMPT ? ss.dec_prompt : ss.dec_step, m, kind,
                          rt.n_prompt_tokens, toks.data(), poss.data(), (int) toks.size(),
                          n_kv, kv_head, mask.data(), logits, ms_out);
    };

    if (!prefill_steps) {
        std::vector<int32_t> poss(prompt.size());
        for (size_t i = 0; i < poss.size(); i++) poss[i] = (int32_t) i;
        std::vector<uint16_t> mask;
        make_mask((int) prompt.size(), (int) prompt.size(), 0, true, mask);
        decode_call(GK_DEC_PROMPT, prompt, poss, (int) prompt.size(), 0, mask, &rt.prefill_ms);
    } else {
        int n_past = 0;
        for (size_t i = 0; i < prompt.size(); i++) {
            std::vector<int32_t> toks = { prompt[i] };
            std::vector<int32_t> poss = { (int32_t) i };
            std::vector<uint16_t> mask;
            make_mask(n_past + 1, 1, (int) i, false, mask);
            double ms = 0;
            decode_call(GK_DEC_STEP, toks, poss, n_past + 1, n_past, mask, &ms);
            rt.prefill_ms += ms;
            n_past++;
        }
    }
    rt.logits0 = logits;

    // 6) greedy decode loop
    std::string text;
    std::vector<int32_t> generated;
    std::vector<int32_t> toks = prompt;
    int n_past = (int) prompt.size();
    float logprob_sum = 0.0f;
    int n_logprobs = 0;

    int next = pick_token(m, filt, logits, true, nullptr);
    for (int step = 0; step < max_tokens; step++) {
        if (next == m.token_eot) break;
        if (next >= m.token_eot && next < m.token_beg) {
            // unexpected special token: stop (should not happen)
            break;
        }
        if (next < m.token_eot) {
            if (next < (int) m.tokens.size()) text += m.tokens[next];
        }
        generated.push_back(next);

        // feed generated token
        if (n_past + 1 > m.n_ctx_self) break;
        std::vector<int32_t> toks1 = { next };
        std::vector<int32_t> pos1 = { n_past };
        std::vector<uint16_t> mask1;
        make_mask(n_past + 1, 1, n_past, false, mask1);
        double ms = 0;
        decode_call(GK_DEC_STEP, toks1, pos1, n_past + 1, n_past, mask1, &ms);
        rt.decode_ms += ms;
        rt.n_decode_steps++;
        n_past++;

        float p = 0.0f;
        next = pick_token(m, filt, logits, false, &p);
        if (p > 0.0f) {
            logprob_sum += logf(p);
            n_logprobs++;
        }
    }
    rt.text = text;
    // whisper.cpp trims leading/trailing whitespace when exposing segment text
    {
        size_t a = 0, b = rt.text.size();
        while (a < b && isspace((unsigned char) rt.text[a])) a++;
        while (b > a && isspace((unsigned char) rt.text[b - 1])) b--;
        rt.text = rt.text.substr(a, b - a);
    }
    rt.token_ids = generated;
    rt.mean_logprob = n_logprobs > 0 ? logprob_sum / n_logprobs : 0.0f;
    rt.total_ms = us_to_ms(now_us() - t_all);
    return rt;
}

// ----------------------------------------------------------------------------
// main
// ----------------------------------------------------------------------------

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf -f audio.wav [options]\n"
        "  -dev HTP0|CPU     backend (default HTP0)\n"
        "  -t N              CPU threads for fallback ops and mel (default 4)\n"
        "  -n N              max generated text tokens (default 64)\n"
        "  --warmup N        warm-up runs before timed runs (default 1)\n"
        "  --runs N          timed runs (default 2)\n"
        "  --prefill-steps   prefill prompt token by token (no causal mask)\n"
        "  --dump PREFIX     dump embd_enc f32 (for CPU/HTP consistency checks)\n"
        "  --sched-info      print scheduler compute buffer sizes\n",
        argv0);
}

int main(int argc, char ** argv) {
    std::string model_path, wav_path, dev_name = "HTP0", dump_prefix;
    int n_threads = 4;
    int max_tokens = 64;
    int warmup_runs = 1;
    int timed_runs = 2;
    bool prefill_steps = false;
    bool sched_info = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "-f" && i + 1 < argc) wav_path = argv[++i];
        else if (a == "-dev" && i + 1 < argc) dev_name = argv[++i];
        else if (a == "-t" && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (a == "-n" && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup_runs = atoi(argv[++i]);
        else if (a == "--runs" && i + 1 < argc) timed_runs = atoi(argv[++i]);
        else if (a == "--prefill-steps") prefill_steps = true;
        else if (a == "--dump" && i + 1 < argc) dump_prefix = argv[++i];
        else if (a == "--sched-info") sched_info = true;
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || wav_path.empty()) { usage(argv[0]); return 1; }

    mel::init();

    int wav_rate = 0;
    std::vector<float> samples = read_wav(wav_path.c_str(), &wav_rate);

    bool npu_mode = (dev_name != "CPU");
    ggml_backend_t backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend_cpu) die("failed to init CPU backend");
    ggml_backend_cpu_set_n_threads(backend_cpu, n_threads);
    ggml_backend_dev_t cpu_dev = ggml_backend_get_device(backend_cpu);
    ggml_backend_buffer_type_t buft_cpu = ggml_backend_dev_buffer_type(cpu_dev);

    ggml_backend_t backend_htp = nullptr;
    ggml_backend_buffer_type_t buft_htp = nullptr;
    if (npu_mode) {
        ggml_backend_dev_t dev_htp = ggml_backend_dev_by_name(dev_name.c_str());
        if (!dev_htp) die("device %s not found", dev_name.c_str());
        backend_htp = ggml_backend_init_by_name(dev_name.c_str(), nullptr);
        if (!backend_htp) die("failed to init backend %s", dev_name.c_str());
        buft_htp = ggml_backend_dev_buffer_type(dev_htp);
    }

    std::vector<ggml_backend_t> backends;
    std::vector<ggml_backend_buffer_type_t> bufts;
    if (npu_mode) {
        backends = { backend_htp, backend_cpu };
        bufts = { buft_htp, buft_cpu };
    } else {
        backends = { backend_cpu };
        bufts = { buft_cpu };
    }

    model_t m;
    int64_t t_load0 = now_us();
    load_model(m, model_path.c_str(), npu_mode ? buft_htp : buft_cpu, buft_cpu, npu_mode);
    double load_ms = us_to_ms(now_us() - t_load0);
    fprintf(stderr, "model loaded in %.1f ms\n", load_ms);

    sched_set_t ss;
    ss.n_prompt_tokens = 4;
    init_sched(ss.conv, m, GK_CONV, backends, bufts, 4);
    init_sched(ss.encoder, m, GK_ENCODER, backends, bufts, 4);
    init_sched(ss.cross, m, GK_CROSS, backends, bufts, 4);
    init_sched(ss.dec_prompt, m, GK_DEC_PROMPT, backends, bufts, 4);
    init_sched(ss.dec_step, m, GK_DEC_STEP, backends, bufts, 4);

    if (sched_info) {
        struct { const char * name; sched_t * sg; } list[] = {
            { "conv", &ss.conv }, { "encoder", &ss.encoder }, { "cross", &ss.cross },
            { "dec_prompt", &ss.dec_prompt }, { "dec_step", &ss.dec_step },
        };
        for (auto & e : list) {
            fprintf(stderr, "sched %-10s:", e.name);
            for (size_t i = 0; i < backends.size(); i++) {
                fprintf(stderr, " %s=%.1f MB", ggml_backend_name(backends[i]),
                        ggml_backend_sched_get_buffer_size(e.sg->sched, backends[i]) / 1e6);
            }
            fprintf(stderr, "\n");
        }
    }

    logit_filter_t filt = make_filter(m);

    // warm-up
    for (int i = 0; i < warmup_runs; i++) {
        int64_t tw = now_us();
        run_timing_t w = run_once(m, samples, n_threads, max_tokens, prefill_steps, false, nullptr, ss, filt);
        fprintf(stderr, "warmup %d: total=%.1f ms (mel=%.1f conv=%.1f enc=%.1f cross=%.1f prefill=%.1f dec=%.1f/%d) text=\"%s\"\n",
                i + 1, w.total_ms, w.mel_ms, w.conv_ms, w.encoder_ms, w.cross_ms, w.prefill_ms,
                w.decode_ms, w.n_decode_steps, w.text.c_str());
        (void) tw;
    }

    // timed runs
    run_timing_t best, last;
    bool have_best = false;
    for (int r = 0; r < timed_runs; r++) {
        bool do_dump = (!dump_prefix.empty() && r == 0);
        run_timing_t t = run_once(m, samples, n_threads, max_tokens, prefill_steps, do_dump,
                                  dump_prefix.empty() ? nullptr : dump_prefix.c_str(), ss, filt);
        double enc_total = t.conv_ms + t.encoder_ms + t.cross_ms;
        double dec_total = t.prefill_ms + t.decode_ms;
        double tok_ms = t.n_decode_steps > 0 ? t.decode_ms / t.n_decode_steps : 0.0;
        double rtf = t.total_ms / 1000.0 / t.audio_sec;
        printf("run %d: total=%.1f ms | mel=%.1f | conv=%.1f encoder=%.1f cross=%.1f enc_total=%.1f | "
               "decoder_prefill=%.1f decoder=%.1f (%d tok, %.2f ms/tok) dec_total=%.1f | rtf=%.3f | tokens=%zu | mean_logprob=%.3f\n",
               r + 1, t.total_ms, t.mel_ms, t.conv_ms, t.encoder_ms, t.cross_ms, enc_total,
               t.prefill_ms, t.decode_ms, t.n_decode_steps, tok_ms, dec_total, rtf,
               t.token_ids.size(), t.mean_logprob);
        printf("text: \"%s\"\n", t.text.c_str());
        if (dump_prefix.size() && r == 0) {
            std::string p = dump_prefix + ".logits0.f32";
            FILE * f = fopen(p.c_str(), "wb");
            if (f) {
                fwrite(t.logits0.data(), sizeof(float), t.logits0.size(), f);
                fclose(f);
            }
        }
        if (!have_best || t.total_ms < best.total_ms) { best = t; have_best = true; }
        last = t;
    }
    if (timed_runs > 0) {
        double tok_ms = best.n_decode_steps > 0 ? best.decode_ms / best.n_decode_steps : 0.0;
        double enc_total = best.conv_ms + best.encoder_ms + best.cross_ms;
        double dec_total = best.prefill_ms + best.decode_ms;
        double rtf = best.total_ms / 1000.0 / best.audio_sec;
        printf("BEST: total=%.1f ms | mel=%.1f | conv=%.1f encoder=%.1f cross=%.1f enc_total=%.1f | "
               "decoder_prefill=%.1f decoder=%.1f (%d tok, %.2f ms/tok) dec_total=%.1f | audio=%.3f s rtf=%.3f\n",
               best.total_ms, best.mel_ms, best.conv_ms, best.encoder_ms, best.cross_ms, enc_total,
               best.prefill_ms, best.decode_ms, best.n_decode_steps, tok_ms, dec_total, best.audio_sec, rtf);
        printf("FINAL_TEXT: %s\n", best.text.c_str());
        printf("TOKEN_IDS:");
        for (int id : best.token_ids) printf(" %d", id);
        printf("\n");
    }

    return 0;
}
