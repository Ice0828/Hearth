#include "../../whisper/whisper_engine.h"
#include "model_integrity.h"
#include "json_utils.h"
#include "whisper.h"
#include "../../whisper/whisper_runtime_api.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

// Deterministic host test for the streaming engine's window assembly:
// offset, clamp, unified dedup, stale-segment clearing and continuation after
// finalize. Only the whisper C API is stubbed; the production worker,
// promote/finalize paths and JSON serializer run unmodified.

struct whisper_context {
    std::vector<int> t0;
    std::vector<int> t1;
    std::vector<std::string> text;
};

namespace {
int checks = 0;
void check(bool condition) {
    ++checks;
    if (!condition) std::cerr << "Failed Whisper streaming check " << checks << '\n';
    assert(condition);
}

struct StubSeg {
    int t0; // centiseconds, relative to the window start
    int t1;
    const char* text;
};
struct CallRecord {
    enum Kind { Partial, Promote, Batch } kind;
    int nSamples;
    int audioCtx;
    bool noContext;
};

std::mutex stubMutex;
std::condition_variable stubCv;
std::deque<std::vector<StubSeg>> promoteQueue;
std::deque<std::vector<StubSeg>> batchQueue;
std::vector<CallRecord> calls;

void resetStub() {
    std::lock_guard<std::mutex> lock(stubMutex);
    promoteQueue.clear();
    batchQueue.clear();
    calls.clear();
}
void queuePromote(std::vector<StubSeg> segments) {
    std::lock_guard<std::mutex> lock(stubMutex);
    promoteQueue.push_back(std::move(segments));
}
void queueBatch(std::vector<StubSeg> segments) {
    std::lock_guard<std::mutex> lock(stubMutex);
    batchQueue.push_back(std::move(segments));
}
size_t countCalls(CallRecord::Kind kind) {
    std::lock_guard<std::mutex> lock(stubMutex);
    return static_cast<size_t>(std::count_if(calls.begin(), calls.end(),
        [kind](const CallRecord& call) { return call.kind == kind; }));
}
bool waitForKind(CallRecord::Kind kind, size_t count, int timeoutMs = 5000) {
    std::unique_lock<std::mutex> lock(stubMutex);
    return stubCv.wait_for(lock, std::chrono::milliseconds(timeoutMs),
        [kind, count]() {
            return static_cast<size_t>(std::count_if(calls.begin(), calls.end(),
                [kind](const CallRecord& call) { return call.kind == kind; })) >= count;
        });
}
CallRecord nthCall(CallRecord::Kind kind, size_t index) {
    std::lock_guard<std::mutex> lock(stubMutex);
    for (const auto& call : calls) {
        if (call.kind != kind) continue;
        if (index == 0) return call;
        --index;
    }
    check(false);
    return {};
}

struct ParsedSegment {
    int64_t startMs;
    int64_t endMs;
    std::string text;
};
struct ParsedTranscript {
    std::string text;
    std::vector<ParsedSegment> segments;
};
ParsedTranscript parseTranscript(const std::string& json) {
    ParsedTranscript out;
    stt::JsonValue root;
    check(stt::JsonUtils::parse(json, root));
    const auto* text = root.find("text");
    check(text && text->asString(out.text));
    const auto* segments = root.find("segments");
    check(segments && segments->isArray());
    if (!segments) return out;
    for (const auto& value : segments->arrayItems()) {
        ParsedSegment seg{};
        const auto* start = value.find("startMs");
        const auto* end = value.find("endMs");
        const auto* segText = value.find("text");
        check(start && start->asInt64(seg.startMs));
        check(end && end->asInt64(seg.endMs));
        check(segText && segText->asString(seg.text));
        out.segments.push_back(std::move(seg));
    }
    return out;
}

struct ModelFile {
    char path[64] = "/tmp/hearth-whisper-stream-stub-XXXXXX";
    ModelFile() {
        const int fd = mkstemp(path);
        check(fd >= 0);
        check(write(fd, "stub", 4) == 4);
        close(fd);
    }
    ~ModelFile() { unlink(path); }
    stt::EngineConfig config() const {
        stt::EngineConfig c;
        c.modelPath = path;
        c.modelSha256 = stt::sha256ToHex(stt::Sha256::hash("stub"));
        c.language = "en";
        c.whisperAcceleration = "cpu";
        c.enableVad = false;
        // 10 s window keeps the geometry independent of the production minimum
        // and makes the promote threshold 10 + 12 = 22 s deterministic.
        c.chunkDurationMs = 10000;
        c.contextDurationMs = 1000;
        c.audioProcessingMode = stt::AudioProcessingMode::STREAMING;
        return c;
    }
};
}

extern "C" {
whisper_context_params whisper_context_default_params() { return {}; }
whisper_full_params whisper_full_default_params(whisper_sampling_strategy) { return {}; }
whisper_context* whisper_init_with_params(whisper_model_loader* loader, whisper_context_params) {
    char bytes[4];
    if (loader->read(loader->context, bytes, sizeof(bytes)) != sizeof(bytes)) return nullptr;
    return new whisper_context;
}
void whisper_free(whisper_context* ctx) { delete ctx; }
void whisper_log_set(ggml_log_callback, void*) {}
int whisper_full(whisper_context* ctx, whisper_full_params params, const float*, int nSamples) {
    CallRecord record{};
    record.nSamples = nSamples;
    record.audioCtx = params.audio_ctx;
    record.noContext = params.no_context;
    std::vector<StubSeg> planned;
    {
        std::lock_guard<std::mutex> lock(stubMutex);
        if (params.audio_ctx > 0) {
            record.kind = params.no_context ? CallRecord::Promote : CallRecord::Partial;
        } else {
            record.kind = CallRecord::Batch;
        }
        calls.push_back(record);
        if (record.kind == CallRecord::Promote && !promoteQueue.empty()) {
            planned = std::move(promoteQueue.front());
            promoteQueue.pop_front();
        } else if (record.kind == CallRecord::Batch && !batchQueue.empty()) {
            planned = std::move(batchQueue.front());
            batchQueue.pop_front();
        }
    }
    ctx->t0.clear();
    ctx->t1.clear();
    ctx->text.clear();
    for (const auto& seg : planned) {
        ctx->t0.push_back(seg.t0);
        ctx->t1.push_back(seg.t1);
        ctx->text.emplace_back(seg.text);
    }
    stubCv.notify_all();
    return 0;
}
int whisper_full_n_segments(whisper_context* ctx) { return static_cast<int>(ctx->text.size()); }
int whisper_full_lang_id(whisper_context*) { return 0; }
int64_t whisper_full_get_segment_t0(whisper_context* ctx, int i) { return ctx->t0[i]; }
int64_t whisper_full_get_segment_t1(whisper_context* ctx, int i) { return ctx->t1[i]; }
const char* whisper_full_get_segment_text(whisper_context* ctx, int i) { return ctx->text[i].c_str(); }
int whisper_full_n_tokens(whisper_context*, int) { return 1; }
whisper_token_data whisper_full_get_token_data(whisper_context*, int, int) {
    whisper_token_data token{};
    token.p = 0.9f;
    return token;
}
int whisper_lang_id(const char* language) { return std::string(language) == "en" ? 0 : -1; }
int whisper_lang_max_id() { return 0; }
const char* whisper_lang_str(int) { return "en"; }
int whisper_model_type(whisper_context*) { return 0; }
int whisper_pcm_to_mel(whisper_context*, const float*, int, int) { return 0; }
int whisper_lang_auto_detect(whisper_context*, int, int, float* probabilities) {
    probabilities[0] = 1;
    return 0;
}
whisper_token whisper_token_lang(whisper_context*, int) { return 0; }
}

int main() {
    const ModelFile model;
    const std::vector<float> silence22s(16000 * 22, 0.1f);

    // 1. Promote/finalize assembly: window clamp, session offset, unified
    //    >50% overlap dedup, and keeping cross-boundary content that only
    //    partially overlaps the previous window.
    {
        resetStub();
        queuePromote({
            {0, 300, "win one"},
            {400, 1120, "clamped long"},  // 11200 ms -> clamped to 10000 ms
            {1200, 1500, "beyond window"}, // fully outside the 10000 ms slice
        });
        // Finalize tail decodes [9000, 22000) ms (13 s).
        queueBatch({
            {0, 180, "duplicate overlap"}, // 9000-10800: 1000/1800 with prior => drop
            {30, 230, "cross boundary"},   // 9300-11300: 700/2000 overlap => keep
            {250, 400, "later"},           // 11500-13000
            {1150, 1500, "final clamp"},   // 20500-24000 -> clamp to 22000
        });
        stt::WhisperEngine engine;
        check(engine.initialize(model.config()));
        check(engine.pushAudioFloat(silence22s.data(), silence22s.size(), 16000) == 0);
        check(waitForKind(CallRecord::Promote, 1));
        const auto promote = nthCall(CallRecord::Promote, 0);
        check(promote.nSamples == 160000); // 10 s window
        check(promote.audioCtx == 516);     // 10s / 20ms + 16 context steps
        check(promote.noContext);           // promote resets decoder context
        const std::string json = engine.finalize();
        const auto parsed = parseTranscript(json);
        check(parsed.text == "win one clamped long cross boundary later final clamp");
        check(parsed.segments.size() == 5);
        if (parsed.segments.size() == 5) {
            const int64_t expectedStart[] = {0, 4000, 9300, 11500, 20500};
            const int64_t expectedEnd[] = {3000, 10000, 11300, 13000, 22000};
            for (size_t i = 0; i < 5; ++i) {
                check(parsed.segments[i].startMs == expectedStart[i]);
                check(parsed.segments[i].endMs == expectedEnd[i]);
            }
        }
        const auto batch = nthCall(CallRecord::Batch, 0);
        check(batch.nSamples == 16000 * 13);
        check(batch.audioCtx == 0);
        check(countCalls(CallRecord::Promote) == 1);
        check(countCalls(CallRecord::Batch) == 1);
        // Finalizing again with no new audio is stable and does not re-run
        // inference or duplicate the already committed tail.
        const auto again = parseTranscript(engine.finalize());
        check(again.text == parsed.text);
        check(again.segments.size() == parsed.segments.size());
        check(countCalls(CallRecord::Batch) == 1);
        engine.release();
    }

    // 2. Empty finalize never serializes segments left by a previous batch.
    {
        resetStub();
        queueBatch({{0, 300, "stale batch"}});
        stt::WhisperEngine engine;
        check(engine.initialize(model.config()));
        const std::vector<float> oneSecond(16000, 0.1f);
        check(engine.transcribeBatchFloat(oneSecond.data(), oneSecond.size(), 16000)
            .find("stale batch") != std::string::npos);
        check(countCalls(CallRecord::Batch) == 1);
        const auto empty = parseTranscript(engine.finalize());
        check(empty.text.empty());
        check(empty.segments.empty());
        check(countCalls(CallRecord::Batch) == 1);
        engine.release();
    }

    // 3. Pushing again after finalize continues the session timeline and the
    //    streamedBaseSamples offset instead of restarting at 0.
    {
        resetStub();
        queueBatch({{0, 300, "first tail"}});
        stt::WhisperEngine engine;
        check(engine.initialize(model.config()));
        const std::vector<float> firstWindow(16000 * 10, 0.1f);
        check(engine.pushAudioFloat(firstWindow.data(), firstWindow.size(), 16000) == 0);
        auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "first tail");
        check(parsed.segments.size() == 1);
        if (!parsed.segments.empty()) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 3000);
        }
        queuePromote({{0, 1000, "second window"}});
        queueBatch({{100, 200, "third tail"}});
        check(engine.pushAudioFloat(silence22s.data(), silence22s.size(), 16000) == 0);
        check(waitForKind(CallRecord::Promote, 1));
        const auto promote = nthCall(CallRecord::Promote, 0);
        check(promote.nSamples == 160000);
        parsed = parseTranscript(engine.finalize());
        check(parsed.text == "first tail second window third tail");
        check(parsed.segments.size() == 3);
        if (parsed.segments.size() == 3) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 3000);
            check(parsed.segments[1].startMs == 10000);
            check(parsed.segments[1].endMs == 20000);
            check(parsed.segments[2].startMs == 20000);
            check(parsed.segments[2].endMs == 21000);
        }
        engine.release();
    }

    // 4. At utterance end, voiced audio still pending after a partial-window
    //    promote is drained through promo windows (never silently discarded)
    //    and the retained overlap cannot cause an unbounded promote loop.
    {
        resetStub();
        queuePromote({{0, 100, "flush one"}});
        queuePromote({{0, 100, "flush two"}});
        queuePromote({{0, 100, "flush three"}});
        queueBatch({{0, 100, "flush tail"}});
        stt::WhisperEngine engine;
        check(engine.initialize(model.config()));
        check(engine.pushAudioFloat(silence22s.data(), silence22s.size(), 16000) == 0);
        check(waitForKind(CallRecord::Promote, 1));
        // Wait past the 900 ms silence grace and give the worker time to flush
        // the remaining voiced audio and drain only pure retained overlap.
        check(waitForKind(CallRecord::Promote, 3, 4000));
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text.find("flush one") != std::string::npos);
        check(parsed.text.find("flush two") != std::string::npos);
        check(parsed.text.find("flush three") != std::string::npos);
        check(parsed.text.find("flush tail") != std::string::npos);
        check(countCalls(CallRecord::Promote) >= 3);
        check(countCalls(CallRecord::Promote) <= 4);
        int64_t previousStart = -1;
        for (const auto& seg : parsed.segments) {
            check(seg.startMs >= previousStart);
            check(seg.startMs >= 0);
            check(seg.endMs <= 22000);
            check(seg.endMs >= seg.startMs);
            previousStart = seg.startMs;
        }
        engine.release();
    }

    std::cout << "whisper_streaming_test: " << checks << " checks PASS\n";
}
