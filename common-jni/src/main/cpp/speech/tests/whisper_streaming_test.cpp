#include "../../whisper/whisper_engine.h"
#include "model_integrity.h"
#include "json_utils.h"
#include "whisper.h"
#include "../../whisper/whisper_runtime_api.h"

#include <algorithm>
#include <atomic>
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
    enum Kind { Partial, Promote, Utterance, Batch } kind;
    int nSamples;
    int audioCtx;
    bool noContext;
    int maxTokens;
    bool tokenTimestamps;
};

std::mutex stubMutex;
std::atomic<int> languageChecks{0};
float japaneseProbability = 0.95f;
std::condition_variable stubCv;
std::deque<std::vector<StubSeg>> promoteQueue;
std::deque<std::vector<StubSeg>> utteranceQueue;
std::deque<std::vector<StubSeg>> batchQueue;
std::vector<CallRecord> calls;
int utteranceFailuresRemaining = 0;

void resetStub() {
    std::lock_guard<std::mutex> lock(stubMutex);
    promoteQueue.clear();
    utteranceQueue.clear();
    batchQueue.clear();
    calls.clear();
    utteranceFailuresRemaining = 0;
}
void failNextUtterance() {
    std::lock_guard<std::mutex> lock(stubMutex);
    ++utteranceFailuresRemaining;
}
void queuePromote(std::vector<StubSeg> segments) {
    std::lock_guard<std::mutex> lock(stubMutex);
    promoteQueue.push_back(std::move(segments));
}
void queueUtterance(std::vector<StubSeg> segments) {
    std::lock_guard<std::mutex> lock(stubMutex);
    utteranceQueue.push_back(std::move(segments));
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
    stt::EngineConfig pauseConfig() const {
        stt::EngineConfig c = config();
        c.enableVad = true;
        // Production streaming defaults: -45 dB threshold, 8 s max window,
        // 400 ms pause (EngineConfig defaults).
        c.silenceThresholdDb = -45.0f;
        // 4 s is the production clamped streaming geometry (a 200 ms config
        // clamps to the same 4 s minimum in applyStreamingGeometry).
        c.chunkDurationMs = 4000;
        c.contextDurationMs = 1000;
        return c;
    }
};

std::vector<float> tone(int ms, float amp = 0.1f) {
    return std::vector<float>(static_cast<size_t>(16000 * ms / 1000), amp);
}
void append(std::vector<float>& out, const std::vector<float>& part) {
    out.insert(out.end(), part.begin(), part.end());
}
std::vector<std::string> collectCommitted(stt::WhisperEngine& engine, size_t expected,
                                          int timeoutMs = 4000) {
    std::vector<std::string> out;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (out.size() < expected && std::chrono::steady_clock::now() < deadline) {
        std::string next = engine.takeCommittedFinal();
        if (!next.empty()) {
            out.push_back(std::move(next));
            continue;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return out;
}
bool waitForPartial(stt::WhisperEngine& engine, const std::string& expected,
                    int timeoutMs = 4000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        if (engine.getPartial() == expected) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return engine.getPartial() == expected;
}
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
    record.maxTokens = params.max_tokens;
    record.tokenTimestamps = params.token_timestamps;
    std::vector<StubSeg> planned;
    {
        std::lock_guard<std::mutex> lock(stubMutex);
        if (params.max_tokens == 0 && params.no_context && !params.token_timestamps) {
            // Pause-commit utterance: full output, independent context.
            record.kind = CallRecord::Utterance;
        } else if (params.audio_ctx > 0) {
            // Legacy promote and pause-mode live partial both reset context;
            // legacy partials share context.
            record.kind = params.no_context ? CallRecord::Promote : CallRecord::Partial;
        } else {
            record.kind = CallRecord::Batch;
        }
        calls.push_back(record);
        if (record.kind == CallRecord::Utterance && utteranceFailuresRemaining > 0) {
            --utteranceFailuresRemaining;
            stubCv.notify_all();
            return -9;
        }
        if (record.kind == CallRecord::Promote && !promoteQueue.empty()) {
            planned = std::move(promoteQueue.front());
            promoteQueue.pop_front();
        } else if (record.kind == CallRecord::Utterance && !utteranceQueue.empty()) {
            planned = std::move(utteranceQueue.front());
            utteranceQueue.pop_front();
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
int whisper_lang_max_id() { return 1; }
const char* whisper_lang_str(int id) { return id == 1 ? "ja" : "en"; }
int whisper_model_type(whisper_context*) { return 0; }
int whisper_pcm_to_mel(whisper_context*, const float*, int, int) { return 0; }
int whisper_lang_auto_detect(whisper_context*, int, int, float* probabilities) {
    ++languageChecks;
    if (japaneseProbability < 0) return -6;
    probabilities[1] = japaneseProbability;
    return 1;
}
whisper_token whisper_token_lang(whisper_context*, int) { return 0; }
}

int main() {
    const ModelFile model;
    const std::vector<float> silence22s(16000 * 22, 0.1f);

    // Only the first explicit utterance may use the optional LID pass.
    // Check the real worker and queue, including restart after a bad hint.
    {
        resetStub();
        stt::WhisperEngine engine;
        auto config = model.pauseConfig();
        const auto speak = [&] {
            std::vector<float> audio = tone(1000);
            append(audio, tone(600, 0.0f));
            queueUtterance({{0, 80, "hello"}});
            check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
            check(collectCommitted(engine, 1) == std::vector<std::string>{"hello"});
            check(engine.takeCommittedFinal().empty());
        };
        check(engine.initialize(config));
        speak();
        check(engine.getStreamingLanguage().empty() && languageChecks == 0);
        config.checkWhisperLanguage = true;
        check(engine.initialize(config));
        check(engine.getStreamingLanguage().empty());
        speak();
        check(engine.getStreamingLanguage() == "ja" && languageChecks == 1);
        check(engine.getDetectedLanguage() == "en");
        speak();
        check(engine.resetChecked());
        speak();
        check(languageChecks == 1);
        japaneseProbability = 0.89f;
        check(engine.initialize(config));
        check(engine.getStreamingLanguage().empty());
        speak();
        speak();
        check(engine.getStreamingLanguage().empty() && languageChecks == 2);
        japaneseProbability = -1;
        check(engine.initialize(config));
        speak();
        speak();
        try { engine.getStreamingLanguage(); check(false); }
        catch (const std::runtime_error& e) { check(std::string(e.what()).find("-6") != std::string::npos); }
        check(languageChecks == 3);
        config.language = "auto";
        check(engine.initialize(config));
        check(engine.getStreamingLanguage().empty());
        speak();
        check(engine.getStreamingLanguage() == "en" && languageChecks == 3);
        check(engine.resetChecked());
        check(engine.getStreamingLanguage().empty());
        // A bad hint can suppress the entire transcript. The observation
        // must still be readable independently of the committed-text queue.
        japaneseProbability = 0.90f;
        config.language = "en";
        check(engine.initialize(config));
        std::vector<float> audio = tone(1000);
        append(audio, tone(600, 0.0f));
        queueUtterance({});
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        check(parseTranscript(engine.finalize()).text.empty());
        check(engine.takeCommittedFinal().empty());
        check(engine.getStreamingLanguage() == "ja" && languageChecks == 4);
    }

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

    // 5. Pause-commit VAD: 20 ms energy frames close utterances after a
    //    400 ms pause with 200 ms pre-roll / 200 ms post-context. Verified
    //    windows are [0,1200), [1300,2700), [3200,4200) ms.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        std::vector<float> audio;
        append(audio, tone(200, 0.0f));
        append(audio, tone(800));
        append(audio, tone(500, 0.0f));
        append(audio, tone(1000));
        append(audio, tone(900, 0.0f));
        append(audio, tone(600));
        append(audio, tone(500, 0.0f));
        queueUtterance({{0, 80, "first phrase"}, {90, 150, "clamped tail"}});
        queueUtterance({{0, 70, "second phrase"}});
        queueUtterance({{5, 95, "third phrase"}});
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 3);
        check(finals.size() == 3);
        if (finals.size() == 3) {
            check(finals[0] == "first phrase clamped tail");
            check(finals[1] == "second phrase");
            check(finals[2] == "third phrase");
        }
        check(waitForKind(CallRecord::Utterance, 3));
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1200 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1400 / 1000);
        check(nthCall(CallRecord::Utterance, 2).nSamples == 16000 * 1000 / 1000);
        check(nthCall(CallRecord::Utterance, 0).audioCtx == 512);
        check(nthCall(CallRecord::Utterance, 0).noContext);
        check(nthCall(CallRecord::Utterance, 0).maxTokens == 0);
        check(!nthCall(CallRecord::Utterance, 0).tokenTimestamps);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "first phrase clamped tail second phrase third phrase");
        check(parsed.segments.size() == 4);
        if (parsed.segments.size() == 4) {
            const int64_t expectedStart[] = {0, 900, 1300, 3250};
            const int64_t expectedEnd[] = {800, 1200, 2000, 4150};
            const char* expectedText[] = {
                "first phrase", "clamped tail", "second phrase", "third phrase"
            };
            for (size_t i = 0; i < 4; ++i) {
                check(parsed.segments[i].startMs == expectedStart[i]);
                check(parsed.segments[i].endMs == expectedEnd[i]);
                check(parsed.segments[i].text == expectedText[i]);
            }
        }
        check(countCalls(CallRecord::Utterance) == 3);
        check(engine.takeCommittedFinal().empty());
        check(waitForPartial(engine, ""));
        engine.release();
    }

    // 6. 0.3 s gaps do not split speech; 0.5 s and 0.9 s pauses both commit.
    //    Gaps: 300 ms (no split), 500 ms (split), 900 ms (split).
    //    Windows: [0,1900), [2000,3000), [3500,4500) ms.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        std::vector<float> audio;
        append(audio, tone(200, 0.0f));
        append(audio, tone(600));
        append(audio, tone(300, 0.0f));
        append(audio, tone(600));
        append(audio, tone(500, 0.0f));
        append(audio, tone(600));
        append(audio, tone(900, 0.0f));
        append(audio, tone(600));
        append(audio, tone(500, 0.0f));
        queueUtterance({{0, 150, "merged pair"}});
        queueUtterance({{0, 80, "after half"}});
        queueUtterance({{0, 80, "after long"}});
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 3);
        check(finals.size() == 3);
        if (finals.size() == 3) {
            check(finals[0] == "merged pair");
            check(finals[1] == "after half");
            check(finals[2] == "after long");
        }
        check(waitForKind(CallRecord::Utterance, 3));
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1900 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1000 / 1000);
        check(nthCall(CallRecord::Utterance, 2).nSamples == 16000 * 1000 / 1000);
        check(countCalls(CallRecord::Utterance) == 3);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "merged pair after half after long");
        check(parsed.segments.size() == 3);
        if (parsed.segments.size() == 3) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 1500);
            check(parsed.segments[1].startMs == 2000);
            check(parsed.segments[1].endMs == 2800);
            check(parsed.segments[2].startMs == 3500);
            check(parsed.segments[2].endMs == 4300);
        }
        check(countCalls(CallRecord::Utterance) == 3);
        engine.release();
    }

    // 7. Live partials preview the open utterance (no context carryover) and
    //    are cleared when the completed utterance commits.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        // Pause-mode partials set no_context=true (classified as Promote by
        // the stub's parameter mapping).
        queuePromote({{0, 60, "live preview"}});
        queueUtterance({{0, 100, "committed preview"}});
        std::vector<float> audio;
        append(audio, tone(200, 0.0f));
        append(audio, tone(1200));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        check(waitForKind(CallRecord::Promote, 1));
        check(waitForPartial(engine, "live preview"));
        const auto partialCall = nthCall(CallRecord::Promote, 0);
        check(partialCall.nSamples <= 16000 * 6); // partial tail is capped
        check(partialCall.noContext);
        const auto pauseAudio = tone(400, 0.0f);
        check(engine.pushAudioFloat(pauseAudio.data(), pauseAudio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "committed preview");
        check(waitForPartial(engine, ""));
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "committed preview");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 1000);
        }
        check(countCalls(CallRecord::Utterance) == 1);
        check(countCalls(CallRecord::Promote) == 1);
        engine.release();
    }

    // 8. Silence/noise below the threshold performs no inference, and an
    //    empty pause-mode finalize never serializes stale batch segments.
    {
        resetStub();
        queueBatch({{0, 300, "stale batch"}});
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        const std::vector<float> oneSecond(16000, 0.1f);
        check(engine.transcribeBatchFloat(oneSecond.data(), oneSecond.size(), 16000)
            .find("stale batch") != std::string::npos);
        check(countCalls(CallRecord::Batch) == 1);
        const auto quiet = tone(2000, 0.005f); // -46 dB RMS, below -40 dB gate
        check(engine.pushAudioFloat(quiet.data(), quiet.size(), 16000) == 0);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text.empty());
        check(parsed.segments.empty());
        check(countCalls(CallRecord::Batch) == 1);
        check(countCalls(CallRecord::Utterance) == 0);
        check(countCalls(CallRecord::Partial) == 0);
        check(countCalls(CallRecord::Promote) == 0);
        check(engine.takeCommittedFinal().empty());
        engine.release();
    }

    // 9. Continuous speech beyond 30 s without a pause is forced closed at
    //    the default 8 s max window with 200 ms pre-roll overlap; finalize
    //    flushes the remaining tail. Window boundaries: [0,8000),
    //    [7800,15800), [15600,23600) ms, finalize tail [23400,31000) ms.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 100, "first"}, {780, 800, "first tail"}});
        queueUtterance({{0, 20, "duplicate tail"}, {100, 300, "second"}});
        queueUtterance({{0, 100, "third"}});
        queueUtterance({{0, 100, "fourth"}});
        const auto speech = tone(31000);
        check(engine.pushAudioFloat(speech.data(), speech.size(), 16000) == 0);
        check(waitForKind(CallRecord::Utterance, 3));
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "first first tail second third fourth");
        check(parsed.segments.size() == 5);
        if (parsed.segments.size() == 5) {
            const int64_t expectedStart[] = {0, 7800, 8800, 15600, 23400};
            const int64_t expectedEnd[] = {1000, 8000, 10800, 16600, 24400};
            const char* expectedText[] = {"first", "first tail", "second", "third", "fourth"};
            for (size_t i = 0; i < 5; ++i) {
                check(parsed.segments[i].startMs == expectedStart[i]);
                check(parsed.segments[i].endMs == expectedEnd[i]);
                check(parsed.segments[i].text == expectedText[i]);
            }
        }
        check(countCalls(CallRecord::Utterance) == 4);
        const int expectedSamples[] = {
            16000 * 8, 16000 * 8, 16000 * 8, 16000 * 7600 / 1000};
        for (size_t i = 0; i < 4; ++i) {
            const auto call = nthCall(CallRecord::Utterance, i);
            check(call.nSamples == expectedSamples[i]);
            check(call.audioCtx == 512);
            check(call.noContext);
            check(call.maxTokens == 0);
            check(!call.tokenTimestamps);
        }
        // Each live commit plus the flushed tail is queued exactly once.
        check(engine.takeCommittedFinal() == "first first tail");
        check(engine.takeCommittedFinal() == "second");
        check(engine.takeCommittedFinal() == "third");
        check(engine.takeCommittedFinal() == "fourth");
        check(engine.takeCommittedFinal().empty());
        const auto again = parseTranscript(engine.finalize());
        check(again.text == "first first tail second third fourth");
        check(again.segments.size() == 5);
        check(engine.takeCommittedFinal().empty());
        check(countCalls(CallRecord::Utterance) == 4);
        check(engine.getLastError().empty());
        engine.release();
    }

    // 10. No-pause audio beyond the bounded pending queue fails visibly and
    //     never commits a silently truncated/hallucinated utterance.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        const auto tooLong = tone(61000);
        check(engine.pushAudioFloat(tooLong.data(), tooLong.size(), 16000) == -1);
        check(engine.getLastError().find("without a VAD pause") != std::string::npos);
        check(engine.getLastError().find("refusing to truncate") != std::string::npos);
        check(countCalls(CallRecord::Utterance) == 0);
        check(engine.takeCommittedFinal().empty());
        engine.release();
    }

    // 11. Post-finalize pushes continue the session timeline in pause mode.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 50, "one"}});
        queueUtterance({{0, 50, "two"}});
        std::vector<float> audio;
        append(audio, tone(100, 0.0f));
        append(audio, tone(800));
        append(audio, tone(500, 0.0f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "one");
        auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "one");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 500);
        }
        check(countCalls(CallRecord::Utterance) == 1);
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "two");
        parsed = parseTranscript(engine.finalize());
        check(parsed.text == "one two");
        check(parsed.segments.size() == 2);
        if (parsed.segments.size() == 2) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 500);
            check(parsed.segments[1].startMs == 1400);
            check(parsed.segments[1].endMs == 1900);
        }
        check(countCalls(CallRecord::Utterance) == 2);
        engine.release();
    }

    // 12. An utterance commit that fails with the shortened encoder context
    //     retries once with the full 30 s context before surfacing any error
    //     (NPU's greedy-only runtime can reject a short-context window even
    //     when the same clip decodes correctly in batch).
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "retry recovered"}});
        failNextUtterance();
        std::vector<float> audio;
        append(audio, tone(200, 0.0f));
        append(audio, tone(800));
        append(audio, tone(500, 0.0f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "retry recovered");
        check(waitForKind(CallRecord::Utterance, 2));
        check(countCalls(CallRecord::Utterance) == 2);
        const auto first = nthCall(CallRecord::Utterance, 0);
        const auto retry = nthCall(CallRecord::Utterance, 1);
        check(first.audioCtx == 512);
        check(retry.audioCtx == 0);
        check(first.nSamples == retry.nSamples);
        check(retry.noContext);
        check(retry.maxTokens == 0);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "retry recovered");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 800);
        }
        check(engine.getLastError().empty());
        check(countCalls(CallRecord::Utterance) == 2);
        engine.release();
    }

    // 13. Quiet fixture (tone 0.1 speech + digital-zero silence) still splits
    //     on 400 ms pauses with the new -45 dB default and adaptive floor.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "quiet one"}});
        queueUtterance({{0, 80, "quiet two"}});
        std::vector<float> audio;
        append(audio, tone(200, 0.0f));
        append(audio, tone(800));
        append(audio, tone(500, 0.0f));
        append(audio, tone(800));
        append(audio, tone(500, 0.0f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 2);
        check(finals.size() == 2);
        if (finals.size() == 2) {
            check(finals[0] == "quiet one");
            check(finals[1] == "quiet two");
        }
        check(waitForKind(CallRecord::Utterance, 2));
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1200 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1200 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "quiet one quiet two");
        check(parsed.segments.size() == 2);
        if (parsed.segments.size() == 2) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 800);
            check(parsed.segments[1].startMs == 1300);
            check(parsed.segments[1].endMs == 2100);
        }
        check(engine.getLastError().empty());
        engine.release();
    }

    // 14. Noisy fixture: speech tone 0.1 with -40 dB (0.01) noise in pauses.
    //     A fixed -45 dB threshold would treat the noise as speech; the
    //     adaptive floor lifts the effective threshold to ~-34 dB so the
    //     400 ms pauses are still detected and committed.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "noisy one"}});
        queueUtterance({{0, 80, "noisy two"}});
        std::vector<float> audio;
        append(audio, tone(400, 0.01f)); // noise-only lead-in calibrates floor
        append(audio, tone(800, 0.1f));
        append(audio, tone(500, 0.01f));
        append(audio, tone(800, 0.1f));
        append(audio, tone(500, 0.01f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 2);
        check(finals.size() == 2);
        if (finals.size() == 2) {
            check(finals[0] == "noisy one");
            check(finals[1] == "noisy two");
        }
        check(waitForKind(CallRecord::Utterance, 2));
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1200 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1200 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "noisy one noisy two");
        check(parsed.segments.size() == 2);
        if (parsed.segments.size() == 2) {
            check(parsed.segments[0].startMs == 200);
            check(parsed.segments[0].endMs == 1000);
            check(parsed.segments[1].startMs == 1500);
            check(parsed.segments[1].endMs == 2300);
        }
        check(engine.getLastError().empty());
        engine.release();
    }

    // 15. Constant loud noise alone (no speech) raises the floor above itself
    //     and never opens an utterance or commits anything.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        const auto noise = tone(12000, 0.02f); // ~-34 dB, above the -45 floor
        check(engine.pushAudioFloat(noise.data(), noise.size(), 16000) == 0);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text.empty());
        check(parsed.segments.empty());
        check(countCalls(CallRecord::Utterance) == 0);
        check(countCalls(CallRecord::Promote) == 0);
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    // 16. A floor change (loud noise lead-in lifts the floor, then continuous
    //     speech just above the raised threshold) does not split mid-speech;
    //     the single utterance closes only at the following pause.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "steady speech"}});
        std::vector<float> audio;
        append(audio, tone(800, 0.03f));  // ~-30.5 dB noise: floor adapts upward
        append(audio, tone(2500, 0.08f)); // ~-21.9 dB continuous speech
        append(audio, tone(500, 0.03f));  // noisy pause
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "steady speech");
        check(waitForKind(CallRecord::Utterance, 1));
        check(countCalls(CallRecord::Utterance) == 1);
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 2900 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "steady speech");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 600);
            check(parsed.segments[0].endMs == 1400);
        }
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    // 17. Custom maxSegmentLengthMs (2000 ms) forces commits at ~2 s and
    //     finalize flushes the tail; windows [0,2000), [1800,3800),
    //     tail [3600,5000) ms.
    {
        resetStub();
        auto cfg = model.pauseConfig();
        cfg.maxSegmentLengthMs = 2000;
        stt::WhisperEngine engine;
        check(engine.initialize(cfg));
        queueUtterance({{0, 100, "custom one"}});
        queueUtterance({{0, 100, "custom two"}});
        queueUtterance({{0, 100, "custom three"}});
        const auto speech = tone(5000);
        check(engine.pushAudioFloat(speech.data(), speech.size(), 16000) == 0);
        check(waitForKind(CallRecord::Utterance, 2));
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "custom one custom two custom three");
        check(parsed.segments.size() == 3);
        if (parsed.segments.size() == 3) {
            const int64_t expectedStart[] = {0, 1800, 3600};
            const int64_t expectedEnd[] = {1000, 2800, 4600};
            for (size_t i = 0; i < 3; ++i) {
                check(parsed.segments[i].startMs == expectedStart[i]);
                check(parsed.segments[i].endMs == expectedEnd[i]);
            }
        }
        check(countCalls(CallRecord::Utterance) == 3);
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 2000 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 2000 / 1000);
        check(nthCall(CallRecord::Utterance, 2).nSamples == 16000 * 1400 / 1000);
        check(engine.takeCommittedFinal() == "custom one");
        check(engine.takeCommittedFinal() == "custom two");
        check(engine.takeCommittedFinal() == "custom three");
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    // 18. Configured pause (vadPauseMs = 600) is respected: 500 ms gaps do
    //     not split, 700 ms gaps do, and pause closes before the 8 s window.
    {
        resetStub();
        auto cfg = model.pauseConfig();
        cfg.vadPauseMs = 600;
        stt::WhisperEngine engine;
        check(engine.initialize(cfg));
        queueUtterance({{0, 100, "pause one"}});
        queueUtterance({{0, 100, "pause two"}});
        std::vector<float> audio;
        append(audio, tone(600));
        append(audio, tone(500, 0.0f)); // 500 ms < 600 ms: no split
        append(audio, tone(600));
        append(audio, tone(700, 0.0f)); // 700 ms >= 600 ms: split
        append(audio, tone(600));
        append(audio, tone(700, 0.0f)); // close the second utterance
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 2);
        check(finals.size() == 2);
        if (finals.size() == 2) {
            check(finals[0] == "pause one");
            check(finals[1] == "pause two");
        }
        check(waitForKind(CallRecord::Utterance, 2));
        check(countCalls(CallRecord::Utterance) == 2);
        // First utterance: speech [0,1700], +200 ms post => 1900 ms.
        // Second: pre-roll 200 ms before 2400 => [2200,3200) => 1000 ms.
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1900 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1000 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "pause one pause two");
        check(parsed.segments.size() == 2);
        if (parsed.segments.size() == 2) {
            check(parsed.segments[0].startMs == 0);
            check(parsed.segments[0].endMs == 1000);
            check(parsed.segments[1].startMs == 2200);
            check(parsed.segments[1].endMs == 3200);
        }
        check(engine.getLastError().empty());
        engine.release();
    }

    // 19. 62 s of continuous speech delivered in 50 ms frames commits at the
    //     max window and never hits the 60 s pending-queue failure guard.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        const char* parts[] = {
            "part 1", "part 2", "part 3", "part 4",
            "part 5", "part 6", "part 7", "part 8"};
        for (const char* part : parts) {
            queueUtterance({{0, 100, part}});
        }
        const auto frameAudio = tone(50);
        int nextForcedEndMs = 8000;
        size_t expectedUtterances = 0;
        for (int i = 0; i < 62 * 20; ++i) {
            check(engine.pushAudioFloat(frameAudio.data(), frameAudio.size(), 16000) == 0);
            const int elapsedMs = (i + 1) * 50;
            if (elapsedMs >= nextForcedEndMs) {
                ++expectedUtterances;
                check(waitForKind(CallRecord::Utterance, expectedUtterances));
                nextForcedEndMs += 7800;
            }
        }
        check(expectedUtterances == 7);
        check(engine.getLastError().empty());
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "part 1 part 2 part 3 part 4 part 5 part 6 part 7 part 8");
        check(parsed.segments.size() == 8);
        if (parsed.segments.size() == 8) {
            int64_t previousStart = -1;
            for (const auto& seg : parsed.segments) {
                check(seg.startMs >= previousStart);
                check(seg.endMs <= 62000);
                previousStart = seg.startMs;
            }
            check(parsed.segments.front().startMs == 0);
            check(parsed.segments.back().startMs == 54600);
        }
        check(countCalls(CallRecord::Utterance) == 8);
        check(nthCall(CallRecord::Utterance, 7).nSamples == 16000 * 7400 / 1000);
        for (const char* part : parts) {
            check(engine.takeCommittedFinal() == part);
        }
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    // 20. Quiet-speech frame statistics: frames in [-45, -25] dB during
    //     speech must not raise the calibrated floor. Ambient -46 dB lead-in
    //     calibrates threshold to -40 dB; alternating quiet syllables and a
    //     continuous 600 ms -35 dB stretch stay above it, so only the real
    //     500 ms digital-silence pause closes the utterance. A floor that
    //     chased active quiet speech would drift to the -25 dB ceiling and
    //     cut the 600 ms stretch into a false pause.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "quiet speech"}});
        const float ambient = 0.0050118723f; // -46 dB
        const float below = 0.0070794578f;   // -43 dB
        const float mid = 0.0223872114f;     // -33 dB
        const float low = 0.0125892541f;     // -38 dB
        const float raised = 0.0398107171f;  // -28 dB
        const float quiet = 0.0177827941f;   // -35 dB
        std::vector<float> audio;
        append(audio, tone(400, ambient));
        append(audio, tone(100, 0.1f));      // opens the utterance at 400 ms
        for (int i = 0; i < 9; ++i) {
            append(audio, tone(40, below));
            append(audio, tone(40, mid));
            append(audio, tone(40, low));
            append(audio, tone(40, raised));
        }
        append(audio, tone(600, quiet));
        append(audio, tone(500, 0.0f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "quiet speech");
        check(waitForKind(CallRecord::Utterance, 1));
        check(countCalls(CallRecord::Utterance) == 1);
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 2540 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "quiet speech");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 200);
            check(parsed.segments[0].endMs == 1000);
        }
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    // 21. Noisy lead-in shorter than the 500 ms calibration window still
    //     calibrates from its first 300 ms of noise (-40 dB), so -28 dB quiet
    //     speech stays active and the -40 dB pauses split at 400 ms. This also
    //     exercises quiet-speech frames inside [-45, -25] dB without drifting
    //     the floor: two utterances, no max-window or false-pause events.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 80, "noisy quiet one"}});
        queueUtterance({{0, 80, "noisy quiet two"}});
        std::vector<float> audio;
        append(audio, tone(300, 0.01f)); // -40 dB noise lead-in
        append(audio, tone(500, 0.1f));
        append(audio, tone(400, 0.0398107171f)); // -28 dB quiet speech
        append(audio, tone(100, 0.1f));
        append(audio, tone(500, 0.01f));
        append(audio, tone(800, 0.1f));
        append(audio, tone(500, 0.01f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 2);
        check(finals.size() == 2);
        if (finals.size() == 2) {
            check(finals[0] == "noisy quiet one");
            check(finals[1] == "noisy quiet two");
        }
        check(waitForKind(CallRecord::Utterance, 2));
        check(countCalls(CallRecord::Utterance) == 2);
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 1400 / 1000);
        check(nthCall(CallRecord::Utterance, 1).nSamples == 16000 * 1200 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "noisy quiet one noisy quiet two");
        check(parsed.segments.size() == 2);
        if (parsed.segments.size() == 2) {
            check(parsed.segments[0].startMs == 100);
            check(parsed.segments[0].endMs == 900);
            check(parsed.segments[1].startMs == 1600);
            check(parsed.segments[1].endMs == 2400);
        }
        check(engine.getLastError().empty());
        engine.release();
    }

    // 22. Dual-threshold onset lookback: a quiet leading frame within 0.5 dB
    //     of the -40 dB sustain threshold pulls the utterance start back to
    //     its pre-roll once loud speech confirms the onset within 200 ms.
    //     Without lookback the window would start at 480 ms instead of 400 ms;
    //     the soft frame is also inside [-45, -25] dB and must not move floor.
    {
        resetStub();
        stt::WhisperEngine engine;
        check(engine.initialize(model.pauseConfig()));
        queueUtterance({{0, 50, "soft onset"}});
        std::vector<float> audio;
        append(audio, tone(600, 0.0050118723f)); // -46 dB ambient, calibrates
        append(audio, tone(80, 0.0096604864f));  // -40.3 dB soft onset frame
        append(audio, tone(200, 0.1f));
        append(audio, tone(500, 0.0f));
        check(engine.pushAudioFloat(audio.data(), audio.size(), 16000) == 0);
        const auto finals = collectCommitted(engine, 1);
        check(finals.size() == 1);
        if (finals.size() == 1) check(finals[0] == "soft onset");
        check(waitForKind(CallRecord::Utterance, 1));
        check(countCalls(CallRecord::Utterance) == 1);
        check(nthCall(CallRecord::Utterance, 0).nSamples == 16000 * 680 / 1000);
        const auto parsed = parseTranscript(engine.finalize());
        check(parsed.text == "soft onset");
        check(parsed.segments.size() == 1);
        if (parsed.segments.size() == 1) {
            check(parsed.segments[0].startMs == 400);
            check(parsed.segments[0].endMs == 900);
        }
        check(engine.takeCommittedFinal().empty());
        check(engine.getLastError().empty());
        engine.release();
    }

    std::cout << "whisper_streaming_test: " << checks << " checks PASS\n";
}
