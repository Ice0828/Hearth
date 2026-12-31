#include "whisper_engine.h"
#include "whisper_error_text.h"
#include "logging.h"
#include "error_codes.h"
#include "audio_utils.h"
#include "json_utils.h"
#include "ring_buffer.h"
#include "audio_gate.h"
#include "buffer_pool.h"
#include "lifecycle_gate.h"
#include "scoped_timer.h"
#include "verified_model_file.h"
#include "cancel_token.h"
#include "pipe_progress.h"
#include "utf8_utils.h"
#include "inference_stop_signal.h"

#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif

// Only include whisper headers if enabled via CMake
#if defined(WHISPER_AVAILABLE) && WHISPER_AVAILABLE
#include "whisper.h"
#include "whisper_runtime.h"
#endif

namespace stt {

    constexpr int WHISPER_RATE = 16000;
    constexpr int DEFAULT_CHUNK_MS = 30000;
    constexpr int DEFAULT_OVERLAP_MS = 1000;

#if defined(WHISPER_AVAILABLE) && WHISPER_AVAILABLE

    namespace {
        // JNI calls may arrive on different dispatcher workers, so scratch is
        // per-thread rather than shared by an engine. It grows to the largest
        // observed streaming chunk and performs no further hot-path allocation.
        thread_local std::vector<float> t_pcmFloatScratch;
        thread_local std::string t_lastCoreError;

        void resizeScratch(std::vector<float>& scratch, std::size_t size) {
            if (scratch.size() < size) scratch.resize(size);
        }

        void clearCoreError() {
            t_lastCoreError.clear();
        }

        std::string coreErrorText() {
            std::string text = t_lastCoreError;
            for (char& c : text) {
                if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            }
            const auto first = text.find_first_not_of(' ');
            if (first == std::string::npos) return {};
            const auto last = text.find_last_not_of(' ');
            text = text.substr(first, last - first + 1);
            if (text.size() > 512) {
                text.resize(512);
                text += "...";
            }
            return text;
        }

        std::string trimAccelerationValue(const std::string& value) {
            const auto first = value.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) return {};
            const auto last = value.find_last_not_of(" \t\r\n");
            std::string out = value.substr(first, last - first + 1);
            for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return out;
        }

        std::string canonicalAcceleration(const std::string& raw) {
            const std::string value = trimAccelerationValue(raw);
            if (value == "auto") return "auto";
            if (value == "cpu" || value == "force-cpu") return "cpu";
            if (value == "vulkan" || value == "force-vulkan") return "vulkan";
            if (value == "npu" || value == "hexagon" || value == "force-npu" || value == "force-hexagon") return "npu";
            return {};
        }

        // ---------------------------------------------------------------------
        // Partial-preview repetition guard. Only the live preview
        // (publishedPartial) passes through here: the utteranceCommit /
        // promote / finalize decoders produce the final transcript and must
        // stay byte-identical. Whisper's greedy streaming decoder can fall
        // into a repetition loop on a noisy or silent tail ("Thank you.
        // Thank you. Thank you." or a repeated CJK character run); trimming the
        // loop keeps the overlay from flashing it until the next window or
        // the committed final replaces the preview.
        // ---------------------------------------------------------------------
        size_t utf8CodepointLength(unsigned char lead) {
            if ((lead & 0x80) == 0) return 1;
            if ((lead & 0xE0) == 0xC0) return 2;
            if ((lead & 0xF0) == 0xE0) return 3;
            if ((lead & 0xF8) == 0xF0) return 4;
            return 1;
        }

        uint32_t utf8Decode(const std::string& text, size_t pos, size_t len) {
            const unsigned char lead = static_cast<unsigned char>(text[pos]);
            if (len == 1) return lead;
            uint32_t cp = (len == 2) ? (lead & 0x1F) : (len == 3) ? (lead & 0x0F) : (lead & 0x07);
            for (size_t k = 1; k < len && pos + k < text.size(); ++k) {
                cp = (cp << 6) | (static_cast<unsigned char>(text[pos + k]) & 0x3F);
            }
            return cp;
        }

        bool isCjkCodepoint(uint32_t cp) {
            return (cp >= 0x3000 && cp <= 0x30FF) ||   // CJK punctuation, kana
                   (cp >= 0x3400 && cp <= 0x9FFF) ||   // CJK extension A + unified
                   (cp >= 0xF900 && cp <= 0xFAFF) ||   // compatibility ideographs
                   (cp >= 0xFF00 && cp <= 0xFFEF);     // fullwidth forms
        }

        // One token per CJK character (no spaces between words), one token per
        // word for space-delimited scripts. Punctuation separates tokens.
        void tokenizePreview(const std::string& text,
                             std::vector<std::string>& tokens,
                             std::vector<size_t>& offsets) {
            size_t i = 0;
            while (i < text.size()) {
                const unsigned char lead = static_cast<unsigned char>(text[i]);
                const size_t len = std::min(utf8CodepointLength(lead), text.size() - i);
                const uint32_t cp = utf8Decode(text, i, len);
                if (lead < 0x80 && !std::isalnum(lead)) { ++i; continue; }
                if (isCjkCodepoint(cp)) {
                    tokens.push_back(text.substr(i, len));
                    offsets.push_back(i);
                    i += len;
                    continue;
                }
                const size_t start = i;
                std::string token;
                while (i < text.size()) {
                    const unsigned char b = static_cast<unsigned char>(text[i]);
                    if (b < 0x80) {
                        if (!std::isalnum(b)) break;
                        token.push_back(static_cast<char>(std::tolower(b)));
                        ++i;
                        continue;
                    }
                    const size_t next = std::min(utf8CodepointLength(b), text.size() - i);
                    const uint32_t nextCp = utf8Decode(text, i, next);
                    if (isCjkCodepoint(nextCp)) break;
                    token.append(text, i, next);
                    i += next;
                }
                tokens.push_back(std::move(token));
                offsets.push_back(start);
            }
        }

        // Token index where a repetition loop begins, or npos when the text
        // does not loop. A period of one token needs four repeats; longer
        // units need three ("Thank you. Thank you. Thank you." loops, "no no"
        // and "very very good" do not).
        size_t previewLoopStart(const std::vector<std::string>& tokens) {
            const size_t n = tokens.size();
            size_t earliest = std::string::npos;
            for (size_t period = 1; period <= 8 && period * 3 <= n; ++period) {
                const size_t minRepeats = period == 1 ? 4 : 3;
                size_t run = 0;
                for (size_t i = period; i < n; ++i) {
                    if (tokens[i] == tokens[i - period]) {
                        ++run;
                        const size_t repeats = 1 + run / period;
                        if (repeats >= minRepeats) {
                            const size_t runFirst = i - run + 1;
                            const size_t unitStart = runFirst >= period ? runFirst - period : 0;
                            earliest = std::min(earliest, unitStart);
                        }
                    } else {
                        run = 0;
                    }
                }
            }
            return earliest;
        }

        // Returns the safe non-looping prefix of a partial preview, or an empty
        // string when the whole preview is a loop (the caller then withholds
        // it and keeps the previous preview).
        std::string cleanPartialPreview(const std::string& text) {
            if (text.empty()) return text;
            std::vector<std::string> tokens;
            std::vector<size_t> offsets;
            tokenizePreview(text, tokens, offsets);
            const size_t loopToken = previewLoopStart(tokens);
            if (loopToken == std::string::npos || loopToken >= offsets.size()) return text;
            std::string prefix = text.substr(0, offsets[loopToken]);
            while (!prefix.empty() && std::isspace(static_cast<unsigned char>(prefix.back()))) {
                prefix.pop_back();
            }
            if (prefix.size() < 3) {
                LOG_W(TAG_WHISPER,
                      "Withheld looping partial preview: %zu bytes dropped",
                      text.size());
                return {};
            }
            LOG_W(TAG_WHISPER,
                  "Trimmed looping partial preview: kept %zu of %zu bytes",
                  prefix.size(), text.size());
            return prefix;
        }

        // Test-only force switch: HEARTH_WHISPER_ACCELERATION (native/bench)
        // or Android debug.hearth.whisper_acceleration property:
        // auto | npu | force-npu | vulkan | force-vulkan | cpu | force-cpu.
        std::string accelerationOverride() {
            if (const char* env = std::getenv("HEARTH_WHISPER_ACCELERATION")) {
                std::string value = trimAccelerationValue(env);
                if (!value.empty()) return value;
            }
#if defined(__ANDROID__)
            char property[PROP_VALUE_MAX] = {};
            const int length = __system_property_get("debug.hearth.whisper_acceleration", property);
            if (length > 0) {
                std::string value = trimAccelerationValue(std::string(property, static_cast<std::size_t>(length)));
                if (!value.empty()) return value;
            }
#endif
            return {};
        }

        const char* accelerationDisplay(const std::string& id) {
            if (id == "npu") return "Hexagon NPU";
            if (id == "vulkan") return "Vulkan";
            if (id == "auto") return "Auto";
            return "CPU";
        }
    }

    void whisper_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
        (void)user_data;
        if (level == GGML_LOG_LEVEL_ERROR) {
            if (text) {
                if (t_lastCoreError.size() < 4096) t_lastCoreError.append(text);
                LOG_E(TAG_WHISPER, "CORE: %s", text);
            }
        } else if (level == GGML_LOG_LEVEL_WARN) LOG_W(TAG_WHISPER, "CORE: %s", text);
#ifdef VERBOSE_LOGGING
        else LOG_D(TAG_WHISPER, "CORE: %s", text);
#endif
    }

    struct WhisperEngine::Impl {
        whisper_context* ctx = nullptr;
        const HearthWhisperApi* api = &WhisperRuntime::cpu();
        std::string runtimeDescription;
        EngineConfig config;
        std::atomic<bool> initialized{false};
        // Acceleration mode and fallback chain. "auto" tries NPU -> Vulkan ->
        // CPU; explicit values keep their old force semantics.
        std::string accelerationMode;
        std::vector<std::string> candidateChain;
        std::size_t activeCandidate = 0;
        std::string activeAcceleration;
        bool backendExhausted = false;
        std::string lastError;
        // Async decode failures belong to this stream, not the worker's
        // thread-local error store. Keep them until an explicit reset so a
        // failed decode can never be mistaken for a legitimate silent window.
        std::string inferenceFailure;
        mutable std::mutex errorMutex;

        // The lifecycle gate owns admission and draining; the operation mutex
        // serializes whisper_context and streaming-state access.
        mutable concurrency::LifecycleGate lifecycle;
        mutable std::mutex operationMutex;
        std::mutex transitionMutex;

        // Audio buffer - using ring buffer for O(1) operations
        AudioRingBuffer buffer;

        // Voice Activity Detection - skip silent segments
        AudioGate audioGate;
        bool vadEnabled = true;
        int silentFramesSkipped = 0;

        // Segments from last finalize() call (NOT accumulated during streaming)
        std::vector<TranscriptSegment> segments;
        std::string detectedLang;
        int64_t totalSamples = 0;

        // Streaming accumulation. The background worker promotes audio regions
        // with partial=true (which deliberately do not append to `segments`).
        // Promoted segments are captured separately with timestamps shifted
        // onto the session timeline so finalize() returns the complete
        // transcript.
        std::vector<TranscriptSegment> streamedSegments;
        int64_t streamedBaseSamples = 0;
        // End (in source-clock samples) of the last push the VAD marked active,
        // and the end of the last window a promote/finalize actually decoded.
        // Silence draining may only discard audio after every voiced sample has
        // been decoded; otherwise a promote at utterance end could drop voiced
        // audio still pending (or loop forever on the retained overlap).
        int64_t voicedSamples = 0;
        int64_t promotedThroughSamples = 0;

        // ---------------------------------------------------------------------
        // VAD pause-commit streaming (enableVad + STREAMING).
        //
        // Instead of promoting fixed hard-cut windows, 20 ms energy frames
        // segment speech into utterances. A natural pause (>= vadPauseMs below
        // the effective adaptive threshold) closes the current utterance with a
        // 200 ms pre-roll and 200 ms trailing context; the worker decodes the
        // complete utterance once and appends its clamped, offset segments to
        // the session timeline. Continuous speech without a pause is forced
        // closed at maxWindowMs (EngineConfig::maxSegmentLengthMs, clamped to
        // [1000, 15000] ms) so a single utterance can never grow to the 60 s
        // pending-queue failure guard. The guard remains as a true decoder-stall
        // failure path. Pause still wins whenever it arrives before the window.
        // ---------------------------------------------------------------------
        static constexpr int kVadFrameSamples = 320; // 20 ms at 16 kHz
        static constexpr int kVadPreRollMs = 200;
        static constexpr int kVadPostContextMs = 200;
        static constexpr size_t kMaxFinalNotices = 64;
        // Pause-commit forced window clamp and defaults. EngineConfig carries
        // the serialized values; these bounds keep direct/native callers sane.
        static constexpr int kMinMaxWindowMs = 1000;
        static constexpr int kMaxMaxWindowMs = 15000;
        static constexpr int kDefaultMaxWindowMs = 8000;
        static constexpr int kMinVadPauseMs = 100;
        static constexpr int kMaxVadPauseMs = 10000;
        static constexpr int kDefaultVadPauseMs = 400;
        // Adaptive noise floor: effective threshold = max(config threshold,
        // floor + margin), clamped to [-50, -25] dB. The floor is calibrated
        // from the opening ambient frames (without letting speech pollute the
        // estimate, rounded up to a whole dB), and is held steady during
        // utterances, so quiet-speech frames in [-45, -25] dB can never pull
        // the pause threshold upward. Only a sustained quiet stretch may raise
        // the floor later.
        static constexpr float kNoiseFloorMarginDb = 6.0f;
        static constexpr float kMinEffectiveThresholdDb = -50.0f;
        static constexpr float kMaxEffectiveThresholdDb = -25.0f;
        static constexpr int kNoiseCalibrationFrames = 25; // 500 ms max
        static constexpr int kMinNoiseCalibrationFrames = 10; // 200 ms evidence
        static constexpr float kNoiseCalibrationIgnoreDb = -70.0f;
        static constexpr int kSustainedQuietFrames = 75; // 1.5 s
        static constexpr float kSustainedQuietRiseDb = 0.5f;
        static constexpr float kOnsetLookbackDb = 0.5f;
        static constexpr int kOnsetLookbackFrames = 10; // 200 ms
        int vadPauseMs = kDefaultVadPauseMs;
        int vadPauseSamples = WHISPER_RATE * kDefaultVadPauseMs / 1000;
        int maxWindowMs = kDefaultMaxWindowMs;
        int maxWindowSamples = WHISPER_RATE * kDefaultMaxWindowMs / 1000;
        int vadPreRollSamples = WHISPER_RATE * kVadPreRollMs / 1000;
        int vadPostContextSamples = WHISPER_RATE * kVadPostContextMs / 1000;
        float noiseFloorDb = -45.0f;
        float noiseCalibrationPowerSum = 0.0f;
        int noiseCalibrationPowerCount = 0;
        int noiseCalibrationFramesSeen = 0;
        bool noiseCalibrating = false;
        float quietAmbientPowerSum = 0.0f;
        int quietAmbientPowerCount = 0;
        float lastLoggedThresholdDb = -45.0f;
        bool pauseCommitMode = false;
        struct UtteranceWindow {
            int64_t startSamples = 0;
            int64_t endSamples = 0;
            std::chrono::steady_clock::time_point readyAt{};
        };
        std::deque<UtteranceWindow> readyUtterances;
        bool utteranceOpen = false;
        int64_t openStartSamples = 0;
        std::array<float, kVadFrameSamples> vadFrame{};
        size_t vadFrameFill = 0;
        int64_t vadProcessedSamples = 0;
        int64_t silenceRunSamples = 0;
        bool pendingQuietOnset = false;
        int64_t pendingQuietOnsetFrameStartSamples = 0;

        float effectivePauseThresholdDb() const {
            const float combined =
                std::max(config.silenceThresholdDb, noiseFloorDb + kNoiseFloorMarginDb);
            return std::clamp(combined, kMinEffectiveThresholdDb, kMaxEffectiveThresholdDb);
        }

        void resetNoiseFloor() {
            // Start at the configured floor (effective threshold == config);
            // calibration then tracks the opening ambient level.
            noiseFloorDb = std::clamp(
                config.silenceThresholdDb - kNoiseFloorMarginDb, -90.0f, -10.0f);
            noiseCalibrationPowerSum = 0.0f;
            noiseCalibrationPowerCount = 0;
            noiseCalibrationFramesSeen = 0;
            noiseCalibrating = true;
            quietAmbientPowerSum = 0.0f;
            quietAmbientPowerCount = 0;
            lastLoggedThresholdDb = effectivePauseThresholdDb();
        }

        // Chunk parameters (configurable, clamped to whisper-sane minimums)
        int chunkSamples = WHISPER_RATE * 30;  // 30 seconds default
        int overlapSamples = WHISPER_RATE;     // 1 second overlap

        // Temporary buffer for normalization (avoids modifying input)
        std::vector<float> inferenceBuffer;

        // Reused streaming-path buffers: rolling-promote slice, partial tail
        // window snapshot and finalize tail. resize() is allocation-free once
        // sized.
        std::vector<float> chunkScratch;
        std::vector<float> partialScratch;
        std::vector<float> finalizeScratch;

        // =========================================================================
        // Async streaming worker
        //
        // Architecture: pushes NEVER run inference. They append to the ring
        // buffer in O(chunk) under streamMutex and wake the worker. A single
        // background thread owns every whisper_* call (the context is not
        // thread-safe), decides the cheapest useful inference:
        //
        //   - partial:  transcribe the tail window (<= partialMaxSamples)
        //               at most once per partialIntervalMs while voice is
        //               active; getPartial() returns the published result
        //               without touching the model.
        //   - promote:  when voice ended (silence grace) or the pending audio
        //               outgrew the rolling window, transcribe ONE slice
        //               (<= promoteSamples) exactly once, append its segments
        //               to the session timeline and discard it (keeping the
        //               overlap). No audio region is ever re-transcribed by a
        //               second promote.
        //
        // Language auto-detection runs ONCE per session (it costs a full
        // encoder pass); later calls reuse the cached language.
        //
        // whisper.cpp pads every input mel to 30 s, so each call pays a fixed
        // encoder cost regardless of window size; the architecture therefore
        // minimizes the NUMBER of calls rather than the window size.
        // =========================================================================
        std::thread workerThread;
        std::atomic<bool> workerStop{false};
        concurrency::InferenceStopSignal workerDecodeAbort;

        std::mutex streamMutex;              // buffer + timeline + voice markers
        AudioStreamResampler streamResampler; // also guarded by streamMutex
        std::vector<float> streamResampleScratch;
        int streamInputRate = 0;
        std::condition_variable streamCv;
        uint64_t streamRevision = 0; // streamMutex; accepted input wakes the worker

        std::mutex partialMutex;             // publishedPartial + language cache + final notices
        std::string publishedPartial;
        std::string languageCache;
        // A transcript clear resets the auto cache, but is not a new engine start.
        bool languageCheckAttempted = false;
        std::string checkedLanguage;
        std::string languageCheckError;
        std::deque<std::string> finalNotices;

        std::chrono::steady_clock::time_point lastVoiceAt{};
        std::chrono::steady_clock::time_point lastPartialAt{};
        std::chrono::steady_clock::time_point lastPromoteAt{};
        int64_t samplesAtLastPartial = 0; // source clock; independent of ring discards

        // Effective streaming geometry (samples at 16 kHz).
        int partialMinSamples = WHISPER_RATE;         // 1.0 s before partials
        int partialMaxSamples = WHISPER_RATE * 6;     // 6 s tail window (latency/quality)
        int promoteSamples = WHISPER_RATE * 8;        // 8 s rolling slice
        int silenceGraceMs = 900;
        int partialIntervalMs = 700;
        static constexpr int64_t kMaxPendingSamples = WHISPER_RATE * 60;

        // ---------------------------------------------------------------------
        // Aggregate performance counters (instrumentation only; no behavior
        // change). A periodic summary is emitted every kAggregateWindow
        // completed inferences so live streaming cost is visible in the log
        // without any per-call overhead beyond two cheap integer updates.
        // ---------------------------------------------------------------------
        mutable std::mutex aggMutex;
        int64_t aggInferenceTotalUs = 0;
        int64_t aggInferenceMinUs = std::numeric_limits<int64_t>::max();
        int64_t aggInferenceMaxUs = 0;
        int aggInferenceCount = 0;
        int64_t aggPushTotalUs = 0;
        int aggPushCount = 0;
        static constexpr int kAggregateWindow = 20;

        void setError(const std::string& e) {
            std::lock_guard<std::mutex> lock(errorMutex);
            lastError = e;
            SET_ERROR(e);
        }

        std::string getError() const {
            std::lock_guard<std::mutex> lock(errorMutex);
            return inferenceFailure.empty() ? lastError : inferenceFailure;
        }

        void failInference(const std::string& error) {
            {
                std::lock_guard<std::mutex> lock(errorMutex);
                if (!inferenceFailure.empty()) return;
                inferenceFailure = error;
                lastError = error;
            }
            SET_ERROR(error);
            progress.reportFailed(error);
        }

        std::string getInferenceFailure() const {
            std::lock_guard<std::mutex> lock(errorMutex);
            return inferenceFailure;
        }

        void clearInferenceFailure() {
            std::lock_guard<std::mutex> lock(errorMutex);
            inferenceFailure.clear();
        }

        // Instrumentation: record a completed pushAudioFloat call duration.
        void recordPushUs(int64_t us) {
            std::lock_guard<std::mutex> lock(aggMutex);
            aggPushTotalUs += us;
            ++aggPushCount;
        }

        // Instrumentation: record a completed inference and, every
        // kAggregateWindow inferences, emit a periodic aggregate summary.
        void recordInferenceUs(int64_t us) {
            int count = 0;
            double avgMs = 0.0, minMs = 0.0, maxMs = 0.0, pushAvgUs = 0.0;
            int pushCount = 0;
            {
                std::lock_guard<std::mutex> lock(aggMutex);
                aggInferenceTotalUs += us;
                aggInferenceMinUs = std::min(aggInferenceMinUs, us);
                aggInferenceMaxUs = std::max(aggInferenceMaxUs, us);
                ++aggInferenceCount;
                if (aggInferenceCount < kAggregateWindow) return;
                count = aggInferenceCount;
                avgMs = static_cast<double>(aggInferenceTotalUs) / count / 1000.0;
                minMs = static_cast<double>(aggInferenceMinUs) / 1000.0;
                maxMs = static_cast<double>(aggInferenceMaxUs) / 1000.0;
                pushCount = aggPushCount;
                pushAvgUs = pushCount > 0
                    ? static_cast<double>(aggPushTotalUs) / pushCount
                    : 0.0;
                aggInferenceTotalUs = 0;
                aggInferenceMinUs = std::numeric_limits<int64_t>::max();
                aggInferenceMaxUs = 0;
                aggInferenceCount = 0;
                aggPushTotalUs = 0;
                aggPushCount = 0;
            }
            LOG_I(TAG_WHISPER,
                  "Aggregate over %d inferences: avg=%.2fms min=%.2fms max=%.2fms push_avg=%.2fus (%d pushes)",
                  count, avgMs, minMs, maxMs, pushAvgUs, pushCount);
        }

        // Check if we should abort processing (called during inference)
        bool shouldAbort() const {
            return lifecycle.isClosing();
        }

        // Check if currently processing (for external queries)
        bool isProcessing() const {
            return lifecycle.activeCount() > 0;
        }

        bool closeAndDrain() {
            if (lifecycle.closeAndWait(std::chrono::seconds(5))) return true;
            setError("Timed out draining Whisper operations; engine left closed with resources intact");
            LOG_E(TAG_WHISPER, "Release timed out with %zu operation(s); refusing unsafe cleanup",
                  lifecycle.activeCount());
            return false;
        }

        // Clear/release abort an in-flight decode. Finalize instead lets that
        // decode complete so its promoted segments are included in the final
        // transcript before the worker exits.
        void stopWorker(bool abortInFlight = true) {
            if (abortInFlight) workerDecodeAbort.request();
            workerStop = true;
            streamCv.notify_all();
            if (workerThread.joinable()) workerThread.join();
        }

        void startWorker() {
            if (workerThread.joinable()) return;
            workerDecodeAbort.clear();
            workerStop = false;
            workerThread = std::thread([this]() { workerLoop(); });
        }

        void clearResources() {
            stopWorker();
            clearInferenceFailure();
            cancelToken.reset();
            if (ctx) {
                api->whisper_free(ctx);
                ctx = nullptr;
            }
            api = &WhisperRuntime::cpu();
            runtimeDescription.clear();
            accelerationMode.clear();
            candidateChain.clear();
            activeCandidate = 0;
            activeAcceleration.clear();
            backendExhausted = false;
            std::lock_guard<std::mutex> lock(streamMutex);
            buffer.clear();
            segments.clear();
            streamedSegments.clear();
            streamedBaseSamples = 0;
            voicedSamples = 0;
            promotedThroughSamples = 0;
            readyUtterances.clear();
            utteranceOpen = false;
            openStartSamples = 0;
            vadFrame.fill(0.0f);
            vadFrameFill = 0;
            vadProcessedSamples = 0;
            silenceRunSamples = 0;
            pendingQuietOnset = false;
            pendingQuietOnsetFrameStartSamples = 0;
            pauseCommitMode = false;
            resetNoiseFloor();
            inferenceBuffer.clear();
            detectedLang.clear();
            initialized = false;
            totalSamples = 0;
            silentFramesSkipped = 0;
            audioGate.reset();
            streamResampler.reset();
            streamResampleScratch.clear();
            streamInputRate = 0;
            streamRevision = 0;
            samplesAtLastPartial = 0;
            {
                std::lock_guard<std::mutex> plock(partialMutex);
                publishedPartial.clear();
                finalNotices.clear();
                languageCache.clear();
                languageCheckAttempted = false;
                checkedLanguage.clear();
                languageCheckError.clear();
            }
        }

        bool reopenAfterCleanup() {
            if (lifecycle.reopen()) return true;
            setError("Whisper lifecycle gate could not reopen after cleanup");
            return false;
        }

        bool doRelease() {
            std::lock_guard<std::mutex> transition(transitionMutex);
            stopWorker();
            if (!closeAndDrain()) {
                LOG_W(TAG_WHISPER, "Waiting for remaining operations before release returns");
                lifecycle.closeAndWait();
            }
            clearResources();
            if (!reopenAfterCleanup()) return false;
            LOG_I(TAG_WHISPER, "Engine released safely");
            return true;
        }

        void doFinalRelease() {
            std::lock_guard<std::mutex> transition(transitionMutex);
            stopWorker();
            lifecycle.closeAndWait();
            clearResources();
        }

        void resetState() {
            clearInferenceFailure();
            cancelToken.reset();
            {
                std::lock_guard<std::mutex> lock(streamMutex);
                buffer.clear();
                streamedSegments.clear();
                streamedBaseSamples = 0;
                voicedSamples = 0;
                promotedThroughSamples = 0;
                readyUtterances.clear();
                utteranceOpen = false;
                openStartSamples = 0;
                vadFrame.fill(0.0f);
                vadFrameFill = 0;
                vadProcessedSamples = 0;
                silenceRunSamples = 0;
                pendingQuietOnset = false;
                pendingQuietOnsetFrameStartSamples = 0;
                totalSamples = 0;
                silentFramesSkipped = 0;
                lastVoiceAt = {};
                lastPartialAt = {};
                lastPromoteAt = {};
                streamRevision = 0;
                samplesAtLastPartial = 0;
                audioGate.reset();
                streamResampler.reset();
                streamResampleScratch.clear();
                streamInputRate = 0;
            }
            segments.clear();
            detectedLang.clear();
            {
                std::lock_guard<std::mutex> plock(partialMutex);
                publishedPartial.clear();
                finalNotices.clear();
                languageCache.clear();
            }
        }

        bool safeReset() {
            std::lock_guard<std::mutex> transition(transitionMutex);
            if (!initialized) {
                setError("Whisper reset rejected: engine is not initialized");
                return false;
            }
            // Join the streaming worker before pausing: its in-flight inference
            // holds a gate operation, so tryPause() failed during speech and
            // Clear silently kept transcribing the old audio.
            stopWorker();
            {
                auto pause = lifecycle.tryPause();
                if (!pause) {
                    setError("Whisper reset rejected: engine is busy or closing");
                    if (!lifecycle.isClosing()) startWorker();
                    return false;
                }
                std::lock_guard<std::mutex> operation(operationMutex);
                if (parentEngine) parentEngine->clearCancellation();
                resetState();
            }
            // Start after the pause ends: the worker exits when it observes the
            // gate closing, and a temporary pause must not end streaming.
            startWorker();
            return true;
        }

        // =========================================================================
        // Streaming geometry
        // =========================================================================

        void applyStreamingGeometry(int chunkMs, int overlapMs) {
            // Whisper needs multi-second windows: a 200 ms chunk from the
            // caption pipeline would re-encode the 30 s padded mel constantly.
            // Clamp to a sane rolling slice and tail window instead.
            const int effectiveChunkMs =
                std::min(30000, std::max(4000, chunkMs > 0 ? chunkMs : DEFAULT_CHUNK_MS));
            const int effectiveOverlapMs =
                std::min(4000, std::max(0, overlapMs > 0 ? overlapMs : DEFAULT_OVERLAP_MS));
            std::lock_guard<std::mutex> lock(streamMutex);
            chunkSamples = (effectiveChunkMs * WHISPER_RATE) / 1000;
            overlapSamples = (effectiveOverlapMs * WHISPER_RATE) / 1000;
            promoteSamples = chunkSamples;
            partialMaxSamples = std::min(chunkSamples + 2 * WHISPER_RATE, WHISPER_RATE * 12);
            partialMinSamples = WHISPER_RATE;
            const int requestedMaxWindowMs =
                config.maxSegmentLengthMs > 0 ? config.maxSegmentLengthMs : kDefaultMaxWindowMs;
            maxWindowMs = std::clamp(requestedMaxWindowMs, kMinMaxWindowMs, kMaxMaxWindowMs);
            maxWindowSamples = (maxWindowMs * WHISPER_RATE) / 1000;
            const int requestedPauseMs =
                config.vadPauseMs > 0 ? config.vadPauseMs : kDefaultVadPauseMs;
            vadPauseMs = std::clamp(requestedPauseMs, kMinVadPauseMs, kMaxVadPauseMs);
            vadPauseSamples = (vadPauseMs * WHISPER_RATE) / 1000;
            if (pauseCommitMode) resetNoiseFloor();
            LOG_I(TAG_WHISPER,
                  "Streaming geometry: promote=%dms overlap=%dms partialMax=%dms mode=%s",
                  effectiveChunkMs, effectiveOverlapMs,
                  (partialMaxSamples * 1000) / WHISPER_RATE,
                  pauseCommitMode ? "pause-commit" : "fixed-window");
            if (pauseCommitMode) {
                LOG_I(TAG_WHISPER,
                      "Streaming VAD: threshold=%.1fdB effective=%.1fdB floor=%.1fdB margin=%.1fdB pauseMs=%d preRollMs=%d postContextMs=%d maxWindowMs=%d maxPendingMs=%lld",
                      config.silenceThresholdDb, effectivePauseThresholdDb(), noiseFloorDb,
                      kNoiseFloorMarginDb, vadPauseMs, kVadPreRollMs, kVadPostContextMs,
                      maxWindowMs,
                      static_cast<long long>(
                          kMaxPendingSamples * 1000 / WHISPER_RATE));
            }
        }

        // ---------------------------------------------------------------------
        // Segment assembly helpers shared by promote and finalize tails.
        // Whisper stamps a window from 0 and can overshoot the window duration
        // (e.g. 4560 ms for a 4000 ms slice), so every window's segments are
        // clamped to the slice they came from before being shifted onto the
        // session timeline. Deduplication is unified across promotes and the
        // finalize tail: drop a segment only when an already-committed segment
        // covers more than half of its duration, so genuinely new words that
        // merely cross a window boundary are kept.
        // ---------------------------------------------------------------------
        static void clampSegmentToWindow(TranscriptSegment& seg, int64_t windowMs) {
            seg.startMs = std::max<int64_t>(0, std::min(seg.startMs, windowMs));
            seg.endMs = std::max<int64_t>(0, std::min(seg.endMs, windowMs));
        }

        static bool isDuplicateSegment(const TranscriptSegment& candidate,
                                       const std::vector<TranscriptSegment>& committed) {
            const int64_t len = candidate.endMs - candidate.startMs;
            if (len <= 0) return false;
            for (const auto& prev : committed) {
                const int64_t overlap =
                    std::min(prev.endMs, candidate.endMs) -
                    std::max(prev.startMs, candidate.startMs);
                if (overlap > 0 && overlap * 2 > len) return true;
            }
            return false;
        }

        static size_t commitSegments(std::vector<TranscriptSegment>& committed,
                                     std::vector<TranscriptSegment> captured,
                                     int64_t baseMs, int64_t windowMs) {
            const size_t before = committed.size();
            for (auto& seg : captured) {
                clampSegmentToWindow(seg, windowMs);
                if (seg.endMs <= seg.startMs) continue;
                seg.startMs += baseMs;
                seg.endMs += baseMs;
                if (isDuplicateSegment(seg, committed)) continue;
                committed.push_back(std::move(seg));
            }
            return committed.size() - before;
        }

        // 20 ms frame VAD producer. Called with streamMutex held, before
        // totalSamples is advanced for this push. The invariant
        // vadProcessedSamples + vadFrameFill == totalSamples holds on entry.
        void feedPauseVadLocked(const float* data, int count,
                                std::chrono::steady_clock::time_point now) {
            size_t offset = 0;
            while (offset < static_cast<size_t>(count)) {
                const size_t need = static_cast<size_t>(kVadFrameSamples) - vadFrameFill;
                const size_t take = std::min(need, static_cast<size_t>(count) - offset);
                std::memcpy(vadFrame.data() + vadFrameFill, data + offset,
                            take * sizeof(float));
                vadFrameFill += take;
                offset += take;
                if (vadFrameFill < static_cast<size_t>(kVadFrameSamples)) break;
                const int64_t frameStart = vadProcessedSamples;
                const int64_t frameEnd = frameStart + kVadFrameSamples;
                vadProcessedSamples = frameEnd;
                vadFrameFill = 0;

                float sumSquares = 0.0f;
                for (int i = 0; i < kVadFrameSamples; ++i) {
                    const float x = vadFrame[i];
                    sumSquares += x * x;
                }
                const float rms =
                    std::sqrt(sumSquares / static_cast<float>(kVadFrameSamples));
                const float frameDb = rms > 0.0f ? 20.0f * std::log10(rms) : -100.0f;
                const bool informative = frameDb > kNoiseCalibrationIgnoreDb;

                bool calibrationEnded = false;
                if (noiseCalibrating) {
                    const float currentEffective = effectivePauseThresholdDb();
                    const bool speechLike = informative && frameDb >= currentEffective;
                    const bool loudSpeech = frameDb > kMaxEffectiveThresholdDb;
                    if (speechLike &&
                        noiseCalibrationPowerCount >= kMinNoiseCalibrationFrames) {
                        // Speech began after enough ambient evidence: keep the
                        // noise-floor estimate gathered from those frames.
                        noiseCalibrating = false;
                        noiseFloorDb = std::clamp(
                            std::ceil(noiseFloorDb), -90.0f, -10.0f);
                        calibrationEnded = true;
                    } else if (loudSpeech) {
                        // Loud speech with no/too little ambient evidence: use
                        // the conservative configured floor instead of pollution.
                        noiseCalibrating = false;
                        if (noiseCalibrationPowerCount < kMinNoiseCalibrationFrames) {
                            noiseFloorDb = std::clamp(
                                config.silenceThresholdDb - kNoiseFloorMarginDb,
                                -90.0f, -10.0f);
                        } else {
                            noiseFloorDb = std::clamp(
                                std::ceil(noiseFloorDb), -90.0f, -10.0f);
                        }
                        calibrationEnded = true;
                    } else {
                        if (informative) {
                            noiseCalibrationPowerSum += rms * rms;
                            ++noiseCalibrationPowerCount;
                            if (noiseCalibrationPowerSum > 0.0f) {
                                noiseFloorDb = std::clamp(
                                    10.0f * std::log10(
                                        noiseCalibrationPowerSum /
                                        static_cast<float>(noiseCalibrationPowerCount)),
                                    -90.0f, -10.0f);
                            }
                        }
                        ++noiseCalibrationFramesSeen;
                        if (noiseCalibrationFramesSeen >= kNoiseCalibrationFrames) {
                            noiseCalibrating = false;
                            noiseFloorDb = std::clamp(
                                std::ceil(noiseFloorDb), -90.0f, -10.0f);
                            calibrationEnded = true;
                        }
                    }
                }
                float effective = effectivePauseThresholdDb();
                bool speech = frameDb >= effective;
                if (!noiseCalibrating && !calibrationEnded) {
                    if (!utteranceOpen && !speech) {
                        if (informative) {
                            quietAmbientPowerSum += rms * rms;
                            ++quietAmbientPowerCount;
                            if (quietAmbientPowerCount >= kSustainedQuietFrames) {
                                if (quietAmbientPowerSum > 0.0f) {
                                    const float ambientDb =
                                        10.0f * std::log10(
                                            quietAmbientPowerSum /
                                            static_cast<float>(quietAmbientPowerCount));
                                    if (ambientDb > noiseFloorDb + kSustainedQuietRiseDb) {
                                        noiseFloorDb = std::clamp(
                                            std::ceil(ambientDb), -90.0f, -10.0f);
                                    }
                                }
                                quietAmbientPowerSum = 0.0f;
                                quietAmbientPowerCount = 0;
                            }
                        } else {
                            quietAmbientPowerSum = 0.0f;
                            quietAmbientPowerCount = 0;
                        }
                    } else {
                        quietAmbientPowerSum = 0.0f;
                        quietAmbientPowerCount = 0;
                    }
                    effective = effectivePauseThresholdDb();
                    speech = frameDb >= effective;
                }
                const float updatedEffective = effectivePauseThresholdDb();
                const bool thresholdChanged =
                    std::fabs(updatedEffective - lastLoggedThresholdDb) >= 1.0f;
                if (calibrationEnded ||
                    (!noiseCalibrating && thresholdChanged)) {
                    lastLoggedThresholdDb = updatedEffective;
                    LOG_I(TAG_WHISPER,
                          "Streaming VAD adaptive threshold: floor=%.1fdB threshold=%.1fdB config=%.1fdB frame=%.1fdB",
                          noiseFloorDb, updatedEffective,
                          config.silenceThresholdDb, frameDb);
                }

                if (speech) {
                    silenceRunSamples = 0;
                    if (!utteranceOpen) {
                        utteranceOpen = true;
                        int64_t desired = frameStart - vadPreRollSamples;
                        if (desired < 0) desired = 0;
                        if (desired < streamedBaseSamples) desired = streamedBaseSamples;
                        // Dual-threshold onset: a soft leading frame within
                        // 0.5 dB of the sustain threshold can pull the window
                        // start back when speech is confirmed within 200 ms.
                        if (pendingQuietOnset &&
                            frameStart - pendingQuietOnsetFrameStartSamples <=
                                static_cast<int64_t>(kOnsetLookbackFrames) *
                                    kVadFrameSamples) {
                            int64_t candidate =
                                pendingQuietOnsetFrameStartSamples - vadPreRollSamples;
                            if (candidate < 0) candidate = 0;
                            if (candidate < streamedBaseSamples) {
                                candidate = streamedBaseSamples;
                            }
                            if (candidate < desired) desired = candidate;
                        }
                        openStartSamples = desired;
                    }
                    pendingQuietOnset = false;
                    voicedSamples = frameEnd;
                    lastVoiceAt = now;
                    if (utteranceOpen &&
                        frameEnd - openStartSamples >= maxWindowSamples) {
                        readyUtterances.push_back({openStartSamples, frameEnd, now});
                        LOG_I(TAG_WHISPER,
                              "Streaming max window reached: start=%lldms end=%lldms queued=%zu maxWindowMs=%d",
                              static_cast<long long>(openStartSamples * 1000 / WHISPER_RATE),
                              static_cast<long long>(frameEnd * 1000 / WHISPER_RATE),
                              readyUtterances.size(), maxWindowMs);
                        utteranceOpen = false;
                    }
                } else {
                    silenceRunSamples += kVadFrameSamples;
                    if (pendingQuietOnset &&
                        frameStart - pendingQuietOnsetFrameStartSamples >
                            static_cast<int64_t>(kOnsetLookbackFrames) *
                                kVadFrameSamples) {
                        pendingQuietOnset = false;
                    }
                    if (!utteranceOpen && !noiseCalibrating && !calibrationEnded &&
                        frameDb >= effective - kOnsetLookbackDb) {
                        if (!pendingQuietOnset) {
                            pendingQuietOnset = true;
                            pendingQuietOnsetFrameStartSamples = frameStart;
                        }
                    }
                    if (utteranceOpen && silenceRunSamples >= vadPauseSamples) {
                        // Keep only 200 ms after the last voiced frame, not the
                        // whole detection silence; the next utterance's pre-roll
                        // starts at the end of this post-context (naturally
                        // non-overlapping for pause >= pre-roll + post-context).
                        int64_t end = std::min<int64_t>(
                            frameEnd, voicedSamples + vadPostContextSamples);
                        if (end > openStartSamples) {
                            readyUtterances.push_back({openStartSamples, end, now});
                            const int64_t startMs =
                                openStartSamples * 1000 / WHISPER_RATE;
                            const int64_t endMs = end * 1000 / WHISPER_RATE;
                            const int64_t silenceMs =
                                silenceRunSamples * 1000 / WHISPER_RATE;
                            LOG_I(TAG_WHISPER,
                                  "Streaming pause detected: start=%lldms end=%lldms silence=%lldms queued=%zu",
                                  static_cast<long long>(startMs),
                                  static_cast<long long>(endMs),
                                  static_cast<long long>(silenceMs),
                                  readyUtterances.size());
                        }
                        utteranceOpen = false;
                    } else if (utteranceOpen &&
                               frameEnd - openStartSamples >= maxWindowSamples) {
                        // Pause did not arrive before the forced window bound:
                        // close at the current frame end, never waiting for silence.
                        readyUtterances.push_back({openStartSamples, frameEnd, now});
                        LOG_I(TAG_WHISPER,
                              "Streaming max window reached: start=%lldms end=%lldms queued=%zu maxWindowMs=%d",
                              static_cast<long long>(openStartSamples * 1000 / WHISPER_RATE),
                              static_cast<long long>(frameEnd * 1000 / WHISPER_RATE),
                              readyUtterances.size(), maxWindowMs);
                        utteranceOpen = false;
                    }
                }
            }
        }

        // Decode one completed VAD utterance and append its clamped/offset
        // segments to the session timeline. Caller holds ProcessingGuard and
        // does not hold streamMutex. Both live pause commits and finalize()
        // tail flushes enqueue their committed text for pollers.
        bool decodeAndCommitUtterance(const UtteranceWindow& window, bool enqueueFinal) {
            if (window.endSamples <= window.startSamples) return true;
            const int64_t count64 = window.endSamples - window.startSamples;
            if (count64 > std::numeric_limits<int>::max()) {
                failInference("Streaming utterance is too long to decode");
                return false;
            }
            chunkScratch.resize(static_cast<size_t>(count64));
            {
                std::lock_guard<std::mutex> lock(streamMutex);
                const int64_t bufferedEnd =
                    streamedBaseSamples + static_cast<int64_t>(buffer.size());
                if (window.startSamples < streamedBaseSamples ||
                    window.endSamples > bufferedEnd) {
                    failInference("Streaming utterance window is no longer buffered");
                    return false;
                }
                const size_t offset =
                    static_cast<size_t>(window.startSamples - streamedBaseSamples);
                for (size_t i = 0; i < static_cast<size_t>(count64); ++i) {
                    chunkScratch[i] = buffer[offset + i];
                }
            }

            std::vector<TranscriptSegment> captured;
            (void)runInference(
                chunkScratch.data(), static_cast<int>(count64),
                /*partial=*/true, &captured,
                /*streamingParams=*/false,
                /*resetStreamingContext=*/true,
                /*utteranceCommit=*/true);
            if (!getInferenceFailure().empty()) return false;
            if (checkCancelled()) return false;

            const int64_t baseMs = window.startSamples * 1000 / WHISPER_RATE;
            const int64_t windowMs = count64 * 1000 / WHISPER_RATE;
            const size_t capturedCount = captured.size();
            const size_t acceptedBefore = streamedSegments.size();
            const size_t accepted = commitSegments(
                streamedSegments, std::move(captured), baseMs, windowMs);
            std::string committedText;
            for (size_t i = acceptedBefore; i < streamedSegments.size(); ++i) {
                if (!committedText.empty()) committedText += " ";
                committedText += streamedSegments[i].text;
            }

            int64_t retainedTailMs = 0;
            {
                std::lock_guard<std::mutex> lock(streamMutex);
                if (!getInferenceFailure().empty()) return false;
                // Retain any audio a queued/open later window still needs.
                // Always keep one pre-roll (plus one VAD frame) after the
                // decoded window so a forced max-window split can give the next
                // utterance its usual 200 ms pre-roll even if the next speech
                // frame has not arrived yet when this decode finishes.
                int64_t keepFrom = window.endSamples -
                    (static_cast<int64_t>(vadPreRollSamples) + kVadFrameSamples);
                if (!readyUtterances.empty()) {
                    keepFrom = std::min(keepFrom, readyUtterances.front().startSamples);
                }
                if (utteranceOpen) {
                    keepFrom = std::min(keepFrom, openStartSamples);
                }
                const int64_t discardTo = std::max<int64_t>(
                    streamedBaseSamples, std::min(window.endSamples, keepFrom));
                if (discardTo > streamedBaseSamples) {
                    const size_t discard = static_cast<size_t>(
                        discardTo - streamedBaseSamples);
                    buffer.discard_front(discard);
                    streamedBaseSamples += static_cast<int64_t>(discard);
                }
                if (window.endSamples > discardTo) {
                    retainedTailMs = (window.endSamples - discardTo) * 1000 /
                                     WHISPER_RATE;
                }
                promotedThroughSamples = std::max(
                    promotedThroughSamples, window.endSamples);
                samplesAtLastPartial = totalSamples;
                lastPartialAt = std::chrono::steady_clock::now();
            }

            {
                std::lock_guard<std::mutex> plock(partialMutex);
                if (!committedText.empty() && enqueueFinal) {
                    if (finalNotices.size() >= kMaxFinalNotices) {
                        LOG_W(TAG_WHISPER,
                              "Committed final queue full (%zu); dropping oldest unconsumed utterance",
                              finalNotices.size());
                        finalNotices.pop_front();
                    }
                    finalNotices.push_back(committedText);
                }
                publishedPartial.clear();
            }

            const auto now = std::chrono::steady_clock::now();
            int64_t queueMs = 0;
            if (window.readyAt.time_since_epoch().count() > 0) {
                queueMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - window.readyAt).count();
            }
            LOG_I(TAG_WHISPER,
                  "Streaming utterance committed: base=%lldms window=%lldms accepted=%zu/%zu queue_ms=%lldms tail=%lldms final=%d",
                  static_cast<long long>(baseMs),
                  static_cast<long long>(windowMs), accepted, capturedCount,
                  static_cast<long long>(queueMs),
                  static_cast<long long>(retainedTailMs),
                  enqueueFinal ? 1 : 0);
            return true;
        }

        // =========================================================================
        // Background worker
        // =========================================================================

        void workerLoop() {
            LOG_I(TAG_WHISPER, "Streaming worker started");
            uint64_t observedRevision = 0;
            while (true) {
                {
                    std::unique_lock<std::mutex> lock(streamMutex);
                    streamCv.wait_for(lock, std::chrono::milliseconds(200), [this, &observedRevision]() {
                        return workerStop.load() || lifecycle.isClosing() ||
                            streamRevision != observedRevision;
                    });
                    observedRevision = streamRevision;
                }
                if (workerStop.load() || lifecycle.isClosing()) break;
                if (!initialized.load()) continue;
                if (!getInferenceFailure().empty()) break;

                if (pauseCommitMode) {
                    UtteranceWindow readyWindow;
                    bool hasReady = false;
                    bool doPartial = false;
                    bool doDrain = false;
                    size_t partialCount = 0;
                    {
                        std::lock_guard<std::mutex> lock(streamMutex);
                        if (!readyUtterances.empty()) {
                            readyWindow = readyUtterances.front();
                            readyUtterances.pop_front();
                            hasReady = true;
                        } else if (!utteranceOpen) {
                            const size_t keep = static_cast<size_t>(
                                vadPreRollSamples + kVadFrameSamples);
                            if (buffer.size() > keep) {
                                doDrain = true;
                            }
                        } else {
                            const auto now = std::chrono::steady_clock::now();
                            const size_t pending = buffer.size();
                            const bool cadenceOk =
                                now - lastPartialAt >=
                                std::chrono::milliseconds(partialIntervalMs);
                            const bool newAudio =
                                totalSamples - samplesAtLastPartial >=
                                static_cast<int64_t>(partialMinSamples);
                            const int64_t openLen = std::max<int64_t>(
                                0, vadProcessedSamples - openStartSamples);
                            if (pending >= static_cast<size_t>(partialMinSamples) &&
                                openLen >= static_cast<int64_t>(partialMinSamples) &&
                                cadenceOk && newAudio) {
                                doPartial = true;
                                partialCount = std::min(
                                    pending, static_cast<size_t>(partialMaxSamples));
                            }
                        }
                    }
                    if (doDrain) {
                        std::lock_guard<std::mutex> lock(streamMutex);
                        if (!utteranceOpen && readyUtterances.empty()) {
                            const size_t keep = static_cast<size_t>(
                                vadPreRollSamples + kVadFrameSamples);
                            if (buffer.size() > keep) {
                                const size_t drop = buffer.size() - keep;
                                buffer.discard_front(drop);
                                streamedBaseSamples += static_cast<int64_t>(drop);
                                LOG_I(TAG_WHISPER,
                                      "Streaming silence drain: %zu samples (pause VAD keep %zu samples)",
                                      drop, keep);
                            }
                        }
                        continue;
                    }
                    if (hasReady) {
                        ProcessingGuard guard(this);
                        if (!guard.acquired()) break;
                        if (checkCancelled()) break;
                        const bool ok = decodeAndCommitUtterance(readyWindow, true);
                        if (!getInferenceFailure().empty()) break;
                        if (!ok && checkCancelled()) break;
                        continue;
                    }
                    if (doPartial) {
                        size_t count = 0;
                        size_t pendingNow = 0;
                        int64_t tailBaseSamples = 0;
                        {
                            std::lock_guard<std::mutex> lock(streamMutex);
                            if (!utteranceOpen || !readyUtterances.empty()) continue;
                            const size_t pending = buffer.size();
                            count = std::min(partialCount, pending);
                            if (count == 0) continue;
                            const size_t start = pending - count;
                            partialScratch.resize(count);
                            for (size_t i = 0; i < count; ++i) {
                                partialScratch[i] = buffer[start + i];
                            }
                            pendingNow = pending;
                            tailBaseSamples =
                                streamedBaseSamples + static_cast<int64_t>(start);
                            samplesAtLastPartial = totalSamples;
                        }
                        const int windowMs = static_cast<int>(
                            static_cast<int64_t>(count) * 1000 / WHISPER_RATE);
                        const int64_t baseMs =
                            tailBaseSamples * 1000 / WHISPER_RATE;
                        LOG_I(TAG_WHISPER,
                              "Streaming partial: window=%dms base=%lldms pending=%zu samples",
                              windowMs, static_cast<long long>(baseMs), pendingNow);
                        ProcessingGuard guard(this);
                        if (!guard.acquired()) break;
                        if (checkCancelled()) break;
                        std::vector<TranscriptSegment> captured;
                        const std::string text = runInference(
                            partialScratch.data(), static_cast<int>(count),
                            /*partial=*/true, &captured,
                            /*streamingParams=*/true,
                            /*resetStreamingContext=*/true);
                        if (!getInferenceFailure().empty()) break;
                        if (checkCancelled()) break;
                        {
                            std::lock_guard<std::mutex> lock(streamMutex);
                            lastPartialAt = std::chrono::steady_clock::now();
                        }
                        {
                            std::lock_guard<std::mutex> plock(partialMutex);
                            // Noise/quiet tails return no text; keep the last
                            // meaningful preview instead of flickering empty.
                            // A looping decode is withheld the same way.
                            const std::string preview = cleanPartialPreview(text);
                            if (!preview.empty()) publishedPartial = preview;
                        }
                        continue;
                    }
                    continue;
                }

                bool doPromote = false;
                bool doPartial = false;
                size_t count = 0;
                int64_t decisionBaseSamples = 0;
                const auto now = std::chrono::steady_clock::now();
                auto promoteDecidedAt = std::chrono::steady_clock::time_point{};
                {
                    std::lock_guard<std::mutex> lock(streamMutex);
                    const size_t pending = buffer.size();
                    if (pending == 0) continue;
                    decisionBaseSamples = streamedBaseSamples;
                    const bool voiceEnded =
                        now - lastVoiceAt >= std::chrono::milliseconds(silenceGraceMs);
                    // Real speech pending? Both markers default to epoch, so a
                    // fresh session starts with "no speech since last promote".
                    const bool voiceSincePromote = lastVoiceAt > lastPromoteAt;
                    const bool voicedPending = voicedSamples > promotedThroughSamples;
                    const bool cadenceOk =
                        now - lastPartialAt >= std::chrono::milliseconds(partialIntervalMs);
                    if (voiceEnded) {
                        if (pending >= static_cast<size_t>(partialMinSamples) &&
                            (voiceSincePromote || voicedPending)) {
                            doPromote = true;
                            count = std::min(pending, static_cast<size_t>(promoteSamples));
                        } else if (!voiceSincePromote && !voicedPending &&
                                   pending > static_cast<size_t>(overlapSamples)) {
                            // Only silence since the last promote: drain without
                            // inference so idle audio never costs a whisper pass.
                            const size_t drop =
                                pending - static_cast<size_t>(overlapSamples);
                            LOG_I(TAG_WHISPER,
                                  "Streaming silence drain: %zu samples (keep overlap %d samples)",
                                  drop, overlapSamples);
                            buffer.discard_front(drop);
                            streamedBaseSamples += static_cast<int64_t>(drop);
                            continue;
                        }
                    } else if (pending >=
                               static_cast<size_t>(promoteSamples + partialMaxSamples)) {
                        // Long continuous speech: roll the oldest slice forward
                        // so the pending audio stays bounded and each region is
                        // transcribed exactly once.
                        doPromote = true;
                        count = static_cast<size_t>(promoteSamples);
                    } else if (pending >= static_cast<size_t>(partialMinSamples) &&
                               cadenceOk &&
                               totalSamples - samplesAtLastPartial >= partialMinSamples) {
                        // A partial may only re-decode when NEW audio arrived
                        // since the last one. Without this, whisper's
                        // context-carryover re-decodes the same 6 s tail
                        // forever and the output oscillates between two
                        // hypotheses (A,B,A,B) — the visible caption flicker.
                        doPartial = true;
                        count = std::min(pending, static_cast<size_t>(partialMaxSamples));
                    }
                    if (doPromote) promoteDecidedAt = now;
                }
                if (!doPromote && !doPartial) continue;

                // Copy the window out of the buffer before releasing the lock:
                // partials use the TAIL, promotes use the HEAD.
                std::vector<float>& scratch = doPartial ? partialScratch : chunkScratch;
                size_t windowPending = 0;
                {
                    std::lock_guard<std::mutex> lock(streamMutex);
                    const size_t pending = buffer.size();
                    windowPending = pending;
                    count = std::min(count, pending);
                    if (count == 0) continue;
                    scratch.resize(count);
                    if (doPartial) {
                        // The input clock survives rolling promotes and idle
                        // discards. Ring size does not: using it here stalls
                        // partials after a large previous window or reset.
                        samplesAtLastPartial = totalSamples;
                        const size_t start = pending - count;
                        for (size_t i = 0; i < count; ++i) {
                            scratch[i] = buffer[start + i];
                        }
                    } else {
                        buffer.peek_front(scratch.data(), count);
                    }
                }

                const int windowMs = static_cast<int>(
                    static_cast<int64_t>(count) * 1000 / WHISPER_RATE);
                const int64_t baseMs =
                    decisionBaseSamples * 1000 / WHISPER_RATE;
                LOG_I(TAG_WHISPER, "Streaming %s: window=%dms base=%lldms pending=%zu samples",
                      doPromote ? "promote" : "partial", windowMs,
                      static_cast<long long>(baseMs), windowPending);

                // Inference: serialized with batch/detect calls through the
                // lifecycle operation + operation mutex. Never blocks pushes.
                ProcessingGuard guard(this);
                if (!guard.acquired()) break;
                if (checkCancelled()) break;

                std::vector<TranscriptSegment> captured;
                const std::string text =
                    runInference(scratch.data(), static_cast<int>(scratch.size()),
                                 /*partial=*/true, &captured,
                                 /*streamingParams=*/true,
                                 /*resetStreamingContext=*/doPromote);
                // Leave the failed audio timeline intact. Poll/push/finalize
                // surface the same error; only reset starts a fresh stream.
                if (!getInferenceFailure().empty()) break;

                {
                    std::lock_guard<std::mutex> lock(streamMutex);
                    // A push may fail the stream while decode is in flight,
                    // including between the check above and this lock.
                    if (!getInferenceFailure().empty()) break;
                    if (doPromote) {
                        const int64_t windowMs =
                            static_cast<int64_t>(count) * 1000 / WHISPER_RATE;
                        const int64_t offsetMs =
                            streamedBaseSamples * 1000 / WHISPER_RATE;
                        const size_t overlap =
                            std::min(count, static_cast<size_t>(overlapSamples));
                        size_t discard = count > overlap ? count - overlap : count;
                        // Never drop audio the decoder did not reach. A promote
                        // window that ends mid-utterance often stops early; the
                        // undecoded tail stays in the ring so the next promote
                        // re-transcribes it together with fresh audio. Keep at
                        // least half a window of forward progress per promote
                        // so a persistently short decode cannot stall the queue.
                        if (discard > 0 && !captured.empty()) {
                            int64_t coveredMs = 0;
                            for (const auto& seg : captured) {
                                coveredMs = std::max<int64_t>(
                                    coveredMs, std::min(seg.endMs, windowMs));
                            }
                            if (coveredMs > 0) {
                                const size_t covered = std::min(count,
                                    static_cast<size_t>((coveredMs * WHISPER_RATE + 500) / 1000));
                                const size_t safe = covered > overlap ? covered - overlap : 0;
                                discard = std::min(discard, std::max(safe, discard / 2));
                            }
                        }
                        const size_t capturedCount = captured.size();
                        const size_t accepted = commitSegments(
                            streamedSegments, std::move(captured),
                            offsetMs, windowMs);
                        promotedThroughSamples = std::max<int64_t>(
                            promotedThroughSamples,
                            streamedBaseSamples + static_cast<int64_t>(count));
                        buffer.discard_front(discard);
                        streamedBaseSamples += static_cast<int64_t>(discard);
                        LOG_I(TAG_WHISPER,
                              "Streaming promote committed: base=%lldms window=%lldms discard=%dms accepted=%zu/%zu",
                              static_cast<long long>(offsetMs),
                              static_cast<long long>(windowMs),
                              static_cast<int>(discard * 1000 / WHISPER_RATE),
                              accepted, capturedCount);
                        // Decision time, not completion time: voice that
                        // arrived while this inference ran counts as "since"
                        // this promote and must not be drained as silence.
                        lastPromoteAt = promoteDecidedAt;
                        std::lock_guard<std::mutex> plock(partialMutex);
                        // Utterance boundary: the controller promotes the last
                        // shown partial when it sees an empty partial.
                        publishedPartial.clear();
                    } else {
                        std::lock_guard<std::mutex> plock(partialMutex);
                        const std::string preview = cleanPartialPreview(text);
                        // A loop-only decode keeps the previous preview instead
                        // of flashing the repeated run; silence still clears it.
                        if (!preview.empty() || text.empty()) publishedPartial = preview;
                        lastPartialAt = std::chrono::steady_clock::now();
                    }

                }
            }
            LOG_I(TAG_WHISPER, "Streaming worker stopped");
        }

        whisper_full_params makeParams(bool isStreaming, bool resetStreamingContext = false,
                                       bool utteranceCommit = false) {
            // Use GREEDY for speed on Android
            whisper_full_params p = api->whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
            p.print_realtime = false;
            p.print_progress = false;
            // Decode progress → the attached pipe (inert until a consumer
            // calls setProgressFd). whisper.cpp reports 0..100 per segment.
            p.progress_callback = [](whisper_context*, whisper_state*, int pct, void* user) {
                static_cast<Impl*>(user)->onDecodeProgress(pct);
            };
            p.progress_callback_user_data = this;
            p.print_timestamps = false;
            p.print_special = false;
            // Respect the caller's CPU budget: STT may run alongside local
            // translation/TTS, and forcing >=4 threads defeats that budget.
            p.n_threads = std::clamp(config.numThreads, 1, 8);

            // --- LANGUAGE CONFIGURATION ---
            if (config.language == "auto" || config.language.empty()) {
                // Auto-detection costs a full extra encoder pass: run it once
                // per session, then reuse the detected language. The member's
                // buffer stays stable while inference runs: every writer
                // (resetState / clearResources) is serialized behind the
                // operation mutex the inference caller already holds.
                std::lock_guard<std::mutex> lock(partialMutex);
                if (!languageCache.empty()) {
                    p.language = languageCache.c_str();
                    p.detect_language = false;
                } else {
                    p.language = nullptr;
                    // nullptr asks whisper_full to detect then transcribe.
                    // detect_language=true instead returns after detection:
                    // it guarantees an empty first partial and forces batch
                    // callers to repeat the mel/encoder work to get any text.
                    p.detect_language = false;
                }
            } else {
                p.language = config.language.c_str();
                p.detect_language = false;
            }

            // Whisper's built-in X→English translation task. Parsed from the
            // config since the beginning but previously dropped here.
            p.translate = config.translateToEnglish;

            // --- STREAMING vs BATCH OPTIMIZATION ---
            p.suppress_blank = config.suppressBlank;

            if (utteranceCommit) {
                // Completed utterance decode: independent context, full
                // output (no streaming token cap), batch-like speech threshold
                // and temperature fallback so an utterance is never truncated
                // into a hallucination by the live-preview budget.
                p.no_speech_thold = config.noSpeechThreshold;
                p.entropy_thold = 2.8f;
                p.temperature_inc = 0.2f;
                p.no_context = true;
                p.token_timestamps = false;
                p.max_tokens = 0;
            } else if (isStreaming) {
                // 🟢 STREAMING MODE: More permissive thresholds for smaller chunks
                p.no_speech_thold = 0.3f;  // More permissive for streaming chunks
                p.entropy_thold = 2.8f;
                p.temperature_inc = 0.0f;
                // Consecutive partials of the same tail share decoder context.
                // A promote decodes the head of the pending window, so it must
                // not inherit the previous tail's prompt state.
                p.no_context = resetStreamingContext;
                // Live partials never need token timestamps and must stay
                // bounded in decoder time.
                p.token_timestamps = false;
                p.max_tokens = 96;
            } else {
                // 🟢 BATCH MODE: More aggressive thresholds for full files
                p.no_speech_thold = config.noSpeechThreshold;
                p.entropy_thold = 2.8f;
                p.temperature_inc = 0.2f;
                p.no_context = true;
                p.token_timestamps = config.enableTimestamps;
                p.max_tokens = 0;  // no limit
            }

            p.translate = config.translateToEnglish;
            p.single_segment = false;
            p.abort_callback = (isStreaming || utteranceCommit)
                ? static_cast<ggml_abort_callback>([](void* userData) -> bool {
                    return static_cast<Impl*>(userData)->checkCancelled(true);
                })
                : static_cast<ggml_abort_callback>([](void* userData) -> bool {
                    return static_cast<Impl*>(userData)->checkCancelled();
                });
            p.abort_callback_user_data = this;

            return p;
        }

        std::string sanitizeTranscript(const char* rawText) {
            if (!rawText) return "";
            // max_tokens and segment splits can cut a CJK/Arabic character;
            // strict JNI conversion would otherwise end the caption session.
            std::string text = common_jni::text::repairUtf8(rawText);
            size_t start = text.find_first_not_of(" \t\n\r");
            if (start == std::string::npos) return "";
            size_t end = text.find_last_not_of(" \t\n\r");
            text = text.substr(start, end - start + 1);
            if (text == "[BLANK_AUDIO]" || text == "[NOISE]" || text == "[MUSIC]") return "";
            return text;
        }

        float calculateSegmentConfidence(whisper_context* ctx, int segmentIndex) {
            int n_tokens = api->whisper_full_n_tokens(ctx, segmentIndex);
            if (n_tokens == 0) return 0.0f;
            float totalProb = 0.0f;
            for (int i = 0; i < n_tokens; ++i) {
                whisper_token_data token = api->whisper_full_get_token_data(ctx, segmentIndex, i);
                if (token.p > 0) totalProb += token.p;
            }
            return totalProb / n_tokens;
        }

        IEngine* parentEngine = nullptr;

        // Cooperative cancellation + progress for the decode loop. The token
        // is requested from WhisperEngine::onCancellationRequested (same
        // moment IEngine::cancelled_ flips); progress stays inert (fd < 0)
        // until a consumer attaches a pipe with setProgressFd().
        CancelToken cancelToken;
        PipeProgress progress;

        void onDecodeProgress(int percent) { progress.report(percent / 100.0F); }

        // Check if we should abort (either cancelled by user OR release requested)
        bool checkCancelled(bool streamingInference = false) const {
            if (workerDecodeAbort.shouldAbort(streamingInference)) return true;
            if (parentEngine && parentEngine->isShuttingDown()) return true;
            if (parentEngine && parentEngine->isCancelled()) return true;
            if (cancelToken.shouldStop()) return true;
            return shouldAbort();  // Also check if release was requested
        }

        class ProcessingGuard {
            concurrency::LifecycleGate::Operation operation_;
            std::unique_lock<std::mutex> serialization_;
        public:
            explicit ProcessingGuard(Impl* impl)
                : operation_(impl->lifecycle.tryAcquire()),
                  serialization_(impl->operationMutex, std::defer_lock) {
                if (operation_) {
                    serialization_.lock();
                    if (impl->lifecycle.isClosing() ||
                        (impl->parentEngine && impl->parentEngine->isShuttingDown())) {
                        serialization_.unlock();
                        operation_ = {};
                    }
                }
            }
            bool acquired() const { return static_cast<bool>(operation_); }
            bool isActive() const { return acquired(); }
            ProcessingGuard(const ProcessingGuard&) = delete;
            ProcessingGuard& operator=(const ProcessingGuard&) = delete;
        };

        const HearthWhisperApi* openBackend(const std::string& id) {
            if (id == "cpu") return &WhisperRuntime::cpu();
            if (id == "vulkan") return &WhisperRuntime::vulkan();
            if (id == "npu") return &WhisperRuntime::hexagon();
            throw std::runtime_error("Unknown Whisper acceleration: " + id);
        }

        bool activateCandidate(std::size_t index, std::string* error) {
            const std::string id = candidateChain[index];
            const HearthWhisperApi* nextApi = nullptr;
            try {
                nextApi = openBackend(id);
            } catch (const std::exception& e) {
                *error = whisperErrorText(id, e.what());
                return false;
            }
            try {
                clearCoreError();
                const char* rawDescription = nextApi->deviceDescription();
                const std::string description = rawDescription ? rawDescription : "";
                VerifiedModelFile verifiedModel;
                if (!verifiedModel.open(config.modelPath, config.modelSha256)) {
                    *error = std::string("Model verification failed: ") +
                             VerifiedModelFile::errorMessage(verifiedModel.lastError());
                    return false;
                }
                if (parentEngine && parentEngine->isShuttingDown()) {
                    *error = "Engine shutdown requested after model verification";
                    return false;
                }
                nextApi->whisper_log_set(whisper_log_callback, nullptr);
                LOG_I(TAG_WHISPER, "Loading model on %s: %s",
                      accelerationDisplay(id), config.modelPath.c_str());
                whisper_context_params cp = nextApi->whisper_context_default_params();
                cp.use_gpu = id != "cpu";
                cp.flash_attn = cp.use_gpu;
                auto start = std::chrono::steady_clock::now();
                whisper_model_loader loader{};
                loader.context = &verifiedModel;
                loader.read = &VerifiedModelFile::readCallback;
                loader.eof = &VerifiedModelFile::eofCallback;
                loader.close = &VerifiedModelFile::closeCallback;
                whisper_context* newContext = nullptr;
                try {
                    newContext = nextApi->whisper_init_with_params(&loader, cp);
                } catch (const std::exception& e) {
                    *error = whisperErrorText(id, std::string("Whisper model initialization failed: ") + e.what());
                    return false;
                }
                auto end = std::chrono::steady_clock::now();
                if (!verifiedModel.healthy()) {
                    if (newContext) nextApi->whisper_free(newContext);
                    *error = std::string("Verified model changed or ended during parsing: ") +
                             VerifiedModelFile::errorMessage(verifiedModel.lastError());
                    return false;
                }
                if (!newContext) {
                    if (id == "vulkan") {
                        *error = "Whisper Vulkan could not load the model or allocate GPU buffers. Choose CPU to retry.";
                    } else if (id == "npu") {
                        *error = "Whisper Hexagon NPU could not load the model or allocate HTP buffers.";
                    } else {
                        *error = "Failed to load model";
                    }
                    return false;
                }
                if (parentEngine && parentEngine->isShuttingDown()) {
                    nextApi->whisper_free(newContext);
                    *error = "Engine shutdown requested while loading model";
                    return false;
                }
                if (ctx) {
                    api->whisper_free(ctx);
                    ctx = nullptr;
                }
                api = nextApi;
                ctx = newContext;
                runtimeDescription = description;
                activeCandidate = index;
                activeAcceleration = id;
                backendExhausted = false;
                auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
                LOG_I(TAG_WHISPER, "Model loaded on %s in %lldms (%s)",
                      accelerationDisplay(id), static_cast<long long>(ms), runtimeDescription.c_str());
                return true;
            } catch (const std::exception& e) {
                *error = whisperErrorText(id, e.what());
                return false;
            }
        }

        bool fallbackToNextBackend(const std::string& reason, std::string* lastError) {
            if (accelerationMode != "auto" || backendExhausted) return false;
            if (activeCandidate + 1 >= candidateChain.size()) {
                backendExhausted = true;
                return false;
            }
            const std::string failedId = activeAcceleration.empty() ? candidateChain[activeCandidate] : activeAcceleration;
            LOG_W(TAG_WHISPER, "Whisper %s unavailable or failed (%s); falling back",
                  accelerationDisplay(failedId), reason.c_str());
            if (ctx) {
                api->whisper_free(ctx);
                ctx = nullptr;
            }
            runtimeDescription.clear();
            activeAcceleration.clear();
            std::string last;
            for (std::size_t idx = activeCandidate + 1; idx < candidateChain.size(); ++idx) {
                std::string error;
                if (activateCandidate(idx, &error)) {
                    LOG_I(TAG_WHISPER, "Whisper fell back to %s (%s)",
                          accelerationDisplay(activeAcceleration), runtimeDescription.c_str());
                    return true;
                }
                last = error;
                LOG_W(TAG_WHISPER, "Whisper %s fallback unavailable or failed: %s",
                      accelerationDisplay(candidateChain[idx]), error.c_str());
            }
            backendExhausted = true;
            initialized = false;
            if (lastError) *lastError = last;
            return false;
        }

        /**
         * Run inference on a buffer of float samples.
         *
         * THREAD SAFETY:
         * - Caller holds ProcessingGuard for RAII lifecycle management
         * - Checks shouldAbort() periodically for clean shutdown
         * - endProcessing() is guaranteed to be called via RAII
         */
        std::string runInference(
            const float* samples, int count, bool partial,
            std::vector<TranscriptSegment>* streamedCapture = nullptr,
            bool streamingParams = false,
            bool resetStreamingContext = false,
            bool utteranceCommit = false
        ) {
            if (!ctx || count == 0) return "";
            const bool streamingInference = streamingParams || utteranceCommit;

            if (checkCancelled(streamingInference)) {
                LOG_I(TAG_WHISPER, "Cancelled/released before inference started");
                progress.reportCancelled();
                return "";
            }
            progress.reportPreparing();

            bool isAutoLang = (config.language.empty() || config.language == "auto");
            auto start = std::chrono::steady_clock::now();

            // Copy to inference buffer for normalization; this preserves the
            // original audio for context in streaming mode.
            inferenceBuffer.assign(samples, samples + count);
            float* audioData = inferenceBuffer.data();

            // Gain normalization
            float maxVal = 0.0f;
            for (int i = 0; i < count; ++i) {
                float a = std::abs(audioData[i]);
                if (a > maxVal) maxVal = a;
            }

            if (maxVal > 0.0001f && maxVal < 0.5f) {
                float gain = 0.9f / maxVal;
                LOG_I(TAG_WHISPER, "Normalizing: max=%.4f, gain=%.2f", maxVal, gain);
                for (int i = 0; i < count; ++i) {
                    audioData[i] *= gain;
                }
            }

            if (checkCancelled(streamingInference)) {
                LOG_I(TAG_WHISPER, "Cancelled before whisper_full");
                progress.reportCancelled();
                return R"({"cancelled": true, "text": ""})";
            }

            // First pass – standard decode. In auto mode any NPU failure
            // re-opens the verified model on the next backend and retries the
            // same window, so callers keep a working transcription path.
            int res = 0;
            bool retriedUtteranceFullContext = false;
            for (;;) {
                whisper_full_params p = makeParams(
                    streamingParams, resetStreamingContext, utteranceCommit);
                if (utteranceCommit &&
                    (retriedUtteranceFullContext || count > WHISPER_RATE * 30)) {
                    // A long no-pause utterance (or a failed shortened-context
                    // utterance retry) uses the conservative full 30 s context
                    // instead of truncating at 30 s / repeating on NPU.
                    p.audio_ctx = 0;
                } else if (streamingParams || utteranceCommit) {
                    // whisper.cpp pads every mel to 30 s, but the encoder only
                    // processes audio_ctx frames of it. Sizing audio_ctx to the
                    // window being transcribed skips the zero-padding frames and
                    // cuts the dominant encoder pass by up to ~6x for the short
                    // windows live captions use. Batch transcription keeps the
                    // full 30 s context (audio_ctx = 0).
                    // audio_ctx is AFTER Whisper's stride-2 convolution: one
                    // encoder step covers 320 samples (20ms), not one 160-sample
                    // mel frame. The old count/160 encoded twice the needed span.
                    const int windowFrames = (count + 320 - 1) / 320;
                    // Pause-commit utterance decodes use a larger floor than
                    // live partials: a 3 s utterance at 224 frames (~4.5 s)
                    // was observed to push the NPU greedy decoder into a
                    // repetition failure, while >= 320 frames decoded it and
                    // 512 frames (~10.2 s) matched batch output. Partials stay
                    // on the cheaper 224 floor for UI responsiveness.
                    const int minCtx = utteranceCommit ? 512 : 224;
                    p.audio_ctx = std::min(1500, std::max(minCtx, windowFrames + 16));
                }
                clearCoreError();
                res = api->whisper_full(ctx, p, audioData, count);
                if (res == 0) break;
                if (checkCancelled(streamingInference)) {
                    LOG_I(TAG_WHISPER, "whisper_full aborted by cancellation");
                    progress.reportCancelled();
                    return "";
                }
                // NPU's greedy-only runtime cannot retry temperatures. If a
                // shortened encoder context triggered a seek_delta/repetition
                // failure, retry THIS utterance once with the full 30 s context
                // before surfacing the error or switching backends.
                if (utteranceCommit && !retriedUtteranceFullContext &&
                    p.audio_ctx != 0) {
                    retriedUtteranceFullContext = true;
                    LOG_W(TAG_WHISPER,
                          "Utterance commit failed with audio_ctx=%d (res=%d); retrying with full 30s context",
                          p.audio_ctx, res);
                    continue;
                }
                std::string failure = "whisper_full (pass#1) failed: " + std::to_string(res);
                const std::string coreError = coreErrorText();
                if (!coreError.empty()) failure += " (" + coreError + ")";
                std::string fallbackError;
                if (fallbackToNextBackend(failure, &fallbackError)) {
                    segments.clear();
                    continue;
                }
                if (!fallbackError.empty() && accelerationMode == "auto") {
                    failure += "; fallback failed: " + fallbackError;
                }
                failInference(failure);
                return "";
            }

            int n = api->whisper_full_n_segments(ctx);

            // Cache the detected language after the first auto-detection so
            // later calls skip the extra encoder pass.
            if (isAutoLang) {
                int lid = api->whisper_full_lang_id(ctx);
                if (lid >= 0) {
                    std::lock_guard<std::mutex> lock(partialMutex);
                    if (languageCache.empty()) {
                        languageCache = api->whisper_lang_str(lid);
                        LOG_I(TAG_WHISPER, "Language cached: %s", languageCache.c_str());
                    }
                }
            }

            // Empty output is a valid silence decision. Do not retry it with
            // no_speech_thold=1: that repeats inference and forces text from
            // noise. Auto language now decodes in its initial call above.

            // Language detection update
            if (isAutoLang && n > 0) {
                int lid = api->whisper_full_lang_id(ctx);
                if (lid >= 0) detectedLang = api->whisper_lang_str(lid);
            } else {
                detectedLang = config.language;
            }

            std::string text;

            // Batch mode → clear segments. Streaming mode → keep and append.
            if (!partial && !streamingParams) {
                segments.clear();
            }

            for (int i = 0; i < n; ++i) {
                if (checkCancelled(streamingInference)) {
                    LOG_I(TAG_WHISPER, "Cancelled at segment %d/%d", i, n);
                    break;
                }

                const char* t = api->whisper_full_get_segment_text(ctx, i);
                std::string cleanText = sanitizeTranscript(t);
                if (cleanText.empty()) continue;

                TranscriptSegment seg;
                seg.text = cleanText;
                seg.startMs = api->whisper_full_get_segment_t0(ctx, i) * 10;
                seg.endMs = api->whisper_full_get_segment_t1(ctx, i) * 10;
                seg.confidence = calculateSegmentConfidence(ctx, i);

                if (!partial) {
                    segments.push_back(seg);
                } else if (streamedCapture) {
                    streamedCapture->push_back(seg);
                }

                if (!text.empty() && !seg.text.empty()) text += " ";
                text += seg.text;
            }

            // The worker still owns ctx and whisper_full's mel, and we have
            // copied every segment. Never run a second decode on the audio
            // producer or overwrite the language used for transcription.
            if (utteranceCommit && !isAutoLang && config.checkWhisperLanguage &&
                !languageCheckAttempted && !checkCancelled(true)) {
                languageCheckAttempted = true;
                std::vector<float> probabilities(api->whisper_lang_max_id() + 1);
                clearCoreError();
                const int id = api->whisper_lang_auto_detect(ctx, 0, config.numThreads, probabilities.data());
                const char* code = id >= 0 && static_cast<size_t>(id) < probabilities.size()
                    ? api->whisper_lang_str(id) : nullptr;
                std::lock_guard<std::mutex> lock(partialMutex);
                if (!code) {
                    languageCheckError = "Whisper language check failed (" + std::to_string(id) + ")";
                    const auto detail = coreErrorText();
                    if (!detail.empty()) languageCheckError += ": " + detail;
                } else if (probabilities[id] >= 0.90f) {
                    checkedLanguage = code;
                }
            }

            auto end = std::chrono::steady_clock::now();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
            auto us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
            LOG_I(TAG_WHISPER, "Inference done: %d segments, %lldms (streaming=%d)",
                  n, ms, streamingParams ? 1 : 0);
            recordInferenceUs(us);

            return text;
        }
    };

    WhisperEngine::WhisperEngine() : impl_(std::make_unique<Impl>()) {
        impl_->parentEngine = this;
    }
    WhisperEngine::~WhisperEngine() { impl_->doFinalRelease(); }

    bool WhisperEngine::initialize(const EngineConfig& config) {
        std::lock_guard<std::mutex> transition(impl_->transitionMutex);
        if (isShuttingDown()) return false;
        impl_->stopWorker();
        if (!impl_->closeAndDrain()) return false;
        impl_->clearResources();
        clearCancellation();

        const auto failInitialization = [this](const std::string& error) {
            impl_->setError(error);
            impl_->clearResources();
            (void)impl_->reopenAfterCleanup();
            return false;
        };

        impl_->config = config;
        impl_->pauseCommitMode =
            config.enableVad &&
            config.audioProcessingMode == AudioProcessingMode::STREAMING;
        impl_->runtimeDescription.clear();
        const std::string overrideValue = accelerationOverride();
        const std::string requested = overrideValue.empty() ? config.whisperAcceleration : overrideValue;
        const std::string mode = canonicalAcceleration(requested);
        if (mode.empty()) {
            return failInitialization("Unknown Whisper acceleration: " + requested);
        }
        impl_->accelerationMode = mode;
        if (mode == "auto") {
            impl_->candidateChain = {"npu", "vulkan", "cpu"};
        } else {
            impl_->candidateChain = {mode};
        }
        impl_->activeCandidate = 0;
        impl_->activeAcceleration.clear();
        impl_->backendExhausted = false;
        LOG_I(TAG_WHISPER, "Whisper acceleration requested=%s resolved=%s%s",
              config.whisperAcceleration.c_str(), mode.c_str(),
              overrideValue.empty() ? "" : " (test override active)");

        if (config.modelPath.empty()) return failInitialization("Model path empty");
        // Defense-in-depth for the vendored whisper.cpp: an unknown language
        // string reaches whisper_token_lang(ctx, -1), an out-of-bounds vocab
        // read. Our UI only offers valid codes, but the config JSON is a
        // public boundary — reject here with a clear error instead.
        if (!config.language.empty() && config.language != "auto" &&
            WhisperRuntime::cpu().whisper_lang_id(config.language.c_str()) < 0) {
            return failInitialization(
                "Unknown language code: " + config.language +
                " (use ISO-639-1 like en, ar, zh, or auto)");
        }
        if (config.modelSha256.empty()) {
            return failInitialization("Verified model SHA-256 is required");
        }

        std::string lastError;
        for (std::size_t idx = 0; idx < impl_->candidateChain.size(); ++idx) {
            std::string error;
            if (impl_->activateCandidate(idx, &error)) {
                lastError.clear();
                break;
            }
            lastError = error;
            LOG_E(TAG_WHISPER, "Whisper %s unavailable or failed: %s",
                  accelerationDisplay(impl_->candidateChain[idx]), error.c_str());
            if (mode != "auto") break;
            if (idx + 1 < impl_->candidateChain.size()) {
                LOG_W(TAG_WHISPER, "Whisper %s unavailable or failed: %s; falling back to %s",
                      accelerationDisplay(impl_->candidateChain[idx]), error.c_str(),
                      accelerationDisplay(impl_->candidateChain[idx + 1]));
            }
        }
        if (!impl_->ctx) {
            return failInitialization(lastError.empty() ? "Whisper initialization failed" : lastError);
        }

        // Apply streaming geometry FIRST (before pre-allocation uses it).
        impl_->applyStreamingGeometry(config.chunkDurationMs, config.contextDurationMs);

        // Pre-allocate buffers with correct sizes
        impl_->buffer.reserve(impl_->chunkSamples * 2);
        impl_->inferenceBuffer.reserve(impl_->chunkSamples);
        impl_->segments.reserve(100);

        impl_->initialized = true;
        if (!impl_->reopenAfterCleanup()) {
            impl_->clearResources();
            return false;
        }
        impl_->startWorker();
        return true;
    }

    int WhisperEngine::pushAudio(const int16_t* samples, int count, int sampleRate) {
        if (!impl_->getInferenceFailure().empty()) return -1;
        if (!samples || count <= 0 || sampleRate <= 0) {
            impl_->setError("Invalid PCM16 streaming input");
            return -1;
        }

        const auto inputCount = static_cast<std::size_t>(count);
        resizeScratch(t_pcmFloatScratch, inputCount);
        AudioUtils::int16ToFloat(samples, t_pcmFloatScratch.data(), inputCount);

        return pushAudioFloat(t_pcmFloatScratch.data(), count, sampleRate);
    }

    int WhisperEngine::pushAudioFloat(const float* samples, int count, int sampleRate) {
        const auto pushStart = std::chrono::steady_clock::now();
        if (!impl_->getInferenceFailure().empty()) return -1;

        // A reset pauses the lifecycle gate before clearing the ring buffer.
        // Count pushes as operations so an in-flight push cannot append old
        // audio after that clear, even when a native caller uses another thread.
        auto operation = impl_->lifecycle.tryAcquire();
        if (!operation) {
            impl_->setError("Whisper audio push rejected: engine is resetting or closing");
            return -1;
        }

        if (!impl_->initialized) {
            impl_->setError("Not initialized");
            return -1;
        }
        if (impl_->lifecycle.isClosing() || impl_->checkCancelled()) return -1;

        if (!samples || count <= 0) return 0;
        if (sampleRate <= 0) {
            impl_->setError("Invalid streaming sample rate");
            return -1;
        }
        const auto pcmStatus = AudioUtils::validateFinitePcm(samples, static_cast<size_t>(count));
        if (pcmStatus != AudioStatus::OK) {
            impl_->setError(std::string("Invalid streaming audio: ") + audioStatusMessage(pcmStatus));
            return -1;
        }

        // The source clock belongs to this streaming session. Keep conversion
        // and the subsequent buffer append under the same lock so another push
        // cannot interleave its phase or samples.
        const float* data = samples;
        int dataCount = count;

        // O(chunk) append. Voice detection only MARKS utterance boundaries
        // (lastVoiceAt) — it never gates buffering. The previous
        // drop-on-silence path froze streaming whenever the gate misjudged
        // quiet speech: pushes kept succeeding while the worker saw an empty
        // buffer and never inferred again. Inference is fully asynchronous:
        // this call never touches whisper_context, so the audio path cannot
        // be blocked by a slow partial.
        {
            std::lock_guard<std::mutex> lock(impl_->streamMutex);
            if (!impl_->getInferenceFailure().empty()) return -1;
            if (sampleRate != impl_->streamInputRate) {
                impl_->streamInputRate = sampleRate;
                if (sampleRate != WHISPER_RATE &&
                    !impl_->streamResampler.configure(sampleRate, WHISPER_RATE)) {
                    impl_->setError("Invalid streaming resample configuration");
                    return -1;
                }
            }
            if (sampleRate != WHISPER_RATE) {
                impl_->streamResampleScratch.clear();
                const auto result = impl_->streamResampler.push(
                    samples, static_cast<std::size_t>(count), impl_->streamResampleScratch);
                if (!result) {
                    impl_->setError(std::string("Streaming resample failed: ") +
                                    audioStatusMessage(result.status));
                    return -1;
                }
                if (impl_->streamResampleScratch.empty()) return 0;
                if (impl_->streamResampleScratch.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    impl_->setError("Streaming resample output is too large");
                    return -1;
                }
                data = impl_->streamResampleScratch.data();
                dataCount = static_cast<int>(impl_->streamResampleScratch.size());
            }

            // Reject the entire frame before changing buffered audio or its
            // timeline. An async decoder can fall behind while pushes remain
            // cheap; silently removing accepted speech would hide that failure.
            const auto pending = static_cast<int64_t>(impl_->buffer.size());
            if (dataCount > Impl::kMaxPendingSamples - pending) {
                if (impl_->pauseCommitMode) {
                    impl_->failInference(
                        "Whisper streaming cannot keep up or speech exceeded " +
                        std::to_string(Impl::kMaxPendingSamples * 1000 / WHISPER_RATE) +
                        " ms without a VAD pause; refusing to truncate audio");
                } else {
                    impl_->failInference("Whisper streaming cannot keep up: " +
                        std::to_string(pending) + " samples pending; queue limit " +
                        std::to_string(Impl::kMaxPendingSamples));
                }
                return -1;
            }

            bool active = true;
            if (!impl_->pauseCommitMode && impl_->vadEnabled && impl_->config.enableVad) {
                auto vadResult = impl_->audioGate.analyzeFloat(data, static_cast<size_t>(dataCount));
                if (!vadResult.isActive) {
                    active = false;
                    impl_->silentFramesSkipped++;
                    if (impl_->silentFramesSkipped % 50 == 1) {
                        LOG_D(TAG_WHISPER, "VAD: skipped %d silent frames (rms=%.4f dB)",
                              impl_->silentFramesSkipped, vadResult.rmsLevelDb);
                    }
                }
            }

            impl_->buffer.push_back(data, static_cast<size_t>(dataCount));
            if (impl_->pauseCommitMode) {
                impl_->feedPauseVadLocked(data, dataCount, std::chrono::steady_clock::now());
            } else if (active) {
                impl_->lastVoiceAt = std::chrono::steady_clock::now();
                impl_->voicedSamples = impl_->totalSamples + dataCount;
            }

            impl_->totalSamples += dataCount;
            ++impl_->streamRevision;
        }
        const auto pushUs = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - pushStart).count();
        impl_->recordPushUs(pushUs);
        impl_->streamCv.notify_one();
        return 0;
    }

    std::string WhisperEngine::getPartial() {
        const auto failure = impl_->getInferenceFailure();
        if (!failure.empty()) throw std::runtime_error(failure);
        if (impl_->lifecycle.isClosing()) return "";
        if (impl_->checkCancelled()) return R"({"partial":"","cancelled":true})";
        // Non-blocking: returns the last worker-published partial. No model
        // access, no lock shared with inference.
        std::lock_guard<std::mutex> lock(impl_->partialMutex);
        return impl_->publishedPartial;
    }

    std::string WhisperEngine::takeCommittedFinal() {
        if (!impl_->getInferenceFailure().empty()) return "";
        if (impl_->lifecycle.isClosing()) return "";
        std::lock_guard<std::mutex> lock(impl_->partialMutex);
        if (impl_->finalNotices.empty()) return "";
        std::string result = std::move(impl_->finalNotices.front());
        impl_->finalNotices.pop_front();
        return result;
    }

    std::string WhisperEngine::finalize() {
        std::lock_guard<std::mutex> transition(impl_->transitionMutex);
        impl_->stopWorker(/*abortInFlight=*/false);
        Impl::ProcessingGuard guard(impl_.get());
        if (!guard.acquired()) return R"({"cancelled": true, "text": ""})";
        if (!impl_->initialized) {
            impl_->setError("Not initialized");
            return "";
        }
        if (impl_->checkCancelled()) return R"({"cancelled": true, "text": ""})";
        if (!impl_->getInferenceFailure().empty()) return "";

        auto start = std::chrono::steady_clock::now();

        // A previous batch/finalize call may have left segments behind; the
        // tail call below clears them again, but an empty tail must never
        // serialize stale text.
        impl_->segments.clear();

        if (impl_->pauseCommitMode) {
            // Flush queued utterance windows and the currently open utterance
            // through the same utterance decoder/committer. Silence-only tails
            // perform no inference.
            size_t finalizedWindows = 0;
            for (;;) {
                Impl::UtteranceWindow window;
                bool hasWindow = false;
                {
                    std::lock_guard<std::mutex> lock(impl_->streamMutex);
                    if (!impl_->readyUtterances.empty()) {
                        window = impl_->readyUtterances.front();
                        impl_->readyUtterances.pop_front();
                        hasWindow = true;
                    } else if (impl_->utteranceOpen) {
                        const int64_t end = std::min<int64_t>(
                            impl_->totalSamples,
                            impl_->voicedSamples + impl_->vadPostContextSamples);
                        if (end > impl_->openStartSamples) {
                            window.startSamples = impl_->openStartSamples;
                            window.endSamples = end;
                            window.readyAt = std::chrono::steady_clock::now();
                            hasWindow = true;
                        }
                        impl_->utteranceOpen = false;
                    } else {
                        break;
                    }
                }
                if (!hasWindow) continue;
                // Deliver the flushed tail through the same committed-final
                // queue as live pauses so pollers never miss the last utterance.
                const bool ok = impl_->decodeAndCommitUtterance(window, true);
                if (!ok) {
                    if (!impl_->getInferenceFailure().empty()) return "";
                    if (impl_->checkCancelled()) {
                        return R"({"cancelled": true, "text": ""})";
                    }
                    continue;
                }
                ++finalizedWindows;
            }
            if (!impl_->getInferenceFailure().empty()) return "";
            if (impl_->checkCancelled()) {
                return R"({"cancelled": true, "text": ""})";
            }
            {
                std::lock_guard<std::mutex> lock(impl_->streamMutex);
                const size_t left = impl_->buffer.size();
                if (left > 0) {
                    impl_->buffer.clear();
                    impl_->streamedBaseSamples += static_cast<int64_t>(left);
                }
                impl_->readyUtterances.clear();
                impl_->utteranceOpen = false;
                impl_->openStartSamples = 0;
                impl_->vadFrame.fill(0.0f);
                impl_->vadFrameFill = 0;
                impl_->vadProcessedSamples = impl_->totalSamples;
                impl_->silenceRunSamples = 0;
                impl_->pendingQuietOnset = false;
                impl_->pendingQuietOnsetFrameStartSamples = 0;
                impl_->resetNoiseFloor();
                impl_->voicedSamples = impl_->streamedBaseSamples;
                impl_->promotedThroughSamples = std::max(
                    impl_->promotedThroughSamples, impl_->streamedBaseSamples);
                impl_->samplesAtLastPartial = impl_->totalSamples;
                impl_->audioGate.reset();
                impl_->lastVoiceAt = {};
                impl_->lastPartialAt = {};
                impl_->lastPromoteAt = {};
            }
            {
                // Keep finalNotices: any committed utterance the poller has
                // not drained yet (including the tail just enqueued) must
                // still be delivered exactly once.
                std::lock_guard<std::mutex> plock(impl_->partialMutex);
                impl_->publishedPartial.clear();
            }
            LOG_I(TAG_WHISPER,
                  "Streaming finalize committed: windows=%zu segments=%zu",
                  finalizedWindows, impl_->streamedSegments.size());
        } else {
            // Process remaining buffer (single inference over the tail).
            int64_t finalizeBaseSamples = 0;
            size_t finalizeTailSamples = 0;
            {
                std::lock_guard<std::mutex> lock(impl_->streamMutex);
                finalizeBaseSamples = impl_->streamedBaseSamples;
                impl_->finalizeScratch.clear();
                if (impl_->buffer.size() > 0) {
                    finalizeTailSamples = impl_->buffer.size();
                    impl_->finalizeScratch.resize(impl_->buffer.size());
                    impl_->buffer.peek_front(impl_->finalizeScratch.data(), impl_->buffer.size());
                    impl_->buffer.clear();
                }
            }
            if (!impl_->finalizeScratch.empty()) {
                // Pad if too short for Whisper
                size_t minSize = WHISPER_RATE / 2;  // 0.5 seconds minimum
                if (impl_->finalizeScratch.size() < minSize) {
                    impl_->finalizeScratch.resize(minSize, 0.0f);
                }

                impl_->runInference(
                    impl_->finalizeScratch.data(),
                    static_cast<int>(impl_->finalizeScratch.size()), false,
                    nullptr, /*streamingParams=*/false);
                if (!impl_->getInferenceFailure().empty()) return "";
                if (impl_->checkCancelled()) {
                    return R"({"cancelled": true, "text": ""})";
                }

                // The finalize tail is a new window starting at the ring buffer's
                // session offset. Shift, clamp and deduplicate it exactly like a
                // promoted window so the result is one ordered session timeline.
                const int64_t baseMs =
                    finalizeBaseSamples * 1000 / WHISPER_RATE;
                const int64_t windowMs =
                    static_cast<int64_t>(impl_->finalizeScratch.size()) * 1000 / WHISPER_RATE;
                const size_t capturedCount = impl_->segments.size();
                const size_t accepted = Impl::commitSegments(
                    impl_->streamedSegments, std::move(impl_->segments),
                    baseMs, windowMs);
                impl_->segments.clear();
                LOG_I(TAG_WHISPER,
                      "Streaming finalize committed: base=%lldms window=%lldms accepted=%zu/%zu",
                      static_cast<long long>(baseMs),
                      static_cast<long long>(windowMs), accepted, capturedCount);
            }
            if (finalizeTailSamples > 0) {
                std::lock_guard<std::mutex> lock(impl_->streamMutex);
                impl_->promotedThroughSamples = std::max<int64_t>(
                    impl_->promotedThroughSamples,
                    finalizeBaseSamples + static_cast<int64_t>(finalizeTailSamples));
                impl_->streamedBaseSamples += static_cast<int64_t>(finalizeTailSamples);
            }
        }

        // The committed stream now includes every promoted window and the
        // finalize tail; a later push continues on the same timeline.
        const auto& allSegments = impl_->streamedSegments;
        std::string text;
        for (const auto& s : allSegments) {
            if (!text.empty()) text += " ";
            text += s.text;
        }

        auto end = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        // Keep streaming functional if the caller pushes more audio after
        // finalize without resetting.
        impl_->startWorker();

        return JsonUtils::buildTranscriptJson(
            text,
            allSegments,
            impl_->detectedLang.empty() ? impl_->config.language : impl_->detectedLang,
            ms
        );
    }

    bool WhisperEngine::resetChecked() { return impl_->safeReset(); }

    void WhisperEngine::reset() { (void)resetChecked(); }

    void WhisperEngine::release() { impl_->doRelease(); }

    std::string WhisperEngine::transcribeBatch(const int16_t* samples, int count, int sampleRate) {
        if (!samples || count <= 0 || sampleRate <= 0) {
            impl_->setError("Invalid PCM16 batch input");
            return "";
        }
        std::vector<float> f(count);
        AudioUtils::int16ToFloat(samples, f.data(), count);
        return transcribeBatchFloat(f.data(), count, sampleRate);
    }

    std::string WhisperEngine::transcribeBatchFloat(const float* samples, int count, int sampleRate) {
        PROFILE_SCOPE("WhisperEngine::transcribeBatchFloat");

        Impl::ProcessingGuard guard(impl_.get());
        if (!guard.acquired()) return R"({"cancelled": true, "text": ""})";
        if (!impl_->initialized) { impl_->setError("Not initialized"); return ""; }
        if (!samples || count <= 0 || sampleRate <= 0) {
            impl_->setError("Invalid float batch input");
            return "";
        }
        const auto pcmStatus = AudioUtils::validateFinitePcm(samples, static_cast<size_t>(count));
        if (pcmStatus != AudioStatus::OK) {
            impl_->setError(std::string("Invalid float batch audio: ") + audioStatusMessage(pcmStatus));
            return "";
        }

        // Fresh cooperative-cancellation scope for this decode. The engine's
        // own cancelled_ flag (checked by checkCancelled) stays authoritative
        // for cancellation requested before this call.
        impl_->cancelToken.reset();

        impl_->resetState();
        auto start = std::chrono::steady_clock::now();

        std::vector<float> processBuffer;
        if (sampleRate != WHISPER_RATE) {
            processBuffer = AudioUtils::resample(samples, count, sampleRate, WHISPER_RATE);
            if (processBuffer.empty()) {
                impl_->setError("Batch resample failed");
                return "";
            }
        } else {
            processBuffer.assign(samples, samples + count);
        }

        std::string text = impl_->runInference(processBuffer.data(), static_cast<int>(processBuffer.size()), false, nullptr, /*streamingParams=*/false);
        if (!impl_->getInferenceFailure().empty()) return "";
        if (impl_->checkCancelled()) {
            return R"({"cancelled": true, "text": ""})";
        }
        impl_->progress.reportDone();

        auto end = std::chrono::steady_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        // Log VAD stats if any frames were skipped
        if (impl_->silentFramesSkipped > 0) {
            LOG_I(TAG_WHISPER, "VAD stats: skipped %d silent frames", impl_->silentFramesSkipped);
        }

        return JsonUtils::buildTranscriptJson(text, impl_->segments,
                impl_->detectedLang.empty() ? impl_->config.language : impl_->detectedLang, ms);
    }

std::string WhisperEngine::getRuntimeDescription() const {
    auto guard = impl_->lifecycle.tryAcquire();
    return guard && impl_->initialized ? impl_->runtimeDescription : "";
}

bool WhisperEngine::isInitialized() const { return impl_->initialized; }
bool WhisperEngine::isProcessing() const { return impl_->isProcessing(); }
std::string WhisperEngine::getLastError() const { return impl_->getError(); }

void WhisperEngine::onCancellationRequested() { impl_->cancelToken.request(); }

void WhisperEngine::setProgressFd(int fd) { impl_->progress.reattach(fd); }
int WhisperEngine::getModelType() const {
    Impl::ProcessingGuard guard(impl_.get());
    return guard.acquired() && impl_->ctx ? impl_->api->whisper_model_type(impl_->ctx) : -1;
}

std::string WhisperEngine::getVersion() { return "whisper.cpp"; }
bool WhisperEngine::isAvailable() { return true; }

std::string WhisperEngine::getDetectedLanguage() const {
    Impl::ProcessingGuard guard(impl_.get());
    if (!guard.acquired()) return "";
    return impl_->detectedLang;
}

std::string WhisperEngine::getStreamingLanguage() const {
    std::lock_guard<std::mutex> lock(impl_->partialMutex);
    if (!impl_->languageCheckError.empty()) throw std::runtime_error(impl_->languageCheckError);
    return impl_->languageCache.empty() ? impl_->checkedLanguage : impl_->languageCache;
}

std::string WhisperEngine::detectLanguageOnly(const int16_t* samples, int count, int sampleRate) {
    // Validate inputs BEFORE acquiring lock
    if (!samples || count <= 0) {
        impl_->setError("Invalid audio data");
        return "";
    }

    Impl::ProcessingGuard guard(impl_.get());
    if (!guard.acquired()) {
        impl_->setError("Engine is being released");
        return "";
    }

    if (!impl_->initialized || !impl_->ctx) {
        impl_->setError("Not initialized");
        return "";
    }

    // Check cancellation
    if (impl_->checkCancelled()) {
        return "";
    }

    // Convert to float
    std::vector<float> floatSamples(count);
    for (int i = 0; i < count; ++i) {
        floatSamples[i] = samples[i] / 32768.0f;
    }

    // Resample if needed - use AudioUtils (same as rest of codebase)
    std::vector<float> resampled;
    const float* audioData = floatSamples.data();
    int audioCount = count;

    if (sampleRate != WHISPER_RATE) {
        resampled = AudioUtils::resample(floatSamples.data(), count, sampleRate, WHISPER_RATE);
        if (resampled.empty()) {
            impl_->setError("Resampling failed");
            return "";
        }
        audioData = resampled.data();
        audioCount = static_cast<int>(resampled.size());
    }

    // Check cancellation before heavy work
    if (impl_->checkCancelled()) {
        return "";
    }

    // Run mel spectrogram, then LID-only detection. In auto mode a failed
    // backend re-opens the verified model on the next backend and retries.
    int langId = -1;
    for (;;) {
        clearCoreError();
        if (impl_->api->whisper_pcm_to_mel(impl_->ctx, audioData, audioCount, impl_->config.numThreads) != 0) {
            if (impl_->checkCancelled()) return "";
            const std::string coreError = coreErrorText();
            std::string failure = "Failed to compute mel spectrogram";
            if (!coreError.empty()) failure += " (" + coreError + ")";
            std::string fallbackError;
            if (impl_->fallbackToNextBackend(failure, &fallbackError)) continue;
            impl_->setError(failure);
            return "";
        }
        if (impl_->checkCancelled()) return "";
        std::vector<float> langProbs(impl_->api->whisper_lang_max_id() + 1, 0.0f);
        clearCoreError();
        langId = impl_->api->whisper_lang_auto_detect(impl_->ctx, 0, impl_->config.numThreads, langProbs.data());
        if (langId >= 0) break;
        if (impl_->checkCancelled()) return "";
        const std::string coreError = coreErrorText();
        std::string failure = "Language detection failed";
        if (!coreError.empty()) failure += " (" + coreError + ")";
        std::string fallbackError;
        if (impl_->fallbackToNextBackend(failure, &fallbackError)) continue;
        impl_->setError(failure);
        return "";
    }

    const char* langStr = impl_->api->whisper_lang_str(langId);
    if (!langStr) {
        impl_->setError("Unknown language ID");
        return "";
    }

    impl_->detectedLang = langStr;
    LOG_D(TAG_WHISPER, "Detected language: %s (id=%d)", langStr, langId);
    return langStr;
}

void WhisperEngine::setChunkParams(int chunkMs, int overlapMs) {
    Impl::ProcessingGuard guard(impl_.get());
    if (!guard.acquired()) return;
    impl_->applyStreamingGeometry(chunkMs, overlapMs);
}

EngineCapability WhisperEngine::getCapabilities() const {
    return EngineCapability::BATCH_TRANSCRIPTION |
           EngineCapability::STREAMING_PUSH |
           EngineCapability::PARTIAL_RESULTS |
           EngineCapability::SEGMENT_TIMESTAMPS |
           EngineCapability::WORD_TIMESTAMPS |
           EngineCapability::LANGUAGE_DETECTION |
           EngineCapability::TRANSLATION |
           EngineCapability::SEGMENT_CONFIDENCE;
}

std::vector<std::string> WhisperEngine::getSupportedLanguages() const {
    // Whisper supports these languages
    return {
        "auto", "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt",
        "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi",
        "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta",
        "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml", "cy"
    };
}

#else // !WHISPER_AVAILABLE

    struct WhisperEngine::Impl { std::string lastError = "Whisper not compiled"; };
WhisperEngine::WhisperEngine() : impl_(std::make_unique<Impl>()) {}
WhisperEngine::~WhisperEngine() = default;
bool WhisperEngine::initialize(const EngineConfig&) { SET_ERROR(impl_->lastError); return false; }
std::string WhisperEngine::getRuntimeDescription() const { return ""; }
int WhisperEngine::pushAudio(const int16_t*, int, int) { return -1; }
int WhisperEngine::pushAudioFloat(const float*, int) { return -1; }
std::string WhisperEngine::getPartial() { return ""; }
std::string WhisperEngine::takeCommittedFinal() { return ""; }
std::string WhisperEngine::finalize() { return ""; }
void WhisperEngine::reset() {}
bool WhisperEngine::resetChecked() { return false; }
void WhisperEngine::release() {}
std::string WhisperEngine::transcribeBatch(const int16_t*, int, int) { return ""; }
std::string WhisperEngine::transcribeBatchFloat(const float*, int, int) { return ""; }
std::string WhisperEngine::getRuntimeDescription() const {
    auto guard = impl_->lifecycle.tryAcquire();
    return guard && impl_->initialized ? impl_->runtimeDescription : "";
}

bool WhisperEngine::isInitialized() const { return false; }
bool WhisperEngine::isProcessing() const { return false; }
std::string WhisperEngine::getLastError() const { return impl_->lastError; }
int WhisperEngine::getModelType() const { return -1; }
std::string WhisperEngine::getVersion() { return "not available"; }
bool WhisperEngine::isAvailable() { return false; }
std::string WhisperEngine::detectLanguageOnly(const int16_t*, int, int) { return ""; }
std::string WhisperEngine::getStreamingLanguage() const { return ""; }

#endif

} // namespace stt
