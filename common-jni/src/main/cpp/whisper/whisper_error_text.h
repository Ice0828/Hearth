#ifndef HEARTH_WHISPER_ERROR_TEXT_H
#define HEARTH_WHISPER_ERROR_TEXT_H

#include <cctype>
#include <string>

namespace stt {

inline bool whisperErrorContainsIgnoreCase(const std::string& haystack, const char* needle) {
    std::string lowered;
    lowered.reserve(haystack.size());
    for (const char c : haystack) {
        lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    std::string target;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(needle); *p; ++p) {
        target.push_back(static_cast<char>(std::tolower(*p)));
    }
    return lowered.find(target) != std::string::npos;
}

/**
 * Turn a raw Whisper backend failure into an actionable user-facing message.
 * Missing/invalid DSO errors from whisper_runtime.h and every non-NPU backend
 * stay byte-for-byte identical so existing UI/tests keep their wording.
 */
inline std::string whisperErrorText(const std::string& id, const std::string& what) {
    if (id != "npu") return what;
    if (what.find("Whisper Hexagon NPU runtime is unavailable") != std::string::npos ||
        what.find("Whisper Hexagon NPU runtime version") != std::string::npos ||
        what.find("Whisper Hexagon NPU unavailable") != std::string::npos) {
        return what;
    }
    const bool htpStartFailure =
        whisperErrorContainsIgnoreCase(what, "iface start failed") ||
        whisperErrorContainsIgnoreCase(what, "failed to start session") ||
        whisperErrorContainsIgnoreCase(what, "HTP0") ||
        whisperErrorContainsIgnoreCase(what, "0x80000402") ||
        whisperErrorContainsIgnoreCase(what, "ENOMEMORY");
    if (htpStartFailure) {
        return "Whisper Hexagon NPU could not start HTP0: " + what +
            ". The Hexagon NPU (HTP/VTCM) may already be in use, for example by Cohere NPU in this "
            "app session or by another app. Fully close and reopen Hearth and retry, or choose "
            "Vulkan or CPU.";
    }
    return "Whisper Hexagon NPU unavailable: " + what;
}

} // namespace stt

#endif // HEARTH_WHISPER_ERROR_TEXT_H
