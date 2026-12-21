package com.sal7one.transiber.caption

import com.sal7one.common_jni.engine.whisper.WhisperAcceleration

/** Which NPU family currently owns the process-wide Hexagon HTP/VTCM session. */
enum class NpuHtpOwner { WHISPER, COHERE }

/**
 * Process-wide Hexagon NPU ownership guard, kept as an app-level safety net.
 * Whisper Hexagon and Cohere NPU share one ggml-hexagon registry and one
 * process-lifetime HTP session, so sequential engine switches are allowed.
 * The guard only tracks a materially overlapping load: the owner is claimed
 * after a successful engine load and cleared when that engine is released
 * (normal stop, pause, shutdown or a cancelled load), so a conflicting
 * concurrent request still gets an actionable error instead of a raw HTP init
 * failure.
 */
object NpuHtpGuard {
    @Volatile var owner: NpuHtpOwner? = null
        internal set

    /** Clear ownership claimed by [claimed] once its engine has been released. */
    internal fun release(claimed: NpuHtpOwner?) {
        if (claimed != null && owner == claimed) owner = null
    }

    internal fun reset() {
        owner = null
    }
}

data class WhisperAccelerationPlan(
    val acceleration: WhisperAcceleration,
    val error: String?,
    val notice: String?,
)

const val WHISPER_NPU_CONFLICT_ERROR =
    "Whisper Hexagon NPU is unavailable in this app session: Cohere NPU has already claimed the " +
        "Hexagon NPU (HTP/VTCM). Fully close and reopen Hearth and start captions with Whisper on " +
        "Hexagon NPU, or choose Vulkan or CPU."

const val WHISPER_AUTO_CONFLICT_NOTICE =
    "Hexagon NPU is already in use by Cohere NPU in this app session, so Whisper is running on " +
        "Vulkan. Fully close and reopen Hearth to use Whisper on Hexagon NPU."

const val COHERE_NPU_CONFLICT_ERROR =
    "Cohere NPU is unavailable in this app session: Whisper Hexagon NPU has already claimed the " +
        "Hexagon NPU (HTP/VTCM). Fully close and reopen Hearth and start captions with Cohere on " +
        "NPU, or choose CPU."

private const val COHERE_FALLBACK_BASE =
    "Cohere NPU is unavailable, so captions are running on CPU. Fully close and reopen Hearth to retry it."

private const val FALLBACK_REASON_MAX_CHARS = 120

/**
 * Decide how Whisper's requested acceleration behaves under the current NPU
 * owner. An explicit NPU request from the second family fails before any native
 * engine is created; Auto switches to Vulkan with a visible notice.
 */
fun planWhisperAcceleration(
    requested: WhisperAcceleration,
    owner: NpuHtpOwner?,
): WhisperAccelerationPlan = when {
    owner == NpuHtpOwner.COHERE && requested == WhisperAcceleration.NPU ->
        WhisperAccelerationPlan(requested, error = WHISPER_NPU_CONFLICT_ERROR, notice = null)
    owner == NpuHtpOwner.COHERE && requested == WhisperAcceleration.AUTO ->
        WhisperAccelerationPlan(WhisperAcceleration.VULKAN, error = null, notice = WHISPER_AUTO_CONFLICT_NOTICE)
    else -> WhisperAccelerationPlan(requested, error = null, notice = null)
}

/** Cohere NPU cannot claim HTP/VTCM when Whisper Hexagon already did. */
fun cohereNpuConflictError(owner: NpuHtpOwner?): String? =
    if (owner == NpuHtpOwner.WHISPER) COHERE_NPU_CONFLICT_ERROR else null

/** A real Whisper Hexagon session reports its device as `Hexagon NPU: ...`. */
fun whisperResolvedOwner(executionInfo: String): NpuHtpOwner? =
    if (executionInfo.contains("Hexagon NPU", ignoreCase = true)) NpuHtpOwner.WHISPER else null

/**
 * Cohere only owns HTP/VTCM when NPU was requested and the runtime did not
 * transparently fall back to CPU (` · NPU unavailable, CPU fallback...`).
 */
fun cohereResolvedOwner(acceleration: String, executionInfo: String): NpuHtpOwner? =
    if (acceleration == "npu" && !executionInfo.contains("CPU fallback", ignoreCase = true)) {
        NpuHtpOwner.COHERE
    } else {
        null
    }

/**
 * Auto only falls back to Vulkan/CPU when Whisper's runtime could not take the
 * Hexagon NPU; make that visible instead of silently running slower.
 */
fun whisperAutoFallbackNotice(requested: WhisperAcceleration, executionInfo: String): String? {
    if (requested != WhisperAcceleration.AUTO) return null
    if (executionInfo.contains("Hexagon NPU", ignoreCase = true)) return null
    val placement = if (executionInfo.startsWith("Vulkan", ignoreCase = true)) "Vulkan" else "CPU"
    return "Hexagon NPU could not start, so Whisper is running on $placement instead. " +
        "Fully close and reopen Hearth to retry the Hexagon NPU."
}

/** Cohere's native adapter falls back to CPU in-process; report it and keep the label honest. */
fun cohereFallbackNotice(acceleration: String, executionInfo: String): String? {
    if (acceleration != "npu") return null
    if (!executionInfo.contains("CPU fallback", ignoreCase = true)) return null
    val marker = "CPU fallback"
    val markerIndex = executionInfo.indexOf(marker, ignoreCase = true)
    val rawReason = if (markerIndex >= 0) {
        executionInfo.substring(markerIndex + marker.length)
            .replace('\n', ' ')
            .trim()
            .removePrefix(":")
            .trim()
    } else {
        ""
    }
    val reason = if (rawReason.length > FALLBACK_REASON_MAX_CHARS) {
        rawReason.take(FALLBACK_REASON_MAX_CHARS - 1).trimEnd() + "…"
    } else {
        rawReason
    }
    return if (reason.isBlank()) COHERE_FALLBACK_BASE else "$COHERE_FALLBACK_BASE ($reason)"
}
