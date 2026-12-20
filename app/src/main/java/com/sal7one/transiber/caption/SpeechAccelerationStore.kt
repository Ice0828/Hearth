package com.sal7one.transiber.caption

import android.content.Context
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.sal7one.common_jni.engine.whisper.WhisperAcceleration
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/** Independent per-engine choices; opening settings never probes a graphics driver. */
internal object SpeechAccelerationStore {
    private val Context.accelerationDataStore by preferencesDataStore(name = "speech_acceleration")

    fun choices(engine: CaptionEngineChoice): List<String> = when (engine) {
        // "auto" is the runtime's own NPU -> Vulkan -> CPU chain; the single-backend ids
        // force one placement, so the chips never say CPU while NPU is doing the work.
        CaptionEngineChoice.WHISPER -> listOf("auto", "npu", "vulkan", "cpu")
        CaptionEngineChoice.COHERE,
        CaptionEngineChoice.FUNASR_MLT, CaptionEngineChoice.VOXTRAL -> listOf("cpu", "vulkan")
        CaptionEngineChoice.COHERE_V2 -> listOf("cpu", "vulkan", "npu")
        CaptionEngineChoice.TRANSCRIBEPSY -> listOf("cpu", "vulkan", "opencl")
        else -> listOf("cpu")
    }

    /** An unset preference keeps the behaviour the engine already had; choices() lists it first. */
    fun defaultFor(engine: CaptionEngineChoice): String =
        if (engine == CaptionEngineChoice.WHISPER) "auto" else "cpu"

    /**
     * Whisper used to offer only cpu/vulkan and sent "cpu" as AUTO, so an old stored "cpu"
     * meant the NPU chain. Writes go to a new key, and reads fall back to the old one with
     * that meaning, so nobody silently drops from the NPU to CPU-only inference.
     */
    private fun preferenceName(engine: CaptionEngineChoice): String =
        if (engine == CaptionEngineChoice.WHISPER) "WHISPER.mode" else engine.name

    /** Read-side migration for the retired Whisper key; nothing is rewritten on disk. */
    fun legacyWhisperChoice(stored: String?): String? = when (stored) {
        "cpu" -> "auto"
        "vulkan" -> "vulkan"
        else -> null
    }

    /** The single preferences file, exposed so tests can seed legacy values and clear state. */
    internal fun preferences(context: Context) = context.applicationContext.accelerationDataStore

    fun selected(context: Context, engine: CaptionEngineChoice) =
        preferences(context).data.map { prefs ->
            val stored = prefs[stringPreferencesKey(preferenceName(engine))]?.takeIf { it in choices(engine) }
            val legacy = if (engine == CaptionEngineChoice.WHISPER)
                legacyWhisperChoice(prefs[stringPreferencesKey(engine.name)])?.takeIf { it in choices(engine) }
            else null
            stored ?: legacy ?: defaultFor(engine)
        }

    suspend fun current(context: Context, engine: CaptionEngineChoice): String = selected(context, engine).first()

    suspend fun save(context: Context, engine: CaptionEngineChoice, id: String) {
        require(id in choices(engine)) { "Unsupported ${engine.name} acceleration: $id" }
        preferences(context).edit { it[stringPreferencesKey(preferenceName(engine))] = id }
    }
}

/** One-to-one from a stored choice id; unset or unknown ids keep the automatic chain. */
internal fun whisperAcceleration(id: String?): WhisperAcceleration = when (id) {
    "npu" -> WhisperAcceleration.NPU
    "vulkan" -> WhisperAcceleration.VULKAN
    "cpu" -> WhisperAcceleration.CPU
    else -> WhisperAcceleration.AUTO
}
