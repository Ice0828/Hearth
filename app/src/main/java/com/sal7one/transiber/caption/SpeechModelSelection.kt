package com.sal7one.transiber.caption

import com.sal7one.common_jni.language.LanguageCatalog
import com.sal7one.common_jni.speech.SpeechLanguage
import com.sal7one.common_jni.speech.SpeechProfile
import com.sal7one.transiber.byok.CloudConfigStore.SttMode
import com.sal7one.transiber.byok.OpenAiAudioClient
import com.sal7one.transiber.translation.TranslationOptions

// Engine selection and preference restoration both happen before the installed model loads.
// All the profiles for each explicit-language engine share their spoken languages.
private val explicitSources = SpeechProfile.entries.filterNot { it.capabilities.automaticSourceLanguage }
    .associate { it.captionEngine to it.capabilities.sourceLanguages }

/** Null leaves automatic detection and fixed-language models on their existing paths. */
internal fun CaptionOverlayConfig.requiredSpokenLanguage(forEngine: CaptionEngineChoice = engine): String? {
    val languages = explicitSources[forEngine] ?: return null
    if (streamLanguage in languages) return streamLanguage
    SpeechLanguage.normalize(streamLanguage).takeIf { it in languages }?.let { return it }

    // Repair old Auto selections. A single-direction translator gives a better default
    // than picking the first language alphabetically. Never change the selected translator.
    if (mode == CaptionMode.TRANSLATE) {
        if (textTranslationProviderId in setOf("", "local") && localTranslationModelId.isNotEmpty() &&
            localTranslationModelId != TranslationOptions.ML_KIT) {
            TranslationOptions.sourceLanguages(localTranslationModelId).singleOrNull()?.let { source ->
                if (source in languages && TranslationOptions.supports(localTranslationModelId, source, target.languageTag))
                    return source
            }
        }
        val preferred = if (target.languageTag == "en") "ar" else "en"
        if (preferred in languages) return preferred
    }
    return languages.first()
}

/** Auto and fixed-model placeholders are never remembered as an explicit spoken-language choice. */
internal fun isRememberedSpokenLanguage(code: String): Boolean =
    code.trim().let { it.isNotEmpty() && it !in setOf("auto", "model", "und", "mul") }

/**
 * Carries the user's spoken-language choice onto a new speech engine or model:
 * 1. keep the current choice when the target accepts it;
 * 2. otherwise restore the last explicitly chosen language when accepted;
 * 3. otherwise fall back to the existing engine/model default ([requiredSpokenLanguage] or Auto).
 */
internal fun CaptionOverlayConfig.carrySpokenLanguage(
    forEngine: CaptionEngineChoice,
    accepts: (String) -> Boolean,
    fallback: String? = null,
): String {
    fun accepted(code: String): String? {
        val raw = code.trim()
        if (raw.isEmpty()) return null
        val normalized = SpeechLanguage.normalize(raw)
        return when {
            accepts(normalized) -> normalized
            raw != normalized && accepts(raw) -> raw
            else -> null
        }
    }
    accepted(streamLanguage)?.let { return it }
    rememberedSpokenLanguage.takeIf(::isRememberedSpokenLanguage)?.let { remembered ->
        accepted(remembered)?.let { return it }
    }
    return fallback ?: requiredSpokenLanguage(forEngine) ?: "auto"
}

internal fun CaptionOverlayConfig.selectSpokenLanguage(code: String): CaptionOverlayConfig {
    // An open picker can outlive a model switch. Ignore its stale Auto callback.
    if (explicitSources[engine]?.contains(code) == false) return this
    val selected = if (code == "model") "auto" else code
    val remembered = if (isRememberedSpokenLanguage(selected)) SpeechLanguage.normalize(selected) else rememberedSpokenLanguage
    return copy(streamLanguage = selected, rememberedSpokenLanguage = remembered)
}

/** Explicit STT activation changes only that stage and preserves or restores a supported spoken-language choice. */
internal fun activateSpeechModel(previous: CaptionOverlayConfig, profile: SpeechProfile, modelId: String): CaptionOverlayConfig {
    val source = previous.carrySpokenLanguage(profile.captionEngine, accepts = profile::acceptsSource)
    return previous.copy(engine = profile.captionEngine, modelId = modelId, streamLanguage = source)
}

/** Catalog Whisper activation remembers the user's language instead of forcing Auto on every model change. */
internal fun CaptionOverlayConfig.activateWhisperModel(modelId: String, acceptedLanguages: Set<String>): CaptionOverlayConfig {
    val source = carrySpokenLanguage(CaptionEngineChoice.WHISPER, accepts = { code ->
        val normalized = SpeechLanguage.normalize(code)
        normalized == "auto" || code in acceptedLanguages || normalized in acceptedLanguages
    })
    return copy(engine = CaptionEngineChoice.WHISPER, modelId = modelId, streamLanguage = source)
}

/** Engine-level acceptance before a concrete model is chosen; used only to carry/restore a stored choice. */
private fun CaptionEngineChoice.acceptsSpokenLanguage(
    code: String,
    config: CaptionOverlayConfig,
    mode: SttMode,
): Boolean {
    val normalized = SpeechLanguage.normalize(code)
    val backend = speechBackend
    return when {
        this == CaptionEngineChoice.CLOUD -> {
            val defaultModel = if (mode == SttMode.BATCH) OpenAiAudioClient.DEFAULT_TRANSCRIPTION_MODEL else ""
            CaptionLanguages.source(config.copy(engine = this, modelId = defaultModel), mode).accepts(normalized)
        }
        backend != null -> {
            val profiles = SpeechProfile.entries.filter { it.backend == backend }
            (normalized == "auto" && profiles.any { it.capabilities.automaticSourceLanguage }) ||
                profiles.any { normalized in it.capabilities.sourceLanguages }
        }
        this == CaptionEngineChoice.WHISPER || this == CaptionEngineChoice.VOSK ->
            normalized == "auto" || normalized in LanguageCatalog.whisperCodes
        else -> false
    }
}

internal fun CaptionOverlayConfig.carrySpokenLanguageToEngine(
    next: CaptionEngineChoice,
    mode: SttMode,
    provisional: CaptionOverlayConfig = copy(engine = next, modelId = if (engine == next) modelId else ""),
): String = carrySpokenLanguage(next, accepts = { code -> next.acceptsSpokenLanguage(code, provisional, mode) })
