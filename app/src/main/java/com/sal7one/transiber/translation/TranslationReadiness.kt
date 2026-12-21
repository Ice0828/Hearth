package com.sal7one.transiber.translation

import android.content.Context
import com.sal7one.common_jni.translation.TranslationCatalog
import com.sal7one.transiber.byok.ByokPolicy
import java.io.File

internal enum class TranslationSetupFailureKind {
    TRANSLATOR_NOT_READY,
    TARGET_UNSUPPORTED,
    SPOKEN_LANGUAGE_REQUIRED,
}

internal class TranslationSetupFailure(
    val kind: TranslationSetupFailureKind,
    message: String,
) : Exception(message)

private fun fail(kind: TranslationSetupFailureKind, message: String): Nothing =
    throw TranslationSetupFailure(kind, message)

/** Presence and request-contract checks only: never downloads, sends text or opens model weights. */
internal suspend fun checkTranslationSetup(context: Context, localId: String, providerId: String, source: String, target: String): String {
    val knownSource = source !in setOf("auto", "model", "und", "mul", "")
    if (source == target) return "$source → $target · original text (same language)"
    if (providerId != "local") {
        if (!ByokPolicy.FEATURE_BYOK) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Cloud translation is unavailable in the offline build.")
        val provider = ConversationTranslationSettings.provider(providerId)
            ?: fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Unknown translation provider: $providerId")
        val connection = ConversationTranslationSettings.connection(context, provider)
        val languages = ConversationTranslationSettings.capabilities(context, provider)
            ?: fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Check ${provider.label} languages in Translation settings first.")
        if (!knownSource && !provider.autoSource)
            fail(TranslationSetupFailureKind.SPOKEN_LANGUAGE_REQUIRED, "Choose a spoken language; ${provider.label} cannot detect it for translation.")
        if (target !in languages.targetLanguages || (knownSource && !languages.supports(source, target)))
            fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "${provider.label} does not support $source → $target.")
        // Validate the real request contract without sending text or testing billing.
        if (knownSource) CloudTranslationProtocol.translateRequest(connection, "Setup check", source, target, languages)
        else CloudTranslationProtocol.translateAutoRequest(connection, "Setup check", target, languages)
        return "${provider.label} · saved connection and supported languages"
    }
    com.sal7one.transiber.runtime.LocalModelPolicy.requireAllowed(context, "translation")
    if (localId == TranslationOptions.ML_KIT) {
        if (!PlatformTranslation.available) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "ML Kit is unavailable in this build. Select an imported local translator.")
        if (target !in TranslationOptions.mlKitCodes || (knownSource && source !in TranslationOptions.mlKitCodes))
            fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "ML Kit does not support $source → $target.")
        val required = if (knownSource) setOf(source, target) else setOf(target)
        val missing = required - PlatformTranslation.installed()
        if (missing.isNotEmpty()) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Download ML Kit language packs in Models: ${missing.joinToString()}")
        return "ML Kit packs installed${if (!knownSource) " · source pack must match detected speech" else ""}"
    }
    if (localId.isBlank()) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Choose a local translator in Live captions → Speech & translation.")
    MarianPackage.find(localId)?.let { pair ->
        if (target != pair.target || (knownSource && source != pair.source))
            fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "Marian / OPUS-MT ${pair.source} → ${pair.target} does not support $source → $target.")
        requireMarianPresence(context, pair)
        return "Marian / OPUS-MT · $source → $target · pinned components present"
    }
    com.sal7one.transiber.translation.MarianCascade.find(localId)?.let { route ->
        if (target != route.target || (knownSource && source != route.source))
            fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "Marian via English ${route.source} → ${route.target} does not support $source → $target.")
        requireMarianPresence(context, route.first)
        requireMarianPresence(context, route.second)
        return "Marian / OPUS-MT · $source → English → $target · both packages present"
    }
    com.sal7one.common_jni.translation.Ct2Catalog.find(localId)?.let { spec ->
        Ct2Package.requireRuntime(context)
        if (target !in spec.targets || (knownSource && !spec.supports(source, target)))
            fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "${spec.label} does not support $source → $target")
        if (!Ct2Package.installed(context, spec)) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Install ${spec.label} in Models → Translation")
        return "${spec.label} · CPU · pinned components present"
    }
    val model = TranslationCatalog.models.firstOrNull { it.id == localId }
        ?: fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Unknown local translation model: $localId. Choose an installed translator in Models → Translation.")
    if (target !in model.targetLanguages || (knownSource && !model.supports(source, target)))
        fail(TranslationSetupFailureKind.TARGET_UNSUPPORTED, "${model.label} does not support $source → $target.")
    if (LocalTranslationModels(File(context.filesDir, "translation-models")).installed().none { it.id == localId })
        fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY, "Download or import ${model.label} in Models → Translation.")
    return "${model.label} · $source → $target"
}

/** Registration alone cannot keep a deleted/truncated package ready; full hashes remain at model open. */
private fun requireMarianPresence(context: Context, pair: MarianPackage.Pair) {
    val model = MarianPackage.installed(context, pair)
    if (!(model != null && File(model.path).isDirectory && pair.parts.all { part ->
        File(model.path, part.fileName).let { it.isFile && it.length() == part.bytes }
    })) fail(TranslationSetupFailureKind.TRANSLATOR_NOT_READY,
        "Download and install Marian ${pair.source} → ${pair.target} in Models → Translation; required model files are missing or incomplete.")
}
