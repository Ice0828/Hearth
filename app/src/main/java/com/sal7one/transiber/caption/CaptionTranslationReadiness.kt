package com.sal7one.transiber.caption

import android.content.Context
import androidx.compose.runtime.*
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.sal7one.transiber.R as UiR
import com.sal7one.transiber.byok.CloudConfigStore
import com.sal7one.transiber.models.ModelRegistry
import com.sal7one.transiber.preferences.ModelSourceBindings
import com.sal7one.transiber.translation.ConversationTranslationSettings
import com.sal7one.transiber.translation.PlatformTranslation
import com.sal7one.transiber.translation.TranslationOptions
import com.sal7one.transiber.translation.TranslationSetupFailure
import com.sal7one.transiber.translation.TranslationSetupFailureKind
import com.sal7one.transiber.translation.checkTranslationSetup
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Structured reason translation cannot start, so UI never parses an English error message. */
internal enum class CaptionTranslationBlocker {
    NONE,
    SPOKEN_LANGUAGE_REQUIRED,
    TRANSLATOR_NOT_READY,
    TARGET_UNSUPPORTED,
    ENGINE_UNSUPPORTED,
    RUNTIME_UNAVAILABLE,
    UNKNOWN,
}

internal data class CaptionTranslationReadiness(
    val ready: Boolean = false,
    val checking: Boolean = false,
    val detail: String,
    val blocker: CaptionTranslationBlocker = CaptionTranslationBlocker.NONE,
)

internal class CaptionTranslationSetupException(
    val blocker: CaptionTranslationBlocker,
    message: String,
    cause: Throwable? = null,
) : Exception(message, cause)

/** Whisper publishes a session-level observation for the UI. Cloud providers can detect each caption's source. */
internal fun CaptionOverlayConfig.whisperNeedsSpokenLanguage(spoken: String): Boolean =
    engine == CaptionEngineChoice.WHISPER && spoken == "auto" &&
        ConversationTranslationSettings.provider(textTranslationProviderId)?.autoSource != true

/** Other speech adapters keep their existing source restrictions. */
internal fun captionRequiresKnownTranslationSource(engine: CaptionEngineChoice, cloudMode: CloudConfigStore.SttMode): Boolean =
    engine in setOf(CaptionEngineChoice.VOSK, CaptionEngineChoice.TRANSCRIBEPSY,
        CaptionEngineChoice.OMNILINGUAL, CaptionEngineChoice.VOXTRAL, CaptionEngineChoice.PHONON) ||
        engine == CaptionEngineChoice.CLOUD && cloudMode != CloudConfigStore.SttMode.STREAMING_SONIOX

/** Exactly the check used by shortcut/start preflight. No network, model inference or weight hashing. */
internal suspend fun checkCaptionTranslationSetup(
    context: Context,
    config: CaptionOverlayConfig,
    cloudMode: CloudConfigStore.SttMode,
    model: CaptionLanguageModel? = null,
): String = try {
    when (captionTranslationRoute(config, cloudMode)) {
        CaptionTranslationRoute.ORIGINAL -> "Original captions · ${config.source.label}"
        CaptionTranslationRoute.UNSUPPORTED -> throw CaptionTranslationSetupException(
            CaptionTranslationBlocker.ENGINE_UNSUPPORTED,
            "The selected speech path cannot translate with this setup. Choose a text translator or switch to original captions.")
        CaptionTranslationRoute.TEXT_TRANSLATOR -> {
            val resolvedModel = model ?: captionLanguageModel(context, config)
            val spoken = CaptionLanguages.effectiveSource(config, cloudMode, resolvedModel)
            if (config.whisperNeedsSpokenLanguage(spoken) ||
                (spoken == "auto" && captionRequiresKnownTranslationSource(config.engine, cloudMode))) {
                if (config.engine == CaptionEngineChoice.CLOUD && cloudMode == CloudConfigStore.SttMode.STREAMING_ASSEMBLYAI) {
                    throw CaptionTranslationSetupException(
                        CaptionTranslationBlocker.ENGINE_UNSUPPORTED,
                        "AssemblyAI's current speech adapter does not report the detected language or accept a spoken-language selection. Choose a speech engine that reports its language, or switch to original captions; changing the translation model will not fix this adapter limitation.")
                }
                val sourceChoices = CaptionLanguages.source(config, cloudMode, resolvedModel)
                if (!sourceChoices.allowsSelection) {
                    throw CaptionTranslationSetupException(
                        CaptionTranslationBlocker.ENGINE_UNSUPPORTED,
                        "This speech adapter needs a known spoken language for text translation. Set its supported spoken language or choose a speech engine that reports it.")
                }
                throw CaptionTranslationSetupException(
                    CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED,
                    "This speech adapter needs a known spoken language for text translation. Set its supported spoken language or choose a speech engine that reports it.")
            }
            checkTranslationSetup(context, config.localTranslationModelId, config.textTranslationProviderId.ifBlank { "local" }, spoken, config.target.languageTag)
        }
        CaptionTranslationRoute.ENGLISH_PIVOT, CaptionTranslationRoute.ENGLISH_TEXT ->
            checkTranslationSetup(context, TranslationOptions.MARIAN_EN_AR, "local", "en", "ar")
        else -> {
            if (config.target.languageTag !in CaptionLanguages.target(config, cloudMode, model = model ?: CaptionLanguageModel(config.modelId)).codes) {
                throw CaptionTranslationSetupException(
                    CaptionTranslationBlocker.TARGET_UNSUPPORTED,
                    "Unsupported translation target: ${config.target.languageTag}")
            }
            "Speech engine translation → ${config.target.label}"
        }
    }
} catch (error: CaptionTranslationSetupException) {
    throw error
} catch (error: TranslationSetupFailure) {
    throw CaptionTranslationSetupException(
        when (error.kind) {
            TranslationSetupFailureKind.SPOKEN_LANGUAGE_REQUIRED -> CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED
            TranslationSetupFailureKind.TARGET_UNSUPPORTED -> CaptionTranslationBlocker.TARGET_UNSUPPORTED
            TranslationSetupFailureKind.TRANSLATOR_NOT_READY -> CaptionTranslationBlocker.TRANSLATOR_NOT_READY
        },
        error.message ?: error.toString(),
        error,
    )
}

internal suspend fun readCaptionTranslationReadiness(check: suspend () -> String): CaptionTranslationReadiness = try {
    CaptionTranslationReadiness(ready = true, detail = check())
} catch (error: CaptionTranslationSetupException) {
    CaptionTranslationReadiness(detail = error.message ?: error.toString(), blocker = error.blocker)
} catch (error: CancellationException) {
    throw error
} catch (error: Exception) {
    CaptionTranslationReadiness(detail = error.message ?: error.toString(), blocker = CaptionTranslationBlocker.TRANSLATOR_NOT_READY)
} catch (error: LinkageError) {
    CaptionTranslationReadiness(
        detail = "Translation runtime unavailable: ${error.message ?: error}",
        blocker = CaptionTranslationBlocker.RUNTIME_UNAVAILABLE,
    )
}

@Composable
internal fun rememberCaptionSetupResumeRevision(): Int {
    val owner = LocalLifecycleOwner.current
    var resumed by remember { mutableIntStateOf(0) }
    DisposableEffect(owner) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_RESUME) resumed++ }
        owner.lifecycle.addObserver(observer)
        onDispose { owner.lifecycle.removeObserver(observer) }
    }
    return resumed
}

/** Returning from model setup, repairing the same ID, and changing a connection all invalidate readiness. */
@Composable
internal fun rememberCaptionTranslationReadiness(
    config: CaptionOverlayConfig,
    cloudMode: CloudConfigStore.SttMode,
): CaptionTranslationReadiness {
    val context = LocalContext.current
    val resumed = rememberCaptionSetupResumeRevision()
    val registered by ModelRegistry.getInstance(context).registeredModels.collectAsStateWithLifecycle()
    val bindings by ModelSourceBindings.checks.collectAsStateWithLifecycle()
    val connectionRevision by ConversationTranslationSettings.revision.collectAsStateWithLifecycle()
    val packRevision by PlatformTranslation.revision.collectAsStateWithLifecycle()
    // Overlay appearance and transient controls must not restart a filesystem check.
    val selection = listOf(config.engine, config.modelId, config.speechSelectionRevision, config.mode,
        config.localTranslationEnabled, config.localTranslationModelId, config.textTranslationProviderId,
        config.streamLanguage, config.target, cloudMode, CloudConfigStore.sttModel(context))
    val request = listOf(selection, registered, bindings, connectionRevision, packRevision, resumed)
    // A new selection is pending immediately; never expose the old model's ready state for one frame.
    var state by remember(request) {
        mutableStateOf(CaptionTranslationReadiness(checking = true, detail = "Checking translation setup…"))
    }
    LaunchedEffect(request) {
        state = withContext(Dispatchers.IO) {
            readCaptionTranslationReadiness { checkCaptionTranslationSetup(context, config, cloudMode) }
        }
    }
    return remember(state, context) {
        if (state.blocker == CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED)
            state.copy(detail = context.getString(UiR.string.caption_spoken_language_required))
        else state
    }
}
