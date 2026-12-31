package com.sal7one.transiber.caption

import android.app.Application
import android.os.Build
import com.sal7one.common_jni.model.ModelDigest
import com.sal7one.common_jni.model.ModelDigestAlgorithm
import com.sal7one.common_jni.model.ModelDigestKind
import com.sal7one.common_jni.model.ModelDigestTrust
import com.sal7one.common_jni.translation.Ct2Catalog
import com.sal7one.transiber.byok.ByokPolicy
import com.sal7one.transiber.byok.CloudConfigStore.SttMode
import com.sal7one.transiber.models.ModelEngineType
import com.sal7one.transiber.models.ModelRegistry
import com.sal7one.transiber.translation.Ct2Package
import com.sal7one.transiber.translation.CloudTranslationLanguages
import com.sal7one.transiber.translation.ConversationTranslationSettings
import com.sal7one.transiber.translation.MarianPackage
import com.sal7one.transiber.translation.TextTranslationProvider
import com.sal7one.transiber.translation.TranslationOptions
import java.io.File
import java.io.RandomAccessFile
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.json.JSONArray
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowVMRuntime
import org.robolectric.util.ReflectionHelpers

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
class CaptionTranslationReadinessTest {
    private val context get() = RuntimeEnvironment.getApplication()
    private fun local(id: String) = CaptionOverlayConfig(engine = CaptionEngineChoice.QWEN,
        mode = CaptionMode.TRANSLATE, localTranslationEnabled = true, textTranslationProviderId = "local",
        localTranslationModelId = id, streamLanguage = "en", target = TranslationTarget.ARABIC)

    private suspend fun readiness(config: CaptionOverlayConfig, mode: SttMode = SttMode.BATCH,
                                  model: CaptionLanguageModel = CaptionLanguageModel(config.modelId)) =
        readCaptionTranslationReadiness { checkCaptionTranslationSetup(context, config, mode, model) }

    @Test fun small100AndQuickMtCanBecomeReadyAfterRepairWithoutChangingSelectedId() = runBlocking {
        arm64()
        for (id in listOf("ct2-small100-int8", "ct2-quickmt-en-ar")) {
            val spec = checkNotNull(Ct2Catalog.find(id))
            val root = Ct2Package.directory(context, spec)
            root.deleteRecursively()
            try {
                val selected = local(id)
                val absent = readiness(selected)
                assertFalse(absent.ready)
                assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, absent.blocker)
                assertTrue(absent.detail, absent.detail.contains("Install"))
                root.mkdirs()
                // Sparse files model a previously verified install's presence. These are not inference fixtures.
                spec.files.forEach { file -> sparse(File(root, file.name), file.bytes) }
                assertTrue(readiness(selected).ready)
                val first = spec.files.first()
                sparse(File(root, first.name), first.bytes - 1)
                assertFalse(readiness(selected).ready)
                sparse(File(root, first.name), first.bytes)
                assertTrue(readiness(selected).ready)
            } finally { root.deleteRecursively() }
        }
    }

    @Test fun unsupportedPairIsExplainedSeparatelyFromMissingModel() = runBlocking {
        arm64()
        val result = readiness(local("ct2-quickmt-en-ar").copy(streamLanguage = "ru"))
        assertFalse(result.ready)
        assertEquals(CaptionTranslationBlocker.TARGET_UNSUPPORTED, result.blocker)
        assertTrue(result.detail, result.detail.contains("does not support ru → ar"))
        assertFalse(result.detail.contains("Choose a local translator"))
    }

    @Test fun registeredMarianMustRetainAllFourPrivateComponentsAndCanRecoverWithoutReselection() = runBlocking {
        val pair = checkNotNull(MarianPackage.find("marian-en-ar"))
        val root = File(context.filesDir, "readiness-marian-fixture").apply { mkdirs() }
        val prefs = context.getSharedPreferences("model_registry", android.content.Context.MODE_PRIVATE)
        val previousRecords = prefs.getString("registered_models", null)
        val previousInstance = ReflectionHelpers.getStaticField<ModelRegistry?>(ModelRegistry::class.java, "instance")
        val record = ModelRegistry.RegisteredModel("fixture-marian", "Verified install fixture", ModelEngineType.TRANSLATE,
            ModelRegistry.ModelSource.INTERNAL, root.path, pair.downloadBytes, true, true, 0,
            ModelDigest(ModelDigestAlgorithm.SHA256, ModelDigestKind.TREE, pair.treeSha256, ModelDigestTrust.PINNED))
        prefs.edit().putString("registered_models", JSONArray().put(record.toJson()).toString()).commit()
        ReflectionHelpers.setStaticField(ModelRegistry::class.java, "instance", null)
        try {
            val selected = local(pair.id)
            val empty = readiness(selected)
            assertFalse(empty.ready)
            assertTrue(empty.detail, empty.detail.contains("required model files are missing or incomplete"))
            pair.parts.forEach { sparse(File(root, it.fileName), it.bytes) }
            assertTrue(readiness(selected).ready)
            File(root, pair.parts.last().fileName).delete()
            assertFalse(readiness(selected).ready)
            pair.parts.last().let { sparse(File(root, it.fileName), it.bytes) }
            assertTrue(readiness(selected).ready)
        } finally {
            root.deleteRecursively()
            prefs.edit().apply {
                if (previousRecords == null) remove("registered_models") else putString("registered_models", previousRecords)
            }.commit()
            ReflectionHelpers.setStaticField(ModelRegistry::class.java, "instance", previousInstance)
        }
    }

    @Test fun unsupportedProcessReportsRuntimeInsteadOfPretendingWeightsAreMissing() = runBlocking {
        ReflectionHelpers.setStaticField(Build::class.java, "SUPPORTED_ABIS", arrayOf("x86_64"))
        ShadowVMRuntime.setIs64Bit(true)
        val result = readiness(local("ct2-small100-int8"))
        assertFalse(result.ready)
        assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, result.blocker)
        assertTrue(result.detail, result.detail.contains("ARM64 runtime"))
    }

    @Test fun unknownSpeechLanguageIsNotMisreportedAsMissingTranslatorAndFixedMetadataCounts() = runBlocking {
        arm64()
        val selected = local("ct2-quickmt-en-ar").copy(engine = CaptionEngineChoice.WHISPER, streamLanguage = "auto")
        val multilingual = readiness(selected, model = CaptionLanguageModel("multilingual", whisperVocabulary = 51865))
        assertFalse(multilingual.ready)
        assertEquals(CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED, multilingual.blocker)
        assertTrue(multilingual.detail, multilingual.detail.contains("known spoken language"))
        val fixed = readiness(selected, model = CaptionLanguageModel("english", whisperVocabulary = 51864))
        assertFalse(fixed.ready)
        assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, fixed.blocker)
        assertTrue("Verified English weights must pass source validation and reach the actual missing-install check: ${fixed.detail}", fixed.detail.contains("Install"))
        val vosk = readiness(selected.copy(engine = CaptionEngineChoice.VOSK), model = CaptionLanguageModel("pinned-vosk", fixedSourceLanguage = "en"))
        assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, vosk.blocker)
        assertTrue(vosk.detail, vosk.detail.contains("Install"))
    }

    @Test fun whisperAutoOffersCloudTargetsAndPassesCaptionPreflightBeforeAnySpeech() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val provider = TextTranslationProvider.LIBRETRANSLATE
        val languages = CloudTranslationLanguages(mapOf("zh" to "zh"), mapOf("ar" to "ar"), mapOf("zh" to setOf("ar")))
        val selected = local(TranslationOptions.ML_KIT).copy(engine = CaptionEngineChoice.WHISPER,
            streamLanguage = "auto", textTranslationProviderId = provider.id)
        val model = CaptionLanguageModel("multilingual", whisperVocabulary = 51865)
        ConversationTranslationSettings.checkAndSave(context, provider, "https://translate.example", "", "") { languages }
        try {
            assertTrue(CaptionLanguages.source(selected, SttMode.BATCH, model).accepts("auto"))
            assertEquals("auto", CaptionLanguages.effectiveSource(selected, SttMode.BATCH, model))
            assertEquals(setOf("ar"), CaptionLanguages.target(selected, SttMode.BATCH, languages, model).codes)
            val auto = readiness(selected, model = model)
            assertTrue(auto.detail, auto.ready)
            val missingTarget = readiness(selected.copy(target = TranslationTarget.ENGLISH), model = model)
            assertEquals(CaptionTranslationBlocker.TARGET_UNSUPPORTED, missingTarget.blocker)
            val invalidPair = readiness(selected.copy(streamLanguage = "en"), model = model)
            assertEquals(CaptionTranslationBlocker.TARGET_UNSUPPORTED, invalidPair.blocker)
            val assembly = readiness(selected.copy(engine = CaptionEngineChoice.CLOUD), SttMode.STREAMING_ASSEMBLYAI)
            assertEquals(CaptionTranslationBlocker.ENGINE_UNSUPPORTED, assembly.blocker)
            val voxtral = readiness(selected.copy(engine = CaptionEngineChoice.VOXTRAL))
            assertEquals(CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED, voxtral.blocker)
        } finally { ConversationTranslationSettings.forget(context, provider) }
    }

    @Test fun whisperAutoRequiresSpokenLanguageBeforeCheckingMlKitPacks() = runBlocking {
        val selected = local(TranslationOptions.ML_KIT).copy(engine = CaptionEngineChoice.WHISPER, streamLanguage = "auto")
        val model = CaptionLanguageModel("multilingual", whisperVocabulary = 51865)
        val result = readiness(selected, model = model)
        assertFalse(result.ready)
        assertEquals(CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED, result.blocker)
    }

    @Test fun allTextOnlyCloudCallbacksRequireAKnownSourceWhileStructuredSonioxCanReportIt() = runBlocking {
        SttMode.entries.forEach { mode ->
            assertEquals(mode != SttMode.STREAMING_SONIOX, captionRequiresKnownTranslationSource(CaptionEngineChoice.CLOUD, mode))
        }
        val result = readiness(local("ct2-small100-int8").copy(engine = CaptionEngineChoice.CLOUD, streamLanguage = "auto"), SttMode.STREAMING_ASSEMBLYAI)
        assertFalse(result.ready)
        assertEquals(CaptionTranslationBlocker.ENGINE_UNSUPPORTED, result.blocker)
        assertTrue(result.detail, result.detail.contains("AssemblyAI"))
        assertTrue(result.detail, result.detail.contains("changing the translation model will not fix"))
    }

    @Test fun pluginsWithoutReliableLanguageMetadataNeedAnExplicitSupportedSource() = runBlocking {
        for (engine in listOf(CaptionEngineChoice.TRANSCRIBEPSY, CaptionEngineChoice.OMNILINGUAL, CaptionEngineChoice.VOXTRAL)) {
            val result = readiness(local("ct2-small100-int8").copy(engine = engine, streamLanguage = "auto"))
            assertFalse(result.ready)
            assertEquals("$engine: ${result.detail}", CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED, result.blocker)
            assertTrue("$engine: ${result.detail}", result.detail.contains("known spoken language"))
        }
        assertFalse(captionRequiresKnownTranslationSource(CaptionEngineChoice.QWEN, SttMode.BATCH))
        assertFalse(captionRequiresKnownTranslationSource(CaptionEngineChoice.NEMOTRON, SttMode.BATCH))
    }

    @Test fun phonon25AutoDoesNotClaimKnownTranslationSourceButOldEnglishCheckpointStillDoes() = runBlocking {
        arm64()
        val config = local("ct2-quickmt-en-ar").copy(engine = CaptionEngineChoice.PHONON, streamLanguage = "auto")
        val modern = readiness(config, model = CaptionLanguageModel(com.sal7one.common_jni.speech.SpeechProfile.PHONON_2_5.id))
        assertFalse(modern.ready)
        assertEquals(CaptionTranslationBlocker.SPOKEN_LANGUAGE_REQUIRED, modern.blocker)
        assertTrue(modern.detail, modern.detail.contains("known spoken language"))
        val old = readiness(config, model = CaptionLanguageModel(com.sal7one.common_jni.speech.SpeechProfile.PHONON_2.id))
        assertFalse(old.ready)
        assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, old.blocker)
        assertTrue("Old fixed-English Phonon must reach the actual package check: ${old.detail}", old.detail.contains("Install"))
        val declared = readiness(config.copy(streamLanguage = "en"), model = CaptionLanguageModel(com.sal7one.common_jni.speech.SpeechProfile.PHONON_2_5.id))
        assertEquals(CaptionTranslationBlocker.TRANSLATOR_NOT_READY, declared.blocker)
        assertTrue(declared.detail, declared.detail.contains("Install"))
    }

    @Test fun originalAndIntegratedCaptionsNeverRequireRememberedLocalWeights() = runBlocking {
        val selected = local("missing-model")
        val cc = readiness(selected.copy(mode = CaptionMode.CAPTIONS))
        assertTrue(cc.ready)
        assertEquals(CaptionTranslationBlocker.NONE, cc.blocker)
        val integrated = readiness(selected.copy(engine = CaptionEngineChoice.CLOUD, textTranslationProviderId = "", localTranslationEnabled = false), SttMode.STREAMING_OPENAI)
        assertTrue(integrated.ready)
        assertEquals(CaptionTranslationBlocker.NONE, integrated.blocker)
    }

    @Test fun cancellationPropagatesAndNativeLinkErrorsAreReported() = runBlocking {
        assertThrows(CancellationException::class.java) {
            runBlocking { readCaptionTranslationReadiness { throw CancellationException("new selection") } }
        }
        val result = readCaptionTranslationReadiness { throw UnsatisfiedLinkError("missing CT2 library") }
        assertFalse(result.ready)
        assertEquals(CaptionTranslationBlocker.RUNTIME_UNAVAILABLE, result.blocker)
        assertTrue(result.detail, result.detail.contains("missing CT2 library"))
    }

    private fun arm64() {
        ReflectionHelpers.setStaticField(Build::class.java, "SUPPORTED_ABIS", arrayOf("arm64-v8a"))
        ShadowVMRuntime.setIs64Bit(true)
    }
    private fun sparse(file: File, bytes: Long) {
        file.parentFile!!.mkdirs()
        RandomAccessFile(file, "rw").use { it.setLength(bytes) }
    }
}
