package com.sal7one.transiber.caption

import androidx.datastore.preferences.core.mutablePreferencesOf
import androidx.datastore.preferences.core.stringPreferencesKey
import com.sal7one.common_jni.language.LanguageCatalog
import com.sal7one.common_jni.speech.SpeechProfile
import com.sal7one.transiber.byok.CloudConfigStore.SttMode
import org.junit.Assert.*
import org.junit.Test

class SpeechModelSelectionTest {
    @Test fun explicitSpeechActivationPreservesEveryOtherPipelineAndPresentationSetting() {
        val before = CaptionOverlayConfig(mode = CaptionMode.TRANSLATE, engine = CaptionEngineChoice.CLOUD,
            modelId = "previous", streamLanguage = "ar", localTranslationEnabled = true,
            localTranslationModelId = "translator", textTranslationProviderId = "local", target = TranslationTarget.ENGLISH)
        val after = activateSpeechModel(before, SpeechProfile.AUDAR_ASR_V1_FLASH, "speech-new")
        assertEquals(before.copy(engine = CaptionEngineChoice.AUDAR, modelId = "speech-new"), after)
    }
    @Test fun unsupportedPreviousLanguagesBecomeValidForTheChosenModel() {
        val previous = CaptionOverlayConfig(streamLanguage = "de")
        assertEquals("auto", activateSpeechModel(previous, SpeechProfile.AUDAR_ASR_V1_FLASH, "id").streamLanguage)
        assertEquals("auto", activateSpeechModel(previous, SpeechProfile.MOONSHINE_BASE_EN, "id").streamLanguage)
        assertEquals("ar", activateSpeechModel(previous, SpeechProfile.COHERE_ARABIC_07_2026, "id").streamLanguage)
        assertEquals("en", activateSpeechModel(previous.copy(streamLanguage = "en"), SpeechProfile.OWSM_V4_BASE_102M, "id").streamLanguage)
    }

    @Test fun explicitSpokenLanguageIsRememberedAndAutoNeverOverwritesIt() {
        val qwen = CaptionOverlayConfig(engine = CaptionEngineChoice.QWEN, streamLanguage = "auto")
        val chosen = qwen.selectSpokenLanguage("zh")
        assertEquals("zh", chosen.streamLanguage)
        assertEquals("zh", chosen.rememberedSpokenLanguage)
        val auto = chosen.selectSpokenLanguage("auto")
        assertEquals("auto", auto.streamLanguage)
        assertEquals("zh", auto.rememberedSpokenLanguage)
        val model = auto.selectSpokenLanguage("model")
        assertEquals("auto", model.streamLanguage)
        assertEquals("zh", model.rememberedSpokenLanguage)
    }

    @Test fun switchingWhisperModelsKeepsSupportedLanguageAndPreservesTarget() {
        val before = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER, modelId = "old",
            mode = CaptionMode.TRANSLATE, target = TranslationTarget.ARABIC, streamLanguage = "en")
        val next = before.activateWhisperModel("new", LanguageCatalog.whisperCodes)
        assertEquals("en", next.streamLanguage)
        assertEquals("new", next.modelId)
        assertEquals(TranslationTarget.ARABIC, next.target)
        assertEquals(CaptionMode.TRANSLATE, next.mode)
        assertEquals(before.rememberedSpokenLanguage, next.rememberedSpokenLanguage)
    }

    @Test fun autoWithRememberedLanguageRestoresItOnExplicitModelOrEngineSwitch() {
        val auto = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER,
            mode = CaptionMode.TRANSLATE, target = TranslationTarget.ARABIC,
            streamLanguage = "auto", rememberedSpokenLanguage = "zh")
        val activated = activateSpeechModel(auto, SpeechProfile.COHERE_TRANSCRIBE_2_NANO, "cohere")
        assertEquals("zh", activated.streamLanguage)
        assertEquals("zh", auto.selectCaptionEngine(CaptionEngineChoice.COHERE_V2, SttMode.BATCH).streamLanguage)
        val explicit = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER,
            mode = CaptionMode.CAPTIONS, streamLanguage = "en", rememberedSpokenLanguage = "zh")
        assertEquals("en", activateSpeechModel(explicit, SpeechProfile.COHERE_TRANSCRIBE_2_NANO, "cohere").streamLanguage)
        assertEquals("en", explicit.selectCaptionEngine(CaptionEngineChoice.COHERE_V2, SttMode.BATCH).streamLanguage)
    }

    @Test fun unsupportedRememberedLanguageFallsBackToExistingDefaults() {
        val unsupported = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER,
            streamLanguage = "de", rememberedSpokenLanguage = "zh")
        assertEquals("auto", activateSpeechModel(unsupported, SpeechProfile.AUDAR_ASR_V1_FLASH, "audar").streamLanguage)
        assertEquals("ar", activateSpeechModel(unsupported, SpeechProfile.COHERE_ARABIC_07_2026, "cohere").streamLanguage)
        assertEquals("auto", unsupported.selectCaptionEngine(CaptionEngineChoice.AUDAR, SttMode.BATCH).streamLanguage)
        val supportedRemembered = unsupported.copy(rememberedSpokenLanguage = "en")
        assertEquals("en", activateSpeechModel(supportedRemembered, SpeechProfile.AUDAR_ASR_V1_FLASH, "audar").streamLanguage)
        assertEquals("en", supportedRemembered.selectCaptionEngine(CaptionEngineChoice.AUDAR, SttMode.BATCH).streamLanguage)
    }

    @Test fun fixedLanguageModelsStillResolveToTheirFixedLanguage() {
        val zh = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER,
            mode = CaptionMode.CAPTIONS, streamLanguage = "zh", rememberedSpokenLanguage = "zh")
        val englishWhisper = zh.activateWhisperModel("whisper-tiny.en", setOf("en"))
        assertEquals("auto", englishWhisper.streamLanguage)
        assertEquals("en", CaptionLanguages.effectiveSource(englishWhisper, SttMode.BATCH,
            CaptionLanguageModel("whisper-tiny.en", whisperVocabulary = 51864)))
        val englishMoonshine = activateSpeechModel(zh, SpeechProfile.MOONSHINE_BASE_EN, "moonshine-en")
        assertEquals("auto", englishMoonshine.streamLanguage)
        assertEquals("en", CaptionLanguages.effectiveSource(englishMoonshine, SttMode.BATCH,
            CaptionLanguageModel(SpeechProfile.MOONSHINE_BASE_EN.id)))
        val explicitOnly = CaptionOverlayConfig(engine = CaptionEngineChoice.WHISPER,
            mode = CaptionMode.CAPTIONS, streamLanguage = "auto")
        assertNotEquals("auto", activateSpeechModel(explicitOnly, SpeechProfile.COHERE_TRANSCRIBE_2_NANO, "cohere").streamLanguage)
    }

    @Test fun rememberedLanguagePersistsSeparatelyFromAutoResolution() {
        val prefs = mutablePreferencesOf()
        val saved = CaptionOverlayConfig(engine = CaptionEngineChoice.QWEN,
            mode = CaptionMode.TRANSLATE, target = TranslationTarget.ARABIC,
            streamLanguage = "auto", rememberedSpokenLanguage = "zh")
        CaptionConfigStore.writeInto(prefs, saved)
        val restored = CaptionConfigStore.readFrom(prefs)
        assertEquals("auto", restored.streamLanguage)
        assertEquals("zh", restored.rememberedSpokenLanguage)
        assertEquals("zh", prefs[stringPreferencesKey("remembered_spoken_language")])
        assertEquals("zh", activateSpeechModel(restored, SpeechProfile.COHERE_TRANSCRIBE_2_NANO, "cohere").streamLanguage)

        val explicitEngine = mutablePreferencesOf()
        CaptionConfigStore.writeInto(explicitEngine, CaptionOverlayConfig(engine = CaptionEngineChoice.COHERE_V2,
            mode = CaptionMode.CAPTIONS, streamLanguage = "auto", rememberedSpokenLanguage = "zh"))
        assertEquals("zh", explicitEngine[stringPreferencesKey("remembered_spoken_language")])
        assertEquals("zh", CaptionConfigStore.readFrom(explicitEngine).rememberedSpokenLanguage)

        val migrated = CaptionConfigStore.readFrom(mutablePreferencesOf(stringPreferencesKey("stream_language") to "zh"))
        assertEquals("zh", migrated.rememberedSpokenLanguage)
    }
}
