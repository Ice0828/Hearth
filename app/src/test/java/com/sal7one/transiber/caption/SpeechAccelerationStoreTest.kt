package com.sal7one.transiber.caption

import android.app.Application
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import com.sal7one.common_jni.engine.whisper.WhisperAcceleration as WhisperAccelerationCompat
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
class SpeechAccelerationStoreTest {
    /** The preference file is process-wide under Robolectric, so each test starts clean. */
    private suspend fun clean(context: Application) {
        SpeechAccelerationStore.preferences(context).edit { it.clear() }
    }

    @Test fun engineChoicesPersistIndependentlyAndRejectUnsupportedBackend() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        clean(context)
        SpeechAccelerationStore.save(context, CaptionEngineChoice.WHISPER, "cpu")
        SpeechAccelerationStore.save(context, CaptionEngineChoice.TRANSCRIBEPSY, "opencl")
        // An explicit Whisper CPU choice now means CPU, not the automatic chain.
        assertEquals("cpu", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        assertEquals("opencl", SpeechAccelerationStore.current(context, CaptionEngineChoice.TRANSCRIBEPSY))
        try {
            SpeechAccelerationStore.save(context, CaptionEngineChoice.VOSK, "vulkan")
            fail("CPU-only engines must reject unsupported acceleration")
        } catch (_: IllegalArgumentException) { }
        assertEquals("cpu", SpeechAccelerationStore.current(context, CaptionEngineChoice.VOSK))
        SpeechAccelerationStore.save(context, CaptionEngineChoice.TRANSCRIBEPSY, "cpu")
    }

    @Test fun whisperOffersEverySingleBackendAndDefaultsToTheAutomaticChain() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        clean(context)
        // The runtime exposes NPU, Vulkan and CPU separately; a cpu/vulkan-only list
        // could not express "CPU only" and mislabelled the automatic chain as CPU.
        assertEquals(listOf("auto", "npu", "vulkan", "cpu"), SpeechAccelerationStore.choices(CaptionEngineChoice.WHISPER))
        assertEquals("auto", SpeechAccelerationStore.defaultFor(CaptionEngineChoice.WHISPER))
        assertEquals("cpu", SpeechAccelerationStore.defaultFor(CaptionEngineChoice.COHERE))
        assertEquals("auto", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        for (id in SpeechAccelerationStore.choices(CaptionEngineChoice.WHISPER)) {
            SpeechAccelerationStore.save(context, CaptionEngineChoice.WHISPER, id)
            assertEquals(id, SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        }
        SpeechAccelerationStore.save(context, CaptionEngineChoice.WHISPER, "cpu")
        assertEquals("cpu", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
    }

    @Test fun storedWhisperCpuFromTheOldListStillMeansTheAutomaticChain() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        clean(context)
        // Written by the previous build, where the only two ids were cpu and vulkan and
        // "cpu" was dispatched as AUTO. Nobody may drop from the NPU to CPU-only inference.
        SpeechAccelerationStore.preferences(context).edit {
            it[stringPreferencesKey(CaptionEngineChoice.WHISPER.name)] = "cpu"
        }
        assertEquals("auto", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        assertEquals(WhisperAccelerationCompat.AUTO, whisperAcceleration(SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER)))
        SpeechAccelerationStore.preferences(context).edit { it.clear() }
        SpeechAccelerationStore.preferences(context).edit {
            it[stringPreferencesKey(CaptionEngineChoice.WHISPER.name)] = "vulkan"
        }
        assertEquals("vulkan", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        // Saving a new choice wins over the legacy value and is stored under the new key.
        SpeechAccelerationStore.save(context, CaptionEngineChoice.WHISPER, "npu")
        assertEquals("npu", SpeechAccelerationStore.current(context, CaptionEngineChoice.WHISPER))
        // Other engines keep reading their original key, untouched by the Whisper migration.
        SpeechAccelerationStore.save(context, CaptionEngineChoice.COHERE, "vulkan")
        assertEquals("vulkan", SpeechAccelerationStore.current(context, CaptionEngineChoice.COHERE))
    }

    @Test fun everyStoredWhisperChoiceMapsToExactlyOneBackend() {
        assertEquals(WhisperAccelerationCompat.NPU, whisperAcceleration("npu"))
        assertEquals(WhisperAccelerationCompat.VULKAN, whisperAcceleration("vulkan"))
        assertEquals(WhisperAccelerationCompat.CPU, whisperAcceleration("cpu"))
        // Unset and unknown ids keep the NPU -> Vulkan -> CPU fallback chain.
        assertEquals(WhisperAccelerationCompat.AUTO, whisperAcceleration("auto"))
        assertEquals(WhisperAccelerationCompat.AUTO, whisperAcceleration(null))
        assertEquals(WhisperAccelerationCompat.AUTO, whisperAcceleration("metal"))
    }

    @Test fun cohereV2SharesTheExpansionRoutesAndCanActuallyBeSaved() = runBlocking {
        val context = RuntimeEnvironment.getApplication()
        clean(context)
        // The runtime ships a Vulkan plugin for this backend, so a CPU-only choice
        // list would make save() reject the route the UI offers.
        assertEquals(listOf("cpu", "vulkan", "npu"), SpeechAccelerationStore.choices(CaptionEngineChoice.COHERE_V2))
        SpeechAccelerationStore.save(context, CaptionEngineChoice.COHERE_V2, "vulkan")
        assertEquals("vulkan", SpeechAccelerationStore.current(context, CaptionEngineChoice.COHERE_V2))
        SpeechAccelerationStore.save(context, CaptionEngineChoice.COHERE_V2, "npu")
        assertEquals("npu", SpeechAccelerationStore.current(context, CaptionEngineChoice.COHERE_V2))
        SpeechAccelerationStore.save(context, CaptionEngineChoice.COHERE_V2, "cpu")
    }

    /** Cohere Arabic ships no NPU runtime, so its choice list stays cpu/vulkan. */
    @Test fun cohereArabicHasNoInventedNpuRoute() {
        assertEquals(listOf("cpu", "vulkan"), SpeechAccelerationStore.choices(CaptionEngineChoice.COHERE))
        assertEquals(listOf("cpu", "vulkan"), SpeechAccelerationStore.choices(CaptionEngineChoice.FUNASR_MLT))
        assertEquals(listOf("cpu", "vulkan"), SpeechAccelerationStore.choices(CaptionEngineChoice.VOXTRAL))
        assertEquals(listOf("cpu", "vulkan", "opencl"), SpeechAccelerationStore.choices(CaptionEngineChoice.TRANSCRIBEPSY))
        assertEquals(listOf("cpu"), SpeechAccelerationStore.choices(CaptionEngineChoice.VOSK))
    }
}
