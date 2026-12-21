package com.sal7one.transiber.caption

import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.mutablePreferencesOf
import com.sal7one.common_jni.model.SttConfig
import org.junit.Assert.*
import org.junit.Test

class SpeechTuningTest {
    private fun prefs(vararg pairs: Pair<String, Int>): MutablePreferences =
        mutablePreferencesOf(*pairs.map { androidx.datastore.preferences.core.intPreferencesKey(it.first) to it.second }.toTypedArray())

    @Test fun presetsMatchThemselvesAndStandardIsTheRuntimeDefault() {
        SpeechTuning.PRESETS.forEach { preset ->
            assertTrue(preset.matches(SpeechTuning(preset.maxUtteranceMs, preset.silenceMs)))
            assertEquals(preset, preset.preset)
        }
        assertTrue(SpeechTuning(4000, 600).isStandard)
        assertEquals(SpeechTuning.STANDARD, SpeechTuning(4000, 600).preset)
        assertNull(SpeechTuning(3000, 600).preset)
    }

    @Test fun boundsMirrorSpeechOptionsValidation() {
        // Presets must stay within the runtime's accepted SpeechOptions ranges.
        SpeechTuning.PRESETS.forEach { assertTrue(SpeechTuning.isValid(it.maxUtteranceMs, it.silenceMs)) }
        assertTrue(SpeechTuning.isValid(1000, 200))
        assertTrue(SpeechTuning.isValid(15000, 2000))
        assertFalse(SpeechTuning.isValid(999, 600))
        assertFalse(SpeechTuning.isValid(15020, 600))
        assertFalse(SpeechTuning.isValid(4000, 199))
        assertFalse(SpeechTuning.isValid(4000, 2020))
        assertFalse(SpeechTuning.isValid(4010, 600))
        assertFalse(SpeechTuning.isValid(4000, 610))
    }

    @Test fun preferencesRoundTripPerProfileAndStandardIsStoredAsAbsent() {
        val written = prefs()
        SpeechTuning.writeInto(written, "phonon-2", SpeechTuning.RESPONSIVE)
        assertEquals(SpeechTuning.RESPONSIVE, SpeechTuning.fromPreferences(written, "phonon-2"))
        assertNull(SpeechTuning.fromPreferences(written, "moonshine-tiny-en-v2"))

        SpeechTuning.writeInto(written, "moonshine-tiny-en-v2", SpeechTuning.STANDARD)
        assertNull("standard is the default, stored as absent", SpeechTuning.fromPreferences(written, "moonshine-tiny-en-v2"))
        assertEquals(SpeechTuning.RESPONSIVE, SpeechTuning.fromPreferences(written, "phonon-2"))

        SpeechTuning.writeInto(written, "phonon-2", null)
        assertNull(SpeechTuning.fromPreferences(written, "phonon-2"))
    }

    /**
     * The capture queue is sized from the 16 s backlog and never below one utterance
     * window. The old fixed 3 s ceiling was the broken case: it sat below the default
     * 4 s window, so the queue overflowed even when the backend kept up.
     */
    @Test fun queueBudgetCoversTheBacklogAndTheUtteranceWindow() {
        // The backlog floor applies to every preset, including the eager 1200 ms one.
        assertEquals(256_000, speechQueueBudgetSamples(4000))
        assertEquals(256_000, speechQueueBudgetSamples(1200))
        assertEquals(256_000, speechQueueBudgetSamples(3000))
        // A window larger than the backlog still fits in the capture queue.
        assertEquals(256_000, speechQueueBudgetSamples(15000))
        assertEquals(SPEECH_BACKLOG_MS * 16, 256_000)
        SpeechTuning.PRESETS.forEach { preset ->
            assertTrue("${preset.maxUtteranceMs} ms window needs more than the backlog",
                speechQueueBudgetSamples(preset.maxUtteranceMs) >= preset.maxUtteranceMs * 16)
        }
    }

    @Test fun whisperDefaultsAndPresetsAreDistinctFromSpeechPackages() {
        assertEquals(SpeechTuning.WHISPER_PROFILE_ID, "whisper")
        assertEquals(SpeechTuning(8000, 400), SpeechTuning.defaultFor(SpeechTuning.WHISPER_PROFILE_ID))
        assertEquals(SpeechTuning.STANDARD, SpeechTuning.defaultFor("phonon-2"))
        assertEquals(
            listOf(SpeechTuning(8000, 400), SpeechTuning(2000, 400), SpeechTuning(1200, 320)),
            SpeechTuning.WHISPER_PRESETS,
        )
        assertEquals(SpeechTuning.WHISPER_STANDARD,
            SpeechTuning.WHISPER_STANDARD.presetFor(SpeechTuning.WHISPER_PROFILE_ID))
        assertEquals(SpeechTuning.RESPONSIVE,
            SpeechTuning(2000, 400).presetFor(SpeechTuning.WHISPER_PROFILE_ID))
        assertEquals(SpeechTuning.EAGER,
            SpeechTuning(1200, 320).presetFor(SpeechTuning.WHISPER_PROFILE_ID))
        assertNull(SpeechTuning(8000, 400).presetFor("phonon-2"))
        assertNull(SpeechTuning(3000, 600).presetFor(SpeechTuning.WHISPER_PROFILE_ID))
        SpeechTuning.WHISPER_PRESETS.forEach { preset ->
            assertTrue("${preset.maxUtteranceMs}/${preset.silenceMs} must stay valid",
                SpeechTuning.isValid(preset.maxUtteranceMs, preset.silenceMs))
        }
    }

    @Test fun whisperPreferencesRoundTripUnderTheWhisperKeyAndDefaultIsStoredAsAbsent() {
        val written = prefs()
        SpeechTuning.writeInto(written, SpeechTuning.WHISPER_PROFILE_ID, SpeechTuning.WHISPER_STANDARD)
        assertNull("whisper default is stored as absent",
            SpeechTuning.fromPreferences(written, SpeechTuning.WHISPER_PROFILE_ID))

        SpeechTuning.writeInto(written, SpeechTuning.WHISPER_PROFILE_ID, SpeechTuning.RESPONSIVE)
        assertEquals(SpeechTuning.RESPONSIVE,
            SpeechTuning.fromPreferences(written, SpeechTuning.WHISPER_PROFILE_ID))
        assertNull(SpeechTuning.fromPreferences(written, "phonon-2"))

        SpeechTuning.writeInto(written, SpeechTuning.WHISPER_PROFILE_ID, SpeechTuning.EAGER)
        assertEquals(SpeechTuning.EAGER,
            SpeechTuning.fromPreferences(written, SpeechTuning.WHISPER_PROFILE_ID))
        SpeechTuning.writeInto(written, SpeechTuning.WHISPER_PROFILE_ID, null)
        assertNull(SpeechTuning.fromPreferences(written, SpeechTuning.WHISPER_PROFILE_ID))
    }

    @Test fun streamingSttConfigDefaultsCarryWhisperPauseCommitTiming() {
        val streaming = SttConfig.forStreaming()
        assertEquals(8000, streaming.maxSegmentLengthMs)
        assertEquals(-45.0f, streaming.silenceThresholdDb, 0.0f)
        assertEquals(400, streaming.vadPauseMs)
        val json = streaming.toJson()
        assertTrue(json.contains("\"maxSegmentLengthMs\":8000"))
        assertTrue(json.contains("\"silenceThresholdDb\":-45"))
        assertTrue(json.contains("\"vadPauseMs\":400"))
        assertFalse(runCatching { streaming.copy(vadPauseMs = 50).toJson() }.isSuccess)
        assertFalse(runCatching { streaming.copy(vadPauseMs = 10_001).toJson() }.isSuccess)
    }

    @Test fun withWhisperTuningMapsTuningOntoStreamingConfigFields() {
        val base = SttConfig.forStreaming()
        val standard = base.withWhisperTuning(SpeechTuning.WHISPER_STANDARD)
        assertEquals(8000, standard.maxSegmentLengthMs)
        assertEquals(400, standard.vadPauseMs)
        assertEquals(-45.0f, standard.silenceThresholdDb, 0.0f)
        val responsive = base.withWhisperTuning(SpeechTuning.RESPONSIVE)
        assertEquals(2000, responsive.maxSegmentLengthMs)
        assertEquals(400, responsive.vadPauseMs)
        val eager = base.withWhisperTuning(SpeechTuning.EAGER)
        assertEquals(1200, eager.maxSegmentLengthMs)
        assertEquals(320, eager.vadPauseMs)
        val json = eager.toJson()
        assertTrue(json.contains("\"maxSegmentLengthMs\":1200"))
        assertTrue(json.contains("\"vadPauseMs\":320"))
    }

    @Test fun corruptOrOutOfRangeStoredValuesFallBackToDefault() {
        val corrupt = prefs("phonon-2.window" to 4005, "phonon-2.silence" to 600)
        assertNull(SpeechTuning.fromPreferences(corrupt, "phonon-2"))
        val half = prefs("phonon-2.silence" to 400)
        assertNull(SpeechTuning.fromPreferences(half, "phonon-2"))
    }
}
