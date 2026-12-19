package com.sal7one.transiber.caption

import android.content.Context
import androidx.datastore.preferences.core.MutablePreferences
import androidx.datastore.preferences.core.Preferences
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.map

/**
 * Utterance-window tuning for offline speech engines, persisted per speech
 * profile. Ranges and the 20 ms frame rule mirror SpeechOptions validation;
 * presets are the supported "basics", custom values within range are allowed.
 */
internal data class SpeechTuning(val maxUtteranceMs: Int, val silenceMs: Int) {
    fun matches(other: SpeechTuning) = maxUtteranceMs == other.maxUtteranceMs && silenceMs == other.silenceMs
    val isStandard get() = matches(STANDARD)
    val preset: SpeechTuning? get() = PRESETS.firstOrNull { matches(it) }

    companion object {
        val STANDARD = SpeechTuning(4000, 600)
        val RESPONSIVE = SpeechTuning(2000, 400)
        val EAGER = SpeechTuning(1200, 320)
        val PRESETS = listOf(STANDARD, RESPONSIVE, EAGER)

        /** Same bounds as SpeechOptions.validate; rejects anything the runtime would refuse. */
        fun isValid(maxUtteranceMs: Int, silenceMs: Int): Boolean =
            maxUtteranceMs in 1000..15000 && maxUtteranceMs % 20 == 0 &&
                silenceMs in 200..2000 && silenceMs % 20 == 0

        fun fromPreferences(prefs: Preferences, profileId: String): SpeechTuning? {
            val window = prefs[intPreferencesKey("$profileId.window")] ?: return null
            val silence = prefs[intPreferencesKey("$profileId.silence")] ?: return null
            return if (isValid(window, silence)) SpeechTuning(window, silence) else null
        }

        fun writeInto(prefs: MutablePreferences, profileId: String, tuning: SpeechTuning?) {
            val window = intPreferencesKey("$profileId.window")
            val silence = intPreferencesKey("$profileId.silence")
            if (tuning == null || tuning.isStandard) {
                prefs.remove(window); prefs.remove(silence)
            } else {
                prefs[window] = tuning.maxUtteranceMs; prefs[silence] = tuning.silenceMs
            }
        }
    }
}

/**
 * Pending-audio backlog for one local speech session: 16 s at 16 kHz capture rate.
 *
 * Both ends of the pipeline use this figure. The capture queue in
 * LiveSpeechProcessor drops its oldest frames when an offline decode falls
 * behind; the packaged TranscribePsy / transcribe.cpp utterance runtimes use
 * the same bound for their own completed-utterance decode queue
 * (`kUtteranceBacklogSamples` in async_decode_queue.h — the config ABI has no
 * field to carry it, so change both together). The previous fixed 48000-sample
 * (3 s) ceiling sat below one default 4 s window and made "cannot keep up" fire
 * on a default install. 16 s always holds one maximum 15 s utterance plus a
 * default window of headroom, and bounds lag at roughly 16 s of audio plus the
 * in-flight decode instead of failing the session.
 */
internal const val SPEECH_BACKLOG_MS = 16_000

/**
 * Capture-queue budget for one local speech session, derived from the utterance
 * window. 16 samples per millisecond is the 16 kHz capture rate. A shorter
 * window does not shrink the queue below the backlog; a longer one must still
 * fit a whole utterance.
 */
internal fun speechQueueBudgetSamples(maxUtteranceMs: Int): Int =
    maxOf(SPEECH_BACKLOG_MS, maxUtteranceMs) * 16

/** Stored per model profile; absent means the engine defaults (STANDARD). */
internal object SpeechTuningStore {
    private val Context.dataStore by preferencesDataStore(name = "speech_window_tuning")

    fun tuning(context: Context, profileId: String): Flow<SpeechTuning?> =
        context.applicationContext.dataStore.data.map { SpeechTuning.fromPreferences(it, profileId) }

    suspend fun current(context: Context, profileId: String): SpeechTuning =
        tuning(context, profileId).first() ?: SpeechTuning.STANDARD

    suspend fun save(context: Context, profileId: String, tuning: SpeechTuning) {
        context.applicationContext.dataStore.edit { SpeechTuning.writeInto(it, profileId, tuning) }
    }

    /** Forget the profile's override; back to the marked default. */
    suspend fun clear(context: Context, profileId: String) {
        context.applicationContext.dataStore.edit { SpeechTuning.writeInto(it, profileId, null) }
    }
}
