package com.sal7one.transiber.caption

import android.content.Context
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import com.sal7one.common_jni.speech.SpeechProfile
import com.sal7one.transiber.i18n.rememberUiText
import com.sal7one.transiber.preferences.SetupMode
import com.sal7one.transiber.preferences.rememberSetupMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.launch
import com.sal7one.transiber.R as UiR

/** Reads and writes the same per-profile DataStore values consumed by CaptionEngineController. */
internal interface SpeechTuningSettings {
    fun observe(profileId: String): Flow<SpeechTuning?>
    suspend fun save(profileId: String, tuning: SpeechTuning?)
}

private class StoredSpeechTuningSettings(private val context: Context) : SpeechTuningSettings {
    override fun observe(profileId: String) = SpeechTuningStore.tuning(context, profileId)
    override suspend fun save(profileId: String, tuning: SpeechTuning?) {
        if (tuning == null || tuning.matches(SpeechTuning.defaultFor(profileId))) {
            SpeechTuningStore.clear(context, profileId)
        } else {
            SpeechTuningStore.save(context, profileId, tuning)
        }
    }
}

/** Existing call sites keep passing a SpeechProfile; Whisper uses the id/label overload. */
@Composable
internal fun SpeechWindowTuningSection(
    profile: SpeechProfile,
    onApplied: () -> Unit,
    enabled: Boolean = true,
    settings: SpeechTuningSettings? = null,
) {
    SpeechWindowTuningSection(
        profileId = profile.id,
        profileLabel = profile.label,
        onApplied = onApplied,
        enabled = enabled,
        settings = settings,
    )
}

/** Explicit timing choices for windowed recognition; selecting one never changes the model or language. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
internal fun SpeechWindowTuningSection(
    profileId: String,
    profileLabel: String,
    onApplied: () -> Unit,
    enabled: Boolean = true,
    settings: SpeechTuningSettings? = null,
) {
    val uiText = rememberUiText()
    val context = LocalContext.current.applicationContext
    val scope = rememberCoroutineScope()
    val defaultSettings = remember(context) { StoredSpeechTuningSettings(context) }
    val store = settings ?: defaultSettings
    val advanced = rememberSetupMode() == SetupMode.ADVANCED
    val default = SpeechTuning.defaultFor(profileId)
    val presets = SpeechTuning.presetsFor(profileId)
    val presetOptions = presets.map { preset ->
        val label = when {
            profileId == SpeechTuning.WHISPER_PROFILE_ID &&
                preset.matches(SpeechTuning.WHISPER_STANDARD) -> UiR.string.ui_tuning_whisper_standard_8s_e4c2a
            preset.matches(SpeechTuning.STANDARD) -> UiR.string.ui_tuning_standard_2c94d
            preset.matches(SpeechTuning.RESPONSIVE) -> UiR.string.ui_tuning_responsive_7b36e
            else -> UiR.string.ui_tuning_eager_9f58c
        }
        preset to label
    }
    var stored by remember(profileId, store) { mutableStateOf<SpeechTuning?>(null) }
    var ready by remember(profileId, store) { mutableStateOf(false) }
    var saving by remember(profileId, store) { mutableStateOf(false) }
    var error by remember(profileId, store) { mutableStateOf<String?>(null) }
    var saveJob by remember(profileId, store) { mutableStateOf<Job?>(null) }
    DisposableEffect(profileId, store) { onDispose { saveJob?.cancel() } }
    LaunchedEffect(profileId, store) {
        try {
            store.observe(profileId).collect {
                stored = it
                ready = true
            }
        } catch (failure: CancellationException) { throw failure }
        catch (failure: Exception) { error = failure.message ?: failure.toString() }
    }
    val current = stored ?: default
    var editingCustom by remember(profileId, store) { mutableStateOf(false) }
    var windowMs by remember(profileId, current) { mutableStateOf(current.maxUtteranceMs) }
    var silenceMs by remember(profileId, current) { mutableStateOf(current.silenceMs) }
    val editable = enabled && ready && !saving

    fun persist(tuning: SpeechTuning?) {
        if (!enabled || !ready || saving) return
        saving = true
        error = null
        saveJob = scope.launch {
            try {
                store.save(profileId, tuning)
                currentCoroutineContext().ensureActive()
                stored = tuning?.takeUnless { it.matches(default) }
                onApplied()
            } catch (failure: CancellationException) { throw failure }
            catch (failure: Exception) { error = failure.message ?: failure.toString() }
            finally { saving = false }
        }
    }

    Column(Modifier.fillMaxWidth().testTag("speech-timing-$profileId"), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(uiText(UiR.string.ui_caption_delivery_for_1_s_47c31, profileLabel), style = MaterialTheme.typography.titleSmall)
        Text(uiText(UiR.string.ui_caption_delivery_note_5a1e0), style = MaterialTheme.typography.bodySmall)
        FlowRow(Modifier.selectableGroup(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            presetOptions.forEach { (preset, label) ->
                FilterChip(
                    selected = current.matches(preset),
                    enabled = editable,
                    onClick = { editingCustom = false; if (!current.matches(preset)) persist(preset) },
                    label = { Text(uiText(label)) },
                    modifier = Modifier.testTag("speech-timing-$profileId-preset-${preset.maxUtteranceMs}"),
                )
            }
        }
        if (!ready && error == null) Text(uiText(UiR.string.setup_preferences_loading), style = MaterialTheme.typography.bodySmall)
        if (saving) Text(uiText(UiR.string.ui_saving_56a22), style = MaterialTheme.typography.bodySmall)
        error?.let { Text(it, color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag("speech-timing-error")) }
        if (ready) {
            Text(uiText(UiR.string.ui_tuning_window_slider_8e02f, String.format(java.util.Locale.ROOT, "%.1f", current.maxUtteranceMs / 1000f)),
                style = MaterialTheme.typography.labelMedium)
            Text(uiText(UiR.string.ui_tuning_silence_slider_31d5b, String.format(java.util.Locale.ROOT, "%.1f", current.silenceMs / 1000f)),
                style = MaterialTheme.typography.labelMedium)
        }
        if (advanced || current.presetFor(profileId) == null) {
            TextButton(enabled = editable, onClick = { editingCustom = !editingCustom },
                modifier = Modifier.testTag("speech-timing-$profileId-custom")) {
                Text(uiText(UiR.string.ui_tuning_custom_4b71a))
            }
        }
        if (editingCustom && (advanced || current.presetFor(profileId) == null)) {
            Slider(
                value = windowMs.toFloat(), enabled = editable,
                onValueChange = { windowMs = (it.toInt() / 20) * 20 },
                onValueChangeFinished = { if (SpeechTuning.isValid(windowMs, silenceMs)) persist(SpeechTuning(windowMs, silenceMs)) },
                valueRange = 1000f..15000f,
                steps = (15000 - 1000) / 20 - 1,
                modifier = Modifier.testTag("speech-timing-$profileId-window"),
            )
            Text(uiText(UiR.string.ui_tuning_window_slider_8e02f, String.format(java.util.Locale.ROOT, "%.1f", windowMs / 1000f)),
                style = MaterialTheme.typography.labelMedium)
            Slider(
                value = silenceMs.toFloat(), enabled = editable,
                onValueChange = { silenceMs = (it.toInt() / 20) * 20 },
                onValueChangeFinished = { if (SpeechTuning.isValid(windowMs, silenceMs)) persist(SpeechTuning(windowMs, silenceMs)) },
                valueRange = 200f..2000f,
                steps = (2000 - 200) / 20 - 1,
                modifier = Modifier.testTag("speech-timing-$profileId-silence"),
            )
            Text(uiText(UiR.string.ui_tuning_silence_slider_31d5b, String.format(java.util.Locale.ROOT, "%.1f", silenceMs / 1000f)),
                style = MaterialTheme.typography.labelMedium)
            if (!SpeechTuning.isValid(windowMs, silenceMs)) {
                Text(uiText(UiR.string.ui_tuning_invalid_bounds_9d27a), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.labelMedium)
            }
        }
        if (stored != null) {
            TextButton(enabled = editable, onClick = { editingCustom = false; persist(null) },
                modifier = Modifier.testTag("speech-timing-$profileId-reset")) {
                Text(uiText(UiR.string.ui_tuning_reset_a903c))
            }
        }
    }
}
