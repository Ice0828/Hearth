package com.sal7one.transiber.caption

import android.app.Application
import android.content.Context
import android.os.Build
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.*
import androidx.compose.ui.test.junit4.AndroidComposeTestRule
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.sal7one.common_jni.speech.SpeechModelPackage
import com.sal7one.common_jni.speech.SpeechProfile
import com.sal7one.transiber.R
import com.sal7one.transiber.i18n.UiLocaleProvider
import com.sal7one.transiber.preferences.SetupMode
import com.sal7one.transiber.preferences.SetupModeStore
import com.sal7one.transiber.preferences.UserPreferences
import com.sal7one.transiber.settings.SettingsSheetRestorationTest
import com.sal7one.transiber.translation.TranslationOptions
import java.io.File
import java.util.UUID
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.LooperMode
import org.robolectric.shadows.ShadowVMRuntime
import org.robolectric.util.ReflectionHelpers

/** Home readiness actions open the actual language controls instead of an unrelated settings sheet. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], application = Application::class, qualifiers = "en-rUS-w500dp-h1000dp")
@LooperMode(LooperMode.Mode.PAUSED)
class CaptionHomeTranslationSetupUiTest {
    @get:Rule val compose = AndroidComposeTestRule(SettingsSheetRestorationTest.RobolectricActivityRule()) { it.activity }
    private val context: Context get() = compose.activity
    private val visible = mutableStateOf(true)
    private lateinit var previousConfig: CaptionOverlayConfig
    private lateinit var previousMode: SetupMode
    private lateinit var fixture: File
    private lateinit var owner: Owner
    private var composed = false

    private class Owner : LifecycleOwner {
        val registry = LifecycleRegistry(this)
        override val lifecycle: Lifecycle get() = registry
    }

    @Before fun prepare() {
        runBlocking {
            UserPreferences.initialize(context)
            previousConfig = CaptionConfigStore.config(context).first()
            previousMode = SetupModeStore.current(context)
        }
        assertFalse("The fixture must never replace a running overlay", CaptionCaptureService.running.value)
        ReflectionHelpers.setStaticField(Build::class.java, "SUPPORTED_ABIS", arrayOf("arm64-v8a"))
        ShadowVMRuntime.setIs64Bit(true)
        compose.runOnUiThread { owner = Owner().also { it.registry.currentState = Lifecycle.State.RESUMED } }
        fixture = File(context.filesDir, "speech-models/speech-${UUID.randomUUID()}").apply { check(mkdirs()) }
        File(fixture, SpeechModelPackage.MANIFEST).writeText(JSONObject()
            .put("schemaVersion", 1).put("profile", SpeechProfile.PHONON_2_5.id).toString())
    }

    @After fun restore() {
        if (composed) compose.runOnIdle { visible.value = false }
        runBlocking { CaptionConfigStore.update(context) { previousConfig } }
        if (::previousMode.isInitialized) SetupModeStore.setMode(context, previousMode)
        if (::fixture.isInitialized) fixture.deleteRecursively()
    }

    @Test fun spokenLanguageBlockerOffersDirectPickerAndPersistsChoice() {
        SetupModeStore.setMode(context, SetupMode.BASIC)
        val savedConfig = CaptionOverlayConfig(engine = CaptionEngineChoice.PHONON, modelId = fixture.name,
            mode = CaptionMode.TRANSLATE, target = TranslationTarget.ARABIC, streamLanguage = "auto",
            localTranslationEnabled = true, textTranslationProviderId = "local", localTranslationModelId = "ct2-small100-int8")
        runBlocking { CaptionConfigStore.update(context) { savedConfig } }
        showHome()
        val choose = context.getString(R.string.caption_choose_spoken_language)
        compose.waitUntil(15_000) { nodesWithText(choose).size >= 2 }
        assertEquals(2, nodesWithText(choose).size)
        assertEquals(0, nodesWithText(context.getString(R.string.ui_set_up_translation_1d214)).size)
        compose.onNodeWithText(context.getString(R.string.caption_spoken_language_required)).assertExists()
        assertEquals(0, nodesContaining("known spoken language").size)
        compose.onAllNodesWithText(choose).onFirst().performScrollTo().assertIsDisplayed().performClick()
        compose.waitUntil(15_000) { nodesContaining(context.getString(R.string.ui_search_languages_ea93e)).isNotEmpty() }
        val list = compose.onNode(hasScrollToIndexAction())
        list.performScrollToNode(hasText("French") and hasClickAction())
        compose.onNode(hasText("French") and hasClickAction()).performClick()
        compose.waitUntil(15_000) {
            runBlocking {
                val saved = CaptionConfigStore.config(context).first()
                saved.streamLanguage == "fr" && saved.rememberedSpokenLanguage == "fr"
            }
        }
        compose.waitForIdle()
        assertEquals(0, nodesContaining(context.getString(R.string.ui_search_languages_ea93e)).size)
        compose.runOnIdle {
            val saved = runBlocking { CaptionConfigStore.config(context).first() }
            assertEquals(TranslationTarget.ARABIC, saved.target)
            assertEquals(CaptionMode.TRANSLATE, saved.mode)
            assertEquals("fr", saved.streamLanguage)
            assertEquals("fr", saved.rememberedSpokenLanguage)
        }
    }

    @Test fun basicTranslationSetupSheetContainsSourceTargetAndTranslatorControls() = assertTranslationSheet(SetupMode.BASIC)

    @Test fun advancedTranslationSetupSheetContainsSourceTargetAndTranslatorControls() = assertTranslationSheet(SetupMode.ADVANCED)

    private fun assertTranslationSheet(mode: SetupMode) {
        SetupModeStore.setMode(context, mode)
        val savedConfig = CaptionOverlayConfig(engine = CaptionEngineChoice.PHONON, modelId = fixture.name,
            mode = CaptionMode.TRANSLATE, target = TranslationTarget.ARABIC, streamLanguage = "en",
            localTranslationEnabled = true, textTranslationProviderId = "local", localTranslationModelId = "ct2-small100-int8")
        runBlocking { CaptionConfigStore.update(context) { savedConfig } }
        showHome()
        val setUp = context.getString(R.string.ui_set_up_translation_1d214)
        compose.waitUntil(15_000) { nodesWithText(setUp).size >= 2 }
        assertEquals(0, nodesWithText(context.getString(R.string.caption_choose_spoken_language)).size)
        compose.onAllNodesWithText(setUp).onFirst().performScrollTo().assertIsDisplayed().performClick()
        val title = context.getString(R.string.ui_translation_settings_2aee9)
        compose.waitUntil(15_000) { nodesContaining(title).isNotEmpty() }
        compose.onNodeWithText(title).assertExists()

        val spoken = context.getString(R.string.ui_spoken_language_cc_c652a)
        val translateTo = context.getString(R.string.ui_translate_to_a1ba6)
        compose.waitUntil(15_000) {
            compose.onAllNodesWithContentDescription("$spoken, English").fetchSemanticsNodes().size >= 2 &&
                compose.onAllNodesWithContentDescription("$translateTo, Arabic").fetchSemanticsNodes().size >= 2
        }
        compose.onAllNodesWithContentDescription("$spoken, English").assertCountEquals(2)
        compose.onAllNodesWithContentDescription("$translateTo, Arabic").assertCountEquals(2)
        val translator = context.getString(R.string.ui_translator_1_s_7405d, TranslationOptions.label("ct2-small100-int8"))
        assertTrue("Translation setup sheet must include the translator chooser", nodesContaining(translator).isNotEmpty())

        // The target picker inside the sheet updates the persisted destination without touching the source.
        compose.onAllNodesWithContentDescription("$translateTo, Arabic").onLast().performClick()
        compose.waitUntil(15_000) { nodesContaining(context.getString(R.string.ui_search_languages_ea93e)).isNotEmpty() }
        val list = compose.onNode(hasScrollToIndexAction())
        list.performScrollToNode(hasText("French") and hasClickAction())
        compose.onNode(hasText("French") and hasClickAction()).performClick()
        compose.waitUntil(15_000) {
            runBlocking { CaptionConfigStore.config(context).first().target.languageTag == "fr" }
        }
        compose.runOnIdle {
            val saved = runBlocking { CaptionConfigStore.config(context).first() }
            assertEquals("fr", saved.target.languageTag)
            assertEquals("en", saved.streamLanguage)
        }
    }

    private fun showHome() {
        composed = true
        compose.setContent {
            MaterialTheme { UiLocaleProvider {
                CompositionLocalProvider(LocalLifecycleOwner provides owner) {
                    Column(Modifier.fillMaxSize()) {
                        if (visible.value) CaptionHome({}, {}, {})
                    }
                }
            } }
        }
    }

    private fun nodesContaining(text: String) =
        compose.onAllNodesWithText(text, substring = true).fetchSemanticsNodes()
    private fun nodesWithText(text: String) =
        compose.onAllNodesWithText(text).fetchSemanticsNodes()
}
