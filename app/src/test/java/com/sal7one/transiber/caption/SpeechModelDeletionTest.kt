package com.sal7one.transiber.caption

import android.app.Application
import com.sal7one.common_jni.speech.SpeechModelPackage
import com.sal7one.transiber.downloads.FileDownloads
import com.sal7one.transiber.models.ModelRegistry
import com.sal7one.transiber.models.SpeechDownloads
import com.sal7one.transiber.preferences.UserPreferences
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
class SpeechModelDeletionTest {
    private fun localZip(): ByteArray {
        val source = checkNotNull(SpeechDownloads.find("moonshine-tiny-en-v2"))
        val roles = mapOf("model" to "tokens.txt", "encoder" to "encoder.ort", "decoder" to "decoder.ort")
        val files = roles.values.associateWith { "fixture-$it".toByteArray() }
        val manifest = JSONObject().put("schemaVersion", 1).put("profile", source.profile.id).put("roles", JSONObject(roles))
            .put("files", JSONArray().apply {
                files.forEach { (name, bytes) ->
                    put(JSONObject().put("path", name).put("bytes", bytes.size)
                        .put("sha256", MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }))
                }
            })
        return ByteArrayOutputStream().also { output ->
            ZipOutputStream(output).use { zip ->
                (files + (SpeechModelPackage.MANIFEST to manifest.toString().toByteArray())).forEach { (name, bytes) ->
                    zip.putNextEntry(ZipEntry(name)); zip.write(bytes); zip.closeEntry()
                }
            }
        }.toByteArray()
    }

    private fun putDownloadRecord(context: android.content.Context, id: Long, installed: String, extra: JSONObject = JSONObject()) {
        val prefs = context.getSharedPreferences("file_downloads", 0)
        val ids = prefs.getStringSet("public_ids", emptySet()).orEmpty() + id.toString()
        val record = JSONObject().put("id", id).put("title", "fixture").put("phase", "Installed").put("installed", installed)
        extra.keys().forEach { key -> record.put(key, extra.get(key)) }
        assertTrue(prefs.edit().putString("download_$id", record.toString()).putStringSet("public_ids", ids).commit())
    }

    @Test fun localPackageDeletionClearsSelectionForgetsBindingAndResetsDownloadRecord() = runBlocking {
        val context: Application = RuntimeEnvironment.getApplication()
        UserPreferences.initialize(context)
        val root = File(context.filesDir, "speech-models")
        val archive = localZip()
        val imported = LocalSpeechModels(root).importZip(archive.inputStream())
        val original = File(context.cacheDir, "original-import.zip").apply { writeBytes(archive) }
        try {
            val bindings = UserPreferences.store(context, "model-source-bindings")
            assertTrue(bindings.edit().putString(imported.id, "{\"version\":1,\"paths\":[]}").commit())
            assertTrue(bindings.contains(imported.id))
            CaptionConfigStore.update(context) {
                it.copy(engine = CaptionEngineChoice.MOONSHINE, modelId = imported.id, speechSelectionRevision = 3)
            }
            putDownloadRecord(context, -501, imported.id, JSONObject().put("model", "moonshine-tiny-en-v2"))
            putDownloadRecord(context, -502, "speech-33333333-3333-3333-3333-333333333333")

            SpeechModelDeletion.delete(context, imported.id)

            assertFalse(imported.root.exists())
            assertTrue("the original imported archive must survive", original.isFile)
            assertTrue(original.length() == archive.size.toLong())
            assertFalse(bindings.contains(imported.id))
            val saved = CaptionConfigStore.config(context).first()
            assertEquals("", saved.modelId)
            assertEquals(4, saved.speechSelectionRevision)
            val downloads = FileDownloads(context)
            val reset = checkNotNull(downloads.record(-501))
            assertFalse(reset.has("installed"))
            assertEquals("Complete", reset.optString("phase"))
            val untouched = checkNotNull(downloads.record(-502))
            assertEquals("speech-33333333-3333-3333-3333-333333333333", untouched.optString("installed"))
            assertEquals("Installed", untouched.optString("phase"))
        } finally {
            imported.root.deleteRecursively()
            original.delete()
            File(root, ".publisher-receipts/${imported.id}.json").delete()
        }
    }

    @Test fun registeredModelDeletionRemovesOnlyThePrivateCopyAndClearsSelection() = runBlocking {
        val context: Application = RuntimeEnvironment.getApplication()
        UserPreferences.initialize(context)
        val registry = ModelRegistry.getInstance(context)
        val source = File(context.cacheDir, "delete-fixture-${System.nanoTime()}.bin")
        source.writeBytes(ByteArray(1024 * 1024 + 64) { (it % 251).toByte() })
        val registered = try {
            checkNotNull(registry.registerModel(source.absolutePath, copyToInternal = true))
        } finally { source.delete() }
        try {
            assertEquals(ModelRegistry.ModelSource.INTERNAL, registered.source)
            val privateCopy = File(registered.path)
            assertTrue(privateCopy.isFile)
            CaptionConfigStore.update(context) {
                it.copy(engine = CaptionEngineChoice.WHISPER, modelId = registered.id, speechSelectionRevision = 7)
            }
            putDownloadRecord(context, -503, registered.id)

            SpeechModelDeletion.delete(context, registered.id)

            assertFalse(privateCopy.exists())
            assertNull(registry.getModel(registered.id))
            val saved = CaptionConfigStore.config(context).first()
            assertEquals("", saved.modelId)
            assertEquals(8, saved.speechSelectionRevision)
            val reset = checkNotNull(FileDownloads(context).record(-503))
            assertFalse(reset.has("installed"))
            assertEquals("Complete", reset.optString("phase"))
        } finally {
            registry.unregisterModel(registered.id, deleteFiles = true)
        }
    }

    @Test fun deletionRefusesUnknownOrBlankModels() = runBlocking {
        val context: Application = RuntimeEnvironment.getApplication()
        UserPreferences.initialize(context)
        val unknown = runCatching { SpeechModelDeletion.delete(context, "speech-44444444-4444-4444-4444-444444444444") }
            .exceptionOrNull()
        assertTrue(unknown is IllegalStateException)
        val blank = runCatching { SpeechModelDeletion.delete(context, " ") }.exceptionOrNull()
        assertTrue(blank is IllegalArgumentException)
        val missingRegistry = runCatching { SpeechModelDeletion.delete(context, "not-a-registered-id") }.exceptionOrNull()
        assertTrue(missingRegistry is IllegalStateException)
    }
}
