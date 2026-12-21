package com.sal7one.transiber.caption

import com.sal7one.common_jni.speech.SpeechProfile
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class LocalSpeechModelsTest {
    private val asset = "GGUFtest fixture, not inference weights".toByteArray()
    private fun manifest() = JSONObject().put("schemaVersion", 1)
        .put("profile", "nemotron-3.5-asr-0.6b").put("roles", JSONObject().put("model", "model.gguf"))
        .put("files", JSONArray().put(JSONObject().put("path", "model.gguf").put("bytes", asset.size)
            .put("sha256", MessageDigest.getInstance("SHA-256").digest(asset).joinToString("") { "%02x".format(it) })))
        .toString().toByteArray()
    private fun zip(entries: Map<String, ByteArray>): ByteArray = ByteArrayOutputStream().apply {
        ZipOutputStream(this).use { z -> entries.forEach { (name, bytes) ->
            z.putNextEntry(ZipEntry(name)); z.write(bytes); z.closeEntry()
        } }
    }.toByteArray()
    private fun validZip() = zip(mapOf("model.gguf" to asset, "hearth-speech.json" to manifest()))
    private fun inStore(block: (LocalSpeechModels, File) -> Unit) {
        val root = Files.createTempDirectory("speech-store").toFile()
        try { block(LocalSpeechModels(root), root) } finally { root.deleteRecursively() }
    }
    @Test fun importPublishesVerifiedImmutablePackagesAndSelectsOnlyMatchingEngine() = inStore { store, _ ->
        val first = store.importZip(validZip().inputStream())
        val second = store.importZip(validZip().inputStream())
        assertNotEquals(first.id, second.id)
        assertTrue(first.root.isDirectory)
        assertEquals(2, store.list().size)
        assertEquals(SpeechProfile.NEMOTRON_3_5_ASR_0_6B, first.profile)
        assertEquals(first, store.select(CaptionEngineChoice.NEMOTRON, first.id))
        assertThrows(IllegalStateException::class.java) { store.select(CaptionEngineChoice.QWEN, first.id) }
        assertThrows(IllegalStateException::class.java) { store.select(CaptionEngineChoice.NEMOTRON, "../outside") }
    }
    @Test fun unrelatedPackageCannotBePublishedAsTheTwoModelPreset() = inStore { store, _ ->
        val group = checkNotNull(com.sal7one.transiber.models.SpeechComponents.find(
            SpeechProfile.COHERE_NEMOTRON_SPEAKERS.id))
        assertThrows(IllegalStateException::class.java) { store.importZip(validZip().inputStream(), group) }
        assertTrue(store.list().isEmpty())
    }

    @Test fun corruptWeightsNeverPublish() = inStore { store, _ ->
        val bad = zip(mapOf("model.gguf" to asset.copyOf().also { it[4] = 0 }, "hearth-speech.json" to manifest()))
        assertThrows(Exception::class.java) { store.importZip(bad.inputStream()) }
        assertTrue(store.list().isEmpty())
    }
    @Test fun traversalNeverEscapesAndLeavesNoInstall() = inStore { store, root ->
        val bad = zip(mapOf("../escaped.gguf" to asset))
        assertThrows(Exception::class.java) { store.importZip(bad.inputStream()) }
        assertTrue(store.list().isEmpty())
        assertFalse(root.walkTopDown().any { it.name == "escaped.gguf" })
    }
    @Test fun bareWeightsAreNotACompleteModelPackage() = inStore { store, _ ->
        assertThrows(Exception::class.java) { store.importZip(zip(mapOf("model.gguf" to asset)).inputStream()) }
        assertTrue(store.list().isEmpty())
    }
    @Test fun cancellationLeavesNoSelectableInstall() = inStore { store, _ ->
        assertThrows(Exception::class.java) { store.importZip(validZip().inputStream()) { throw java.util.concurrent.CancellationException("cancelled") } }
        assertTrue(store.list().isEmpty())
    }
    @Test fun deleteRejectsInvalidIdentitiesAndNeverLeavesTheStore() = inStore { store, root ->
        val outside = Files.createTempDirectory("speech-outside").toFile()
        try {
            val victim = File(outside, "keep.gguf").apply { writeText("keep") }
            assertThrows(IllegalStateException::class.java) { store.delete("") }
            assertThrows(IllegalStateException::class.java) { store.delete("../outside") }
            assertThrows(IllegalStateException::class.java) { store.delete("speech-not-a-uuid") }
            assertThrows(IllegalStateException::class.java) {
                store.delete("speech-00000000-0000-0000-0000-000000000000/../../outside")
            }
            assertTrue(victim.exists())
            // A valid-looking id that is a symlink to an outside directory is refused.
            val escaped = File(root, "speech-11111111-1111-1111-1111-111111111111")
            Files.createSymbolicLink(escaped.toPath(), outside.toPath())
            assertThrows(IllegalStateException::class.java) { store.delete(escaped.name) }
            assertTrue(victim.exists())
            assertFalse(store.delete("speech-22222222-2222-2222-2222-222222222222"))
        } finally { outside.deleteRecursively() }
    }
    @Test fun deleteRemovesInstalledPackageAndPublisherReceiptOnly() = inStore { store, root ->
        val installed = store.importZip(validZip().inputStream())
        val keep = store.importZip(validZip().inputStream())
        val receipts = File(root, ".publisher-receipts").apply { mkdirs() }
        val receipt = File(receipts, "${installed.id}.json").apply { writeText("{}") }
        val pending = File(receipts, "${installed.id}.pending").apply { writeText("{}") }
        val otherReceipt = File(receipts, "${keep.id}.json").apply { writeText("{}") }
        assertTrue(store.delete(installed.id))
        assertFalse(installed.root.exists())
        assertFalse(receipt.exists())
        assertFalse(pending.exists())
        assertTrue(keep.root.isDirectory)
        assertTrue(otherReceipt.isFile)
        assertEquals(listOf(keep.id), store.list().map { it.id })
        assertFalse(store.delete(installed.id))
    }
    @Test fun localRecognizersCannotAccidentallyUseWhisperTranslationTask() {
        for (engine in listOf(CaptionEngineChoice.QWEN, CaptionEngineChoice.NEMOTRON)) {
            for (target in listOf("en", "ar", "zh", "ja", "sv", "fr").map(TranslationTarget::of)) {
                val config = CaptionOverlayConfig(engine = engine, mode = CaptionMode.TRANSLATE, target = target, streamLanguage = "en")
                assertEquals(CaptionTranslationRoute.UNSUPPORTED, captionTranslationRoute(config, com.sal7one.transiber.byok.CloudConfigStore.SttMode.BATCH))
            }
        }
    }
}
