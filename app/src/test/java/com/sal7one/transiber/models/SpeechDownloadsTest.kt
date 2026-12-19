package com.sal7one.transiber.models

import com.sal7one.common_jni.speech.SpeechProfile
import com.sal7one.transiber.caption.LocalSpeechModel
import com.sal7one.transiber.caption.installedLabel
import com.sal7one.transiber.downloads.DownloadAssets
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files

class SpeechDownloadsTest {
    @Test fun cohere2BAddsQ5AsItsOwnDownloadIdentityWithoutMovingQ4() {
        val q4 = checkNotNull(SpeechDownloads.find("cohere-transcribe-2.0"))
        val q5 = checkNotNull(SpeechDownloads.find("cohere-transcribe-2.0-q5_k_m"))
        assertNotEquals(q4, q5)
        assertEquals(SpeechProfile.COHERE_TRANSCRIBE_2, q4.profile)
        assertEquals(SpeechProfile.COHERE_TRANSCRIBE_2, q5.profile)
        assertEquals(1_404_711_296L, q4.bytes)
        assertEquals(1_660_023_168L, q5.bytes)
        assertEquals("cohere-transcribe-2.0-Q4_K_M.gguf", q4.roles["model"])
        assertEquals("cohere-transcribe-2.0-Q5_K_M.gguf", q5.roles["model"])
        assertEquals("Q5_K_M", SpeechArtifactCatalog.find(q5.artifactId)!!.quant)
        assertEquals("cohere-transcribe-2.0", SpeechArtifactCatalog.find(q5.artifactId)!!.checkpoint)
        assertEquals(DownloadAssets.find(q5.artifactId)!!.url, q5.url)
        assertNull(SpeechDownloads.find("cohere-transcribe-2.0-q8_0"))
    }

    @Test fun installedLabelReadsTheDecoderActuallyOnDisk() {
        val root = Files.createTempDirectory("speech-installed-label").toFile()
        try {
            for ((file, bytes, expected) in listOf(
                Triple("cohere-transcribe-2.0-Q4_K_M.gguf", 1_404_711_296L, "Cohere Transcribe 2 · 2B · Q4_K_M"),
                Triple("cohere-transcribe-2.0-Q5_K_M.gguf", 1_660_023_168L, "Cohere Transcribe 2 · 2B · Q5_K_M"),
            )) {
                val dir = root.resolve(file.removeSuffix(".gguf")).apply { mkdirs() }
                RandomAccessFile(dir.resolve(file), "rw").use { it.setLength(bytes) }
                File(dir, "hearth-speech.json").writeText(JSONObject().put("schemaVersion", 1)
                    .put("profile", SpeechProfile.COHERE_TRANSCRIBE_2.id).put("roles", JSONObject().put("model", file))
                    .put("files", JSONArray()).toString())
                val model = LocalSpeechModel("speech-${file.length}", SpeechProfile.COHERE_TRANSCRIBE_2, dir)
                assertEquals(expected, model.installedLabel)
            }
        } finally { root.deleteRecursively() }
    }

}
