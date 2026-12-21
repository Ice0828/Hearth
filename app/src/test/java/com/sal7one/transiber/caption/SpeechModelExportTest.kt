package com.sal7one.transiber.caption

import android.app.Application
import com.sal7one.common_jni.speech.SpeechModelPackage
import com.sal7one.transiber.models.ModelRegistry
import com.sal7one.transiber.models.SpeechDownloads
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.util.ReflectionHelpers
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import java.util.Random
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
class SpeechModelExportTest {
    private var previousRegistry: ModelRegistry? = null

    // Robolectric gives each test a fresh app data directory; drop the cached singleton so
    // the registry, its private model root and the test context agree.
    @Before fun freshRegistry() {
        previousRegistry = ReflectionHelpers.getStaticField(ModelRegistry::class.java, "instance")
        ReflectionHelpers.setStaticField(ModelRegistry::class.java, "instance", null)
    }

    @After fun restoreRegistry() {
        ReflectionHelpers.setStaticField(ModelRegistry::class.java, "instance", previousRegistry)
    }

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

    private fun zipEntries(bytes: ByteArray): Map<String, ByteArray> {
        val entries = linkedMapOf<String, ByteArray>()
        ZipInputStream(bytes.inputStream()).use { zip ->
            while (true) {
                val entry = zip.nextEntry ?: break
                if (!entry.isDirectory) entries[entry.name] = zip.readBytes()
                zip.closeEntry()
            }
        }
        return entries
    }

    @Test fun exportsLocalPackageAsReimportableZip() {
        val context: Application = RuntimeEnvironment.getApplication()
        val root = File(context.filesDir, "speech-models")
        val imported = LocalSpeechModels(root).importZip(localZip().inputStream())
        val copyRoot = File(context.cacheDir, "speech-export-copy-${System.nanoTime()}")
        try {
            assertEquals("Moonshine-Tiny-English.zip",
                SpeechModelExport.suggestedName(context, imported.id, "Moonshine Tiny · English"))
            val output = ByteArrayOutputStream()
            val bytes = SpeechModelExport.write(context, imported.id, output)
            assertTrue(bytes > 0)
            val entries = zipEntries(output.toByteArray())
            assertTrue(SpeechModelPackage.MANIFEST in entries)
            assertEquals("tokens.txt", JSONObject(entries.getValue(SpeechModelPackage.MANIFEST).decodeToString())
                .getJSONObject("roles").getString("model"))
            val reimported = LocalSpeechModels(copyRoot.apply { mkdirs() }).importZip(output.toByteArray().inputStream())
            assertEquals(imported.profile, reimported.profile)
            assertEquals(imported.installedLabel, reimported.installedLabel)
            assertArrayEquals(File(imported.root, SpeechModelPackage.MANIFEST).readBytes(),
                File(reimported.root, SpeechModelPackage.MANIFEST).readBytes())
            assertArrayEquals(File(imported.root, "encoder.ort").readBytes(), File(reimported.root, "encoder.ort").readBytes())
        } finally {
            imported.root.deleteRecursively()
            copyRoot.deleteRecursively()
        }
    }

    @Test fun exportsRegisteredWhisperFileVerbatim() = runBlocking {
        val context: Application = RuntimeEnvironment.getApplication()
        val registry = ModelRegistry.getInstance(context)
        val payload = ByteArray(1024 * 1024 + 64).also { Random(System.nanoTime()).nextBytes(it) }
        val source = File(context.cacheDir, "export-fixture-${System.nanoTime()}.bin").apply { writeBytes(payload) }
        val registered = try {
            checkNotNull(registry.registerModel(source.absolutePath, copyToInternal = true))
        } finally { source.delete() }
        try {
            val expectedName = File(registered.path).name
            assertEquals(expectedName, SpeechModelExport.suggestedName(context, registered.id, "Whisper Large V3 Turbo"))
            val output = ByteArrayOutputStream()
            assertEquals(payload.size.toLong(), SpeechModelExport.write(context, registered.id, output))
            assertArrayEquals(payload, output.toByteArray())
        } finally {
            registry.unregisterModel(registered.id, deleteFiles = true)
        }
    }

    @Test fun exportsRegisteredDirectoryModelAsZip() = runBlocking {
        val context: Application = RuntimeEnvironment.getApplication()
        val registry = ModelRegistry.getInstance(context)
        val name = "vosk-export-test-${System.nanoTime()}"
        val directory = File(context.filesDir, "models/$name")
        directory.resolve("am").mkdirs()
        directory.resolve("graph").mkdirs()
        directory.resolve("conf").mkdirs()
        directory.resolve("am/final.mdl").writeBytes("am-model".toByteArray())
        directory.resolve("graph/Gr.fst").writeBytes("graph-model".toByteArray())
        directory.resolve("conf/model.conf").writeText("sample-rate=16000\n")
        registry.refreshModels()
        val registered = checkNotNull(registry.registeredModels.value.firstOrNull { it.name == name })
        try {
            assertEquals("$name.zip", SpeechModelExport.suggestedName(context, registered.id, "ignored"))
            val output = ByteArrayOutputStream()
            SpeechModelExport.write(context, registered.id, output)
            val entries = zipEntries(output.toByteArray())
            assertEquals("am-model", entries.getValue("am/final.mdl").decodeToString())
            assertEquals("graph-model", entries.getValue("graph/Gr.fst").decodeToString())
            assertEquals("sample-rate=16000\n", entries.getValue("conf/model.conf").decodeToString())
        } finally {
            registry.unregisterModel(registered.id, deleteFiles = true)
        }
    }

    @Test fun refusesLinksOutsidePackagesAndUnknownModels() {
        val context: Application = RuntimeEnvironment.getApplication()
        assertTrue(runCatching { SpeechModelExport.suggestedName(context, "not-registered") }.exceptionOrNull() is IllegalStateException)
        assertTrue(runCatching { SpeechModelExport.write(context, "not-registered", ByteArrayOutputStream()) }.exceptionOrNull() is IllegalStateException)
        assertEquals("Weird-Name-Q4.zip",
            SpeechModelExport.suggestedName(context, "speech-11111111-1111-1111-1111-111111111111", "Weird/Name: Q4"))
        assertEquals("speech-model.zip",
            SpeechModelExport.suggestedName(context, "speech-11111111-1111-1111-1111-111111111111", "  "))
        val root = File(context.filesDir, "speech-models")
        val imported = LocalSpeechModels(root).importZip(localZip().inputStream())
        val outside = File(context.cacheDir, "outside-${System.nanoTime()}.bin").apply { writeText("secret") }
        try {
            Files.createSymbolicLink(File(imported.root, "escaped.bin").toPath(), outside.toPath())
            val failure = runCatching { SpeechModelExport.write(context, imported.id, ByteArrayOutputStream()) }.exceptionOrNull()
            assertTrue(failure is IllegalStateException)
            assertTrue(outside.isFile)
        } finally {
            outside.delete()
            imported.root.deleteRecursively()
        }
    }
}
