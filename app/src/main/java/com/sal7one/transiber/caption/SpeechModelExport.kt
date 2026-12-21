package com.sal7one.transiber.caption

import android.content.Context
import android.net.Uri
import com.sal7one.common_jni.model.ModelIntegrity
import com.sal7one.transiber.models.ModelRegistry
import java.io.File
import java.io.FileInputStream
import java.io.OutputStream
import java.nio.file.Files
import java.util.zip.CRC32
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Exports the verified app-private copy of an installed speech model so it can
 * be kept or shared with another device or platform without downloading it
 * again.
 *
 * Single-file models (Whisper GGML) are written as the raw file with its
 * original name. Package models are written as a ZIP with the package manifest
 * at the archive root, which Hearth's speech import accepts again.
 */
internal object SpeechModelExport {
    private val localPackage = Regex("speech-[0-9a-f-]{36}")
    private const val BUFFER = 64 * 1024

    /** Suggested export file name; packages become ZIPs, Whisper keeps its `.bin` name. */
    fun suggestedName(context: Context, installedId: String, label: String = ""): String {
        require(installedId.isNotBlank()) { "Missing installed model identity" }
        if (localPackage.matches(installedId)) return "${safeName(label)}.zip"
        val model = ModelRegistry.getInstance(context).getModel(installedId)
            ?: error("Installed model is not registered: $installedId")
        val name = File(model.path).name.ifBlank { model.name }
        return if (model.isDirectory) "${safeName(name)}.zip" else safeName(name)
    }

    /** Streams the installed copy to a SAF destination; removes the partial file on failure. */
    fun export(context: Context, installedId: String, destination: Uri): Long = try {
        val output = context.contentResolver.openOutputStream(destination, "w")
            ?: error("Cannot open the export destination")
        output.use { write(context, installedId, it) }
    } catch (e: Exception) {
        runCatching { context.contentResolver.delete(destination, null, null) }
        throw e
    }

    /** Writes the installed copy to [output] and returns the number of model bytes written. */
    fun write(context: Context, installedId: String, output: OutputStream): Long {
        require(installedId.isNotBlank()) { "Missing installed model identity" }
        if (localPackage.matches(installedId)) {
            val root = File(context.filesDir, "speech-models")
            val directory = File(root, installedId)
            check(directory.parentFile?.canonicalFile == root.canonicalFile && ModelIntegrity.isContained(root, directory)) {
                "Speech model path is outside the model store: $installedId"
            }
            check(directory.isDirectory) { "Installed speech model is missing: $installedId" }
            return zipDirectory(directory, output)
        }
        val registry = ModelRegistry.getInstance(context)
        val model = registry.getModel(installedId) ?: error("Installed model is not registered: $installedId")
        check(model.source == ModelRegistry.ModelSource.INTERNAL) {
            "Only Hearth's private model copy can be exported"
        }
        val modelsDir = File(context.filesDir, "models")
        val source = File(model.path)
        check(source != modelsDir && ModelIntegrity.isContained(modelsDir, source)) {
            "Model path is outside the private model root"
        }
        return if (model.isDirectory || source.isDirectory) {
            check(source.isDirectory) { "Installed model is missing: $installedId" }
            zipDirectory(source, output)
        } else {
            check(source.isFile) { "Installed model is missing: $installedId" }
            FileInputStream(source).use { input -> input.copyTo(output, BUFFER).toLong() }
        }
    }

    private fun safeName(raw: String): String {
        val cleaned = raw.trim().replace(Regex("[^\\p{L}\\p{N}._-]+"), "-").trim('-', '.', '_')
        return cleaned.ifEmpty { "speech-model" }.take(96)
    }

    private fun zipDirectory(directory: File, output: OutputStream): Long {
        val entries = mutableListOf<Pair<String, File>>()
        collect(directory, directory, entries)
        val zip = ZipOutputStream(output)
        var total = 0L
        entries.forEach { (relative, file) ->
            if (file.isDirectory) {
                zip.putNextEntry(ZipEntry("$relative/"))
                zip.closeEntry()
                return@forEach
            }
            val entry = ZipEntry(relative).apply {
                method = ZipEntry.STORED
                size = file.length()
                compressedSize = size
                crc = crc32(file)
            }
            zip.putNextEntry(entry)
            FileInputStream(file).use { input -> total += input.copyTo(zip, BUFFER) }
            zip.closeEntry()
        }
        zip.finish()
        zip.flush()
        return total
    }

    private fun collect(root: File, current: File, entries: MutableList<Pair<String, File>>) {
        val children = current.listFiles() ?: error("Cannot read model package: ${current.name}")
        children.sortedBy { it.name }.forEach { child ->
            val relative = child.relativeTo(root).invariantSeparatorsPath
            check(!Files.isSymbolicLink(child.toPath())) { "Refusing to export a link: $relative" }
            check(ModelIntegrity.isContained(root, child)) { "Refusing to export a path outside the package: $relative" }
            entries += relative to child
            if (child.isDirectory) collect(root, child, entries)
            else check(child.isFile) { "Unsupported model package entry: $relative" }
        }
    }

    private fun crc32(file: File): Long {
        val crc = CRC32()
        val buffer = ByteArray(BUFFER)
        FileInputStream(file).use { input ->
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                crc.update(buffer, 0, read)
            }
        }
        return crc.value
    }
}
