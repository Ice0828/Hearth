package com.sal7one.transiber.caption

import android.content.Context
import com.sal7one.transiber.downloads.FileDownloads
import com.sal7one.transiber.models.ModelRegistry
import com.sal7one.transiber.preferences.ModelSourceBindings
import com.sal7one.transiber.reading.ReadingOverlayService
import java.io.File

/**
 * Deletes Hearth's verified app-private copy of an installed speech model.
 *
 * Only the private copy is removed: the original imported file and the
 * downloaded archive stay where they are (the download queue removes those
 * separately). A selection that pointed at the deleted copy is cleared so the
 * user has to pick another installed model before captions can run again.
 */
internal object SpeechModelDeletion {
    private val localPackage = Regex("speech-[0-9a-f-]{36}")

    suspend fun delete(context: Context, installedId: String) {
        require(installedId.isNotBlank()) { "Missing installed model identity" }
        check(!CaptionCaptureService.running.value && !ReadingOverlayService.running.value) {
            "Stop live captions or reading before deleting a model"
        }
        if (localPackage.matches(installedId)) {
            val store = LocalSpeechModels(File(context.filesDir, "speech-models"))
            check(store.delete(installedId)) { "Installed speech model is missing: $installedId" }
            ModelSourceBindings.forget(context, installedId)
        } else {
            val registry = ModelRegistry.getInstance(context)
            val model = registry.getModel(installedId) ?: error("Installed model is not registered: $installedId")
            check(model.source == ModelRegistry.ModelSource.INTERNAL) {
                "Only Hearth's private model copy can be deleted"
            }
            registry.unregisterModel(installedId, deleteFiles = true)
        }
        CaptionConfigStore.update(context) { config ->
            if (config.modelId == installedId) config.copy(modelId = "", speechSelectionRevision = config.speechSelectionRevision + 1)
            else config
        }
        FileDownloads(context).forgetInstalled(installedId)
    }
}
