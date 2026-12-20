package com.sal7one.transiber.models

import com.sal7one.common_jni.translation.TranslationAcceleration
import com.sal7one.transiber.caption.SpeechAccelerationStore

/** Runtime paths, not a claim that a driver/model has passed device inference. */
internal enum class ModelHardwareFilter(val key: String) {
    ALL("all"), GPU("gpu"), NPU("npu"), VULKAN("vulkan"), OPENCL("opencl"), CPU_ONLY("cpu-only");

    fun matches(paths: Set<String>): Boolean = when (this) {
        ALL -> true
        // GPU keeps matching NPU-only artifacts: both are non-CPU placement.
        GPU -> paths.isNotEmpty()
        NPU -> "npu" in paths
        VULKAN -> "vulkan" in paths
        OPENCL -> "opencl" in paths
        CPU_ONLY -> paths.isEmpty()
    }

    companion object {
        fun fromKey(key: String?) = entries.firstOrNull { it.key == key } ?: ALL
    }
}

/** "auto" is a fallback chain, not one device path, so it is not listed as a placement. */
private val nonPlacementChoices = setOf("cpu", "auto")

internal fun speechGpuPaths(artifact: SpeechArtifact): Set<String> =
    if ("arm64-v8a" !in artifact.supportedAbis) emptySet()
    else SpeechAccelerationStore.choices(artifact.engine).filterTo(linkedSetOf()) { it !in nonPlacementChoices }

/** Card display only: every runtime path, including the default CPU. Filtering keeps using speechGpuPaths. */
internal fun speechInferencePaths(artifact: SpeechArtifact): List<String> =
    SpeechAccelerationStore.choices(artifact.engine)

/** GGUF uses the shared translation session; CT2/Marian currently use CPU. */
internal fun translationGpuPaths(gguf: Boolean): Set<String> =
    if (gguf) TranslationAcceleration.entries.filter { it != TranslationAcceleration.CPU }.mapTo(linkedSetOf()) { it.id }
    else emptySet()
