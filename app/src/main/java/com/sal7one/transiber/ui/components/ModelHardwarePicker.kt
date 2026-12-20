package com.sal7one.transiber.ui.components

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import com.sal7one.transiber.R
import com.sal7one.transiber.i18n.rememberUiText
import com.sal7one.transiber.models.ModelHardwareFilter

@Composable
internal fun ModelHardwarePicker(filter: ModelHardwareFilter, onChange: (String) -> Unit) {
    val text = rememberUiText()
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        ModelFilterPicker(text(R.string.model_hardware_filter), filter.key, listOf(
            ModelHardwareFilter.ALL.key to text(R.string.model_hardware_all),
            ModelHardwareFilter.GPU.key to text(R.string.model_hardware_gpu),
            ModelHardwareFilter.NPU.key to text(R.string.translation_acceleration_npu),
            ModelHardwareFilter.VULKAN.key to text(R.string.translation_acceleration_vulkan),
            ModelHardwareFilter.OPENCL.key to text(R.string.translation_acceleration_opencl),
            ModelHardwareFilter.CPU_ONLY.key to text(R.string.model_hardware_cpu),
        ), onChange)
        if (filter != ModelHardwareFilter.ALL) Text(text(when (filter) {
            ModelHardwareFilter.CPU_ONLY -> R.string.model_hardware_cpu_hint
            ModelHardwareFilter.NPU -> R.string.model_hardware_npu_hint
            else -> R.string.model_hardware_gpu_hint
        }), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Model-card inference paths across all engines; the engine's own default is marked. */
@Composable
internal fun ModelInferencePaths(paths: List<String>, defaultPath: String = "cpu") {
    if (paths.isEmpty()) return
    val text = rememberUiText()
    val rendered = paths.joinToString(" · ") { path ->
        val name = text(when (path) {
            "cpu" -> R.string.translation_acceleration_cpu
            "vulkan" -> R.string.translation_acceleration_vulkan
            "opencl" -> R.string.translation_acceleration_opencl
            "npu" -> R.string.translation_acceleration_npu
            "auto" -> R.string.translation_acceleration_auto
            else -> R.string.translation_acceleration_cpu
        })
        if (path == defaultPath) "$name (${text(R.string.model_inference_path_default)})" else name
    }
    Text(text(R.string.model_inference_paths, rendered), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary)
}

@Composable
internal fun ModelGpuPaths(paths: Set<String>) {
    if (paths.isEmpty()) return
    val text = rememberUiText()
    Text(text(R.string.model_hardware_paths, paths.joinToString(" · ") { path -> text(when (path) {
        "vulkan" -> R.string.translation_acceleration_vulkan
        "npu" -> R.string.translation_acceleration_npu
        else -> R.string.translation_acceleration_opencl
    }) }), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary)
}
