package com.sal7one.transiber.models

import com.sal7one.common_jni.translation.Ct2Catalog
import com.sal7one.transiber.caption.CaptionEngineChoice
import com.sal7one.transiber.caption.SpeechAccelerationStore
import com.sal7one.transiber.caption.speechBackend
import com.sal7one.transiber.settings.ct2BrowserMatches
import com.sal7one.transiber.settings.speechCheckpointGroups
import org.junit.Assert.*
import org.junit.Test

class ModelHardwareFilterTest {
    @Test fun speechPathsFollowRuntimeChoicesAndNeverClaimQwenGpu() {
        val catalog = SpeechArtifactCatalog.all
        // "auto" is a fallback chain, not a device path, so it is never a placement.
        for (item in catalog) assertEquals(SpeechAccelerationStore.choices(item.engine).filter { it != "cpu" && it != "auto" }.toSet(), speechGpuPaths(item))
        // Whisper now exposes its NPU and Vulkan plugins separately, and "auto" is a
        // fallback chain rather than a device, so neither may be listed as a placement.
        catalog.filter { it.engine == CaptionEngineChoice.WHISPER }.also { assertTrue(it.isNotEmpty()) }
            .forEach {
                assertEquals(setOf("npu", "vulkan"), speechGpuPaths(it))
                assertEquals(listOf("auto", "npu", "vulkan", "cpu"), speechInferencePaths(it))
            }
        for (engine in listOf(CaptionEngineChoice.COHERE, CaptionEngineChoice.FUNASR_MLT, CaptionEngineChoice.VOXTRAL)) {
            val models = catalog.filter { it.engine == engine }
            assertTrue(models.isNotEmpty())
            models.forEach { assertEquals(setOf("vulkan"), speechGpuPaths(it)) }
        }
        catalog.filter { it.engine == CaptionEngineChoice.TRANSCRIBEPSY }.also { assertTrue(it.isNotEmpty()) }
            .forEach { assertEquals(setOf("vulkan", "opencl"), speechGpuPaths(it)) }
        catalog.filter { it.engine in setOf(CaptionEngineChoice.QWEN, CaptionEngineChoice.VOSK) }
            .forEach { assertTrue(speechGpuPaths(it).isEmpty()) }
        val arm32 = catalog.first { it.engine == CaptionEngineChoice.WHISPER }.copy(supportedAbis = setOf("armeabi-v7a"))
        assertTrue(speechGpuPaths(arm32).isEmpty())
    }

    @Test fun speechCardsShowEveryInferencePathIncludingDefaultCpuWithoutChangingFilterPaths() {
        val catalog = SpeechArtifactCatalog.all
        for (item in catalog) {
            val paths = speechInferencePaths(item)
            assertEquals(SpeechAccelerationStore.choices(item.engine), paths)
            // CPU stays offered and stays the default everywhere it is supported.
            assertTrue("CPU path missing on ${item.id}", "cpu" in paths)
        }
        val cohereV2 = catalog.first { it.family == "cohere-v2" }
        assertEquals(listOf("cpu", "vulkan", "npu"), speechInferencePaths(cohereV2))
        assertEquals(setOf("vulkan", "npu"), speechGpuPaths(cohereV2))
        val qwen = catalog.first { it.engine == CaptionEngineChoice.QWEN }
        assertEquals(listOf("cpu"), speechInferencePaths(qwen))
        assertTrue(speechGpuPaths(qwen).isEmpty())
        for (engine in CaptionEngineChoice.entries.filter { it.speechBackend != null }) {
            val item = catalog.firstOrNull { it.engine == engine } ?: continue
            assertTrue("CPU path missing on ${item.id}", "cpu" in speechInferencePaths(item))
        }
    }

    @Test fun speechFilteringComposesWithoutSplittingCheckpointQuantizations() {
        val catalog = SpeechArtifactCatalog.all
        val gpu = speechCheckpointGroups(catalog, "", "", "", false, emptySet(), ModelHardwareFilter.GPU)
        assertTrue(gpu.isNotEmpty())
        gpu.flatten().forEach { assertTrue(speechGpuPaths(it).isNotEmpty()) }
        val opencl = speechCheckpointGroups(catalog, "", "", "", false, emptySet(), ModelHardwareFilter.OPENCL)
        assertTrue(opencl.isNotEmpty())
        assertTrue(opencl.flatten().all { it.engine == CaptionEngineChoice.TRANSCRIBEPSY })
        val selected = catalog.first { it.engine == CaptionEngineChoice.WHISPER && "ar" in it.languages }
        val shown = speechCheckpointGroups(catalog, selected.family, "ar", "", true, setOf(selected.id), ModelHardwareFilter.VULKAN)
        assertEquals(listOf(selected.id), shown.flatten().map { it.id })
        assertTrue(speechCheckpointGroups(catalog, "qwen3-asr", "", "", false, emptySet(), ModelHardwareFilter.GPU).isEmpty())
    }

    @Test fun npuFilterSelectsOnlyArtifactsWhoseRuntimeOffersItAndGpuStillMatchesThem() {
        val catalog = SpeechArtifactCatalog.all
        val npu = speechCheckpointGroups(catalog, "", "", "", false, emptySet(), ModelHardwareFilter.NPU)
        assertTrue(npu.isNotEmpty())
        npu.flatten().forEach {
            assertTrue("NPU filter returned ${it.id}", "npu" in speechGpuPaths(it))
            // The broader GPU filter keeps matching NPU placements.
            assertTrue(ModelHardwareFilter.GPU.matches(speechGpuPaths(it)))
        }
        // An NPU-only path is selected by the broad GPU filter too, not just by NPU.
        val npuOnly = setOf("npu")
        assertTrue(ModelHardwareFilter.GPU.matches(npuOnly))
        assertTrue(ModelHardwareFilter.NPU.matches(npuOnly))
        assertFalse(ModelHardwareFilter.VULKAN.matches(npuOnly))
        assertFalse(ModelHardwareFilter.CPU_ONLY.matches(npuOnly))
        // Both engines that ship an NPU runtime are reachable through the dropdown.
        assertEquals(setOf(CaptionEngineChoice.WHISPER, CaptionEngineChoice.COHERE_V2),
            npu.flatten().map { it.engine }.toSet())
        assertTrue(speechCheckpointGroups(catalog, "cohere", "", "", false, emptySet(), ModelHardwareFilter.NPU).isEmpty())
        assertTrue(speechCheckpointGroups(catalog, "qwen3-asr", "", "", false, emptySet(), ModelHardwareFilter.NPU).isEmpty())
        assertEquals(ModelHardwareFilter.NPU, ModelHardwareFilter.fromKey("npu"))
    }

    @Test fun translationGpuExcludesAllCompactCt2AndMarianRoutes() {
        assertEquals(setOf("vulkan", "opencl"), translationGpuPaths(true))
        assertTrue(ModelHardwareFilter.GPU.matches(translationGpuPaths(true)))
        assertFalse(ModelHardwareFilter.CPU_ONLY.matches(translationGpuPaths(true)))
        assertTrue(ModelHardwareFilter.CPU_ONLY.matches(translationGpuPaths(false)))
        for (spec in Ct2Catalog.models) {
            for (filter in listOf(ModelHardwareFilter.GPU, ModelHardwareFilter.VULKAN, ModelHardwareFilter.OPENCL))
                assertFalse(ct2BrowserMatches(spec, "", "any", "any", "any", filter))
            assertTrue(ct2BrowserMatches(spec, "", "any", "any", "any", ModelHardwareFilter.CPU_ONLY))
        }
        assertEquals(ModelHardwareFilter.ALL, ModelHardwareFilter.fromKey("metal"))
    }
}
