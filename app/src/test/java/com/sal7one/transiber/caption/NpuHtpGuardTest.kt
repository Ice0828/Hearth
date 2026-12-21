package com.sal7one.transiber.caption

import com.sal7one.common_jni.engine.whisper.WhisperAcceleration
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class NpuHtpGuardTest {
    @Before
    fun resetOwner() = NpuHtpGuard.reset()

    @After
    fun clearOwner() = NpuHtpGuard.reset()

    @Test
    fun whisperPlanCoversEveryOwnerAndRequestedAcceleration() {
        for (owner in listOf(null, NpuHtpOwner.WHISPER, NpuHtpOwner.COHERE)) {
            for (requested in WhisperAcceleration.entries) {
                val plan = planWhisperAcceleration(requested, owner)
                val conflict = owner == NpuHtpOwner.COHERE
                when {
                    conflict && requested == WhisperAcceleration.NPU -> {
                        assertEquals(WhisperAcceleration.NPU, plan.acceleration)
                        assertEquals(WHISPER_NPU_CONFLICT_ERROR, plan.error)
                        assertNull(plan.notice)
                    }
                    conflict && requested == WhisperAcceleration.AUTO -> {
                        assertEquals(WhisperAcceleration.VULKAN, plan.acceleration)
                        assertNull(plan.error)
                        assertEquals(WHISPER_AUTO_CONFLICT_NOTICE, plan.notice)
                    }
                    else -> {
                        assertEquals(requested, plan.acceleration)
                        assertNull(plan.error)
                        assertNull(plan.notice)
                    }
                }
            }
        }
    }

    @Test
    fun whisperExplicitNpuConflictTextTellsTheUserHowToRecover() {
        val plan = planWhisperAcceleration(WhisperAcceleration.NPU, NpuHtpOwner.COHERE)
        val error = plan.error
        assertNotNull(error)
        assertTrue(error!!.contains("Cohere NPU"))
        assertTrue(error.contains("HTP/VTCM"))
        assertTrue(error.contains("Fully close and reopen Hearth"))
        assertTrue(error.contains("Vulkan or CPU"))
        assertNull(plan.notice)
    }

    @Test
    fun whisperAutoConflictTextExplainsTheVulkanFallback() {
        val notice = planWhisperAcceleration(WhisperAcceleration.AUTO, NpuHtpOwner.COHERE).notice
        assertEquals(WHISPER_AUTO_CONFLICT_NOTICE, notice)
        assertTrue(notice!!.contains("running on Vulkan"))
        assertTrue(notice.contains("Fully close and reopen Hearth"))
    }

    @Test
    fun cohereConflictOnlyAppliesAfterWhisperOwnsHtp() {
        assertEquals(COHERE_NPU_CONFLICT_ERROR, cohereNpuConflictError(NpuHtpOwner.WHISPER))
        assertNull(cohereNpuConflictError(null))
        assertNull(cohereNpuConflictError(NpuHtpOwner.COHERE))
        val error = COHERE_NPU_CONFLICT_ERROR
        assertTrue(error.contains("Whisper Hexagon NPU"))
        assertTrue(error.contains("HTP/VTCM"))
        assertTrue(error.contains("Fully close and reopen Hearth"))
        assertTrue(error.contains("or choose CPU"))
    }

    @Test
    fun whisperOwnerResolvesOnlyFromARealHexagonRuntimeDescription() {
        assertEquals(NpuHtpOwner.WHISPER, whisperResolvedOwner("Hexagon NPU: HTP0 (Hexagon) + CPU"))
        assertEquals(NpuHtpOwner.WHISPER, whisperResolvedOwner("hexagon npu: htp0"))
        assertNull(whisperResolvedOwner("Vulkan0 (Adreno) + CPU"))
        assertNull(whisperResolvedOwner("CPU"))
        assertNull(whisperResolvedOwner(""))
    }

    @Test
    fun cohereOwnerResolvesOnlyForNpuWithoutCpuFallback() {
        val npu = "Cohere Transcribe 2 · frontend: CPU · primary compute: htp0 · bounded windowed partials"
        val fallback = "Cohere Transcribe 2 · frontend: CPU · primary compute: cpu · utterance finals · " +
            "NPU unavailable, CPU fallback: ggml-hex: HTP0 failed to start session: 0x80000402"
        assertEquals(NpuHtpOwner.COHERE, cohereResolvedOwner("npu", npu))
        assertNull(cohereResolvedOwner("npu", fallback))
        assertNull(cohereResolvedOwner("npu", "CPU FALLBACK"))
        assertNull(cohereResolvedOwner("cpu", npu))
        assertNull(cohereResolvedOwner("vulkan", npu))
        assertNull(cohereResolvedOwner("", ""))
        assertNull(cohereResolvedOwner("npu", "Cohere Transcribe 2 · primary compute: cpu · cpu fallback: reason"))
    }

    @Test
    fun whisperAutoFallbackNamesTheActualPlacement() {
        assertEquals(
            "Hexagon NPU could not start, so Whisper is running on Vulkan instead. " +
                "Fully close and reopen Hearth to retry the Hexagon NPU.",
            whisperAutoFallbackNotice(WhisperAcceleration.AUTO, "Vulkan0 (Adreno) + CPU"),
        )
        assertEquals(
            "Hexagon NPU could not start, so Whisper is running on CPU instead. " +
                "Fully close and reopen Hearth to retry the Hexagon NPU.",
            whisperAutoFallbackNotice(WhisperAcceleration.AUTO, "CPU"),
        )
        assertEquals(
            "Hexagon NPU could not start, so Whisper is running on CPU instead. " +
                "Fully close and reopen Hearth to retry the Hexagon NPU.",
            whisperAutoFallbackNotice(WhisperAcceleration.AUTO, ""),
        )
        // A real Hexagon placement is not a fallback.
        assertNull(whisperAutoFallbackNotice(WhisperAcceleration.AUTO, "Hexagon NPU: HTP0 (Hexagon) + CPU"))
        // Explicit requests use the explicit error/selection path instead.
        assertNull(whisperAutoFallbackNotice(WhisperAcceleration.NPU, "Vulkan0"))
        assertNull(whisperAutoFallbackNotice(WhisperAcceleration.VULKAN, "CPU"))
        assertNull(whisperAutoFallbackNotice(WhisperAcceleration.CPU, "CPU"))
    }

    @Test
    fun cohereFallbackNoticeReportsCpuAndIncludesATrimmedReason() {
        val fallback = "Cohere Transcribe 2 · frontend: CPU · primary compute: cpu · utterance finals · " +
            "NPU unavailable, CPU fallback: ggml-hex: HTP0 failed to start session: 0x80000402"
        val notice = cohereFallbackNotice("npu", fallback)
        assertEquals(
            "Cohere NPU is unavailable, so captions are running on CPU. Fully close and reopen Hearth to " +
                "retry it. (ggml-hex: HTP0 failed to start session: 0x80000402)",
            notice,
        )
        val bare = cohereFallbackNotice("npu", "primary compute: cpu · NPU unavailable, CPU FALLBACK")
        assertEquals(
            "Cohere NPU is unavailable, so captions are running on CPU. Fully close and reopen Hearth to " +
                "retry it.",
            bare!!,
        )
        val longReason = "x".repeat(400)
        val trimmed = cohereFallbackNotice("npu", "CPU fallback: $longReason")!!
        assertTrue(trimmed.length < 260)
        assertTrue(trimmed.endsWith("…)"))
        assertNull(cohereFallbackNotice("npu", "primary compute: htp0 · utterance finals"))
        assertNull(cohereFallbackNotice("cpu", "CPU fallback: reason"))
        assertNull(cohereFallbackNotice("vulkan", "CPU fallback: reason"))
        assertNull(cohereFallbackNotice("npu", ""))
    }

    @Test
    fun releasingWhisperUnblocksCohereNpu() {
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        assertEquals(COHERE_NPU_CONFLICT_ERROR, cohereNpuConflictError(NpuHtpGuard.owner))
        NpuHtpGuard.release(NpuHtpOwner.WHISPER)
        assertNull(NpuHtpGuard.owner)
        assertNull(cohereNpuConflictError(NpuHtpGuard.owner))
    }

    @Test
    fun releasingCohereUnblocksWhisperNpuAndAuto() {
        NpuHtpGuard.owner = NpuHtpOwner.COHERE
        assertEquals(WHISPER_NPU_CONFLICT_ERROR,
            planWhisperAcceleration(WhisperAcceleration.NPU, NpuHtpGuard.owner).error)
        NpuHtpGuard.release(NpuHtpOwner.COHERE)
        assertNull(NpuHtpGuard.owner)
        for (requested in listOf(WhisperAcceleration.NPU, WhisperAcceleration.AUTO)) {
            val plan = planWhisperAcceleration(requested, NpuHtpGuard.owner)
            assertEquals(requested, plan.acceleration)
            assertNull(plan.error)
            assertNull(plan.notice)
        }
    }

    @Test
    fun releasingAnotherFamilyOrNullDoesNotClearCurrentOwner() {
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        NpuHtpGuard.release(NpuHtpOwner.COHERE)
        assertEquals(NpuHtpOwner.WHISPER, NpuHtpGuard.owner)
        NpuHtpGuard.release(null)
        assertEquals(NpuHtpOwner.WHISPER, NpuHtpGuard.owner)
    }

    @Test
    fun sequentialWhisperRestartReclaimsNpuOwnership() {
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        NpuHtpGuard.release(NpuHtpOwner.WHISPER)
        val plan = planWhisperAcceleration(WhisperAcceleration.NPU, NpuHtpGuard.owner)
        assertEquals(WhisperAcceleration.NPU, plan.acceleration)
        assertNull(plan.error)
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        assertEquals(NpuHtpOwner.WHISPER, NpuHtpGuard.owner)
    }

    @Test
    fun guardOwnerIsProcessWideAndResettable() {
        assertNull(NpuHtpGuard.owner)
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        assertEquals(NpuHtpOwner.WHISPER, NpuHtpGuard.owner)
        assertNotNull(cohereNpuConflictError(NpuHtpGuard.owner))
        NpuHtpGuard.reset()
        assertNull(NpuHtpGuard.owner)
    }
}
