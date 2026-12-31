package com.sal7one.common_jni.engine.whisper

import com.sal7one.common_jni.model.SttConfig
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class WhisperAccelerationTest {
    @Test fun accelerationIdsCoverAutoNpuVulkanAndCpuAndDefaultToAuto() {
        assertEquals(listOf("cpu", "vulkan", "auto", "npu"), WhisperAcceleration.entries.map { it.id })
        assertEquals(WhisperAcceleration.AUTO, SttConfig().whisperAcceleration)
        assertTrue(SttConfig().toJson().contains("\"whisperAcceleration\":\"auto\""))
        assertEquals("npu", WhisperAcceleration.NPU.id)
        assertEquals("vulkan", WhisperAcceleration.VULKAN.id)
    }

    @Test fun streamingDefaultsCarryWhisperPauseCommitBoundsAndPauseKey() {
        val streaming = SttConfig.forStreaming()
        assertTrue(streaming.toJson().contains("\"checkWhisperLanguage\":false"))
        assertTrue(streaming.copy(checkWhisperLanguage = true).toJson().contains("\"checkWhisperLanguage\":true"))
        assertEquals(8000, streaming.maxSegmentLengthMs)
        assertEquals(-45.0f, streaming.silenceThresholdDb, 0.0f)
        assertEquals(400, streaming.vadPauseMs)
        assertEquals(30000, SttConfig.forBatch().maxSegmentLengthMs)
        val json = streaming.toJson()
        assertTrue(json.contains("\"maxSegmentLengthMs\":8000"))
        assertTrue(json.contains("\"vadPauseMs\":400"))
        assertTrue(json.contains("\"silenceThresholdDb\":-45"))
    }
}
