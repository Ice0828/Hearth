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
}
