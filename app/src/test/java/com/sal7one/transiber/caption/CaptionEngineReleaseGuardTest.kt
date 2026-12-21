package com.sal7one.transiber.caption

import android.app.Application
import com.sal7one.common_jni.engine.CancellableSttEngine
import com.sal7one.common_jni.engine.whisper.WhisperAcceleration
import com.sal7one.common_jni.model.AudioChunk
import com.sal7one.common_jni.model.ModelInfo
import com.sal7one.common_jni.model.PartialTranscript
import com.sal7one.common_jni.model.SttConfig
import com.sal7one.common_jni.model.SttEngineType
import com.sal7one.common_jni.model.TranscriptResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.util.ReflectionHelpers
import java.util.concurrent.atomic.AtomicInteger

/** Releasing an engine must clear its NPU ownership so a later family switch is not blocked. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [28], manifest = Config.NONE, application = Application::class)
class CaptionEngineReleaseGuardTest {
    private class ReleasableEngine : CancellableSttEngine {
        override val engineType = SttEngineType.WHISPER
        override val isInitialized = true
        override val currentModel: ModelInfo? = null
        val releases = AtomicInteger()
        override suspend fun initialize(modelPath: String, config: SttConfig) = Result.success(Unit)
        override suspend fun pushAudioChunk(chunk: AudioChunk) = Result.success(Unit)
        override suspend fun getPartialTranscript(): PartialTranscript? = null
        override suspend fun finalize() = Result.success(TranscriptResult.EMPTY)
        override suspend fun reset() = Result.success(Unit)
        override suspend fun release() { releases.incrementAndGet() }
        override fun cancel() = Unit
        override suspend fun transcribeBatch(
            samples: ShortArray,
            sampleRate: Int,
            onProgress: ((Float) -> Unit)?,
        ) = Result.success(TranscriptResult.EMPTY)
    }

    @Before
    fun resetOwner() = NpuHtpGuard.reset()

    @After
    fun clearOwner() = NpuHtpGuard.reset()

    @Test
    fun stoppingAPausedEngineReleasesItAndClearsWhisperOwnership() = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val controller = CaptionEngineController(RuntimeEnvironment.getApplication(), scope)
        val engine = ReleasableEngine()
        NpuHtpGuard.owner = NpuHtpOwner.WHISPER
        ReflectionHelpers.setField(controller, "engine", engine)
        ReflectionHelpers.setField(controller, "engineHtpOwner", NpuHtpOwner.WHISPER)
        try {
            controller.pauseProcessing()
            withTimeout(5_000) { controller.awaitReleased() }
            assertEquals(1, engine.releases.get())
            assertNull(NpuHtpGuard.owner)
            assertNull(cohereNpuConflictError(NpuHtpGuard.owner))
        } finally {
            controller.shutdown()
            controller.awaitReleased()
            scope.cancel()
        }
    }

    @Test
    fun shutdownClearsOwnershipAfterRelease() = runBlocking {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val controller = CaptionEngineController(RuntimeEnvironment.getApplication(), scope)
        val engine = ReleasableEngine()
        NpuHtpGuard.owner = NpuHtpOwner.COHERE
        ReflectionHelpers.setField(controller, "engine", engine)
        ReflectionHelpers.setField(controller, "engineHtpOwner", NpuHtpOwner.COHERE)
        try {
            controller.shutdown()
            controller.awaitReleased()
            assertEquals(1, engine.releases.get())
            assertNull(NpuHtpGuard.owner)
            val plan = planWhisperAcceleration(WhisperAcceleration.NPU, NpuHtpGuard.owner)
            assertEquals(WhisperAcceleration.NPU, plan.acceleration)
            assertNull(plan.error)
            assertNull(plan.notice)
        } finally {
            scope.cancel()
        }
    }
}
