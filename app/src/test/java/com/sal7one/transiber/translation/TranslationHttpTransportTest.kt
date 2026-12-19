package com.sal7one.transiber.translation

import kotlinx.coroutines.*
import okhttp3.Request
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeUnit

class TranslationHttpTransportTest {
    @Test fun offlineGateMakesNoRequest() = runBlocking {
        MockWebServer().use { server ->
            TranslationHttpTransport(enabled = false).use { transport ->
                val result = runCatching { transport.execute(Request.Builder().url(server.url("/")).build()) }
                assertTrue(result.exceptionOrNull()?.message.orEmpty().contains("offline build"))
                assertEquals(0, server.requestCount)
            }
        }
    }
    @Test fun rateLimitedHttpErrorIsOneShortSentenceAndNeverTheBody() = runBlocking {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setResponseCode(429)
                .setBody("<html><head><title>429</title></head><body>quota exhausted key=private-key</body></html>"))
            TranslationHttpTransport(enabled = true).use { transport ->
                val failure = runCatching { transport.execute(Request.Builder().url(server.url("/")).build(), "private-key") }
                    .exceptionOrNull()
                val message = failure?.message.orEmpty()
                assertEquals(TranslationHttpErrors.rateLimited(null, 429), message)
                assertTrue(message.contains("429"))
                assertFalse("the body must not leak: $message", message.contains("quota"))
                assertFalse("no HTML tags may reach the overlay: $message", message.contains("<"))
                assertTrue(message.length <= TranslationHttpErrors.MAX_MESSAGE_LENGTH)
            }
        }
    }
    @Test fun nonRateLimitHttpErrorStripsHtmlRedactsKeyAndStaysBounded() = runBlocking {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setResponseCode(400)
                .setBody("<html><body>bad key=private-key ${"x".repeat(500)}</body></html>"))
            TranslationHttpTransport(enabled = true).use { transport ->
                val message = runCatching { transport.execute(Request.Builder().url(server.url("/")).build(), "private-key") }
                    .exceptionOrNull()?.message.orEmpty()
                assertTrue("the status stays visible: $message", message.startsWith("HTTP 400"))
                assertTrue("the secret is redacted: $message", message.contains("[redacted key]"))
                assertFalse("no HTML tags: $message", message.contains("<"))
                assertFalse("no HTML entities: $message", message.contains("&"))
                assertTrue("bounded: ${message.length}", message.length <= TranslationHttpErrors.MAX_MESSAGE_LENGTH)
            }
        }
    }
    @Test fun rateLimitStatusIsCarriedSoTheCallerCanRetryAnotherClient() = runBlocking {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setResponseCode(302).setBody("<html>302</html>"))
            TranslationHttpTransport(enabled = true).use { transport ->
                val failure = runCatching { transport.execute(Request.Builder().url(server.url("/")).build()) }.exceptionOrNull()
                // The caller retries only Google's rate-limit family, so the code must survive.
                assertTrue(failure is TranslationHttpStatus)
                assertEquals(302, (failure as TranslationHttpStatus).code)
                assertFalse(failure!!.message.orEmpty().contains("<"))
            }
        }
    }
    @Test fun redirectsAreNeverFollowedWithCredentials() = runBlocking {
        MockWebServer().use { source -> MockWebServer().use { destination ->
            source.enqueue(MockResponse().setResponseCode(307).setHeader("Location", destination.url("/steal")))
            TranslationHttpTransport(enabled = true).use { transport ->
                val result = runCatching { transport.execute(Request.Builder().url(source.url("/translate")).header("Authorization", "private-key").build()) }
                assertTrue(result.exceptionOrNull()?.message.orEmpty().contains("HTTP 307"))
                assertEquals(1, source.requestCount); assertEquals(0, destination.requestCount)
            }
        } }
    }
    @Test fun cancellingCoroutineCancelsPendingHttpAndCloseRejectsNewCalls() = runBlocking {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setBody("delayed").setHeadersDelay(2, TimeUnit.SECONDS))
            val transport = TranslationHttpTransport(enabled = true)
            val job = launch { transport.execute(Request.Builder().url(server.url("/")).build()) }
            withContext(Dispatchers.IO) { assertNotNull(server.takeRequest(1, TimeUnit.SECONDS)) }
            withTimeout(1000) { job.cancelAndJoin() }
            transport.close()
            val failure = runCatching { transport.execute(Request.Builder().url(server.url("/")).build()) }.exceptionOrNull()
            assertTrue(failure?.message.orEmpty().contains("closed"))
            assertEquals(1, server.requestCount)
        }
    }
    @Test fun oversizedBodyCannotBecomeSuccessfulTranslation() = runBlocking {
        MockWebServer().use { server ->
            server.enqueue(MockResponse().setBody("x".repeat(2 * 1024 * 1024 + 1)))
            TranslationHttpTransport(enabled = true).use { transport ->
                val failure = runCatching { transport.execute(Request.Builder().url(server.url("/")).build()) }.exceptionOrNull()
                assertEquals("Cloud translation response exceeds 2 MiB", failure?.message)
            }
        }
    }
}
