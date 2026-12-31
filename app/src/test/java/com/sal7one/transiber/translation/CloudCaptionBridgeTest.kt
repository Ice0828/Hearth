package com.sal7one.transiber.translation

import com.sal7one.common_jni.speech.TranslationDirection
import com.sal7one.common_jni.translation.CaptionTranslationBridge
import com.sal7one.transiber.byok.ByokPolicy
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import okhttp3.*
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test

/** Real caption queue + cloud adapter, with an in-process HTTP response and no provider charges. */
class CloudCaptionBridgeTest {
    @Test fun russianCaptionUsesCloudTranslatorAndAttachesToItsOriginalId() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val client=OkHttpClient.Builder().addInterceptor { chain ->
            assertEquals("DeepL-Auth-Key test-key",chain.request().header("Authorization"))
            val buffer=okio.Buffer();chain.request().body!!.writeTo(buffer)
            val body=org.json.JSONObject(buffer.readUtf8())
            assertEquals("RU",body.getString("source_lang"));assertEquals("AR",body.getString("target_lang"))
            assertEquals("Где станция?",body.getJSONArray("text").getString(0))
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body("""{"translations":[{"text":"أين المحطة؟"}]}""".toResponseBody()).build()
        }.build()
        val output=CompletableDeferred<Pair<Long,String>>()
        val bridge=CaptionTranslationBridge(this,"ar",open={CloudTextTranslator(
            CloudTranslationConnection(TextTranslationProvider.DEEPL,TextTranslationProvider.DEEPL.defaultEndpoint,"test-key"),
            CloudTranslationLanguages(mapOf("ru" to "RU"),mapOf("ar" to "AR")),TranslationHttpTransport(true,client))},
            result={id,text,_->output.complete(id to text)},notice={if(it!=null)output.completeExceptionally(AssertionError(it))})
        try { assertTrue(bridge.offer(91,"Где станция?","ru"));assertEquals(91L to "أين المحطة؟",withTimeout(5000){output.await()}) }
        finally {bridge.close();bridge.awaitClosed()}
    }

    @Test fun unknownSourceUsesGoogleFreeAutoDetection() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            assertEquals("auto", chain.request().url.queryParameter("sl"))
            assertEquals("en", chain.request().url.queryParameter("tl"))
            val buffer = okio.Buffer(); chain.request().body!!.writeTo(buffer)
            assertEquals("q=Bonjour", buffer.readUtf8())
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body("""[[["Hello","Bonjour",null,null,10]],null,"fr",null,null,null,1,[],[["fr"],null,[1],["fr"]]]""".toResponseBody()).build()
        }.build()
        val output = CompletableDeferred<Pair<Long, String>>()
        val bridge = CaptionTranslationBridge(this, "en", open = {
            CloudTextTranslator(
                CloudTranslationConnection(TextTranslationProvider.GOOGLE_FREE, TextTranslationProvider.GOOGLE_FREE.defaultEndpoint, ""),
                CloudTranslationLanguages(mapOf("fr" to "fr"), mapOf("en" to "en")),
                TranslationHttpTransport(true, client),
            )
        }, result = { id, text, _ -> output.complete(id to text) },
            notice = { if (it != null) output.completeExceptionally(AssertionError(it)) })
        try {
            assertTrue(bridge.offer(92, "Bonjour", null))
            assertEquals(92L to "Hello", withTimeout(5000) { output.await() })
        } finally { bridge.close(); bridge.awaitClosed() }
    }

    @Test fun libreDetectsAnUnknownCaptionSourceAndPreservesReportedSources() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val seen = Channel<String>(2)
        val client = OkHttpClient.Builder().addInterceptor { chain ->
            val buffer = okio.Buffer()
            chain.request().body!!.writeTo(buffer)
            val body = org.json.JSONObject(buffer.readUtf8())
            assertEquals("Где станция?", body.getString("q"))
            assertEquals("en", body.getString("target"))
            check(seen.trySend(body.getString("source")).isSuccess)
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(200).message("OK")
                .body("""{"translatedText":"Where is the station?"}""".toResponseBody()).build()
        }.build()
        val output = Channel<Pair<Long, String>>(2)
        val bridge = CaptionTranslationBridge(this, "en", open = {
            CloudTextTranslator(
                CloudTranslationConnection(TextTranslationProvider.LIBRETRANSLATE, "https://translate.example", ""),
                CloudTranslationLanguages(mapOf("ru" to "ru"), mapOf("en" to "en"), mapOf("ru" to setOf("en"))),
                TranslationHttpTransport(true, client),
            )
        }, result = { id, text, _ -> check(output.trySend(id to text).isSuccess) },
            notice = { if (it != null) output.close(AssertionError(it)) })
        try {
            withTimeout(5_000) {
                // A single advertised Cyrillic source must not replace provider detection.
                assertTrue(bridge.offer(93, "Где станция?", null))
                assertEquals(93L to "Where is the station?", output.receive())
                assertEquals("auto", seen.receive())
                assertTrue(bridge.offer(94, "Где станция?", "ru"))
                assertEquals(94L to "Where is the station?", output.receive())
                assertEquals("ru", seen.receive())
            }
        } finally { bridge.close(); bridge.awaitClosed() }
    }

    /**
     * Google's keyless endpoint spends a per-IP quota per `client` value. `gtx` is the
     * documented one; `at` is a legacy client that keeps a separate quota, so a blocked
     * `gtx` is worth exactly one retry. No provider outside Google is ever substituted.
     */
    @Test fun blockedGoogleClientRetriesTheLegacyOneAndSucceeds() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val seen = mutableListOf<String?>()
        val translator = googleFreeTranslator(googleFreeClient { request ->
            seen += request.url.queryParameter("client")
            if (request.url.queryParameter("client") == "gtx") 302 else 200
        })
        try {
            assertEquals("Hello", translator.translate("Bonjour", TranslationDirection("fr", "en")))
            assertEquals(listOf("gtx", "at"), seen)
        } finally { translator.close() }
    }

    @Test fun everyGoogleClientBlockedReportsOneShortSentenceWithoutHtml() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val seen = mutableListOf<String?>()
        val translator = googleFreeTranslator(googleFreeClient { request ->
            seen += request.url.queryParameter("client")
            302
        })
        try {
            val message = runCatching { translator.translate("Bonjour", TranslationDirection("fr", "en")) }
                .exceptionOrNull()?.message.orEmpty()
            assertTrue("the rate limit is named: $message", message.contains("rate limited"))
            assertTrue("the status survives: $message", message.contains("302"))
            assertFalse("the HTML body must not leak: $message", message.contains("<"))
            assertTrue("one short sentence: ${message.length}", message.length <= TranslationHttpErrors.MAX_MESSAGE_LENGTH)
            assertEquals(listOf("gtx", "at"), seen)
        } finally { translator.close() }
    }

    /** The bridge is the layer every caption passes through, so dedupe lives there. */
    @Test fun consecutiveIdenticalFailuresPublishOneNotice() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val notices = mutableListOf<String?>()
        val translator = googleFreeTranslator(googleFreeClient { 302 })
        val bridge = CaptionTranslationBridge(this, "en", open = { translator },
            result = { _, _, _ -> fail("no translation expected") },
            notice = { message -> synchronized(notices) { notices += message } })
        try {
            assertTrue(bridge.offer(1, "Bonjour", "fr"))
            assertTrue(bridge.offer(2, "Salut", "fr"))
            withTimeout(5_000) { while (bridge.hasPendingWork) delay(10) }
            val published = synchronized(notices) { notices.filterNotNull() }
            assertEquals("a repeated identical failure must notify once: $published", 1, published.size)
            assertTrue(published.single().contains("rate limited"))
        } finally { bridge.close(); bridge.awaitClosed() }
    }

    @Test fun aMalformedGoogleRequestIsNotRetriedOnAnotherClient() = runBlocking {
        assumeTrue(ByokPolicy.FEATURE_BYOK)
        val seen = mutableListOf<String?>()
        val translator = googleFreeTranslator(googleFreeClient { request ->
            seen += request.url.queryParameter("client")
            400
        })
        try {
            // A 400 is a bad request, not a spent quota. The second client would fail the
            // same way, so retrying only doubles the wait and hides the real error.
            assertTrue(runCatching { translator.translate("Bonjour", TranslationDirection("fr", "en")) }
                .exceptionOrNull()?.message.orEmpty().contains("HTTP 400"))
            assertEquals(listOf("gtx"), seen)
        } finally { translator.close() }
    }

    private fun googleFreeTranslator(
        client: OkHttpClient,
        cooldown: TranslationRateLimitCooldown = TranslationRateLimitCooldown(),
    ) = CloudTextTranslator(
        CloudTranslationConnection(TextTranslationProvider.GOOGLE_FREE, TextTranslationProvider.GOOGLE_FREE.defaultEndpoint, ""),
        CloudTranslationLanguages(mapOf("fr" to "fr"), mapOf("en" to "en")),
        TranslationHttpTransport(true, client),
        cooldown)

    private fun googleFreeClient(status: (okhttp3.Request) -> Int): OkHttpClient =
        OkHttpClient.Builder().addInterceptor { chain ->
            val code = status(chain.request())
            val body = if (code == 200)
                """[[["Hello","Bonjour",null,null,10]],null,"fr",null,null,null,1,[],[["fr"],null,[1],["fr"]]]"""
            else "<html><head><title>$code</title></head></html>"
            Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1).code(code).message("x")
                .body(body.toResponseBody()).build()
        }.build()
}
