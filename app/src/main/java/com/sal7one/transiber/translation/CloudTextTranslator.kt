package com.sal7one.transiber.translation

import com.sal7one.common_jni.speech.TranslationDirection
import com.sal7one.common_jni.translation.CancellableTextTranslator
import com.sal7one.common_jni.translation.EmptyTranslationOutputException
import com.sal7one.transiber.byok.ByokPolicy
import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.*
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * A non-2xx answer carrying its status code, so the caller can tell Google's rate-limit
 * family apart from a malformed request. A redirect or 429 means the per-IP quota for one
 * `client` value is spent and another may still have some; a 4xx from a bad request would
 * fail identically on every client and must not be retried.
 */
internal class TranslationHttpStatus(val code: Int, message: String) : IllegalStateException(message)

/** Google answers a spent per-IP quota with a redirect to its sorry page, or a bare 429. */
private val RATE_LIMITED_STATUS = setOf(302, 429)

/** One cancellable owner per check/turn. No redirects, no logging, no source-text fallback. */
internal class TranslationHttpTransport(
    private val enabled: Boolean = ByokPolicy.FEATURE_BYOK,
    private val client: OkHttpClient = sharedClient,
) : AutoCloseable {
    private val calls = mutableSetOf<Call>()
    private var closed = false
    suspend fun execute(request: Request, secret: String = ""): String = suspendCancellableCoroutine { continuation ->
        if (!enabled) { continuation.resumeWithException(IllegalStateException("Cloud translation is unavailable in the offline build.")); return@suspendCancellableCoroutine }
        val call = client.newCall(request)
        synchronized(calls) {
            if (closed) { continuation.resumeWithException(IllegalStateException("Cloud translation connection is closed")); return@suspendCancellableCoroutine }
            calls += call
        }
        continuation.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                synchronized(calls) { calls -= call }
                if (continuation.isActive) continuation.resumeWithException(IOException(redact(e.message ?: e.toString(), secret)))
            }
            override fun onResponse(call: Call, response: Response) {
                try {
                    val value = response.use {
                        val body = it.body ?: error("HTTP ${it.code}: empty response body")
                        val bytes = body.byteStream().use { stream ->
                            val out = java.io.ByteArrayOutputStream()
                            val buffer = ByteArray(8192)
                            while (true) {
                                val count = stream.read(buffer)
                                if (count < 0) break
                                check(out.size() + count <= 2 * 1024 * 1024) { "Cloud translation response exceeds 2 MiB" }
                                out.write(buffer, 0, count)
                            }
                            out.toByteArray()
                        }
                        val text = bytes.toString(Charsets.UTF_8)
                        if (!it.isSuccessful) throw TranslationHttpStatus(it.code, "HTTP ${it.code}: ${redact(text, secret)}")
                        redact(text, secret)
                    }
                    if (continuation.isActive) continuation.resume(value)
                } catch (e: Exception) {
                    if (continuation.isActive) continuation.resumeWithException(
                        if (e is TranslationHttpStatus) e
                        else IllegalStateException(redact(e.message ?: e.toString(), secret), e))
                } finally { synchronized(calls) { calls -= call } }
            }
        })
    }
    override fun close() { synchronized(calls) { closed = true; calls.forEach { it.cancel() }; calls.clear() } }
    companion object {
        private val sharedClient = OkHttpClient.Builder().followRedirects(false).followSslRedirects(false)
            .retryOnConnectionFailure(false).connectTimeout(10, TimeUnit.SECONDS).readTimeout(25, TimeUnit.SECONDS)
            .callTimeout(30, TimeUnit.SECONDS).build()
        private fun redact(value: String, secret: String): String = if (secret.isBlank()) value else value.replace(secret, "[redacted key]")
    }
}

internal class CloudTextTranslator(
    private val connection: CloudTranslationConnection,
    private val languages: CloudTranslationLanguages,
    private val transport: TranslationHttpTransport = TranslationHttpTransport(),
) : CancellableTextTranslator {
    init { check(ByokPolicy.FEATURE_BYOK) { "Cloud translation is unavailable in the offline build." } }
    override val id: String get() = connection.provider.label
    override val directions: Set<TranslationDirection> = languages.sourceLanguages.flatMap { from ->
        languages.targetLanguages.filter { to -> languages.supports(from, to) && from != to }.map { TranslationDirection(from, it) }
    }.toSet()
    override val supportsAutoSource: Boolean get() = connection.provider.autoSource
    override suspend fun translate(text: String, direction: TranslationDirection): String =
        translateTexts(listOf(text), direction).single().also {
            if (it.isBlank()) throw EmptyTranslationOutputException("${connection.provider.label} returned empty translation")
        }
    override suspend fun translateAuto(text: String, target: String): String =
        execute(CloudTranslationProtocol.translateAutoRequests(connection, text, target, languages), 1).single().also {
            if (it.isBlank()) throw EmptyTranslationOutputException("${connection.provider.label} returned empty translation")
        }

    suspend fun translateTexts(texts: List<String>, direction: TranslationDirection): List<String> =
        execute(CloudTranslationProtocol.translateTextRequests(connection, texts, direction.source, direction.target, languages), texts.size)

    /**
     * Try each request in order. Google's keyless endpoint spends a per-IP quota per
     * `client` value, so a blocked one is worth a second attempt; anything else fails
     * identically everywhere and is reported as-is. Every failure is surfaced rather than
     * swallowed, and no provider other than the configured one is ever substituted.
     */
    private suspend fun execute(requests: List<okhttp3.Request>, expected: Int): List<String> {
        val failures = mutableListOf<String>()
        for ((index, request) in requests.withIndex()) {
            try {
                val raw = transport.execute(request, connection.key)
                val parsed = CloudTranslationProtocol.parseTranslationTexts(connection.provider, raw, expected)
                return if (connection.provider == TextTranslationProvider.GOOGLE) parsed.map {
                    androidx.core.text.HtmlCompat.fromHtml(it, androidx.core.text.HtmlCompat.FROM_HTML_MODE_LEGACY).toString().trim()
                } else parsed
            } catch (e: Exception) {
                failures += "${request.url.queryParameter("client") ?: connection.provider.id}: ${e.message}"
                if (e !is TranslationHttpStatus || e.code !in RATE_LIMITED_STATUS || index == requests.lastIndex) break
            }
        }
        error(failures.joinToString(" | "))
    }
    override fun cancel() = transport.close()
    override fun close() = transport.close()
}
