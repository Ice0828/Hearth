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
 *
 * [message] is always short and body-free: provider error pages are HTML and must never be
 * rendered in the caption overlay.
 */
internal class TranslationHttpStatus(val code: Int, message: String) : IllegalStateException(message)

/** Google answers a spent per-IP quota with a redirect to its sorry page, or a bare 429. */
private val RATE_LIMITED_STATUS = setOf(302, 429)

/**
 * Short, body-free text for any non-2xx answer. Provider error pages are HTML (Google's
 * rate-limit redirect is a "sorry" page), so tags and entities are stripped before the text
 * can reach the overlay, whitespace is collapsed, and the result is capped well below a
 * caption. A 302/429 never carries the body at all: it gets one fixed sentence with the code.
 */
internal object TranslationHttpErrors {
    /** Hard cap for one surfaced HTTP failure, including the status prefix. */
    const val MAX_MESSAGE_LENGTH = 200

    private val TAG = Regex("<[^>]*>")
    private val WHITESPACE = Regex("\\s+")
    private val ENTITY = Regex("&(#[xX]?[0-9a-fA-F]+|[a-zA-Z]+);")

    fun forStatus(code: Int, body: String): String {
        if (code in RATE_LIMITED_STATUS) return rateLimited(null, code)
        val detail = shortBody(body)
        return truncate(if (detail.isEmpty()) "HTTP $code" else "HTTP $code: $detail")
    }

    fun rateLimited(providerLabel: String?, code: Int): String {
        val subject = providerLabel?.takeIf { it.isNotBlank() } ?: "The translation endpoint"
        return "$subject is rate limited (HTTP $code). The original text is kept; retrying automatically."
    }

    /** HTML tags and entities removed, whitespace folded, capped at [MAX_MESSAGE_LENGTH]. */
    fun shortBody(body: String): String {
        val decoded = decodeEntities(body.replace(TAG, " "))
        return truncate(WHITESPACE.replace(decoded, " ").trim())
    }

    private fun truncate(value: String): String {
        if (value.length <= MAX_MESSAGE_LENGTH) return value
        var end = MAX_MESSAGE_LENGTH - 1
        if (end > 0 && Character.isHighSurrogate(value[end - 1])) end--
        return value.substring(0, end).trimEnd() + "…"
    }

    private fun decodeEntities(value: String): String = ENTITY.replace(value) { match ->
        val entity = match.groupValues[1]
        val codePoint = when {
            entity.startsWith("#x", ignoreCase = true) -> entity.drop(2).toIntOrNull(16)
            entity.startsWith('#') -> entity.drop(1).toIntOrNull()
            else -> null
        }
        if (codePoint != null) {
            runCatching { String(Character.toChars(codePoint)) }.getOrDefault(match.value)
        } else when (entity.lowercase()) {
            "amp" -> "&"; "lt" -> "<"; "gt" -> ">"; "quot" -> "\""
            "apos" -> "'"; "nbsp" -> " "; else -> match.value
        }
    }
}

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
                        val text = readBody(it)
                        if (!it.isSuccessful) throw TranslationHttpStatus(
                            it.code, TranslationHttpErrors.forStatus(it.code, redact(text, secret)))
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

        /** A missing body is only an error for a 2xx answer; a non-2xx still carries its status. */
        private fun readBody(response: Response): String {
            val body = response.body
                ?: if (response.isSuccessful) error("HTTP ${response.code}: empty response body") else return ""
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
            return bytes.toString(Charsets.UTF_8)
        }
    }
}

internal class CloudTextTranslator(
    private val connection: CloudTranslationConnection,
    private val languages: CloudTranslationLanguages,
    private val transport: TranslationHttpTransport = TranslationHttpTransport(),
    /** Shared process-wide: a spent quota belongs to the provider, not to one connection. */
    private val cooldown: TranslationRateLimitCooldown = SharedTranslationRateLimitCooldown,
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
     *
     * When every attempt answers in the rate-limit family the provider is put into a
     * cooldown and the caller gets one fixed short sentence instead of a joined error dump;
     * further requests fail immediately (no network) until the cooldown expires or any
     * translation succeeds.
     */
    private suspend fun execute(requests: List<okhttp3.Request>, expected: Int): List<String> {
        val provider = connection.provider
        if (cooldown.remainingMs(provider) > 0) throw rateLimited(provider, cooldown.lastCode(provider))
        val failures = mutableListOf<String>()
        var allRateLimited = true
        var lastCode = 429
        for ((index, request) in requests.withIndex()) {
            try {
                val raw = transport.execute(request, connection.key)
                val parsed = CloudTranslationProtocol.parseTranslationTexts(provider, raw, expected)
                cooldown.success(provider)
                return if (provider == TextTranslationProvider.GOOGLE) parsed.map {
                    androidx.core.text.HtmlCompat.fromHtml(it, androidx.core.text.HtmlCompat.FROM_HTML_MODE_LEGACY).toString().trim()
                } else parsed
            } catch (e: Exception) {
                failures += "${request.url.queryParameter("client") ?: provider.id}: ${e.message}"
                if (e is TranslationHttpStatus) lastCode = e.code
                val rateLimited = e is TranslationHttpStatus && e.code in RATE_LIMITED_STATUS
                if (!rateLimited) allRateLimited = false
                if (!rateLimited || index == requests.lastIndex) break
            }
        }
        if (allRateLimited && failures.isNotEmpty()) {
            cooldown.rateLimited(provider, lastCode)
            throw rateLimited(provider, lastCode)
        }
        error(failures.joinToString(" | "))
    }

    private fun rateLimited(provider: TextTranslationProvider, code: Int) =
        TranslationHttpStatus(code, TranslationHttpErrors.rateLimited(provider.label, code))

    override fun cancel() = transport.close()
    override fun close() = transport.close()
}
