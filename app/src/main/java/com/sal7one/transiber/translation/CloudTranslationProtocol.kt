package com.sal7one.transiber.translation

import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import org.json.JSONTokener
import java.net.URLEncoder
import java.util.Locale

/**
 * API roots, not individual translate URLs. DeepL Pro uses https://api.deepl.com/v2.
 *
 * `keyless` marks the built-in no-credential providers. They send no API key, need no
 * stored connection, and their endpoints are fixed rather than user-editable: the free
 * Google and Microsoft endpoints are undocumented and can change without notice, so a
 * stale custom root would silently break them.
 */
enum class TextTranslationProvider(
    val id: String, val label: String, val defaultEndpoint: String, val sourceUrl: String,
    val keyless: Boolean = false,
    /** Accepts a translation request before the spoken language is known. */
    val autoSource: Boolean = false,
) {
    GOOGLE("google", "Google Cloud Translation", "https://translation.googleapis.com/language/translate/v2",
        "https://docs.cloud.google.com/translate/docs/basic/translating-text", autoSource = true),
    AZURE("azure", "Microsoft Azure Translator", "https://api.cognitive.microsofttranslator.com",
        "https://learn.microsoft.com/en-us/azure/ai-services/translator/text-translation/reference/v3/reference", autoSource = true),
    DEEPL("deepl", "DeepL", "https://api-free.deepl.com/v2",
        "https://developers.deepl.com/api-reference/translate/request-translation", autoSource = true),
    LIBRETRANSLATE("libretranslate", "LibreTranslate", "https://libretranslate.com",
        "https://docs.libretranslate.com/guides/api_usage/", autoSource = true),
    GOOGLE_FREE("google-free", "Google Translate (free)", "https://translate.googleapis.com",
        "https://translate.googleapis.com/translate_a/single", keyless = true, autoSource = true),
    AZURE_FREE("azure-free", "Microsoft Translator (free)", "https://api-edge.cognitive.microsofttranslator.com",
        "https://learn.microsoft.com/en-us/azure/ai-services/translator/text-translation/reference/v3/reference", keyless = true, autoSource = true);

    /**
     * The keyless Google endpoint takes one form-encoded `q` and answers with that text's
     * sentence chunks, and the free Microsoft edge shape has only been probed with one
     * string, so batch requests stay with the documented paid providers.
     */
    internal val supportsTextBatch get() = this != LIBRETRANSLATE && this != GOOGLE_FREE && this != AZURE_FREE
    companion object { fun fromId(id: String) = entries.firstOrNull { it.id == id } ?: error("Unknown text translation provider: $id") }
}

data class CloudTranslationConnection(
    val provider: TextTranslationProvider, val endpoint: String, val key: String, val region: String = "",
) {
    override fun toString() = "CloudTranslationConnection(provider=${provider.id}, key=<redacted>)"
}

/** Maps contain only discovered capabilities. Base app codes retain the exact provider wire code. */
data class CloudTranslationLanguages(
    val sourceCodes: Map<String, String>,
    val targetCodes: Map<String, String>,
    /** Empty means the provider advertises every source/target combination. Libre always supplies edges. */
    val targetsBySource: Map<String, Set<String>> = emptyMap(),
) {
    val sourceLanguages: Set<String> get() = sourceCodes.keys
    val targetLanguages: Set<String> get() = targetCodes.keys
    fun supports(source: String, target: String): Boolean = try {
        val from = CloudTranslationProtocol.normalize(source); val to = CloudTranslationProtocol.normalize(target)
        from != to && from in sourceCodes && to in targetCodes &&
            (targetsBySource.isEmpty() || to in targetsBySource[from].orEmpty())
    } catch (_: IllegalArgumentException) { false }
    fun requirePair(source: String, target: String) {
        require(supports(source, target)) { "This connection does not advertise translation from $source to $target. Refresh supported languages or choose another pair." }
    }
    fun apiSource(code: String): String = sourceCodes[CloudTranslationProtocol.normalize(code)] ?: error("Unsupported source language: $code")
    fun apiTarget(code: String): String = targetCodes[CloudTranslationProtocol.normalize(code)] ?: error("Unsupported target language: $code")
}

/**
 * Pure protocol only; callers must disable HTTP redirects and gate network use by flavor.
 * Never log requests/connection bodies or headers: they contain keys or conversation text.
 * Google authentication header is documented with this exact v2 translate URL:
 * https://docs.cloud.google.com/docs/authentication/api-keys-use
 * Azure languages: https://learn.microsoft.com/en-us/rest/api/translator/translator/languages?view=rest-translator-v3.0
 * DeepL text translation stays on v2; language discovery uses the sibling v3 resource endpoint:
 * https://developers.deepl.com/docs/languages/migrating-from-v2-languages
 * Libre directed targets: https://docs.libretranslate.com/api/operations/languages/
 */
object CloudTranslationProtocol {
    private val jsonType = "application/json; charset=utf-8".toMediaType()
    /** The free Google endpoint rejects a JSON body; it only accepts form encoding. */
    private val formType = "application/x-www-form-urlencoded; charset=utf-8".toMediaType()
    /**
     * The free Microsoft translate host. It differs from [TextTranslationProvider.AZURE_FREE]'s
     * configured root, which serves the language catalog; the two are not interchangeable.
     */
    private val EDGE_TRANSLATE_URL: HttpUrl =
        requireNotNull("https://edge.microsoft.com/translate/translatetext".toHttpUrlOrNull())
    /**
     * Google's keyless endpoint rate-limits per IP, and the limit is tracked per `client`
     * parameter rather than per host. `gtx` is the documented free client; `at` is a legacy
     * one that keeps a separate quota, so trying it after `gtx` is blocked roughly doubles
     * the per-IP budget. Seven client values were probed on 10 December 2026 and only these
     * two answered: `mwt`, `tl`, `rpc` and `q` returned 302 and `t` returned 403.
     */
    private const val GOOGLE_FREE_CLIENT = "gtx"
    private const val GOOGLE_FREE_FALLBACK_CLIENT = "at"
    private val codePattern = Regex("[a-zA-Z]{2,3}(?:[-_][a-zA-Z0-9]{2,8})*")
    fun normalize(code: String): String {
        require(codePattern.matches(code)) { "Invalid language code: $code" }
        return when (val base = code.lowercase(Locale.ROOT).replace('_', '-').substringBefore('-')) {
            "iw" -> "he"; "tl" -> "fil"; "no" -> "nb"; "in" -> "id"; "ji" -> "yi"
            else -> base
        }
    }

    fun sameEndpoint(provider: TextTranslationProvider, first: String, second: String): Boolean = runCatching {
        endpoint(CloudTranslationConnection(provider, first, "")) == endpoint(CloudTranslationConnection(provider, second, ""))
    }.getOrDefault(false)

    fun translateRequest(connection: CloudTranslationConnection, text: String, source: String, target: String,
                         languages: CloudTranslationLanguages? = null): Request =
        translateTextRequest(connection, listOf(text), source, target, languages)

    /**
     * LibreTranslate requires `source=auto` and Google's free endpoint uses `sl=auto`.
     * The other providers detect when the source is absent (Edge rejects `from=auto`).
     */
    fun translateAutoRequest(connection: CloudTranslationConnection, text: String, target: String,
                             languages: CloudTranslationLanguages? = null): Request {
        require(connection.provider.autoSource) { "${connection.provider.label} cannot detect the source language" }
        return translateTextRequest(connection, listOf(text), null, target, languages)
    }

    /**
     * Requests to try in order. Only the keyless Google provider has a second one; every
     * other provider answers from a single endpoint. The caller retries on Google's
     * rate-limit family and surfaces every failure if all of them fail.
     */
    fun translateRequests(connection: CloudTranslationConnection, text: String, source: String, target: String,
                          languages: CloudTranslationLanguages? = null): List<Request> =
        translateTextRequests(connection, listOf(text), source, target, languages)

    internal fun translateTextRequests(connection: CloudTranslationConnection, texts: List<String>, source: String?,
                                       target: String, languages: CloudTranslationLanguages? = null): List<Request> {
        val primary = translateTextRequest(connection, texts, source, target, languages)
        if (connection.provider != TextTranslationProvider.GOOGLE_FREE) return listOf(primary)
        return listOf(primary, translateTextRequest(connection, texts, source, target, languages, GOOGLE_FREE_FALLBACK_CLIENT))
    }

    fun translateAutoRequests(connection: CloudTranslationConnection, text: String, target: String,
                              languages: CloudTranslationLanguages? = null): List<Request> {
        require(connection.provider.autoSource) { "${connection.provider.label} cannot detect the source language" }
        return translateTextRequests(connection, listOf(text), null, target, languages)
    }

    internal fun translateTextRequest(connection: CloudTranslationConnection, texts: List<String>, source: String?, target: String,
                                      languages: CloudTranslationLanguages? = null,
                                      googleFreeClient: String = GOOGLE_FREE_CLIENT): Request {
        require(texts.size in 1..8 && texts.all { it.isNotBlank() } && texts.sumOf { it.length.toLong() } <= 5000) {
            "Translation accepts 1–8 texts and up to 5,000 characters"
        }
        require(texts.size == 1 || connection.provider.supportsTextBatch) { "This connection only accepts one text at a time" }
        if (source != null) {
            require(normalize(source) != normalize(target)) { "Choose different source and destination languages" }
            languages?.requirePair(source, target)
        }
        val from = source?.let { languages?.apiSource(it) ?: defaultCode(connection.provider, it, false) }
        val to = languages?.apiTarget(target) ?: defaultCode(connection.provider, target, true)
        val url = endpoint(connection)
        // The public LibreTranslate instance requires a key even though its language catalog is public.
        // A self-hosted instance can choose to allow keyless translation. Built-in keyless providers
        // never need one.
        val request = authorized(connection, needsKey = !connection.provider.keyless &&
            (connection.provider != TextTranslationProvider.LIBRETRANSLATE || url.host == "libretranslate.com"))
        val body: String
        var type = jsonType
        when (connection.provider) {
            TextTranslationProvider.GOOGLE -> {
                request.url(url)
                body = JSONObject().put("q", JSONArray(texts)).put("target", to).put("format", "text")
                    .apply { if (from != null) put("source", from) }.toString()
            }
            TextTranslationProvider.AZURE -> {
                request.url(child(url, "translate").newBuilder().addQueryParameter("api-version", "3.0")
                    .addQueryParameter("to", to).addQueryParameter("textType", "plain")
                    .apply { if (from != null) addQueryParameter("from", from) }.build())
                body = JSONArray(texts.map { JSONObject().put("Text", it) }).toString()
            }
            TextTranslationProvider.DEEPL -> {
                request.url(child(url, "translate"))
                body = JSONObject().put("text", JSONArray(texts)).put("target_lang", to)
                    .apply { if (from != null) put("source_lang", from) }.toString()
            }
            TextTranslationProvider.LIBRETRANSLATE -> {
                request.url(child(url, "translate"))
                body = JSONObject().put("q", texts.single()).put("source", from ?: "auto").put("target", to).put("format", "text")
                    .apply { if (connection.key.isNotBlank()) put("api_key", connection.key.trim()) }.toString()
            }
            TextTranslationProvider.GOOGLE_FREE -> {
                // Undocumented free endpoint. It answers with a chunked array rather than the
                // JSON object the paid v2 API returns, and it rejects a JSON body outright.
                // The text travels in a form body rather than the query string, keeping it out
                // of server and proxy access logs. `client` selects which per-IP quota is spent;
                // see GOOGLE_FREE_CLIENT for why a second value is kept.
                request.url(child(url, "translate_a").newBuilder().addPathSegment("single")
                    .addQueryParameter("client", googleFreeClient).addQueryParameter("sl", from ?: "auto")
                    .addQueryParameter("tl", to).addQueryParameter("dt", "t")
                    .addQueryParameter("strip", "1").addQueryParameter("nonced", "1").build())
                body = "q=" + URLEncoder.encode(texts.single(), "UTF-8").replace("+", "%20")
                type = formType
            }
            TextTranslationProvider.AZURE_FREE -> {
                // Free successor to api-edge.cognitive.microsofttranslator.com/translate, whose
                // token endpoint was removed. The body is a bare JSON string array, not the
                // [{ Text }] shape, and `textType` no longer exists.
                request.url(EDGE_TRANSLATE_URL.newBuilder()
                    .addQueryParameter("to", to).addQueryParameter("isEnterpriseClient", "false")
                    .apply { if (from != null) addQueryParameter("from", from) }.build())
                body = JSONArray(texts).toString()
            }
        }
        return request.post(body.toRequestBody(type)).build()
    }

    fun languageRequests(connection: CloudTranslationConnection): List<Request> {
        val url = child(endpoint(connection), "languages")
        return when (connection.provider) {
            TextTranslationProvider.GOOGLE -> listOf(authorized(connection, true).url(url).get().build())
            TextTranslationProvider.AZURE -> listOf(Request.Builder().url(url.newBuilder().addQueryParameter("api-version", "3.0")
                .addQueryParameter("scope", "translation").build()).get().build()) // Discovery requires no auth.
            TextTranslationProvider.DEEPL -> listOf(authorized(connection, true).url(
                deepLLanguagesUrl(connection).newBuilder().addQueryParameter("resource", "translate_text").build()
            ).get().build())
            TextTranslationProvider.LIBRETRANSLATE -> listOf(Request.Builder().url(url).get().build())
            TextTranslationProvider.GOOGLE_FREE -> listOf(Request.Builder().url(child(endpoint(connection), "translate_a").newBuilder()
                .addPathSegment("l").addQueryParameter("client", "gtx").build()).get().build())
            TextTranslationProvider.AZURE_FREE -> listOf(Request.Builder().url(url.newBuilder().addQueryParameter("api-version", "3.0")
                .addQueryParameter("scope", "translation").build()).get().build()) // Same public catalog as the paid API.
        }
    }

    /** Google returned entities are left untouched; Android consumer may decode them once, for Google only. */
    fun parseTranslation(provider: TextTranslationProvider, body: String): String =
        parseTranslationTexts(provider, body, 1, requireText = true).single()

    internal fun parseTranslationTexts(provider: TextTranslationProvider, body: String, expected: Int, requireText: Boolean = false): List<String> = parse(provider, listOf(body)) {
        require(expected in 1..8)
        fun ordered(array: JSONArray, text: (JSONObject) -> String): List<String> {
            require(array.length() == expected) { "Expected $expected translation results, got ${array.length()}" }
            return List(expected) { text(array.getJSONObject(it)) }
        }
        val translations = when (provider) {
            TextTranslationProvider.GOOGLE -> ordered(JSONObject(body).getJSONObject("data").getJSONArray("translations")) { it.strictString("translatedText") }
            TextTranslationProvider.AZURE -> ordered(JSONArray(body)) { single(it.getJSONArray("translations")).strictString("text") }
            TextTranslationProvider.DEEPL -> ordered(JSONObject(body).getJSONArray("translations")) { it.strictString("text") }
            TextTranslationProvider.LIBRETRANSLATE -> {
                require(expected == 1)
                listOf(JSONObject(body).strictString("translatedText"))
            }
            TextTranslationProvider.GOOGLE_FREE -> {
                // [[["Hello","你好",null,null,10]],null,"zh-CN",...] — sentence chunks, not one string.
                require(expected == 1) { "This connection only accepts one text at a time" }
                val chunks = JSONArray(body).getJSONArray(0)
                require(chunks.length() in 1..1000) { "Empty or oversized Google chunk list" }
                listOf((0 until chunks.length()).mapNotNull { index ->
                    val chunk = chunks.opt(index) as? JSONArray ?: return@mapNotNull null
                    chunk.opt(0) as? String
                }.joinToString(""))
            }
            TextTranslationProvider.AZURE_FREE -> ordered(JSONArray(body)) { single(it.getJSONArray("translations")).strictString("text") }
        }
        require(!requireText || translations.all { it.isNotBlank() }) { "Empty translated text" }
        translations
    }

    fun parseLanguages(provider: TextTranslationProvider, bodies: List<String>): CloudTranslationLanguages = parse(provider, bodies) {
        require(bodies.size == 1) { "Wrong number of language responses" }
        fun list(array: JSONArray, key: String): List<String> {
            require(array.length() in 1..1000) { "Empty or oversized language list" }
            return (0 until array.length()).map { array.getJSONObject(it).strictString(key) }
        }
        when (provider) {
            TextTranslationProvider.GOOGLE -> {
                val rawCodes = list(JSONObject(bodies.single()).getJSONObject("data").getJSONArray("languages"), "language")
                val map = codes(provider, rawCodes, false)
                CloudTranslationLanguages(map, codes(provider, rawCodes, true))
            }
            TextTranslationProvider.AZURE -> {
                val languages = JSONObject(bodies.single()).getJSONObject("translation")
                require(languages.length() in 1..1000)
                val raw = languages.keys().asSequence().toList()
                // A translation scope key is explicitly documented as both a source and a target.
                raw.forEach { languages.getJSONObject(it) }
                CloudTranslationLanguages(codes(provider, raw, false), codes(provider, raw, true))
            }
            TextTranslationProvider.DEEPL -> {
                val array = JSONArray(bodies.single())
                require(array.length() in 1..1000) { "Empty or oversized language list" }
                val sources = mutableListOf<String>()
                val targets = mutableListOf<String>()
                val seen = mutableSetOf<String>()
                for (index in 0 until array.length()) {
                    val language = array.getJSONObject(index)
                    val code = language.strictString("lang").also { normalize(it) }
                    require(seen.add(code.lowercase(Locale.ROOT))) { "Duplicate DeepL language" }
                    val source = language.strictBoolean("usable_as_source")
                    val target = language.strictBoolean("usable_as_target")
                    // No beta/external opt-in is requested. Do not expose unavailable variants
                    // if a proxy returns more than the stable resource's advertised languages.
                    if (language.strictString("status") == "stable") {
                        if (source) sources += code
                        if (target) targets += code
                    }
                }
                require(sources.isNotEmpty() && targets.isNotEmpty()) { "No stable DeepL translation languages" }
                CloudTranslationLanguages(codes(provider, sources, false), codes(provider, targets, true))
            }
            TextTranslationProvider.LIBRETRANSLATE -> {
                val array = JSONArray(bodies.single())
                val rawSources = list(array, "code")
                require(rawSources.distinct().size == rawSources.size) { "Duplicate LibreTranslate source language" }
                val sourceMap = codes(provider, rawSources, false)
                val rawEdges = (0 until array.length()).associate { i ->
                    val row = array.getJSONObject(i)
                    val targets = row.getJSONArray("targets")
                    require(targets.length() <= 1000)
                    row.strictString("code") to (0 until targets.length()).map { j ->
                        (targets.get(j) as? String ?: error("Invalid target language")).also { normalize(it) }
                    }
                }
                val targetMap = codes(provider, rawEdges.values.flatten(), true)
                // Use only edges belonging to the retained wire source. Never turn this into an all-pairs set.
                val edges = sourceMap.mapValues { (_, wire) ->
                    // Base-code UI cannot represent two wire variants independently. Keep only
                    // edges to the chosen exact target variant, instead of inventing cross-variant support.
                    rawEdges.getValue(wire).filter { targetMap[normalize(it)] == it }.map(::normalize).toSet()
                }
                CloudTranslationLanguages(sourceMap, targetMap, edges)
            }
            TextTranslationProvider.GOOGLE_FREE -> {
                // {"sl":{...,"auto":"Detect language"},"tl":{...},"al":{}} — "auto" is a mode,
                // not a language, so it must never become a selectable source.
                val object_ = JSONObject(bodies.single())
                val sources = object_.getJSONObject("sl").keys().asSequence().filter { it != "auto" }.toList()
                val targets = object_.getJSONObject("tl").keys().asSequence().toList()
                require(sources.isNotEmpty() && targets.isNotEmpty()) { "Empty Google language catalog" }
                CloudTranslationLanguages(codes(provider, sources, false), codes(provider, targets, true))
            }
            TextTranslationProvider.AZURE_FREE -> {
                val languages = JSONObject(bodies.single()).getJSONObject("translation")
                require(languages.length() in 1..1000)
                val raw = languages.keys().asSequence().toList()
                raw.forEach { languages.getJSONObject(it) }
                CloudTranslationLanguages(codes(provider, raw, false), codes(provider, raw, true))
            }
        }
    }

    /**
     * Language catalogs for the built-in keyless providers, captured from their live endpoints
     * on 9 December 2026. They let a fresh install translate without a network round trip;
     * a successful "Check languages" in settings replaces them with whatever the provider
     * advertises today. Google lists Traditional Chinese as a target only, so its source and
     * target sets are not identical.
     */
    fun builtInLanguages(provider: TextTranslationProvider): CloudTranslationLanguages? = when (provider) {
        TextTranslationProvider.GOOGLE_FREE -> CloudTranslationLanguages(
            codes(provider, GOOGLE_FREE_SOURCES.toList().sorted(), false),
            codes(provider, GOOGLE_FREE_TARGETS.toList().sorted(), true))
        TextTranslationProvider.AZURE_FREE -> CloudTranslationLanguages(
            codes(provider, AZURE_FREE_LANGUAGES.toList().sorted(), false),
            codes(provider, AZURE_FREE_LANGUAGES.toList().sorted(), true))
        else -> null
    }

    private val GOOGLE_FREE_SOURCES = listOf(
        "aa", "ab", "ace", "ach", "af", "ak", "alz", "am", "ar", "as", "av", "awa", "ay", "az", "ba", "bal", "ban",
        "bbc", "bci", "be", "bem", "ber", "ber-Latn", "bew", "bg", "bho", "bik", "bm", "bm-Nkoo", "bn", "bo", "br",
        "bs", "bts", "btx", "bua", "ca", "ce", "ceb", "cgg", "ch", "chk", "chm", "ckb", "cnh", "co", "crh",
        "crh-Latn", "crs", "cs", "cv", "cy", "da", "de", "din", "doi", "dov", "dv", "dyu", "dz", "ee", "el", "en",
        "eo", "es", "et", "eu", "fa", "fa-AF", "ff", "fi", "fj", "fo", "fon", "fr", "fr-CA", "fur", "fy", "ga",
        "gaa", "gd", "gl", "gn", "gom", "gu", "gv", "ha", "haw", "hi", "hil", "hmn", "hr", "hrx", "ht", "hu", "hy",
        "iba", "id", "ig", "ilo", "is", "it", "iu", "iu-Latn", "iw", "ja", "jam", "jw", "ka", "kac", "kek", "kg",
        "kha", "kk", "kl", "km", "kn", "ko", "kr", "kri", "ktu", "ku", "kv", "ky", "la", "lb", "lg", "li", "lij",
        "lmo", "ln", "lo", "lt", "ltg", "lua", "luo", "lus", "lv", "mad", "mai", "mak", "mam", "mfe", "mg", "mh",
        "mi", "min", "mk", "ml", "mn", "mni-Mtei", "mr", "ms", "ms-Arab", "mt", "mwr", "my", "ndc-ZW", "ne", "new",
        "nhe", "nl", "no", "nr", "nso", "nus", "ny", "oc", "om", "or", "os", "pa", "pa-Arab", "pag", "pam", "pap",
        "pl", "ps", "pt", "pt-PT", "qu", "rn", "ro", "rom", "ru", "rw", "sa", "sah", "sat", "sat-Latn", "scn", "sd",
        "se", "sg", "shn", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sus", "sv", "sw",
        "szl", "ta", "tcy", "te", "tet", "tg", "th", "ti", "tiv", "tk", "tl", "tn", "to", "tpi", "tr", "trp", "ts",
        "tt", "tum", "ty", "tyv", "udm", "ug", "uk", "ur", "uz", "ve", "vec", "vi", "war", "wo", "xh", "yi", "yo",
        "yua", "yue", "zap", "zh-CN", "zu"
    ).toSet()

    private val GOOGLE_FREE_TARGETS = listOf(
        "aa", "ab", "ace", "ach", "af", "ak", "alz", "am", "ar", "as", "av", "awa", "ay", "az", "ba", "bal", "ban",
        "bbc", "bci", "be", "bem", "ber", "ber-Latn", "bew", "bg", "bho", "bik", "bm", "bm-Nkoo", "bn", "bo", "br",
        "bs", "bts", "btx", "bua", "ca", "ce", "ceb", "cgg", "ch", "chk", "chm", "ckb", "cnh", "co", "crh",
        "crh-Latn", "crs", "cs", "cv", "cy", "da", "de", "din", "doi", "dov", "dv", "dyu", "dz", "ee", "el", "en",
        "eo", "es", "et", "eu", "fa", "fa-AF", "ff", "fi", "fj", "fo", "fon", "fr", "fr-CA", "fur", "fy", "ga",
        "gaa", "gd", "gl", "gn", "gom", "gu", "gv", "ha", "haw", "hi", "hil", "hmn", "hr", "hrx", "ht", "hu", "hy",
        "iba", "id", "ig", "ilo", "is", "it", "iu", "iu-Latn", "iw", "ja", "jam", "jw", "ka", "kac", "kek", "kg",
        "kha", "kk", "kl", "km", "kn", "ko", "kr", "kri", "ktu", "ku", "kv", "ky", "la", "lb", "lg", "li", "lij",
        "lmo", "ln", "lo", "lt", "ltg", "lua", "luo", "lus", "lv", "mad", "mai", "mak", "mam", "mfe", "mg", "mh",
        "mi", "min", "mk", "ml", "mn", "mni-Mtei", "mr", "ms", "ms-Arab", "mt", "mwr", "my", "ndc-ZW", "ne", "new",
        "nhe", "nl", "no", "nr", "nso", "nus", "ny", "oc", "om", "or", "os", "pa", "pa-Arab", "pag", "pam", "pap",
        "pl", "ps", "pt", "pt-PT", "qu", "rn", "ro", "rom", "ru", "rw", "sa", "sah", "sat", "sat-Latn", "scn", "sd",
        "se", "sg", "shn", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr", "ss", "st", "su", "sus", "sv", "sw",
        "szl", "ta", "tcy", "te", "tet", "tg", "th", "ti", "tiv", "tk", "tl", "tn", "to", "tpi", "tr", "trp", "ts",
        "tt", "tum", "ty", "tyv", "udm", "ug", "uk", "ur", "uz", "ve", "vec", "vi", "war", "wo", "xh", "yi", "yo",
        "yua", "yue", "zap", "zh-CN", "zh-TW", "zu"
    ).toSet()

    private val AZURE_FREE_LANGUAGES = listOf(
        "af", "am", "ar", "as", "awa", "az", "ba", "be", "bg", "bho", "bn", "bo", "brx", "bs", "ca", "ce", "ceb",
        "cs", "cv", "cy", "da", "de", "doi", "dsb", "dv", "dz", "el", "en", "es", "es-MX", "et", "eu", "fa", "fi",
        "fil", "fj", "fo", "fr", "fr-CA", "ga", "gl", "gom", "gu", "ha", "haw", "he", "hi", "hne", "hr", "hsb",
        "ht", "hu", "hy", "id", "ig", "ikt", "is", "it", "iu", "iu-Latn", "ja", "jv", "ka", "kha", "kk", "km",
        "kmr", "kn", "ko", "ks", "ku", "ky", "la", "lb", "ln", "lo", "lt", "lug", "luo", "lus", "lv", "lzh", "mag",
        "mai", "mg", "mi", "mk", "ml", "mn-Cyrl", "mn-Mong", "mni", "mr", "ms", "mt", "mww", "my", "nb", "ne", "nl",
        "nso", "nya", "oc", "or", "otq", "pa", "pl", "prs", "ps", "pt", "pt-PT", "ro", "ru", "run", "rw", "sa",
        "sat", "sd", "si", "sk", "sl", "sm", "sn", "so", "sq", "sr-Cyrl", "sr-Latn", "st", "su", "sv", "sw", "ta",
        "te", "tet", "tg", "th", "ti", "tk", "tlh-Latn", "tlh-Piqd", "tn", "to", "tr", "tt", "ty", "ug", "uk", "ur",
        "uz", "vi", "xh", "yo", "yua", "yue", "zh-Hans", "zh-Hant", "zu"
    ).toSet()

    private fun codes(provider: TextTranslationProvider, values: List<String>, target: Boolean): Map<String, String> {
        val map = linkedMapOf<String, String>()
        values.sorted().forEach { raw ->
            val normalized = normalize(raw)
            val current = map[normalized]
            if (current == null || preference(provider, normalized, raw, target) > preference(provider, normalized, current, target)) map[normalized] = raw
        }
        return map
    }
    private fun preference(provider: TextTranslationProvider, base: String, raw: String, target: Boolean): Int {
        if (raw.equals(defaultCode(provider, base, target), true)) return 3
        if (raw.equals(base, true)) return 2
        return 1
    }
    /** Used only without a discovered mapping. This maps wire syntax, never claims language support. */
    // Explicit variant choices (when present in discovery): EN-US, PT-PT, ZH-HANS.
    // https://github.com/DeepL/deepl-api-prompts/blob/main/llms.md lists the provider wire conventions.
    private fun defaultCode(provider: TextTranslationProvider, value: String, target: Boolean): String {
        val code = normalize(value)
        return when (provider) {
            TextTranslationProvider.AZURE -> when (code) { "zh" -> "zh-Hans"; "sr" -> "sr-Cyrl"; else -> code }
            TextTranslationProvider.GOOGLE -> when (code) { "zh" -> "zh-CN"; "nb" -> "no"; else -> code }
            TextTranslationProvider.DEEPL -> if (target) when (code) {
                "en" -> "EN-US"; "pt" -> "PT-PT"; "zh" -> "ZH-HANS"; else -> code.uppercase(Locale.ROOT)
            } else code.uppercase(Locale.ROOT)
            TextTranslationProvider.LIBRETRANSLATE -> code
            // The free endpoints accept the same wire codes as their paid siblings.
            TextTranslationProvider.AZURE_FREE -> when (code) { "zh" -> "zh-Hans"; "sr" -> "sr-Cyrl"; else -> code }
            TextTranslationProvider.GOOGLE_FREE -> when (code) { "zh" -> "zh-CN"; "nb" -> "no"; else -> code }
        }
    }
    private fun endpoint(connection: CloudTranslationConnection): HttpUrl {
        // Do not echo a rejected URL; it may contain credentials supplied accidentally.
        val input = connection.endpoint.trim()
        require(input.isNotEmpty() && input.none { it.isWhitespace() || it == '\\' }) { "Enter an HTTPS API root without spaces" }
        val url = input.toHttpUrlOrNull() ?: error("Enter a valid HTTPS API root")
        require(url.isHttps && url.username.isEmpty() && url.password.isEmpty() && url.query == null && url.fragment == null) {
            "API root must use HTTPS without credentials, query parameters, or a fragment"
        }
        return url.newBuilder().encodedPath(url.encodedPath.trimEnd('/').ifBlank { "/" }).build()
    }
    private fun child(root: HttpUrl, path: String) = root.newBuilder().addPathSegment(path).build()
    private fun deepLLanguagesUrl(connection: CloudTranslationConnection): HttpUrl {
        val root = endpoint(connection)
        require(root.pathSegments.last() == "v2") { "DeepL API root must end in /v2; language discovery uses its sibling /v3 endpoint" }
        return child(root.newBuilder().setPathSegment(root.pathSegments.lastIndex, "v3").build(), "languages")
    }
    private fun authorized(connection: CloudTranslationConnection, needsKey: Boolean): Request.Builder {
        val key = connection.key.trim()
        require(key.none { it.code < 32 || it.code == 127 }) { "API key contains a control character" }
        if (needsKey) require(key.isNotBlank()) { "Enter the ${connection.provider.label} API key" }
        val request = Request.Builder().header("Accept", "application/json")
        when (connection.provider) {
            TextTranslationProvider.GOOGLE -> request.header("X-goog-api-key", key)
            TextTranslationProvider.AZURE -> {
                request.header("Ocp-Apim-Subscription-Key", key)
                if (connection.region.isNotBlank()) {
                    require(connection.region.matches(Regex("[a-zA-Z0-9-]{1,64}"))) { "Enter a valid Azure resource region" }
                    request.header("Ocp-Apim-Subscription-Region", connection.region)
                }
            }
            TextTranslationProvider.DEEPL -> request.header("Authorization", "DeepL-Auth-Key $key")
            TextTranslationProvider.LIBRETRANSLATE -> Unit
            // Keyless providers send no credential header at all.
            TextTranslationProvider.GOOGLE_FREE, TextTranslationProvider.AZURE_FREE -> Unit
        }
        return request
    }
    private fun single(array: JSONArray): JSONObject {
        require(array.length() == 1) { "Expected one translation result" }
        return array.getJSONObject(0)
    }
    private fun JSONObject.strictString(key: String): String = get(key) as? String ?: error("Invalid $key")
    private fun JSONObject.strictBoolean(key: String): Boolean = get(key) as? Boolean ?: error("Invalid $key")
    private inline fun <T> parse(provider: TextTranslationProvider, bodies: List<String>, action: () -> T): T {
        try {
            require(bodies.isNotEmpty() && bodies.all { it.isNotBlank() && it.length <= 1024 * 1024 }) { "Empty or oversized response" }
            bodies.forEach { body ->
                val tokens = JSONTokener(body)
                val parsed = tokens.nextValue()
                require(tokens.nextClean() == '\u0000' && (parsed is JSONObject || parsed is JSONArray)) { "Invalid JSON response" }
                if (parsed is JSONObject) {
                    val objectValue = parsed
                    require(!objectValue.has("error") && !objectValue.has("message")) { "Provider error" }
                }
            }
            return action()
        } catch (e: Exception) {
            // Preserve actual provider body even when status was 200 but its JSON was a failure.
            throw IllegalStateException("${provider.label} response: ${bodies.joinToString("\n")}", e)
        }
    }
}
