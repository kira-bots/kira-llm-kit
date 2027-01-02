package dev.kira.llm.core

import io.ktor.client.HttpClient
import io.ktor.client.request.HttpRequestBuilder
import io.ktor.client.request.header
import io.ktor.http.Headers
import io.ktor.http.HttpHeaders
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonPrimitive
import kotlin.math.roundToLong

data class ParsedProviderError(
    val code: String?,
    val type: String?,
    val message: String?,
)

/** Shared HTTP helpers for all four provider dialect adapters. */
object ProviderHttp {
    private val json = Json { ignoreUnknownKeys = true }
    private val secretPatterns = listOf(
        Regex("""(?i)Bearer\s+[A-Za-z0-9._~+/=-]{8,}"""),
        Regex("""sk-(?:proj-|ant-api\d+-|or-v1-)?[A-Za-z0-9_-]{12,}"""),
        Regex("""AIza[0-9A-Za-z_-]{20,}"""),
        Regex("""(?:gsk_|xai-|hf_|ghp_|gho_|xox[baprs]-)[A-Za-z0-9_-]{10,}"""),
    )

    fun clientFor(httpProvider: LlmHttpProvider, account: ProviderAccount): LlmResult<HttpClient> =
        httpProvider.clientFor(account.baseUrl)

    fun endpoint(baseUrl: String, path: String): String {
        val cleanBase = baseUrl.trimEnd('/')
        val cleanPath = if (path.startsWith("/")) path else "/$path"
        return cleanBase + cleanPath
    }

    /**
     * Attaches required OpenCode Go headers (`User-Agent: Kira/1.0` and deterministic `x-opencode-session`)
     * whenever [account] targets `opencode.ai`, across every dialect (OpenAI, Anthropic, Gemini) and every
     * call path (stream, listModels, embed, decide, predict) so chat-less background calls never fail HTTP 400.
     */
    fun applyOpenCodeHeaders(
        builder: HttpRequestBuilder,
        account: ProviderAccount,
        sessionId: String? = null,
    ) {
        if ("opencode.ai" !in account.baseUrl.lowercase()) return
        val hasHeader: (String) -> Boolean = { name ->
            account.extraHeaders.keys.any { it.equals(name, ignoreCase = true) }
        }
        if (!hasHeader(HttpHeaders.UserAgent)) {
            builder.header(HttpHeaders.UserAgent, "Kira/1.0")
        }
        if (!hasHeader("x-opencode-session")) {
            val clean = sessionId?.trim().orEmpty()
            val resolved = when {
                clean.isEmpty() -> "kira-bg-${account.id}"
                clean.startsWith("kira-") -> clean
                else -> "kira-chat-$clean"
            }
            builder.header("x-opencode-session", resolved)
        }
    }

    fun parseErrorEnvelope(bodySnippet: String): ParsedProviderError? {
        val trimmed = bodySnippet.trim()
        if (!trimmed.startsWith("{") && !trimmed.startsWith("[")) return null
        val parsedElement = runCatching { json.parseToJsonElement(trimmed) }.getOrNull() ?: return null
        val root = when (parsedElement) {
            is JsonObject -> parsedElement
            is JsonArray -> parsedElement.firstOrNull() as? JsonObject
            else -> null
        } ?: return null
        val errObj = (root["error"] as? JsonObject) ?: root
        val code = errObj["code"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        val type = (errObj["type"] ?: errObj["status"])?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        val rawMessage = errObj["message"]?.jsonPrimitive?.contentOrNull?.takeIf { it.isNotBlank() }
        if (code == null && type == null && rawMessage == null) return null
        return ParsedProviderError(
            code = code,
            type = type,
            message = rawMessage?.let(::redactSnippet),
        )
    }

    private fun redactSnippet(raw: String): String {
        var cleaned = raw.replace(Regex("""[\r\n\t]+"""), " ").trim()
        for (pattern in secretPatterns) {
            cleaned = cleaned.replace(pattern, "[REDACTED]")
        }
        return if (cleaned.length <= 160) cleaned else cleaned.take(157) + "..."
    }

    private fun formatDetail(status: Int, parsed: ParsedProviderError?): String {
        if (parsed == null) return "HTTP $status"
        val tag = listOfNotNull(parsed.code, parsed.type?.takeIf { it != parsed.code }).joinToString("/")
        val isModelUnavailable = parsed.code.equals("model_not_found", ignoreCase = true) ||
            (status == 404 && parsed.message?.lowercase()?.contains("model") == true)
        return buildString {
            append("HTTP ")
            append(status)
            if (tag.isNotBlank()) {
                append(" (")
                append(tag)
                append(")")
            }
            if (isModelUnavailable) {
                append(": model not available for this account")
                if (!parsed.message.isNullOrBlank()) {
                    append(" — ")
                    append(parsed.message)
                }
            } else if (!parsed.message.isNullOrBlank()) {
                append(": ")
                append(parsed.message)
            }
        }
    }

    fun mapHttpError(status: Int, bodySnippet: String, headers: Headers = Headers.Empty): LlmError {
        val parsed = parseErrorEnvelope(bodySnippet)
        val detail = formatDetail(status, parsed)
        val lower = bodySnippet.lowercase()
        val codeLower = parsed?.code?.lowercase().orEmpty()
        return when (status) {
            401, 403 -> LlmError.Auth(detail)
            402 -> LlmError.Quota(detail)
            429 -> {
                if (codeLower == "insufficient_quota" ||
                    codeLower == "billing_hard_limit_reached" ||
                    codeLower == "billing_not_active" ||
                    "insufficient_quota" in lower ||
                    "billing_hard_limit" in lower ||
                    "exceeded your current quota" in lower ||
                    "credit balance" in lower
                ) {
                    LlmError.Quota(if ("insufficient_quota" in detail.lowercase()) detail else "$detail (insufficient_quota)")
                } else {
                    val retryAfterMs = headers["retry-after-ms"]?.trim()?.toDoubleOrNull()
                        ?.takeIf { it.isFinite() }?.roundToLong()?.coerceIn(0L, 300_000L)
                        ?: headers[HttpHeaders.RetryAfter]?.trim()?.toDoubleOrNull()
                            ?.takeIf { it.isFinite() }?.let { (it * 1_000.0).roundToLong() }?.coerceIn(0L, 300_000L)
                    LlmError.RateLimit(retryAfterMillis = retryAfterMs, detail = detail)
                }
            }
            400 -> when {
                "api_key_invalid" in lower || "api key not valid" in lower -> LlmError.Auth(detail)
                "credit balance" in lower -> LlmError.Quota(detail)
                else -> LlmError.InvalidRequest(detail)
            }
            408 -> LlmError.Network(detail)
            404, 422 -> LlmError.InvalidRequest(detail)
            500, 502, 503, 504, 529 -> LlmError.ProviderUnavailable(detail)
            else -> if (status >= 500) LlmError.ProviderUnavailable(detail) else LlmError.Unknown(detail)
        }
    }
}
