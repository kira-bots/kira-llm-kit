package dev.kira.llm.core

import io.ktor.client.HttpClient
import io.ktor.http.Url

/** Typed error surface for standalone LLM provider operations. */
sealed interface LlmError {
    val retryable: Boolean
    val messageKey: String
    val detail: String?

    data class Network(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = true
        override val messageKey: String = "error.network"
    }

    data class Auth(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.auth"
    }

    data class RateLimit(val retryAfterMillis: Long? = null, override val detail: String? = null) : LlmError {
        override val retryable: Boolean = true
        override val messageKey: String = "error.rate_limit"
    }

    data class Quota(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.quota"
    }

    data class InvalidRequest(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.invalid_request"
    }

    data class ProviderUnavailable(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = true
        override val messageKey: String = "error.provider_unavailable"
    }

    data class Policy(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.policy"
    }

    data object Cancelled : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.cancelled"
        override val detail: String? = null
    }

    data class Unknown(override val detail: String? = null) : LlmError {
        override val retryable: Boolean = false
        override val messageKey: String = "error.unknown"
    }
}

sealed interface LlmResult<out T> {
    data class Success<out T>(val value: T) : LlmResult<T>

    data class Failure(val error: LlmError) : LlmResult<Nothing>
}

inline fun <T, R> LlmResult<T>.map(transform: (T) -> R): LlmResult<R> = when (this) {
    is LlmResult.Success -> LlmResult.Success(transform(value))
    is LlmResult.Failure -> this
}

/** Provider-agnostic HTTP client factory SPI (hosts can plug in egress brokers or plain Ktor HttpClients). */
interface LlmHttpProvider {
    fun clientFor(baseUrl: String): LlmResult<HttpClient>

    fun mapThrowable(t: Throwable): LlmError = LlmError.Network(t.message ?: t::class.simpleName)
}

/** Default [LlmHttpProvider] backed by a single Ktor [HttpClient]. */
class StaticLlmHttpProvider(private val client: HttpClient) : LlmHttpProvider {
    override fun clientFor(baseUrl: String): LlmResult<HttpClient> =
        if (runCatching { Url(baseUrl).host.isNotEmpty() }.getOrDefault(false)) {
            LlmResult.Success(client)
        } else {
            LlmResult.Failure(LlmError.InvalidRequest("invalid provider base URL: $baseUrl"))
        }
}

/** Secret store SPI for reading API keys on demand without holding them in memory or databases. */
fun interface LlmSecretVault {
    suspend fun get(secretRef: String): ByteArray?
}

/** Optional diagnostic logger SPI for provider adapters. */
interface LlmLogger {
    fun info(tag: String, message: String) = Unit
    fun warn(tag: String, message: String) = Unit
    fun error(tag: String, message: String, throwable: Throwable? = null) = Unit
    fun debug(tag: String, message: String) = Unit

    object NoOp : LlmLogger
}

/** Message role in a provider-neutral conversation turn. */
enum class LlmMessageRole(val wire: String) {
    SYSTEM("system"),
    USER("user"),
    ASSISTANT("assistant"),
    TOOL("tool"),
}
