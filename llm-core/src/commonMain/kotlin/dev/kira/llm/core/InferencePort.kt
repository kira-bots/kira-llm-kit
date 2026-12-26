package dev.kira.llm.core

import kotlinx.coroutines.flow.Flow
import kotlin.coroutines.cancellation.CancellationException

/** Provider-neutral inference SPI implemented by each dialect adapter (`openai`, `anthropic`, `gemini`, `openaicompat`). */
interface InferencePort {
    val dialect: Dialect

    val decisionProfile: DecisionProfile get() = DecisionProfiles.defaultFor(dialect)

    suspend fun listModels(account: ProviderAccount): LlmResult<List<RemoteModel>>

    fun stream(request: InferenceRequest): Flow<InferenceEvent>

    suspend fun embed(request: EmbedRequest): LlmResult<EmbedResult>

    suspend fun decide(request: DecisionRequest): LlmResult<DecisionResult> =
        LlmResult.Failure(LlmError.InvalidRequest("decisions api is not supported for ${dialect.wire}"))
}

interface DialectPortResolver {
    fun port(dialect: Dialect): InferencePort?

    fun requirePort(dialect: Dialect): LlmResult<InferencePort>

    val registeredDialects: Set<Dialect>
}

class DialectRegistry(ports: Collection<InferencePort>) : DialectPortResolver {
    private val byDialect: Map<Dialect, InferencePort> = ports.associateBy { it.dialect }

    init {
        require(byDialect.size == ports.size) { "duplicate InferencePort for a dialect" }
    }

    override fun port(dialect: Dialect): InferencePort? = byDialect[dialect]

    override fun requirePort(dialect: Dialect): LlmResult<InferencePort> =
        byDialect[dialect]?.let { LlmResult.Success(it) }
            ?: LlmResult.Failure(LlmError.InvalidRequest("no adapter registered for ${dialect.wire}"))

    override val registeredDialects: Set<Dialect> get() = byDialect.keys
}

/** Reads an account's credential from [LlmSecretVault] on demand and zeroes the raw byte buffer immediately. */
class CredentialResolver(private val secrets: LlmSecretVault) {
    suspend fun resolveApiKey(account: ProviderAccount): LlmResult<String?> {
        val ref = account.secretRef
        if (ref == null) {
            return if (account.authKind == AuthKind.LOCAL_NONE) {
                LlmResult.Success(null)
            } else {
                LlmResult.Failure(LlmError.Auth("missing secret reference for account ${account.id}"))
            }
        }
        return try {
            val raw = secrets.get(ref)
                ?: return LlmResult.Failure(LlmError.Auth("credential missing in keystore for ${account.id}"))
            try {
                val decoded = raw.decodeToString().trim()
                if (decoded.isEmpty()) {
                    LlmResult.Failure(LlmError.Auth("credential is empty for ${account.id}"))
                } else {
                    LlmResult.Success(decoded)
                }
            } finally {
                raw.fill(0)
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            LlmResult.Failure(LlmError.Auth("keystore error (${e.message ?: e::class.simpleName}) for ${account.id}"))
        }
    }
}
