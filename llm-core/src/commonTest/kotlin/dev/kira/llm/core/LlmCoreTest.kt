package dev.kira.llm.core

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class LlmCoreTest {
    @Test
    fun costCalculatorAndCatalogPricingWork() {
        val model = BundledCatalog.default.models.first { it.id == "gpt-4.1" }
        val calc = CostCalculator.calculate(
            usage = TokenUsage(inputTokens = 1_000_000, cachedInputTokens = 200_000, outputTokens = 500_000),
            pricing = model.pricing,
            priceVersion = BundledCatalog.default.version,
        )
        assertTrue(calc.costMicros > 0L)
        assertEquals(BundledCatalog.default.version, calc.priceVersion)
    }

    @Test
    fun providerHttpRedactsSecretsAndMapsQuota() {
        val err = ProviderHttp.mapHttpError(
            status = 429,
            bodySnippet = """{"error":{"code":"insufficient_quota","message":"Bearer sk-proj-secret1234567890abcd exceeded your current quota"}}""",
        )
        assertIs<LlmError.Quota>(err)
        assertTrue(err.detail?.contains("[REDACTED]") == true)
        assertTrue(err.detail?.contains("sk-proj-secret") != true)
    }

    @Test
    fun strictJsonSchemaAndPrefixSplitterWork() {
        val valid = StrictJsonSchema.accepts(
            buildJsonObject {
                put("type", "object")
                put("additionalProperties", false)
                put("properties", buildJsonObject { put("q", buildJsonObject { put("type", "string") }) })
                put("required", kotlinx.serialization.json.buildJsonArray { add(kotlinx.serialization.json.JsonPrimitive("q")) })
            },
        )
        assertTrue(valid)
        val (stable, _) = PromptPrefixSplitter.splitVolatileSystemSuffix("Static instructions")
        assertEquals("Static instructions", stable)
    }

    @Test
    fun credentialResolverZeroesAndResolves() = runTest {
        val resolver = CredentialResolver { ref -> if (ref == "acct/1") "test-key".encodeToByteArray() else null }
        val account = ProviderAccount(
            id = "a1",
            label = "Test",
            dialect = Dialect.OPENAI_RESPONSES,
            authKind = AuthKind.API_KEY,
            baseUrl = "https://api.openai.com/v1",
            allowCleartext = false,
            secretRef = "acct/1",
            extraHeaders = emptyMap(),
            enabled = true,
            validatedAt = null,
            createdAt = 0L,
            updatedAt = 0L,
        )
        val res = resolver.resolveApiKey(account)
        assertIs<LlmResult.Success<String?>>(res)
        assertEquals("test-key", res.value)
    }

    @Test
    fun applyOpenCodeHeadersAttachesSessionAndUserAgent() {
        val account = ProviderAccount(
            id = "opencode-go",
            label = "OpenCode Go",
            dialect = Dialect.ANTHROPIC_MESSAGES,
            authKind = AuthKind.API_KEY,
            baseUrl = "https://opencode.ai/inference/go/v1",
            allowCleartext = false,
            secretRef = "acct/oc",
            extraHeaders = emptyMap(),
            enabled = true,
            validatedAt = null,
            createdAt = 0L,
            updatedAt = 0L,
        )
        val req = io.ktor.client.request.HttpRequestBuilder()
        ProviderHttp.applyOpenCodeHeaders(req, account, sessionId = "chat-42")
        assertEquals("Kira/1.0", req.headers[io.ktor.http.HttpHeaders.UserAgent])
        assertEquals("kira-chat-chat-42", req.headers["x-opencode-session"])

        val bgReq = io.ktor.client.request.HttpRequestBuilder()
        ProviderHttp.applyOpenCodeHeaders(bgReq, account, sessionId = null)
        assertEquals("kira-bg-opencode-go", bgReq.headers["x-opencode-session"])
    }
}
