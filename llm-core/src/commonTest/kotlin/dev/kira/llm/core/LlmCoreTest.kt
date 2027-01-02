package dev.kira.llm.core

import io.ktor.utils.io.ByteReadChannel
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertNull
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

    @Test
    fun promptPrefixSplitterCanonicalizesTrimAcrossTurns() {
        val (turn1Stable, turn1Volatile) = PromptPrefixSplitter.splitVolatileSystemSuffix("Static instructions\n\n")
        val (turn2Stable, turn2Volatile) = PromptPrefixSplitter.splitVolatileSystemSuffix(
            "Static instructions\n\n## Current Time\n2027-01-02 10:00",
        )
        assertEquals("Static instructions", turn1Stable)
        assertNull(turn1Volatile)
        assertEquals(turn1Stable, turn2Stable, "Turn 1 and Turn 2 stable prefixes must match byte-for-byte")
        assertEquals("## Current Time\n2027-01-02 10:00", turn2Volatile)

        val (crlfStable, crlfVolatile) = PromptPrefixSplitter.splitVolatileSystemSuffix(
            "Static instructions\r\n\r\n## Current Time\r\n2027-01-02 10:00",
        )
        assertEquals("Static instructions", crlfStable)
        assertEquals("## Current Time\r\n2027-01-02 10:00", crlfVolatile)

        val (onlyVolatileStable, onlyVolatile) = PromptPrefixSplitter.splitVolatileSystemSuffix("## Current Time\n10:00")
        assertNull(onlyVolatileStable)
        assertEquals("## Current Time\n10:00", onlyVolatile)
    }

    @Test
    fun costCalculatorChargesImageFeeOnLongInputPrompt() {
        val pricing = ModelPricing(
            inputMicrosPerMillion = 300_000L, // $0.30 / 1M input
            outputMicrosPerMillion = 2_500_000L, // $2.50 / 1M output
            imageOutputMicrosPerImage = 39_000L, // $0.039 / image
        )
        // 100k input tokens => 30,000 micros input cost (> 39,000 / 2 = 19,500), but only 100 output tokens (250 micros).
        val longPromptCalc = CostCalculator.calculate(
            usage = TokenUsage(inputTokens = 100_000L, outputTokens = 100L, generatedImageCount = 1),
            pricing = pricing,
            priceVersion = "v-test",
        )
        // Expected: 30,000 (input) + 250 (output) + 39,000 (image) = 69,250 micros
        assertEquals(69_250L, longPromptCalc.costMicros)

        // When output token cost already covers >= half the image fee (e.g. provider billed image tokens in outputTokens),
        // avoid double-charging the per-image fee.
        val outputCoveredCalc = CostCalculator.calculate(
            usage = TokenUsage(inputTokens = 1_000L, outputTokens = 10_000L, generatedImageCount = 1),
            pricing = pricing,
            priceVersion = "v-test",
        )
        // Expected: 300 (input) + 25,000 (output) + 0 (image already covered by outputTokenCost >= 19,500) = 25,300 micros
        assertEquals(25_300L, outputCoveredCalc.costMicros)
    }

    @Test
    fun sseParserStripsUtf8BomAndCapsFrameSize() = runTest {
        val bomSse = "\uFEFFdata: {\"ok\":true}\n\nevent: done\ndata: [DONE]\n\n"
        val events = ByteReadChannel(bomSse.encodeToByteArray()).parseSseEvents().toList()
        assertEquals(2, events.size)
        assertEquals("""{"ok":true}""", events[0].data)
        assertEquals("done", events[1].event)
        assertEquals("[DONE]", events[1].data)

        val oversized = "data: " + "a".repeat(20) + "\ndata: " + "b".repeat(20) + "\n\n"
        assertFailsWith<IllegalStateException> {
            ByteReadChannel(oversized.encodeToByteArray()).parseSseEvents(maxEventChars = 32).toList()
        }
    }

    @Test
    fun streamIdlePassesEventsAndFailsOnStall() = runTest {
        assertFailsWith<IllegalArgumentException> {
            flow<InferenceEvent> { }.failWhenIdle(idleMillis = 0L)
        }
        val stalled = flow {
            emit(InferenceEvent.TextDelta("hi"))
            awaitCancellation()
        }
        val events = stalled.failWhenIdle(idleMillis = 1_000L).toList()
        assertEquals(
            listOf(
                InferenceEvent.TextDelta("hi"),
                InferenceEvent.Failed(LlmError.Network(STREAM_IDLE_DETAIL)),
            ),
            events,
        )
    }

    @Test
    fun providerHttpParsesGeminiArrayErrorBodies() {
        val geminiArray400 = """[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}]"""
        val authErr = ProviderHttp.mapHttpError(status = 400, bodySnippet = geminiArray400)
        assertIs<LlmError.Auth>(authErr)
        assertTrue(authErr.detail?.contains("INVALID_ARGUMENT") == true)
        assertTrue(authErr.detail?.contains("API key not valid") == true)

        val geminiArray429 = """[{"error":{"code":429,"message":"Resource has been exhausted","status":"RESOURCE_EXHAUSTED"}}]"""
        val rateErr = ProviderHttp.mapHttpError(status = 429, bodySnippet = geminiArray429)
        assertIs<LlmError.RateLimit>(rateErr)
        assertTrue(rateErr.detail?.contains("RESOURCE_EXHAUSTED") == true)
        assertTrue(rateErr.detail?.contains("Resource has been exhausted") == true)
    }
}
