package dev.kira.llm.gemini

import dev.kira.llm.core.*
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue

class GeminiAdapterTest {
    @Test
    fun listsModelsViaMockEngineAndAvoidsDoubleV1Beta() = runTest {
        val seenUrls = mutableListOf<String>()
        val client = HttpClient(
            MockEngine { req ->
                seenUrls += req.url.toString()
                respond(
                    content = """{"models":[{"name":"models/gemini-2.5-flash","displayName":"Gemini 2.5 Flash","supportedGenerationMethods":["generateContent"]}]}""",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "application/json"),
                )
            },
        )
        val adapter = GeminiAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val accWithV1Beta = ProviderAccount("a1", "Gemini", Dialect.GEMINI, AuthKind.API_KEY, "https://generativelanguage.googleapis.com/v1beta", false, "s1", emptyMap(), true, null, 0L, 0L)
        val res1 = adapter.listModels(accWithV1Beta)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res1)
        assertEquals("gemini-2.5-flash", res1.value.single().id)
        assertEquals("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000", seenUrls[0])
        assertFalse(seenUrls[0].contains("/v1beta/v1beta"))

        val accBare = accWithV1Beta.copy(baseUrl = "https://generativelanguage.googleapis.com")
        val res2 = adapter.listModels(accBare)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res2)
        assertEquals("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000", seenUrls[1])
    }

    @Test
    fun normalizesV1BetaAndV1BaseUrlsAcrossEndpoints() = runTest {
        assertEquals(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
            GeminiAdapter.geminiEndpoint("https://generativelanguage.googleapis.com", "/models/gemini-2.5-flash:streamGenerateContent?alt=sse"),
        )
        assertEquals(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
            GeminiAdapter.geminiEndpoint("https://generativelanguage.googleapis.com/v1beta/", "/models/gemini-2.5-flash:streamGenerateContent?alt=sse"),
        )
        assertEquals(
            "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-flash:generateContent",
            GeminiAdapter.geminiEndpoint("https://generativelanguage.googleapis.com/v1", "/models/gemini-2.5-flash:generateContent"),
        )

        var streamUrl: String? = null
        val client = HttpClient(
            MockEngine { req ->
                streamUrl = req.url.toString()
                respond(
                    content = """data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}""" + "\n\n",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "text/event-stream"),
                )
            },
        )
        val adapter = GeminiAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "Gemini", Dialect.GEMINI, AuthKind.API_KEY, "https://generativelanguage.googleapis.com/v1beta/", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "gemini-2.5-flash", "Gemini", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val events = adapter.stream(
            InferenceRequest(
                account = acc,
                route = route,
                messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("ping")))),
            ),
        ).toList()
        assertTrue(events.any { it is InferenceEvent.Completed })
        assertEquals(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
            streamUrl,
        )
    }

    @Test
    fun multiStepToolLoopPreservesHistoricalUserPrefixAndPlacesVolatileAtTail() {
        val adapter = GeminiAdapter(
            StaticLlmHttpProvider(HttpClient(MockEngine { error("unused") })),
            CredentialResolver { "k".encodeToByteArray() },
        )
        val acc = ProviderAccount("a1", "Gemini", Dialect.GEMINI, AuthKind.API_KEY, "https://generativelanguage.googleapis.com", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "gemini-2.5-flash", "Gemini", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val req = InferenceRequest(
            account = acc,
            route = route,
            systemPrompt = "Static system\n\n## Current Time\n2027-01-02 10:05",
            messages = listOf(
                InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("Check weather"))),
                InferenceMessage(LlmMessageRole.ASSISTANT, listOf(InferencePart.ToolCall("tc_1", "weather", """{"city":"NYC"}"""))),
                InferenceMessage(LlmMessageRole.TOOL, listOf(InferencePart.ToolResult("tc_1", "weather", "72F sunny"))),
            ),
        )
        val body = adapter.buildGenerateRequestBody(req)
        val sysText = body["systemInstruction"]!!.jsonObject["parts"]!!.jsonArray[0].jsonObject["text"]!!.jsonPrimitive.content
        assertEquals("Static system", sysText)

        val contents = body["contents"]!!.jsonArray
        assertEquals(3, contents.size)
        // Historical user message MUST stay untouched.
        val firstUserParts = contents[0].jsonObject["parts"]!!.jsonArray
        assertEquals(1, firstUserParts.size)
        assertEquals("Check weather", firstUserParts[0].jsonObject["text"]!!.jsonPrimitive.content)

        // Volatile context is appended strictly at the tail after functionResponse.
        val tailParts = contents[2].jsonObject["parts"]!!.jsonArray
        assertEquals(2, tailParts.size)
        assertTrue("functionResponse" in tailParts[0].jsonObject)
        assertTrue(tailParts[1].jsonObject["text"]!!.jsonPrimitive.content.contains("## Current Time"))
    }
}
