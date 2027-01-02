package dev.kira.llm.openai

import dev.kira.llm.core.*
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertTrue

class OpenAiResponsesAdapterTest {
    @Test
    fun listsModelsViaMockEngine() = runTest {
        val client = HttpClient(
            MockEngine {
                respond(
                    content = """{"data":[{"id":"gpt-4.1","owned_by":"openai"}]}""",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "application/json"),
                )
            },
        )
        val adapter = OpenAiResponsesAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "OpenAI", Dialect.OPENAI_RESPONSES, AuthKind.API_KEY, "https://api.openai.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val res = adapter.listModels(acc)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res)
        assertEquals("gpt-4.1", res.value.single().id)
    }

    @Test
    fun multiStepToolLoopPreservesHistoricalUserPrefixAndAppendsTrailingVolatileUserItem() {
        val adapter = OpenAiResponsesAdapter(
            StaticLlmHttpProvider(HttpClient(MockEngine { error("unused") })),
            CredentialResolver { "k".encodeToByteArray() },
        )
        val acc = ProviderAccount("a1", "OpenAI", Dialect.OPENAI_RESPONSES, AuthKind.API_KEY, "https://api.openai.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "gpt-5.4", "GPT-5.4", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val req = InferenceRequest(
            account = acc,
            route = route,
            systemPrompt = "Static instructions\n\n## Current Time\n2027-01-02 10:05",
            messages = listOf(
                InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("Check weather"))),
                InferenceMessage(LlmMessageRole.ASSISTANT, listOf(InferencePart.ToolCall("tc_1", "weather", """{"city":"NYC"}"""))),
                InferenceMessage(LlmMessageRole.TOOL, listOf(InferencePart.ToolResult("tc_1", "weather", "72F sunny"))),
            ),
        )
        val body = adapter.buildResponsesRequestBody(req)
        assertEquals("Static instructions", body["instructions"]!!.jsonPrimitive.content)

        val input = body["input"]!!.jsonArray
        assertEquals(4, input.size)
        // Historical user message MUST remain untouched.
        val firstUserParts = input[0].jsonObject["content"]!!.jsonArray
        assertEquals(1, firstUserParts.size)
        assertEquals("Check weather", firstUserParts[0].jsonObject["text"]!!.jsonPrimitive.content)

        assertEquals("function_call", input[1].jsonObject["type"]!!.jsonPrimitive.content)
        assertEquals("function_call_output", input[2].jsonObject["type"]!!.jsonPrimitive.content)

        // Trailing user item carries the volatile context strictly at the tail.
        val trailing = input[3].jsonObject
        assertEquals("user", trailing["role"]!!.jsonPrimitive.content)
        val trailingText = trailing["content"]!!.jsonArray[0].jsonObject["text"]!!.jsonPrimitive.content
        assertTrue(trailingText.contains("## Current Time"))
    }

    @Test
    fun treatsGpt6AsReasoningModel() {
        val adapter = OpenAiResponsesAdapter(
            StaticLlmHttpProvider(HttpClient(MockEngine { error("unused") })),
            CredentialResolver { "k".encodeToByteArray() },
        )
        val acc = ProviderAccount("a1", "OpenAI", Dialect.OPENAI_RESPONSES, AuthKind.API_KEY, "https://api.openai.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "openai/gpt-6-mini", "GPT-6 Mini", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val body = adapter.buildResponsesRequestBody(
            InferenceRequest(
                account = acc,
                route = route,
                temperature = 0.7,
                messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("hi")))),
            ),
        )
        assertFalse("temperature" in body, "reasoning models must omit temperature unless effort=none")
        assertTrue("reasoning" in body, "gpt-6 models must include reasoning configuration")
    }
}
