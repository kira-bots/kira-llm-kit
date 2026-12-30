package dev.kira.llm.openaicompat

import dev.kira.llm.core.*
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class OpenAiCompatAdapterTest {
    @Test
    fun listsModelsViaMockEngine() = runTest {
        val client = HttpClient(
            MockEngine {
                respond(
                    content = """{"data":[{"id":"deepseek/deepseek-r1","owned_by":"deepseek"}]}""",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "application/json"),
                )
            },
        )
        val adapter = OpenAiCompatAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "OpenRouter", Dialect.OPENAI_CHAT_COMPAT, AuthKind.API_KEY, "https://openrouter.ai/api/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val res = adapter.listModels(acc)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res)
        assertEquals("deepseek/deepseek-r1", res.value.single().id)
    }

    @Test
    fun openCodeRequestsAlwaysIncludeDeterministicSessionHeaderAndUserAgent() = runTest {
        val seenSessions = mutableListOf<String?>()
        val seenUas = mutableListOf<String?>()
        val client = HttpClient(
            MockEngine { req ->
                seenSessions += req.headers[OpenAiCompatAdapter.OPENCODE_SESSION_HEADER]
                seenUas += req.headers[HttpHeaders.UserAgent]
                val sse = """data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}""" + "\n\ndata: [DONE]\n\n"
                respond(
                    content = sse,
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "text/event-stream"),
                )
            },
        )
        val adapter = OpenAiCompatAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("oc1", "OpenCode Go", Dialect.OPENAI_CHAT_COMPAT, AuthKind.API_KEY, "https://opencode.ai/zen/go/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute(
            id = "r1",
            accountId = "oc1",
            modelId = "deepseek-v4.1-flash",
            displayName = "DeepSeek",
            role = ModelRole.MAIN,
            priority = 0,
            enabled = true,
            createdAt = 0L,
            updatedAt = 0L,
        )

        // 1. Chat-bound request uses deterministic chat session ID.
        val chatReq = InferenceRequest(
            account = acc,
            route = route,
            systemPrompt = null,
            messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("hi")))),
            promptCacheKey = "chat_99",
        )
        val events1 = adapter.stream(chatReq).toList()
        assertTrue(events1.any { it is InferenceEvent.Completed })
        assertEquals("kira-chat-chat_99", seenSessions[0])
        assertEquals(OpenAiCompatAdapter.OPENCODE_USER_AGENT, seenUas[0])

        // 2. Chat-less background call still attaches a stable non-blank fallback session ID.
        val bgReq = chatReq.copy(promptCacheKey = null)
        adapter.stream(bgReq).toList()
        adapter.stream(bgReq).toList()
        val bgSession1 = assertNotNull(seenSessions[1])
        assertTrue(bgSession1.startsWith("kira-bg-oc1-"))
        assertEquals(bgSession1, seenSessions[2], "fallback session must remain stable across background calls")
    }

    @Test
    fun streamMissingUsageStillLogsDoneAndEmitsFallbackUsage() = runTest {
        val logged = mutableListOf<String>()
        val logger = object : LlmLogger {
            override fun debug(tag: String, message: String) { logged += "D:$tag:$message" }
            override fun info(tag: String, message: String) { logged += "I:$tag:$message" }
            override fun warn(tag: String, message: String) { logged += "W:$tag:$message" }
            override fun error(tag: String, message: String, throwable: Throwable?) { logged += "E:$tag:$message" }
        }
        val client = HttpClient(
            MockEngine {
                val sse = """data: {"choices":[{"delta":{"content":"hello world"},"finish_reason":"stop"}]}""" + "\n\ndata: [DONE]\n\n"
                respond(
                    content = sse,
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "text/event-stream"),
                )
            },
        )
        val adapter = OpenAiCompatAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() }, logger = logger)
        val acc = ProviderAccount("oc1", "OpenCode Go", Dialect.OPENAI_CHAT_COMPAT, AuthKind.API_KEY, "https://opencode.ai/zen/go/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute(
            id = "r1",
            accountId = "oc1",
            modelId = "deepseek-v4.1-flash",
            displayName = "DeepSeek",
            role = ModelRole.MAIN,
            priority = 0,
            enabled = true,
            createdAt = 0L,
            updatedAt = 0L,
        )
        val req = InferenceRequest(
            account = acc,
            route = route,
            systemPrompt = null,
            messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("ping")))),
        )
        val events = adapter.stream(req).toList()
        val usageEv = events.filterIsInstance<InferenceEvent.Usage>().firstOrNull()
        assertNotNull(usageEv, "fallback Usage must be emitted when SSE omits usage chunk")
        assertTrue(usageEv.usage.outputTokens > 0L)
        assertTrue(logged.any { "stream done" in it && "usageMissing=true" in it }, "logged=$logged")
    }
}
