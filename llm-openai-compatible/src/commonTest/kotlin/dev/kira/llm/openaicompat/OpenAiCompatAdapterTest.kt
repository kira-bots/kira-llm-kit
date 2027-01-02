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
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs
import kotlin.test.assertNotEquals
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

    @Test
    fun multiStepToolLoopPreservesHistoricalUserPrefixAndPlacesVolatileAtTail() {
        val adapter = OpenAiCompatAdapter(
            StaticLlmHttpProvider(HttpClient(MockEngine { error("unused") })),
            CredentialResolver { "k".encodeToByteArray() },
        )
        val acc = ProviderAccount("oc1", "OpenCode Go", Dialect.OPENAI_CHAT_COMPAT, AuthKind.API_KEY, "https://opencode.ai/zen/go/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "oc1", "deepseek-v4.1-flash", "DeepSeek", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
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
        val body = adapter.buildChatCompletionsRequestBody(req)
        val msgs = body["messages"]!!.jsonArray
        assertEquals(4, msgs.size)
        assertEquals("Static system", msgs[0].jsonObject["content"]!!.jsonPrimitive.content)
        // Historical user message MUST stay byte-immutable without volatile text.
        assertEquals("Check weather", msgs[1].jsonObject["content"]!!.jsonPrimitive.content)
        assertEquals("assistant", msgs[2].jsonObject["role"]!!.jsonPrimitive.content)
        // Volatile text is attached strictly to the final tool message tail.
        val tailTool = msgs[3].jsonObject
        assertEquals("tool", tailTool["role"]!!.jsonPrimitive.content)
        val tailContent = tailTool["content"]!!.jsonPrimitive.content
        assertTrue(tailContent.startsWith("72F sunny"))
        assertTrue(tailContent.contains("## Current Time"))
    }

    @Test
    fun streamToolCallsAvoidsDuplicateStartSupportsDelayedNameAndGeneratesUniqueFallbackIds() = runTest {
        // 1. Omitted `id` (Ollama/llama.cpp style) with name repeated on chunk 2 -> single ToolCallStart, unique IDs per stream.
        val omittedIdSse = buildString {
            append("""data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"search","arguments":"{\"q\":"}}]}}]}""" + "\n\n")
            append("""data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"search","arguments":"\"kira\"}"}}]},"finish_reason":"tool_calls"}]}""" + "\n\n")
            append("data: [DONE]\n\n")
        }
        val client1 = HttpClient(
            MockEngine {
                respond(omittedIdSse, HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "text/event-stream"))
            },
        )
        val adapter1 = OpenAiCompatAdapter(StaticLlmHttpProvider(client1), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("local", "Ollama", Dialect.OPENAI_CHAT_COMPAT, AuthKind.LOCAL_NONE, "http://127.0.0.1:11434/v1", true, null, emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "local", "qwen3", "Qwen", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val req = InferenceRequest(
            account = acc,
            route = route,
            messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("find kira")))),
        )
        val run1Starts = adapter1.stream(req).toList().filterIsInstance<InferenceEvent.ToolCallStart>()
        val run2Starts = adapter1.stream(req).toList().filterIsInstance<InferenceEvent.ToolCallStart>()
        assertEquals(1, run1Starts.size, "must not emit duplicate ToolCallStart when id is omitted")
        assertEquals("search", run1Starts[0].name)
        assertEquals(1, run2Starts.size)
        assertNotEquals(run1Starts[0].callId, run2Starts[0].callId, "fallback call IDs must be unique across steps")

        // 2. Delayed `function.name` arriving on chunk 2 with repeated `id`, followed by chunk 3 repeating name.
        val delayedNameSse = buildString {
            append("""data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_42","function":{"name":"","arguments":""}}]}}]}""" + "\n\n")
            append("""data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_42","function":{"name":"weather","arguments":"{\"city\":"}}]}}]}""" + "\n\n")
            append("""data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_42","function":{"name":"weather","arguments":"\"NYC\"}"}}]},"finish_reason":"tool_calls"}]}""" + "\n\n")
            append("data: [DONE]\n\n")
        }
        val client2 = HttpClient(
            MockEngine {
                respond(delayedNameSse, HttpStatusCode.OK, headersOf(HttpHeaders.ContentType, "text/event-stream"))
            },
        )
        val adapter2 = OpenAiCompatAdapter(StaticLlmHttpProvider(client2), CredentialResolver { "k".encodeToByteArray() })
        val delayedStarts = adapter2.stream(req).toList().filterIsInstance<InferenceEvent.ToolCallStart>()
        assertEquals(2, delayedStarts.size, "initial empty-name start + single follow-up with resolved name")
        assertEquals("call_42", delayedStarts[0].callId)
        assertEquals("", delayedStarts[0].name)
        assertEquals("call_42", delayedStarts[1].callId)
        assertEquals("weather", delayedStarts[1].name)
    }
}
