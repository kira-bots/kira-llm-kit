package dev.kira.llm.anthropic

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
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AnthropicMessagesAdapterTest {
    @Test
    fun listsModelsViaMockEngine() = runTest {
        val client = HttpClient(
            MockEngine {
                respond(
                    content = """{"data":[{"id":"claude-sonnet-4-5","display_name":"Claude Sonnet 4.5"}]}""",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "application/json"),
                )
            },
        )
        val adapter = AnthropicMessagesAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "Anthropic", Dialect.ANTHROPIC_MESSAGES, AuthKind.API_KEY, "https://api.anthropic.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val res = adapter.listModels(acc)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res)
        assertEquals("claude-sonnet-4-5", res.value.single().id)
    }

    @Test
    fun multiStepToolLoopPreservesHistoricalUserPrefixAndPlacesVolatileAtTail() {
        val adapter = AnthropicMessagesAdapter(
            StaticLlmHttpProvider(HttpClient(MockEngine { error("unused") })),
            CredentialResolver { "k".encodeToByteArray() },
        )
        val acc = ProviderAccount("a1", "Anthropic", Dialect.ANTHROPIC_MESSAGES, AuthKind.API_KEY, "https://api.anthropic.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "claude-sonnet-4-5", "Claude", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val req = InferenceRequest(
            account = acc,
            route = route,
            systemPrompt = "Static system prompt\n\n## Current Time\n2027-01-02 10:05",
            cachePlan = setOf(CacheBreakpoint.SYSTEM, CacheBreakpoint.HISTORY_PREFIX),
            messages = listOf(
                InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("Check weather")), cacheBreakpoint = true),
                InferenceMessage(LlmMessageRole.ASSISTANT, listOf(InferencePart.ToolCall("tc_1", "weather", """{"city":"NYC"}"""))),
                InferenceMessage(LlmMessageRole.TOOL, listOf(InferencePart.ToolResult("tc_1", "weather", "72F sunny"))),
            ),
        )
        val body = adapter.buildMessagesRequestBody(req)
        val systemBlocks = body["system"]!!.jsonArray
        assertEquals(1, systemBlocks.size)
        assertEquals("Static system prompt", systemBlocks[0].jsonObject["text"]!!.jsonPrimitive.content)

        val msgs = body["messages"]!!.jsonArray
        assertEquals(3, msgs.size)
        // Historical user message MUST stay byte-immutable without volatile text.
        val firstUserBlocks = msgs[0].jsonObject["content"]!!.jsonArray
        assertEquals(1, firstUserBlocks.size)
        assertEquals("Check weather", firstUserBlocks[0].jsonObject["text"]!!.jsonPrimitive.content)

        // Final merged user turn has tool_result followed by uncached volatile text at the tail.
        val tailBlocks = msgs[2].jsonObject["content"]!!.jsonArray
        assertEquals(2, tailBlocks.size)
        assertEquals("tool_result", tailBlocks[0].jsonObject["type"]!!.jsonPrimitive.content)
        assertEquals("text", tailBlocks[1].jsonObject["type"]!!.jsonPrimitive.content)
        assertTrue(tailBlocks[1].jsonObject["text"]!!.jsonPrimitive.content.contains("## Current Time"))
        assertNull(tailBlocks[1].jsonObject["cache_control"])
    }

    @Test
    fun omitsEmptyTextBlocksPreservesRedactedThinkingAndCapturesMessageDeltaUsage() = runTest {
        val sse = buildString {
            append("event: message_start\n")
            append("""data: {"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":50,"cache_creation_input_tokens":20,"output_tokens":1}}}""" + "\n\n")
            append("event: content_block_start\n")
            append("""data: {"type":"content_block_start","index":0,"content_block":{"type":"redacted_thinking","data":"EmwKAhgB_redacted"}}""" + "\n\n")
            append("event: content_block_stop\n")
            append("""data: {"type":"content_block_stop","index":0}""" + "\n\n")
            append("event: content_block_start\n")
            append("""data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":"Answer"}}""" + "\n\n")
            append("event: content_block_stop\n")
            append("""data: {"type":"content_block_stop","index":1}""" + "\n\n")
            append("event: message_delta\n")
            append("""data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":250,"cache_read_input_tokens":80,"cache_creation_input_tokens":30,"output_tokens":42}}""" + "\n\n")
            append("event: message_stop\n")
            append("""data: {"type":"message_stop"}""" + "\n\n")
        }
        val client = HttpClient(
            MockEngine {
                respond(
                    content = sse,
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "text/event-stream"),
                )
            },
        )
        val adapter = AnthropicMessagesAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "Anthropic", Dialect.ANTHROPIC_MESSAGES, AuthKind.API_KEY, "https://api.anthropic.com/v1", false, "s1", emptyMap(), true, null, 0L, 0L)
        val route = ProviderRoute("r1", "a1", "claude-sonnet-4-5", "Claude", ModelRole.MAIN, 0, true, createdAt = 0L, updatedAt = 0L)
        val streamReq = InferenceRequest(
            account = acc,
            route = route,
            messages = listOf(InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text("hi")))),
        )
        val events = adapter.stream(streamReq).toList()
        val redactedEv = events.filterIsInstance<InferenceEvent.OpaqueReasoning>().singleOrNull()
        assertNotNull(redactedEv)
        assertTrue(redactedEv.rawJson.contains("redacted_thinking"))
        assertTrue(redactedEv.rawJson.contains("EmwKAhgB_redacted"))

        val usageEv = events.filterIsInstance<InferenceEvent.Usage>().single()
        // message_delta cumulative usage: input_tokens (250) + cache_read_input_tokens (80) = 330
        assertEquals(330L, usageEv.usage.inputTokens)
        assertEquals(80L, usageEv.usage.cachedInputTokens)
        assertEquals(30L, usageEv.usage.cacheWriteTokens)
        assertEquals(42L, usageEv.usage.outputTokens)

        // Verify replay serializes redacted_thinking cleanly and omits empty Text("") blocks.
        val replayReq = InferenceRequest(
            account = acc,
            route = route,
            cachePlan = setOf(CacheBreakpoint.HISTORY_PREFIX),
            messages = listOf(
                InferenceMessage(LlmMessageRole.USER, listOf(InferencePart.Text(""), InferencePart.Text("hi"))),
                InferenceMessage(
                    LlmMessageRole.ASSISTANT,
                    listOf(
                        InferencePart.OpaqueReasoning(redactedEv.rawJson),
                        InferencePart.Text(""),
                        InferencePart.ToolCall("tc_1", "search", """{"q":"test"}"""),
                    ),
                    cacheBreakpoint = true,
                ),
            ),
        )
        val body = adapter.buildMessagesRequestBody(replayReq)
        val msgs = body["messages"]!!.jsonArray
        val userBlocks = msgs[0].jsonObject["content"]!!.jsonArray
        assertEquals(1, userBlocks.size, "empty Text(\"\") block must be omitted")
        assertEquals("hi", userBlocks[0].jsonObject["text"]!!.jsonPrimitive.content)

        val assistantBlocks = msgs[1].jsonObject["content"]!!.jsonArray
        assertEquals(2, assistantBlocks.size)
        assertEquals("redacted_thinking", assistantBlocks[0].jsonObject["type"]!!.jsonPrimitive.content)
        assertEquals("EmwKAhgB_redacted", assistantBlocks[0].jsonObject["data"]!!.jsonPrimitive.content)
        assertNull(assistantBlocks[0].jsonObject["cache_control"])
        assertEquals("tool_use", assistantBlocks[1].jsonObject["type"]!!.jsonPrimitive.content)
        assertFalse(assistantBlocks.any { it.jsonObject["type"]?.jsonPrimitive?.content == "text" && it.jsonObject["text"]?.jsonPrimitive?.content.isNullOrEmpty() })
    }
}
