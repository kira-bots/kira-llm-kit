package dev.kira.llm.anthropic

import dev.kira.llm.core.*
import io.ktor.client.HttpClient
import io.ktor.client.engine.mock.MockEngine
import io.ktor.client.engine.mock.respond
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpStatusCode
import io.ktor.http.headersOf
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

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
}
