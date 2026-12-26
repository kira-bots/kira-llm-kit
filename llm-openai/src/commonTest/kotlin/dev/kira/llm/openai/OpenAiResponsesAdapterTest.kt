package dev.kira.llm.openai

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
}
