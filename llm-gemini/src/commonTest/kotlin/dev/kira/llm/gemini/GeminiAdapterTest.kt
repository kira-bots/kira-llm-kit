package dev.kira.llm.gemini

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

class GeminiAdapterTest {
    @Test
    fun listsModelsViaMockEngine() = runTest {
        val client = HttpClient(
            MockEngine {
                respond(
                    content = """{"models":[{"name":"models/gemini-2.5-flash","displayName":"Gemini 2.5 Flash","supportedGenerationMethods":["generateContent"]}]}""",
                    status = HttpStatusCode.OK,
                    headers = headersOf(HttpHeaders.ContentType, "application/json"),
                )
            },
        )
        val adapter = GeminiAdapter(StaticLlmHttpProvider(client), CredentialResolver { "k".encodeToByteArray() })
        val acc = ProviderAccount("a1", "Gemini", Dialect.GEMINI, AuthKind.API_KEY, "https://generativelanguage.googleapis.com/v1beta", false, "s1", emptyMap(), true, null, 0L, 0L)
        val res = adapter.listModels(acc)
        assertIs<LlmResult.Success<List<RemoteModel>>>(res)
        assertEquals("gemini-2.5-flash", res.value.single().id)
    }
}
