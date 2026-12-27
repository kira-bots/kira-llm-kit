# Kira LLM Kit (`kira-bots/kira-llm-kit`)

Provider-agnostic Kotlin Multiplatform inference library implementing streaming chat completions, tool calling, structured outputs, embeddings, reasoning summaries, prefix prompt caching, and System One single-pass decisions across 4 wire dialects.

---

## 1. Role in the 9-Repository Ecosystem

| Module (Maven Coordinate) | Purpose |
| :--- | :--- |
| `dev.kira.llm:llm-core` | `InferencePort`, `InferenceRequest`/`InferenceEvent`, `ProviderAccount`/`ProviderRoute`, `ModelCatalog`, `CostCalculator`, `PromptPrefixSplitter`, `SseParser`, `StrictJsonSchema`, `LlmError` |
| `dev.kira.llm:llm-openai` | OpenAI Responses API (`/v1/responses`), audio transcription (`/v1/audio/transcriptions`), Realtime client-secret minting |
| `dev.kira.llm:llm-openai-compatible` | OpenAI-compatible Chat Completions (`/chat/completions`), embeddings, System One decisions (`/systemone/v1/systemone`) — supports OpenCode Go, OpenRouter, DeepSeek, Ollama, LM Studio, vLLM |
| `dev.kira.llm:llm-anthropic` | Anthropic Messages API (`/v1/messages`) with prompt caching, extended thinking, tool use |
| `dev.kira.llm:llm-gemini` | Google Gemini `streamGenerateContent` with `thought_signature` preservation, multimodal attachments, grounding |

Sibling repos: `kirabot`, `kira-daemon`, `kira-cdp`, `kira-browser-kit`, `kira-security-kit`, `kira-mcp-kit`, `kira-agent-core`, `kira-ui-kit`.

---

## 2. Core Contracts & Provider Compatibility Rules

1. **OpenCode Go Session & UA Headers (`OpenAiCompatAdapter` & `OpenAiResponsesAdapter`):**
   - Any request targeting `opencode.ai` (chat `stream`, `embed`, `decide`, `listModels`) automatically attaches:
     - `User-Agent: Kira/1.0` (unless overridden case-insensitively in `account.extraHeaders`)
     - `x-opencode-session`: deterministic per-conversation ID (`kira-chat-<promptCacheKey>` when provided, or a stable per-adapter fallback `kira-bg-<accountId>-<token>` for chat-less background calls like renaming, extraction, or embeddings) — preventing `HTTP 400: missing x-opencode-session` and maximizing 98% prefix prompt cache hits.
2. **Prefix Prompt Caching (`PromptPrefixSplitter`):**
   - Splits volatile per-turn context (timestamps, retrieved memories) out of `systemPrompt` and appends it to the latest user message so the static system prefix stays byte-identical across turns.
3. **Never Auto-Retry Streams:**
   - Adapters emit `InferenceEvent.Failed(LlmError)` cleanly on HTTP/network/mid-stream errors and never silently duplicate tool calls or retry partial streams; coroutine cancellation aborts the underlying Ktor HTTP stream immediately.
4. **Zero Hard-Coded Secrets or HttpClients:**
   - Credentials resolve lazily via `CredentialResolver`; HTTP clients come from `LlmHttpProvider` (wired to `EgressBroker` in `kirabot`).

---

## 3. Zero-macOS Linux CI & Publishing

- Built, tested (`MockEngine` unit tests across all 5 modules), and iOS-klib cross-compiled exclusively on **`ubuntu-24.04`** (`.github/workflows/ci.yml`).
- Tagging `vX.Y.Z` publishes all 5 Maven artifacts to `https://maven.pkg.github.com/kira-bots/kira-llm-kit`.
- Consumed by `kirabot` via `kira-llm-kit = "0.1.1"` in `gradle/libs.versions.toml`.
