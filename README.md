# kira-llm-kit

Standalone Kotlin Multiplatform (KMP) LLM provider SDK, SSE streaming & tool-calling engine, model catalog, and integer micro-dollar pricing/cost calculator extracted from [`kira-bots/kirabot`](https://github.com/kira-bots/kirabot).

## Modules (`dev.kira.llm`)

- **`:llm-core`** — `InferencePort`, `DialectRegistry`, `ProviderStore` SPI, `LlmHttpProvider` SPI, `SseParser`, `StreamIdle`, `StrictJsonSchema`, `PromptPrefixSplitter`, `ThinkingEffortSupport`, `DecisionProfile`, `ModelCatalog` + `BundledCatalog`, and exact integer micro-dollar `CostCalculator`.
- **`:llm-openai`** — `OpenAiResponsesAdapter` (`/v1/responses` streaming, vision, PDF, strict tools, reasoning summaries, caching, embeddings), `OpenAiTranscription`, `OpenAiRealtimeSecrets`.
- **`:llm-anthropic`** — `AnthropicMessagesAdapter` (Messages API streaming, signed thinking blocks, prompt caching, vision, PDF, tools).
- **`:llm-gemini`** — `GeminiAdapter` (GenerateContent SSE streaming, thought signatures, vision, PDF, tools, embeddings, dedicated Decisions API), `GeminiAudioTranscription`.
- **`:llm-openai-compatible`** — `OpenAiCompatAdapter` (Chat Completions streaming, OpenRouter/local/custom endpoints, tools, reasoning, SystemOne Decisions API).

## License

Apache-2.0 — see [LICENSE](LICENSE).
