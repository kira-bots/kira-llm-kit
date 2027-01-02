package dev.kira.llm.core


import io.ktor.utils.io.ByteReadChannel
import io.ktor.utils.io.readUTF8Line
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow

/** One Server-Sent Event frame decoded per the WHATWG SSE specification. */
data class SseEvent(
    val event: String? = null,
    val data: String,
    val id: String? = null,
)

/** Default upper bound (32 MiB) for a single SSE line or assembled event payload (safe for base64 image frames). */
const val DEFAULT_MAX_SSE_EVENT_CHARS: Int = 32 * 1024 * 1024

/**
 * Cold incremental SSE parser over a Ktor [ByteReadChannel].
 * - Strips a leading UTF-8 BOM (`\uFEFF`) on the first line per the WHATWG EventSource specification.
 * - Caps individual line and assembled frame buffer sizes to [maxEventChars] to prevent OOM on adversarial streams.
 * - Checks coroutine cancellation on every line so cancelling collection tears down the stream promptly.
 */
fun ByteReadChannel.parseSseEvents(
    maxEventChars: Int = DEFAULT_MAX_SSE_EVENT_CHARS,
): Flow<SseEvent> = flow {
    require(maxEventChars > 0) { "maxEventChars must be positive" }
    var eventType: String? = null
    var eventId: String? = null
    val dataBuffer = StringBuilder()
    var hasData = false
    var isFirstLine = true

    suspend fun emitIfReady() {
        if (hasData) {
            emit(SseEvent(event = eventType, data = dataBuffer.toString(), id = eventId))
            dataBuffer.clear()
            hasData = false
        }
        eventType = null
    }

    while (!isClosedForRead) {
        currentCoroutineContext().ensureActive()
        val rawLine = readUTF8Line(maxEventChars) ?: break
        val line = if (isFirstLine) {
            isFirstLine = false
            rawLine.removePrefix("\uFEFF")
        } else {
            rawLine
        }
        when {
            line.isEmpty() -> emitIfReady()
            line.startsWith(":") -> continue // SSE comment / keep-alive heartbeat
            else -> {
                val colon = line.indexOf(':')
                val field = if (colon == -1) line else line.substring(0, colon)
                val rawValue = if (colon == -1) "" else line.substring(colon + 1)
                val value = if (rawValue.startsWith(" ")) rawValue.substring(1) else rawValue
                when (field) {
                    "event" -> eventType = value
                    "data" -> {
                        val extra = value.length + if (hasData) 1 else 0
                        if (dataBuffer.length + extra > maxEventChars) {
                            throw IllegalStateException("SSE event frame exceeded max size ($maxEventChars chars)")
                        }
                        if (hasData) dataBuffer.append('\n')
                        dataBuffer.append(value)
                        hasData = true
                    }
                    "id" -> if ('\u0000' !in value) eventId = value
                }
            }
        }
    }
    emitIfReady()
}
