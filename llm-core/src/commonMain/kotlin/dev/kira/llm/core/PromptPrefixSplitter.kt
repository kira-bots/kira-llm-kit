package dev.kira.llm.core


/**
 * Single source of truth for separating the byte-stable, prompt-cacheable system prefix from per-turn
 * volatile sections (current time, retrieved memories, continuation/resume notes, etc.) across the
 * orchestrator and all four provider dialect adapters.
 */
object PromptPrefixSplitter {
    val VOLATILE_MARKERS: List<String> = listOf(
        "\n\n## Retrieved Memories",
        "\n\n## Relevant Past Excerpts",
        "\n\n## Memory Note",
        "\n\n## Routing Hint",
        "\n\n## Life Hub Context",
        "\n\n## Vision Extraction Hint",
        "\n\n## Current Time",
        "\n\n## Approved External Web Results",
        "\n\n## Approved Actions Already Executed",
        "\n\n## Step-Budget Continuation",
        "\n\n## Resuming Interrupted Run",
        "\n\n## Encrypted Browser Secret Saved",
    )

    /** Returns the earliest index of any volatile marker in [systemPrompt], or `null` if none match. */
    fun firstVolatileIndex(systemPrompt: String): Int? =
        VOLATILE_MARKERS.mapNotNull { marker ->
            val heading = marker.removePrefix("\n\n")
            listOfNotNull(
                if (systemPrompt.startsWith(heading)) 0 else null,
                systemPrompt.indexOf(marker).takeIf { it >= 0 },
                systemPrompt.indexOf("\r\n\r\n$heading").takeIf { it >= 0 },
            ).minOrNull()
        }.minOrNull()

    /**
     * Splits [systemPrompt] into `(stablePrefix, volatileSuffix)` at the earliest volatile marker.
     * Both branches trim trailing whitespace on `stablePrefix` so Turn 1 (without volatile sections)
     * and Turn 2 (with volatile sections) match byte-for-byte for prompt caching.
     * Returns `(null, null)` when blank.
     */
    fun splitVolatileSystemSuffix(systemPrompt: String?): Pair<String?, String?> {
        if (systemPrompt.isNullOrBlank()) return null to null
        val splitAt = firstVolatileIndex(systemPrompt)
            ?: return systemPrompt.trimEnd().takeIf { it.isNotBlank() } to null
        val stable = systemPrompt.substring(0, splitAt).trimEnd()
        val volatile = systemPrompt.substring(splitAt).trim()
        return stable.takeIf { it.isNotBlank() } to volatile.takeIf { it.isNotBlank() }
    }

    /**
     * Inserts [note] immediately before the earliest volatile section so [note] stays inside the stable
     * cacheable prefix without duplicating it when already present.
     */
    fun insertBeforeVolatileSections(systemPrompt: String?, note: String): String {
        val base = systemPrompt?.takeIf { it.isNotBlank() } ?: return note
        if (note in base) return base
        val splitAt = firstVolatileIndex(base)
        return when {
            splitAt == null -> "${base.trimEnd()}\n\n$note"
            splitAt == 0 -> "$note\n\n$base"
            else -> base.substring(0, splitAt).trimEnd() + "\n\n" + note + base.substring(splitAt)
        }
    }
}
