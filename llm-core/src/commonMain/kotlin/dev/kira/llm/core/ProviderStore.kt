package dev.kira.llm.core

/**
 * Clean storage SPI decoupling provider accounts, model routes, and usage/budget ledgers from any
 * specific database (SQLDelight, Room, Postgres, or in-memory stores).
 */
interface ProviderStore {
    suspend fun listAccounts(): List<ProviderAccount>
    suspend fun getAccount(id: String): ProviderAccount?
    suspend fun saveAccount(account: ProviderAccount)
    suspend fun deleteAccount(id: String)

    suspend fun listRoutes(): List<ProviderRoute>
    suspend fun getRoute(id: String): ProviderRoute?
    suspend fun saveRoute(route: ProviderRoute)
    suspend fun deleteRoute(id: String)
}

/** Clean usage & spending budget storage SPI. */
interface UsageLedgerStore {
    suspend fun listBudgets(accountId: String? = null): List<SpendingBudget>
    suspend fun totalCostSince(sinceEpochMillis: Long, accountId: String? = null): Long
    suspend fun recordUsage(entry: UsageLedgerEntry): Boolean
    suspend fun summarizeSince(sinceEpochMillis: Long, spaceId: String? = null): UsageSummary
}

data class UsageLedgerEntry(
    val dedupeKey: String,
    val spaceId: String,
    val chatId: String? = null,
    val runId: String? = null,
    val accountId: String,
    val routeId: String,
    val dialect: Dialect,
    val modelId: String,
    val usage: TokenUsage?,
    val costMicros: Long,
    val estimated: Boolean,
    val priceVersion: String,
    val atMillis: Long,
    val triggerMessageId: String? = null,
    val purpose: String = "chat",
    val latencyMs: Long = 0L,
)
