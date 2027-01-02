package dev.kira.llm.core

import kotlin.math.roundToLong

data class CostCalculation(
    val costMicros: Long,
    val estimated: Boolean,
    val priceVersion: String,
)

/** Exact integer micro-dollar cost calculator (1 USD = 1_000_000 micros). */
object CostCalculator {
    private const val ONE_MILLION = 1_000_000L
    const val DEFAULT_GENERATED_IMAGE_MICROS: Long = 39_000L

    fun calculate(
        usage: TokenUsage?,
        pricing: ModelPricing?,
        priceVersion: String,
        priceStale: Boolean = false,
    ): CostCalculation {
        if (usage == null || pricing == null) {
            val fallbackImageCost = (usage?.generatedImageCount ?: 0).coerceAtLeast(0).toLong() * DEFAULT_GENERATED_IMAGE_MICROS
            return CostCalculation(costMicros = fallbackImageCost, estimated = true, priceVersion = priceVersion)
        }
        val uncachedIn = maxOf(0L, usage.inputTokens - usage.cachedInputTokens)
        val inputTokenCost =
            mulDivRound(uncachedIn, pricing.inputMicrosPerMillion, ONE_MILLION) +
                mulDivRound(usage.cachedInputTokens, pricing.cachedInputMicrosPerMillion, ONE_MILLION) +
                mulDivRound(usage.cacheWriteTokens, pricing.cacheWriteMicrosPerMillion, ONE_MILLION)
        val outputTokenCost = mulDivRound(usage.outputTokens, pricing.outputMicrosPerMillion, ONE_MILLION)
        val tokenCost = inputTokenCost + outputTokenCost
        val audioInSec = usage.audioInputSeconds.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
        val audioOutSec = usage.audioOutputSeconds.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
        val audioCost =
            ((audioInSec / 60.0) * pricing.audioInputMicrosPerMinute).roundToLong() +
                ((audioOutSec / 60.0) * pricing.audioOutputMicrosPerMinute).roundToLong()
        val imgCount = usage.generatedImageCount.coerceAtLeast(0).toLong()
        val imageCost = if (imgCount > 0L) {
            val perImg = pricing.imageOutputMicrosPerImage.takeIf { it > 0L } ?: DEFAULT_GENERATED_IMAGE_MICROS
            // Compare only outputTokenCost (never input cost) so long prompts do not zero out generated image charges.
            if (outputTokenCost >= imgCount * perImg / 2L) 0L else imgCount * perImg
        } else {
            0L
        }
        return CostCalculation(
            costMicros = maxOf(0L, tokenCost + audioCost + imageCost),
            estimated = priceStale || (imgCount > 0L && pricing.imageOutputMicrosPerImage <= 0L),
            priceVersion = priceVersion,
        )
    }

    fun estimateMaxCostMicros(
        estimatedInputTokens: Long,
        maxOutputTokens: Long,
        pricing: ModelPricing?,
    ): Long {
        if (pricing == null) return 0L
        return mulDivRound(maxOf(0L, estimatedInputTokens), pricing.inputMicrosPerMillion, ONE_MILLION) +
            mulDivRound(maxOf(0L, maxOutputTokens), pricing.outputMicrosPerMillion, ONE_MILLION)
    }

    private fun mulDivRound(count: Long, ratePerMillion: Long, denom: Long): Long {
        if (count <= 0L || ratePerMillion <= 0L) return 0L
        val whole = (count / denom) * ratePerMillion
        val rem = ((count % denom) * ratePerMillion + denom / 2) / denom
        return whole + rem
    }
}

enum class BudgetPeriod(val wire: String, val windowMillis: Long) {
    DAILY("daily", 24L * 60 * 60 * 1000),
    MONTHLY("monthly", 30L * 24 * 60 * 60 * 1000),
}

data class SpendingBudget(
    val id: String,
    val accountId: String?,
    val period: BudgetPeriod,
    val limitMicros: Long,
    val warnPercent: Int,
    val blockOnExceed: Boolean,
)

sealed interface BudgetCheck {
    data object Allowed : BudgetCheck

    data class Warn(val budget: SpendingBudget, val spentMicros: Long, val projectedMicros: Long) : BudgetCheck

    data class Blocked(val budget: SpendingBudget, val spentMicros: Long, val projectedMicros: Long) : BudgetCheck
}

fun interface BudgetChecker {
    suspend fun evaluate(accountId: String, estimatedCallMicros: Long): BudgetCheck
}

data class UsageSummary(
    val totalCalls: Int,
    val tokensIn: Long,
    val tokensCached: Long,
    val tokensOut: Long,
    val audioSeconds: Double,
    val costMicros: Long,
    val hasEstimates: Boolean,
)

/** Standalone budget evaluator decoupled from SQLDelight via [UsageLedgerStore]. */
class LedgerBudgetGuard(
    private val ledger: UsageLedgerStore,
    private val nowMillis: () -> Long,
) : BudgetChecker {
    override suspend fun evaluate(accountId: String, estimatedCallMicros: Long): BudgetCheck {
        val now = nowMillis()
        val budgets = ledger.listBudgets(accountId)
        var warning: BudgetCheck.Warn? = null
        for (budget in budgets) {
            val since = now - budget.period.windowMillis
            val spent = ledger.totalCostSince(since, budget.accountId)
            val projected = spent + maxOf(0L, estimatedCallMicros)
            if (projected > budget.limitMicros && budget.blockOnExceed) {
                return BudgetCheck.Blocked(budget, spent, projected)
            }
            val warnThreshold = (budget.limitMicros * budget.warnPercent) / 100
            if (projected >= warnThreshold && warning == null) {
                warning = BudgetCheck.Warn(budget, spent, projected)
            }
        }
        return warning ?: BudgetCheck.Allowed
    }
}
