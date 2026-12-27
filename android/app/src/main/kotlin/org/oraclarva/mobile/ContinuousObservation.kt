package org.oraclarva.mobile

import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

/** Read-only display of one continuous trial. No cached observation feeds the animal. */
internal object ContinuousObservation {
    private data class Result(val delta: Double, val pdm: Long)
    private val completed = ConcurrentHashMap<Pair<String, Int>, Result>()

    fun describe(state: DoubleArray, protocol: String, manifest: String, sign: Int): String {
        require(sign == 1 || sign == -1)
        val ms = state[1].toInt()
        val tag = manifest.take(10)
        if (ms < 18000) {
            val stimulus = when {
                ms == 0 -> "ready"
                state[20] == 2.0 -> "gap"
                state[20] == 0.0 -> "odor A"
                else -> "odor B"
            }
            val sugar = if (state[21] > 6) " + sugar" else ""
            // The stimulus fields describe the last completed 1 ms tick.
            val cycle = (ms - 1).coerceAtLeast(0) / 6000 + 1
            return "$protocol · $tag\nTraining $cycle/3 · $stimulus$sugar · uniform field\n"
        }
        val y = (0..12).sumOf { state[31 + it*3] } / 13.0
        val current = Result(y - state[25], state[23].toLong())
        val phase = if (ms == 38000) "Complete" else "Frozen probe"
        val summary = String.format(Locale.US,
            "%s · %s\n%s · %d weights changed\nOdor A L/R %.3f / %.3f · 5000 m⁻¹\nΔY %+.2f µm · PDM %d\n",
            protocol, tag, phase, state[24].toLong(), state[17], state[18], current.delta, current.pdm)
        if (ms != 38000) return summary
        completed[manifest to sign] = current
        fun endpoint(direction: Int): String = completed[manifest to direction]?.let {
            String.format(Locale.US, "%+.2f / %d", it.delta, it.pdm)
        } ?: "…"
        return summary + "ΔY µm / PDM    +Y ${endpoint(1)}    −Y ${endpoint(-1)}\n"
    }
}
