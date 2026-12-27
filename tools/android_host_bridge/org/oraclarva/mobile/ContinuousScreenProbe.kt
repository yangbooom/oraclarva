package org.oraclarva.mobile

import java.util.Base64

/** One owner thread. Both trials use the same process-local observation cache as the app. */
fun main(args: Array<String>) {
    for (sign in listOf(1, -1)) {
        val handle = NativeBridge.nativeResearchCreateContinuous(args[0], sign)
        check(handle != 0L)
        try {
            val state = DoubleArray(69)
            val vertices = FloatArray(1470)
            repeat(3800) { i ->
                NativeBridge.nativeResearchAdvance(handle, 10, state, vertices)
                val ms = (i + 1) * 10
                check(state[1] == ms.toDouble())
                if (ms == 1000 || ms == 4000 || ms == 18000 || ms == 38000) {
                    val screen = ContinuousObservation.describe(state, "A+ · paired · experimental physics", args[1], sign)
                    println("$sign $ms " + Base64.getEncoder().encodeToString(screen.toByteArray()))
                }
            }
            check(ResearchLearningParity.actuationActive(handle))
            println(ResearchLearningParity.summarize(ResearchLearningParity.snapshot(handle), sign))
        } finally {
            NativeBridge.nativeResearchDestroy(handle)
        }
    }
}
