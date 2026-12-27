package org.oraclarva.mobile

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.locks.LockSupport

/** Host-only 60 Hz deadline source. Uses the production clock and frame validation, no GL. */
fun main(args: Array<String>) {
    val clock = ResearchDisplayClock()
    val frame = NativeFrame(DoubleArray(71), FloatArray(210 * 7), researchTriangles())
    val graph = File(args[2]).readBytes()
    val handle = IndexedProbe.openVerified(File(args[0]), File(args[1]), "A+", graph, true, 1)
    check(handle != 0L)
    val publisher = if (args.getOrNull(3) == "async") IndexedPublisher(frame) { ticks, target ->
        IndexedProbe.liveAdvance(handle, ticks, target.state, target.vertices)
    } else null
    try {
        val data = ByteBuffer.allocate(75 * 8).order(ByteOrder.LITTLE_ENDIAN)
        val start = System.nanoTime()
        var slot = 0L
        while (frame.stepIndex < 20000) {
            val deadline = start + slot * 1_000_000_000L / 60
            while (true) {
                val wait = deadline - System.nanoTime()
                if (wait <= 0) break
                LockSupport.parkNanos(wait)
            }
            val now = System.nanoTime()
            val ticks = clock.next(now, false, 20000-frame.stepIndex)
            val target = frame.stepIndex + ticks
            val before = System.nanoTime()
            if (publisher == null) IndexedProbe.liveAdvance(handle, ticks, frame.state, frame.vertices)
            else publisher.read(false)
            val after = System.nanoTime()
            frame.verifyResearchFrame(if (publisher == null) target else frame.stepIndex)
            val verified = System.nanoTime()
            clock.measured(ticks, verified-now)
            data.clear()
            data.putLong(slot).putLong(now-start).putLong(after-before).putLong(verified-now)
            for (v in frame.state) data.putDouble(v)
            System.out.write(data.array())
            slot = maxOf(slot+1, (System.nanoTime()-start)*60/1_000_000_000L+1)
        }
        System.out.flush()
    } finally {
        publisher?.close()
        IndexedProbe.liveClose(handle)
    }
}
