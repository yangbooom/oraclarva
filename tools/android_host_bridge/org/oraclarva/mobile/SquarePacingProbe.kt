package org.oraclarva.mobile

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.locks.LockSupport

/** Host-only 60 Hz calls through the Debug Activity's real display adapter. No GL. */
fun main(args: Array<String>) {
    val asynchronous = args.size > 3 && args[3] == "--async-physics"
    SquareFrames.open(File(args[0]).canonicalFile, args[1], args[2], asynchronous).use { source ->
        val row = ByteBuffer.allocate((3+71)*8).order(ByteOrder.LITTLE_ENDIAN)
        var tick = 0
        var slot = 0L
        val start = System.nanoTime()
        while (tick < 11000) {
            val deadline = start + slot * 1_000_000_000L / 60
            while (true) {
                val wait = deadline - System.nanoTime()
                if (wait <= 0) break
                LockSupport.parkNanos(wait)
            }
            val now = System.nanoTime()
            row.clear()
            row.putLong(slot).putLong(now-start).putLong(0L)
            source.display(now) { frame ->
                tick = frame.stepIndex
                for (value in frame.state) row.putDouble(value)
            }
            row.putLong(16,System.nanoTime()-now)
            check(row.position() == row.capacity())
            System.out.write(row.array())
            slot = maxOf(slot+1, (System.nanoTime()-start)*60/1_000_000_000L+1)
        }
        System.out.flush()
        System.err.println("SQUARE_TIMING " + source.timing().joinToString(" "))
    }
}
