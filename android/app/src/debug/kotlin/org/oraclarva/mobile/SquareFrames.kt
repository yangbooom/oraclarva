package org.oraclarva.mobile

import java.io.Closeable
import java.io.File

/** Non-overlapping CPU-side wall intervals. Draw includes telemetry submission, not GPU completion. */
internal class SquareTiming {
    private var end = 0L
    private var resumed = false
    private val totals = LongArray(6)

    fun record(start: Long, jni: Long, validation: Long, beforeDraw: Long, afterDraw: Long) {
        val gap = if (resumed) start - end else 0L
        val other = beforeDraw - start - jni - validation
        check(gap >= 0 && jni >= 0 && validation >= 0 && other >= 0 && afterDraw >= beforeDraw)
        totals[0]++
        totals[1] += jni
        totals[2] += validation
        totals[3] += afterDraw - beforeDraw
        totals[4] += other
        totals[5] += gap
        end = afterDraw
        resumed = true
    }

    fun pause() { resumed = false }
    fun snapshot() = totals.copyOf()
}

/** Square Debug only. The worker owns advancement. GL reads a verified copy. */
internal class SquarePublisher(
    private val frame: NativeFrame,
    private val verify: (NativeFrame, Int) -> Unit,
    private val advance: (Int, NativeFrame) -> Unit,
) : Closeable {
    private fun blank() = NativeFrame(DoubleArray(71), FloatArray(210 * 7), frame.indices)
    private val working = blank()
    private val latest = blank()
    private val lock = Any()
    private var worker: Thread? = null
    @Volatile private var stopping = false
    @Volatile private var failed: Throwable? = null
    private var initialized = false
    private var closed = false

    private fun copy(from: NativeFrame, to: NativeFrame) {
        from.state.copyInto(to.state)
        from.vertices.copyInto(to.vertices)
    }

    private fun produce() {
        try {
            val start = System.nanoTime()
            val initial = working.stepIndex
            while (!stopping && working.stepIndex < 11000) {
                val next = minOf(11000, working.stepIndex + 5)
                val deadline = start + (next - initial) * 1_000_000L
                advance(next - working.stepIndex, working)
                verify(working, next)
                while (true) {
                    val wait = deadline - System.nanoTime()
                    if (wait <= 0) break
                    java.util.concurrent.locks.LockSupport.parkNanos(wait)
                }
                synchronized(lock) { copy(working, latest) }
            }
        } catch (error: Throwable) {
            failed = error
        }
    }

    @Synchronized fun read(paused: Boolean) {
        check(!closed)
        if (paused) pause()
        if (!initialized) {
            advance(0, working)
            verify(working, 0)
            copy(working, latest)
            initialized = true
        }
        failed?.let { throw IllegalStateException("Square worker failed", it) }
        synchronized(lock) { copy(latest, frame) }
        if (!paused && worker == null && frame.stepIndex < 11000) {
            stopping = false
            worker = Thread({ produce() }, "square-physics").also { it.start() }
        }
    }

    @Synchronized fun pause() {
        val active = worker ?: return
        stopping = true
        java.util.concurrent.locks.LockSupport.unpark(active)
        var interrupted = false
        while (active.isAlive) {
            try { active.join() } catch (_: InterruptedException) { interrupted = true }
        }
        worker = null
        if (interrupted) Thread.currentThread().interrupt()
    }

    @Synchronized override fun close() {
        pause()
        closed = true
    }
}

/** One live square display. Open on a loader thread, pass verified frames to GL synchronously. */
internal class SquareFrames(
    private val key: String,
    private val odor: String,
    private val advance: (Int, DoubleArray, FloatArray) -> Unit,
    private val release: () -> Unit,
    asynchronous: Boolean = false
) : Closeable {
    private val channel = listOf("A", "B", "blank").indexOf(odor).also { require(it >= 0) }
    private val frame = NativeFrame(DoubleArray(71), FloatArray(210 * 7), researchTriangles())
    private var clock = ResearchDisplayClock()
    private var closed = false
    private val profile = SquareTiming()
    private val publisher = if (asynchronous) {
        SquarePublisher(frame, ::verifySquare) { steps, target ->
            advance(steps, target.state, target.vertices)
        }
    } else null

    companion object {
        fun open(root: File, key: String, odor: String, asynchronous: Boolean = false): SquareFrames {
            val live = SquareLive(root, key, odor)
            return try {
                SquareFrames(key, odor, live::advance, live::close, asynchronous)
            } catch (error: Throwable) {
                live.close()
                throw error
            }
        }
    }

    private fun verifySquare(target: NativeFrame, tick: Int) {
        target.verifyResearchFrame(tick)
        check(target.state[17] == .5 && target.state[18] == .5)
        check(target.state[20] == channel.toDouble())
        val targets = if (channel != 2 && tick in 1001..3000) 6.0 else 0.0
        check(target.state[21] == targets)
    }

    @Synchronized fun display(nowNs: Long, draw: (NativeFrame) -> Unit) {
        check(!closed)
        val profileThisFrame = frame.stepIndex < 11000
        val entered = System.nanoTime()
        var jni = 0L
        var validation = 0L
        try {
            if (publisher != null) {
                val start = System.nanoTime()
                publisher.read(false)
                jni = System.nanoTime() - start
            } else {
                val n = clock.next(nowNs, false, 11000 - frame.stepIndex)
                clock.refresh(n) {
                    val tick = frame.stepIndex + n
                    val start = System.nanoTime()
                    advance(n, frame.state, frame.vertices)
                    jni = System.nanoTime() - start
                    clock.measured(n, jni)
                    val verifyStart = System.nanoTime()
                    verifySquare(frame, tick)
                    validation = System.nanoTime() - verifyStart
                }
            }
            val beforeDraw = System.nanoTime()
            draw(frame)
            if (profileThisFrame) profile.record(entered,jni,validation,beforeDraw,System.nanoTime())
        } catch (error: Throwable) {
            close()
            throw error
        }
    }

    @Synchronized fun status(): String {
        check(!closed)
        val phase = when {
            frame.stepIndex == 11000 -> "complete"
            frame.state[21] == 6.0 -> "150 Hz × 6"
            else -> "no pulse"
        }
        return "LIVE SQUARE · $key · $odor · ${frame.stepIndex} / 11000 ms · $phase\n${frame.castLabel()}"
    }

    // Called when GL pauses. No elapsed background time is charged on the next draw.
    @Synchronized fun pause() {
        publisher?.pause()
        clock = ResearchDisplayClock()
        profile.pause()
    }

    @Synchronized fun timing() = profile.snapshot()

    @Synchronized fun timingLabel(): String {
        val ns = profile.snapshot()
        return java.lang.String.format(java.util.Locale.US,
            "%d frames · total ms · JNI %.1f · verify %.1f · draw %.1f · other %.1f · gaps %.1f",
            ns[0], ns[1]/1e6, ns[2]/1e6, ns[3]/1e6, ns[4]/1e6, ns[5]/1e6)
    }

    @Synchronized override fun close() {
        if (!closed) {
            closed = true
            publisher?.close()
            release()
        }
    }
}
