package org.oraclarva.mobile

/** Synthetic display clock and frame contract only. No native model construction. */
fun main() {
    val timing = SquareTiming()
    timing.record(10, 3, 5, 22, 27)
    timing.record(37, 0, 0, 38, 41)
    check(timing.snapshot().contentEquals(longArrayOf(2,3,5,8,5,10)))
    timing.pause()
    timing.record(1_000_000, 4, 1, 1_000_006, 1_000_007)
    check(timing.snapshot().contentEquals(longArrayOf(3,7,6,9,6,10)))
    check(runCatching { timing.record(1_000_006,0,0,1_000_007,1_000_008) }.isFailure)
    var closes = 0
    var reads = 0
    var tick = 0
    val frames = SquareFrames("0-0-0-0","B", { n, state, _ ->
        check(n in 0..50)
        tick += n
        reads++
        state[1] = tick.toDouble()
        state[2] = tick*.001
        state[17] = .5
        state[18] = .5
        state[20] = 1.0
        state[21] = if (tick in 1001..3000) 6.0 else 0.0
    }, { closes++ })
    var now = 0L
    fun show() {
        frames.display(now) { frame ->
            check(frame.stepIndex == tick && frame.indices.size == 1248)
        }
    }
    show()
    check(tick == 0 && reads == 1)
    frames.pause()
    now += 5000000000
    show()
    check(tick == 0)
    for (i in 1..11000) {
        now += 1000000
        show()
        check(tick == i)
        if (i in listOf(1000,1001,3000,3001))
            check(("150 Hz" in frames.status()) == (i in 1001..3000))
    }
    val finalTiming = frames.timing()
    check(finalTiming[0] == 11002L && "JNI" in frames.timingLabel())
    val finalReads = reads
    now += 5000000000
    show()
    check(frames.timing().contentEquals(finalTiming))
    check(reads == finalReads && "complete" in frames.status())
    frames.close()
    frames.close()
    check(closes == 1 && runCatching { show() }.isFailure)
    val bad = SquareFrames("1-5-1-3","blank", { _, state, _ ->
        state[17] = .5; state[18] = .5; state[20] = 2.0; state[21] = 6.0
    }, { closes++ })
    check(runCatching { bad.display(0) {} }.isFailure)
    check(closes == 2)

    // Synthetic async SquarePublisher lifecycle: init, pause/resume, close, failure propagation.
    var asyncTick = 0
    var asyncCloses = 0
    val firstBatch = java.util.concurrent.CountDownLatch(1)
    val asyncFrames = SquareFrames("0-0-0-0", "A", { n, state, _ ->
        check(n in 0..50)
        asyncTick += n
        state[1] = asyncTick.toDouble()
        state[2] = asyncTick * .001
        state[17] = .5
        state[18] = .5
        state[20] = 0.0
        state[21] = if (asyncTick in 1001..3000) 6.0 else 0.0
        if (asyncTick >= 5) firstBatch.countDown()
    }, { asyncCloses++ }, asynchronous = true)
    var seenTick = -1
    asyncFrames.display(0) { frame -> seenTick = frame.stepIndex }
    check(seenTick == 0)
    check(firstBatch.await(2, java.util.concurrent.TimeUnit.SECONDS))
    asyncFrames.pause()
    asyncFrames.display(0) { frame -> seenTick = frame.stepIndex }
    val frozen = seenTick
    check(frozen >= 5 && frozen % 5 == 0)
    val endNs = System.nanoTime() + 2_000_000_000L
    while (seenTick == frozen && System.nanoTime() < endNs) {
        Thread.sleep(2)
        asyncFrames.display(System.nanoTime()) { frame ->
            check(frame.stepIndex >= seenTick)
            seenTick = frame.stepIndex
        }
    }
    check(seenTick > frozen && asyncFrames.timing()[0] >= 2L)
    asyncFrames.close()
    asyncFrames.close()
    check(asyncCloses == 1 && runCatching { asyncFrames.display(0) {} }.isFailure)

    var failCloses = 0
    val failingAsync = SquareFrames("0-0-0-0", "A", { n, state, _ ->
        if (n > 0) error("synthetic worker failure")
        state[17] = .5; state[18] = .5; state[20] = 0.0
    }, { failCloses++ }, asynchronous = true)
    failingAsync.display(0) {}
    val failDeadline = System.nanoTime() + 2_000_000_000L
    var caught = false
    while (!caught && System.nanoTime() < failDeadline) {
        Thread.sleep(2)
        if (runCatching { failingAsync.display(System.nanoTime()) {} }.isFailure) caught = true
    }
    check(caught && failCloses == 1)
}
