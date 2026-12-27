package org.oraclarva.mobile

/** Synthetic states only, no library load or simulation. */
fun main(args: Array<String>) {
    checkResearchLifecycle()
    checkIndexedPublication()
    val topology = researchTriangles()
    check(topology.size == 1248 && topology.all { it in 0..209 })
    val fixed = MeshIndices(topology, fixed = true)
    val firstBuffer = fixed.forDraw(topology)
    check(firstBuffer.isDirect && firstBuffer.order() == java.nio.ByteOrder.nativeOrder())
    val expectedIndices = topology.copyOf()
    topology[0] = -1 // A sentinel to detect any repeated CPU copy.
    repeat(120) {
        firstBuffer.position(6)
        val next = fixed.forDraw(topology)
        check(next === firstBuffer && next.position() == 0 && next.remaining() == 1248)
        for (i in expectedIndices.indices) check(next.get(i) == expectedIndices[i])
    }
    check(runCatching { fixed.forDraw(topology.copyOf()) }.isFailure)
    val variable = MeshIndices(expectedIndices, fixed = false)
    check(variable.forDraw(expectedIndices).get(0) == expectedIndices[0])
    expectedIndices[0] = 99
    check(variable.forDraw(expectedIndices).get(0) == 99)
    check(indexedLabel("off") == "learning off")
    for (group in listOf("A+", "B+")) check(indexedLabel(group) == "$group paired")
    check(runCatching { indexedLabel("unknown") }.isFailure)
    val pinned = "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b"
    for (condition in listOf("paired", "learning_off", "fictive_punishment", "unknown")) {
        check(continuousEligible(condition, false, "other") == (condition in setOf("paired", "learning_off")))
        check(continuousEligible(condition, true, pinned) == (condition == "paired"))
        check(!continuousEligible(condition, true, "other"))
    }
    for (path in args) {
        // Python parses manifest JSON. The app reads and hashes the actual files.
        val lines = java.io.File(path).readLines()
        val schema = lines.first().toInt()
        val directory = java.io.File(lines[1])
        if (schema == 3) {
            val bytes = directory.resolve("manifest.json").readBytes()
            check(continuousEligible("paired", true, researchManifestHash(bytes)))
            check(!continuousEligible("paired", true, researchManifestHash(bytes + 32.toByte())))
        }
        val hashes = lines.drop(2).reversed().associate { it.substringBefore(' ') to it.substringAfter(' ') }
        verifyStep98Files(directory, schema, hashes.keys, hashes::getValue)
        val temp = java.nio.file.Files.createTempDirectory("step98-files").toRealPath().toFile()
        try {
            check(directory.copyRecursively(temp, overwrite = true))
            verifyStep98Files(temp, schema, hashes.keys, hashes::getValue)
            val extra = temp.resolve("extra")
            extra.writeText("unexpected")
            fun rejected() = runCatching {
                verifyStep98Files(temp, schema, hashes.keys, hashes::getValue)
            }.exceptionOrNull() is IllegalStateException
            check(rejected())
            check(extra.delete())
            val bridge = temp.resolve("axial.bridge")
            bridge.appendText(" ")
            check(rejected())
            check(bridge.delete())
            java.nio.file.Files.createSymbolicLink(bridge.toPath(), directory.resolve("axial.bridge").toPath())
            check(rejected())
        } finally {
            temp.deleteRecursively()
        }
        for (name in hashes.keys - "training.cfg") {
            val changed = hashes + (name to "0".repeat(64))
            check(runCatching { verifyStep98Model(schema, changed) }.isFailure)
        }
        check(runCatching { verifyStep98Model(schema % 3 + 1, hashes) }.isFailure)
    }
    verifyThoracicDigest("d1d5861dabe29c93256aae83dfa9ffe989ab40a642688b2ef74eea691e84b048")
    // Independently resealed 153-row single-edge graph.
    check(runCatching { verifyThoracicDigest("1be57f740c0d7239b8022d7f22b5f4ea8cacb1459646264f7702a52a6a170a68") }.isFailure)
    // A fresh display must read and validate the initial pose exactly once.
    val display = ResearchDisplayClock()
    val calls = mutableListOf<Int>()
    fun render(ticks: Int, clock: ResearchDisplayClock = display) {
        clock.refresh(ticks) { calls.add(ticks) }
    }
    render(0)
    repeat(120) { render(0) }
    render(1)
    render(1)
    repeat(120) { render(0) }
    render(10)
    repeat(120) { render(0) }
    check(calls == listOf(0, 1, 1, 10))
    val resumed = ResearchDisplayClock()
    check(runCatching { resumed.refresh(0) { error("invalid initial pose") } }.isFailure)
    render(0, resumed)
    render(0, resumed)
    check(calls == listOf(0, 1, 1, 10, 0))
    val clock = ResearchDisplayClock()
    // A long load cannot advance the first live frame or create negative time debt.
    val firstFrameNs = 123_000_000_000L
    check(clock.next(firstFrameNs, false, 38000) == 0)
    check(clock.next(firstFrameNs+500_000, false, 38000) == 0)
    check(clock.next(firstFrameNs+1_000_000, false, 38000) == 1)
    clock.measured(1, 1_000_000)
    check(clock.next(firstFrameNs+18_000_000, false, 37999) == 10)
    check(clock.next(firstFrameNs+25_000_000, true, 37989) == 0)
    check(clock.next(firstFrameNs+25_500_000, false, 37989) == 0)
    check(clock.next(firstFrameNs+26_000_000, false, 37989) == 1)
    clock.measured(1, 1)
    check(clock.next(firstFrameNs+200_000_000, false, 37988) == 50)
    check(clock.next(firstFrameNs+300_000_000, false, 3) == 3)
    check(clock.next(firstFrameNs+400_000_000, false, 0) == 0)
    clock.recordAdvance(0, 300_000_000)
    clock.recordAdvance(1, 10_000_000)
    clock.recordAdvance(3, 11_250_000)
    check(clock.takeTiming() == "JNI max 11.3 ms (>10 ms 1/2) · GL gap max 174.0 ms (>50 ms 2/7)\n")
    check(clock.takeTiming().isEmpty())
    clock.next(firstFrameNs+800_000_000, true, 10)
    clock.next(firstFrameNs+816_000_000, false, 10)
    clock.recordAdvance(2, 2_000_000)
    check(clock.takeTiming() == "JNI max 2.0 ms (>10 ms 0/1) · GL gap max 16.0 ms (>50 ms 0/1)\n")
    // Live JNI output is checked before drawing, independently of saved playback.
    val live = NativeFrame(DoubleArray(69), FloatArray(210*7), IntArray(0))
    live.state[1] = 123.0
    live.state[2] = 123*.001
    for (node in 0..12) {
        val center = 125.123456 + 2500.0*node
        live.state[30+3*node] = center
        for (side in 0..15) {
            val offset = (node*16+side)*7
            live.vertices[offset] = (center + if (side < 8) 77.7 else -77.7).toFloat()
            live.vertices[offset+6] = .5f
        }
    }
    live.vertices[208*7+6] = .5f
    live.vertices[209*7+6] = .5f
    live.verifyResearchFrame(123)
    val bilateral = NativeFrame(live.state.copyOf(71), live.vertices, live.indices)
    bilateral.state[16] = 4.0
    bilateral.state[69] = 3.0
    bilateral.state[70] = 2.0 // one coincident spike
    bilateral.verifyResearchFrame(123)
    check(bilateral.castLabel() == "body cast L/R 3/2 · either 4")
    check(runCatching { live.castLabel() }.isFailure)
    val window = CastWindow()
    check(window.describe(bilateral) == "Cast spikes · 123 ms · L 3 · R 2 · simultaneous 1")
    check(window.describe(bilateral) == "Cast spikes · no new simulation time")
    fun castSample(tick: Int, left: Int, right: Int, either: Int): String {
        bilateral.state[1] = tick.toDouble()
        bilateral.state[16] = either.toDouble()
        bilateral.state[69] = left.toDouble()
        bilateral.state[70] = right.toDouble()
        return window.describe(bilateral)
    }
    check(castSample(130, 5, 2, 6) == "Cast spikes · 7 ms · L 2 · R 0 · simultaneous 0")
    check(castSample(148, 5, 3, 7) == "Cast spikes · 18 ms · L 0 · R 1 · simultaneous 0")
    check(castSample(151, 6, 4, 8) == "Cast spikes · 3 ms · L 1 · R 1 · simultaneous 1")
    check(castSample(152, 6, 4, 8) == "Cast spikes · 1 ms · L 0 · R 0 · simultaneous 0")
    check(castSample(2, 0, 1, 1) == "Cast spikes · 2 ms · L 0 · R 1 · simultaneous 0")
    check(runCatching { window.describe(live) }.isFailure)
    castSample(123, 3, 2, 4)
    for (bad in listOf(0.0, 1.5, 5.0, -1.0)) {
        bilateral.state[69] = bad
        check(runCatching { bilateral.verifyResearchFrame(123) }.isFailure)
    }
    check(runCatching { live.verifyResearchFrame(124) }.isFailure)
    fun rejectVertex(index: Int, value: Float) {
        val saved = live.vertices[index]
        live.vertices[index] = value
        check(runCatching { live.verifyResearchFrame(123) }.isFailure)
        live.vertices[index] = saved
    }
    rejectVertex(7, 999f)
    rejectVertex(6, 2f)
    rejectVertex(13, .25f)
    rejectVertex(1468, Float.NaN)
    live.state[10] = Double.NaN
    check(runCatching { live.verifyResearchFrame(123) }.isFailure)
    // Fresh installs preserve prior defaults. Recreation preserves the requested mode.
    check(ModelSelection.resolve(null, 0, false, false) == ModelSelection.REDUCED)
    check(ModelSelection.resolve(null, 0, false, true) == ModelSelection.UNIFORM)
    check(ModelSelection.resolve(true, 0, false, true) == ModelSelection.REDUCED)
    for (uniform in listOf(false, true)) {
        val saved = ModelSelection.resolve(false, 0, false, uniform)
        check(saved == ModelSelection.UNIFORM && saved.available(uniform, true, false) == uniform)
        for (sign in listOf(-1, 1)) {
            val trained = ModelSelection.resolve(false, sign, false, uniform)
            check(trained == ModelSelection.TRAINING)
            check(!trained.available(uniform, false, true) && trained.available(uniform, true, false))
        }
        val touch = ModelSelection.resolve(false, 0, true, uniform)
        check(touch == ModelSelection.TOUCH && !touch.available(uniform, true, false))
        check(touch.available(uniform, false, true) == uniform)
    }
    val state = DoubleArray(69)
    val first = "a".repeat(64)
    val second = first.dropLast(1) + "b"
    fun text(ms: Int, direction: Int, manifest: String = first): String {
        state[1] = ms.toDouble()
        val before = state.copyOf()
        val value = ContinuousObservation.describe(state, "A+ paired", manifest, direction)
        check(before.contentEquals(state))
        return value
    }
    state[20] = 2.0
    check("Training 1/3 · gap" in text(6000, 1))
    state[20] = 0.0
    state[21] = 9.0
    check("Training 2/3 · odor A + sugar" in text(6001, 1))
    state[17] = .25
    state[18] = .75
    state[25] = 3.0
    state[24] = 283.0
    for (i in 0..12) state[31+3*i] = 3.0
    val start = text(18000, 1)
    check("Frozen probe" in start && "ΔY +0.00" in start && "0.250 / 0.750" in start)
    check("283 weights changed" in start)
    check("Complete" !in text(37999, -1))
    for (i in 0..12) state[31+3*i] = 5.0
    state[23] = 12.0
    check("+Y +2.00 / 12    −Y …" in text(38000, 1))
    for (i in 0..12) state[31+3*i] = -4.0
    state[23] = 9.0
    check("+Y +2.00 / 12    −Y -7.00 / 9" in text(38000, -1))
    check("+Y …    −Y -7.00 / 9" in text(38000, -1, second))
}

private fun checkResearchLifecycle() {
    class Handle : java.io.Closeable {
        var owner = Thread.currentThread()
        var closed = 0
        var tick = 0
        fun adopt() { owner = Thread.currentThread() }
        override fun close() {
            check(owner === Thread.currentThread() && closed == 0)
            closed++
        }
    }
    val worker = java.util.concurrent.Executors.newSingleThreadExecutor()
    try {
        val life = ResearchLifecycle()
        val delivery = ResearchDelivery<Handle> { it.adopt() }
        var live: Handle? = null
        var clock = ResearchDisplayClock()
        fun frame(now: Long) = life.frame { reset ->
            if (reset) {
                live?.adopt()
                clock = ResearchDisplayClock()
            }
            val h = live ?: checkNotNull(delivery.poll()).also { live = it }
            check(h.owner === Thread.currentThread() && h.closed == 0)
            h.tick += clock.next(now, false, 38000-h.tick)
        }
        life.pause()
        val original = worker.submit<Handle> {
            val h = Handle()
            delivery.load { h }
            h
        }.get()
        life.frame { error("paused loader was polled") }
        life.resume()
        frame(0L)
        frame(1_000_000L)
        check(live === original && original.tick == 1)
        repeat(3) { i ->
            life.pause()
            life.frame { error("advanced while paused") }
            life.resume()
            worker.submit {
                if (i == 1) life.surface { original.adopt() }
                val now = (i+1)*100_000_000_000L
                frame(now)
                check(original.tick == i+1)
                frame(now+1_000_000L)
            }.get()
        }
        check(original.tick == 4)
        life.pause()
        life.destroy { original.adopt(); original.close(); delivery.close() }
        life.destroy { error("double release") }
        life.resume()
        life.surface { error("created after destruction") }
        life.frame { error("rendered after destruction") }
        check(original.closed == 1)

        // Destruction waits for an in-flight frame, then runs on the caller
        // without relying on a resumed GL queue.
        val busy = ResearchLifecycle()
        val access = java.util.concurrent.CountDownLatch(1)
        val stop = java.util.concurrent.CountDownLatch(1)
        val racing = Handle()
        val drawing = worker.submit {
            busy.frame {
                racing.adopt()
                access.countDown()
                check(stop.await(5, java.util.concurrent.TimeUnit.SECONDS))
                check(racing.closed == 0)
                racing.tick++
            }
        }
        check(access.await(5, java.util.concurrent.TimeUnit.SECONDS))
        stop.countDown()
        busy.destroy {
            check(racing.tick == 1)
            racing.adopt()
            racing.close()
        }
        drawing.get()
        check(racing.closed == 1)

        val cancelled = ResearchDelivery<Handle> { it.adopt() }
        cancelled.close()
        var started = false
        cancelled.load { started = true; Handle() }
        check(!started)
        val ready = ResearchDelivery<Handle> { it.adopt() }
        val unused = worker.submit<Handle> {
            val h = Handle()
            ready.load { h }
            h
        }.get()
        ready.close()
        ready.close()
        check(unused.closed == 1 && ready.poll() == null)

        val pending = ResearchDelivery<Handle> { it.adopt() }
        val entered = java.util.concurrent.CountDownLatch(1)
        val finish = java.util.concurrent.CountDownLatch(1)
        val task = worker.submit<Handle> {
            val h = Handle()
            pending.load { entered.countDown(); finish.await(); h }
            h
        }
        check(entered.await(5, java.util.concurrent.TimeUnit.SECONDS))
        pending.close()
        finish.countDown()
        check(task.get().closed == 1 && pending.poll() == null)
    } finally {
        worker.shutdownNow()
    }
}

private fun checkIndexedPublication() {
    val shown = NativeFrame(DoubleArray(71), FloatArray(1470), researchTriangles())
    val arrived = java.util.concurrent.CountDownLatch(1)
    var reads = 0
    val publisher = IndexedPublisher(shown) { steps, frame ->
        val tick = frame.stepIndex + steps
        frame.state[1] = tick.toDouble()
        frame.state[2] = tick*.001
        frame.state[30] = tick.toDouble()
        for (side in 0..15) frame.vertices[side*7] = tick.toFloat()
        reads++
        if (tick >= 5) arrived.countDown()
    }
    publisher.read(false)
    check(shown.stepIndex == 0)
    check(arrived.await(2, java.util.concurrent.TimeUnit.SECONDS))
    publisher.read(true)
    val frozen = shown.stepIndex
    check(frozen >= 5 && frozen%5 == 0)
    shown.verifyResearchFrame(frozen)
    val before = reads
    publisher.read(true)
    check(reads == before && shown.stepIndex == frozen)
    publisher.read(false)
    val end = System.nanoTime()+2_000_000_000L
    while (shown.stepIndex == frozen && System.nanoTime() < end) {
        Thread.sleep(1)
        publisher.read(false)
    }
    check(shown.stepIndex > frozen)
    shown.verifyResearchFrame(shown.stepIndex)
    publisher.close()
    publisher.close()
    check(runCatching { publisher.read(false) }.isFailure)
}
