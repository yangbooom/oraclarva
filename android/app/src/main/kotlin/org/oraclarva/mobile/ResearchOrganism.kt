package org.oraclarva.mobile

import java.io.Closeable
import java.io.File
import java.security.MessageDigest
import org.json.JSONObject

private const val PAIRED_DUAL_MANIFEST = "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b"

internal fun researchManifestHash(contents: ByteArray): String =
    MessageDigest.getInstance("SHA-256").digest(contents).joinToString("") {
        "%02x".format(it.toInt() and 255)
    }

internal fun indexedLabel(group: String): String = when (group) {
    "A+", "B+" -> "$group paired"
    "off" -> "learning off"
    else -> throw IllegalArgumentException("Unknown indexed group")
}

internal fun continuousEligible(condition: String, specialized: Boolean, hash: String): Boolean =
    if (specialized) condition == "paired" && hash == PAIRED_DUAL_MANIFEST
    else condition == "paired" || condition == "learning_off"

// A locally recomputed manifest must not turn a deduplicated graph into Step 98.
internal fun verifyThoracicDigest(digest: String) {
    check(digest == "d1d5861dabe29c93256aae83dfa9ffe989ab40a642688b2ef74eea691e84b048") {
        "Unexpected Step 98 thoracic.lif"
    }
}

// Same sorted, newline-terminated SHA-256 list as android_research_archive.py.
// The group-specific training protocol is verified separately below.
internal fun verifyStep98Model(schema: Int, hashes: Map<String, String>) {
    val expected = when (schema) {
        1 -> "f083d615848b5f27852424e78e6b9fd630da34f4376549c417d48066bc5145b5"
        2 -> "82257e3a087789d41ee732350f76d7991e4a7e29362f99284619d4d3e5d4cf32"
        3 -> "7b7473c44c32ba166797261bd02c26605b2466d299251a9be948072fc2cd03ab"
        else -> error("Unknown Step 98 schema")
    }
    val model = (hashes - "training.cfg").toSortedMap().entries.joinToString("") {
        "${it.key} ${it.value}\n"
    }
    val digest = MessageDigest.getInstance("SHA-256").digest(model.toByteArray(Charsets.US_ASCII))
        .joinToString("") { "%02x".format(it.toInt() and 255) }
    check(digest == expected) { "Unexpected Step 98 seed 0 model or odor channels" }
}

internal fun verifyStep98Files(directory: File, schema: Int, required: Set<String>, expected: (String) -> String) {
    check(directory.list()?.toSet() == required + "manifest.json")
    val sha = MessageDigest.getInstance("SHA-256")
    val hashes = mutableMapOf<String, String>()
    val buffer = ByteArray(65536)
    for (name in required) {
        val file = File(directory, name)
        check(file.isFile && file.canonicalFile == file && file.length() in 1L..16777216L)
        file.inputStream().use { input ->
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                sha.update(buffer, 0, count)
            }
        }
        val hash = sha.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        check(expected(name) == hash) { "Digest mismatch for $name" }
        hashes[name] = hash
        if (name == "thoracic.lif") verifyThoracicDigest(hash)
    }
    verifyStep98Model(schema, hashes)
}

/** Only the indexed Debug activity supplies this separate JNI handle owner. */
internal interface IndexedBackend {
    val group: String
    val asynchronous: Boolean get() = false
    fun create(source: File, odorB: Boolean, direction: Int): Long
    fun advance(handle: Long, steps: Int, state: DoubleArray, mesh: FloatArray)
    fun destroy(handle: Long)
}

/** Step 98. A completed training job transfers its handle once to the GL thread. */
internal class ResearchOrganism(directory: File, direction: Int = 0, odorB: Boolean = false, headTouch: Boolean = false, continuous: Boolean = false, private val indexed: IndexedBackend? = null, displayCast: Boolean = false) : Closeable {
    private var owner = Thread.currentThread()
    val frame = NativeFrame(DoubleArray(if (displayCast) 71 else 69), FloatArray(210 * 7), researchTriangles())
    private var handle = 0L
    val publisher = indexed?.takeIf { it.asynchronous }?.let { backend ->
        IndexedPublisher(frame) { steps, target ->
            backend.advance(handle, steps, target.state, target.vertices)
        }
    }

    val protocol: String
    val specialized: Boolean
    var bundleHash = ""
        private set

    init {
        require(direction in -1..1)
        specialized = NativeBridge.nativeSpecializedAvailable() &&
            (continuous || (direction == 0 && !headTouch))
        val verified = verify(directory, direction != 0, odorB, continuous)
        if (specialized && !continuous) {
            val expected = "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f"
            check(bundleHash == expected) { "Specialized debug physics requires its validated bundle" }
        }
        if (indexed != null) {
            check(!continuous && !headTouch && direction != 0 && indexed.group in setOf("A+", "B+", "off"))
            check(bundleHash == PAIRED_DUAL_MANIFEST)
        }
        protocol = if (indexed != null) "Indexed · ${indexedLabel(indexed.group)} · frozen"
            else if (specialized) "$verified · experimental physics" else verified
        handle = if (indexed != null) indexed.create(directory, odorB, direction)
        else if (continuous) {
            check(direction != 0 && !odorB && !headTouch)
            NativeBridge.nativeResearchCreateContinuous(directory.absolutePath, direction)
        } else if (headTouch) {
            check(direction == 0 && !odorB)
            check(bundleHash == "edd3db2dc2dffe42ed4b3cb6244d2a65c8987eb505223dfd6ad8e6e1d52dee1f")
            val sidecar = File(directory.parentFile!!.parentFile, "touch98/seed0/touch.cfg")
            check(sidecar.canonicalFile == sidecar && sidecar.isFile && sidecar.length() in 1L..1024L)
            val bytes = sidecar.readBytes()
            val digest = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") {
                "%02x".format(it.toInt() and 255)
            }
            check(digest == "429fae965583c14d752fee62c93cc360eb72d1922a63e0bdff68d4d04d5d5cb7")
            NativeBridge.nativeResearchCreateTouch(directory.absolutePath, bytes)
        } else if (direction == 0) NativeBridge.nativeResearchCreate(directory.absolutePath)
        else NativeBridge.nativeResearchCreateConditioned(directory.absolutePath, direction, odorB)
        check(handle != 0L)
    }

    fun advance(steps: Int) {
        check(Thread.currentThread() === owner && handle != 0L)
        check(publisher == null)
        if (indexed != null) indexed.advance(handle, steps, frame.state, frame.vertices)
        else NativeBridge.nativeResearchAdvance(handle, steps, frame.state, frame.vertices)
    }

    override fun close() {
        check(Thread.currentThread() === owner)
        if (handle != 0L) {
            publisher?.close()
            if (indexed != null) indexed.destroy(handle) else NativeBridge.nativeResearchDestroy(handle)
        }
        handle = 0L
    }

    // Only the debug instrument supplies a reader. The handle stays on its owner thread.
    internal fun completedLearningSnapshot(read: (Long) -> ByteArray): ByteArray {
        check(specialized && Thread.currentThread() === owner && handle != 0L)
        check(frame.stepIndex == 38000)
        return read(handle)
    }

    internal fun adopt() {
        owner = Thread.currentThread()
    }

    private fun verify(directory: File, training: Boolean, odorB: Boolean, continuous: Boolean): String {
        val base = setOf(
            "axial", "axial.bridge", "axial.feedback", "body.params", "body.xml",
            "brain.olb", "brain.orn", "cast", "cast.hold", "cast.steer", "muscles.map", "thoracic.lif",
        ).let { if (training) it + "training.cfg" else it }
        check(directory.canonicalFile == directory.absoluteFile)
        val manifest = File(directory, "manifest.json")
        check(manifest.canonicalFile == manifest && manifest.length() in 1L..65536L)
        val contents = manifest.readBytes()
        bundleHash = researchManifestHash(contents)
        val spec = JSONObject(String(contents, Charsets.UTF_8))
        val schema = spec.getInt("schema")
        check(if (training) schema == 2 || schema == 3 else schema == 1)
        check(!odorB || schema == 3)
        val required = if (schema == 3) base + "brain_b.orn" else base
        check(spec.getString("status") == "experimental")
        check(spec.getInt("seed") == 0)
        check(spec.getString("reference") == "8bdd7f6bf0517a9a3d26198cf1373cabcf1be14b79d1c713ff41c3265673a2a8")
        check(spec.getString("fit") == "e2e6a1d5bfa67529fd2a51561fb01141d22a071ed5ae662afb22f5f8a1954779")
        val files = spec.getJSONObject("files")
        check(files.length() == required.size)
        verifyStep98Files(directory, schema, required) { files.getString(it) }
        if (!training) return "Uniform odor"
        val group = spec.getString("group")
        val condition = spec.getString("training")
        if (continuous) check(continuousEligible(condition, specialized, bundleHash)) {
            "Unsupported continuous protocol or specialized bundle"
        }
        check(group in setOf("A+", "B+"))
        check(condition in setOf("paired", "learning_off", "fictive_punishment"))
        val header = File(directory, "training.cfg").bufferedReader().use { it.readLine() }
        check(header == "OLTRAIN1 3066 0 $group $condition 0.002 8")
        return "$group · ${condition.replace('_', ' ')}"
    }
}

// The research mesh has fixed connectivity. JNI updates positions and colors only.
// The reduced model still supplies its own indices on every read.
internal class MeshIndices(private val source: IntArray, private val fixed: Boolean) {
    private val buffer = java.nio.ByteBuffer.allocateDirect(source.size * Int.SIZE_BYTES)
        .order(java.nio.ByteOrder.nativeOrder()).asIntBuffer()

    init {
        if (fixed) buffer.put(source)
    }

    fun forDraw(indices: IntArray): java.nio.IntBuffer {
        check(indices === source)
        buffer.clear()
        if (!fixed) buffer.put(indices)
        buffer.position(0)
        return buffer
    }
}

internal fun researchTriangles(): IntArray {
    // Native output has 13 rings, 16 elliptical samples each and two end caps.
    val indices = IntArray((12 * 16 * 2 + 2 * 16) * 3)
    var cursor = 0
    fun triangle(a: Int, b: Int, c: Int) {
        indices[cursor++] = a
        indices[cursor++] = b
        indices[cursor++] = c
    }
    for (side in 0 until 16) {
        val next = (side + 1) % 16
        for (node in 0 until 12) {
            val a = node * 16 + side
            val b = node * 16 + next
            triangle(a, b, a + 16)
            triangle(b, b + 16, a + 16)
        }
        triangle(208, next, side)
        triangle(209, 192 + side, 192 + next)
    }
    return indices
}

// A paused Activity retains its pending result. Only cancellation discards it.
// The worker never needs the render lock, even if training ends during destruction.
internal class ResearchLoad(directory: File, direction: Int, odorB: Boolean, continuous: Boolean, indexed: IndexedBackend? = null) : Closeable {
    private val delivery = ResearchDelivery<ResearchOrganism> { it.adopt() }

    init {
        worker.execute {
            delivery.load {
                ResearchOrganism(directory, direction, odorB, continuous = continuous, indexed = indexed, displayCast = true)
            }
        }
    }

    fun poll() = delivery.poll()
    override fun close() = delivery.close()

    private companion object {
        val worker = java.util.concurrent.Executors.newSingleThreadExecutor()
    }
}

/** Anatomical cast neuron counts. Camera coordinates and turn direction are independent. */
internal fun NativeFrame.castLabel(): String {
    check(state.size == 71)
    return "body cast L/R ${state[69].toLong()}/${state[70].toLong()} · either ${state[16].toLong()}"
}

/** Differences of cumulative 1 ms event counters between telemetry updates. */
internal class CastWindow {
    private var tick = 0
    private var left = 0L
    private var right = 0L
    private var either = 0L

    fun describe(frame: NativeFrame): String {
        val state = frame.state
        check(state.size == 71)
        val restart = frame.stepIndex < tick
        val elapsed = frame.stepIndex - if (restart) 0 else tick
        val l = state[69].toLong() - if (restart) 0L else left
        val r = state[70].toLong() - if (restart) 0L else right
        val union = state[16].toLong() - if (restart) 0L else either
        tick = frame.stepIndex
        left = state[69].toLong()
        right = state[70].toLong()
        either = state[16].toLong()
        if (elapsed == 0) return "Cast spikes · no new simulation time"
        return "Cast spikes · $elapsed ms · L $l · R $r · simultaneous ${l+r-union}"
    }
}

/** Check only live GL frames. State positions and mesh coordinates are both in µm. */
internal fun NativeFrame.verifyResearchFrame(expectedTick: Int) {
    check((state.size == 69 || state.size == 71) && vertices.size == 210 * 7)
    if (state.size == 71) {
        val union = state[16]
        val left = state[69]
        val right = state[70]
        check(union in 0.0..expectedTick.toDouble() && union % 1.0 == 0.0)
        check(left in 0.0..union && right in 0.0..union && left + right >= union)
        check(left % 1.0 == 0.0 && right % 1.0 == 0.0)
    }
    check(state[1] == expectedTick.toDouble() && state[2] == expectedTick * .001)
    check(state.all { it.isFinite() } && vertices.all { it.isFinite() })
    for (node in 0..12) {
        val base = node * 16 * 7
        val activation = vertices[base+6]
        check(activation in 0f..1f)
        for (side in 1..15) check(vertices[base+side*7+6] == activation)
        for (axis in 0..2) {
            var sum = 0.0
            var scale = 1f
            for (side in 0..15) {
                val v = vertices[base+side*7+axis]
                sum += v
                scale = maxOf(scale, kotlin.math.abs(v))
            }
            // A symmetric ring has the native center. Allow its float32 vertex rounding.
            check(kotlin.math.abs(sum/16 - state[30+3*node+axis]) <= 2.0*Math.ulp(scale))
        }
    }
    check(vertices[208*7+6] == vertices[6] && vertices[209*7+6] == vertices[12*16*7+6])
}

/** GL pacing only. Start on the first available frame, never on the loader's clock. */
internal class ResearchDisplayClock {
    private var hasVerifiedFrame = false

    // Frame arrays belong to the GL thread. Reuse only after a successful read
    // and validation. A new surface or resumed Activity gets a fresh clock.
    inline fun refresh(ticks: Int, readAndVerify: () -> Unit) {
        if (ticks == 0 && hasVerifiedFrame) return
        readAndVerify()
        hasVerifiedFrame = true
    }

    private var started = false
    private var lastNs = 0L
    private var remainderNs = 0L
    private var budget = 1
    private var frameGaps = 0
    private var gapsAboveCap = 0
    private var maxFrameGapNs = 0L
    private var maxAdvanceNs = 0L
    private var advances = 0
    private var overBudget = 0

    fun recordAdvance(ticks: Int, durationNs: Long) {
        if (ticks <= 0) return
        maxAdvanceNs = maxOf(maxAdvanceNs, durationNs)
        advances++
        if (durationNs > 10_000_000L) overBudget++
    }

    fun takeTiming(): String {
        val result = if (advances == 0) "" else String.format(
            java.util.Locale.US, "JNI max %.1f ms (>10 ms %d/%d) · GL gap max %.1f ms (>50 ms %d/%d)\n",
            maxAdvanceNs / 1e6, overBudget, advances, maxFrameGapNs / 1e6, gapsAboveCap, frameGaps,
        )
        frameGaps = 0
        gapsAboveCap = 0
        maxFrameGapNs = 0L
        maxAdvanceNs = 0L
        advances = 0
        overBudget = 0
        return result
    }

    fun next(now: Long, paused: Boolean, remaining: Int): Int {
        val previous = lastNs
        lastNs = now
        if (!started || paused || remaining <= 0) {
            started = true
            remainderNs = 0L
            return 0
        }
        // Report raw GL callback spacing before the catch-up cap.
        frameGaps++
        if (now - previous > 50_000_000L) gapsAboveCap++
        maxFrameGapNs = maxOf(maxFrameGapNs, now - previous)
        val elapsed = (now - previous).coerceIn(0L, 50_000_000L)
        val available = elapsed + remainderNs
        val ticks = minOf((available / 1_000_000L).toInt(), budget, remaining)
        remainderNs = minOf(1_000_000L, available - ticks * 1_000_000L)
        return ticks
    }

    fun measured(ticks: Int, elapsedNs: Long) {
        if (ticks > 0) budget = (ticks * 10_000_000L / elapsedNs.coerceAtLeast(1L))
            .coerceIn(1L, 50L).toInt()
    }
}

/** Serialize native ownership transfers, including destruction after the GL queue stops. */
internal class ResearchLifecycle {
    private var paused = false
    private var closed = false
    private var resetTime = true

    @Synchronized fun pause() { paused = true }
    @Synchronized fun resume() {
        if (paused) resetTime = true
        paused = false
    }

    @Synchronized fun surface(prepare: () -> Unit) {
        if (closed) return
        prepare()
        resetTime = true
    }

    @Synchronized fun frame(render: (Boolean) -> Unit) {
        if (closed || paused) return
        val reset = resetTime
        resetTime = false
        render(reset)
    }

    @Synchronized fun destroy(release: () -> Unit) {
        if (closed) return
        closed = true
        release()
    }
}

/** A successfully constructed handle belongs to the worker until polled or cancelled. */
internal class ResearchDelivery<T : Closeable>(private val adopt: (T) -> Unit) : Closeable {
    private var cancelled = false
    private var ready: Result<T>? = null

    fun load(create: () -> T) {
        if (synchronized(this) { cancelled }) return
        val result = runCatching(create)
        synchronized(this) {
            if (cancelled) result.getOrNull()?.close() else ready = result
        }
    }

    @Synchronized fun poll(): T? {
        val result = ready ?: return null
        ready = null
        return result.getOrThrow().also(adopt)
    }

    @Synchronized override fun close() {
        cancelled = true
        val value = ready?.getOrNull()
        ready = null
        value?.also(adopt)?.close()
    }
}

/** Indexed Debug only. The worker owns advancement. GL reads a verified copy. */
internal class IndexedPublisher(
    private val frame: NativeFrame,
    private val advance: (Int, NativeFrame) -> Unit,
) : Closeable {
    private fun blank() = NativeFrame(DoubleArray(71), FloatArray(210*7), frame.indices)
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
            while (!stopping && working.stepIndex < 20000) {
                val next = minOf(20000, working.stepIndex+5)
                // Compute one private batch while the previous pose is displayed.
                // Never publish early. If paused mid-batch, finish this deadline
                // before handing back the worker (at most 5 ms of pacing wait).
                val deadline = start + (next-initial)*1_000_000L
                advance(next-working.stepIndex, working)
                working.verifyResearchFrame(next)
                while (true) {
                    val wait = deadline-System.nanoTime()
                    if (wait <= 0) break
                    java.util.concurrent.locks.LockSupport.parkNanos(wait)
                }
                synchronized(lock) { copy(working, latest) }
            }
        } catch (error: Throwable) {
            failed = error
        }
    }

    // All lifecycle operations are serialized independently of the publication lock.
    @Synchronized fun read(paused: Boolean) {
        check(!closed)
        if (paused) pause()
        if (!initialized) {
            advance(0, working)
            working.verifyResearchFrame(0)
            copy(working, latest)
            initialized = true
        }
        failed?.let { throw IllegalStateException("Indexed worker failed", it) }
        synchronized(lock) { copy(latest, frame) }
        if (!paused && worker == null && frame.stepIndex < 20000) {
            stopping = false
            worker = Thread({ produce() }, "indexed-physics").also { it.start() }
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
