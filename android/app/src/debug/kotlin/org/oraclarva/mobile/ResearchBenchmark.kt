package org.oraclarva.mobile

import android.app.Activity
import android.app.Instrumentation
import android.os.Build
import android.os.Bundle
import android.os.Debug
import android.os.SystemClock
import java.io.File
import java.security.MessageDigest
import org.json.JSONArray
import org.json.JSONObject

/** Debug only. Run the same JNI and mesh update as the viewer, without GL or vsync. */
class ResearchBenchmark : Instrumentation() {
    private lateinit var options: Bundle

    override fun onCreate(arguments: Bundle?) {
        super.onCreate(arguments)
        options = arguments ?: Bundle()
        start()
    }

    override fun onStart() {
        try {
            val report = measure()
            finish(Activity.RESULT_OK, Bundle().apply { putString("research", report.toString()) })
        } catch (error: Throwable) {
            finish(Activity.RESULT_CANCELED, Bundle().apply { putString("error", error.toString()) })
        }
    }

    private fun memory(): JSONObject {
        val info = Debug.MemoryInfo()
        Debug.getMemoryInfo(info)
        val result = JSONObject().put("pss_kib", info.totalPss)
            .put("native_heap_bytes", Debug.getNativeHeapAllocatedSize())
        File("/proc/self/status").forEachLine {
            if (it.startsWith("VmHWM:") || it.startsWith("VmRSS:")) {
                result.put(it.substringBefore(':') + "_kib", it.substringAfter(':').trim().substringBefore(' ').toLong())
            }
        }
        return result
    }

    private fun sha(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(65536)
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 255) }
    }

    private fun measure(): JSONObject {
        val matched = options.getString("matched", "")
        val square = options.getString("square", "")
        if (square.isNotEmpty()) {
            require(matched.isEmpty() && listOf("indexed", "learning", "parity", "bilateral",
                "sign", "group", "seed").all { options.getString(it, "").isEmpty() })
            val odor = options.getString("odor", "")
            val hashes = SquareProbe.measure(targetContext.filesDir.canonicalFile, square, odor)
            return JSONObject().put("square", square).put("odor", odor).put("ticks", 11000)
                .put("prefix_sha256", hashes[0]).put("trace_sha256", hashes[1]).put("counts_sha256", hashes[2])
        }
        val bilateral = options.getString("bilateral", "0")
        require(bilateral in setOf("0", "1"))
        if (bilateral == "1") {
            require(options.getString("indexed", "0") == "1" && matched.isEmpty())
            require(listOf("learning", "parity", "seed").all { options.getString(it, "0") == "0" })
        }
        if (matched.isNotEmpty()) {
            require(listOf("indexed", "learning", "parity").all { options.getString(it, "0") == "0" })
            val group = options.getString("group", "")
            val seed = options.getString("seed", "0").toInt()
            require(seed in 0..5)
            if (matched == "retention-AB" || matched == "retention-BA") {
                val order = matched.substringAfter("-")
                val hashes = MatchedTraining.retention(targetContext.filesDir.canonicalFile, group, order, seed)
                return JSONObject().put("matched", matched).put("group", group).put("seed", seed)
                    .put("order", order).put("stage_sha256", JSONObject().apply { hashes.forEach { (name, hash) -> put(name, hash) } })
            }
            val digest = MatchedTraining.measure(targetContext.filesDir.canonicalFile, group, matched, seed)
            return JSONObject().put("matched", matched).put("group", group)
                .put("seed", seed).put("km_sha256", digest)
        }
        if (options.getString("indexed", "0") == "1") {
            val odor = options.getString("odor", "")
            val sign = options.getString("sign", "0").toInt()
            require(odor in setOf("A", "B") && sign in setOf(-1, 1))
            val root = targetContext.filesDir.canonicalFile
            val source = File(root, "conditioning98/seed0")
            val group = options.getString("group", "off")
            if (bilateral == "1") {
                require(group in setOf("off", "A+", "B+"))
                val graph = if (group == "off") null else
                    targetContext.assets.open("indexed98/${group.first()}.olb").use { it.readBytes() }
                val value = IndexedProbe.measureLive(source, root, group, graph, odor == "B", sign)
                return JSONObject().put("indexed_bilateral", value.digest)
                    .put("odor_left_max_abs", value.leftMax).put("odor_right_max_abs", value.rightMax)
                    .put("seed", 0).put("ticks", 20000)
                    .put("group", group).put("odor", odor).put("sign", sign)
            }
            if (group != "off") {
                require(group == "A+" || group == "B+")
                val graph = targetContext.assets.open("indexed98/${group.first()}.olb").use { it.readBytes() }
                val value = IndexedProbe.measure(source, root, odor == "B", sign, group, graph)
                return JSONObject().put("indexed_paired", value).put("group", group)
                    .put("odor", odor).put("sign", sign)
            }
            val value = IndexedProbe.measure(source, root, odor == "B", sign)
            return JSONObject().put("indexed_off", value).put("odor", odor).put("sign", sign)
        }
        val warmup = options.getString("warmup_ms", "2000").toInt()
        val duration = options.getString("duration_ms", "10000").toInt()
        val batch = options.getString("batch_ms", "10").toInt()
        require(batch in 1..50 && warmup in 1..60000 && duration in 1..120000)
        require(warmup % batch == 0 && duration % batch == 0 && duration / batch <= 10000)
        val samples = LongArray(duration / batch)
        val directory = File(targetContext.filesDir.canonicalFile, "research98/seed0")
        val mem = JSONObject().put("before_load", memory())
        check(NativeBridge.nativeResearchAvailable()) { "MuJoCo build required" }
        val result = JSONObject().put("schema", 1).put("warmup_ms", warmup)
            .put("specialized_debug", NativeBridge.nativeSpecializedAvailable())
            .put("duration_ms", duration).put("batch_ms", batch).put("memory", mem)
        ResearchOrganism(directory).use { organism ->
            mem.put("loaded", memory())
            repeat(warmup / batch) { organism.advance(batch) }
            mem.put("warm", memory())
            val start = SystemClock.elapsedRealtimeNanos()
            for (i in samples.indices) {
                val before = SystemClock.elapsedRealtimeNanos()
                organism.advance(batch)
                samples[i] = SystemClock.elapsedRealtimeNanos() - before
            }
            val elapsed = SystemClock.elapsedRealtimeNanos() - start
            mem.put("end", memory())
            check(organism.frame.state[1] == (warmup + duration).toDouble())
            result.put("ticks", warmup + duration).put("wall_ns", elapsed)
                .put("latency_ns", JSONArray(samples)).put("final_state", JSONArray(organism.frame.state))
        }
        // Start from a fresh body after all timing and RSS samples.
        if (options.getString("parity", "0") == "1") {
            val check = ResearchParity()
            ResearchOrganism(directory).use { organism ->
                repeat(10000) {
                    organism.advance(1)
                    check.accept(organism.frame.state)
                }
            }
            val hashes = check.finish()
            result.put("parity", JSONObject().put("ticks", 10000)
                .put("xy_sha256", hashes[0]).put("events_sha256", hashes[1]))
        }
        if (options.getString("learning", "0") == "1") {
            check(NativeBridge.nativeSpecializedAvailable()) { "Specialized Debug required" }
            val training = File(targetContext.filesDir.canonicalFile, "conditioning98/seed0")
            ResearchOrganism(training, direction = -1, continuous = true).use { trial ->
                check(trial.bundleHash == "d9cf4eda04e115dedf46e5f01ab5bb7588f4f6b485e6e57a5d5eb242a9e1230b")
                val timing = LearningClock.measure({ SystemClock.elapsedRealtimeNanos() }) { steps ->
                    trial.advance(steps)
                    trial.frame.stepIndex
                }
                val bytes = trial.completedLearningSnapshot { handle ->
                    val active = ResearchLearningParity.actuationActive(handle)
                    result.put("learning_timing", JSONObject(timing.json(active))
                        .put("dense_derivative_active", ResearchLearningParity.denseDerivativeActive(handle)))
                    ResearchLearningParity.snapshot(handle)
                }
                result.put("learning", JSONObject(ResearchLearningParity.summarize(bytes)))
                    .put("learning_snapshot_sha256", ResearchLearningParity.snapshotDigest(bytes))
                    .put("training_manifest_sha256", trial.bundleHash)
            }
        }
        val pkg = targetContext.packageManager.getPackageInfo(targetContext.packageName, 0)
        return result.put("model", Build.MODEL).put("manufacturer", Build.MANUFACTURER)
            .put("fingerprint", Build.FINGERPRINT).put("sdk", Build.VERSION.SDK_INT)
            .put("android", Build.VERSION.RELEASE).put("arch", System.getProperty("os.arch"))
            .put("app_version", pkg.versionName).put("apk_sha256", sha(File(targetContext.applicationInfo.sourceDir)))
            .put("manifest_sha256", sha(File(directory, "manifest.json")))
            .put("mujoco_version", File(directory, "body.params").bufferedReader().use {
                it.readLine().split(" ")[1].toInt()
            })
    }
}
