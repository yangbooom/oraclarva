package org.oraclarva.mobile

import android.app.Activity
import android.os.Bundle
import android.widget.FrameLayout
import android.widget.TextView
import java.io.File

/** Debug only. A frozen trained or original graph drives a fresh physical body on the GL thread. */
class IndexedLiveActivity : Activity() {
    private var surface: OraclarvaSurfaceView? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val condition = intent.getStringExtra("group")
        val odor = intent.getStringExtra("odor")
        val sign = intent.getIntExtra("sign", 0)
        if ((condition != "A+" && condition != "B+" && condition != "off") || (odor != "A" && odor != "B") ||
            (sign != 1 && sign != -1)) {
            finish()
            return
        }
        val async = intent.getIntExtra("async", 0) == 1
        val backend = object : IndexedBackend {
            override val asynchronous = async
            override val group: String = condition
            override fun create(source: File, odorB: Boolean, direction: Int): Long {
                val graph = if (group == "off") null else assets.open("indexed98/${group.first()}.olb").use { it.readBytes() }
                return try {
                    IndexedProbe.openVerified(source, cacheDir, group, graph, odorB, direction)
                } catch (error: LinkageError) {
                    throw IllegalStateException("Indexed Debug library unavailable", error)
                }
            }
            override fun advance(handle: Long, steps: Int, state: DoubleArray, mesh: FloatArray) =
                IndexedProbe.liveAdvance(handle, steps, state, mesh)
            override fun destroy(handle: Long) = IndexedProbe.liveClose(handle)
        }
        val root = FrameLayout(this)
        val label = TextView(this).apply {
            setTextColor(0xffddf2ed.toInt())
            setBackgroundColor(0xcc081518.toInt())
            setPadding(20, 12, 20, 12)
            textSize = 12f
        }
        val title = "LIVE INDEXED · seed 0 · ${indexedLabel(condition)} · odor $odor " +
            (if (sign == 1) "+Y" else "−Y") + " · 20 s · " +
            (if (async) "Async physics" else "Display thread") + " · Back to exit"
        label.text = title
        val view = OraclarvaSurfaceView(this, "", "", File(filesDir.canonicalFile, "conditioning98/seed0"),
            sign, odor == "B", false, false, { status -> runOnUiThread { label.text = "$title\n$status" } },
            { _, _ -> }, backend)
        surface = view
        root.addView(view)
        root.addView(label, FrameLayout.LayoutParams(-2, -2))
        setContentView(root)
    }

    override fun onDestroy() {
        surface?.destroyResearch()
        surface = null
        super.onDestroy()
    }

    override fun onResume() { super.onResume(); surface?.onResume() }
    override fun onPause() { surface?.onPause(); super.onPause() }
}
