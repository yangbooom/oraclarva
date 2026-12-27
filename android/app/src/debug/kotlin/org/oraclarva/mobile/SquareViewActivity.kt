package org.oraclarva.mobile

import android.app.Activity
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** Optional Debug launcher. External intents cannot supply graphs, paths or stimulus IDs. */
class SquareViewActivity : Activity() {
    private var surface: GLSurfaceView? = null
    private val lifecycle = ResearchLifecycle()
    private val delivery = ResearchDelivery<SquareFrames> {}
    private var frames: SquareFrames? = null

    private fun label(value: String) = TextView(this).apply {
        setTextColor(0xffddf2ed.toInt())
        setBackgroundColor(0xcc081518.toInt())
        setPadding(24, 16, 24, 16)
        textSize = 16f
        text = value
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val choices = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        choices.addView(label("Live square · seed 0 · AB · sugar A+ · frozen graph\n11 s · uniform field · pulse 1–3 s"))
        val archive = java.io.File(filesDir,"square98-v1.zip")
        if (!archive.isFile) {
            choices.addView(label("Missing private file · files/square98-v1.zip\nStage the verified Debug archive, then reopen Square."))
            setContentView(choices)
            return
        }
        for (odor in listOf("A","B","blank")) {
            val action = if (odor == "blank") "No pulse" else "Odor $odor · 150 Hz"
            choices.addView(label(action).apply { setOnClickListener { if (surface == null) startTrial(odor) } })
        }
        setContentView(choices)
    }

    private fun startTrial(odor: String) {
        val root = filesDir.canonicalFile
        val title = "Seed 0 · AB · sugar A+ · frozen graph · Back to exit"
        val status = label("$title\nChecking square98-v1.zip…")
        val scene = OraclarvaRenderer(this, "", "", root, 0, false, false, false, {})
        val view = GLSurfaceView(this)
        surface = view
        view.setEGLContextClientVersion(3)
        view.setRenderer(object : GLSurfaceView.Renderer {
            private var failed = false
            private var last = -100
            override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) = lifecycle.surface {
                scene.prepareScene()
            }
            override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) =
                scene.onSurfaceChanged(gl,width,height)
            override fun onDrawFrame(gl: GL10?) = lifecycle.frame { reset ->
                if (failed) return@frame
                try {
                    val current = frames ?: delivery.poll()?.also { frames = it }
                    if (current == null) {
                        scene.drawExternalFrame(null)
                        return@frame
                    }
                    if (reset) current.pause()
                    var finalMessage: String? = null
                    current.display(System.nanoTime()) { frame ->
                        scene.drawExternalFrame(frame)
                        val tick = frame.stepIndex
                        if (tick-last >= 100 || tick == 11000 && last != tick) {
                            last = tick
                            val spikes = (10..15).joinToString("/") { frame.state[it].toLong().toString() }
                            val message = "$title\n${current.status()} · A1–6 $spikes"
                            if (tick == 11000) finalMessage = message
                            else runOnUiThread { status.text = message }
                        }
                    }
                    finalMessage?.let { message ->
                        val summary = message + "\n" + current.timingLabel()
                        runOnUiThread { status.text = summary }
                    }
                } catch (error: Exception) {
                    failed = true
                    frames?.close()
                    runOnUiThread { status.text = "Square stopped · check archive and Debug build" }
                }
            }
        })
        val panel = FrameLayout(this)
        panel.addView(view)
        panel.addView(status,FrameLayout.LayoutParams(-2,-2))
        setContentView(panel)
        Thread({
            delivery.load {
                try { SquareFrames.open(root,"0-0-0-0",odor) }
                catch (error: LinkageError) { throw IllegalStateException("Square JNI unavailable",error) }
            }
        }, "square-loader").start()
    }

    override fun onPause() {
        lifecycle.pause()
        surface?.onPause()
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        lifecycle.resume()
        surface?.onResume()
    }

    override fun onDestroy() {
        lifecycle.destroy {
            delivery.close()
            frames?.close()
            frames = null
        }
        super.onDestroy()
    }
}
