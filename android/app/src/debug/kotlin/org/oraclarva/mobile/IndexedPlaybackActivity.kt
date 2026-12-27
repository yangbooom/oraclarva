package org.oraclarva.mobile

import android.app.Activity
import android.graphics.Canvas
import android.graphics.Paint
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import java.util.Locale

/** Debug-only replay. There is no native handle or training in this activity. */
class IndexedPlaybackActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val playback = runCatching { assets.open("indexed98.bin").use { IndexedPlayback(it.readBytes()) } }
            .getOrElse { finish(); return }
        setContentView(object : View(this) {
            private val ink = Paint(Paint.ANTI_ALIAS_FLAG)
            private val names = arrayOf("Learning off", "A+ paired", "B+ paired")
            private var start = SystemClock.uptimeMillis()
            private var elapsed = 0L
            private var playing = true
            init {
                contentDescription = "Saved indexed retrieval. Tap to pause, resume or replay."
                setOnClickListener {
                    if (elapsed >= 20000) elapsed = 0
                    playing = !playing
                    start = SystemClock.uptimeMillis() - elapsed
                    invalidate()
                }
            }

            override fun onDraw(canvas: Canvas) {
                canvas.drawColor(0xff081518.toInt())
                if (playing) elapsed = (SystemClock.uptimeMillis() - start).coerceIn(0L, 20000L)
                if (elapsed >= 20000) playing = false
                val frame = (elapsed.toInt()/20 - 1).coerceIn(0, 999)
                val unit = minOf(width / 900f, height / 380f)
                canvas.save()
                canvas.translate((width-900*unit)/2, (height-380*unit)/2)
                canvas.scale(unit, unit)
                fun text(value: String, x: Float, y: Float, size: Float = 15f) {
                    ink.textSize = size
                    ink.color = 0xffddf2ed.toInt()
                    canvas.drawText(value, x, y, ink)
                }
                val action = if (playing) "pause" else if (elapsed == 20000L) "replay" else "resume"
                text("SAVED REPLAY   ·   Indexed retrieval   ·   seed 0   ·   odor A −Y", 22f, 30f, 20f)
                text(String.format(Locale.US,"%.2f / 20 s   ·   Tap to %s", (frame+1)*.02, action), 674f, 30f)
                for (trial in 0..2) {
                    val left = trial * 300f + 20f
                    text(names[trial], left, 76f, 19f)
                    // Same world origin, orientation and scale in all three panels.
                    for (i in 12 downTo 0) {
                        val x = left + 30 + playback.get(trial, frame, i*2)*.17f
                        val y = 126 - playback.get(trial, frame, i*2+1)*.17f
                        ink.color = if (i == 0) 0xffffa68f.toInt() else 0xff61cabe.toInt()
                        canvas.drawCircle(x, y, if (i == 0) 11f else 13f, ink)
                    }
                    text(String.format(Locale.US,"Y %+.2f µm",playback.y(trial,frame)), left, 292f)
                    text("A1–6 ${playback.counts(trial,frame)}", left, 318f)
                    text("Cast ${playback.get(trial,frame,32).toInt()}", left, 342f)
                }
                text("Head in coral   ·   Same XY scale   ·   Cumulative A27h spikes and cast ticks   ·   Back to exit",22f,372f,14f)
                canvas.restore()
                if (playing) postInvalidateOnAnimation()
            }
        })
    }
}
