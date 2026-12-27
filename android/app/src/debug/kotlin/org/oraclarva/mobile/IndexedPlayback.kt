package org.oraclarva.mobile

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/** Saved 20 ms samples, never used as live model inputs. */
internal class IndexedPlayback(bytes: ByteArray) {
    init {
        require(bytes.size == 396000)
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") {
            "%02x".format(it.toInt() and 255)
        }
        require(sha == "36ebe8a5df23ab5f9e7034b4134a1900519297e4afb4e819e7fc01e471f0b15f")
    }
    private val values = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
    fun get(trial: Int, frame: Int, channel: Int): Float {
        require(trial in 0..2 && frame in 0..999 && channel in 0..32)
        return values[(trial*1000 + frame)*33 + channel]
    }
    fun y(trial: Int, frame: Int) = (0..12).sumOf { get(trial, frame, 2*it+1).toDouble() } / 13
    fun counts(trial: Int, frame: Int) = (26..31).joinToString("/") { get(trial, frame, it).toInt().toString() }
}
