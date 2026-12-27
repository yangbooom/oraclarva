package org.oraclarva.mobile

import java.io.File

fun main(args: Array<String>) {
    val bytes = File(args[0]).readBytes()
    val saved = IndexedPlayback(bytes)
    for (trial in 0..2) {
        println("${saved.y(trial,999)} ${saved.counts(trial,999)} ${saved.get(trial,999,32)}")
    }
    bytes[105] = (bytes[105].toInt() xor 1).toByte()
    check(runCatching { IndexedPlayback(bytes) }.isFailure)
    check(runCatching { IndexedPlayback(bytes.copyOf(123)) }.isFailure)
}
