package org.oraclarva.mobile

/** A saved research request can fail, but it must never launch a different model. */
internal enum class ModelSelection {
    REDUCED, UNIFORM, TRAINING, TOUCH;

    fun available(uniform: Boolean, training: Boolean, touch: Boolean): Boolean = when (this) {
        REDUCED -> true
        UNIFORM -> uniform
        TRAINING -> training
        TOUCH -> uniform && touch
    }

    companion object {
        fun resolve(reduced: Boolean?, direction: Int, touch: Boolean, uniform: Boolean): ModelSelection =
            when {
                direction != 0 -> TRAINING
                touch -> TOUCH
                reduced == true -> REDUCED
                reduced == false || uniform -> UNIFORM
                else -> REDUCED
            }
    }
}
